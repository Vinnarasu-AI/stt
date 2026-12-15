"""Offline Silero VAD & noise-floor calibrated SmoothedVad hysteresis gate (cjpais/Handy)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import threading
from typing import Deque, List, Optional

import numpy as np
import silero_vad
import torch

VAD_SAMPLE_RATE = 16000
VAD_FRAME_SAMPLES = 512  # 32 ms @ 16 kHz required by Silero VAD

_VAD_LOAD_LOCK = threading.Lock()


@dataclass(frozen=True)
class VadStep:
    """Result returned per 512-sample frame by SmoothedVad."""

    speech_audio: Optional[np.ndarray]
    event: Optional[str]  # None | "speech_start" | "speech" | "speech_end"
    voiced: bool = False
    frame_rms: float = 0.0
    noise_floor_rms: float = 0.001


class SileroVadScorer:
    """Thread-safe wrapper around offline ONNX Silero VAD for 512-sample 16 kHz frames."""

    def __init__(self, threshold: float = 0.38) -> None:
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("threshold must be between 0.0 and 1.0")
        self.threshold = float(threshold)
        self.frame_samples = VAD_FRAME_SAMPLES
        with _VAD_LOAD_LOCK:
            self._model = silero_vad.load_silero_vad(onnx=True)
        self.reset()

    def reset(self) -> None:
        """Clear Silero recurrent state so utterances never bleed context."""
        self._model.reset_states()

    def score_prob(self, frame_f32: np.ndarray) -> float:
        """Return Silero voice probability in [0.0, 1.0] for one 512-sample float32 frame."""
        if frame_f32.size != self.frame_samples:
            raise ValueError(f"Expected {self.frame_samples} samples, got {frame_f32.size}")
        with torch.no_grad():
            tensor = torch.from_numpy(np.ascontiguousarray(frame_f32, dtype=np.float32))
            return float(self._model(tensor, VAD_SAMPLE_RATE).item())


class SmoothedVad:
    """Hysteresis VAD state machine mirroring cjpais/Handy SmoothedVad with ambient noise calibration.

    Uses ``prefill_frames=14`` (~448 ms pre-roll), ``onset_frames=2`` (~64 ms sustained
    speech confirmation to block clicks/pops), energy-gated hysteresis, and
    ``hangover_frames=16`` (~512 ms) so natural pauses stay intact while preventing
    low-energy ambient rustle from resetting hangover or triggering hallucinations.
    """

    def __init__(
        self,
        threshold: float = 0.36,
        prefill_frames: int = 14,
        hangover_frames: int = 14,
        onset_frames: int = 2,
    ) -> None:
        self._scorer = SileroVadScorer(threshold=threshold)
        self.threshold = float(threshold)
        self.prefill_frames = max(0, int(prefill_frames))
        self.hangover_frames = max(0, int(hangover_frames))
        self.onset_frames = max(1, int(onset_frames))
        self.frame_samples = self._scorer.frame_samples

        self._remainder = np.zeros(0, dtype=np.float32)
        self._frame_buffer: Deque[dict] = deque()
        self._hangover_counter = 0
        self._onset_counter = 0
        self._in_speech = False
        self._noise_floor_rms = 0.0008
        self._frames_seen = 0
        self._hangover_bonus = 0

    def reset(self) -> None:
        self._scorer.reset()
        self._remainder = np.zeros(0, dtype=np.float32)
        self._frame_buffer.clear()
        self._hangover_counter = 0
        self._onset_counter = 0
        self._in_speech = False
        self._noise_floor_rms = 0.0008
        self._frames_seen = 0
        self._hangover_bonus = 0

    def set_clause_continuation(self, continuing: bool, extra_frames: int = 8) -> None:
        """Extend hangover slightly (~256ms) when active live text ends mid-clause."""
        self._hangover_bonus = max(0, int(extra_frames)) if continuing else 0

    def _update_noise_floor(self, frame_rms: float) -> None:
        if self._frames_seen <= 1:
            self._noise_floor_rms = max(0.0004, min(0.05, frame_rms))
        else:
            alpha = 0.20 if frame_rms < self._noise_floor_rms else 0.04
            self._noise_floor_rms = max(
                0.0004, min(0.08, (1.0 - alpha) * self._noise_floor_rms + alpha * frame_rms)
            )

    def _push_frame_512(self, frame: np.ndarray) -> VadStep:
        self._frames_seen += 1
        frame_rms = float(np.sqrt(np.mean(np.square(frame))))
        prob = self._scorer.score_prob(frame)

        # Post-GTCRN denoised audio has ultra-low noise floor (~0.0004-0.0011), allowing
        # soft/distant voice onset (0.0015 RMS) without letting ambient noise reset hangover.
        min_voice_rms = max(0.0015, 2.2 * self._noise_floor_rms)
        eff_thresh = max(self.threshold, 0.42) if self._frames_seen < 10 else self.threshold
        snr_voiced = (
            self._frames_seen >= 10
            and frame_rms > max(0.0022, 2.8 * self._noise_floor_rms)
            and prob > max(0.25, self.threshold - 0.10)
        )
        is_voice = frame_rms >= min_voice_rms and (prob > eff_thresh or snr_voiced)

        if not is_voice and not self._in_speech:
            self._update_noise_floor(frame_rms)

        self._frame_buffer.append({"samples": frame, "emitted": False, "voiced": is_voice})
        while len(self._frame_buffer) > self.prefill_frames + 1:
            self._frame_buffer.popleft()

        active_hangover = self.hangover_frames + (self._hangover_bonus if self._in_speech else 0)

        if not self._in_speech and is_voice:
            self._onset_counter += 1
            if self._onset_counter >= self.onset_frames:
                self._in_speech = True
                self._hangover_counter = self.hangover_frames + self._hangover_bonus
                self._onset_counter = 0

                emitted_chunks: List[np.ndarray] = []
                for item in self._frame_buffer:
                    if not item["emitted"]:
                        emitted_chunks.append(item["samples"])
                        item["emitted"] = True
                merged = np.concatenate(emitted_chunks) if emitted_chunks else frame
                return VadStep(
                    speech_audio=merged,
                    event="speech_start",
                    voiced=True,
                    frame_rms=frame_rms,
                    noise_floor_rms=self._noise_floor_rms,
                )
            return VadStep(
                speech_audio=None,
                event=None,
                voiced=False,
                frame_rms=frame_rms,
                noise_floor_rms=self._noise_floor_rms,
            )

        if self._in_speech and is_voice:
            self._hangover_counter = active_hangover
            self._frame_buffer[-1]["emitted"] = True
            return VadStep(
                speech_audio=frame,
                event="speech",
                voiced=True,
                frame_rms=frame_rms,
                noise_floor_rms=self._noise_floor_rms,
            )

        if self._in_speech and not is_voice:
            if self._hangover_counter > 0:
                self._hangover_counter -= 1
                self._frame_buffer[-1]["emitted"] = True
                return VadStep(
                    speech_audio=frame,
                    event="speech",
                    voiced=False,
                    frame_rms=frame_rms,
                    noise_floor_rms=self._noise_floor_rms,
                )
            self._in_speech = False
            return VadStep(
                speech_audio=None,
                event="speech_end",
                voiced=False,
                frame_rms=frame_rms,
                noise_floor_rms=self._noise_floor_rms,
            )

        self._onset_counter = 0
        return VadStep(
            speech_audio=None,
            event=None,
            voiced=False,
            frame_rms=frame_rms,
            noise_floor_rms=self._noise_floor_rms,
        )

    def push_audio(self, samples_f32: np.ndarray) -> List[VadStep]:
        """Slice arbitrary-length 16 kHz float32 audio into 512-sample Silero VAD frames."""
        if samples_f32.size == 0:
            return []
        buf = np.concatenate([self._remainder, samples_f32]) if self._remainder.size else samples_f32
        steps: List[VadStep] = []
        offset = 0
        while offset + self.frame_samples <= len(buf):
            frame = buf[offset : offset + self.frame_samples]
            steps.append(self._push_frame_512(frame))
            offset += self.frame_samples
        self._remainder = buf[offset:].copy() if offset < len(buf) else np.zeros(0, dtype=np.float32)
        return steps

    def flush(self) -> List[VadStep]:
        """Flush remainder samples and close active speech cleanly."""
        steps: List[VadStep] = []
        if self._remainder.size > 0:
            padded = np.zeros(self.frame_samples, dtype=np.float32)
            padded[: self._remainder.size] = self._remainder
            steps.extend(self.push_audio(padded))
            self._remainder = np.zeros(0, dtype=np.float32)
        if self._in_speech:
            self._in_speech = False
            steps.append(VadStep(speech_audio=None, event="speech_end", noise_floor_rms=self._noise_floor_rms))
        return steps
