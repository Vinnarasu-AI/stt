"""Cache-aware Nemotron ORT streaming engine with snapshot flush adapted from KoljaB/RealtimeSTT."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import threading
import time
from typing import List, Optional, Sequence

import numpy as np
import onnxruntime as ort
import torch

SAMPLE_RATE = 16000
FRAME_SHIFT_SAMPLES = 160
MAX_SYMBOLS_PER_FRAME = 10
_FLUSH_FEATURE_MARGIN_FRAMES = 4

_FBANK_LOCK = threading.Lock()
_MEL_FB_CACHE: dict[int, torch.Tensor] = {}
_HANN_WIN: Optional[torch.Tensor] = None


def _get_mel_filterbank(num_bins: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Build Slaney/librosa mel filterbank & Hann window matching NeMo Nemotron ORT."""
    global _HANN_WIN
    with _FBANK_LOCK:
        if _HANN_WIN is None:
            _HANN_WIN = torch.hann_window(400)
        if num_bins not in _MEL_FB_CACHE:
            n_fft = 512
            hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
            mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
            mels = np.linspace(hz2mel(0.0), hz2mel(8000.0), num_bins + 2)
            hz = mel2hz(mels)
            fft_freqs = np.linspace(0.0, SAMPLE_RATE / 2.0, n_fft // 2 + 1)
            fb = np.zeros((num_bins, n_fft // 2 + 1), dtype=np.float32)
            for m in range(num_bins):
                left, center, right = hz[m], hz[m + 1], hz[m + 2]
                fb[m] = np.maximum(
                    0.0,
                    np.minimum(
                        (fft_freqs - left) / max(1e-8, center - left),
                        (right - fft_freqs) / max(1e-8, right - center),
                    ),
                )
            fb *= (2.0 / (hz[2 : num_bins + 2] - hz[:num_bins]))[:, None]
            _MEL_FB_CACHE[num_bins] = torch.from_numpy(fb)
        return _MEL_FB_CACHE[num_bins], _HANN_WIN


def _extract_fbank_frames(audio_f32: np.ndarray, num_bins: int, pad_end: bool = False) -> np.ndarray:
    """Compute (num_bins, T) log-Mel frames matching OnlineFbank (10ms shift, 25ms hann)."""
    if audio_f32.size < 400 and not pad_end:
        return np.zeros((num_bins, 0), dtype=np.float32)
    fb, win = _get_mel_filterbank(num_bins)
    sig = torch.from_numpy(np.ascontiguousarray(audio_f32, dtype=np.float32)).unsqueeze(0)
    with torch.no_grad():
        stft = torch.stft(
            sig,
            n_fft=512,
            hop_length=FRAME_SHIFT_SAMPLES,
            win_length=400,
            window=win,
            return_complex=True,
            center=True,
            pad_mode="reflect" if sig.shape[1] >= 256 else "constant",
        )
        mel = torch.matmul(fb, stft.abs().pow(2.0))
        return torch.log(mel.clamp(min=1e-5))[0].numpy().astype(np.float32)


def _is_language_tag(symbol: str) -> bool:
    """Match <xx>, <xxx>, or <xx-XX> language prompt tokens emitted by Nemotron 3.5."""
    if len(symbol) < 4 or symbol[0] != "<" or symbol[-1] != ">":
        return False
    body = symbol[1:-1]
    head, _, tail = body.partition("-")
    if not (2 <= len(head) <= 3 and head.isalpha() and head.islower()):
        return False
    if not tail:
        return "-" not in body
    return len(tail) == 2 and tail.isalpha() and tail.isupper()


@dataclass
class NemotronStreamState:
    """Mutable decoding state of one Nemotron ORT stream; fork() clones safely without poisoning."""

    cache_last_channel: np.ndarray
    cache_last_time: np.ndarray
    cache_last_channel_len: np.ndarray
    decoder_states: List[np.ndarray]
    decoder_out: Optional[np.ndarray] = None
    tokens: List[int] = field(default_factory=list)
    frame_offset: int = 0
    processed_frames: int = 0

    def fork(self) -> "NemotronStreamState":
        return NemotronStreamState(
            cache_last_channel=self.cache_last_channel,
            cache_last_time=self.cache_last_time,
            cache_last_channel_len=self.cache_last_channel_len,
            decoder_states=list(self.decoder_states),
            decoder_out=self.decoder_out,
            tokens=list(self.tokens),
            frame_offset=self.frame_offset,
            processed_frames=self.processed_frames,
        )


class NemotronOrtStreamingModel:
    """Direct ONNX Runtime cache-aware NeMo transducer (KoljaB/RealtimeSTT nemotron_ort pattern)."""

    def __init__(self, model_dir: str, num_threads: int = 4, precision: str = "int8") -> None:
        suffix = ".int8.onnx" if precision == "int8" else ".onnx"
        options = ort.SessionOptions()
        options.intra_op_num_threads = int(num_threads)
        options.inter_op_num_threads = 1
        options.log_severity_level = 3
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        options.add_session_config_entry("session.inter_op.allow_spinning", "0")
        providers = ["CPUExecutionProvider"]

        self.encoder = ort.InferenceSession(f"{model_dir}/encoder{suffix}", options, providers=providers)
        self.decoder = ort.InferenceSession(f"{model_dir}/decoder{suffix}", options, providers=providers)
        self.joiner = ort.InferenceSession(f"{model_dir}/joiner{suffix}", options, providers=providers)

        meta = self.encoder.get_modelmeta().custom_metadata_map
        self.window_size = int(meta["window_size"])
        self.chunk_shift = int(meta["chunk_shift"])
        self.chunk_seconds = int(meta.get("chunk_size_ms", self.chunk_shift * 10)) / 1000.0
        self.vocab_size = int(meta["vocab_size"]) + 1
        self.blank_id = self.vocab_size - 1
        self.feature_dim = int(meta["feat_dim"])
        self._cache_channel_shape = (
            1,
            int(meta["cache_last_channel_dim1"]),
            int(meta["cache_last_channel_dim2"]),
            int(meta["cache_last_channel_dim3"]),
        )
        self._cache_time_shape = (
            1,
            int(meta["cache_last_time_dim1"]),
            int(meta["cache_last_time_dim2"]),
            int(meta["cache_last_time_dim3"]),
        )
        self._pred_shape = (int(meta["pred_rnn_layers"]), 1, int(meta["pred_hidden"]))

        self.multilingual = "prompt_index" in [i.name for i in self.encoder.get_inputs()]
        self.prompt_ids = json.loads(meta.get("prompt_dictionary", "{}")) if self.multilingual else {}
        self.default_prompt_id = int(self.prompt_ids.get("en", 0)) if self.multilingual else 0

        self.symbols: List[str] = [""] * self.vocab_size
        with open(f"{model_dir}/tokens.txt", encoding="utf-8") as handle:
            for line in handle:
                parts = line.rstrip("\n").rsplit(" ", 1)
                if len(parts) == 2 and parts[1].lstrip("-").isdigit():
                    idx = int(parts[1])
                    if 0 <= idx < self.vocab_size:
                        self.symbols[idx] = parts[0]

        self._language_tags = {
            i for i, sym in enumerate(self.symbols) if self.multilingual and _is_language_tag(sym)
        }
        self._enc_names = [i.name for i in self.encoder.get_inputs()]
        self._dec_names = [i.name for i in self.decoder.get_inputs()]
        self._join_names = [i.name for i in self.joiner.get_inputs()]

    def prompt_id(self, language: str = "en") -> int:
        if not self.multilingual:
            return 0
        return int(self.prompt_ids.get(language, self.default_prompt_id))

    def _initial_state(self) -> NemotronStreamState:
        return NemotronStreamState(
            cache_last_channel=np.zeros(self._cache_channel_shape, dtype=np.float32),
            cache_last_time=np.zeros(self._cache_time_shape, dtype=np.float32),
            cache_last_channel_len=np.zeros((1,), dtype=np.int64),
            decoder_states=[
                np.zeros(self._pred_shape, dtype=np.float32),
                np.zeros(self._pred_shape, dtype=np.float32),
            ],
        )

    def _run_decoder(self, token: int, states: Sequence[np.ndarray]) -> tuple[np.ndarray, List[np.ndarray]]:
        out = self.decoder.run(
            None,
            {
                self._dec_names[0]: np.array([[token]], dtype=np.int32),
                self._dec_names[1]: np.array([1], dtype=np.int32),
                self._dec_names[2]: states[0],
                self._dec_names[3]: states[1],
            },
        )
        return out[0], [out[2], out[3]]

    def _step(self, state: NemotronStreamState, frames: np.ndarray, prompt_id: int) -> NemotronStreamState:
        feeds = {
            self._enc_names[0]: np.ascontiguousarray(frames[None, :, :]),
            self._enc_names[1]: np.array([self.window_size], dtype=np.int64),
            self._enc_names[2]: state.cache_last_channel,
            self._enc_names[3]: state.cache_last_time,
            self._enc_names[4]: state.cache_last_channel_len,
        }
        if self.multilingual:
            feeds[self._enc_names[5]] = np.array([prompt_id], dtype=np.int64)
        enc_out, _len, cache_ch, cache_t, cache_len = self.encoder.run(None, feeds)

        new_state = NemotronStreamState(
            cache_last_channel=cache_ch,
            cache_last_time=cache_t,
            cache_last_channel_len=cache_len,
            decoder_states=list(state.decoder_states),
            decoder_out=state.decoder_out,
            tokens=list(state.tokens),
            frame_offset=state.frame_offset,
            processed_frames=state.processed_frames + self.chunk_shift,
        )
        self._greedy(new_state, enc_out[0].T)
        return new_state

    def _greedy(self, state: NemotronStreamState, encoder_rows: np.ndarray) -> None:
        if state.decoder_out is None:
            last = state.tokens[-1] if state.tokens else self.blank_id
            state.decoder_out, state.decoder_states = self._run_decoder(last, state.decoder_states)
        dec_out, dec_states = state.decoder_out, state.decoder_states
        for row in encoder_rows:
            cur = np.ascontiguousarray(row.reshape(1, -1, 1), dtype=np.float32)
            for _ in range(MAX_SYMBOLS_PER_FRAME):
                logit = self.joiner.run(None, {self._join_names[0]: cur, self._join_names[1]: dec_out})[0]
                y = int(np.argmax(logit.reshape(-1)))
                if y == self.blank_id:
                    break
                state.tokens.append(y)
                dec_out, dec_states = self._run_decoder(y, dec_states)
        state.decoder_out, state.decoder_states = dec_out, dec_states
        state.frame_offset += int(encoder_rows.shape[0])

    def detokenize(self, tokens: Sequence[int]) -> str:
        pieces: List[str] = []
        pending = bytearray()

        def flush_bytes() -> None:
            if pending:
                pieces.append(pending.decode("utf-8", errors="ignore"))
                pending.clear()

        for tok in tokens:
            if tok in self._language_tags:
                continue
            sym = self.symbols[tok]
            if len(sym) == 6 and sym.startswith("<0x") and sym.endswith(">"):
                pending.append(int(sym[3:5], 16))
                continue
            flush_bytes()
            pieces.append(sym)
        flush_bytes()
        return " ".join("".join(pieces).replace("\u2581", " ").split())

    def create_stream(self, language: str = "en") -> "NemotronOrtStream":
        return NemotronOrtStream(self, self.prompt_id(language))


class NemotronOrtStream:
    """One live Nemotron ORT stream supporting non-destructive flush_snapshot()."""

    def __init__(self, model: NemotronOrtStreamingModel, prompt_id: int) -> None:
        self.model = model
        self.prompt_id = int(prompt_id)
        self.state = model._initial_state()
        self.samples_seen = 0
        self._audio = np.zeros(int(0.15 * SAMPLE_RATE), dtype=np.float32)
        self._base_sample = 0

    def accept_waveform(self, samples_f32: np.ndarray) -> int:
        audio = np.ascontiguousarray(samples_f32, dtype=np.float32).reshape(-1)
        if audio.size:
            self._audio = np.concatenate((self._audio, audio))
            self.samples_seen += int(audio.size)

        feats = _extract_fbank_frames(self._audio, self.model.feature_dim)
        base_frame = self._base_sample // FRAME_SHIFT_SAMPLES
        steps = 0
        while base_frame + feats.shape[1] >= self.state.processed_frames + self.model.window_size:
            local_start = self.state.processed_frames - base_frame
            if local_start < 0 or local_start + self.model.window_size > feats.shape[1]:
                break
            window = feats[:, local_start : local_start + self.model.window_size]
            self.state = self.model._step(self.state, window, self.prompt_id)
            steps += 1
        self._trim_tail()
        return steps

    def _trim_tail(self) -> None:
        keep_from = max(0, (self.state.processed_frames - _FLUSH_FEATURE_MARGIN_FRAMES) * FRAME_SHIFT_SAMPLES)
        if keep_from > self._base_sample:
            drop = keep_from - self._base_sample
            self._audio = self._audio[drop:]
            self._base_sample = keep_from

    def text(self) -> str:
        return self.model.detokenize(self.state.tokens)

    def flush_snapshot(self, pad_seconds: Optional[float] = None) -> dict:
        """Decode the open tail chunk on a cloned state with trailing silence; live stream stays intact."""
        t0 = time.perf_counter()
        pad = self.model.chunk_seconds if pad_seconds is None else float(pad_seconds)
        pad_samples = int(round(pad * SAMPLE_RATE))
        state = self.state.fork()

        padded = np.concatenate((self._audio, np.zeros(pad_samples, dtype=np.float32)))
        feats = _extract_fbank_frames(padded, self.model.feature_dim, pad_end=True)
        base_frame = self._base_sample // FRAME_SHIFT_SAMPLES

        steps = 0
        while base_frame + feats.shape[1] >= state.processed_frames + self.model.window_size:
            local_start = state.processed_frames - base_frame
            if local_start < 0 or local_start + self.model.window_size > feats.shape[1]:
                break
            window = feats[:, local_start : local_start + self.model.window_size]
            state = self.model._step(state, window, self.prompt_id)
            steps += 1

        return {
            "text": self.model.detokenize(state.tokens),
            "live_text": self.text(),
            "steps": steps,
            "flush_ms": (time.perf_counter() - t0) * 1000.0,
        }
