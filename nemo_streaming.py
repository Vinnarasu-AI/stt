"""100% local low-latency enterprise Indian English STT engine.

Combines:
- Streaming GTCRN ONNX neural denoiser (sherpa-onnx OnlineSpeechDenoiser, 0.07 CPU RTF)
- Noise-calibrated Silero SmoothedVad with syntax-aware hangover & soft-voice calibration
- Whisper large-v3-turbo (CUDA FP16, language="en", beam_size=2, word_timestamps=True)
  with LocalAgreement-2 word-timestamp sliding-window locking for fast pause-less speech
- NVIDIA Nemotron 3.5 0.6B & Parakeet 1.1B CTC fallback/comparison backends
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable, Deque, Dict, List, Optional
import urllib.request

from faster_whisper import WhisperModel
import numpy as np
import onnxruntime as ort
import sherpa_onnx
import torch

from nemotron_ort import NemotronOrtStream, NemotronOrtStreamingModel
from vad_gate import SmoothedVad

SAMPLE_RATE = 16000
MODELS_ROOT = Path(__file__).resolve().parent / "models"
GTCRN_MODEL_PATH = MODELS_ROOT / "gtcrn_simple.onnx"
GTCRN_MODEL_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/gtcrn_simple.onnx"
)
_CLAUSE_CONTINUATION_WORDS = frozenset(
    {
        "and", "or", "but", "because", "so", "if", "when", "while", "that", "which", "who",
        "the", "a", "an", "to", "of", "in", "on", "for", "with", "at", "from", "by", "as",
        "is", "are", "was", "were", "will", "would", "can", "could", "should",
    }
)

_LANG_TAG_RE = re.compile(r"^\s*<[A-Za-z]{2,3}(?:-[A-Za-z]{2,4})?>\s*")
_WORD_NORM_RE = re.compile(r"[^a-z0-9']+")
_NON_ENGLISH_CHARS_RE = re.compile(r"[^\x00-\x7f\u2018-\u201f\u2013-\u2014\u2026]")
_PHANTOM_SILENCE_PHRASES = frozenset(
    {
        "thank you",
        "thank you.",
        "thank you very much",
        "thank you very much.",
        "thanks for watching",
        "thanks for watching.",
        "we'll see you next time",
        "we'll see you next time.",
        "see you next time",
        "see you next time.",
        "see you in the next video",
        "see you in the next video.",
        "sampai jumpa di video selanjutnya.",
        "bye",
        "bye.",
        "all right",
        "all right.",
        "alright",
        "alright.",
        "you",
        "you.",
        "...",
    }
)

_MEL_LOCK = threading.Lock()
_MEL_FB: Optional[torch.Tensor] = None
_MEL_WIN: Optional[torch.Tensor] = None
_NVIDIA_DLL_HANDLES: List[Any] = []


def _register_nvidia_dlls() -> None:
    """Expose pip-installed CUDA DLLs (cuBLAS 12, cuDNN 9) cleanly to CTranslate2 on Windows."""
    if _NVIDIA_DLL_HANDLES:
        return
    nvidia_root = Path(__file__).resolve().parent / ".venv" / "Lib" / "site-packages" / "nvidia"
    if not nvidia_root.is_dir():
        return
    path_parts = os.environ.get("PATH", "").split(os.pathsep)
    for bin_dir in nvidia_root.glob("*/bin"):
        if bin_dir.is_dir():
            resolved = str(bin_dir.resolve())
            if hasattr(os, "add_dll_directory"):
                try:
                    _NVIDIA_DLL_HANDLES.append(os.add_dll_directory(resolved))
                except OSError:
                    pass
            if resolved not in path_parts:
                path_parts.insert(0, resolved)
    os.environ["PATH"] = os.pathsep.join(path_parts)


@dataclass(frozen=True)
class NeMoModelSpec:
    """Configuration for a local live streaming ASR model."""

    key: str
    label: str
    backend: str  # "whisper_live" | "sherpa" | "nemotron_ort" | "parakeet_cpu" | "parakeet_gpu"
    streaming_strategy: str  # "chunk_local_agreement" | "native_streaming" | "batch"
    device_label: str = "CPU"
    repo_id: str = ""
    dir_name: str = ""
    feature_dim: int = 128
    model_type: str = ""
    decoding_method: str = "modified_beam_search"
    language_option: str = "en"
    tail_silence_sec: float = 0.65
    whisper_model: str = ""
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    step_sec: float = 0.28
    min_window_sec: float = 0.40
    required_files: tuple[str, ...] = ()


MODEL_SPECS: Dict[str, NeMoModelSpec] = {
    "whisper-large-v3-turbo": NeMoModelSpec(
        key="whisper-large-v3-turbo",
        label="Whisper large-v3-turbo (Recommended Indian EN — GTCRN + LocalAgreement-2, RTX 4060 GPU)",
        backend="whisper_live",
        streaming_strategy="chunk_local_agreement",
        device_label="GPU (CUDA FP16)",
        whisper_model="large-v3-turbo",
        whisper_device="cuda",
        whisper_compute_type="float16",
        step_sec=0.36,
        min_window_sec=0.36,
    ),
    "nemotron-3.5-320ms": NeMoModelSpec(
        key="nemotron-3.5-320ms",
        label="NVIDIA Nemotron 3.5 Streaming 0.6B (Fast CPU Fallback — sherpa-onnx, 320ms)",
        backend="sherpa",
        streaming_strategy="native_streaming",
        device_label="CPU",
        repo_id="csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-320ms-int8-2026-06-11",
        dir_name="sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-320ms-int8-2026-06-11",
        feature_dim=128,
        model_type="",
        decoding_method="modified_beam_search",
        language_option="en",
        tail_silence_sec=0.90,
        required_files=("tokens.txt", "joiner.int8.onnx", "decoder.int8.onnx", "encoder.int8.onnx"),
    ),
    "nemotron-ort-320ms": NeMoModelSpec(
        key="nemotron-ort-320ms",
        label="NVIDIA Nemotron 3.5 ORT 0.6B (Snapshot Flush — RealtimeSTT Pattern, CPU)",
        backend="nemotron_ort",
        streaming_strategy="native_streaming",
        device_label="CPU",
        repo_id="csukuangfj2/sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-320ms-int8-2026-06-11",
        dir_name="sherpa-onnx-nemotron-3.5-asr-streaming-0.6b-320ms-int8-2026-06-11",
        feature_dim=128,
        language_option="en",
        tail_silence_sec=0.60,
        required_files=("tokens.txt", "joiner.int8.onnx", "decoder.int8.onnx", "encoder.int8.onnx"),
    ),
    "parakeet-ctc-1.1b-gpu": NeMoModelSpec(
        key="parakeet-ctc-1.1b-gpu",
        label="NVIDIA Parakeet 1.1B CTC INT8 (Handy VAD + Live Partials, RTX 4060 GPU)",
        backend="parakeet_gpu",
        streaming_strategy="chunk_local_agreement",
        device_label="GPU (CUDA)",
        repo_id="runanywhere/sherpa-onnx-nemo-parakeet-ctc-1.1b-int8",
        dir_name="sherpa-onnx-nemo-parakeet-ctc-1.1b-int8",
        feature_dim=80,
        step_sec=0.60,
        min_window_sec=0.70,
        required_files=("tokens.txt", "model.int8.onnx"),
    ),
    "parakeet-ctc-1.1b-int8": NeMoModelSpec(
        key="parakeet-ctc-1.1b-int8",
        label="NVIDIA Parakeet 1.1B CTC INT8 (Handy VAD + Live Partials, CPU)",
        backend="parakeet_cpu",
        streaming_strategy="chunk_local_agreement",
        device_label="CPU",
        repo_id="runanywhere/sherpa-onnx-nemo-parakeet-ctc-1.1b-int8",
        dir_name="sherpa-onnx-nemo-parakeet-ctc-1.1b-int8",
        feature_dim=80,
        step_sec=0.60,
        min_window_sec=0.70,
        required_files=("tokens.txt", "model.int8.onnx"),
    ),
    "whisper-la-base": NeMoModelSpec(
        key="whisper-la-base",
        label="Whisper base.en (LocalAgreement-2 + Handy VAD, CPU)",
        backend="whisper_live",
        streaming_strategy="chunk_local_agreement",
        device_label="CPU",
        whisper_model="base.en",
        whisper_device="cpu",
        whisper_compute_type="int8",
        step_sec=0.35,
        min_window_sec=0.50,
    ),
    "nemotron-160ms": NeMoModelSpec(
        key="nemotron-160ms",
        label="NVIDIA Nemotron Speech EN 0.6B (160ms Native + Handy VAD, CPU)",
        backend="sherpa",
        streaming_strategy="native_streaming",
        device_label="CPU",
        repo_id="csukuangfj2/sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25",
        dir_name="sherpa-onnx-nemotron-speech-streaming-en-0.6b-160ms-int8-2026-04-25",
        feature_dim=128,
        model_type="",
        decoding_method="modified_beam_search",
        language_option="",
        tail_silence_sec=0.55,
        required_files=("tokens.txt", "joiner.int8.onnx", "decoder.int8.onnx", "encoder.int8.onnx"),
    ),
    "fastconformer-80ms": NeMoModelSpec(
        key="fastconformer-80ms",
        label="NVIDIA NeMo FastConformer EN 80ms (Native Live + Handy VAD, CPU)",
        backend="sherpa",
        streaming_strategy="native_streaming",
        device_label="CPU",
        repo_id="csukuangfj2/sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8",
        dir_name="sherpa-onnx-nemo-streaming-fast-conformer-transducer-en-80ms-int8",
        feature_dim=80,
        model_type="nemo_transducer",
        decoding_method="modified_beam_search",
        language_option="",
        tail_silence_sec=0.45,
        required_files=("tokens.txt", "joiner.int8.onnx", "decoder.int8.onnx", "encoder.int8.onnx"),
    ),
}
DEFAULT_MODEL_KEY = "whisper-large-v3-turbo"


def _find_onnx_file(model_dir: Path, stem: str) -> str:
    for candidate in (f"{stem}.int8.onnx", f"{stem}.onnx"):
        path = model_dir / candidate
        if path.is_file():
            return str(path)
    raise FileNotFoundError(f"Missing {stem}.int8.onnx or {stem}.onnx in {model_dir}")


def _clean_text(text: str) -> str:
    return _LANG_TAG_RE.sub("", text).strip()


def resolve_spec(model_key: Optional[str]) -> NeMoModelSpec:
    if model_key and model_key in MODEL_SPECS:
        return MODEL_SPECS[model_key]
    return MODEL_SPECS[DEFAULT_MODEL_KEY]


def ensure_model_downloaded(spec: NeMoModelSpec) -> Path:
    """Return local model directory, downloading missing HF artifacts on first use."""
    target_dir = MODELS_ROOT / spec.dir_name
    target_dir.mkdir(parents=True, exist_ok=True)
    hf_base = f"https://huggingface.co/{spec.repo_id}/resolve/main"

    for filename in spec.required_files:
        dest = target_dir / filename
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        req = urllib.request.Request(f"{hf_base}/{filename}", headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=600) as resp, dest.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    return target_dir


def _nemo_log_mel_features(audio_f32: np.ndarray) -> np.ndarray:
    """Compute 80-dim NeMo per-feature normalized log-Mel features for Parakeet 1.1B CTC."""
    global _MEL_FB, _MEL_WIN
    with _MEL_LOCK:
        if _MEL_FB is None or _MEL_WIN is None:
            sr, n_fft, n_mels = SAMPLE_RATE, 512, 80
            hz2mel = lambda f: 2595.0 * np.log10(1.0 + f / 700.0)
            mel2hz = lambda m: 700.0 * (10.0 ** (m / 2595.0) - 1.0)
            mels = np.linspace(hz2mel(0.0), hz2mel(sr / 2.0), n_mels + 2)
            hz = mel2hz(mels)
            fft_freqs = np.linspace(0.0, sr / 2.0, n_fft // 2 + 1)
            fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float32)
            for m in range(n_mels):
                left, center, right = hz[m], hz[m + 1], hz[m + 2]
                fb[m] = np.maximum(
                    0.0,
                    np.minimum(
                        (fft_freqs - left) / max(1e-8, center - left),
                        (right - fft_freqs) / max(1e-8, right - center),
                    ),
                )
            fb *= (2.0 / (hz[2 : n_mels + 2] - hz[:n_mels]))[:, None]
            _MEL_FB = torch.from_numpy(fb)
            _MEL_WIN = torch.hann_window(400)

    sig = torch.from_numpy(audio_f32).unsqueeze(0)
    sig_pe = torch.cat([sig[:, :1], sig[:, 1:] - 0.97 * sig[:, :-1]], dim=1)
    stft = torch.stft(
        sig_pe,
        n_fft=512,
        hop_length=160,
        win_length=400,
        window=_MEL_WIN,
        return_complex=True,
        center=True,
        pad_mode="constant",
    )
    mel = torch.matmul(_MEL_FB, stft.abs().pow(2.0))
    log_mel = torch.log(mel.clamp(min=2.0**-24))
    mean = log_mel.mean(dim=2, keepdim=True)
    std = log_mel.std(dim=2, unbiased=True, keepdim=True).clamp(min=1e-5)
    return ((log_mel - mean) / std).numpy().astype(np.float32)


@dataclass
class _ParakeetGpuBundle:
    session: ort.InferenceSession
    id2tok: Dict[int, str]
    blank_id: int
    active_provider: str

    def decode_text(self, audio_f32: np.ndarray) -> str:
        feat = _nemo_log_mel_features(audio_f32)
        lengths = np.array([feat.shape[2]], dtype=np.int64)
        logprobs = self.session.run(None, {"audio_signal": feat, "length": lengths})[0]
        ids = np.argmax(logprobs[0], axis=-1)
        pieces: List[str] = []
        prev = self.blank_id
        for tok_id in ids:
            tid = int(tok_id)
            if tid != self.blank_id and tid != prev:
                tok = self.id2tok.get(tid, "")
                if tok:
                    pieces.append(tok)
            prev = tid
        return "".join(pieces).replace("\u2581", " ").strip()


class NeMoRecognizerPool:
    """Thread-safe singleton cache with independent per-model locks."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._model_locks: Dict[str, threading.Lock] = {}
        self._nemotron_ort: Dict[str, NemotronOrtStreamingModel] = {}
        self._sherpa_online: Dict[str, sherpa_onnx.OnlineRecognizer] = {}
        self._sherpa_offline: Dict[str, sherpa_onnx.OfflineRecognizer] = {}
        self._parakeet_gpu: Dict[str, _ParakeetGpuBundle] = {}
        self._whisper_models: Dict[str, WhisperModel] = {}
        self._gtcrn_checked: bool = False
        self._gtcrn_path: Optional[Path] = None

    def get_gtcrn_model_path(self) -> Optional[Path]:
        """Ensure gtcrn_simple.onnx is cached once cleanly, returning None on network/IO failure."""
        with self._lock:
            if not self._gtcrn_checked:
                self._gtcrn_checked = True
                if GTCRN_MODEL_PATH.is_file() and GTCRN_MODEL_PATH.stat().st_size > 100_000:
                    self._gtcrn_path = GTCRN_MODEL_PATH
                else:
                    MODELS_ROOT.mkdir(parents=True, exist_ok=True)
                    tmp_path = GTCRN_MODEL_PATH.with_suffix(".onnx.tmp")
                    try:
                        req = urllib.request.Request(
                            GTCRN_MODEL_URL, headers={"User-Agent": "Mozilla/5.0"}
                        )
                        with urllib.request.urlopen(req, timeout=30) as resp, tmp_path.open("wb") as out:
                            while True:
                                chunk = resp.read(256 * 1024)
                                if not chunk:
                                    break
                                out.write(chunk)
                        if tmp_path.is_file() and tmp_path.stat().st_size > 100_000:
                            tmp_path.replace(GTCRN_MODEL_PATH)
                            self._gtcrn_path = GTCRN_MODEL_PATH
                    except Exception as exc:
                        print(f"[gtcrn] denoiser unavailable, continuing without neural denoising: {exc}", flush=True)
                        try:
                            if tmp_path.is_file():
                                tmp_path.unlink()
                        except OSError:
                            pass
                        self._gtcrn_path = None
            return self._gtcrn_path

    def create_denoiser(self) -> Optional[sherpa_onnx.OnlineSpeechDenoiser]:
        """Instantiate an isolated streaming GTCRN speech denoiser, or None gracefully."""
        model_path = self.get_gtcrn_model_path()
        if model_path is None:
            return None
        try:
            cfg = sherpa_onnx.OnlineSpeechDenoiserConfig(
                model=sherpa_onnx.OfflineSpeechDenoiserModelConfig(
                    gtcrn=sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=str(model_path)),
                    num_threads=2,
                    provider="cpu",
                )
            )
            return sherpa_onnx.OnlineSpeechDenoiser(cfg)
        except Exception as exc:
            print(f"[gtcrn] failed to initialize denoiser, bypassing: {exc}", flush=True)
            return None

    def get_model_lock(self, model_key: str) -> threading.Lock:
        """Return a dedicated lock per model key so distinct models never block each other."""
        with self._lock:
            if model_key not in self._model_locks:
                self._model_locks[model_key] = threading.Lock()
            return self._model_locks[model_key]

    def get_nemotron_ort_model(
        self,
        model_key: str = "nemotron-ort-320ms",
    ) -> tuple[NeMoModelSpec, NemotronOrtStreamingModel]:
        spec = resolve_spec(model_key)
        with self._lock:
            if spec.key not in self._nemotron_ort:
                model_dir = ensure_model_downloaded(spec)
                self._nemotron_ort[spec.key] = NemotronOrtStreamingModel(
                    str(model_dir), num_threads=4, precision="int8"
                )
            return spec, self._nemotron_ort[spec.key]

    def get_sherpa_recognizer(
        self,
        model_key: Optional[str] = None,
    ) -> tuple[NeMoModelSpec, sherpa_onnx.OnlineRecognizer]:
        spec = resolve_spec(model_key)
        with self._lock:
            if spec.key not in self._sherpa_online:
                model_dir = ensure_model_downloaded(spec)
                self._sherpa_online[spec.key] = sherpa_onnx.OnlineRecognizer.from_transducer(
                    tokens=str(model_dir / "tokens.txt"),
                    encoder=_find_onnx_file(model_dir, "encoder"),
                    decoder=_find_onnx_file(model_dir, "decoder"),
                    joiner=_find_onnx_file(model_dir, "joiner"),
                    num_threads=4,
                    sample_rate=SAMPLE_RATE,
                    feature_dim=spec.feature_dim,
                    normalize_samples=True,
                    enable_endpoint_detection=True,
                    rule1_min_trailing_silence=2.6,
                    rule2_min_trailing_silence=1.1,
                    rule3_min_utterance_length=45.0,
                    decoding_method=spec.decoding_method,
                    max_active_paths=4,
                    model_type=spec.model_type,
                    provider="cpu",
                )
            return spec, self._sherpa_online[spec.key]

    def get_parakeet_cpu_recognizer(
        self,
        model_key: str = "parakeet-ctc-1.1b-int8",
    ) -> tuple[NeMoModelSpec, sherpa_onnx.OfflineRecognizer]:
        spec = resolve_spec(model_key)
        with self._lock:
            if spec.key not in self._sherpa_offline:
                model_dir = ensure_model_downloaded(spec)
                self._sherpa_offline[spec.key] = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
                    model=str(model_dir / "model.int8.onnx"),
                    tokens=str(model_dir / "tokens.txt"),
                    num_threads=4,
                    sample_rate=SAMPLE_RATE,
                    feature_dim=spec.feature_dim,
                    decoding_method="greedy_search",
                    provider="cpu",
                )
            return spec, self._sherpa_offline[spec.key]

    def get_parakeet_gpu_bundle(
        self,
        model_key: str = "parakeet-ctc-1.1b-gpu",
    ) -> tuple[NeMoModelSpec, _ParakeetGpuBundle]:
        spec = resolve_spec(model_key)
        with self._lock:
            if spec.key not in self._parakeet_gpu:
                model_dir = ensure_model_downloaded(spec)
                if hasattr(ort, "preload_dlls"):
                    try:
                        ort.preload_dlls(cuda=True, cudnn=True)
                    except Exception:
                        pass

                id2tok: Dict[int, str] = {}
                blank_id = 1024
                for line in (model_dir / "tokens.txt").read_text(encoding="utf-8").splitlines():
                    parts = line.rsplit(" ", 1)
                    if len(parts) == 2:
                        tok_str, tid_str = parts[0], int(parts[1])
                        id2tok[tid_str] = tok_str
                        if tok_str == "<blk>":
                            blank_id = tid_str

                opts = ort.SessionOptions()
                opts.log_severity_level = 3
                sess = ort.InferenceSession(
                    str(model_dir / "model.int8.onnx"),
                    sess_options=opts,
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                )
                active = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
                self._parakeet_gpu[spec.key] = _ParakeetGpuBundle(
                    session=sess, id2tok=id2tok, blank_id=blank_id, active_provider=active
                )
            return spec, self._parakeet_gpu[spec.key]

    def get_whisper_model(
        self,
        model_key: str = "whisper-large-v3-turbo",
    ) -> tuple[NeMoModelSpec, WhisperModel]:
        spec = resolve_spec(model_key)
        with self._lock:
            if spec.key not in self._whisper_models:
                if spec.whisper_device == "cuda":
                    _register_nvidia_dlls()
                try:
                    model = WhisperModel(
                        spec.whisper_model,
                        device=spec.whisper_device,
                        compute_type=spec.whisper_compute_type,
                        cpu_threads=4,
                        local_files_only=True,
                    )
                except Exception:
                    model = WhisperModel(
                        spec.whisper_model,
                        device=spec.whisper_device,
                        compute_type=spec.whisper_compute_type,
                        cpu_threads=4,
                        local_files_only=False,
                    )
                self._whisper_models[spec.key] = model
            return spec, self._whisper_models[spec.key]

    def transcribe_batch(self, model_key: str, audio_f32: np.ndarray) -> str:
        """One-shot batch decode strictly with hardcoded language='en'."""
        spec = resolve_spec(model_key)
        with self.get_model_lock(spec.key):
            if spec.backend == "parakeet_gpu":
                _, bundle = self.get_parakeet_gpu_bundle(spec.key)
                return bundle.decode_text(audio_f32)
            if spec.backend == "parakeet_cpu":
                _, rec = self.get_parakeet_cpu_recognizer(spec.key)
                s = rec.create_stream()
                s.accept_waveform(SAMPLE_RATE, audio_f32)
                rec.decode_stream(s)
                return s.result.text.strip()
            if spec.backend == "whisper_live":
                _, model = self.get_whisper_model(spec.key)
                segs, _ = model.transcribe(
                    audio_f32,
                    language="en",
                    task="transcribe",
                    beam_size=2,
                    vad_filter=False,
                    condition_on_previous_text=False,
                    no_speech_threshold=0.45,
                    log_prob_threshold=-1.0,
                    compression_ratio_threshold=2.4,
                    repetition_penalty=1.1,
                    no_repeat_ngram_size=3,
                )
                return " ".join(s.text.strip() for s in segs if getattr(s, "no_speech_prob", 0.0) <= 0.45).strip()
            if spec.backend == "nemotron_ort":
                _, model = self.get_nemotron_ort_model(spec.key)
                stream = model.create_stream("en")
                stream.accept_waveform(audio_f32)
                return stream.flush_snapshot(pad_seconds=spec.tail_silence_sec)["text"].strip()

            _, rec = self.get_sherpa_recognizer(spec.key)
            s = rec.create_stream()
            if spec.language_option:
                s.set_option("language", spec.language_option)
            s.accept_waveform(SAMPLE_RATE, audio_f32)
            s.accept_waveform(SAMPLE_RATE, np.zeros(int(spec.tail_silence_sec * SAMPLE_RATE), dtype=np.float32))
            s.input_finished()
            while rec.is_ready(s):
                rec.decode_stream(s)
            return _clean_text(rec.get_result(s))


class _AdaptiveBluetoothGain:
    """SNR-aware soft-AGC for Sherpa/Parakeet streaming frames (soft voices & BT HFP)."""

    def __init__(self, target_rms: float = 0.08, max_gain: float = 6.0) -> None:
        self._target_rms = target_rms
        self._max_gain = max_gain
        self._gain = 1.0

    def reset(self) -> None:
        self._gain = 1.0

    def process_voiced(
        self,
        samples_f32: np.ndarray,
        voiced: bool,
        frame_rms: float,
        noise_floor_rms: float,
    ) -> np.ndarray:
        """Apply smooth gain only when speech clearly exceeds background noise floor."""
        if voiced and frame_rms > max(0.0014, 2.2 * noise_floor_rms):
            desired = min(self._max_gain, max(1.0, self._target_rms / max(frame_rms, 1e-4)))
            alpha = 0.25 if desired < self._gain else 0.16
            self._gain = (1.0 - alpha) * self._gain + alpha * desired
        elif not voiced:
            self._gain = 0.85 * self._gain + 0.15 * 1.0

        if self._gain <= 1.05:
            return samples_f32
        return np.clip(samples_f32 * self._gain, -0.95, 0.95).astype(np.float32)


def _normalize_utterance_rms(audio_f32: np.ndarray, target_rms: float = 0.075, max_gain: float = 14.0) -> np.ndarray:
    """Bring quiet/distant utterances to consistent acoustic scale with soft-knee limiting."""
    if audio_f32.size == 0:
        return audio_f32
    rms = float(np.sqrt(np.mean(np.square(audio_f32))))
    if rms <= 0.0004 or rms >= 0.06:
        return audio_f32
    gain = min(max_gain, target_rms / rms)
    if gain <= 1.08:
        return audio_f32
    return (np.tanh((audio_f32 * gain) / 0.85) * 0.85).astype(np.float32)


class _WhisperLiveStreamer:
    """LocalAgreement-2 Whisper streaming buffer with word-timestamp sliding-window locking.

    Live partial updates only emit words confirmed across 2 consecutive decode steps
    (monotonic locked prefix per active utterance) using beam_size=2 and word_timestamps=True.
    - Normal sentences lock permanently on punctuation + >=0.55s margin or Silero speech_end.
    - Pause-less fast monologues lock earliest confirmed clauses at exact word.end boundaries
      once buffer >= 9.0s (~14+ confirmed words), preventing >18s drops and bounding GPU decode
      inside the ~300-330ms sweet spot on RTX 4060.
    """

    _NO_SPEECH_THRESH = 0.42
    _MIN_AVG_LOGPROB = -0.95
    _SAME_OUTPUT_THRESHOLD = 2
    _SLIDE_TRIGGER_SEC = 9.0
    _SLIDE_MIN_CONFIRMED = 14
    _SLIDE_KEEP_TAIL = 5
    _MAX_BUFFER_SEC = 16.0

    def __init__(self, step_sec: float = 0.36, min_window_sec: float = 0.36) -> None:
        self._step_samples = int(step_sec * SAMPLE_RATE)
        self._min_window_samples = int(min_window_sec * SAMPLE_RATE)
        self.reset()

    def configure(self, step_sec: float, min_window_sec: float) -> None:
        self._step_samples = int(step_sec * SAMPLE_RATE)
        self._min_window_samples = int(min_window_sec * SAMPLE_RATE)
        self.reset()

    def reset(self) -> None:
        self._frames_np = np.zeros(0, dtype=np.float32)
        self._unprocessed_samples = 0
        self._voiced_tail_samples = 0
        self._prev_hyp_words: List[str] = []
        self._locked_prefix_words: List[str] = []
        self._prev_out = ""
        self._same_count = 0
        self._last_live = ""

    def append_speech(self, audio_f32: np.ndarray, voiced: bool) -> None:
        if audio_f32.size == 0:
            return
        self._frames_np = np.concatenate((self._frames_np, audio_f32))
        self._unprocessed_samples += int(audio_f32.size)
        if voiced:
            self._voiced_tail_samples += int(audio_f32.size)

    def _slice_active(self) -> tuple[np.ndarray, float]:
        return self._frames_np, float(self._frames_np.size) / SAMPLE_RATE

    def _drop_committed_audio(self, seconds: float) -> None:
        drop_samples = min(self._frames_np.size, max(0, int(seconds * SAMPLE_RATE)))
        if drop_samples > 0:
            self._frames_np = self._frames_np[drop_samples:]

    def _clip_if_needed(self) -> None:
        total_sec = float(self._frames_np.size) / SAMPLE_RATE
        if total_sec > self._MAX_BUFFER_SEC:
            drop_samples = min(self._frames_np.size, int((total_sec - 4.0) * SAMPLE_RATE))
            if drop_samples > 0:
                self._frames_np = self._frames_np[drop_samples:]

    @staticmethod
    def _norm_word(word: str) -> str:
        return _WORD_NORM_RE.sub("", word.lower())

    def _advance_local_agreement(self, curr_words: List[str]) -> str:
        """Lock and return only the LocalAgreement-2 confirmed prefix for the active utterance."""
        if not curr_words:
            return " ".join(self._locked_prefix_words)

        if not self._prev_hyp_words:
            self._prev_hyp_words = curr_words
            return " ".join(self._locked_prefix_words)

        lcp_len = 0
        for w_prev, w_curr in zip(self._prev_hyp_words, curr_words):
            n_prev = self._norm_word(w_prev)
            n_curr = self._norm_word(w_curr)
            if not n_prev or not n_curr or n_prev != n_curr:
                break
            lcp_len += 1

        confirmed = curr_words[:lcp_len]
        locked_len = len(self._locked_prefix_words)
        if confirmed:
            if (
                lcp_len >= locked_len
                and all(
                    self._norm_word(confirmed[i]) == self._norm_word(self._locked_prefix_words[i])
                    for i in range(locked_len)
                )
            ):
                if lcp_len > locked_len:
                    self._locked_prefix_words.extend(confirmed[locked_len:])
            else:
                # Recover cleanly after an earlier contraction/rewrite:
                # 1) Prefer 2..3 word trailing anchor match anywhere in confirmed
                # 2) Fallback to 1-word tail anchor near the locked boundary
                # 3) Final fallback once confirmed extends clearly beyond locked_len
                conf_norms = [self._norm_word(w) for w in confirmed]
                locked_norms = [self._norm_word(w) for w in self._locked_prefix_words]
                anchored = False
                for anchor_len in range(min(3, locked_len, len(confirmed)), 1, -1):
                    tail = locked_norms[-anchor_len:]
                    match_end = -1
                    for start in range(len(conf_norms) - anchor_len, -1, -1):
                        if conf_norms[start : start + anchor_len] == tail:
                            match_end = start + anchor_len
                            break
                    if match_end != -1:
                        if match_end < len(confirmed):
                            self._locked_prefix_words.extend(confirmed[match_end:])
                        anchored = True
                        break
                if not anchored and locked_len >= 1:
                    last_norm = locked_norms[-1]
                    lo = max(0, locked_len - 2)
                    hi = min(len(conf_norms), locked_len + 1)
                    for idx in range(hi - 1, lo - 1, -1):
                        if conf_norms[idx] == last_norm:
                            if idx + 1 < len(confirmed):
                                self._locked_prefix_words.extend(confirmed[idx + 1 :])
                            anchored = True
                            break
                if not anchored and len(confirmed) >= locked_len + 2:
                    start_idx = locked_len
                    last_norm = locked_norms[-1]
                    while start_idx < len(confirmed) and (
                        conf_norms[start_idx] == last_norm
                        or (len(conf_norms[start_idx]) >= 1 and last_norm.endswith(conf_norms[start_idx]))
                    ):
                        start_idx += 1
                    self._locked_prefix_words.extend(confirmed[start_idx:])

        self._prev_hyp_words = curr_words
        return " ".join(self._locked_prefix_words)

    @staticmethod
    def _filter_segments(segments: Any, dur_sec: float, voiced_tail_sec: float) -> List[Any]:
        kept: List[Any] = []
        for seg in segments:
            if getattr(seg, "no_speech_prob", 0.0) > _WhisperLiveStreamer._NO_SPEECH_THRESH:
                continue
            avg_lp = float(getattr(seg, "avg_logprob", 0.0))
            if avg_lp < _WhisperLiveStreamer._MIN_AVG_LOGPROB:
                continue
            txt = seg.text.strip()
            if not txt:
                continue
            if _NON_ENGLISH_CHARS_RE.search(txt):
                continue
            low = txt.lower().strip()
            if low in _PHANTOM_SILENCE_PHRASES and (
                dur_sec < 1.8 or voiced_tail_sec < 0.45 or avg_lp < -0.35 or float(seg.start) > 0.4
            ):
                continue
            if ("sous-titrage" in low or "amara.org" in low) and avg_lp < -0.30:
                continue
            kept.append(seg)
        return kept

    def _transcribe_slice(
        self,
        model: WhisperModel,
        audio: np.ndarray,
        dur_sec: float,
    ) -> List[Any]:
        norm_audio = _normalize_utterance_rms(audio)
        segments, _ = model.transcribe(
            norm_audio,
            language="en",
            task="transcribe",
            beam_size=2,
            word_timestamps=True,
            vad_filter=False,
            no_speech_threshold=self._NO_SPEECH_THRESH,
            log_prob_threshold=-1.0,
            compression_ratio_threshold=2.4,
            condition_on_previous_text=False,
            repetition_penalty=1.1,
            no_repeat_ngram_size=3,
        )
        voiced_sec = float(self._voiced_tail_samples) / SAMPLE_RATE
        return self._filter_segments(segments, dur_sec, voiced_sec)

    @staticmethod
    def _last_seg_end(segs: List[Any], fallback_end: float) -> float:
        for seg in reversed(segs):
            words = getattr(seg, "words", None) or []
            if words:
                return float(words[-1].end)
        return fallback_end

    def _find_word_end_time(self, segs: List[Any], commit_words: List[str], dur: float) -> float:
        """Map a prefix of confirmed words to exact Whisper word.end timestamp."""
        target_chars = sum(len(self._norm_word(w)) for w in commit_words)
        if target_chars <= 0:
            return 0.0
        acc = 0
        matched_end = 0.0
        for seg in segs:
            for w in getattr(seg, "words", None) or []:
                nw = self._norm_word(getattr(w, "word", ""))
                if not nw:
                    continue
                acc += len(nw)
                matched_end = float(w.end)
                if acc >= target_chars:
                    return min(max(0.5, dur - 1.5), matched_end)
        return 0.0

    def is_clause_continuing(self) -> bool:
        """True when active unpunctuated live text ends on a continuation token."""
        if not self._prev_hyp_words:
            return False
        raw_last = self._prev_hyp_words[-1].strip()
        if raw_last.endswith((".", "?", "!")):
            return False
        return self._norm_word(raw_last) in _CLAUSE_CONTINUATION_WORDS

    def step(self, model: WhisperModel, tag: str) -> List[Dict[str, Any]]:
        active, dur = self._slice_active()
        if (
            self._unprocessed_samples < self._step_samples
            or active.size < self._min_window_samples
            or self._voiced_tail_samples < int(0.25 * SAMPLE_RATE)
        ):
            return []

        self._unprocessed_samples = 0
        segs = self._transcribe_slice(model, active, dur)
        events: List[Dict[str, Any]] = []
        if not segs:
            return events

        # Commit complete sentence segments only when clear right-context margin exists (>=0.55s),
        # trimming at the exact word.end timestamp so committed sentences are permanently locked.
        commit_upto = 0
        for idx, seg in enumerate(segs[:-1]):
            txt = seg.text.strip()
            if float(seg.end) <= dur - 0.55 and (txt.endswith((".", "?", "!")) or dur >= 12.0):
                commit_upto = idx + 1

        rem_segs = segs[commit_upto:]
        rem_full = " ".join(s.text.strip() for s in rem_segs if s.text.strip()).strip()
        committed_end_sec = 0.0

        if commit_upto > 0:
            committed_parts = [s.text.strip() for s in segs[:commit_upto] if s.text.strip()]
            fallback_end = max(float(s.end) for s in segs[:commit_upto])
            committed_end_sec = self._last_seg_end(segs[:commit_upto], fallback_end)
            if committed_parts and committed_end_sec > 0.0:
                joined = " ".join(committed_parts).strip()
                advance_sec = min(dur, committed_end_sec)
                self._drop_committed_audio(advance_sec)
                self._voiced_tail_samples = max(
                    0, int(max(0.0, dur - advance_sec) * SAMPLE_RATE)
                )
                self._locked_prefix_words = []
                self._prev_hyp_words = rem_full.split() if rem_full else []
                self._prev_out = ""
                self._same_count = 0
                self._last_live = ""
                print(f"[{tag}] final -> {joined!r}", flush=True)
                events.append({"type": "final", "text": joined})

        if rem_full:
            if rem_full.lower() == self._prev_out.lower():
                self._same_count += 1
            else:
                self._prev_out = rem_full
                self._same_count = 1

            raw_last_end = self._last_seg_end(rem_segs, float(rem_segs[-1].end))
            if commit_upto > 0:
                last_end = max(0.0, raw_last_end - committed_end_sec)
                dur_after_commit = float(self._frames_np.size) / SAMPLE_RATE
            else:
                last_end = raw_last_end
                dur_after_commit = dur

            if (
                self._same_count >= self._SAME_OUTPUT_THRESHOLD
                and last_end <= dur_after_commit - 0.65
                and rem_full.endswith((".", "?", "!"))
            ):
                self._drop_committed_audio(min(dur_after_commit, last_end))
                self._voiced_tail_samples = 0
                self._locked_prefix_words = []
                self._prev_hyp_words = []
                self._prev_out = ""
                self._same_count = 0
                self._last_live = ""
                print(f"[{tag}] final -> {rem_full!r}", flush=True)
                events.append({"type": "final", "text": rem_full})
            else:
                confirmed_live = self._advance_local_agreement(rem_full.split())
                # Continuous pause-less fast speech: slide window & lock confirmed clause prefix
                if (
                    commit_upto == 0
                    and dur_after_commit >= self._SLIDE_TRIGGER_SEC
                    and len(self._locked_prefix_words) >= self._SLIDE_MIN_CONFIRMED
                ):
                    commit_words = self._locked_prefix_words[: -self._SLIDE_KEEP_TAIL]
                    keep_words = self._locked_prefix_words[-self._SLIDE_KEEP_TAIL :]
                    slide_end = self._find_word_end_time(rem_segs, commit_words, dur_after_commit)
                    if slide_end >= 0.5:
                        clause_text = " ".join(commit_words).strip()
                        self._drop_committed_audio(slide_end)
                        self._voiced_tail_samples = max(
                            0, int(max(0.0, dur_after_commit - slide_end) * SAMPLE_RATE)
                        )
                        self._locked_prefix_words = list(keep_words)
                        self._prev_hyp_words = (
                            self._prev_hyp_words[len(commit_words) :]
                            if len(self._prev_hyp_words) > len(commit_words)
                            else list(keep_words)
                        )
                        self._prev_out = ""
                        self._same_count = 0
                        rem_live = " ".join(keep_words).strip()
                        self._last_live = rem_live
                        print(f"[{tag}] final -> {clause_text!r}", flush=True)
                        events.append({"type": "final", "text": clause_text})
                        if rem_live:
                            events.append({"type": "live", "text": rem_live})
                        return events

                if confirmed_live and confirmed_live != self._last_live:
                    self._last_live = confirmed_live
                    events.append({"type": "live", "text": confirmed_live})

        # Fallback flush if buffer still reaches hard limit without punctuation/agreement
        if float(self._frames_np.size) / SAMPLE_RATE > self._MAX_BUFFER_SEC and self._locked_prefix_words:
            lock_txt = " ".join(self._locked_prefix_words).strip()
            if lock_txt:
                print(f"[{tag}] final -> {lock_txt!r}", flush=True)
                events.append({"type": "final", "text": lock_txt})
            self._locked_prefix_words = []
            self._prev_hyp_words = []
            self._last_live = ""
            self._clip_if_needed()
            return events

        self._clip_if_needed()
        return events

    def finalize_utterance(self, model: WhisperModel, tag: str) -> List[Dict[str, Any]]:
        """Flush remaining voiced audio on Handy speech_end or stop, then reset cleanly."""
        events: List[Dict[str, Any]] = []
        active, dur = self._slice_active()
        voiced_sec = float(self._voiced_tail_samples) / SAMPLE_RATE
        rem_text = ""
        if active.size >= int(0.32 * SAMPLE_RATE) and voiced_sec >= 0.25:
            padded = np.concatenate((active, np.zeros(int(0.25 * SAMPLE_RATE), dtype=np.float32)))
            segs = self._transcribe_slice(model, padded, dur + 0.25)
            rem_text = " ".join(s.text.strip() for s in segs if s.text.strip()).strip()

        # Only fall back to confirmed LocalAgreement-2 prefix if padded endpoint decode came back empty/truncated
        if self._locked_prefix_words:
            locked_norms = [self._norm_word(w) for w in self._locked_prefix_words if self._norm_word(w)]
            rem_norms = [self._norm_word(w) for w in rem_text.split() if self._norm_word(w)]
            if locked_norms and (not rem_text or (len(locked_norms) >= 4 and len(rem_norms) < 2)):
                rem_text = " ".join(self._locked_prefix_words).strip()

        if rem_text:
            print(f"[{tag}] final -> {rem_text!r}", flush=True)
            events.append({"type": "final", "text": rem_text})
        elif self._last_live:
            events.append({"type": "live", "text": ""})
        self.reset()
        return events


class _ParakeetPhraseStreamer:
    """Streams Handy VAD-gated speech into Parakeet 1.1B CTC for live partials + endpoint final."""

    def __init__(self, step_sec: float = 0.60, min_window_sec: float = 0.70) -> None:
        self._step_samples = int(step_sec * SAMPLE_RATE)
        self._min_window_samples = int(min_window_sec * SAMPLE_RATE)
        self.reset()

    def configure(self, step_sec: float, min_window_sec: float) -> None:
        self._step_samples = int(step_sec * SAMPLE_RATE)
        self._min_window_samples = int(min_window_sec * SAMPLE_RATE)
        self.reset()

    def reset(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)
        self._unprocessed = 0
        self._voiced_samples = 0
        self._last_live = ""

    def append_speech(self, audio_f32: np.ndarray, voiced: bool) -> None:
        if audio_f32.size:
            self._buf = np.concatenate((self._buf, audio_f32))
            self._unprocessed += int(audio_f32.size)
            if voiced:
                self._voiced_samples += int(audio_f32.size)

    def step(self, decode_fn: Callable[[np.ndarray], str]) -> List[Dict[str, Any]]:
        if (
            self._unprocessed < self._step_samples
            or self._buf.size < self._min_window_samples
            or self._voiced_samples == 0
        ):
            return []
        self._unprocessed = 0
        if self._buf.size > int(16.0 * SAMPLE_RATE):
            txt = decode_fn(self._buf).strip()
            events: List[Dict[str, Any]] = []
            if txt:
                events.append({"type": "final", "text": txt})
            self.reset()
            return events
        txt = decode_fn(self._buf).strip()
        if txt and txt != self._last_live:
            self._last_live = txt
            return [{"type": "live", "text": txt}]
        return []

    def finalize_utterance(self, decode_fn: Callable[[np.ndarray], str], tag: str) -> List[Dict[str, Any]]:
        events: List[Dict[str, Any]] = []
        if self._buf.size >= int(0.18 * SAMPLE_RATE) and self._voiced_samples >= int(0.08 * SAMPLE_RATE):
            padded = np.concatenate((self._buf, np.zeros(int(0.25 * SAMPLE_RATE), dtype=np.float32)))
            txt = decode_fn(padded).strip()
            if txt:
                print(f"[{tag}] final -> {txt!r}", flush=True)
                events.append({"type": "final", "text": txt})
        elif self._last_live:
            events.append({"type": "live", "text": ""})
        self.reset()
        return events


RECOGNIZER_POOL = NeMoRecognizerPool()


class NeMoStreamingSession:
    """Unified streaming session uniting Handy Silero VAD, SNR AGC, WhisperLive Turbo, Nemotron & Parakeet."""

    def __init__(
        self,
        pool: NeMoRecognizerPool = RECOGNIZER_POOL,
        async_worker: bool = False,
        post_vad_sink: Optional[Callable[[np.ndarray], None]] = None,
    ) -> None:
        self._pool = pool
        self._async_worker = async_worker
        self._post_vad_sink = post_vad_sink
        self._session_lock = threading.Lock()
        self._model_key: str = DEFAULT_MODEL_KEY
        self._spec: Optional[NeMoModelSpec] = None

        # Post-GTCRN SmoothedVad: 64ms onset, 448ms pre-roll, 448ms energy-gated hangover
        self._vad = SmoothedVad(threshold=0.36, prefill_frames=14, hangover_frames=14, onset_frames=2)
        self._denoiser: Optional[sherpa_onnx.OnlineSpeechDenoiser] = self._pool.create_denoiser()
        self._agc = _AdaptiveBluetoothGain()

        self._ort_model: Optional[NemotronOrtStreamingModel] = None
        self._ort_stream: Optional[NemotronOrtStream] = None
        self._whisper_model: Optional[WhisperModel] = None
        self._whisper_live = _WhisperLiveStreamer()
        self._parakeet_fn: Optional[Callable[[np.ndarray], str]] = None
        self._parakeet_live = _ParakeetPhraseStreamer()
        self._sherpa_rec: Optional[sherpa_onnx.OnlineRecognizer] = None
        self._sherpa_stream: Any = None

        self._last_live_text = ""
        self._frame_count = 0

        self._work_lock = threading.Lock()
        self._work_event = threading.Event()
        self._pending_speech_end = False
        self._outbox_lock = threading.Lock()
        self._outbox: Deque[Dict[str, Any]] = deque()
        self._worker_stop = threading.Event()
        self._worker_idle = threading.Event()
        self._worker_idle.set()
        self._worker_thread: Optional[threading.Thread] = None

    def _create_sherpa_stream(self, spec: NeMoModelSpec, rec: sherpa_onnx.OnlineRecognizer) -> Any:
        st = rec.create_stream()
        if spec.language_option:
            st.set_option("language", spec.language_option)
        return st

    def warmup(self, model_key: Optional[str] = None) -> NeMoModelSpec:
        """Load selected model and reset Handy VAD + streaming state."""
        self.close()
        with self._session_lock:
            chosen_key = model_key or self._model_key
            spec = resolve_spec(chosen_key)
            self._model_key = spec.key
            self._spec = spec
            self._last_live_text = ""
            self._frame_count = 0
            self._vad.reset()
            self._agc.reset()
            if self._denoiser is not None:
                try:
                    self._denoiser.reset()
                except Exception:
                    pass

            self._ort_model = None
            self._ort_stream = None
            self._whisper_model = None
            self._parakeet_fn = None
            self._sherpa_rec = None
            self._sherpa_stream = None
            self._pending_speech_end = False
            with self._outbox_lock:
                self._outbox.clear()

            if spec.backend == "nemotron_ort":
                spec, model = self._pool.get_nemotron_ort_model(spec.key)
                self._ort_model = model
                self._ort_stream = model.create_stream("en")
            elif spec.backend == "whisper_live":
                spec, w_model = self._pool.get_whisper_model(spec.key)
                self._whisper_model = w_model
                self._whisper_live.configure(spec.step_sec, spec.min_window_sec)
            elif spec.backend == "parakeet_gpu":
                spec, bundle = self._pool.get_parakeet_gpu_bundle(spec.key)
                self._parakeet_fn = bundle.decode_text
                self._parakeet_live.configure(spec.step_sec, spec.min_window_sec)
            elif spec.backend == "parakeet_cpu":
                spec, rec = self._pool.get_parakeet_cpu_recognizer(spec.key)

                def _decode_cpu(aud: np.ndarray) -> str:
                    st = rec.create_stream()
                    st.accept_waveform(SAMPLE_RATE, aud)
                    rec.decode_stream(st)
                    return st.result.text.strip()

                self._parakeet_fn = _decode_cpu
                self._parakeet_live.configure(spec.step_sec, spec.min_window_sec)
            else:
                spec, recognizer = self._pool.get_sherpa_recognizer(spec.key)
                self._sherpa_rec = recognizer
                self._sherpa_stream = self._create_sherpa_stream(spec, recognizer)

            if self._async_worker and spec.backend in ("whisper_live", "parakeet_cpu", "parakeet_gpu"):
                self._start_worker()
            return spec

    def _start_worker(self) -> None:
        self._worker_stop.clear()
        self._work_event.clear()
        self._worker_idle.set()
        self._worker_thread = threading.Thread(target=self._worker_loop, daemon=True)
        self._worker_thread.start()

    def close(self) -> None:
        self._worker_stop.set()
        self._work_event.set()
        if self._worker_thread is not None:
            self._worker_thread.join(timeout=2.0)
            self._worker_thread = None

    def pop_events(self) -> List[Dict[str, Any]]:
        with self._outbox_lock:
            if not self._outbox:
                return []
            evts = list(self._outbox)
            self._outbox.clear()
            return evts

    def _enqueue_events(self, events: List[Dict[str, Any]]) -> None:
        if not events:
            return
        with self._outbox_lock:
            self._outbox.extend(events)

    def _worker_loop(self) -> None:
        while not self._worker_stop.is_set():
            self._work_event.wait(timeout=0.06)
            self._work_event.clear()
            if self._worker_stop.is_set():
                break
            self._worker_idle.clear()
            try:
                self._enqueue_events(self._run_chunk_decode(force_end=False))
            except Exception as exc:
                self._enqueue_events([{"type": "error", "message": f"ASR worker error: {exc}", "recoverable": True}])
            finally:
                self._worker_idle.set()

    def _ensure_backend(self) -> NeMoModelSpec:
        if self._spec is None:
            self.warmup(self._model_key)
        assert self._spec is not None
        return self._spec

    def _run_chunk_decode(self, force_end: bool = False) -> List[Dict[str, Any]]:
        spec = self._ensure_backend()
        events: List[Dict[str, Any]] = []
        with self._work_lock:
            do_end = self._pending_speech_end or force_end
            self._pending_speech_end = False

        with self._pool.get_model_lock(spec.key):
            if spec.backend == "whisper_live":
                assert self._whisper_model is not None
                with self._work_lock:
                    if do_end:
                        events.extend(self._whisper_live.finalize_utterance(self._whisper_model, spec.key))
                        self._vad.set_clause_continuation(False)
                    else:
                        events.extend(self._whisper_live.step(self._whisper_model, spec.key))
                        self._vad.set_clause_continuation(self._whisper_live.is_clause_continuing())
            elif spec.backend in ("parakeet_gpu", "parakeet_cpu"):
                assert self._parakeet_fn is not None
                with self._work_lock:
                    if do_end:
                        events.extend(self._parakeet_live.finalize_utterance(self._parakeet_fn, spec.key))
                    else:
                        events.extend(self._parakeet_live.step(self._parakeet_fn))
        return events

    def _feed_nemotron_ort(self, vad_steps: List[Any], spec: NeMoModelSpec) -> List[Dict[str, Any]]:
        assert self._ort_model is not None and self._ort_stream is not None
        events: List[Dict[str, Any]] = []
        with self._pool.get_model_lock(spec.key):
            for st in vad_steps:
                if st.speech_audio is not None and st.speech_audio.size > 0:
                    scaled = self._agc.process_voiced(st.speech_audio, st.voiced, st.frame_rms, st.noise_floor_rms)
                    if self._post_vad_sink is not None:
                        self._post_vad_sink(scaled)
                    self._ort_stream.accept_waveform(scaled)
                    live = self._ort_stream.text()
                    if live != self._last_live_text:
                        self._last_live_text = live
                        events.append({"type": "live", "text": live})
                if st.event == "speech_end":
                    snap = self._ort_stream.flush_snapshot(pad_seconds=spec.tail_silence_sec)
                    final_txt = snap["text"].strip()
                    if final_txt:
                        print(f"[nemotron-ort:{spec.key}] final -> {final_txt!r}", flush=True)
                        events.append({"type": "final", "text": final_txt})
                    elif self._last_live_text:
                        events.append({"type": "live", "text": ""})
                    self._ort_stream = self._ort_model.create_stream("en")
                    self._last_live_text = ""
        return events

    def _feed_sherpa_online(self, vad_steps: List[Any], spec: NeMoModelSpec) -> List[Dict[str, Any]]:
        assert self._sherpa_rec is not None and self._sherpa_stream is not None
        events: List[Dict[str, Any]] = []
        rec = self._sherpa_rec
        stream = self._sherpa_stream
        with self._pool.get_model_lock(spec.key):
            for st in vad_steps:
                if st.speech_audio is not None and st.speech_audio.size > 0:
                    scaled = self._agc.process_voiced(st.speech_audio, st.voiced, st.frame_rms, st.noise_floor_rms)
                    if self._post_vad_sink is not None:
                        self._post_vad_sink(scaled)
                    stream.accept_waveform(SAMPLE_RATE, scaled)
                    while rec.is_ready(stream):
                        rec.decode_stream(stream)
                    live = _clean_text(rec.get_result(stream))
                    if live != self._last_live_text:
                        self._last_live_text = live
                        events.append({"type": "live", "text": live})
                if st.event == "speech_end" or rec.is_endpoint(stream):
                    tail = np.zeros(int(spec.tail_silence_sec * SAMPLE_RATE), dtype=np.float32)
                    stream.accept_waveform(SAMPLE_RATE, tail)
                    stream.input_finished()
                    while rec.is_ready(stream):
                        rec.decode_stream(stream)
                    final_txt = _clean_text(rec.get_result(stream))
                    if final_txt:
                        print(f"[nemo:{spec.key}] final -> {final_txt!r}", flush=True)
                        events.append({"type": "final", "text": final_txt})
                    elif self._last_live_text:
                        events.append({"type": "live", "text": ""})
                    self._sherpa_stream = self._create_sherpa_stream(spec, rec)
                    stream = self._sherpa_stream
                    self._last_live_text = ""
        return events

    def process_pcm16_bytes(self, pcm_bytes: bytes) -> List[Dict[str, Any]]:
        """Run raw un-amplified little-endian PCM16 through Handy Silero VAD, then SNR-gated AGC."""
        aligned_len = (len(pcm_bytes) // 2) * 2
        if aligned_len <= 0:
            return []
        samples_i16 = np.frombuffer(pcm_bytes[:aligned_len], dtype=np.dtype("<i2"))
        if samples_i16.size == 0:
            return []

        with self._session_lock:
            raw_f32 = samples_i16.astype(np.float32) / 32768.0
            raw_rms = float(np.sqrt(np.mean(np.square(raw_f32))))
            self._frame_count += 1

            spec = self._ensure_backend()
            events: List[Dict[str, Any]] = []
            if self._frame_count % (1 if samples_i16.size >= 1000 else 2) == 0:
                events.append({"type": "level", "rms": round(raw_rms, 4), "level": round(min(1.0, raw_rms * 14.0), 3)})

            vad_in_f32 = raw_f32
            if self._denoiser is not None:
                try:
                    den_out = self._denoiser.run(raw_f32, SAMPLE_RATE)
                    vad_in_f32 = np.asarray(den_out.samples, dtype=np.float32)
                except Exception:
                    vad_in_f32 = raw_f32

            vad_steps = self._vad.push_audio(vad_in_f32)
            if spec.backend == "nemotron_ort":
                events.extend(self._feed_nemotron_ort(vad_steps, spec))
                return events
            if spec.backend == "sherpa":
                events.extend(self._feed_sherpa_online(vad_steps, spec))
                return events

            should_wake = False
            with self._work_lock:
                for st in vad_steps:
                    if st.speech_audio is not None and st.speech_audio.size > 0:
                        if spec.backend == "whisper_live":
                            # Whisper receives clean GTCRN-denoised speech normalized per-utterance
                            if self._post_vad_sink is not None:
                                self._post_vad_sink(st.speech_audio)
                            self._whisper_live.append_speech(st.speech_audio, voiced=st.voiced)
                        else:
                            scaled = self._agc.process_voiced(st.speech_audio, st.voiced, st.frame_rms, st.noise_floor_rms)
                            if self._post_vad_sink is not None:
                                self._post_vad_sink(scaled)
                            self._parakeet_live.append_speech(scaled, voiced=st.voiced)
                        should_wake = True
                    if st.event == "speech_end":
                        self._pending_speech_end = True
                        should_wake = True

            if self._async_worker:
                if should_wake:
                    self._work_event.set()
                events.extend(self.pop_events())
            elif should_wake:
                events.extend(self._run_chunk_decode(force_end=False))
            return events

    def flush(self) -> List[Dict[str, Any]]:
        """Flush Handy VAD hangover buffer and decode final words cleanly."""
        with self._session_lock:
            if self._spec is None:
                return []
            spec = self._spec
            vad_steps = []
            if self._denoiser is not None:
                try:
                    tail_den = np.asarray(self._denoiser.flush().samples, dtype=np.float32)
                    if tail_den.size > 0:
                        vad_steps.extend(self._vad.push_audio(tail_den))
                    self._denoiser.reset()
                except Exception:
                    pass
            vad_steps.extend(self._vad.flush())
            events: List[Dict[str, Any]] = []

            if spec.backend == "nemotron_ort":
                assert self._ort_model is not None and self._ort_stream is not None
                with self._pool.get_model_lock(spec.key):
                    for st in vad_steps:
                        if st.speech_audio is not None and st.speech_audio.size > 0:
                            self._ort_stream.accept_waveform(st.speech_audio)
                    snap = self._ort_stream.flush_snapshot(pad_seconds=max(spec.tail_silence_sec, 0.80))
                    txt = snap["text"].strip()
                    if txt:
                        print(f"[nemotron-ort:{spec.key}] flush -> {txt!r}", flush=True)
                        events.append({"type": "final", "text": txt})
                    else:
                        events.append({"type": "live", "text": ""})
                    self._ort_stream = self._ort_model.create_stream("en")
                    self._last_live_text = ""
                self._vad.reset()
                return events

            if spec.backend == "sherpa":
                assert self._sherpa_rec is not None and self._sherpa_stream is not None
                with self._pool.get_model_lock(spec.key):
                    for st in vad_steps:
                        if st.speech_audio is not None and st.speech_audio.size > 0:
                            self._sherpa_stream.accept_waveform(SAMPLE_RATE, st.speech_audio)
                    tail = np.zeros(int(spec.tail_silence_sec * SAMPLE_RATE), dtype=np.float32)
                    self._sherpa_stream.accept_waveform(SAMPLE_RATE, tail)
                    self._sherpa_stream.input_finished()
                    while self._sherpa_rec.is_ready(self._sherpa_stream):
                        self._sherpa_rec.decode_stream(self._sherpa_stream)
                    txt = _clean_text(self._sherpa_rec.get_result(self._sherpa_stream))
                    if txt:
                        print(f"[nemo:{spec.key}] flush -> {txt!r}", flush=True)
                        events.append({"type": "final", "text": txt})
                    else:
                        events.append({"type": "live", "text": ""})
                    self._sherpa_stream = self._create_sherpa_stream(spec, self._sherpa_rec)
                    self._last_live_text = ""
                self._vad.reset()
                return events

            with self._work_lock:
                for st in vad_steps:
                    if st.speech_audio is not None and st.speech_audio.size > 0:
                        if spec.backend == "whisper_live":
                            self._whisper_live.append_speech(st.speech_audio, voiced=st.voiced)
                        else:
                            self._parakeet_live.append_speech(st.speech_audio, voiced=st.voiced)
                self._pending_speech_end = True

            if self._async_worker:
                self._worker_idle.wait(timeout=4.0)
                events.extend(self.pop_events())
            events.extend(self._run_chunk_decode(force_end=True))
            self._vad.reset()
            return events
