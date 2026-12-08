"""100% local zero-rewrite live streaming ASR: NVIDIA Nemotron, Faster-Whisper LocalAgreement, and Parakeet 1.1B CTC (CPU & CUDA GPU)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import re
import threading
from typing import Any, Callable, Dict, List, Optional
import urllib.request

from faster_whisper import WhisperModel
import numpy as np
import onnxruntime as ort
import sherpa_onnx
import torch

SAMPLE_RATE = 16000
MODELS_ROOT = Path(__file__).resolve().parent / "models"

_LANG_TAG_RE = re.compile(r"^\s*<[A-Za-z]{2,3}(?:-[A-Za-z]{2,4})?>\s*")
_WORD_NORM_RE = re.compile(r"[^a-z0-9']+")

_MEL_LOCK = threading.Lock()
_MEL_FB: Optional[torch.Tensor] = None
_MEL_WIN: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class NeMoModelSpec:
    """Configuration for a local live streaming ASR model."""

    key: str
    label: str
    backend: str  # "sherpa" | "whisper_la" | "parakeet_cpu_la" | "parakeet_gpu_la"
    streaming_strategy: str  # "native_streaming" | "chunk_local_agreement" | "batch"
    device_label: str = "CPU"
    repo_id: str = ""
    dir_name: str = ""
    feature_dim: int = 128
    model_type: str = ""
    decoding_method: str = "modified_beam_search"
    language_option: str = ""
    tail_silence_sec: float = 0.65
    whisper_model: str = ""
    whisper_device: str = "cpu"
    whisper_compute_type: str = "int8"
    step_sec: float = 0.65
    min_window_sec: float = 0.90
    required_files: tuple[str, ...] = ()


MODEL_SPECS: Dict[str, NeMoModelSpec] = {
    "nemotron-3.5-320ms": NeMoModelSpec(
        key="nemotron-3.5-320ms",
        label="NVIDIA Nemotron 3.5 Streaming 0.6B (320ms Native Live, CPU)",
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
    "parakeet-ctc-1.1b-gpu": NeMoModelSpec(
        key="parakeet-ctc-1.1b-gpu",
        label="NVIDIA Parakeet 1.1B CTC INT8 (Chunk LocalAgreement, RTX 4060 GPU)",
        backend="parakeet_gpu_la",
        streaming_strategy="chunk_local_agreement",
        device_label="GPU (CUDA)",
        repo_id="runanywhere/sherpa-onnx-nemo-parakeet-ctc-1.1b-int8",
        dir_name="sherpa-onnx-nemo-parakeet-ctc-1.1b-int8",
        feature_dim=80,
        step_sec=0.80,
        min_window_sec=0.95,
        required_files=("tokens.txt", "model.int8.onnx"),
    ),
    "parakeet-ctc-1.1b-int8": NeMoModelSpec(
        key="parakeet-ctc-1.1b-int8",
        label="NVIDIA Parakeet 1.1B CTC INT8 (Chunk LocalAgreement, CPU)",
        backend="parakeet_cpu_la",
        streaming_strategy="chunk_local_agreement",
        device_label="CPU",
        repo_id="runanywhere/sherpa-onnx-nemo-parakeet-ctc-1.1b-int8",
        dir_name="sherpa-onnx-nemo-parakeet-ctc-1.1b-int8",
        feature_dim=80,
        step_sec=0.80,
        min_window_sec=0.95,
        required_files=("tokens.txt", "model.int8.onnx"),
    ),
    "whisper-large-v3-turbo": NeMoModelSpec(
        key="whisper-large-v3-turbo",
        label="Whisper large-v3-turbo LocalAgreement (RTX 4060 GPU FP16)",
        backend="whisper_la",
        streaming_strategy="chunk_local_agreement",
        device_label="GPU (CUDA FP16)",
        whisper_model="large-v3-turbo",
        whisper_device="cuda",
        whisper_compute_type="float16",
        step_sec=0.55,
        min_window_sec=0.80,
    ),
    "whisper-la-base": NeMoModelSpec(
        key="whisper-la-base",
        label="Whisper base.en LocalAgreement (Chunk Append-Only, CPU)",
        backend="whisper_la",
        streaming_strategy="chunk_local_agreement",
        device_label="CPU",
        whisper_model="base.en",
        step_sec=0.65,
        min_window_sec=0.90,
    ),
    "nemotron-160ms": NeMoModelSpec(
        key="nemotron-160ms",
        label="NVIDIA Nemotron Speech EN 0.6B (160ms Native Live, CPU)",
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
        label="NVIDIA NeMo FastConformer EN 80ms (Native Live, CPU)",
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
DEFAULT_MODEL_KEY = "nemotron-3.5-320ms"


def _find_onnx_file(model_dir: Path, stem: str) -> str:
    """Resolve int8 or fp32 ONNX artifact inside a NeMo sherpa-onnx directory."""
    for candidate in (f"{stem}.int8.onnx", f"{stem}.onnx"):
        path = model_dir / candidate
        if path.is_file():
            return str(path)
    raise FileNotFoundError(f"Missing {stem}.int8.onnx or {stem}.onnx in {model_dir}")


def _clean_text(text: str) -> str:
    """Strip leading Nemotron language tags such as '<en>' and normalize whitespace."""
    return _LANG_TAG_RE.sub("", text).strip()


def _norm_word(word: str) -> str:
    """Normalize a word token for LocalAgreement matching across punctuation updates."""
    return _WORD_NORM_RE.sub("", word.strip().lower())


def resolve_spec(model_key: Optional[str]) -> NeMoModelSpec:
    if model_key and model_key in MODEL_SPECS:
        return MODEL_SPECS[model_key]
    return MODEL_SPECS[DEFAULT_MODEL_KEY]


def ensure_model_downloaded(spec: NeMoModelSpec) -> Path:
    """Return the local model directory, downloading missing files from Hugging Face if needed."""
    target_dir = MODELS_ROOT / spec.dir_name
    target_dir.mkdir(parents=True, exist_ok=True)
    hf_base = f"https://huggingface.co/{spec.repo_id}/resolve/main"

    for filename in spec.required_files:
        dest = target_dir / filename
        if dest.is_file() and dest.stat().st_size > 0:
            continue
        req = urllib.request.Request(
            f"{hf_base}/{filename}",
            headers={"User-Agent": "Mozilla/5.0"},
        )
        with urllib.request.urlopen(req, timeout=600) as resp, dest.open("wb") as out:
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
    return target_dir


def _nemo_log_mel_features(audio_f32: np.ndarray) -> np.ndarray:
    """Compute 80-dim NeMo per-feature normalized log-Mel spectrogram matching Parakeet CTC."""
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


def _tokens_to_timed_words(
    tokens: List[str],
    timestamps: List[float],
    frame_sec: float = 0.08,
) -> List[tuple[str, float, float]]:
    """Group CTC SentencePiece subword tokens and timestamps into word-level tuples."""
    words: List[tuple[str, float, float]] = []
    cur_text = ""
    cur_start = 0.0
    cur_end = 0.0
    for tok, ts in zip(tokens, timestamps):
        starts_word = tok.startswith(" ") or tok.startswith("\u2581")
        clean = tok.replace("\u2581", " ").strip()
        if not clean:
            continue
        if starts_word or not cur_text:
            if cur_text:
                words.append((cur_text, cur_start, cur_end))
            cur_text = clean
            cur_start = float(ts)
            cur_end = float(ts) + frame_sec
        else:
            cur_text += clean
            cur_end = float(ts) + frame_sec
    if cur_text:
        words.append((cur_text, cur_start, cur_end))
    return words


@dataclass
class _ParakeetGpuBundle:
    """Loaded onnxruntime-gpu session and token table for Parakeet 1.1B CTC."""

    session: ort.InferenceSession
    id2tok: Dict[int, str]
    blank_id: int
    active_provider: str

    def decode_timed_words(self, audio_f32: np.ndarray) -> List[tuple[str, float, float]]:
        feat = _nemo_log_mel_features(audio_f32)
        lengths = np.array([feat.shape[2]], dtype=np.int64)
        logprobs = self.session.run(None, {"audio_signal": feat, "length": lengths})[0]
        ids = np.argmax(logprobs[0], axis=-1)

        tokens: List[str] = []
        timestamps: List[float] = []
        prev = self.blank_id
        for frame_idx, tok_id in enumerate(ids):
            tid = int(tok_id)
            if tid != self.blank_id and tid != prev:
                tok = self.id2tok.get(tid, "")
                if tok:
                    tokens.append(tok)
                    timestamps.append(frame_idx * 0.08)
            prev = tid
        return _tokens_to_timed_words(tokens, timestamps)


_NVIDIA_DLL_HANDLES: List[Any] = []


def _register_nvidia_dlls() -> None:
    """Ensure pip-installed NVIDIA CUDA DLL directories are visible to CTranslate2 on Windows."""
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


class NeMoRecognizerPool:
    """Thread-safe singleton cache for sherpa-onnx, faster-whisper, and ORT-GPU models."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._infer_lock = threading.Lock()
        self._sherpa_online: Dict[str, sherpa_onnx.OnlineRecognizer] = {}
        self._sherpa_offline: Dict[str, sherpa_onnx.OfflineRecognizer] = {}
        self._parakeet_gpu: Dict[str, _ParakeetGpuBundle] = {}
        self._whisper_models: Dict[str, WhisperModel] = {}

    def get_sherpa_recognizer(
        self,
        model_key: Optional[str] = None,
    ) -> tuple[NeMoModelSpec, sherpa_onnx.OnlineRecognizer]:
        spec = resolve_spec(model_key)
        with self._lock:
            if spec.key not in self._sherpa_online:
                model_dir = ensure_model_downloaded(spec)
                tokens = model_dir / "tokens.txt"
                if not tokens.is_file():
                    raise FileNotFoundError(f"Missing tokens.txt in {model_dir}")

                self._sherpa_online[spec.key] = sherpa_onnx.OnlineRecognizer.from_transducer(
                    tokens=str(tokens),
                    encoder=_find_onnx_file(model_dir, "encoder"),
                    decoder=_find_onnx_file(model_dir, "decoder"),
                    joiner=_find_onnx_file(model_dir, "joiner"),
                    num_threads=4,
                    sample_rate=SAMPLE_RATE,
                    feature_dim=spec.feature_dim,
                    normalize_samples=True,
                    enable_endpoint_detection=True,
                    rule1_min_trailing_silence=2.8,
                    rule2_min_trailing_silence=1.2,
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
                active_provider = sess.get_providers()[0] if sess.get_providers() else "CPUExecutionProvider"
                self._parakeet_gpu[spec.key] = _ParakeetGpuBundle(
                    session=sess,
                    id2tok=id2tok,
                    blank_id=blank_id,
                    active_provider=active_provider,
                )
            return spec, self._parakeet_gpu[spec.key]

    def get_whisper_model(
        self,
        model_key: str = "whisper-la-base",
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
        """Run one-shot batch/full-utterance transcription for fair offline comparison."""
        spec = resolve_spec(model_key)
        with self._infer_lock:
            if spec.backend == "parakeet_gpu_la":
                _, bundle = self.get_parakeet_gpu_bundle(spec.key)
                return " ".join(w[0] for w in bundle.decode_timed_words(audio_f32)).strip()
            if spec.backend == "parakeet_cpu_la":
                _, rec = self.get_parakeet_cpu_recognizer(spec.key)
                s = rec.create_stream()
                s.accept_waveform(SAMPLE_RATE, audio_f32)
                rec.decode_stream(s)
                return s.result.text.strip()
            if spec.backend == "whisper_la":
                _, model = self.get_whisper_model(spec.key)
                segs, _ = model.transcribe(
                    audio_f32,
                    language="en",
                    beam_size=2,
                    vad_filter=False,
                    condition_on_previous_text=False,
                )
                return " ".join(seg.text.strip() for seg in segs).strip()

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

    @property
    def infer_lock(self) -> threading.Lock:
        return self._infer_lock


RECOGNIZER_POOL = NeMoRecognizerPool()

TimedWordExtractor = Callable[[np.ndarray, Optional[str]], List[tuple[str, float, float]]]


def _whisper_word_extractor(model: WhisperModel) -> TimedWordExtractor:
    def _extract(audio: np.ndarray, initial_prompt: Optional[str]) -> List[tuple[str, float, float]]:
        segments, _ = model.transcribe(
            audio,
            language="en",
            beam_size=2,
            vad_filter=False,
            word_timestamps=True,
            condition_on_previous_text=False,
            no_speech_threshold=0.65,
            initial_prompt=initial_prompt,
        )
        words: List[tuple[str, float, float]] = []
        for seg in segments:
            if getattr(seg, "no_speech_prob", 0.0) > 0.85:
                continue
            if seg.words:
                for wd in seg.words:
                    txt = wd.word.strip()
                    if txt:
                        words.append((txt, float(wd.start), float(wd.end)))
        return words

    return _extract


def _parakeet_cpu_extractor(rec: sherpa_onnx.OfflineRecognizer) -> TimedWordExtractor:
    def _extract(audio: np.ndarray, _initial_prompt: Optional[str]) -> List[tuple[str, float, float]]:
        s = rec.create_stream()
        s.accept_waveform(SAMPLE_RATE, audio)
        rec.decode_stream(s)
        return _tokens_to_timed_words(list(s.result.tokens), list(s.result.timestamps))

    return _extract


def _parakeet_gpu_extractor(bundle: _ParakeetGpuBundle) -> TimedWordExtractor:
    def _extract(audio: np.ndarray, _initial_prompt: Optional[str]) -> List[tuple[str, float, float]]:
        return bundle.decode_timed_words(audio)

    return _extract


class _ChunkLocalAgreementBuffer:
    """Append-only LocalAgreement-2 streaming driver shared across chunked models."""

    _MAX_BUFFER_SAMPLES = int(14.0 * SAMPLE_RATE)
    _SILENCE_FLUSH_SAMPLES = int(1.15 * SAMPLE_RATE)
    _SPEECH_RMS_THRESHOLD = 0.0018

    def __init__(
        self,
        tag: str = "chunk-la",
        step_sec: float = 0.65,
        min_window_sec: float = 0.90,
    ) -> None:
        self._tag = tag
        self._step_samples = int(step_sec * SAMPLE_RATE)
        self._min_window_samples = int(min_window_sec * SAMPLE_RATE)
        self.reset()

    def configure(self, tag: str, step_sec: float, min_window_sec: float) -> None:
        self._tag = tag
        self._step_samples = int(step_sec * SAMPLE_RATE)
        self._min_window_samples = int(min_window_sec * SAMPLE_RATE)
        self.reset()

    def reset(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)
        self._unprocessed_samples = 0
        self._silent_samples = 0
        self._speech_seen = False
        self._prev_words: List[tuple[str, float, float]] = []
        self._committed_norm: List[str] = []
        self._committed_words: List[str] = []
        self._committed_end_sec: float = 0.0
        self._pre_buf_prompt: List[str] = []

    @staticmethod
    def _find_tail_start(
        curr: List[tuple[str, float, float]],
        committed_norm: List[str],
        committed_end_sec: float = 0.0,
    ) -> int:
        """Locate the index in curr immediately after already-committed words."""
        n_comm = len(committed_norm)
        if n_comm == 0:
            return 0

        curr_norm = [_norm_word(w[0]) for w in curr]
        if len(curr_norm) >= n_comm and curr_norm[:n_comm] == committed_norm:
            return n_comm

        # Exact character-stream match handles split/merged words (e.g. "a synchronous" <-> "asynchronous").
        target_chars = "".join(committed_norm)
        if target_chars:
            acc = ""
            for idx, tok in enumerate(curr_norm):
                acc += tok
                if acc == target_chars:
                    return idx + 1
                if len(acc) > len(target_chars):
                    break

        if n_comm >= 2:
            anchor = committed_norm[-2:]
            lo = max(0, n_comm - 4)
            hi = min(len(curr_norm) - 1, n_comm + 4)
            for idx in range(lo, hi):
                if curr_norm[idx : idx + 2] == anchor:
                    return idx + 2

        if committed_end_sec > 0.0:
            for idx, (_txt, s_t, e_t) in enumerate(curr):
                mid = 0.5 * (s_t + e_t)
                if mid > committed_end_sec + 0.02:
                    return idx
            return len(curr)

        return min(n_comm, len(curr))

    def _emit_final(self, words: List[str]) -> Optional[Dict[str, Any]]:
        if not words:
            return None
        text = " ".join(words).strip()
        if not text:
            return None
        self._committed_words.extend(words)
        print(f"[{self._tag}] final -> {text!r}", flush=True)
        return {"type": "final", "text": text}

    def _prompt_text(self) -> Optional[str]:
        if not self._pre_buf_prompt:
            return None
        return " ".join(self._pre_buf_prompt[-12:])

    def feed(
        self,
        samples_f32: np.ndarray,
        rms: float,
        extract_fn: TimedWordExtractor,
    ) -> List[Dict[str, Any]]:
        self._buf = np.concatenate([self._buf, samples_f32])
        self._unprocessed_samples += len(samples_f32)

        if rms >= self._SPEECH_RMS_THRESHOLD:
            self._speech_seen = True
            self._silent_samples = 0
        elif self._speech_seen:
            self._silent_samples += len(samples_f32)
        else:
            max_idle = int(0.5 * SAMPLE_RATE)
            if len(self._buf) > max_idle:
                self._buf = self._buf[-max_idle:]
            return []

        events: List[Dict[str, Any]] = []

        if self._speech_seen and self._silent_samples >= self._SILENCE_FLUSH_SAMPLES:
            events.extend(self.flush(extract_fn))
            return events

        if (
            self._unprocessed_samples < self._step_samples
            or len(self._buf) < self._min_window_samples
        ):
            return events

        self._unprocessed_samples = 0
        curr = extract_fn(self._buf, self._prompt_text())

        prev_tail = self._prev_words[
            self._find_tail_start(self._prev_words, self._committed_norm, self._committed_end_sec) :
        ]
        tail_start = self._find_tail_start(curr, self._committed_norm, self._committed_end_sec)
        curr_tail = curr[tail_start:]

        lcp = 0
        for a, b in zip(prev_tail, curr_tail):
            na, nb = _norm_word(a[0]), _norm_word(b[0])
            if na and na == nb:
                lcp += 1
            else:
                break

        if lcp > 0:
            confirmed_items = curr_tail[:lcp]
            confirmed = [w[0] for w in confirmed_items]
            for word in confirmed:
                nw = _norm_word(word)
                self._committed_norm.append(nw if nw else word.lower())
            self._committed_end_sec = max(self._committed_end_sec, confirmed_items[-1][2])
            evt = self._emit_final(confirmed)
            if evt:
                events.append(evt)
            tail_start += lcp

        self._prev_words = curr

        if len(self._buf) >= self._MAX_BUFFER_SAMPLES and tail_start >= 4:
            cut_sec = curr[tail_start - 1][2]
            cut_idx = min(len(self._buf), int(cut_sec * SAMPLE_RATE))
            if cut_idx > 0:
                self._buf = self._buf[cut_idx:]
                self._prev_words = [
                    (txt, max(0.0, s - cut_sec), max(0.0, e - cut_sec))
                    for (txt, s, e) in curr[tail_start:]
                ]
                self._pre_buf_prompt.extend(self._committed_words)
                self._pre_buf_prompt = self._pre_buf_prompt[-16:]
                self._committed_words = []
                self._committed_norm = []
                self._committed_end_sec = 0.0

        return events

    def flush(self, extract_fn: TimedWordExtractor) -> List[Dict[str, Any]]:
        """Decode any trailing unconfirmed speech on silence or Stop, then reset."""
        events: List[Dict[str, Any]] = []
        if self._speech_seen and len(self._buf) >= int(0.15 * SAMPLE_RATE):
            padded = np.concatenate([self._buf, np.zeros(int(0.30 * SAMPLE_RATE), dtype=np.float32)])
            curr = extract_fn(padded, self._prompt_text())
            tail_start = self._find_tail_start(curr, self._committed_norm, self._committed_end_sec)
            rem_words = [w[0] for w in curr[tail_start:]]
            evt = self._emit_final(rem_words)
            if evt:
                events.append(evt)
        self.reset()
        return events


class _AdaptiveBluetoothGain:
    """Gentle causal soft-AGC boosting quiet Bluetooth HFP mics without amplifying idle noise."""

    def __init__(self, target_rms: float = 0.08, max_gain: float = 8.0) -> None:
        self._target_rms = target_rms
        self._max_gain = max_gain
        self._gain = 1.0

    def reset(self) -> None:
        self._gain = 1.0

    def process(self, samples_f32: np.ndarray, raw_rms: float) -> tuple[np.ndarray, float]:
        if raw_rms >= 0.0008:
            desired = min(self._max_gain, max(1.0, self._target_rms / max(raw_rms, 1e-4)))
            alpha = 0.25 if desired < self._gain else 0.12
            self._gain = (1.0 - alpha) * self._gain + alpha * desired
        else:
            # Gradually relax gain toward 1x during extended silence
            self._gain = 0.95 * self._gain + 0.05 * 1.0

        if self._gain <= 1.05:
            return samples_f32, raw_rms

        boosted = np.clip(samples_f32 * self._gain, -0.95, 0.95).astype(np.float32)
        boosted_rms = float(np.sqrt(np.mean(np.square(boosted))))
        return boosted, boosted_rms


class NeMoStreamingSession:
    """Unified streaming session supporting Native Nemotron, Whisper LocalAgreement, and Parakeet 1.1B CTC."""

    def __init__(self, pool: NeMoRecognizerPool = RECOGNIZER_POOL) -> None:
        self._pool = pool
        self._session_lock = threading.Lock()
        self._model_key: str = DEFAULT_MODEL_KEY
        self._spec: Optional[NeMoModelSpec] = None
        self._recognizer: Optional[sherpa_onnx.OnlineRecognizer] = None
        self._stream: Any = None
        self._chunk_extractor: Optional[TimedWordExtractor] = None
        self._chunk_state = _ChunkLocalAgreementBuffer()
        self._agc = _AdaptiveBluetoothGain()
        self._last_live_text = ""
        self._frame_count = 0

    def _create_sherpa_stream(
        self,
        spec: NeMoModelSpec,
        recognizer: sherpa_onnx.OnlineRecognizer,
    ) -> Any:
        stream = recognizer.create_stream()
        if spec.language_option:
            stream.set_option("language", spec.language_option)
        return stream

    def warmup(self, model_key: Optional[str] = None) -> NeMoModelSpec:
        """Load the selected local model and initialize clean streaming state."""
        with self._session_lock:
            chosen_key = model_key or self._model_key
            spec = resolve_spec(chosen_key)
            self._model_key = spec.key
            self._spec = spec
            self._last_live_text = ""
            self._frame_count = 0
            self._agc.reset()
            self._recognizer = None
            self._stream = None
            self._chunk_extractor = None

            if spec.backend == "whisper_la":
                spec, w_model = self._pool.get_whisper_model(spec.key)
                self._chunk_extractor = _whisper_word_extractor(w_model)
                self._chunk_state.configure("whisper-la", spec.step_sec, spec.min_window_sec)
            elif spec.backend == "parakeet_cpu_la":
                spec, p_rec = self._pool.get_parakeet_cpu_recognizer(spec.key)
                self._chunk_extractor = _parakeet_cpu_extractor(p_rec)
                self._chunk_state.configure("parakeet-cpu", spec.step_sec, spec.min_window_sec)
            elif spec.backend == "parakeet_gpu_la":
                spec, p_gpu = self._pool.get_parakeet_gpu_bundle(spec.key)
                self._chunk_extractor = _parakeet_gpu_extractor(p_gpu)
                self._chunk_state.configure("parakeet-gpu", spec.step_sec, spec.min_window_sec)
            else:
                spec, recognizer = self._pool.get_sherpa_recognizer(spec.key)
                self._recognizer = recognizer
                self._stream = self._create_sherpa_stream(spec, recognizer)
            return spec

    def _ensure_backend(self) -> NeMoModelSpec:
        spec = self._spec or resolve_spec(self._model_key)
        if spec.backend == "sherpa":
            if self._recognizer is None or self._stream is None:
                self.warmup(spec.key)
        elif self._chunk_extractor is None:
            self.warmup(spec.key)
        return self._spec or spec

    def process_pcm16_bytes(self, pcm_bytes: bytes) -> List[Dict[str, Any]]:
        """Feed every 16 kHz mono PCM16 chunk into the selected streaming backend."""
        if not pcm_bytes:
            return []

        samples_i16 = np.frombuffer(pcm_bytes, dtype=np.int16)
        if samples_i16.size == 0:
            return []

        with self._session_lock:
            raw_f32 = samples_i16.astype(np.float32) / 32768.0
            raw_rms = float(np.sqrt(np.mean(np.square(raw_f32))))
            samples_f32, rms = self._agc.process(raw_f32, raw_rms)
            self._frame_count += 1

            spec = self._ensure_backend()
            events: List[Dict[str, Any]] = []

            if self._frame_count % (1 if samples_i16.size >= 1000 else 2) == 0:
                events.append(
                    {
                        "type": "level",
                        "rms": round(rms, 4),
                        "level": round(min(1.0, rms * 10.0), 3),
                    }
                )

            with self._pool.infer_lock:
                if spec.backend != "sherpa":
                    assert self._chunk_extractor is not None
                    events.extend(self._chunk_state.feed(samples_f32, rms, self._chunk_extractor))
                    return events

                assert self._recognizer is not None and self._stream is not None
                stream = self._stream
                recognizer = self._recognizer
                stream.accept_waveform(SAMPLE_RATE, samples_f32)
                while recognizer.is_ready(stream):
                    recognizer.decode_stream(stream)

                text = _clean_text(recognizer.get_result(stream))
                is_endpoint = recognizer.is_endpoint(stream)

                if is_endpoint:
                    if text:
                        print(f"[nemo:{self._model_key}] final -> {text!r}", flush=True)
                        events.append({"type": "final", "text": text})
                    else:
                        events.append({"type": "live", "text": ""})
                    recognizer.reset(stream)
                    if spec.language_option:
                        stream.set_option("language", spec.language_option)
                    self._last_live_text = ""
                elif text != self._last_live_text:
                    self._last_live_text = text
                    events.append({"type": "live", "text": text})

            return events

    def flush(self) -> List[Dict[str, Any]]:
        """Finish any remaining buffered speech when stopping."""
        with self._session_lock:
            spec = self._spec or resolve_spec(self._model_key)
            events: List[Dict[str, Any]] = []

            with self._pool.infer_lock:
                if spec.backend != "sherpa":
                    if self._chunk_extractor is not None:
                        events.extend(self._chunk_state.flush(self._chunk_extractor))
                    return events

                if self._recognizer is None or self._stream is None:
                    return []
                try:
                    tail_silence = np.zeros(int(spec.tail_silence_sec * SAMPLE_RATE), dtype=np.float32)
                    self._stream.accept_waveform(SAMPLE_RATE, tail_silence)
                    self._stream.input_finished()
                    while self._recognizer.is_ready(self._stream):
                        self._recognizer.decode_stream(self._stream)
                    text = _clean_text(self._recognizer.get_result(self._stream))
                    if text:
                        print(f"[nemo:{self._model_key}] flush -> {text!r}", flush=True)
                        events.append({"type": "final", "text": text})
                    else:
                        events.append({"type": "live", "text": ""})
                finally:
                    self._stream = self._create_sherpa_stream(spec, self._recognizer)
                    self._last_live_text = ""
            return events
