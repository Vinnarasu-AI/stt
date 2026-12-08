# Local Live Speech-to-Text (Nemotron 3.5, Parakeet 1.1B CTC & Whisper)

100% local, open-source real-time English Speech-to-Text web application built with **FastAPI + WebSockets** and **React + TypeScript**, tuned for live headset / Bluetooth capture and multi-model benchmarking.

> **Lightweight repository:** Pre-trained model weights (`models/`) and evaluation audio shards (`eval_data/*.parquet`, `eval_data/nptel/`) are excluded from git to keep the repository small; models download automatically from Hugging Face on first selection.

## Features

- **Live Dictation (`/ws`)**: Zero-rewrite streaming with native `AudioWorklet` anti-aliased resampling to `16 kHz` mono PCM16, disabled WebRTC AEC (clean Bluetooth HFP mic capture), and soft adaptive gain (`_AdaptiveBluetoothGain`).
- **Live A/B Test (`/ws/compare`)**: Feed identical live microphone frames simultaneously to two models with real-time latency (`First Partial`, `Flush`), `RTF`, revision tracking, and on-demand `WER` / `CER` scoring (`/api/eval/score`).
- **Benchmark Dashboard (`/api/benchmark/report`)**: Compares native streaming (`nemotron-3.5-320ms`), chunk-based LocalAgreement (`parakeet-ctc-1.1b-int8`, `parakeet-ctc-1.1b-gpu`, `whisper-large-v3-turbo`, `whisper-la-base`), and batch offline transcription (`benchmark_eval.py`).

## Quick Start

### 1. Python environment
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
# Optional CUDA 12 DLLs if using faster-whisper on NVIDIA GPU:
pip install nvidia-cublas-cu12
```

### 2. Build frontend
```powershell
cd frontend
npm install
npm run build
cd ..
```

### 3. Run server
```powershell
python app.py
```

Open **http://127.0.0.1:7860**.
