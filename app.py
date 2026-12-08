"""Minimal 100% local FastAPI + WebSocket server serving Live STT, Dual A/B Comparison, and Benchmark Dashboard."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import uvicorn

from benchmark_eval import REPORT_PATH, compute_metrics, extract_key_terms
from nemo_streaming import (
    DEFAULT_MODEL_KEY,
    MODEL_SPECS,
    NeMoStreamingSession,
    RECOGNIZER_POOL,
    SAMPLE_RATE,
)


BASE_DIR = Path(__file__).resolve().parent
FRONTEND_DIST = BASE_DIR / "frontend" / "dist"
ASSETS_DIR = FRONTEND_DIST / "assets"

app = FastAPI(title="NVIDIA Nemotron vs Parakeet 1.1B CTC Live Speech-to-Text")

if ASSETS_DIR.is_dir():
    app.mount("/assets", StaticFiles(directory=str(ASSETS_DIR)), name="assets")


_BENCH_LOCK = threading.Lock()
_BENCH_STATE: Dict[str, Any] = {
    "running": False,
    "message": "",
    "error": "",
}


class LiveScoreRequest(BaseModel):
    reference: str
    hypothesis_a: str
    hypothesis_b: str


@app.get("/", response_class=HTMLResponse)
async def index() -> HTMLResponse:
    """Serve the built React + TypeScript application."""
    index_file = FRONTEND_DIST / "index.html"
    if not index_file.is_file():
        return HTMLResponse(
            content="<h1>Frontend not built</h1><p>Run npm run build inside frontend/.</p>",
            status_code=503,
        )
    return HTMLResponse(content=index_file.read_text(encoding="utf-8"))


@app.get("/api/models")
async def list_models() -> JSONResponse:
    """Return available local streaming ASR models with architecture & device tags."""
    return JSONResponse(
        {
            "default_model": DEFAULT_MODEL_KEY,
            "models": [
                {
                    "key": spec.key,
                    "label": spec.label,
                    "streaming_strategy": spec.streaming_strategy,
                    "device": spec.device_label,
                }
                for spec in MODEL_SPECS.values()
            ],
        }
    )


@app.get("/api/benchmark/report")
async def get_benchmark_report() -> JSONResponse:
    """Return the latest measured verified-dataset benchmark report plus current job state."""
    report = None
    if REPORT_PATH.is_file():
        try:
            report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
        except Exception:
            report = None
    with _BENCH_LOCK:
        state = dict(_BENCH_STATE)
    return JSONResponse({"state": state, "report": report})


@app.post("/api/benchmark/run")
async def trigger_benchmark_run() -> JSONResponse:
    """Run benchmark in a separate low-priority process so live mic /ws is never blocked."""
    with _BENCH_LOCK:
        if _BENCH_STATE["running"]:
            return JSONResponse({"started": False, "state": dict(_BENCH_STATE)})
        _BENCH_STATE["running"] = True
        _BENCH_STATE["message"] = "Starting isolated benchmark subprocess..."
        _BENCH_STATE["error"] = ""

    def _worker() -> None:
        try:
            creation_flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
            proc = subprocess.Popen(
                [sys.executable, "-u", str(BASE_DIR / "benchmark_eval.py")],
                cwd=str(BASE_DIR),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                creationflags=creation_flags,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                txt = line.strip()
                if txt.startswith("[bench]"):
                    with _BENCH_LOCK:
                        _BENCH_STATE["message"] = txt.removeprefix("[bench]").strip()
            rc = proc.wait()
            with _BENCH_LOCK:
                if rc == 0:
                    _BENCH_STATE["message"] = "Completed"
                else:
                    _BENCH_STATE["error"] = f"Benchmark subprocess exited with code {rc}"
        except Exception as exc:
            with _BENCH_LOCK:
                _BENCH_STATE["error"] = str(exc)
        finally:
            with _BENCH_LOCK:
                _BENCH_STATE["running"] = False

    threading.Thread(target=_worker, daemon=True).start()
    return JSONResponse({"started": True})


@app.post("/api/eval/score")
async def score_live_ab(req: LiveScoreRequest) -> JSONResponse:
    """Score live side-by-side transcripts against a user-verified reference sentence."""
    terms = extract_key_terms(req.reference)
    m_a = compute_metrics(req.reference, req.hypothesis_a, terms)
    m_b = compute_metrics(req.reference, req.hypothesis_b, terms)
    return JSONResponse(
        {
            "key_terms": terms,
            "a": {
                "wer_pct": round(100.0 * m_a["wer"], 2),
                "cer_pct": round(100.0 * m_a["cer"], 2),
                "term_hits": m_a["term_hits"],
                "term_total": m_a["term_total"],
            },
            "b": {
                "wer_pct": round(100.0 * m_b["wer"], 2),
                "cer_pct": round(100.0 * m_b["cer"], 2),
                "term_hits": m_b["term_hits"],
                "term_total": m_b["term_total"],
            },
        }
    )


@app.get("/favicon.ico")
async def favicon() -> Response:
    return Response(status_code=204)


@app.websocket("/ws")
async def websocket_transcribe(websocket: WebSocket) -> None:
    """Stream 16 kHz mono PCM16 bytes from browser AudioWorklet and push live text."""
    await websocket.accept()
    session = NeMoStreamingSession(pool=RECOGNIZER_POOL)

    async def send_events(events: list[Dict[str, Any]]) -> None:
        for evt in events:
            await websocket.send_text(json.dumps(evt))

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                events = await asyncio.to_thread(session.process_pcm16_bytes, message["bytes"])
                if events:
                    await send_events(events)
                continue

            if "text" in message and message["text"] is not None:
                try:
                    data = json.loads(message["text"])
                except ValueError:
                    continue

                msg_type = data.get("type")
                if msg_type == "warmup":
                    model_key = str(data.get("model") or DEFAULT_MODEL_KEY)
                    await websocket.send_text(
                        json.dumps({"type": "status", "mode": "init", "message": "Loading local ASR model..."})
                    )
                    try:
                        spec = await asyncio.to_thread(session.warmup, model_key)
                        await websocket.send_text(
                            json.dumps(
                                {
                                    "type": "status",
                                    "mode": "listening",
                                    "message": f"Listening ({spec.label}) — Speak now",
                                }
                            )
                        )
                    except Exception as exc:
                        await websocket.send_text(
                            json.dumps({"type": "error", "message": f"Model load failed: {exc}"})
                        )
                elif msg_type == "flush":
                    events = await asyncio.to_thread(session.flush)
                    if events:
                        await send_events(events)
                    await websocket.send_text(
                        json.dumps({"type": "status", "mode": "idle", "message": "Stopped"})
                    )
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_text(json.dumps({"type": "error", "message": str(exc)}))
        except Exception:
            pass


@app.websocket("/ws/compare")
async def websocket_compare_ab(websocket: WebSocket) -> None:
    """Simultaneously feed identical live 16 kHz PCM16 frames to Model A and Model B."""
    await websocket.accept()
    sess_a = NeMoStreamingSession(pool=RECOGNIZER_POOL)
    sess_b = NeMoStreamingSession(pool=RECOGNIZER_POOL)

    stats: Dict[str, Dict[str, Any]] = {
        "a": {"first_ms": None, "compute_sec": 0.0, "revisions": 0, "live": "", "last_flush_ms": None},
        "b": {"first_ms": None, "compute_sec": 0.0, "revisions": 0, "live": "", "last_flush_ms": None},
    }
    audio_samples = 0
    stream_t0 = 0.0

    def _run_pair_chunk(pcm_bytes: bytes) -> tuple[List[Dict[str, Any]], float, List[Dict[str, Any]], float]:
        t0 = time.perf_counter()
        ev_a = sess_a.process_pcm16_bytes(pcm_bytes)
        dt_a = time.perf_counter() - t0
        t1 = time.perf_counter()
        ev_b = sess_b.process_pcm16_bytes(pcm_bytes)
        dt_b = time.perf_counter() - t1
        return ev_a, dt_a, ev_b, dt_b

    async def _forward(slot: str, events: List[Dict[str, Any]], dt_sec: float, is_flush: bool = False) -> None:
        st = stats[slot]
        st["compute_sec"] += dt_sec
        elapsed_ms = (time.perf_counter() - stream_t0) * 1000.0 if stream_t0 else 0.0
        if is_flush:
            st["last_flush_ms"] = round(dt_sec * 1000.0, 1)

        audio_sec = audio_samples / SAMPLE_RATE
        for evt in events:
            et = evt.get("type")
            if slot == "b" and et == "level":
                continue  # Send mic level once from stream A
            if et == "level":
                await websocket.send_text(json.dumps({"type": "level", "level": evt.get("level", 0)}))
                continue

            txt = (evt.get("text") or "").strip()
            if et in ("live", "final") and txt:
                if st["first_ms"] is None:
                    st["first_ms"] = round(elapsed_ms, 1)
                if et == "live" and st["live"] and not txt.lower().startswith(st["live"].lower()):
                    st["revisions"] += 1
                st["live"] = txt if et == "live" else ""

            payload = {
                "type": "ab_event",
                "slot": slot,
                "event": evt,
                "metrics": {
                    "first_partial_ms": st["first_ms"],
                    "final_flush_ms": st["last_flush_ms"],
                    "rtf": round(st["compute_sec"] / max(0.1, audio_sec), 3) if audio_sec > 0.1 else 0.0,
                    "revisions": st["revisions"],
                },
            }
            await websocket.send_text(json.dumps(payload))

    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                pcm = message["bytes"]
                if stream_t0 == 0.0:
                    stream_t0 = time.perf_counter()
                audio_samples += len(pcm) // 2
                ev_a, dt_a, ev_b, dt_b = await asyncio.to_thread(_run_pair_chunk, pcm)
                await _forward("a", ev_a, dt_a)
                await _forward("b", ev_b, dt_b)
                continue

            if "text" in message and message["text"] is not None:
                try:
                    data = json.loads(message["text"])
                except ValueError:
                    continue

                msg_type = data.get("type")
                if msg_type == "warmup":
                    model_a = str(data.get("model_a") or DEFAULT_MODEL_KEY)
                    model_b = str(data.get("model_b") or "parakeet-ctc-1.1b-gpu")
                    await websocket.send_text(
                        json.dumps({"type": "status", "mode": "init", "message": "Loading both models for live A/B comparison..."})
                    )
                    try:
                        spec_a = await asyncio.to_thread(sess_a.warmup, model_a)
                        spec_b = await asyncio.to_thread(sess_b.warmup, model_b)
                        stats["a"] = {"first_ms": None, "compute_sec": 0.0, "revisions": 0, "live": "", "last_flush_ms": None}
                        stats["b"] = {"first_ms": None, "compute_sec": 0.0, "revisions": 0, "live": "", "last_flush_ms": None}
                        audio_samples = 0
                        stream_t0 = 0.0
                        await websocket.send_text(
                            json.dumps(
                                {
                                    "type": "status",
                                    "mode": "listening",
                                    "message": f"Live A/B Ready — {spec_a.key} vs {spec_b.key} — Speak now",
                                }
                            )
                        )
                    except Exception as exc:
                        await websocket.send_text(
                            json.dumps({"type": "error", "message": f"Model load failed: {exc}"})
                        )
                elif msg_type == "flush":
                    t0 = time.perf_counter()
                    fa = await asyncio.to_thread(sess_a.flush)
                    dta = time.perf_counter() - t0
                    t1 = time.perf_counter()
                    fb = await asyncio.to_thread(sess_b.flush)
                    dtb = time.perf_counter() - t1
                    await _forward("a", fa, dta, is_flush=True)
                    await _forward("b", fb, dtb, is_flush=True)
                    await websocket.send_text(
                        json.dumps({"type": "status", "mode": "idle", "message": "Stopped"})
                    )
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await websocket.send_text(json.dumps({"type": "error", "message": str(exc)}))
        except Exception:
            pass


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="info")
