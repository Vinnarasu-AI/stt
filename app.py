"""Minimal 100% local FastAPI + WebSocket server serving Live STT, Dual A/B Comparison, and Benchmark Dashboard."""

from __future__ import annotations

import asyncio
from collections import deque
import json
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List
import wave

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
import numpy as np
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
    return HTMLResponse(
        content=index_file.read_text(encoding="utf-8"),
        headers={"Cache-Control": "no-store"},
    )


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


_LAST_AUDIO_STATS: Dict[str, Any] = {}


def _compute_and_save_debug_wavs(
    raw_chunks: List[bytes],
    post_vad_chunks: List[np.ndarray],
    wall_elapsed_sec: float,
) -> Dict[str, Any]:
    """Persist debug_live_raw.wav and debug_post_vad.wav and compute exact signal diagnostics."""
    raw_bytes = b"".join(raw_chunks)
    raw_bytes = raw_bytes[: (len(raw_bytes) // 2) * 2]
    raw_i16 = np.frombuffer(raw_bytes, dtype=np.dtype("<i2")) if raw_bytes else np.zeros(0, dtype=np.int16)
    raw_f32 = raw_i16.astype(np.float32) / 32768.0

    raw_wav = BASE_DIR / "debug_live_raw.wav"
    with wave.open(str(raw_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(raw_i16.tobytes())

    post_f32 = np.concatenate(post_vad_chunks) if post_vad_chunks else np.zeros(0, dtype=np.float32)
    post_i16 = np.clip(np.round(post_f32 * 32767.0), -32768, 32767).astype(np.dtype("<i2"))
    post_wav = BASE_DIR / "debug_post_vad.wav"
    with wave.open(str(post_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(post_i16.tobytes())

    raw_dur = float(raw_i16.size) / SAMPLE_RATE
    post_dur = float(post_i16.size) / SAMPLE_RATE
    raw_rms = float(np.sqrt(np.mean(np.square(raw_f32)))) if raw_f32.size else 0.0
    raw_peak = float(np.max(np.abs(raw_f32))) if raw_f32.size else 0.0
    post_rms = float(np.sqrt(np.mean(np.square(post_f32)))) if post_f32.size else 0.0
    clipping = int(np.sum(np.abs(raw_i16) >= 32760)) if raw_i16.size else 0
    zero_crossings = (
        int(np.sum((raw_f32[:-1] * raw_f32[1:]) < 0.0)) if raw_f32.size >= 2 else 0
    )
    zcr_hz = (zero_crossings / raw_dur) if raw_dur > 0 else 0.0
    zero_packets = sum(1 for c in raw_chunks if c == b"\x00" * len(c))

    stats = {
        "raw_wav": str(raw_wav),
        "post_vad_wav": str(post_wav),
        "wall_elapsed_sec": round(wall_elapsed_sec, 3),
        "raw_duration_sec": round(raw_dur, 3),
        "realtime_drift_sec": round(raw_dur - wall_elapsed_sec, 3),
        "raw_rms": round(raw_rms, 5),
        "raw_peak": round(raw_peak, 4),
        "clipping_samples": clipping,
        "zero_crossing_rate_hz": round(zcr_hz, 1),
        "zero_packets": zero_packets,
        "total_packets": len(raw_chunks),
        "post_vad_duration_sec": round(post_dur, 3),
        "post_vad_rms": round(post_rms, 5),
        "vad_kept_pct": round(100.0 * post_dur / raw_dur, 2) if raw_dur > 0 else 0.0,
    }
    _LAST_AUDIO_STATS.clear()
    _LAST_AUDIO_STATS.update(stats)
    print(f"[debug-audio] {json.dumps(stats)}", flush=True)
    return stats


@app.get("/api/debug/audio_stats")
async def get_debug_audio_stats() -> JSONResponse:
    """Return telemetry from the latest recorded /ws debug_live_raw.wav & debug_post_vad.wav."""
    return JSONResponse(_LAST_AUDIO_STATS or {"status": "no_audio_captured_yet"})


@app.get("/favicon.ico")
async def favicon() -> Response:
    return Response(status_code=204)


@app.websocket("/ws")
async def websocket_transcribe(websocket: WebSocket) -> None:
    """Stream 16 kHz mono PCM16 bytes with bounded memory, backpressure telemetry & live partials."""
    await websocket.accept()
    # Keep O(1) bounded memory (~60s rolling window) so multi-hour sessions never bloat RAM.
    raw_chunks_debug: deque[bytes] = deque(maxlen=960)
    post_vad_debug: deque[np.ndarray] = deque(maxlen=1900)
    post_vad_lock = threading.Lock()
    wall_t0 = 0.0
    dumped_wavs = False
    dropped_frames = 0
    last_backpressure_warn = 0.0

    def _on_post_vad(arr: np.ndarray) -> None:
        with post_vad_lock:
            post_vad_debug.append(arr.copy())

    session = NeMoStreamingSession(pool=RECOGNIZER_POOL, async_worker=True, post_vad_sink=_on_post_vad)
    send_lock = asyncio.Lock()
    stop_tasks = asyncio.Event()
    pcm_queue: asyncio.Queue[bytes] = asyncio.Queue(maxsize=64)

    async def send_events(events: list[Dict[str, Any]]) -> None:
        if not events:
            return
        async with send_lock:
            for evt in events:
                await websocket.send_text(json.dumps(evt))

    async def _pump_worker() -> None:
        while not stop_tasks.is_set():
            try:
                await asyncio.sleep(0.045)
                evts = session.pop_events()
                if evts:
                    await send_events(evts)
            except Exception:
                break

    async def _pcm_consumer() -> None:
        while not stop_tasks.is_set():
            try:
                first = await asyncio.wait_for(pcm_queue.get(), timeout=0.25)
            except asyncio.TimeoutError:
                continue
            chunks = [first]
            while not pcm_queue.empty():
                chunks.append(pcm_queue.get_nowait())
            merged = chunks[0] if len(chunks) == 1 else b"".join(chunks)
            try:
                events = await asyncio.to_thread(session.process_pcm16_bytes, merged)
                if events:
                    await send_events(events)
            except Exception as exc:
                await send_events(
                    [{"type": "error", "message": f"Audio frame error: {exc}", "recoverable": True}]
                )

    pump_task = asyncio.create_task(_pump_worker())
    consumer_task = asyncio.create_task(_pcm_consumer())
    try:
        while True:
            message = await websocket.receive()
            if message.get("type") == "websocket.disconnect":
                break

            if "bytes" in message and message["bytes"] is not None:
                chunk = message["bytes"]
                if wall_t0 == 0.0:
                    wall_t0 = time.perf_counter()
                raw_chunks_debug.append(chunk)
                if pcm_queue.full():
                    try:
                        pcm_queue.get_nowait()
                        dropped_frames += 1
                    except asyncio.QueueEmpty:
                        pass
                    now = time.perf_counter()
                    if now - last_backpressure_warn >= 5.0:
                        last_backpressure_warn = now
                        await send_events(
                            [
                                {
                                    "type": "error",
                                    "message": f"Server audio backlog detected — coalescing frames ({dropped_frames} dropped)",
                                    "recoverable": True,
                                }
                            ]
                        )
                await pcm_queue.put(chunk)
                continue

            if "text" in message and message["text"] is not None:
                try:
                    data = json.loads(message["text"])
                except ValueError:
                    continue

                msg_type = data.get("type")
                if msg_type == "ping":
                    await send_events([{"type": "pong"}])
                elif msg_type == "warmup":
                    model_key = str(data.get("model") or DEFAULT_MODEL_KEY)
                    await send_events([{"type": "status", "mode": "init", "message": "Loading local ASR model..."}])
                    try:
                        spec = await asyncio.to_thread(session.warmup, model_key)
                        await send_events(
                            [
                                {
                                    "type": "status",
                                    "mode": "listening",
                                    "message": f"Listening ({spec.label}) — Speak now",
                                }
                            ]
                        )
                    except Exception as exc:
                        await send_events([{"type": "error", "message": f"Model load failed: {exc}", "recoverable": False}])
                elif msg_type == "flush":
                    # Drain any still-queued audio chunks before flushing final words
                    pending: list[bytes] = []
                    while not pcm_queue.empty():
                        pending.append(pcm_queue.get_nowait())
                    if pending:
                        evts = await asyncio.to_thread(session.process_pcm16_bytes, b"".join(pending))
                        if evts:
                            await send_events(evts)
                    events = await asyncio.to_thread(session.flush)
                    if events:
                        await send_events(events)
                    wall_dur = (time.perf_counter() - wall_t0) if wall_t0 else 0.0
                    with post_vad_lock:
                        pv_copy = list(post_vad_debug)
                    if raw_chunks_debug:
                        dumped_wavs = True
                        await asyncio.to_thread(_compute_and_save_debug_wavs, list(raw_chunks_debug), pv_copy, wall_dur)
                    await send_events([{"type": "status", "mode": "idle", "message": "Stopped"}])
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            await send_events([{"type": "error", "message": str(exc), "recoverable": True}])
        except Exception:
            pass
    finally:
        stop_tasks.set()
        pump_task.cancel()
        consumer_task.cancel()
        await asyncio.to_thread(session.close)
        if raw_chunks_debug and not dumped_wavs:
            wall_dur = (time.perf_counter() - wall_t0) if wall_t0 else 0.0
            with post_vad_lock:
                pv_copy = list(post_vad_debug)
            await asyncio.to_thread(_compute_and_save_debug_wavs, list(raw_chunks_debug), pv_copy, wall_dur)


@app.websocket("/ws/compare")
async def websocket_compare_ab(websocket: WebSocket) -> None:
    """Simultaneously feed identical live 16 kHz PCM16 frames to Model A and Model B."""
    await websocket.accept()
    sess_a = NeMoStreamingSession(pool=RECOGNIZER_POOL, async_worker=True)
    sess_b = NeMoStreamingSession(pool=RECOGNIZER_POOL, async_worker=True)
    send_lock = asyncio.Lock()
    stop_pump = asyncio.Event()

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
        if not events:
            return
        st = stats[slot]
        st["compute_sec"] += dt_sec
        elapsed_ms = (time.perf_counter() - stream_t0) * 1000.0 if stream_t0 else 0.0
        if is_flush:
            st["last_flush_ms"] = round(dt_sec * 1000.0, 1)

        audio_sec = audio_samples / SAMPLE_RATE
        async with send_lock:
            for evt in events:
                et = evt.get("type")
                if slot == "b" and et == "level":
                    continue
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

    async def _pump_compare() -> None:
        while not stop_pump.is_set():
            try:
                await asyncio.sleep(0.045)
                eva = sess_a.pop_events()
                if eva:
                    await _forward("a", eva, 0.0)
                evb = sess_b.pop_events()
                if evb:
                    await _forward("b", evb, 0.0)
            except Exception:
                break

    pump_task = asyncio.create_task(_pump_compare())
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
                    model_b = str(data.get("model_b") or "whisper-large-v3-turbo")
                    async with send_lock:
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
                        async with send_lock:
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
                        async with send_lock:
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
                    async with send_lock:
                        await websocket.send_text(
                            json.dumps({"type": "status", "mode": "idle", "message": "Stopped"})
                        )
    except WebSocketDisconnect:
        pass
    except Exception as exc:
        try:
            async with send_lock:
                await websocket.send_text(json.dumps({"type": "error", "message": str(exc)}))
        except Exception:
            pass
    finally:
        stop_pump.set()
        pump_task.cancel()
        await asyncio.to_thread(sess_a.close)
        await asyncio.to_thread(sess_b.close)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="info")
