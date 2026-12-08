import { useCallback, useEffect, useRef, useState } from "react";
import type {
  CompareAbMessage,
  CompareMetrics,
  MicDevice,
  ServerEvent,
  StatusMode,
} from "../types";

const WORKLET_SOURCE = `
  class Pcm16kProcessor extends AudioWorkletProcessor {
    constructor() {
      super();
      this._targetRate = 16000;
      this._inBuf = [];
      this._pos = 0;
      this._outBuf = [];
    }
    process(inputs) {
      const input = inputs[0];
      if (!input || !input[0]) return true;
      const channel = input[0];
      const ratio = sampleRate / this._targetRate;

      if (Math.abs(ratio - 1) < 0.001) {
        for (let i = 0; i < channel.length; i++) {
          this._outBuf.push(channel[i]);
        }
      } else {
        for (let i = 0; i < channel.length; i++) {
          this._inBuf.push(channel[i]);
        }
        const halfTap = ratio > 1.8 ? Math.floor(ratio * 0.5) : 0;
        while (this._pos + 1 + halfTap < this._inBuf.length) {
          const idx = Math.floor(this._pos);
          let val = 0;
          if (halfTap > 0) {
            const start = Math.max(0, idx - halfTap);
            const end = Math.min(this._inBuf.length - 1, idx + halfTap);
            for (let k = start; k <= end; k++) {
              val += this._inBuf[k];
            }
            val /= end - start + 1;
          } else {
            const frac = this._pos - idx;
            const s0 = this._inBuf[idx];
            const s1 = this._inBuf[idx + 1];
            val = s0 + (s1 - s0) * frac;
          }
          this._outBuf.push(val);
          this._pos += ratio;
        }
        const consumed = Math.min(this._inBuf.length, Math.max(0, Math.floor(this._pos) - halfTap));
        if (consumed > 0) {
          this._inBuf.splice(0, consumed);
          this._pos -= consumed;
        }
      }

      while (this._outBuf.length >= 1024) {
        const frame = this._outBuf.splice(0, 1024);
        const pcm = new Int16Array(1024);
        for (let i = 0; i < 1024; i++) {
          const clamped = Math.max(-1, Math.min(1, frame[i]));
          pcm[i] = clamped < 0 ? clamped * 32768 : clamped * 32767;
        }
        this.port.postMessage(pcm.buffer, [pcm.buffer]);
      }
      return true;
    }
  }
  registerProcessor("pcm-16k-processor", Pcm16kProcessor);
`;

function downsampleFallback(samples: Float32Array, inputRate: number): ArrayBuffer {
  const ratio = inputRate / 16000;
  const outLen = Math.floor(samples.length / ratio);
  const pcm = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = samples[idx] ?? 0;
    const s1 = samples[idx + 1] ?? s0;
    const s = Math.max(-1, Math.min(1, s0 + (s1 - s0) * frac));
    pcm[i] = s < 0 ? s * 32768 : s * 32767;
  }
  return pcm.buffer;
}

interface CaptureHandles {
  ws: WebSocket | null;
  audioCtx: AudioContext | null;
  stream: MediaStream | null;
  source: MediaStreamAudioSourceNode | null;
  worklet: AudioWorkletNode | null;
  fallback: ScriptProcessorNode | null;
}

function emptyHandles(): CaptureHandles {
  return { ws: null, audioCtx: null, stream: null, source: null, worklet: null, fallback: null };
}

async function teardownHandles(handles: CaptureHandles, sendFlush: boolean): Promise<void> {
  if (handles.worklet) {
    try {
      handles.worklet.disconnect();
    } catch {}
    handles.worklet = null;
  }
  if (handles.fallback) {
    try {
      handles.fallback.disconnect();
    } catch {}
    handles.fallback = null;
  }
  if (handles.source) {
    try {
      handles.source.disconnect();
    } catch {}
    handles.source = null;
  }
  if (handles.audioCtx) {
    try {
      await handles.audioCtx.close();
    } catch {}
    handles.audioCtx = null;
  }
  if (handles.stream) {
    handles.stream.getTracks().forEach((t) => t.stop());
    handles.stream = null;
  }

  const ws = handles.ws;
  handles.ws = null;
  if (ws && ws.readyState === WebSocket.OPEN) {
    if (sendFlush) {
      try {
        ws.send(JSON.stringify({ type: "flush" }));
      } catch {}
      window.setTimeout(() => {
        try {
          ws.close();
        } catch {}
      }, 250);
    } else {
      try {
        ws.close();
      } catch {}
    }
  } else if (ws && ws.readyState === WebSocket.CONNECTING) {
    try {
      ws.close();
    } catch {}
  }
}

async function attachMicToWebSocket(
  handles: CaptureHandles,
  selectedDeviceId: string,
  preserveRawAudio: boolean,
  wsPath: string,
  warmupPayload: Record<string, string>,
  onMessage: (raw: string) => void,
  canSendAudio: () => boolean,
  onCloseUnexpected: () => void,
  onCaptureInfo?: (info: string) => void
): Promise<void> {
  const constraints: MediaStreamConstraints = {
    audio: {
      channelCount: 1,
      // Zero speaker playback in STT app: disable WebRTC AEC so Bluetooth HFP mics are not muted
      echoCancellation: false,
      noiseSuppression: false,
      autoGainControl: !preserveRawAudio,
      ...(selectedDeviceId ? { deviceId: { exact: selectedDeviceId } } : {}),
    },
  };

  const mediaStream = await navigator.mediaDevices.getUserMedia(constraints);
  handles.stream = mediaStream;

  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${window.location.host}${wsPath}`);
  ws.binaryType = "arraybuffer";
  handles.ws = ws;

  await new Promise<void>((resolve, reject) => {
    ws.onopen = () => resolve();
    ws.onerror = () => reject(new Error("WebSocket connection failed."));
  });

  ws.onmessage = (event: MessageEvent<string>) => onMessage(event.data);
  ws.onclose = onCloseUnexpected;
  ws.send(JSON.stringify(warmupPayload));

  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;

  // Use the device/Bluetooth native clock instead of forcing Chromium's pre-worklet resampler
  const audioCtx = new AudioCtx();
  handles.audioCtx = audioCtx;
  if (audioCtx.state === "suspended") {
    await audioCtx.resume();
  }

  const track = mediaStream.getAudioTracks()[0];
  if (onCaptureInfo) {
    const label = track?.label || "Default Microphone";
    onCaptureInfo(`${label} @ ${audioCtx.sampleRate} Hz → 16 kHz`);
  }

  const sourceNode = audioCtx.createMediaStreamSource(mediaStream);
  handles.source = sourceNode;

  const silentGain = audioCtx.createGain();
  silentGain.gain.value = 0;
  silentGain.connect(audioCtx.destination);

  if (audioCtx.audioWorklet) {
    const blobUrl = URL.createObjectURL(
      new Blob([WORKLET_SOURCE], { type: "application/javascript" })
    );
    await audioCtx.audioWorklet.addModule(blobUrl);
    URL.revokeObjectURL(blobUrl);

    const workletNode = new AudioWorkletNode(audioCtx, "pcm-16k-processor");
    workletNode.port.onmessage = (evt: MessageEvent<ArrayBuffer>) => {
      if (ws.readyState === WebSocket.OPEN && canSendAudio()) {
        ws.send(evt.data);
      }
    };
    handles.worklet = workletNode;
    sourceNode.connect(workletNode);
    workletNode.connect(silentGain);
  } else {
    const processor = audioCtx.createScriptProcessor(2048, 1, 1);
    processor.onaudioprocess = (e) => {
      if (ws.readyState === WebSocket.OPEN && canSendAudio()) {
        ws.send(downsampleFallback(e.inputBuffer.getChannelData(0), audioCtx.sampleRate));
      }
    };
    handles.fallback = processor;
    sourceNode.connect(processor);
    processor.connect(silentGain);
  }
}

export function useAudioInputDevices() {
  const [devices, setDevices] = useState<MicDevice[]>([]);

  const refreshDevices = useCallback(async () => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      const all = await navigator.mediaDevices.enumerateDevices();
      const inputs = all
        .filter((d) => d.kind === "audioinput")
        .map((d) => ({
          deviceId: d.deviceId,
          label: d.label || `Microphone (${d.deviceId.slice(0, 8)})`,
        }));
      setDevices(inputs);
    } catch {
      setDevices([]);
    }
  }, []);

  useEffect(() => {
    void refreshDevices();
  }, [refreshDevices]);

  return { devices, refreshDevices };
}

export interface UseLiveSpeechOptions {
  selectedDeviceId: string;
  selectedModelKey: string;
  preserveRawAudio: boolean;
}

export function useLiveSpeech(options: UseLiveSpeechOptions) {
  const { devices, refreshDevices } = useAudioInputDevices();
  const [isRunning, setIsRunning] = useState(false);
  const [statusMode, setStatusMode] = useState<StatusMode>("idle");
  const [statusMessage, setStatusMessage] = useState(
    "Ready — Select your mic or Bluetooth earbuds and click Start Listening"
  );
  const [micLevel, setMicLevel] = useState(0);
  const [captureInfo, setCaptureInfo] = useState("");
  const [committedLines, setCommittedLines] = useState<string[]>([]);
  const [liveText, setLiveText] = useState("");

  const handlesRef = useRef<CaptureHandles>(emptyHandles());
  const runningRef = useRef(false);
  const readyRef = useRef(false);

  const stopListening = useCallback(async (sendFlush = true) => {
    runningRef.current = false;
    readyRef.current = false;
    setIsRunning(false);
    setMicLevel(0);
    setCaptureInfo("");

    await teardownHandles(handlesRef.current, sendFlush);

    setStatusMode((prev) => (prev === "error" ? "error" : "idle"));
    setStatusMessage((prev) =>
      prev.startsWith("Model load failed") ||
      prev.startsWith("Could not") ||
      prev.startsWith("Error:")
        ? prev
        : "Stopped — Click Start Listening to resume"
    );
  }, []);

  const startListening = useCallback(async () => {
    if (runningRef.current) return;
    runningRef.current = true;
    readyRef.current = false;
    setIsRunning(true);
    setStatusMode("init");
    setStatusMessage("Starting microphone & loading local ASR model...");

    try {
      await attachMicToWebSocket(
        handlesRef.current,
        options.selectedDeviceId,
        options.preserveRawAudio,
        "/ws",
        { type: "warmup", model: options.selectedModelKey },
        (raw) => {
          const msg = JSON.parse(raw) as ServerEvent;
          if (msg.type === "level") {
            setMicLevel(Math.min(100, Math.round((msg.level || 0) * 100)));
          } else if (msg.type === "live") {
            setLiveText(msg.text || "");
          } else if (msg.type === "final") {
            setLiveText("");
            if (msg.text) {
              setCommittedLines((prev) => [...prev, msg.text]);
            }
          } else if (msg.type === "status") {
            if (msg.mode === "listening") readyRef.current = true;
            setStatusMode(msg.mode || "listening");
            setStatusMessage(msg.message || "");
          } else if (msg.type === "error") {
            readyRef.current = false;
            setStatusMode("error");
            setStatusMessage(`Error: ${msg.message || "Transcription error"}`);
          }
        },
        () => runningRef.current && readyRef.current,
        () => {
          if (runningRef.current) void stopListening(false);
        },
        setCaptureInfo
      );
      await refreshDevices();
    } catch (err) {
      const message = err instanceof Error ? err.message : "Could not start microphone.";
      setStatusMode("error");
      setStatusMessage(message);
      await stopListening(false);
    }
  }, [options.preserveRawAudio, options.selectedDeviceId, options.selectedModelKey, refreshDevices, stopListening]);

  const clearTranscript = useCallback(() => {
    setCommittedLines([]);
    setLiveText("");
  }, []);

  useEffect(() => {
    return () => {
      if (runningRef.current) void stopListening(false);
    };
  }, [stopListening]);

  return {
    devices,
    isRunning,
    statusMode,
    statusMessage,
    micLevel,
    captureInfo,
    committedLines,
    liveText,
    refreshDevices,
    startListening,
    stopListening,
    clearTranscript,
  };
}

export interface UseCompareSpeechOptions {
  selectedDeviceId: string;
  modelA: string;
  modelB: string;
}

export function useCompareSpeech(options: UseCompareSpeechOptions) {
  const [isRunning, setIsRunning] = useState(false);
  const [statusMode, setStatusMode] = useState<StatusMode>("idle");
  const [statusMessage, setStatusMessage] = useState(
    "Speak once live — identical 16 kHz mic chunks feed both models simultaneously"
  );
  const [micLevel, setMicLevel] = useState(0);
  const [textA, setTextA] = useState<{ committed: string[]; live: string; metrics: CompareMetrics }>({
    committed: [],
    live: "",
    metrics: { first_partial_ms: null, final_flush_ms: null, rtf: 0, revisions: 0 },
  });
  const [textB, setTextB] = useState<{ committed: string[]; live: string; metrics: CompareMetrics }>({
    committed: [],
    live: "",
    metrics: { first_partial_ms: null, final_flush_ms: null, rtf: 0, revisions: 0 },
  });

  const handlesRef = useRef<CaptureHandles>(emptyHandles());
  const runningRef = useRef(false);
  const readyRef = useRef(false);

  const stopCompare = useCallback(async (sendFlush = true) => {
    runningRef.current = false;
    readyRef.current = false;
    setIsRunning(false);
    setMicLevel(0);
    await teardownHandles(handlesRef.current, sendFlush);
    setStatusMode((prev) => (prev === "error" ? "error" : "idle"));
    setStatusMessage((prev) =>
      prev.startsWith("Error:") || prev.startsWith("Model load failed")
        ? prev
        : "Stopped — Review outputs or enter reference sentence to score live WER"
    );
  }, []);

  const startCompare = useCallback(async () => {
    if (runningRef.current) return;
    runningRef.current = true;
    readyRef.current = false;
    setIsRunning(true);
    setStatusMode("init");
    setStatusMessage("Loading Model A & Model B simultaneously...");

    try {
      await attachMicToWebSocket(
        handlesRef.current,
        options.selectedDeviceId,
        false,
        "/ws/compare",
        { type: "warmup", model_a: options.modelA, model_b: options.modelB },
        (raw) => {
          const msg = JSON.parse(raw) as ServerEvent | CompareAbMessage;
          if (msg.type === "level") {
            setMicLevel(Math.min(100, Math.round((msg.level || 0) * 100)));
          } else if (msg.type === "status") {
            if (msg.mode === "listening") readyRef.current = true;
            setStatusMode(msg.mode || "listening");
            setStatusMessage(msg.message || "");
          } else if (msg.type === "error") {
            readyRef.current = false;
            setStatusMode("error");
            setStatusMessage(`Error: ${msg.message || "Comparison error"}`);
          } else if (msg.type === "ab_event") {
            const setter = msg.slot === "a" ? setTextA : setTextB;
            const inner = msg.event;
            setter((prev) => {
              let committed = prev.committed;
              let live = prev.live;
              if (inner.type === "live") {
                live = inner.text || "";
              } else if (inner.type === "final") {
                live = "";
                if (inner.text) committed = [...prev.committed, inner.text];
              }
              return { committed, live, metrics: msg.metrics };
            });
          }
        },
        () => runningRef.current && readyRef.current,
        () => {
          if (runningRef.current) void stopCompare(false);
        }
      );
    } catch (err) {
      setStatusMode("error");
      setStatusMessage(err instanceof Error ? err.message : "Could not start comparison.");
      await stopCompare(false);
    }
  }, [options.modelA, options.modelB, options.selectedDeviceId, stopCompare]);

  const clearCompare = useCallback(() => {
    setTextA({
      committed: [],
      live: "",
      metrics: { first_partial_ms: null, final_flush_ms: null, rtf: 0, revisions: 0 },
    });
    setTextB({
      committed: [],
      live: "",
      metrics: { first_partial_ms: null, final_flush_ms: null, rtf: 0, revisions: 0 },
    });
  }, []);

  useEffect(() => {
    return () => {
      if (runningRef.current) void stopCompare(false);
    };
  }, [stopCompare]);

  return {
    isRunning,
    statusMode,
    statusMessage,
    micLevel,
    textA,
    textB,
    startCompare,
    stopCompare,
    clearCompare,
  };
}
