import { useCallback, useEffect, useRef, useState } from "react";
import type {
  CompareAbMessage,
  CompareMetrics,
  MicDevice,
  MicMode,
  ServerEvent,
  StatusMode,
} from "../types";

const WORKLET_SOURCE = `
  class Pcm16kProcessor extends AudioWorkletProcessor {
    constructor() {
      super();
      this._targetRate = 16000;
      this._inBuf = new Float32Array(8192);
      this._inLen = 0;
      this._pos = 0;
      this._outBuf = new Float32Array(4096);
      this._outLen = 0;
      this._hpPrevX = 0;
      this._hpPrevY = 0;
      this._hpAlpha = Math.exp((-2 * Math.PI * 80) / sampleRate);
    }
    _sampleAt(i) {
      const len = this._inLen;
      return this._inBuf[Math.max(0, Math.min(len - 1, i))];
    }
    _pushIn(val) {
      if (this._inLen >= this._inBuf.length) {
        const next = new Float32Array(this._inBuf.length * 2);
        next.set(this._inBuf);
        this._inBuf = next;
      }
      this._inBuf[this._inLen++] = val;
    }
    _pushOut(val) {
      if (this._outLen >= this._outBuf.length) {
        const next = new Float32Array(this._outBuf.length * 2);
        next.set(this._outBuf);
        this._outBuf = next;
      }
      this._outBuf[this._outLen++] = val;
    }
    process(inputs) {
      const input = inputs[0];
      if (!input || input.length === 0 || !input[0]) return true;
      const frames = input[0].length;
      const ratio = sampleRate / this._targetRate;

      // Pick dominant active mono channel to prevent stereo array phase cancellation (L + (-R))
      const numChannels = input.length;
      let ch = 0;
      if (numChannels > 1) {
        let bestSq = -1;
        for (let c = 0; c < numChannels; c++) {
          const buf = input[c];
          if (!buf) continue;
          let sq = 0;
          for (let k = 0; k < frames; k++) {
            const v = buf[k] || 0;
            sq += v * v;
          }
          if (sq > bestSq) {
            bestSq = sq;
            ch = c;
          }
        }
      }
      const chanData = input[ch] || input[0];

      // Remove DC + <80 Hz hum using zero-GC typed ring buffers
      for (let i = 0; i < frames; i++) {
        const s = chanData[i] || 0;
        const hp = this._hpAlpha * (this._hpPrevY + s - this._hpPrevX);
        this._hpPrevX = s;
        this._hpPrevY = hp;

        if (Math.abs(ratio - 1) < 0.001) {
          this._pushOut(hp);
        } else {
          this._pushIn(hp);
        }
      }

      if (Math.abs(ratio - 1) >= 0.001) {
        const useLowpass = ratio > 1.8;
        const guard = useLowpass ? 2 : 1;
        while (this._pos + guard < this._inLen) {
          const idx = Math.floor(this._pos);
          const frac = this._pos - idx;
          let s0, s1;
          if (useLowpass) {
            s0 = 0.25 * this._sampleAt(idx - 1) + 0.5 * this._sampleAt(idx) + 0.25 * this._sampleAt(idx + 1);
            s1 = 0.25 * this._sampleAt(idx) + 0.5 * this._sampleAt(idx + 1) + 0.25 * this._sampleAt(idx + 2);
          } else {
            s0 = this._sampleAt(idx);
            s1 = this._sampleAt(idx + 1);
          }
          this._pushOut(s0 + (s1 - s0) * frac);
          this._pos += ratio;
        }
        const consumed = Math.min(this._inLen, Math.max(0, Math.floor(this._pos) - guard));
        if (consumed > 0) {
          this._inBuf.copyWithin(0, consumed, this._inLen);
          this._inLen -= consumed;
          this._pos -= consumed;
        }
      }

      while (this._outLen >= 1024) {
        const pcm = new Int16Array(1024);
        for (let i = 0; i < 1024; i++) {
          const clamped = Math.max(-1, Math.min(1, this._outBuf[i]));
          pcm[i] = clamped < 0 ? clamped * 32768 : clamped * 32767;
        }
        this._outBuf.copyWithin(0, 1024, this._outLen);
        this._outLen -= 1024;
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

function isBluetoothLabel(label: string): boolean {
  return /bluetooth|hands-free|hfp|headset|buds|airpods|tws|earbuds/i.test(label);
}

interface CaptureHandles {
  ws: WebSocket | null;
  audioCtx: AudioContext | null;
  stream: MediaStream | null;
  source: MediaStreamAudioSourceNode | null;
  worklet: AudioWorkletNode | null;
  fallback: ScriptProcessorNode | null;
  keepaliveTimer: number | null;
}

function emptyHandles(): CaptureHandles {
  return {
    ws: null,
    audioCtx: null,
    stream: null,
    source: null,
    worklet: null,
    fallback: null,
    keepaliveTimer: null,
  };
}

async function teardownHandles(handles: CaptureHandles, sendFlush: boolean): Promise<void> {
  if (handles.keepaliveTimer !== null) {
    window.clearInterval(handles.keepaliveTimer);
    handles.keepaliveTimer = null;
  }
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
    handles.stream.getTracks().forEach((t) => {
      t.onended = null;
      t.stop();
    });
    handles.stream = null;
  }

  const ws = handles.ws;
  handles.ws = null;
  if (ws) {
    ws.onclose = null;
    ws.onerror = null;
  }
  if (ws && ws.readyState === WebSocket.OPEN) {
    if (sendFlush) {
      await new Promise<void>((resolve) => {
        const timer = window.setTimeout(() => {
          try {
            ws.close();
          } catch {}
          resolve();
        }, 1200);
        const origOnMsg = ws.onmessage;
        ws.onmessage = (evt: MessageEvent<string>) => {
          if (origOnMsg) origOnMsg.call(ws, evt);
          try {
            const parsed = JSON.parse(evt.data) as { type?: string; mode?: string };
            if (parsed.type === "status" && parsed.mode === "idle") {
              window.clearTimeout(timer);
              try {
                ws.close();
              } catch {}
              resolve();
            }
          } catch {}
        };
        try {
          ws.send(JSON.stringify({ type: "flush" }));
        } catch {
          window.clearTimeout(timer);
          resolve();
        }
      });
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
  _devices: MicDevice[],
  micMode: MicMode,
  wsPath: string,
  warmupPayload: Record<string, string>,
  onMessage: (raw: string) => void,
  canSendAudio: () => boolean,
  onRecoverableDisconnect: (reason: string) => void,
  onCaptureInfo?: (info: string) => void
): Promise<void> {
  // Disable Chrome WebRTC NS/AEC/AGC by default ("auto") so quiet & Bluetooth speech
  // isn't noise-gated or mangled before reaching backend Silero VAD + 80Hz HPF.
  const useBrowserDsp = micMode === "noisy_room";

  const audioConstraints: MediaTrackConstraints = {
    channelCount: { ideal: 1 },
    echoCancellation: useBrowserDsp,
    noiseSuppression: useBrowserDsp,
    autoGainControl: useBrowserDsp,
    ...(selectedDeviceId ? { deviceId: { exact: selectedDeviceId } } : {}),
  };

  let mediaStream: MediaStream;
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({ audio: audioConstraints });
  } catch (err) {
    // Graceful fallback if previously selected Bluetooth device vanished before Start
    if (selectedDeviceId) {
      mediaStream = await navigator.mediaDevices.getUserMedia({
        audio: {
          channelCount: { ideal: 1 },
          echoCancellation: false,
          noiseSuppression: false,
          autoGainControl: true,
        },
      });
    } else {
      throw err;
    }
  }
  handles.stream = mediaStream;

  const track = mediaStream.getAudioTracks()[0];
  if (track) {
    track.onended = () => onRecoverableDisconnect("Audio device disconnected");
  }

  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${window.location.host}${wsPath}`);
  ws.binaryType = "arraybuffer";
  handles.ws = ws;

  await new Promise<void>((resolve, reject) => {
    ws.onopen = () => resolve();
    ws.onerror = () => reject(new Error("WebSocket connection failed."));
  });

  ws.onmessage = (event: MessageEvent<string>) => onMessage(event.data);
  ws.onclose = () => onRecoverableDisconnect("WebSocket closed");
  ws.send(JSON.stringify(warmupPayload));

  handles.keepaliveTimer = window.setInterval(() => {
    if (ws.readyState === WebSocket.OPEN) {
      try {
        ws.send(JSON.stringify({ type: "ping" }));
      } catch {}
    }
  }, 15000);

  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;

  const audioCtx = new AudioCtx();
  handles.audioCtx = audioCtx;
  audioCtx.onstatechange = () => {
    if (audioCtx.state === "suspended" && canSendAudio()) {
      void audioCtx.resume();
    }
  };
  if (audioCtx.state === "suspended") {
    await Promise.race([
      audioCtx.resume(),
      new Promise<void>((resolve) => window.setTimeout(resolve, 1500)),
    ]);
  }

  const actualLabel = track?.label || "Default Microphone";
  const settings = track?.getSettings ? track.getSettings() : {};
  const trackRate = settings.sampleRate ? `${settings.sampleRate}Hz` : "auto";
  const actualBt = isBluetoothLabel(actualLabel);
  if (onCaptureInfo) {
    const dspTag = useBrowserDsp ? "Browser NS+AEC" : actualBt ? "BT Raw Capture" : "Clean Raw Capture";
    onCaptureInfo(`${actualLabel} @ ctx=${audioCtx.sampleRate}Hz track=${trackRate} ch=${settings.channelCount ?? "?"} → 16kHz (${dspTag})`);
  }

  const sourceNode = audioCtx.createMediaStreamSource(mediaStream);
  handles.source = sourceNode;

  const silentGain = audioCtx.createGain();
  silentGain.gain.value = 0;
  silentGain.connect(audioCtx.destination);

  const attachFallbackProcessor = () => {
    if (handles.fallback) return;
    const processor = audioCtx.createScriptProcessor(2048, 1, 1);
    processor.onaudioprocess = (e) => {
      if (ws.readyState === WebSocket.OPEN && canSendAudio()) {
        ws.send(downsampleFallback(e.inputBuffer.getChannelData(0), audioCtx.sampleRate));
      }
    };
    handles.fallback = processor;
    sourceNode.connect(processor);
    processor.connect(silentGain);
  };

  if (audioCtx.audioWorklet) {
    let blobUrl: string | null = null;
    try {
      blobUrl = URL.createObjectURL(
        new Blob([WORKLET_SOURCE], { type: "application/javascript" })
      );
      await audioCtx.audioWorklet.addModule(blobUrl);
      const workletNode = new AudioWorkletNode(audioCtx, "pcm-16k-processor");
      workletNode.onprocessorerror = () => {
        try {
          workletNode.disconnect();
        } catch {}
        if (handles.worklet === workletNode) {
          handles.worklet = null;
        }
        attachFallbackProcessor();
      };
      workletNode.port.onmessage = (evt: MessageEvent<ArrayBuffer>) => {
        if (ws.readyState === WebSocket.OPEN && canSendAudio() && ws.bufferedAmount < 131072) {
          ws.send(evt.data);
        }
      };
      handles.worklet = workletNode;
      sourceNode.connect(workletNode);
      workletNode.connect(silentGain);
    } catch {
      attachFallbackProcessor();
    } finally {
      if (blobUrl) URL.revokeObjectURL(blobUrl);
    }
  } else {
    attachFallbackProcessor();
  }
}

export function useAudioInputDevices() {
  const [devices, setDevices] = useState<MicDevice[]>([]);

  const refreshDevices = useCallback(async (unlockLabels = false) => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    try {
      let all = await navigator.mediaDevices.enumerateDevices();
      let inputs = all.filter((d) => d.kind === "audioinput");
      const labelsHidden = inputs.length === 0 || inputs.every((d) => !d.label);

      if (unlockLabels && labelsHidden && navigator.mediaDevices.getUserMedia) {
        try {
          const probe = await navigator.mediaDevices.getUserMedia({ audio: true });
          probe.getTracks().forEach((t) => t.stop());
          all = await navigator.mediaDevices.enumerateDevices();
          inputs = all.filter((d) => d.kind === "audioinput");
        } catch {}
      }

      const mapped = inputs
        .filter((d, idx) => Boolean(d.deviceId) || idx === 0)
        .map((d, idx) => ({
          deviceId: d.deviceId,
          label:
            d.label ||
            (d.deviceId
              ? `Microphone (${d.deviceId.slice(0, 8)}) — Click Refresh to show names`
              : `Microphone ${idx + 1} — Click Refresh to allow mic & show Bluetooth`),
        }));
      setDevices(mapped);
    } catch {
      setDevices([]);
    }
  }, []);

  useEffect(() => {
    void refreshDevices(false);
    const md = navigator.mediaDevices;
    if (!md?.addEventListener) return;
    const onChange = () => void refreshDevices(false);
    md.addEventListener("devicechange", onChange);
    return () => md.removeEventListener("devicechange", onChange);
  }, [refreshDevices]);

  return { devices, refreshDevices };
}

export interface UseLiveSpeechOptions {
  selectedDeviceId: string;
  selectedModelKey: string;
  micMode: MicMode;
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
  const manualStopRef = useRef(false);
  const reconnectAttemptsRef = useRef(0);
  const startInternalRef = useRef<(() => Promise<void>) | null>(null);

  const stopListening = useCallback(async (sendFlush = true) => {
    manualStopRef.current = true;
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

  const handleUnexpectedDrop = useCallback(
    (reason: string) => {
      if (manualStopRef.current || !runningRef.current) return;
      runningRef.current = false;
      readyRef.current = false;
      void teardownHandles(handlesRef.current, false);

      if (reconnectAttemptsRef.current >= 8) {
        setIsRunning(false);
        setStatusMode("error");
        setStatusMessage(`Connection lost (${reason}) — Click Start Listening to reconnect`);
        return;
      }

      reconnectAttemptsRef.current += 1;
      const attempt = reconnectAttemptsRef.current;
      const delayMs = Math.min(8000, 600 * attempt) + Math.floor(Math.random() * 250);
      setStatusMode("init");
      setStatusMessage(`${reason} — Auto-recovering (${attempt}/8)...`);
      window.setTimeout(() => {
        if (!manualStopRef.current && startInternalRef.current) {
          void refreshDevices(false).then(() => startInternalRef.current?.());
        }
      }, delayMs);
    },
    [refreshDevices]
  );

  const startInternal = useCallback(async () => {
    if (runningRef.current) return;
    runningRef.current = true;
    readyRef.current = false;
    setIsRunning(true);
    setStatusMode("init");
    setStatusMessage("Connecting microphone & loading Whisper/Nemotron model...");

    try {
      await attachMicToWebSocket(
        handlesRef.current,
        options.selectedDeviceId,
        devices,
        options.micMode,
        "/ws",
        { type: "warmup", model: options.selectedModelKey },
        (raw) => {
          const msg = JSON.parse(raw) as ServerEvent & { type?: string; recoverable?: boolean };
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
            if (msg.mode === "listening") {
              readyRef.current = true;
              reconnectAttemptsRef.current = 0;
            }
            setStatusMode(msg.mode || "listening");
            setStatusMessage(msg.message || "");
          } else if (msg.type === "error") {
            setStatusMode("error");
            setStatusMessage(`Error: ${msg.message || "Transcription error"}`);
            if (!msg.recoverable) {
              readyRef.current = false;
            }
          }
        },
        () => runningRef.current && readyRef.current,
        handleUnexpectedDrop,
        setCaptureInfo
      );
      await refreshDevices(false);
    } catch (err) {
      const rawMsg = err instanceof Error ? err.message : "Could not start microphone.";
      const message = rawMsg.startsWith("Error:") || rawMsg.startsWith("Could not") ? rawMsg : `Error: ${rawMsg}`;
      setStatusMode("error");
      setStatusMessage(message);
      await stopListening(false);
    }
  }, [
    devices,
    handleUnexpectedDrop,
    options.micMode,
    options.selectedDeviceId,
    options.selectedModelKey,
    refreshDevices,
    stopListening,
  ]);

  startInternalRef.current = startInternal;

  const startListening = useCallback(async () => {
    manualStopRef.current = false;
    reconnectAttemptsRef.current = 0;
    await startInternal();
  }, [startInternal]);

  const clearTranscript = useCallback(() => {
    setCommittedLines([]);
    setLiveText("");
  }, []);

  useEffect(() => {
    return () => {
      manualStopRef.current = true;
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
  devices: MicDevice[];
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
        options.devices,
        "auto",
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
      const rawMsg = err instanceof Error ? err.message : "Could not start comparison.";
      const message = rawMsg.startsWith("Error:") || rawMsg.startsWith("Could not") ? rawMsg : `Error: ${rawMsg}`;
      setStatusMode("error");
      setStatusMessage(message);
      await stopCompare(false);
    }
  }, [options.devices, options.modelA, options.modelB, options.selectedDeviceId, stopCompare]);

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
