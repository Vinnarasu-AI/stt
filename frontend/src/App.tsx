import { useEffect, useRef, useState } from "react";
import { useLiveSpeech } from "./audio/useMicrophoneStream";
import { BenchmarkDashboardView } from "./components/BenchmarkDashboardView";
import { LiveCompareView } from "./components/LiveCompareView";
import type { MicMode, ModelOption, ModelsResponse, StatusMode } from "./types";

const ORB_CLASSES: Record<StatusMode, string> = {
  idle: "bg-slate-400",
  init: "bg-amber-400 animate-pulse",
  listening: "bg-emerald-400 shadow-[0_0_0_5px_rgba(16,185,129,0.2)] animate-pulse",
  error: "bg-rose-500",
};

type ActiveTab = "live" | "compare" | "benchmark";

export function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>("live");
  const [models, setModels] = useState<ModelOption[]>([]);
  const [selectedModelKey, setSelectedModelKey] = useState("whisper-large-v3-turbo");
  const [selectedDeviceId, setSelectedDeviceId] = useState("");
  const [micMode, setMicMode] = useState<MicMode>("auto");
  const [copied, setCopied] = useState(false);

  const transcriptRef = useRef<HTMLDivElement | null>(null);

  const {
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
  } = useLiveSpeech({
    selectedDeviceId,
    selectedModelKey,
    micMode,
  });

  useEffect(() => {
    fetch("/api/models")
      .then((res) => res.json() as Promise<ModelsResponse>)
      .then((data) => {
        setModels(data.models);
        if (data.default_model) {
          setSelectedModelKey(data.default_model);
        }
      })
      .catch(() => {
        setModels([
          {
            key: "whisper-large-v3-turbo",
            label: "Whisper large-v3-turbo (Recommended Indian EN — LocalAgreement-2, RTX 4060 GPU)",
            streaming_strategy: "chunk_local_agreement",
            device: "GPU (CUDA FP16)",
          },
          {
            key: "nemotron-3.5-320ms",
            label: "NVIDIA Nemotron 3.5 Streaming 0.6B (Fast CPU Fallback — sherpa-onnx, 320ms)",
            streaming_strategy: "native_streaming",
            device: "CPU",
          },
          {
            key: "parakeet-ctc-1.1b-gpu",
            label: "NVIDIA Parakeet 1.1B CTC INT8 (Chunk LocalAgreement, RTX 4060 GPU)",
            streaming_strategy: "chunk_local_agreement",
            device: "GPU (CUDA)",
          },
          {
            key: "parakeet-ctc-1.1b-int8",
            label: "NVIDIA Parakeet 1.1B CTC INT8 (Chunk LocalAgreement, CPU)",
            streaming_strategy: "chunk_local_agreement",
            device: "CPU",
          },
          {
            key: "whisper-la-base",
            label: "Whisper base.en LocalAgreement (Chunk Append-Only, CPU)",
            streaming_strategy: "chunk_local_agreement",
            device: "CPU",
          },
        ]);
      });
  }, []);

  useEffect(() => {
    if (transcriptRef.current) {
      transcriptRef.current.scrollTop = transcriptRef.current.scrollHeight;
    }
  }, [committedLines, liveText]);

  const handleCopy = async () => {
    const fullText = [...committedLines, ...(liveText ? [liveText] : [])].join(" ").trim();
    if (!fullText) return;
    await navigator.clipboard.writeText(fullText);
    setCopied(true);
    window.setTimeout(() => setCopied(false), 1200);
  };

  const handleDeviceChange = async (nextId: string) => {
    setSelectedDeviceId(nextId);
    if (isRunning) {
      await stopListening(true);
    }
  };

  const handleModelChange = async (nextKey: string) => {
    setSelectedModelKey(nextKey);
    if (isRunning) {
      await stopListening(true);
    }
  };

  const handleTabChange = async (tab: ActiveTab) => {
    if (isRunning && tab !== "live") {
      await stopListening(true);
    }
    setActiveTab(tab);
  };

  return (
    <div className="min-h-screen bg-slate-950 text-slate-100 antialiased">
      <main className="mx-auto flex w-full max-w-6xl flex-col gap-5 px-5 py-7">
        <header className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h1 className="text-3xl font-bold tracking-tight text-white">
              Live Speech-to-Text
            </h1>
            <p className="mt-1 text-sm text-slate-400">
              100% Free &bull; Local Zero-Rewrite Live Streaming &amp; Model Evaluation &bull; React + TypeScript
            </p>
          </div>

          <nav className="flex rounded-xl border border-slate-800 bg-slate-900 p-1 text-xs font-semibold">
            {[
              { id: "live" as const, label: "Live Dictation" },
              { id: "compare" as const, label: "Live A/B Test" },
              { id: "benchmark" as const, label: "Benchmark Dashboard" },
            ].map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => void handleTabChange(t.id)}
                className={`rounded-lg px-3.5 py-2 transition ${
                  activeTab === t.id
                    ? "bg-blue-600 text-white shadow"
                    : "text-slate-300 hover:bg-slate-800 hover:text-white"
                }`}
              >
                {t.label}
              </button>
            ))}
          </nav>
        </header>

        {activeTab === "live" && (
          <>
            <section className="rounded-2xl border border-slate-800 bg-slate-900/90 p-5 shadow-2xl">
              <div className="flex flex-wrap items-center justify-between gap-4">
                <div className="flex flex-col gap-0.5 text-sm font-semibold text-slate-100">
                  <div className="flex items-center gap-3">
                    <span className={`h-3 w-3 shrink-0 rounded-full ${ORB_CLASSES[statusMode]}`} />
                    <span>{statusMessage}</span>
                  </div>
                  {captureInfo && (
                    <span className="pl-6 text-xs font-normal text-emerald-300/90">
                      Active Capture: {captureInfo}
                    </span>
                  )}
                </div>

                <div className="flex min-w-[200px] max-w-[280px] flex-1 items-center gap-2.5">
                  <span className="text-xs font-medium text-slate-400">Mic</span>
                  <div className="h-2.5 flex-1 overflow-hidden rounded-full border border-slate-800 bg-slate-950">
                    <div
                      className="h-full bg-gradient-to-r from-emerald-500 to-teal-400 transition-[width] duration-75"
                      style={{ width: `${micLevel}%` }}
                    />
                  </div>
                </div>
              </div>

              <div className="mt-4 grid gap-3 sm:grid-cols-2">
                <div className="flex flex-col gap-1.5">
                  <label className="text-xs font-semibold text-slate-400" htmlFor="micSelect">
                    Microphone / Bluetooth Headset
                  </label>
                  <div className="flex gap-2">
                    <select
                      id="micSelect"
                      value={selectedDeviceId}
                      onChange={(e) => void handleDeviceChange(e.target.value)}
                      className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 outline-none focus:border-blue-500"
                    >
                      <option value="">System Default Microphone (Auto)</option>
                      {devices.map((d) => (
                        <option key={d.deviceId} value={d.deviceId}>
                          {d.label}
                        </option>
                      ))}
                    </select>
                    <button
                      type="button"
                      onClick={() => void refreshDevices(true)}
                      className="rounded-xl border border-slate-700 bg-slate-800 px-3.5 py-2 text-sm font-semibold text-slate-100 transition hover:bg-slate-700"
                    >
                      Refresh
                    </button>
                  </div>
                </div>

                <div className="flex flex-col gap-1.5">
                  <label className="text-xs font-semibold text-slate-400" htmlFor="modelSelect">
                    Local Zero-Rewrite Streaming Model
                  </label>
                  <select
                    id="modelSelect"
                    value={selectedModelKey}
                    onChange={(e) => void handleModelChange(e.target.value)}
                    className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 outline-none focus:border-blue-500"
                  >
                    {models.map((m) => (
                      <option key={m.key} value={m.key}>
                        {m.label}
                      </option>
                    ))}
                  </select>
                </div>
              </div>

              <div className="mt-4 flex flex-wrap items-center justify-between gap-3">
                <div className="flex flex-wrap gap-2.5">
                  <button
                    type="button"
                    disabled={isRunning}
                    onClick={() => void startListening()}
                    className="rounded-xl bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white transition hover:bg-blue-500 disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    Start Listening
                  </button>
                  <button
                    type="button"
                    disabled={!isRunning}
                    onClick={() => void stopListening(true)}
                    className="rounded-xl border border-rose-500/40 bg-rose-500/15 px-5 py-2.5 text-sm font-semibold text-rose-200 transition hover:bg-rose-500/25 disabled:cursor-not-allowed disabled:opacity-45"
                  >
                    Stop Listening
                  </button>
                  <button
                    type="button"
                    onClick={() => void handleCopy()}
                    className="rounded-xl border border-slate-700 bg-slate-800 px-4 py-2.5 text-sm font-semibold text-slate-100 transition hover:bg-slate-700"
                  >
                    {copied ? "Copied!" : "Copy"}
                  </button>
                  <button
                    type="button"
                    onClick={clearTranscript}
                    className="rounded-xl border border-slate-700 bg-slate-800 px-4 py-2.5 text-sm font-semibold text-slate-100 transition hover:bg-slate-700"
                  >
                    Clear
                  </button>
                </div>

                <div className="flex items-center gap-2 text-xs text-slate-300">
                  <span className="font-semibold text-slate-400">Mic Audio Mode:</span>
                  <select
                    aria-label="Mic Audio Mode"
                    disabled={isRunning}
                    value={micMode}
                    onChange={(e) => setMicMode(e.target.value as MicMode)}
                    className="rounded-lg border border-slate-700 bg-slate-950 px-2.5 py-1.5 text-xs text-slate-100 outline-none focus:border-blue-500 disabled:opacity-50"
                  >
                    <option value="auto">Auto (BT Pass-Through / Mic DSP)</option>
                    <option value="bluetooth_raw">Raw / Bluetooth Earbuds (Zero Browser DSP)</option>
                    <option value="noisy_room">Noisy Room (Browser NS + AEC)</option>
                  </select>
                </div>
              </div>
            </section>

            <section className="rounded-2xl border border-slate-800 bg-slate-900/90 p-5 shadow-2xl">
              <div
                ref={transcriptRef}
                aria-live="polite"
                className="max-h-[560px] min-h-[360px] overflow-y-auto whitespace-pre-wrap break-words rounded-xl border border-slate-800 bg-slate-950 p-5 text-lg leading-relaxed text-slate-50"
              >
                {committedLines.length === 0 && !liveText ? (
                  <span className="text-base text-slate-500">
                    Start speaking and your live sentences will stream continuously here...
                  </span>
                ) : (
                  <span>
                    {committedLines.map((line, idx) => (
                      <span key={idx} className="text-slate-50">
                        {idx > 0 ? " " : ""}
                        {line}
                      </span>
                    ))}
                    {liveText && (
                      <span className="text-sky-200/90">
                        {committedLines.length > 0 ? " " : ""}
                        {liveText}
                      </span>
                    )}
                  </span>
                )}
              </div>
            </section>
          </>
        )}

        {activeTab === "compare" && (
          <LiveCompareView
            models={models}
            devices={devices}
            selectedDeviceId={selectedDeviceId}
            onDeviceChange={(id) => void handleDeviceChange(id)}
            onRefreshDevices={refreshDevices}
          />
        )}

        {activeTab === "benchmark" && <BenchmarkDashboardView />}
      </main>
    </div>
  );
}

export default App;
