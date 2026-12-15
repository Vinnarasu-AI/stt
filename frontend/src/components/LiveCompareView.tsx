import { useState } from "react";
import { useCompareSpeech } from "../audio/useMicrophoneStream";
import type { MicDevice, ModelOption, StatusMode } from "../types";

const ORB_CLASSES: Record<StatusMode, string> = {
  idle: "bg-slate-400",
  init: "bg-amber-400 animate-pulse",
  listening: "bg-emerald-400 shadow-[0_0_0_5px_rgba(16,185,129,0.2)] animate-pulse",
  error: "bg-rose-500",
};

interface ScoreResult {
  key_terms: string[];
  a: { wer_pct: number; cer_pct: number; term_hits: number; term_total: number };
  b: { wer_pct: number; cer_pct: number; term_hits: number; term_total: number };
}

interface LiveCompareViewProps {
  models: ModelOption[];
  devices: MicDevice[];
  selectedDeviceId: string;
  onDeviceChange: (id: string) => void;
  onRefreshDevices: (unlockLabels?: boolean) => Promise<void>;
}

export function LiveCompareView({
  models,
  devices,
  selectedDeviceId,
  onDeviceChange,
  onRefreshDevices,
}: LiveCompareViewProps) {
  const [modelA, setModelA] = useState("whisper-large-v3-turbo");
  const [modelB, setModelB] = useState("nemotron-3.5-320ms");
  const [referenceText, setReferenceText] = useState("");
  const [score, setScore] = useState<ScoreResult | null>(null);
  const [scoring, setScoring] = useState(false);

  const {
    isRunning,
    statusMode,
    statusMessage,
    micLevel,
    textA,
    textB,
    startCompare,
    stopCompare,
    clearCompare,
  } = useCompareSpeech({ selectedDeviceId, devices, modelA, modelB });

  const fullA = [...textA.committed, ...(textA.live ? [textA.live] : [])].join(" ").trim();
  const fullB = [...textB.committed, ...(textB.live ? [textB.live] : [])].join(" ").trim();

  const specA = models.find((m) => m.key === modelA);
  const specB = models.find((m) => m.key === modelB);

  const handleScore = async () => {
    if (!referenceText.trim()) return;
    setScoring(true);
    try {
      const res = await fetch("/api/eval/score", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          reference: referenceText.trim(),
          hypothesis_a: fullA,
          hypothesis_b: fullB,
        }),
      });
      setScore((await res.json()) as ScoreResult);
    } finally {
      setScoring(false);
    }
  };

  return (
    <div className="flex flex-col gap-5">
      <section className="rounded-2xl border border-slate-800 bg-slate-900/90 p-5 shadow-2xl">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div className="flex items-center gap-3 text-sm font-semibold text-slate-100">
            <span className={`h-3 w-3 shrink-0 rounded-full ${ORB_CLASSES[statusMode]}`} />
            <span>{statusMessage}</span>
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

        <div className="mt-4 grid gap-3 sm:grid-cols-3">
          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-semibold text-slate-400">Microphone / Bluetooth Headset</label>
            <div className="flex gap-2">
              <select
                value={selectedDeviceId}
                disabled={isRunning}
                onChange={(e) => onDeviceChange(e.target.value)}
                className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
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
                disabled={isRunning}
                onClick={() => void onRefreshDevices(true)}
                className="rounded-xl border border-slate-700 bg-slate-800 px-3 py-2 text-xs font-semibold text-slate-200 hover:bg-slate-700"
              >
                Refresh
              </button>
            </div>
          </div>

          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-semibold text-blue-300">Model A (Baseline Live)</label>
            <select
              value={modelA}
              disabled={isRunning}
              onChange={(e) => setModelA(e.target.value)}
              className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
            >
              {models.map((m) => (
                <option key={m.key} value={m.key}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>

          <div className="flex flex-col gap-1.5">
            <label className="text-xs font-semibold text-emerald-300">Model B (Parakeet / Challenger)</label>
            <select
              value={modelB}
              disabled={isRunning}
              onChange={(e) => setModelB(e.target.value)}
              className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100"
            >
              {models.map((m) => (
                <option key={m.key} value={m.key}>
                  {m.label}
                </option>
              ))}
            </select>
          </div>
        </div>

        <div className="mt-4 flex flex-wrap gap-2.5">
          <button
            type="button"
            disabled={isRunning}
            onClick={() => void startCompare()}
            className="rounded-xl bg-blue-600 px-5 py-2.5 text-sm font-semibold text-white hover:bg-blue-500 disabled:opacity-45"
          >
            Start Live A/B Mic Test
          </button>
          <button
            type="button"
            disabled={!isRunning}
            onClick={() => void stopCompare(true)}
            className="rounded-xl border border-rose-500/40 bg-rose-500/15 px-5 py-2.5 text-sm font-semibold text-rose-200 hover:bg-rose-500/25 disabled:opacity-45"
          >
            Stop &amp; Flush
          </button>
          <button
            type="button"
            onClick={() => {
              clearCompare();
              setScore(null);
            }}
            className="rounded-xl border border-slate-700 bg-slate-800 px-4 py-2.5 text-sm font-semibold text-slate-100 hover:bg-slate-700"
          >
            Clear
          </button>
        </div>
      </section>

      <section className="grid gap-4 md:grid-cols-2">
        {[
          { title: "Model A", spec: specA, full: fullA, m: textA.metrics, accent: "border-blue-500/40" },
          { title: "Model B", spec: specB, full: fullB, m: textB.metrics, accent: "border-emerald-500/40" },
        ].map((card) => (
          <div
            key={card.title}
            className={`flex flex-col gap-3 rounded-2xl border ${card.accent} bg-slate-900/90 p-5 shadow-xl`}
          >
            <div className="flex flex-wrap items-center justify-between gap-2">
              <span className="text-sm font-bold text-white">{card.spec?.label ?? card.title}</span>
              <span className="rounded-lg bg-slate-800 px-2 py-1 text-xs font-medium text-slate-300">
                {card.spec?.streaming_strategy ?? "streaming"} &bull; {card.spec?.device ?? "CPU"}
              </span>
            </div>

            <div className="grid grid-cols-4 gap-2 text-center text-xs">
              <div className="rounded-lg bg-slate-950 p-2">
                <div className="text-slate-400">1st Partial</div>
                <div className="mt-0.5 font-semibold text-slate-100">
                  {card.m.first_partial_ms !== null ? `${card.m.first_partial_ms} ms` : "—"}
                </div>
              </div>
              <div className="rounded-lg bg-slate-950 p-2">
                <div className="text-slate-400">Flush</div>
                <div className="mt-0.5 font-semibold text-slate-100">
                  {card.m.final_flush_ms !== null ? `${card.m.final_flush_ms} ms` : "—"}
                </div>
              </div>
              <div className="rounded-lg bg-slate-950 p-2">
                <div className="text-slate-400">RTF</div>
                <div className="mt-0.5 font-semibold text-slate-100">{card.m.rtf.toFixed(3)}</div>
              </div>
              <div className="rounded-lg bg-slate-950 p-2">
                <div className="text-slate-400">Revisions</div>
                <div className="mt-0.5 font-semibold text-slate-100">{card.m.revisions}</div>
              </div>
            </div>

            <div className="min-h-[180px] whitespace-pre-wrap break-words rounded-xl border border-slate-800 bg-slate-950 p-4 text-base leading-relaxed text-slate-100">
              {card.full || <span className="text-slate-500">Waiting for live speech...</span>}
            </div>
          </div>
        ))}
      </section>

      <section className="rounded-2xl border border-slate-800 bg-slate-900/90 p-5 shadow-xl">
        <div className="flex flex-col gap-3">
          <label className="text-xs font-semibold text-slate-300">
            Verify Live Accuracy (type what you actually spoke to measure live WER, CER &amp; Term Accuracy)
          </label>
          <div className="flex flex-col gap-2 sm:flex-row">
            <input
              type="text"
              value={referenceText}
              onChange={(e) => setReferenceText(e.target.value)}
              placeholder="Example: Kubernetes microservices in Bengaluru communicate asynchronously via FastAPI WebSockets"
              className="flex-1 rounded-xl border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-100 outline-none focus:border-blue-500"
            />
            <button
              type="button"
              disabled={scoring || !referenceText.trim()}
              onClick={() => void handleScore()}
              className="rounded-xl bg-emerald-600 px-4 py-2 text-sm font-semibold text-white hover:bg-emerald-500 disabled:opacity-45"
            >
              {scoring ? "Scoring..." : "Compute Live WER / CER"}
            </button>
          </div>
          {score && (
            <div className="mt-2 grid gap-3 sm:grid-cols-2">
              <div className="rounded-xl border border-blue-500/30 bg-slate-950 p-3 text-sm">
                <span className="font-semibold text-blue-300">Model A:</span> WER{" "}
                <strong>{score.a.wer_pct}%</strong> &bull; CER <strong>{score.a.cer_pct}%</strong> &bull; Terms{" "}
                <strong>
                  {score.a.term_hits}/{score.a.term_total}
                </strong>
              </div>
              <div className="rounded-xl border border-emerald-500/30 bg-slate-950 p-3 text-sm">
                <span className="font-semibold text-emerald-300">Model B:</span> WER{" "}
                <strong>{score.b.wer_pct}%</strong> &bull; CER <strong>{score.b.cer_pct}%</strong> &bull; Terms{" "}
                <strong>
                  {score.b.term_hits}/{score.b.term_total}
                </strong>
              </div>
            </div>
          )}
        </div>
      </section>
    </div>
  );
}
