import { useCallback, useEffect, useState } from "react";
import type { BenchmarkReport } from "../types";

const CONDITION_LABELS: Record<string, string> = {
  clean_indian_english: "Clean Indian English (Human Verified)",
  technical_and_names: "Technical Terms & Indian Names",
  bluetooth_hfp_8k: "Bluetooth Headset HFP (8 kHz Bandlimit)",
  noisy_12db: "Background Room Noise (12 dB SNR)",
  fast_speed_1_22x: "Fast Indian English Delivery (1.22x)",
};

const STRATEGY_LABELS: Record<string, string> = {
  native_streaming: "Native Cache-Aware Streaming",
  chunk_local_agreement: "Chunk-Based LocalAgreement-2",
  batch: "Batch Offline (Non-Streaming)",
};

export function BenchmarkDashboardView() {
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [running, setRunning] = useState(false);
  const [statusMsg, setStatusMsg] = useState("");
  const [errorMsg, setErrorMsg] = useState("");
  const [selectedCond, setSelectedCond] = useState("clean_indian_english");

  const fetchReport = useCallback(async () => {
    try {
      const res = await fetch("/api/benchmark/report");
      const data = (await res.json()) as {
        state: { running: boolean; message: string; error: string };
        report: BenchmarkReport | null;
      };
      setRunning(data.state.running);
      setStatusMsg(data.state.message || "");
      setErrorMsg(data.state.error || "");
      if (data.report) setReport(data.report);
    } catch {}
  }, []);

  useEffect(() => {
    void fetchReport();
  }, [fetchReport]);

  useEffect(() => {
    if (!running) return;
    const id = window.setInterval(() => void fetchReport(), 2500);
    return () => window.clearInterval(id);
  }, [running, fetchReport]);

  const handleRun = async () => {
    setRunning(true);
    setErrorMsg("");
    await fetch("/api/benchmark/run", { method: "POST" });
    void fetchReport();
  };

  return (
    <div className="flex flex-col gap-5">
      <section className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-slate-800 bg-slate-900/90 p-5 shadow-2xl">
        <div>
          <h2 className="text-lg font-bold text-white">
            Verified Indian English Benchmark: Nemotron 3.5 vs Parakeet 1.1B CTC
          </h2>
          <p className="mt-1 text-xs text-slate-400">
            {report
              ? `Measured ${report.generated_at} • ${report.dataset_summary.unique_human_utterances} verified clips (${report.dataset_summary.unique_speakers} speakers) • ${report.dataset_summary.total_eval_runs_per_model} total multi-condition runs per model`
              : "No measured report saved yet — click Run Verified Benchmark to execute real evaluation"}
          </p>
          {statusMsg && running && <p className="mt-1 text-xs font-semibold text-amber-300">{statusMsg}</p>}
          {errorMsg && <p className="mt-1 text-xs font-semibold text-rose-400">Error: {errorMsg}</p>}
        </div>
        <button
          type="button"
          disabled={running}
          onClick={() => void handleRun()}
          className="rounded-xl bg-blue-600 px-4 py-2.5 text-sm font-semibold text-white hover:bg-blue-500 disabled:opacity-50"
        >
          {running ? "Running Benchmark..." : "Re-run Verified Benchmark"}
        </button>
      </section>

      {report && (
        <>
          <section className="rounded-2xl border border-emerald-500/40 bg-emerald-950/25 p-5 shadow-xl">
            <div className="text-xs font-bold uppercase tracking-wider text-emerald-300">
              Empirical Recommendation (Measured on Identical Audio Pipeline)
            </div>
            <p className="mt-1.5 text-sm leading-relaxed text-slate-100">{report.recommendation.summary}</p>
          </section>

          <section className="overflow-x-auto rounded-2xl border border-slate-800 bg-slate-900/90 p-5 shadow-xl">
            <h3 className="mb-3 text-sm font-bold text-white">Overall Accuracy, Latency &amp; Hardware Utilization</h3>
            <table className="w-full min-w-[920px] border-collapse text-left text-xs">
              <thead>
                <tr className="border-b border-slate-800 text-slate-400">
                  <th className="py-2 pr-3">Model / Strategy</th>
                  <th className="py-2 pr-3">Mode</th>
                  <th className="py-2 pr-3">Device</th>
                  <th className="py-2 pr-3">WER</th>
                  <th className="py-2 pr-3">CER</th>
                  <th className="py-2 pr-3">Terms</th>
                  <th className="py-2 pr-3">1st Partial</th>
                  <th className="py-2 pr-3">Flush</th>
                  <th className="py-2 pr-3">RTF</th>
                  <th className="py-2 pr-3">Throughput</th>
                  <th className="py-2 pr-3">Stability</th>
                  <th className="py-2 pr-3">Overrun</th>
                  <th className="py-2 pr-3">RAM Peak</th>
                  <th className="py-2">GPU VRAM (+Delta / Util)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70 text-slate-200">
                {report.models.map((m) => (
                  <tr key={m.eval_id} className="hover:bg-slate-800/40">
                    <td className="py-2.5 pr-3 font-semibold text-white">{m.label}</td>
                    <td className="py-2.5 pr-3">{STRATEGY_LABELS[m.mode] || m.mode}</td>
                    <td className="py-2.5 pr-3">{m.device}</td>
                    <td className="py-2.5 pr-3 font-bold text-blue-300">{m.summary.wer_pct}%</td>
                    <td className="py-2.5 pr-3">{m.summary.cer_pct}%</td>
                    <td className="py-2.5 pr-3">
                      {m.summary.term_acc_pct !== null ? `${m.summary.term_acc_pct}%` : "—"}
                    </td>
                    <td className="py-2.5 pr-3">{m.summary.first_partial_ms} ms</td>
                    <td className="py-2.5 pr-3">{m.summary.final_flush_ms} ms</td>
                    <td className="py-2.5 pr-3">{m.summary.rtf}</td>
                    <td className="py-2.5 pr-3">{m.summary.throughput_audio_x}x</td>
                    <td className="py-2.5 pr-3">{m.summary.stability_pct}%</td>
                    <td className="py-2.5 pr-3">{m.summary.chunk_overrun_pct}%</td>
                    <td className="py-2.5 pr-3">{m.summary.peak_rss_mb} MB</td>
                    <td className="py-2.5">
                      {m.summary.peak_vram_mib} MiB (+{m.summary.delta_vram_mib} / {m.summary.peak_gpu_util_pct}%)
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </section>

          <section className="rounded-2xl border border-slate-800 bg-slate-900/90 p-5 shadow-xl">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-3">
              <h3 className="text-sm font-bold text-white">Performance Breakdown by Test Condition</h3>
              <select
                value={selectedCond}
                onChange={(e) => setSelectedCond(e.target.value)}
                className="rounded-xl border border-slate-700 bg-slate-950 px-3 py-1.5 text-xs text-slate-100"
              >
                {report.dataset_summary.conditions.map((c) => (
                  <option key={c} value={c}>
                    {CONDITION_LABELS[c] || c}
                  </option>
                ))}
              </select>
            </div>
            <div className="grid gap-3 md:grid-cols-3 lg:grid-cols-5">
              {report.models.map((m) => {
                const c = m.summary.by_condition[selectedCond];
                if (!c) return null;
                return (
                  <div key={m.eval_id} className="rounded-xl border border-slate-800 bg-slate-950 p-3.5 text-xs">
                    <div className="font-semibold text-white">{m.model_key} ({m.mode === "batch" ? "Batch" : m.device})</div>
                    <div className="mt-2 space-y-1 text-slate-300">
                      <div>WER: <strong className="text-blue-300">{c.wer_pct}%</strong> &bull; CER: <strong>{c.cer_pct}%</strong></div>
                      <div>Terms: <strong>{c.term_acc_pct !== null ? `${c.term_acc_pct}%` : "—"}</strong></div>
                      <div>1st Partial: <strong>{c.first_partial_ms} ms</strong></div>
                      <div>RTF: <strong>{c.rtf}</strong> ({c.clips} clips)</div>
                    </div>
                  </div>
                );
              })}
            </div>
          </section>

          <section className="rounded-2xl border border-slate-800 bg-slate-900/90 p-5 text-xs leading-relaxed text-slate-300 shadow-xl">
            <h3 className="mb-2 text-sm font-bold text-white">Streaming Strategy &amp; Hardware Deployment Notes</h3>
            <ul className="list-disc space-y-1 pl-5">
              <li>
                <strong>Native Streaming vs Chunked vs Batch:</strong> Nemotron 3.5 0.6B natively carries encoder states chunk-by-chunk (320 ms). Parakeet 1.1B CTC is an offline 42-layer FastConformer-CTC model and must run via <strong>Chunk LocalAgreement</strong> (live partials) or <strong>Batch</strong> (offline end-of-speech).
              </li>
              <li>
                <strong>Hardware &amp; Hosting:</strong> The INT8 ONNX export of Parakeet 1.1B CTC (`1.11 GB`) runs comfortably on multi-core CPUs, while dynamic INT8 quantization triggers CPU↔GPU `Memcpy` nodes on CUDA (`onnxruntime-gpu`). Full-precision FP32/FP16 Parakeet 1.1B CTC (`~4.25 GB` FP32 / `~2.2 GB` FP16) requires a CUDA GPU server (≥ 8 GB VRAM) for pure GPU speedup.
              </li>
            </ul>
          </section>

          <section className="overflow-x-auto rounded-2xl border border-slate-800 bg-slate-900/90 p-5 shadow-xl">
            <h3 className="mb-3 text-sm font-bold text-white">Verified Indian English Sample Transcripts</h3>
            <div className="space-y-3 text-xs">
              {(report.models[0]?.samples ?? []).slice(0, 8).map((baseRow, idx) => (
                <div key={baseRow.clip_id} className="rounded-xl border border-slate-800 bg-slate-950 p-3">
                  <div className="mb-1 text-slate-400">
                    <span className="font-semibold text-slate-200">{baseRow.clip_id}</span> &bull; {baseRow.speaker} &bull; {baseRow.condition}
                  </div>
                  <div className="mb-1.5 text-emerald-300">
                    <strong>Reference:</strong> {baseRow.reference}
                  </div>
                  {report.models.slice(0, 4).map((mod) => {
                    const row = mod.samples[idx];
                    if (!row) return null;
                    return (
                      <div key={mod.eval_id} className="text-slate-300">
                        <span className="font-semibold text-blue-300">{mod.model_key} ({mod.mode === "batch" ? "Batch" : mod.device}):</span>{" "}
                        {row.hypothesis || <em className="text-slate-500">(empty)</em>}{" "}
                        <span className="text-slate-500">[WER {(row.wer * 100).toFixed(1)}% / {row.first_partial_ms} ms]</span>
                      </div>
                    );
                  })}
                </div>
              ))}
            </div>
          </section>
        </>
      )}
    </div>
  );
}
