export type StatusMode = "idle" | "init" | "listening" | "error";
export type MicMode = "auto" | "bluetooth_raw" | "noisy_room";

export interface ModelOption {
  key: string;
  label: string;
  streaming_strategy?: string;
  device?: string;
}

export interface ModelsResponse {
  default_model: string;
  models: ModelOption[];
}

export interface MicDevice {
  deviceId: string;
  label: string;
}

export type ServerEvent =
  | { type: "status"; mode: StatusMode; message: string }
  | { type: "level"; rms: number; level: number }
  | { type: "live"; text: string }
  | { type: "final"; text: string }
  | { type: "error"; message: string };

export interface CompareMetrics {
  first_partial_ms: number | null;
  final_flush_ms: number | null;
  rtf: number;
  revisions: number;
}

export interface CompareAbMessage {
  type: "ab_event";
  slot: "a" | "b";
  event: ServerEvent;
  metrics: CompareMetrics;
}

export interface ConditionSummary {
  clips: number;
  wer_pct: number;
  cer_pct: number;
  term_acc_pct: number | null;
  first_partial_ms: number;
  final_flush_ms: number;
  rtf: number;
}

export interface BenchmarkModelEntry {
  eval_id: string;
  model_key: string;
  label: string;
  mode: string;
  device: string;
  summary: {
    clips: number;
    total_audio_sec: number;
    wer_pct: number;
    cer_pct: number;
    term_acc_pct: number | null;
    term_hits: number;
    term_total: number;
    first_partial_ms: number;
    final_flush_ms: number;
    rtf: number;
    throughput_audio_x: number;
    stability_pct: number;
    chunk_overrun_pct: number;
    dropped_samples: number;
    peak_rss_mb: number;
    delta_rss_mb: number;
    peak_vram_mib: number;
    delta_vram_mib: number;
    peak_gpu_util_pct: number;
    by_condition: Record<string, ConditionSummary>;
  };
  samples: Array<{
    clip_id: string;
    condition: string;
    speaker: string;
    reference: string;
    hypothesis: string;
    wer: number;
    cer: number;
    first_partial_ms: number;
    rtf: number;
  }>;
}

export interface BenchmarkReport {
  generated_at: string;
  dataset_summary: {
    total_eval_runs_per_model: number;
    unique_human_utterances: number;
    unique_speakers: number;
    sources: string[];
    conditions: string[];
  };
  models: BenchmarkModelEntry[];
  recommendation: {
    winner_id: string | null;
    summary: string;
  };
}
