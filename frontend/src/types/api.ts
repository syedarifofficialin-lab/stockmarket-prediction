export type SignalLabel = "BULLISH" | "NEUTRAL_BEARISH";
export type JobStatus = "queued" | "running" | "completed" | "failed";

export interface ApiErrorPayload {
  error: string;
  detail: string;
  status_code: number;
  request_id?: string | null;
  details?: Record<string, unknown> | null;
}

export interface ShapDriver {
  feature: string;
  shap_value: number;
  feature_value: number | null;
  direction: "bullish" | "bearish";
}

export interface PredictResponse {
  ticker: string;
  signal: SignalLabel;
  probability: number;
  threshold: number;
  drivers: ShapDriver[];
  as_of: string;
  target_date: string;
  model_version: string;
}

export interface TrainJobResponse {
  job_id: string;
  ticker: string;
  status: JobStatus;
  message: string;
}

export interface TrainStatusResponse {
  job_id: string;
  ticker: string;
  status: JobStatus;
  created_at: string;
  started_at?: string | null;
  finished_at?: string | null;
  error?: string | null;
  metrics?: Record<string, unknown> | null;
}

export interface ConfusionMatrixData {
  matrix: number[][];
  tn: number;
  fp: number;
  fn: number;
  tp: number;
}

export interface ClassificationMetrics {
  threshold: number;
  n_samples: number;
  positive_rate: number;
  precision: number;
  recall: number;
  f1: number;
  accuracy: number;
  balanced_accuracy: number;
  roc_auc: number;
  pr_auc: number;
  mcc: number;
  coverage: number;
  n_signaled: number;
  mean_signaled_return: number | null;
  mean_all_return: number | null;
  confusion_matrix: ConfusionMatrixData;
}

export interface PRPoint {
  precision: number;
  recall: number;
  threshold: number;
}

export interface BaselineAssessment {
  beats_all_baselines: boolean;
  statement: string;
  deltas_vs_logistic?: Record<string, number>;
  deltas_vs_majority?: Record<string, number>;
}

export interface ShapSummaryItem {
  feature: string;
  mean_abs_shap: number;
  mean_signed_shap: number;
}

export interface MetricsResponse {
  ticker: string;
  model_version: string;
  train_date: string;
  selected_threshold: number;
  active_threshold: number;
  threshold_rule: string;
  oof: ClassificationMetrics;
  holdout: ClassificationMetrics;
  baselines_oof: Record<string, ClassificationMetrics>;
  baselines_holdout: Record<string, ClassificationMetrics>;
  baseline_assessment_oof: BaselineAssessment;
  baseline_assessment_holdout: BaselineAssessment;
  pr_curve_oof: PRPoint[];
  pr_curve_holdout: PRPoint[];
  fold_stats: Array<Record<string, unknown>>;
  split_summary: Record<string, unknown>;
  shap_summary: ShapSummaryItem[];
}

export interface HistoricalPoint {
  date: string;
  stock_close: number;
  btc_close: number | null;
  dxy_close: number | null;
  prob: number | null;
  signal: SignalLabel | null;
  y: number | null;
}

export interface HistoricalResponse {
  ticker: string;
  days: number;
  threshold: number;
  series: HistoricalPoint[];
}

export type PredictOutcome =
  | { kind: "prediction"; data: PredictResponse }
  | { kind: "training"; job: TrainJobResponse };
