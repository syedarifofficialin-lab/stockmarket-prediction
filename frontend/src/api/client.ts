import type {
  ApiErrorPayload,
  HistoricalResponse,
  MetricsResponse,
  PredictOutcome,
  PredictResponse,
  TrainJobResponse,
  TrainStatusResponse,
} from "../types/api";

const RAW_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? "").trim().replace(/\/+$/, "");

export class ApiClientError extends Error {
  readonly statusCode: number;
  readonly errorCode: string;
  readonly requestId?: string | null;
  readonly details?: Record<string, unknown> | null;

  constructor(payload: ApiErrorPayload) {
    super(payload.detail);
    this.name = "ApiClientError";
    this.statusCode = payload.status_code;
    this.errorCode = payload.error;
    this.requestId = payload.request_id;
    this.details = payload.details;
  }
}

function buildUrl(path: string): string {
  return `${RAW_BASE_URL}${path}`;
}

async function parseJsonOrThrow<T>(response: Response): Promise<T> {
  if (!response.ok) {
    let payload: ApiErrorPayload;
    try {
      payload = (await response.json()) as ApiErrorPayload;
    } catch {
      payload = {
        error: "HTTP_ERROR",
        detail: response.statusText || `Request failed with status ${response.status}`,
        status_code: response.status,
      };
    }
    throw new ApiClientError(payload);
  }
  return (await response.json()) as T;
}

export async function fetchPrediction(ticker: string): Promise<PredictOutcome> {
  const response = await fetch(buildUrl(`/api/predict/${encodeURIComponent(ticker)}`));
  if (response.status === 202) {
    const job = await parseJsonOrThrow<TrainJobResponse>(response);
    return { kind: "training", job };
  }
  const data = await parseJsonOrThrow<PredictResponse>(response);
  return { kind: "prediction", data };
}

export async function triggerTraining(ticker: string, forceRefresh = false): Promise<TrainJobResponse> {
  const response = await fetch(buildUrl("/api/train"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ ticker, force_refresh: forceRefresh }),
  });
  return parseJsonOrThrow<TrainJobResponse>(response);
}

export async function fetchTrainStatus(jobId: string): Promise<TrainStatusResponse> {
  const response = await fetch(buildUrl(`/api/train/status/${encodeURIComponent(jobId)}`));
  return parseJsonOrThrow<TrainStatusResponse>(response);
}

export async function fetchMetrics(ticker: string, threshold?: number): Promise<MetricsResponse> {
  const qs = threshold !== undefined ? `?threshold=${threshold.toFixed(2)}` : "";
  const response = await fetch(buildUrl(`/api/metrics/${encodeURIComponent(ticker)}${qs}`));
  return parseJsonOrThrow<MetricsResponse>(response);
}

export async function fetchHistorical(ticker: string, days = 90): Promise<HistoricalResponse> {
  const response = await fetch(buildUrl(`/api/historical/${encodeURIComponent(ticker)}?days=${days}`));
  return parseJsonOrThrow<HistoricalResponse>(response);
}
