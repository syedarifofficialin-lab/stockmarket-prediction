from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from ml_pipeline.config import DEFAULT_TICKER, TICKER_PATTERN

_TICKER_RE = re.compile(TICKER_PATTERN)


class ErrorResponse(BaseModel):
    """Standard typed error envelope for all HTTP error responses."""

    error: str
    detail: str
    status_code: int
    request_id: str | None = None
    details: dict[str, Any] | None = None


class TrainRequest(BaseModel):
    """Request body for starting a background model training job."""

    ticker: str = Field(default=DEFAULT_TICKER, min_length=1, max_length=12)
    force_refresh: bool = False

    @field_validator("ticker")
    @classmethod
    def validate_ticker(cls, v: str) -> str:
        """Normalize and validate ticker against allowed symbol characters."""
        cleaned = v.strip().upper()
        if not _TICKER_RE.match(cleaned):
            raise ValueError(f"Invalid ticker symbol: {v!r}")
        return cleaned


class TrainJobResponse(BaseModel):
    """Response returned when a training job is queued or already running."""

    job_id: str
    ticker: str
    status: Literal["queued", "running", "completed", "failed"]
    message: str


class TrainStatusResponse(BaseModel):
    """Detailed status and optional final metrics for a training job."""

    job_id: str
    ticker: str
    status: Literal["queued", "running", "completed", "failed"]
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    metrics: dict[str, Any] | None = None


class ShapDriver(BaseModel):
    """Single feature SHAP attribution driver for next-day inference."""

    feature: str
    shap_value: float
    feature_value: float | None = None
    direction: Literal["bullish", "bearish"]


class PredictResponse(BaseModel):
    """Next-day directional prediction payload with SHAP feature drivers."""

    ticker: str
    signal: Literal["BULLISH", "NEUTRAL_BEARISH"]
    probability: float
    threshold: float
    drivers: list[ShapDriver]
    as_of: str
    target_date: str
    model_version: str


class ConfusionMatrixSchema(BaseModel):
    """2x2 confusion matrix counts."""

    matrix: list[list[int]]
    tn: int
    fp: int
    fn: int
    tp: int


class ClassificationMetricsSchema(BaseModel):
    """Full classification, ranking, coverage, and return metrics."""

    threshold: float
    n_samples: int
    positive_rate: float
    precision: float
    recall: float
    f1: float
    accuracy: float
    balanced_accuracy: float
    roc_auc: float
    pr_auc: float
    mcc: float
    coverage: float
    n_signaled: int
    mean_signaled_return: float | None = None
    mean_all_return: float | None = None
    confusion_matrix: ConfusionMatrixSchema


class PRPoint(BaseModel):
    """Single precision-recall curve coordinate."""

    precision: float
    recall: float
    threshold: float


class MetricsResponse(BaseModel):
    """Validation metrics, baselines, PR curves, and SHAP summary for a ticker."""

    ticker: str
    model_version: str
    train_date: str
    selected_threshold: float
    active_threshold: float
    threshold_rule: str
    oof: ClassificationMetricsSchema
    holdout: ClassificationMetricsSchema
    baselines_oof: dict[str, ClassificationMetricsSchema]
    baselines_holdout: dict[str, ClassificationMetricsSchema]
    baseline_assessment_oof: dict[str, Any]
    baseline_assessment_holdout: dict[str, Any]
    pr_curve_oof: list[PRPoint]
    pr_curve_holdout: list[PRPoint]
    fold_stats: list[dict[str, Any]]
    split_summary: dict[str, Any]
    shap_summary: list[dict[str, Any]]


class HistoricalPoint(BaseModel):
    """Aligned daily close and historical out-of-sample signal observation."""

    date: str
    stock_close: float
    btc_close: float | None = None
    dxy_close: float | None = None
    prob: float | None = None
    signal: Literal["BULLISH", "NEUTRAL_BEARISH"] | None = None
    y: int | None = None


class HistoricalResponse(BaseModel):
    """Aligned cross-market historical price and signal series."""

    ticker: str
    days: int
    threshold: float
    series: list[HistoricalPoint]


class HealthResponse(BaseModel):
    """Service liveness and operational cache/job summary."""

    status: Literal["ok"]
    version: str
    models_dir: str
    cached_market_entries: int
    active_jobs: int
