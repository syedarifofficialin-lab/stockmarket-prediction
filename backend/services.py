from __future__ import annotations

import asyncio
import contextvars
import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

import pandas as pd
from pydantic_settings import BaseSettings, SettingsConfigDict

from backend.cache import TickerLockManager, TTLCache
from backend.schemas import (
    HistoricalPoint,
    HistoricalResponse,
    MetricsResponse,
    PredictResponse,
    TrainJobResponse,
    TrainStatusResponse,
)
from ml_pipeline.config import DATA_CACHE_DIR, MODEL_VERSION, MODELS_DIR, PipelineConfig
from ml_pipeline.data_loader import (
    MarketDataset,
    load_cross_market_data,
    sanitize_ticker,
    validate_ticker_exists,
)
from ml_pipeline.evaluate import compute_classification_metrics
from ml_pipeline.features import build_features
from ml_pipeline.inference import load_model_bundle, predict_from_features
from ml_pipeline.train import run_training_pipeline

request_id_ctx: contextvars.ContextVar[str] = contextvars.ContextVar("request_id", default="-")


class JsonLogFormatter(logging.Formatter):
    """Format log records as single-line structured JSON with request IDs."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(UTC).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "request_id": request_id_ctx.get(),
            "message": record.getMessage(),
        }
        for key in ("method", "path", "status_code", "duration_ms", "ticker", "job_id"):
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload)


def configure_logging(level: str = "INFO") -> None:
    """Configure root logger with structured JSON output."""
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    root = logging.getLogger()
    root.handlers.clear()
    root.addHandler(handler)
    root.setLevel(getattr(logging, level.upper(), logging.INFO))


class BackendSettings(BaseSettings):
    """Runtime settings loaded from environment variables or .env file."""

    cors_origins: str = "http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173"
    models_dir: Path = MODELS_DIR
    data_cache_dir: Path = DATA_CACHE_DIR
    market_cache_ttl_seconds: int = 900
    log_level: str = "INFO"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    @property
    def cors_origin_list(self) -> list[str]:
        """Parse comma-separated CORS origins."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


class ServiceError(Exception):
    """Base domain error mapped to HTTP status codes."""

    status_code: int = 500
    error_code: str = "INTERNAL_ERROR"

    def __init__(self, detail: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(detail)
        self.detail = detail
        self.details = details


class TickerValidationError(ServiceError):
    status_code = 422
    error_code = "INVALID_TICKER"


class TickerNotFoundError(ServiceError):
    status_code = 404
    error_code = "TICKER_NOT_FOUND"


class ModelNotFoundError(ServiceError):
    status_code = 404
    error_code = "NOT_FOUND"


class DuplicateTrainingError(ServiceError):
    status_code = 429
    error_code = "TRAINING_IN_PROGRESS"


class UpstreamDataError(ServiceError):
    status_code = 503
    error_code = "UPSTREAM_UNAVAILABLE"


@dataclass
class _TrainingJob:
    job_id: str
    ticker: str
    status: str
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    error: str | None = None
    metrics: dict[str, Any] | None = None


logger = logging.getLogger(__name__)


class PredictorService:
    """Async service layer orchestrating training jobs, inference, metrics, and caching."""

    def __init__(self, settings: BackendSettings | None = None) -> None:
        self.settings = settings or BackendSettings()
        self.market_cache: TTLCache[MarketDataset] = TTLCache(
            default_ttl_seconds=self.settings.market_cache_ttl_seconds
        )
        self.ticker_exists_cache: TTLCache[bool] = TTLCache(
            default_ttl_seconds=self.settings.market_cache_ttl_seconds
        )
        self.lock_manager = TickerLockManager()
        self._jobs: dict[str, _TrainingJob] = {}
        self._active_ticker_jobs: dict[str, str] = {}
        self._tasks: set[asyncio.Task[None]] = set()

    def _pipeline_config(self, ticker: str) -> PipelineConfig:
        return PipelineConfig(
            ticker=ticker,
            cache_dir=self.settings.data_cache_dir,
            models_dir=self.settings.models_dir,
        )

    def _model_bundle_path(self, ticker: str) -> Path:
        return self.settings.models_dir / ticker / "model_bundle.joblib"

    async def validate_ticker(self, ticker: str, check_exists: bool = True) -> str:
        """Validate ticker format and optionally verify existence via yfinance."""
        try:
            sym = sanitize_ticker(ticker)
        except ValueError as exc:
            raise TickerValidationError(str(exc)) from exc

        if not check_exists:
            return sym

        if self._model_bundle_path(sym).exists() or self.market_cache.get(sym) is not None:
            return sym

        cached_exists = self.ticker_exists_cache.get(sym)
        if cached_exists is True:
            return sym
        if cached_exists is False:
            raise TickerNotFoundError(f"Ticker {sym} was not found on Yahoo Finance.")

        try:
            exists = await asyncio.to_thread(validate_ticker_exists, sym, self.settings.data_cache_dir)
        except Exception as exc:
            raise UpstreamDataError(f"Failed to verify ticker {sym}: {exc}") from exc

        self.ticker_exists_cache.set(sym, exists)
        if not exists:
            raise TickerNotFoundError(f"Ticker {sym} was not found on Yahoo Finance.")
        return sym

    async def _get_market_dataset(self, ticker: str, force_refresh: bool = False) -> MarketDataset:
        if not force_refresh:
            cached = self.market_cache.get(ticker)
            if cached is not None:
                return cached

        cfg = self._pipeline_config(ticker)
        try:
            ds = await asyncio.to_thread(load_cross_market_data, cfg, force_refresh)
        except ValueError as exc:
            raise TickerNotFoundError(str(exc)) from exc
        except Exception as exc:
            raise UpstreamDataError(f"Market data unavailable for {ticker}: {exc}") from exc

        self.market_cache.set(ticker, ds)
        return ds

    def active_job_count(self) -> int:
        """Count queued or running background training jobs."""
        return len(self._active_ticker_jobs)

    async def start_training(self, ticker: str, force_refresh: bool = False) -> TrainJobResponse:
        """Schedule background model training under a per-ticker lock."""
        sym = await self.validate_ticker(ticker, check_exists=True)

        existing_job_id = self._active_ticker_jobs.get(sym)
        lock = self.lock_manager.get_lock(sym)
        if existing_job_id is not None or lock.locked():
            raise DuplicateTrainingError(
                f"Training is already in progress for {sym}.",
                details={"ticker": sym, "active_job_id": existing_job_id},
            )

        job_id = uuid4().hex[:12]
        now_iso = datetime.now(UTC).isoformat()
        job = _TrainingJob(job_id=job_id, ticker=sym, status="queued", created_at=now_iso)
        self._jobs[job_id] = job
        self._active_ticker_jobs[sym] = job_id

        task = asyncio.create_task(self._run_training_task(job_id, sym, force_refresh))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

        return TrainJobResponse(
            job_id=job_id,
            ticker=sym,
            status="queued",
            message=f"Training queued for {sym}.",
        )

    async def _run_training_task(self, job_id: str, ticker: str, force_refresh: bool) -> None:
        job = self._jobs[job_id]
        lock = self.lock_manager.get_lock(ticker)
        try:
            async with lock:
                job.status = "running"
                job.started_at = datetime.now(UTC).isoformat()
                logger.info("Started background training", extra={"ticker": ticker, "job_id": job_id})
                cfg = self._pipeline_config(ticker)
                metrics = await asyncio.to_thread(run_training_pipeline, ticker, cfg, force_refresh)
                job.metrics = metrics
                job.status = "completed"
                job.finished_at = datetime.now(UTC).isoformat()
                self.market_cache.invalidate(ticker)
                logger.info("Completed background training", extra={"ticker": ticker, "job_id": job_id})
        except Exception as exc:
            job.status = "failed"
            job.error = str(exc)
            job.finished_at = datetime.now(UTC).isoformat()
            logger.exception("Background training failed", extra={"ticker": ticker, "job_id": job_id})
        finally:
            if self._active_ticker_jobs.get(ticker) == job_id:
                self._active_ticker_jobs.pop(ticker, None)

    async def get_job_status(self, job_id: str) -> TrainStatusResponse:
        """Return training job progress and final metrics if completed."""
        job = self._jobs.get(job_id)
        if job is None:
            raise ModelNotFoundError(f"Training job {job_id!r} not found.")
        return TrainStatusResponse(
            job_id=job.job_id,
            ticker=job.ticker,
            status=job.status,  # type: ignore[arg-type]
            created_at=job.created_at,
            started_at=job.started_at,
            finished_at=job.finished_at,
            error=job.error,
            metrics=job.metrics,
        )

    async def predict(self, ticker: str) -> tuple[int, PredictResponse | TrainJobResponse]:
        """Predict next-day signal or auto-trigger background training (202) if unbuilt."""
        sym = await self.validate_ticker(ticker, check_exists=True)

        if not self._model_bundle_path(sym).exists():
            active_id = self._active_ticker_jobs.get(sym)
            if active_id is not None:
                job = self._jobs[active_id]
                return 202, TrainJobResponse(
                    job_id=job.job_id,
                    ticker=sym,
                    status=job.status,  # type: ignore[arg-type]
                    message=f"Model for {sym} is currently training.",
                )
            queued = await self.start_training(sym, force_refresh=False)
            return 202, queued

        market_ds = await self._get_market_dataset(sym)
        cfg = self._pipeline_config(sym)

        def _infer() -> dict[str, Any]:
            bundle = load_model_bundle(sym, cfg.models_dir)
            feat_ds = build_features(
                market_ds,
                vol_window=cfg.target_vol_window,
                vol_mult=cfg.target_vol_multiplier,
            )
            as_of_date = market_ds.target.index[-1].strftime("%Y-%m-%d")
            return predict_from_features(bundle, feat_ds, as_of_date=as_of_date, top_k=8)

        payload = await asyncio.to_thread(_infer)
        return 200, PredictResponse(**payload)

    async def get_metrics(self, ticker: str, threshold: float | None = None) -> MetricsResponse:
        """Load stored metrics and optionally recompute OOF/holdout stats at a custom threshold."""
        sym = await self.validate_ticker(ticker, check_exists=False)
        model_dir = self.settings.models_dir / sym
        metrics_path = model_dir / "metrics.json"
        oof_path = model_dir / "oof_predictions.parquet"
        hold_path = model_dir / "holdout_predictions.parquet"
        shap_path = model_dir / "shap_summary.json"

        if not metrics_path.exists() or not oof_path.exists():
            raise ModelNotFoundError(f"No trained metrics found for {sym}. Train the model first.")

        def _load_and_compute() -> dict[str, Any]:
            with metrics_path.open("r", encoding="utf-8") as fh:
                data = json.load(fh)

            shap_summary: list[dict[str, Any]] = []
            if shap_path.exists():
                with shap_path.open("r", encoding="utf-8") as fh:
                    shap_summary = json.load(fh)

            active_thr = float(data["selected_threshold"]) if threshold is None else round(float(threshold), 4)
            oof_data = data["oof"]
            hold_data = data["holdout"]

            if threshold is not None:
                oof_df = pd.read_parquet(oof_path)
                oof_returns = oof_df["close"].pct_change().to_numpy()
                oof_data = compute_classification_metrics(
                    oof_df["y"].to_numpy(),
                    oof_df["prob"].to_numpy(),
                    threshold=active_thr,
                    returns=oof_returns,
                )
                if hold_path.exists():
                    hold_df = pd.read_parquet(hold_path)
                    hold_returns = hold_df["close"].pct_change().to_numpy()
                    hold_data = compute_classification_metrics(
                        hold_df["y"].to_numpy(),
                        hold_df["prob"].to_numpy(),
                        threshold=active_thr,
                        returns=hold_returns,
                    )

            return {
                "ticker": data["ticker"],
                "model_version": data["model_version"],
                "train_date": data["train_date"],
                "selected_threshold": float(data["selected_threshold"]),
                "active_threshold": active_thr,
                "threshold_rule": data["threshold_rule"],
                "oof": oof_data,
                "holdout": hold_data,
                "baselines_oof": data["baselines_oof"],
                "baselines_holdout": data["baselines_holdout"],
                "baseline_assessment_oof": data["baseline_assessment_oof"],
                "baseline_assessment_holdout": data["baseline_assessment_holdout"],
                "pr_curve_oof": data.get("pr_curve_oof", []),
                "pr_curve_holdout": data.get("pr_curve_holdout", []),
                "fold_stats": data.get("fold_stats", []),
                "split_summary": data.get("split_summary", {}),
                "shap_summary": shap_summary,
            }

        result = await asyncio.to_thread(_load_and_compute)
        return MetricsResponse(**result)

    async def get_historical(self, ticker: str, days: int = 90) -> HistoricalResponse:
        """Return aligned stock, BTC, DXY closes and historical out-of-sample signals."""
        sym = await self.validate_ticker(ticker, check_exists=True)
        market_ds = await self._get_market_dataset(sym)

        def _build_series() -> HistoricalResponse:
            model_dir = self.settings.models_dir / sym
            metrics_path = model_dir / "metrics.json"
            oof_path = model_dir / "oof_predictions.parquet"
            hold_path = model_dir / "holdout_predictions.parquet"

            threshold = 0.5
            if metrics_path.exists():
                with metrics_path.open("r", encoding="utf-8") as fh:
                    threshold = float(json.load(fh).get("selected_threshold", 0.5))

            pred_map: dict[str, tuple[float, int]] = {}
            for p_path in (oof_path, hold_path):
                if p_path.exists():
                    df_p = pd.read_parquet(p_path)
                    for _, row in df_p.iterrows():
                        d_str = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
                        pred_map[d_str] = (float(row["prob"]), int(row["y"]))

            target_tail = market_ds.target.iloc[-days:]
            btc_df = market_ds.crypto_aligned_open.get("BTC-USD")
            dxy_df = market_ds.equities.get("DX-Y.NYB")

            points: list[HistoricalPoint] = []
            for dt, row in target_tail.iterrows():
                d_str = pd.Timestamp(dt).strftime("%Y-%m-%d")
                btc_val: float | None = None
                if btc_df is not None and dt in btc_df.index:
                    raw_btc = btc_df.loc[dt, "Close"]
                    if pd.notna(raw_btc):
                        btc_val = round(float(raw_btc), 4)

                dxy_val: float | None = None
                if dxy_df is not None and dt in dxy_df.index:
                    raw_dxy = dxy_df.loc[dt, "Close"]
                    if pd.notna(raw_dxy):
                        dxy_val = round(float(raw_dxy), 4)

                prob_val: float | None = None
                sig_val: str | None = None
                y_val: int | None = None
                if d_str in pred_map:
                    prob_val, y_val = pred_map[d_str]
                    prob_val = round(prob_val, 6)
                    sig_val = "BULLISH" if prob_val >= threshold else "NEUTRAL_BEARISH"

                points.append(
                    HistoricalPoint(
                        date=d_str,
                        stock_close=round(float(row["Close"]), 4),
                        btc_close=btc_val,
                        dxy_close=dxy_val,
                        prob=prob_val,
                        signal=sig_val,  # type: ignore[arg-type]
                        y=y_val,
                    )
                )

            return HistoricalResponse(
                ticker=sym,
                days=days,
                threshold=round(threshold, 4),
                series=points,
            )

        return await asyncio.to_thread(_build_series)

    def health_summary(self) -> dict[str, Any]:
        """Return health metadata."""
        return {
            "status": "ok",
            "version": MODEL_VERSION,
            "models_dir": str(self.settings.models_dir),
            "cached_market_entries": self.market_cache.size(),
            "active_jobs": self.active_job_count(),
        }
