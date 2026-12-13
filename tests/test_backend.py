from __future__ import annotations

import asyncio
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
import joblib
import numpy as np
import pandas as pd
import pytest

from backend.main import create_app
from backend.services import BackendSettings
from ml_pipeline.data_loader import MarketDataset, align_market_frames


def _make_ohlcv(dates: pd.DatetimeIndex, seed: int, start: float) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = start * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=len(dates))))
    return pd.DataFrame(
        {
            "Open": close * 0.999,
            "High": close * 1.005,
            "Low": close * 0.995,
            "Close": close,
            "Volume": rng.uniform(1e6, 2e6, size=len(dates)),
        },
        index=dates,
    )


def _mock_market_dataset(ticker: str = "QQQ", n_bday: int = 120) -> MarketDataset:
    bday = pd.bdate_range("2025-01-02", periods=n_bday)
    cal = pd.date_range(bday[0] - pd.Timedelta(days=10), bday[-1] + pd.Timedelta(days=5), freq="D")
    target_df = _make_ohlcv(bday, seed=1, start=450.0)
    cross = {
        "BTC-USD": _make_ohlcv(cal, seed=2, start=90000.0),
        "ETH-USD": _make_ohlcv(cal, seed=3, start=3000.0),
        "DX-Y.NYB": _make_ohlcv(bday, seed=4, start=105.0),
        "^TNX": _make_ohlcv(bday, seed=5, start=4.2),
        "^VIX": _make_ohlcv(bday, seed=6, start=16.0),
        "SPY": _make_ohlcv(bday, seed=7, start=550.0),
    }
    return align_market_frames(target_df, cross, ticker=ticker, now_utc=datetime(2030, 1, 1, tzinfo=UTC))


def _seed_model_artifacts(models_dir: Path, ticker: str = "QQQ") -> None:
    out_dir = models_dir / ticker
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump({"ticker": ticker, "model_version": "1.0.0", "threshold": 0.62}, out_dir / "model_bundle.joblib")

    dates = pd.bdate_range("2025-01-02", periods=60)
    probs = np.linspace(0.35, 0.85, 60)
    y = (np.arange(60) % 3 == 0).astype(int)
    close = np.linspace(440.0, 490.0, 60)
    pd.DataFrame({"date": dates, "prob": probs, "y": y, "close": close}).to_parquet(
        out_dir / "oof_predictions.parquet", index=False
    )

    hold_dates = pd.bdate_range("2025-04-01", periods=30)
    pd.DataFrame(
        {
            "date": hold_dates,
            "prob": np.linspace(0.40, 0.82, 30),
            "y": (np.arange(30) % 2 == 0).astype(int),
            "close": np.linspace(490.0, 515.0, 30),
        }
    ).to_parquet(out_dir / "holdout_predictions.parquet", index=False)

    cm = {"matrix": [[25, 15], [5, 15]], "tn": 25, "fp": 15, "fn": 5, "tp": 15}
    base_metric = {
        "threshold": 0.62,
        "n_samples": 60,
        "positive_rate": 0.3333,
        "precision": 0.5,
        "recall": 0.75,
        "f1": 0.6,
        "accuracy": 0.6667,
        "balanced_accuracy": 0.6875,
        "roc_auc": 0.72,
        "pr_auc": 0.65,
        "mcc": 0.35,
        "coverage": 0.5,
        "n_signaled": 30,
        "mean_signaled_return": 0.0021,
        "mean_all_return": 0.0008,
        "confusion_matrix": cm,
    }
    metrics_payload = {
        "ticker": ticker,
        "model_version": "1.0.0",
        "train_date": "2026-12-13T00:00:00Z",
        "selected_threshold": 0.62,
        "threshold_rule": "max_f1_precision_ge_0.60",
        "oof": base_metric,
        "holdout": base_metric,
        "baselines_oof": {
            "always_bullish": base_metric,
            "majority_class": base_metric,
            "logistic_only": base_metric,
        },
        "baselines_holdout": {
            "always_bullish": base_metric,
            "majority_class": base_metric,
            "logistic_only": base_metric,
        },
        "baseline_assessment_oof": {"beats_all_baselines": True, "statement": "Ensemble beats baselines."},
        "baseline_assessment_holdout": {"beats_all_baselines": True, "statement": "Ensemble beats baselines."},
        "pr_curve_oof": [{"precision": 0.6, "recall": 0.7, "threshold": 0.62}],
        "pr_curve_holdout": [{"precision": 0.6, "recall": 0.7, "threshold": 0.62}],
        "fold_stats": [{"fold": 1, "train_size": 100, "val_size": 20, "train_pos_rate": 0.3, "val_pos_rate": 0.3}],
        "split_summary": {"total_samples": 90, "oof_samples": 60, "holdout_samples": 30},
    }
    with (out_dir / "metrics.json").open("w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh)

    with (out_dir / "shap_summary.json").open("w", encoding="utf-8") as fh:
        json.dump([{"feature": "btc_ret_5d", "mean_abs_shap": 0.04, "mean_signed_shap": 0.02}], fh)


@pytest.mark.asyncio
async def test_health_and_error_handlers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = BackendSettings(models_dir=tmp_path / "models", data_cache_dir=tmp_path / "cache")
    app = create_app(settings)

    monkeypatch.setattr("backend.services.validate_ticker_exists", lambda sym, cache_dir: sym == "QQQ")

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.get("/api/health")
        assert res.status_code == 200
        assert res.json()["status"] == "ok"
        assert "X-Request-ID" in res.headers

        bad = await client.get("/api/predict/BAD$TICKER")
        assert bad.status_code == 422
        assert bad.json()["error"] == "INVALID_TICKER"

        missing = await client.get("/api/predict/ZZZZ")
        assert missing.status_code == 404
        assert missing.json()["error"] == "TICKER_NOT_FOUND"

        def _raise_upstream(_sym: str, _cache: Path) -> bool:
            raise RuntimeError("Yahoo timeout")

        monkeypatch.setattr("backend.services.validate_ticker_exists", _raise_upstream)
        outage = await client.get("/api/predict/AAPL")
        assert outage.status_code == 503
        assert outage.json()["error"] == "UPSTREAM_UNAVAILABLE"


@pytest.mark.asyncio
async def test_train_status_and_duplicate_lock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = BackendSettings(models_dir=tmp_path / "models", data_cache_dir=tmp_path / "cache")
    app = create_app(settings)

    monkeypatch.setattr("backend.services.validate_ticker_exists", lambda sym, cache_dir: True)

    def _slow_train(ticker: str, cfg: Any, force_refresh: bool) -> dict[str, Any]:
        time.sleep(0.15)
        _seed_model_artifacts(cfg.models_dir, ticker=ticker)
        return {"ticker": ticker, "selected_threshold": 0.62}

    monkeypatch.setattr("backend.services.run_training_pipeline", _slow_train)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r1 = await client.post("/api/train", json={"ticker": "qqq"})
        assert r1.status_code == 202
        job_id = r1.json()["job_id"]
        assert r1.json()["ticker"] == "QQQ"

        r_dup = await client.post("/api/train", json={"ticker": "QQQ"})
        assert r_dup.status_code == 429
        assert r_dup.json()["error"] == "TRAINING_IN_PROGRESS"

        for _ in range(20):
            st = await client.get(f"/api/train/status/{job_id}")
            assert st.status_code == 200
            if st.json()["status"] == "completed":
                break
            await asyncio.sleep(0.05)

        assert st.json()["status"] == "completed"
        assert st.json()["metrics"]["selected_threshold"] == 0.62

        missing_job = await client.get("/api/train/status/nonexistent")
        assert missing_job.status_code == 404


@pytest.mark.asyncio
async def test_predict_autotrains_when_missing_and_predicts_when_present(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = BackendSettings(models_dir=tmp_path / "models", data_cache_dir=tmp_path / "cache")
    app = create_app(settings)

    monkeypatch.setattr("backend.services.validate_ticker_exists", lambda sym, cache_dir: True)
    monkeypatch.setattr("backend.services.run_training_pipeline", lambda t, c, f: {"ticker": t})

    mock_ds = _mock_market_dataset("QQQ")
    load_calls = 0

    def _mock_load(cfg: Any, force_refresh: bool = False) -> MarketDataset:
        nonlocal load_calls
        load_calls += 1
        return mock_ds

    monkeypatch.setattr("backend.services.load_cross_market_data", _mock_load)
    monkeypatch.setattr(
        "backend.services.predict_from_features",
        lambda bundle, feat_ds, as_of_date, top_k=8: {
            "ticker": "QQQ",
            "signal": "BULLISH",
            "probability": 0.71,
            "threshold": 0.62,
            "drivers": [
                {"feature": f"f_{i}", "shap_value": 0.05 - i * 0.01, "feature_value": 0.1, "direction": "bullish"}
                for i in range(8)
            ],
            "as_of": as_of_date,
            "target_date": feat_ds.latest_date.strftime("%Y-%m-%d"),
            "model_version": "1.0.0",
        },
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_missing = await client.get("/api/predict/QQQ")
        assert r_missing.status_code == 202
        assert "job_id" in r_missing.json()

        _seed_model_artifacts(settings.models_dir, "QQQ")
        r_pred1 = await client.get("/api/predict/QQQ")
        assert r_pred1.status_code == 200
        body = r_pred1.json()
        assert body["signal"] == "BULLISH"
        assert len(body["drivers"]) == 8

        # Second call + historical call must hit the 15-min TTL market cache.
        r_pred2 = await client.get("/api/predict/QQQ")
        assert r_pred2.status_code == 200
        r_hist = await client.get("/api/historical/QQQ?days=30")
        assert r_hist.status_code == 200
        assert len(r_hist.json()["series"]) == 30
        assert load_calls == 1


@pytest.mark.asyncio
async def test_metrics_live_threshold_recompute_and_validation(tmp_path: Path) -> None:
    settings = BackendSettings(models_dir=tmp_path / "models", data_cache_dir=tmp_path / "cache")
    app = create_app(settings)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        r_404 = await client.get("/api/metrics/QQQ")
        assert r_404.status_code == 404

        _seed_model_artifacts(settings.models_dir, "QQQ")
        r_low = await client.get("/api/metrics/QQQ?threshold=0.52")
        r_high = await client.get("/api/metrics/QQQ?threshold=0.78")
        assert r_low.status_code == 200
        assert r_high.status_code == 200
        assert r_low.json()["active_threshold"] == 0.52
        assert r_high.json()["active_threshold"] == 0.78
        assert r_low.json()["oof"]["n_signaled"] > r_high.json()["oof"]["n_signaled"]
        assert len(r_high.json()["pr_curve_oof"]) >= 1

        r_bad = await client.get("/api/metrics/QQQ?threshold=0.95")
        assert r_bad.status_code == 422
