from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from ml_pipeline.config import PipelineConfig
from ml_pipeline.data_loader import MarketDataset, align_crypto_before_us_open, align_market_frames
from ml_pipeline.evaluate import select_optimal_threshold
from ml_pipeline.features import FeatureDataset, build_features
from ml_pipeline.inference import load_model_bundle, predict_from_features
from ml_pipeline.train import train_and_evaluate_dataset


def _make_ohlcv(dates: pd.DatetimeIndex, seed: int, start_price: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rets = rng.normal(0.0003, 0.012, size=len(dates))
    close = start_price * np.exp(np.cumsum(rets))
    open_ = np.roll(close, 1) * (1.0 + rng.normal(0.0, 0.002, size=len(dates)))
    open_[0] = start_price
    high = np.maximum(open_, close) * (1.0 + rng.uniform(0.001, 0.01, size=len(dates)))
    low = np.minimum(open_, close) * (1.0 - rng.uniform(0.001, 0.01, size=len(dates)))
    volume = rng.uniform(1e6, 5e6, size=len(dates))
    return pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=dates,
    )


def _make_synthetic_market_dataset(n_bday: int = 800, ticker: str = "QQQ") -> MarketDataset:
    bday_dates = pd.bdate_range("2020-01-02", periods=n_bday)
    cal_dates = pd.date_range(bday_dates[0] - pd.Timedelta(days=10), bday_dates[-1] + pd.Timedelta(days=5), freq="D")

    target_df = _make_ohlcv(bday_dates, seed=10, start_price=220.0)
    cross_frames = {
        "BTC-USD": _make_ohlcv(cal_dates, seed=20, start_price=9000.0),
        "ETH-USD": _make_ohlcv(cal_dates, seed=30, start_price=200.0),
        "DX-Y.NYB": _make_ohlcv(bday_dates, seed=40, start_price=97.0),
        "^TNX": _make_ohlcv(bday_dates, seed=50, start_price=2.0),
        "^VIX": _make_ohlcv(bday_dates, seed=60, start_price=18.0),
        "SPY": _make_ohlcv(bday_dates, seed=70, start_price=320.0),
    }
    now_utc = datetime(2030, 1, 1, tzinfo=UTC)
    return align_market_frames(target_df, cross_frames, ticker=ticker, now_utc=now_utc)


def test_crypto_weekend_alignment_uses_last_closed_before_us_open() -> None:
    crypto_dates = pd.to_datetime(["2025-01-10", "2025-01-11", "2025-01-12", "2025-01-13"])
    crypto_df = pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 103.0],
            "High": [100.0, 101.0, 102.0, 103.0],
            "Low": [100.0, 101.0, 102.0, 103.0],
            "Close": [100.0, 101.0, 102.0, 103.0],
            "Volume": [10.0, 11.0, 12.0, 13.0],
        },
        index=crypto_dates,
    )
    nyse_dates = pd.to_datetime(["2025-01-10", "2025-01-13", "2025-01-14"])
    aligned = align_crypto_before_us_open(
        crypto_df,
        nyse_dates,
        now_utc=datetime(2025, 1, 15, 0, 0, tzinfo=UTC),
    )
    # Monday 2025-01-13 US open (14:30 UTC) uses Sunday 2025-01-12 candle (closed 2025-01-13 00:00 UTC).
    assert aligned.loc[pd.Timestamp("2025-01-13"), "Close"] == 102.0
    # Tuesday 2025-01-14 US open uses Monday 2025-01-13 candle.
    assert aligned.loc[pd.Timestamp("2025-01-14"), "Close"] == 103.0


def test_zero_lookahead_mutation_invariance() -> None:
    bday_dates = pd.bdate_range("2022-01-03", periods=300)
    cal_dates = pd.date_range(bday_dates[0] - pd.Timedelta(days=10), bday_dates[-1] + pd.Timedelta(days=5), freq="D")

    target_df = _make_ohlcv(bday_dates, seed=101, start_price=300.0)
    cross_frames = {
        "BTC-USD": _make_ohlcv(cal_dates, seed=102, start_price=30000.0),
        "ETH-USD": _make_ohlcv(cal_dates, seed=103, start_price=2000.0),
        "DX-Y.NYB": _make_ohlcv(bday_dates, seed=104, start_price=100.0),
        "^TNX": _make_ohlcv(bday_dates, seed=105, start_price=3.5),
        "^VIX": _make_ohlcv(bday_dates, seed=106, start_price=20.0),
        "SPY": _make_ohlcv(bday_dates, seed=107, start_price=400.0),
    }
    now_utc = datetime(2030, 1, 1, tzinfo=UTC)
    ds_orig = align_market_frames(target_df, cross_frames, ticker="QQQ", now_utc=now_utc)
    feat_orig = build_features(ds_orig)

    probe_date = feat_orig.X.index[180]
    row_orig = feat_orig.X.loc[probe_date]

    # Perturb target, equities, and crypto on probe_date and all future dates.
    mut_target = target_df.copy()
    mut_target.loc[mut_target.index >= probe_date, ["Open", "High", "Low", "Close", "Volume"]] *= 1.75

    mut_cross: dict[str, pd.DataFrame] = {}
    for sym, df in cross_frames.items():
        m = df.copy()
        m.loc[m.index >= probe_date, ["Open", "High", "Low", "Close", "Volume"]] *= 1.75
        mut_cross[sym] = m

    ds_mut = align_market_frames(mut_target, mut_cross, ticker="QQQ", now_utc=now_utc)
    feat_mut = build_features(ds_mut)
    row_mut = feat_mut.X.loc[probe_date]

    pd.testing.assert_series_equal(row_orig, row_mut)


def test_no_feature_correlates_with_source_return_beyond_chance() -> None:
    ds = _make_synthetic_market_dataset(n_bday=1500, ticker="QQQ")
    feat_ds = build_features(ds)

    corrs = feat_ds.X.apply(lambda col: col.corr(feat_ds.source_return)).dropna()
    assert not corrs.empty
    max_abs_corr = float(corrs.abs().max())
    # Under null hypothesis on N~1450 independent samples, 5*sigma bound is ~0.13.
    assert max_abs_corr < 0.14, f"Potential leakage detected: max |corr|={max_abs_corr:.4f}"


def test_shuffle_label_sanity_auc_near_half(tmp_path: Path) -> None:
    ds = _make_synthetic_market_dataset(n_bday=750, ticker="QQQ")
    feat_ds = build_features(ds)

    rng = np.random.default_rng(42)
    shuffled_y = pd.Series(rng.permutation(feat_ds.y.to_numpy()), index=feat_ds.y.index)
    shuffled_ds = FeatureDataset(
        X=feat_ds.X,
        y=shuffled_y,
        source_return=feat_ds.source_return,
        close=feat_ds.close,
        latest_X=feat_ds.latest_X,
        latest_date=feat_ds.latest_date,
    )

    cfg = PipelineConfig(ticker="QQQ", models_dir=tmp_path / "models", cache_dir=tmp_path / "cache")
    res = train_and_evaluate_dataset(shuffled_ds, ticker="QQQ", config=cfg, save_artifacts=False, optuna_scale=0.15)

    oof_auc = res["metrics"]["oof"]["roc_auc"]
    hold_auc = res["metrics"]["holdout"]["roc_auc"]
    assert 0.38 <= oof_auc <= 0.62, f"Shuffled OOF AUC unexpectedly far from 0.5: {oof_auc}"
    assert 0.38 <= hold_auc <= 0.62, f"Shuffled holdout AUC unexpectedly far from 0.5: {hold_auc}"


def test_spy_skips_market_proxy_and_deterministic_end_to_end(tmp_path: Path) -> None:
    spy_cfg = PipelineConfig(ticker="SPY", models_dir=tmp_path / "models", cache_dir=tmp_path / "cache")
    assert "SPY" not in spy_cfg.all_cross_tickers

    ds = _make_synthetic_market_dataset(n_bday=720, ticker="QQQ")
    feat_ds = build_features(ds)
    cfg = PipelineConfig(ticker="QQQ", models_dir=tmp_path / "models", cache_dir=tmp_path / "cache")

    res1 = train_and_evaluate_dataset(feat_ds, ticker="QQQ", config=cfg, save_artifacts=True, optuna_scale=0.15)
    res2 = train_and_evaluate_dataset(feat_ds, ticker="QQQ", config=cfg, save_artifacts=False, optuna_scale=0.15)

    np.testing.assert_allclose(res1["oof_probs"], res2["oof_probs"], atol=1e-7)

    model_dir = cfg.models_dir / "QQQ"
    assert (model_dir / "model_bundle.joblib").exists()
    assert (model_dir / "metrics.json").exists()
    assert (model_dir / "oof_predictions.parquet").exists()
    assert (model_dir / "shap_summary.json").exists()

    bundle = load_model_bundle("QQQ", cfg.models_dir)
    pred = predict_from_features(bundle, feat_ds, as_of_date=ds.target.index[-1].strftime("%Y-%m-%d"), top_k=8)
    assert pred["signal"] in ("BULLISH", "NEUTRAL_BEARISH")
    assert 0.0 <= pred["probability"] <= 1.0
    assert len(pred["drivers"]) == 8
    assert all("shap_value" in d and "direction" in d for d in pred["drivers"])


def test_threshold_selection_fallback_f05() -> None:
    y = np.array([0, 0, 0, 0, 0, 0, 1, 1, 0, 1])
    probs = np.array([0.52, 0.54, 0.55, 0.56, 0.57, 0.58, 0.53, 0.59, 0.61, 0.51])
    thr, rule = select_optimal_threshold(y, probs, precision_floor=0.60)
    assert 0.50 <= thr <= 0.85
    assert rule == "fallback_max_f0.5"
