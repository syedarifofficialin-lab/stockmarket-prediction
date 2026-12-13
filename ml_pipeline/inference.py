from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import shap

from ml_pipeline.config import PipelineConfig
from ml_pipeline.data_loader import load_cross_market_data, sanitize_ticker
from ml_pipeline.features import FeatureDataset, build_features


def load_model_bundle(ticker: str, models_dir: Path) -> dict[str, Any]:
    """Load persisted model bundle for a ticker."""
    sym = sanitize_ticker(ticker)
    bundle_path = Path(models_dir) / sym / "model_bundle.joblib"
    if not bundle_path.exists():
        raise FileNotFoundError(f"No trained model bundle found for {sym} at {bundle_path}")
    return joblib.load(bundle_path)


def _extract_single_row_shap(
    explainer: shap.TreeExplainer,
    X_row: np.ndarray,
) -> np.ndarray:
    vals = explainer.shap_values(X_row)
    if isinstance(vals, list):
        arr = np.asarray(vals[1], dtype=float)
    else:
        arr = np.asarray(vals, dtype=float)
        if arr.ndim == 3:
            arr = arr[:, :, 1]
    return arr[0]


def predict_from_features(
    bundle: dict[str, Any],
    feat_ds: FeatureDataset,
    as_of_date: str,
    top_k: int = 8,
) -> dict[str, Any]:
    """Run calibrated inference and top-K SHAP driver attribution on latest causal row."""
    preprocessor = bundle["preprocessor"]
    feature_list: list[str] = list(bundle["feature_list"])
    xgb_model = bundle["xgb_model"]
    lgbm_model = bundle["lgbm_model"]
    logreg_model = bundle["logreg_model"]
    meta_learner = bundle["meta_learner"]
    calibrator = bundle["calibrator"]
    threshold = float(bundle["threshold"])

    X_latest_df = feat_ds.latest_X
    X_arr = preprocessor.transform(X_latest_df)

    base_probs = np.column_stack(
        [
            xgb_model.predict_proba(X_arr)[:, 1],
            lgbm_model.predict_proba(X_arr)[:, 1],
            logreg_model.predict_proba(X_arr)[:, 1],
        ]
    )
    raw_meta = meta_learner.predict_proba(base_probs)[:, 1]
    cal_prob = float(np.clip(calibrator.predict(raw_meta)[0], 0.0, 1.0))
    signal = "BULLISH" if cal_prob >= threshold else "NEUTRAL_BEARISH"

    xgb_shap = _extract_single_row_shap(shap.TreeExplainer(xgb_model), X_arr)
    lgbm_shap = _extract_single_row_shap(shap.TreeExplainer(lgbm_model), X_arr)
    blended_shap = 0.5 * (xgb_shap + lgbm_shap)

    top_indices = np.argsort(-np.abs(blended_shap))[:top_k]
    drivers: list[dict[str, Any]] = []
    for idx in top_indices:
        fname = feature_list[int(idx)]
        sval = float(blended_shap[int(idx)])
        raw_val = X_latest_df[fname].iloc[0] if fname in X_latest_df.columns else np.nan
        fval = None if pd_isna(raw_val) else round(float(raw_val), 6)
        drivers.append(
            {
                "feature": fname,
                "shap_value": round(sval, 6),
                "feature_value": fval,
                "direction": "bullish" if sval >= 0.0 else "bearish",
            }
        )

    return {
        "ticker": bundle["ticker"],
        "signal": signal,
        "probability": round(cal_prob, 6),
        "threshold": round(threshold, 4),
        "drivers": drivers,
        "as_of": as_of_date,
        "target_date": feat_ds.latest_date.strftime("%Y-%m-%d"),
        "model_version": str(bundle["model_version"]),
    }


def pd_isna(val: Any) -> bool:
    """Safely check whether a scalar value is NaN or infinite."""
    try:
        return bool(np.isnan(val) or np.isinf(val))
    except TypeError:
        return val is None


def predict_next_day(
    ticker: str,
    config: PipelineConfig | None = None,
    force_refresh: bool = False,
    top_k: int = 8,
) -> dict[str, Any]:
    """Load trained bundle, fetch latest t-1 market data, and return next-day signal."""
    sym = sanitize_ticker(ticker)
    cfg = config or PipelineConfig(ticker=sym)
    bundle = load_model_bundle(sym, cfg.models_dir)
    market_ds = load_cross_market_data(cfg, force_refresh=force_refresh)
    feat_ds = build_features(
        market_ds,
        vol_window=cfg.target_vol_window,
        vol_mult=cfg.target_vol_multiplier,
    )
    as_of_date = market_ds.target.index[-1].strftime("%Y-%m-%d")
    return predict_from_features(bundle, feat_ds, as_of_date=as_of_date, top_k=top_k)
