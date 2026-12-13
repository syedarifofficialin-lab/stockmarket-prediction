from __future__ import annotations

import json
import logging
import random
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import optuna
import pandas as pd
import shap
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from ml_pipeline.config import (
    MODEL_VERSION,
    OPTUNA_LGBM_TRIALS,
    OPTUNA_LOGREG_TRIALS,
    OPTUNA_XGB_TRIALS,
    PipelineConfig,
)
from ml_pipeline.data_loader import load_cross_market_data, sanitize_ticker
from ml_pipeline.evaluate import (
    assess_vs_baselines,
    compute_baselines,
    compute_classification_metrics,
    compute_pr_curve_points,
    select_optimal_threshold,
)
from ml_pipeline.features import CorrelationFilter, FeatureDataset, build_features

logger = logging.getLogger(__name__)
optuna.logging.set_verbosity(optuna.logging.WARNING)


def set_global_seeds(seed: int) -> None:
    """Fix random seeds for deterministic training."""
    random.seed(seed)
    np.random.seed(seed)


def expanding_walk_forward_splits(
    n_samples: int,
    n_folds: int,
    purge_gap: int,
    min_train_fraction: float = 0.30,
    min_train_floor: int = 80,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Generate expanding-window walk-forward indices with a purge+embargo gap."""
    min_train = max(min_train_floor, int(n_samples * min_train_fraction))
    available = n_samples - min_train
    if available < n_folds * 15:
        raise ValueError(f"Not enough samples ({n_samples}) for {n_folds} walk-forward folds.")

    val_size = available // n_folds
    splits: list[tuple[np.ndarray, np.ndarray]] = []
    for k in range(n_folds):
        val_start = min_train + k * val_size
        val_end = n_samples if k == n_folds - 1 else val_start + val_size
        train_end = val_start - purge_gap
        if train_end < max(30, min_train_floor - purge_gap):
            continue
        train_idx = np.arange(0, train_end, dtype=int)
        val_idx = np.arange(val_start, val_end, dtype=int)
        if len(val_idx) > 0:
            splits.append((train_idx, val_idx))

    if len(splits) < n_folds:
        raise ValueError(f"Generated only {len(splits)} valid folds out of requested {n_folds}.")
    return splits


def _make_preprocessor(corr_threshold: float) -> Pipeline:
    return Pipeline(
        [
            ("corr_filter", CorrelationFilter(threshold=corr_threshold)),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )


def _split_for_early_stopping(
    X_arr: np.ndarray,
    y_arr: np.ndarray,
    purge_gap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None]:
    n = len(X_arr)
    es_val_len = max(30, int(n * 0.15))
    gap = min(purge_gap, max(5, n // 10))
    fit_end = n - es_val_len - gap
    if fit_end < 60:
        return X_arr, y_arr, None, None
    return X_arr[:fit_end], y_arr[:fit_end], X_arr[fit_end + gap :], y_arr[fit_end + gap :]


def _fit_xgb(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: dict[str, Any],
    seed: int,
    purge_gap: int,
) -> xgb.XGBClassifier:
    X_fit, y_fit, X_es, y_es = _split_for_early_stopping(X_train, y_train, purge_gap)
    use_es = X_es is not None and y_es is not None and len(np.unique(y_es)) > 1
    model = xgb.XGBClassifier(
        n_estimators=400,
        max_depth=int(params["max_depth"]),
        learning_rate=float(params["learning_rate"]),
        subsample=float(params["subsample"]),
        colsample_bytree=float(params["colsample_bytree"]),
        min_child_weight=float(params["min_child_weight"]),
        reg_alpha=float(params["reg_alpha"]),
        reg_lambda=float(params["reg_lambda"]),
        scale_pos_weight=float(params["scale_pos_weight"]),
        objective="binary:logistic",
        eval_metric="aucpr",
        early_stopping_rounds=25 if use_es else None,
        tree_method="hist",
        random_state=seed,
        n_jobs=1,
    )
    if use_es:
        model.fit(X_fit, y_fit, eval_set=[(X_es, y_es)], verbose=False)
    else:
        model.set_params(n_estimators=150)
        model.fit(X_fit, y_fit, verbose=False)
    return model


def _fit_lgbm(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: dict[str, Any],
    seed: int,
    purge_gap: int,
) -> lgb.LGBMClassifier:
    X_fit, y_fit, X_es, y_es = _split_for_early_stopping(X_train, y_train, purge_gap)
    use_es = X_es is not None and y_es is not None and len(np.unique(y_es)) > 1
    model = lgb.LGBMClassifier(
        n_estimators=400 if use_es else 150,
        max_depth=int(params["max_depth"]),
        num_leaves=min(2 ** int(params["max_depth"]) - 1, int(params["num_leaves"])),
        learning_rate=float(params["learning_rate"]),
        subsample=float(params["subsample"]),
        subsample_freq=1,
        colsample_bytree=float(params["colsample_bytree"]),
        min_child_samples=int(params["min_child_samples"]),
        reg_alpha=float(params["reg_alpha"]),
        reg_lambda=float(params["reg_lambda"]),
        scale_pos_weight=float(params["scale_pos_weight"]),
        objective="binary",
        random_state=seed,
        deterministic=True,
        n_jobs=1,
        verbose=-1,
    )
    if use_es:
        model.fit(
            X_fit,
            y_fit,
            eval_set=[(X_es, y_es)],
            eval_metric="average_precision",
            callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
        )
    else:
        model.fit(X_fit, y_fit)
    return model


def _fit_logreg(
    X_train: np.ndarray,
    y_train: np.ndarray,
    params: dict[str, Any],
    seed: int,
) -> LogisticRegression:
    model = LogisticRegression(
        C=float(params["C"]),
        penalty="elasticnet",
        solver="saga",
        l1_ratio=float(params["l1_ratio"]),
        class_weight="balanced" if params["balanced_weight"] else None,
        max_iter=2000,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    return model


def _tune_base_models(
    X_pool: pd.DataFrame,
    y_pool: pd.Series,
    config: PipelineConfig,
    xgb_trials: int = OPTUNA_XGB_TRIALS,
    lgbm_trials: int = OPTUNA_LGBM_TRIALS,
    logreg_trials: int = OPTUNA_LOGREG_TRIALS,
) -> dict[str, dict[str, Any]]:
    inner_splits = expanding_walk_forward_splits(
        len(X_pool),
        n_folds=config.n_inner_folds,
        purge_gap=config.purge_embargo_days,
        min_train_fraction=0.35,
    )

    prepared_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for tr_idx, val_idx in inner_splits:
        prep = _make_preprocessor(config.corr_drop_threshold)
        X_tr = prep.fit_transform(X_pool.iloc[tr_idx])
        X_val = prep.transform(X_pool.iloc[val_idx])
        prepared_folds.append((X_tr, y_pool.iloc[tr_idx].to_numpy(), X_val, y_pool.iloc[val_idx].to_numpy()))

    pos_rate = float(np.mean(y_pool))
    base_spw = (1.0 - pos_rate) / max(pos_rate, 1e-4)

    def xgb_objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 15.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 0.7 * base_spw, 1.4 * base_spw),
        }
        scores: list[float] = []
        for X_tr, y_tr, X_val, y_val in prepared_folds:
            if np.sum(y_val == 1) == 0:
                continue
            mdl = _fit_xgb(X_tr, y_tr, params, config.seed, config.purge_embargo_days)
            probs = mdl.predict_proba(X_val)[:, 1]
            scores.append(float(average_precision_score(y_val, probs)))
        return float(np.mean(scores)) if scores else 0.0

    xgb_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=config.seed))
    xgb_study.optimize(xgb_objective, n_trials=xgb_trials, show_progress_bar=False)

    def lgbm_objective(trial: optuna.Trial) -> float:
        params = {
            "max_depth": trial.suggest_int("max_depth", 2, 5),
            "num_leaves": trial.suggest_int("num_leaves", 4, 31),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.15, log=True),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-3, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 20.0, log=True),
            "scale_pos_weight": trial.suggest_float("scale_pos_weight", 0.7 * base_spw, 1.4 * base_spw),
        }
        scores: list[float] = []
        for X_tr, y_tr, X_val, y_val in prepared_folds:
            if np.sum(y_val == 1) == 0:
                continue
            mdl = _fit_lgbm(X_tr, y_tr, params, config.seed, config.purge_embargo_days)
            probs = mdl.predict_proba(X_val)[:, 1]
            scores.append(float(average_precision_score(y_val, probs)))
        return float(np.mean(scores)) if scores else 0.0

    lgbm_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=config.seed + 1))
    lgbm_study.optimize(lgbm_objective, n_trials=lgbm_trials, show_progress_bar=False)

    def lr_objective(trial: optuna.Trial) -> float:
        params = {
            "C": trial.suggest_float("C", 1e-3, 5.0, log=True),
            "l1_ratio": trial.suggest_float("l1_ratio", 0.0, 1.0),
            "balanced_weight": trial.suggest_categorical("balanced_weight", [False, True]),
        }
        scores: list[float] = []
        for X_tr, y_tr, X_val, y_val in prepared_folds:
            if np.sum(y_val == 1) == 0:
                continue
            mdl = _fit_logreg(X_tr, y_tr, params, config.seed)
            probs = mdl.predict_proba(X_val)[:, 1]
            scores.append(float(average_precision_score(y_val, probs)))
        return float(np.mean(scores)) if scores else 0.0

    lr_study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=config.seed + 2))
    lr_study.optimize(lr_objective, n_trials=logreg_trials, show_progress_bar=False)

    return {
        "xgb": xgb_study.best_params,
        "lgbm": lgbm_study.best_params,
        "logreg": lr_study.best_params,
    }


def _generate_inner_oof_base_probs(
    X_fold_df: pd.DataFrame,
    y_fold: np.ndarray,
    best_params: dict[str, dict[str, Any]],
    config: PipelineConfig,
) -> tuple[np.ndarray, np.ndarray]:
    inner_splits = expanding_walk_forward_splits(
        len(X_fold_df),
        n_folds=3 if len(X_fold_df) >= 150 else 2,
        purge_gap=min(config.purge_embargo_days, max(5, len(X_fold_df) // 20)),
        min_train_fraction=0.35,
        min_train_floor=45,
    )
    oof_probs: list[np.ndarray] = []
    oof_targets: list[np.ndarray] = []
    for tr_idx, val_idx in inner_splits:
        prep = _make_preprocessor(config.corr_drop_threshold)
        X_tr = prep.fit_transform(X_fold_df.iloc[tr_idx])
        X_val = prep.transform(X_fold_df.iloc[val_idx])
        y_tr = y_fold[tr_idx]
        y_val = y_fold[val_idx]

        xgb_m = _fit_xgb(X_tr, y_tr, best_params["xgb"], config.seed, config.purge_embargo_days)
        lgbm_m = _fit_lgbm(X_tr, y_tr, best_params["lgbm"], config.seed, config.purge_embargo_days)
        lr_m = _fit_logreg(X_tr, y_tr, best_params["logreg"], config.seed)

        base_mat = np.column_stack(
            [
                xgb_m.predict_proba(X_val)[:, 1],
                lgbm_m.predict_proba(X_val)[:, 1],
                lr_m.predict_proba(X_val)[:, 1],
            ]
        )
        oof_probs.append(base_mat)
        oof_targets.append(y_val)

    return np.vstack(oof_probs), np.concatenate(oof_targets)


def _compute_shap_summary(
    xgb_model: xgb.XGBClassifier,
    lgbm_model: lgb.LGBMClassifier,
    X_transformed: np.ndarray,
    feature_names: list[str],
) -> list[dict[str, Any]]:
    sample_size = min(200, len(X_transformed))
    X_sample = X_transformed[-sample_size:]

    xgb_exp = shap.TreeExplainer(xgb_model)
    xgb_vals = np.asarray(xgb_exp.shap_values(X_sample), dtype=float)
    if xgb_vals.ndim == 3:
        xgb_vals = xgb_vals[:, :, 1]

    lgbm_exp = shap.TreeExplainer(lgbm_model)
    lgbm_vals = np.asarray(lgbm_exp.shap_values(X_sample), dtype=float)
    if isinstance(lgbm_vals, list):
        lgbm_vals = np.asarray(lgbm_vals[1], dtype=float)
    elif lgbm_vals.ndim == 3:
        lgbm_vals = lgbm_vals[:, :, 1]

    blended_vals = 0.5 * (xgb_vals + lgbm_vals)
    mean_abs = np.mean(np.abs(blended_vals), axis=0)
    mean_signed = np.mean(blended_vals, axis=0)

    order = np.argsort(-mean_abs)
    return [
        {
            "feature": feature_names[idx],
            "mean_abs_shap": round(float(mean_abs[idx]), 6),
            "mean_signed_shap": round(float(mean_signed[idx]), 6),
        }
        for idx in order
    ]


def train_and_evaluate_dataset(
    dataset: FeatureDataset,
    ticker: str,
    config: PipelineConfig,
    save_artifacts: bool = True,
    optuna_scale: float = 1.0,
) -> dict[str, Any]:
    """Train stacked cross-market ensemble with strict walk-forward validation and calibration."""
    set_global_seeds(config.seed)
    sym = sanitize_ticker(ticker)
    X_all = dataset.X
    y_all = dataset.y
    ret_all = dataset.source_return
    close_all = dataset.close
    n = len(X_all)

    holdout_start = int(n * (1.0 - config.holdout_fraction))
    pre_holdout_end = holdout_start - config.purge_embargo_days
    calib_len = max(90, int(n * config.calibration_fraction))
    calib_start = pre_holdout_end - calib_len
    cv_end = calib_start - config.purge_embargo_days
    if cv_end < 200:
        raise ValueError(f"Insufficient samples ({n}) for purge+embargo, calibration, and holdout splits.")

    X_cv, y_cv = X_all.iloc[:cv_end], y_all.iloc[:cv_end]
    X_calib, y_calib = X_all.iloc[calib_start:pre_holdout_end], y_all.iloc[calib_start:pre_holdout_end]
    X_hold, y_hold = X_all.iloc[holdout_start:], y_all.iloc[holdout_start:]

    xgb_n = max(2, int(round(OPTUNA_XGB_TRIALS * optuna_scale)))
    lgbm_n = max(2, int(round(OPTUNA_LGBM_TRIALS * optuna_scale)))
    lr_n = max(2, int(round(OPTUNA_LOGREG_TRIALS * optuna_scale)))

    best_params = _tune_base_models(X_cv, y_cv, config, xgb_trials=xgb_n, lgbm_trials=lgbm_n, logreg_trials=lr_n)

    outer_splits = expanding_walk_forward_splits(
        len(X_cv),
        n_folds=config.n_outer_folds,
        purge_gap=config.purge_embargo_days,
        min_train_fraction=0.30,
    )

    oof_dates: list[pd.Timestamp] = []
    oof_y_list: list[np.ndarray] = []
    oof_ret_list: list[np.ndarray] = []
    oof_close_list: list[np.ndarray] = []
    oof_base_list: list[np.ndarray] = []
    oof_calib_probs_list: list[np.ndarray] = []
    fold_stats: list[dict[str, Any]] = []

    for fold_idx, (tr_idx, val_idx) in enumerate(outer_splits, start=1):
        X_tr_df = X_cv.iloc[tr_idx]
        y_tr = y_cv.iloc[tr_idx].to_numpy()
        X_val_df = X_cv.iloc[val_idx]
        y_val = y_cv.iloc[val_idx].to_numpy()

        logger.info(
            "Fold %d/%d | train=%d (pos_rate=%.3f) | val=%d (pos_rate=%.3f)",
            fold_idx,
            len(outer_splits),
            len(y_tr),
            float(np.mean(y_tr)),
            len(y_val),
            float(np.mean(y_val)),
        )

        # Inner OOF base probs strictly inside fold_train to train fold meta-learner & causal calibrator.
        inner_base, inner_y = _generate_inner_oof_base_probs(X_tr_df, y_tr, best_params, config)
        fold_meta = LogisticRegression(C=1.0, max_iter=1000, random_state=config.seed)
        fold_meta.fit(inner_base, inner_y)

        inner_raw_meta = fold_meta.predict_proba(inner_base)[:, 1]
        fold_iso = IsotonicRegression(out_of_bounds="clip")
        fold_iso.fit(inner_raw_meta, inner_y)

        prep = _make_preprocessor(config.corr_drop_threshold)
        X_tr_arr = prep.fit_transform(X_tr_df)
        X_val_arr = prep.transform(X_val_df)

        xgb_f = _fit_xgb(X_tr_arr, y_tr, best_params["xgb"], config.seed + fold_idx, config.purge_embargo_days)
        lgbm_f = _fit_lgbm(X_tr_arr, y_tr, best_params["lgbm"], config.seed + fold_idx, config.purge_embargo_days)
        lr_f = _fit_logreg(X_tr_arr, y_tr, best_params["logreg"], config.seed + fold_idx)

        val_base = np.column_stack(
            [
                xgb_f.predict_proba(X_val_arr)[:, 1],
                lgbm_f.predict_proba(X_val_arr)[:, 1],
                lr_f.predict_proba(X_val_arr)[:, 1],
            ]
        )
        val_raw_meta = fold_meta.predict_proba(val_base)[:, 1]
        val_cal_prob = np.asarray(fold_iso.predict(val_raw_meta), dtype=float)

        oof_dates.extend(X_val_df.index.tolist())
        oof_y_list.append(y_val)
        oof_ret_list.append(ret_all.loc[X_val_df.index].to_numpy())
        oof_close_list.append(close_all.loc[X_val_df.index].to_numpy())
        oof_base_list.append(val_base)
        oof_calib_probs_list.append(val_cal_prob)

        fold_stats.append(
            {
                "fold": fold_idx,
                "train_size": int(len(y_tr)),
                "val_size": int(len(y_val)),
                "train_pos_rate": round(float(np.mean(y_tr)), 4),
                "val_pos_rate": round(float(np.mean(y_val)), 4),
                "val_start": X_val_df.index[0].strftime("%Y-%m-%d"),
                "val_end": X_val_df.index[-1].strftime("%Y-%m-%d"),
            }
        )

    oof_y = np.concatenate(oof_y_list)
    oof_ret = np.concatenate(oof_ret_list)
    oof_close = np.concatenate(oof_close_list)
    oof_base = np.vstack(oof_base_list)
    oof_probs = np.concatenate(oof_calib_probs_list)
    oof_logreg_probs = oof_base[:, 2]

    threshold, threshold_rule = select_optimal_threshold(oof_y, oof_probs, precision_floor=config.precision_floor)

    # Fit final preprocessor + base models on cv_pool, meta-learner on OOF base probs, calibrator on calib.
    final_prep = _make_preprocessor(config.corr_drop_threshold)
    X_cv_arr = final_prep.fit_transform(X_cv)
    feature_list = list(final_prep.named_steps["corr_filter"].keep_columns_)

    y_cv_arr = y_cv.to_numpy()
    final_xgb = _fit_xgb(X_cv_arr, y_cv_arr, best_params["xgb"], config.seed, config.purge_embargo_days)
    final_lgbm = _fit_lgbm(X_cv_arr, y_cv_arr, best_params["lgbm"], config.seed, config.purge_embargo_days)
    final_logreg = _fit_logreg(X_cv_arr, y_cv_arr, best_params["logreg"], config.seed)

    final_meta = LogisticRegression(C=1.0, max_iter=1000, random_state=config.seed)
    final_meta.fit(oof_base, oof_y)

    X_calib_arr = final_prep.transform(X_calib)
    calib_base = np.column_stack(
        [
            final_xgb.predict_proba(X_calib_arr)[:, 1],
            final_lgbm.predict_proba(X_calib_arr)[:, 1],
            final_logreg.predict_proba(X_calib_arr)[:, 1],
        ]
    )
    calib_raw = final_meta.predict_proba(calib_base)[:, 1]
    final_calibrator = IsotonicRegression(out_of_bounds="clip")
    final_calibrator.fit(calib_raw, y_calib.to_numpy())

    # Untouched holdout evaluation (evaluated once at frozen threshold).
    X_hold_arr = final_prep.transform(X_hold)
    hold_base = np.column_stack(
        [
            final_xgb.predict_proba(X_hold_arr)[:, 1],
            final_lgbm.predict_proba(X_hold_arr)[:, 1],
            final_logreg.predict_proba(X_hold_arr)[:, 1],
        ]
    )
    hold_raw = final_meta.predict_proba(hold_base)[:, 1]
    hold_probs = np.asarray(final_calibrator.predict(hold_raw), dtype=float)
    hold_y = y_hold.to_numpy()
    hold_ret = ret_all.loc[X_hold.index].to_numpy()
    hold_close = close_all.loc[X_hold.index].to_numpy()
    hold_logreg_probs = hold_base[:, 2]

    cv_majority = int(np.mean(y_cv_arr) >= 0.5)
    oof_metrics = compute_classification_metrics(oof_y, oof_probs, threshold=threshold, returns=oof_ret)
    holdout_metrics = compute_classification_metrics(hold_y, hold_probs, threshold=threshold, returns=hold_ret)

    baselines_oof = compute_baselines(
        oof_y, oof_logreg_probs, threshold=threshold, returns=oof_ret, majority_label=cv_majority
    )
    baselines_holdout = compute_baselines(
        hold_y, hold_logreg_probs, threshold=threshold, returns=hold_ret, majority_label=cv_majority
    )

    assessment_oof = assess_vs_baselines(oof_metrics, baselines_oof)
    assessment_holdout = assess_vs_baselines(holdout_metrics, baselines_holdout)
    logger.info("OOF baseline assessment: %s", assessment_oof["statement"])
    logger.info("Holdout baseline assessment: %s", assessment_holdout["statement"])

    train_date = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    metrics_payload: dict[str, Any] = {
        "ticker": sym,
        "model_version": MODEL_VERSION,
        "train_date": train_date,
        "selected_threshold": threshold,
        "threshold_rule": threshold_rule,
        "oof": oof_metrics,
        "holdout": holdout_metrics,
        "baselines_oof": baselines_oof,
        "baselines_holdout": baselines_holdout,
        "baseline_assessment_oof": assessment_oof,
        "baseline_assessment_holdout": assessment_holdout,
        "pr_curve_oof": compute_pr_curve_points(oof_y, oof_probs),
        "pr_curve_holdout": compute_pr_curve_points(hold_y, hold_probs),
        "fold_stats": fold_stats,
        "split_summary": {
            "total_samples": n,
            "cv_pool_samples": int(cv_end),
            "oof_samples": int(len(oof_y)),
            "calibration_samples": int(len(y_calib)),
            "holdout_samples": int(len(y_hold)),
            "purge_embargo_days": config.purge_embargo_days,
            "n_features_raw": int(X_all.shape[1]),
            "n_features_retained": int(len(feature_list)),
            "holdout_start": X_hold.index[0].strftime("%Y-%m-%d"),
            "holdout_end": X_hold.index[-1].strftime("%Y-%m-%d"),
        },
        "best_params": best_params,
    }

    shap_summary = _compute_shap_summary(final_xgb, final_lgbm, X_cv_arr, feature_list)

    if save_artifacts:
        out_dir = Path(config.models_dir) / sym
        out_dir.mkdir(parents=True, exist_ok=True)

        bundle = {
            "ticker": sym,
            "model_version": MODEL_VERSION,
            "train_date": train_date,
            "preprocessor": final_prep,
            "feature_list": feature_list,
            "xgb_model": final_xgb,
            "lgbm_model": final_lgbm,
            "logreg_model": final_logreg,
            "meta_learner": final_meta,
            "calibrator": final_calibrator,
            "threshold": threshold,
            "threshold_rule": threshold_rule,
            "best_params": best_params,
        }
        joblib.dump(bundle, out_dir / "model_bundle.joblib")

        with (out_dir / "metrics.json").open("w", encoding="utf-8") as fh:
            json.dump(metrics_payload, fh, indent=2)

        with (out_dir / "shap_summary.json").open("w", encoding="utf-8") as fh:
            json.dump(shap_summary, fh, indent=2)

        oof_df = pd.DataFrame(
            {
                "date": pd.to_datetime(oof_dates),
                "prob": oof_probs,
                "y": oof_y.astype(int),
                "close": oof_close.astype(float),
            }
        )
        oof_df.to_parquet(out_dir / "oof_predictions.parquet", index=False)

        hold_df = pd.DataFrame(
            {
                "date": pd.to_datetime(X_hold.index),
                "prob": hold_probs,
                "y": hold_y.astype(int),
                "close": hold_close.astype(float),
            }
        )
        hold_df.to_parquet(out_dir / "holdout_predictions.parquet", index=False)

    return {
        "metrics": metrics_payload,
        "shap_summary": shap_summary,
        "oof_probs": oof_probs,
        "oof_y": oof_y,
        "holdout_probs": hold_probs,
        "holdout_y": hold_y,
    }


def run_training_pipeline(
    ticker: str,
    config: PipelineConfig | None = None,
    force_refresh: bool = False,
) -> dict[str, Any]:
    """Load data, engineer causal features, train, evaluate, and persist model artifacts."""
    sym = sanitize_ticker(ticker)
    cfg = config or PipelineConfig(ticker=sym)
    if cfg.ticker != sym:
        cfg = PipelineConfig(
            ticker=sym,
            lookback_years=cfg.lookback_years,
            seed=cfg.seed,
            purge_embargo_days=cfg.purge_embargo_days,
            n_outer_folds=cfg.n_outer_folds,
            n_inner_folds=cfg.n_inner_folds,
            holdout_fraction=cfg.holdout_fraction,
            calibration_fraction=cfg.calibration_fraction,
            corr_drop_threshold=cfg.corr_drop_threshold,
            target_vol_window=cfg.target_vol_window,
            target_vol_multiplier=cfg.target_vol_multiplier,
            precision_floor=cfg.precision_floor,
            cache_dir=cfg.cache_dir,
            models_dir=cfg.models_dir,
        )

    market_ds = load_cross_market_data(cfg, force_refresh=force_refresh)
    feat_ds = build_features(
        market_ds,
        vol_window=cfg.target_vol_window,
        vol_mult=cfg.target_vol_multiplier,
    )
    result = train_and_evaluate_dataset(feat_ds, ticker=sym, config=cfg, save_artifacts=True)
    return result["metrics"]


if __name__ == "__main__":
    import argparse

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description="Train cross-market stock trend predictor.")
    parser.add_argument("--ticker", type=str, default="QQQ", help="Target stock/ETF ticker.")
    parser.add_argument("--refresh", action="store_true", help="Force refresh market data cache.")
    args = parser.parse_args()
    metrics = run_training_pipeline(args.ticker, force_refresh=args.refresh)
    print(json.dumps(metrics, indent=2))
