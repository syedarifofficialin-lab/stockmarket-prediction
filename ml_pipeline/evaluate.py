from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    matthews_corrcoef,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

from ml_pipeline.config import PRECISION_FLOOR, THRESHOLD_MAX, THRESHOLD_MIN, THRESHOLD_STEP


def threshold_grid(
    t_min: float = THRESHOLD_MIN,
    t_max: float = THRESHOLD_MAX,
    step: float = THRESHOLD_STEP,
) -> list[float]:
    """Generate rounded threshold grid endpoints inclusive."""
    count = int(round((t_max - t_min) / step)) + 1
    return [round(t_min + i * step, 2) for i in range(count)]


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
    returns: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute binary classification, ranking, coverage, and return metrics."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    y_pred = (p_arr >= threshold).astype(int)

    cm = confusion_matrix(y_arr, y_pred, labels=[0, 1])
    tn, fp, fn, tp = (int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1]))

    has_both_classes = len(np.unique(y_arr)) > 1
    roc_auc = float(roc_auc_score(y_arr, p_arr)) if has_both_classes else 0.5
    pr_auc = float(average_precision_score(y_arr, p_arr)) if np.sum(y_arr == 1) > 0 else 0.0

    n_total = int(len(y_arr))
    n_signaled = int(np.sum(y_pred == 1))
    coverage = float(n_signaled / n_total) if n_total > 0 else 0.0

    mean_all_ret: float | None = None
    mean_sig_ret: float | None = None
    if returns is not None and len(returns) == n_total:
        ret_arr = np.asarray(returns, dtype=float)
        mean_all_ret = float(np.nanmean(ret_arr)) if n_total > 0 else None
        if n_signaled > 0:
            mean_sig_ret = float(np.nanmean(ret_arr[y_pred == 1]))

    return {
        "threshold": round(float(threshold), 4),
        "n_samples": n_total,
        "positive_rate": float(np.mean(y_arr)) if n_total > 0 else 0.0,
        "precision": float(precision_score(y_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_arr, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_arr, y_pred)) if n_total > 0 else 0.0,
        "balanced_accuracy": float(balanced_accuracy_score(y_arr, y_pred)) if has_both_classes else 0.5,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "mcc": float(matthews_corrcoef(y_arr, y_pred)) if n_total > 0 else 0.0,
        "coverage": coverage,
        "n_signaled": n_signaled,
        "mean_signaled_return": mean_sig_ret,
        "mean_all_return": mean_all_ret,
        "confusion_matrix": {
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }


def select_optimal_threshold(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    precision_floor: float = PRECISION_FLOOR,
) -> tuple[float, str]:
    """Select threshold on OOF probabilities: max F1 with precision >= floor, else max F0.5."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    grid = threshold_grid()

    best_f1_thr: float | None = None
    best_f1_score = -1.0

    best_f05_thr: float = grid[0]
    best_f05_score = -1.0

    for thr in grid:
        y_pred = (p_arr >= thr).astype(int)
        if np.sum(y_pred == 1) == 0:
            continue
        prec = float(precision_score(y_arr, y_pred, zero_division=0))
        f1 = float(f1_score(y_arr, y_pred, zero_division=0))
        f05 = float(fbeta_score(y_arr, y_pred, beta=0.5, zero_division=0))

        if prec >= precision_floor and f1 > best_f1_score:
            best_f1_score = f1
            best_f1_thr = thr

        if f05 > best_f05_score:
            best_f05_score = f05
            best_f05_thr = thr

    if best_f1_thr is not None:
        return best_f1_thr, f"max_f1_precision_ge_{precision_floor:.2f}"
    return best_f05_thr, "fallback_max_f0.5"


def compute_pr_curve_points(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    max_points: int = 100,
) -> list[dict[str, float]]:
    """Return downsampled precision-recall curve points for API and visualization."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    if len(y_arr) == 0 or np.sum(y_arr == 1) == 0:
        return []

    precisions, recalls, thresholds = precision_recall_curve(y_arr, p_arr)
    # precision_recall_curve returns N+1 precisions/recalls and N thresholds.
    n = len(precisions)
    step = max(1, n // max_points)
    indices = list(range(0, n, step))
    if indices[-1] != n - 1:
        indices.append(n - 1)

    points: list[dict[str, float]] = []
    for idx in indices:
        thr = float(thresholds[idx]) if idx < len(thresholds) else 1.0
        points.append(
            {
                "precision": round(float(precisions[idx]), 4),
                "recall": round(float(recalls[idx]), 4),
                "threshold": round(thr, 4),
            }
        )
    return points


def compute_baselines(
    y_true: np.ndarray,
    logistic_probs: np.ndarray,
    threshold: float,
    returns: np.ndarray | None = None,
    majority_label: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Evaluate always-bullish, majority-class, and logistic-only baselines."""
    y_arr = np.asarray(y_true, dtype=int)
    maj = majority_label if majority_label is not None else int(np.mean(y_arr) >= 0.5)

    always_bullish_probs = np.ones_like(y_arr, dtype=float)
    majority_probs = np.full_like(y_arr, float(maj), dtype=float)

    return {
        "always_bullish": compute_classification_metrics(y_arr, always_bullish_probs, threshold=0.5, returns=returns),
        "majority_class": compute_classification_metrics(y_arr, majority_probs, threshold=0.5, returns=returns),
        "logistic_only": compute_classification_metrics(y_arr, logistic_probs, threshold=threshold, returns=returns),
    }


def assess_vs_baselines(
    ensemble_metrics: dict[str, Any],
    baselines: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compare ensemble against baselines and state clearly if it fails to beat them."""
    lr_base = baselines["logistic_only"]
    maj_base = baselines["majority_class"]
    bull_base = baselines["always_bullish"]

    beats_f1_all = ensemble_metrics["f1"] > max(
        lr_base["f1"],
        maj_base["f1"],
        bull_base["f1"],
    )
    beats_prauc_lr = ensemble_metrics["pr_auc"] > lr_base["pr_auc"]
    beats_mcc_all = ensemble_metrics["mcc"] > max(
        lr_base["mcc"],
        maj_base["mcc"],
        bull_base["mcc"],
    )

    beats_all = bool(beats_f1_all and beats_prauc_lr and beats_mcc_all)
    if beats_all:
        statement = "Ensemble outperforms all baselines on F1, PR-AUC (vs logistic), and MCC."
    else:
        laggards: list[str] = []
        if not beats_f1_all:
            laggards.append("F1")
        if not beats_prauc_lr:
            laggards.append("PR-AUC vs logistic-only")
        if not beats_mcc_all:
            laggards.append("MCC")
        statement = f"WARNING: Ensemble does NOT beat all baselines on: {', '.join(laggards)}."

    return {
        "beats_all_baselines": beats_all,
        "statement": statement,
        "deltas_vs_logistic": {
            "f1": round(float(ensemble_metrics["f1"] - lr_base["f1"]), 4),
            "pr_auc": round(float(ensemble_metrics["pr_auc"] - lr_base["pr_auc"]), 4),
            "roc_auc": round(float(ensemble_metrics["roc_auc"] - lr_base["roc_auc"]), 4),
            "mcc": round(float(ensemble_metrics["mcc"] - lr_base["mcc"]), 4),
            "accuracy": round(float(ensemble_metrics["accuracy"] - lr_base["accuracy"]), 4),
        },
        "deltas_vs_majority": {
            "accuracy": round(float(ensemble_metrics["accuracy"] - maj_base["accuracy"]), 4),
            "balanced_accuracy": round(
                float(ensemble_metrics["balanced_accuracy"] - maj_base["balanced_accuracy"]), 4
            ),
            "mcc": round(float(ensemble_metrics["mcc"] - maj_base["mcc"]), 4),
        },
    }
