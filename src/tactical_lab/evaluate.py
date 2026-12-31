"""Evaluation metrics, 10-bin ECE, reliability curves, match-level bootstrap, and manifests."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import subprocess
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)

from tactical_lab.config import Phase1Config
from tactical_lab.labeling import NEXT_ACTION_CLASSES

TRACKED_LIBRARIES: tuple[str, ...] = (
    "pydantic",
    "numpy",
    "pandas",
    "scikit-learn",
    "xgboost",
    "shap",
    "requests",
    "pyarrow",
)


def compute_ece_and_reliability(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> tuple[float, list[dict[str, Any]]]:
    """Compute Expected Calibration Error (ECE) using equal-width bins over [0.0, 1.0].

    Bin intervals are [0, 1/B), [1/B, 2/B), ..., [(B-1)/B, 1.0] (final bin closed on right).
    ECE = sum_{b=1..B} (|B_b| / N) * |acc(B_b) - conf(B_b)|.
    """
    y_t = np.asarray(y_true, dtype=np.float64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(y_t)
    if n == 0:
        return (float("nan"), [])

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_report: list[dict[str, Any]] = []

    for idx in range(n_bins):
        low = float(edges[idx])
        high = float(edges[idx + 1])
        mask = (y_p >= low) & (y_p < high) if idx < n_bins - 1 else (y_p >= low) & (y_p <= high)

        count = int(np.sum(mask))
        if count > 0:
            mean_conf = float(np.mean(y_p[mask]))
            emp_rate = float(np.mean(y_t[mask]))
            abs_gap = abs(emp_rate - mean_conf)
            ece += (count / n) * abs_gap
        else:
            mean_conf = None
            emp_rate = None
            abs_gap = None

        bins_report.append(
            {
                "bin_index": idx,
                "bin_lower": round(low, 4),
                "bin_upper": round(high, 4),
                "count": count,
                "fraction": round(count / n, 6),
                "mean_predicted_prob": round(mean_conf, 6) if mean_conf is not None else None,
                "empirical_positive_rate": round(emp_rate, 6) if emp_rate is not None else None,
                "abs_calibration_gap": round(abs_gap, 6) if abs_gap is not None else None,
            }
        )

    return (float(ece), bins_report)


def select_best_f1_threshold(
    y_val: np.ndarray,
    p_val: np.ndarray,
    grid_size: int = 99,
) -> tuple[float, float]:
    """Select the probability threshold maximizing F1 strictly on a validation split."""
    y_v = np.asarray(y_val, dtype=np.int64)
    p_v = np.clip(np.asarray(p_val, dtype=np.float64), 0.0, 1.0)
    if len(y_v) == 0 or int(np.sum(y_v)) == 0:
        return (0.5, 0.0)

    quantile_grid = np.unique(np.quantile(p_v, np.linspace(0.05, 0.99, grid_size)))
    linear_grid = np.linspace(0.02, 0.95, grid_size)
    candidates = np.unique(np.concatenate([quantile_grid, linear_grid]))

    y_pos = y_v == 1
    total_pos = int(np.sum(y_pos))
    best_thr = 0.5
    best_f1 = -1.0
    for thr in candidates:
        pred_pos = p_v >= thr
        tp = int(np.sum(pred_pos & y_pos))
        denom = int(np.sum(pred_pos)) + total_pos
        score = (2.0 * tp / denom) if denom > 0 else 0.0
        if score > best_f1:
            best_f1 = score
            best_thr = float(thr)

    return (best_thr, best_f1)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    ece_bins: int = 10,
) -> dict[str, float]:
    """Compute PR-AUC (primary), ROC-AUC, Brier Score, ECE, F1, and binary log-loss."""
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    n = len(y_t)
    if n == 0:
        return {
            "pr_auc": float("nan"),
            "roc_auc": float("nan"),
            "brier_score": float("nan"),
            "ece": float("nan"),
            "f1": float("nan"),
            "log_loss": float("nan"),
            "positive_rate": float("nan"),
        }

    unique_classes = np.unique(y_t)
    has_both = len(unique_classes) == 2

    pr_auc = float(average_precision_score(y_t, y_p)) if int(np.sum(y_t)) > 0 else float("nan")
    roc_auc = float(roc_auc_score(y_t, y_p)) if has_both else float("nan")
    brier = float(brier_score_loss(y_t, y_p))
    ece, _ = compute_ece_and_reliability(y_t, y_p, n_bins=ece_bins)
    preds = (y_p >= threshold).astype(np.int64)
    f1 = float(f1_score(y_t, preds, zero_division=0))
    ll = float(log_loss(y_t, y_p, labels=[0, 1]))

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "brier_score": brier,
        "ece": ece,
        "f1": f1,
        "log_loss": ll,
        "positive_rate": float(np.mean(y_t)),
    }


def compute_multiclass_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_classes: int = 4,
) -> dict[str, Any]:
    """Compute macro-F1, multiclass log-loss, accuracy, and per-class F1 for Next-Action."""
    y_t = np.asarray(y_true, dtype=np.int64)
    probs = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    y_pred = np.argmax(probs, axis=1)
    labels = list(range(n_classes))

    macro_f1 = float(f1_score(y_t, y_pred, labels=labels, average="macro", zero_division=0))
    per_class = f1_score(y_t, y_pred, labels=labels, average=None, zero_division=0)
    ll = float(log_loss(y_t, probs, labels=labels))
    acc = float(accuracy_score(y_t, y_pred))

    per_class_map = {
        NEXT_ACTION_CLASSES[i]: float(per_class[i])
        for i in range(min(n_classes, len(NEXT_ACTION_CLASSES)))
    }
    return {
        "macro_f1": macro_f1,
        "log_loss": ll,
        "accuracy": acc,
        "per_class_f1": per_class_map,
    }


def compute_per_match_binary_metrics(
    match_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: np.ndarray | float,
    ece_bins: int = 10,
) -> pd.DataFrame:
    """Compute Danger-10s metrics grouped strictly by match_id."""
    m_arr = np.asarray(match_ids, dtype=np.int64)
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)
    if np.isscalar(thresholds):
        thr_arr = np.full(len(m_arr), float(thresholds), dtype=np.float64)
    else:
        thr_arr = np.asarray(thresholds, dtype=np.float64)

    rows: list[dict[str, Any]] = []
    for mid in sorted(set(m_arr.tolist())):
        mask = m_arr == mid
        yt_m = y_t[mask]
        yp_m = y_p[mask]
        thr_m = float(thr_arr[mask][0])
        metrics = compute_binary_metrics(yt_m, yp_m, threshold=thr_m, ece_bins=ece_bins)
        rows.append(
            {
                "match_id": int(mid),
                "n_samples": int(len(yt_m)),
                "n_positives": int(np.sum(yt_m)),
                "threshold": thr_m,
                **metrics,
            }
        )
    return pd.DataFrame(rows)


def compute_per_match_multiclass_metrics(
    match_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> pd.DataFrame:
    """Compute Next-Action metrics grouped strictly by match_id."""
    m_arr = np.asarray(match_ids, dtype=np.int64)
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.asarray(y_prob, dtype=np.float64)

    rows: list[dict[str, Any]] = []
    for mid in sorted(set(m_arr.tolist())):
        mask = m_arr == mid
        metrics = compute_multiclass_metrics(y_t[mask], y_p[mask])
        rows.append(
            {
                "match_id": int(mid),
                "n_samples": int(np.sum(mask)),
                "macro_f1": metrics["macro_f1"],
                "log_loss": metrics["log_loss"],
                "accuracy": metrics["accuracy"],
            }
        )
    return pd.DataFrame(rows)


def _resolve_bootstrap_workers(n_jobs: int | None) -> int:
    """Resolve worker count for parallel bootstrap evaluation across available CPU cores."""
    cpu_count = os.cpu_count() or 1
    if n_jobs is None or n_jobs <= 0:
        return max(1, cpu_count)
    return max(1, min(int(n_jobs), cpu_count))


def _sample_match_weight_matrix(
    n_matches: int,
    n_resamples: int,
    random_seed: int,
) -> np.ndarray:
    """Draw exact deterministic match multiplicity matrix W of shape (n_resamples, n_matches).

    Uses the exact same sequential rng.integers(0, n_matches, size=n_matches) draws as
    the reference loop so every resample corresponds to the exact same multiset of matches.
    """
    rng = np.random.default_rng(random_seed)
    weights = np.zeros((n_resamples, n_matches), dtype=np.int32)
    for b in range(n_resamples):
        chosen = rng.integers(0, n_matches, size=n_matches)
        weights[b] = np.bincount(chosen, minlength=n_matches)
    return weights


def _bootstrap_binary_ranking_chunk(
    weight_chunk: np.ndarray,
    m_sorted: np.ndarray,
    y_sorted: np.ndarray,
    distinct_idx: np.ndarray,
    has_ties: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact PR-AUC and ROC-AUC for a chunk of bootstrap match-weight vectors.

    Events are pre-sorted once in descending probability order and ties are grouped via
    distinct_idx, matching scikit-learn's average_precision_score and roc_auc_score exactly
    without re-sorting or concatenating event arrays per resample.
    """
    n_chunk = weight_chunk.shape[0]
    n_events = len(m_sorted)
    pr_out = np.full(n_chunk, np.nan, dtype=np.float64)
    roc_out = np.full(n_chunk, np.nan, dtype=np.float64)

    # Pre-allocate reusable per-worker buffers to avoid repeated allocations across resamples.
    cum_dtype = np.int32 if n_events < 10_000_000 else np.int64
    sw_buf = np.empty(n_events, dtype=np.int32)
    tp_step_buf = np.empty(n_events, dtype=np.int32)
    cum_total = np.empty(n_events, dtype=cum_dtype)
    cum_tp = np.empty(n_events, dtype=cum_dtype)
    pos_event_idx = np.flatnonzero(y_sorted) if not has_ties else None
    neg_event_idx = np.flatnonzero(y_sorted == 0) if not has_ties else None

    for idx in range(n_chunk):
        w = weight_chunk[idx]
        np.take(w, m_sorted, out=sw_buf)
        np.multiply(sw_buf, y_sorted, out=tp_step_buf)
        np.cumsum(sw_buf, out=cum_total)
        np.cumsum(tp_step_buf, out=cum_tp)

        if not has_ties:
            assert pos_event_idx is not None and neg_event_idx is not None
            total_pos = int(cum_tp[-1])
            total_neg = int(cum_total[-1]) - total_pos
            if total_pos > 0:
                pos_w = sw_buf[pos_event_idx]
                nz = pos_w > 0
                if np.any(nz):
                    p_sel = pos_event_idx[nz]
                    pr_out[idx] = float(
                        np.sum(
                            pos_w[nz].astype(np.float64)
                            * (
                                cum_tp[p_sel].astype(np.float64)
                                / cum_total[p_sel].astype(np.float64)
                            )
                        )
                        / float(total_pos)
                    )
                if total_neg > 0:
                    # Without ties, every negative step has constant cum_tp across the step.
                    roc_out[idx] = float(
                        np.dot(
                            cum_tp[neg_event_idx].astype(np.float64),
                            sw_buf[neg_event_idx].astype(np.float64),
                        )
                        / (float(total_pos) * float(total_neg))
                    )
        else:
            totals = cum_total[distinct_idx]
            tps = cum_tp[distinct_idx]
            fps = totals - tps

            total_pos = int(tps[-1])
            total_neg = int(fps[-1])

            if total_pos > 0:
                tps_f = tps.astype(np.float64)
                d_tps = np.empty_like(tps_f)
                d_tps[0] = tps_f[0]
                d_tps[1:] = tps_f[1:] - tps_f[:-1]
                nz = d_tps > 0.0
                pr_out[idx] = float(
                    np.sum(d_tps[nz] * (tps_f[nz] / totals[nz].astype(np.float64)))
                    / float(total_pos)
                )

                if total_neg > 0:
                    fps_f = fps.astype(np.float64)
                    d_fps = np.empty_like(fps_f)
                    d_fps[0] = fps_f[0]
                    d_fps[1:] = fps_f[1:] - fps_f[:-1]
                    roc_out[idx] = float(
                        np.dot(tps_f - 0.5 * d_tps, d_fps) / (float(total_pos) * float(total_neg))
                    )

    return pr_out, roc_out


def match_level_bootstrap_binary(
    match_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred_binary: np.ndarray,
    n_resamples: int = 1000,
    ece_bins: int = 10,
    random_seed: int = 42,
    n_jobs: int | None = None,
) -> dict[str, dict[str, float]]:
    """Compute 95% confidence intervals via cluster bootstrap over match_id (B resamples).

    Each bootstrap replicate samples M matches with replacement (where M is the number of
    distinct matches) and evaluates pooled metrics across all events in the resampled matches.
    Uses pre-indexed match sufficient statistics, a single pre-sort for tie-exact PR-AUC /
    ROC-AUC, and parallel worker threads across available CPU cores.
    """
    m_arr = np.asarray(match_ids, dtype=np.int64)
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_b = np.asarray(y_pred_binary, dtype=np.int64)

    unique_matches, match_idx = np.unique(m_arr, return_inverse=True)
    n_matches = len(unique_matches)

    # Point estimates on full out-of-fold predictions.
    point_ece, _ = compute_ece_and_reliability(y_t, y_p, n_bins=ece_bins)
    point = {
        "pr_auc": float(average_precision_score(y_t, y_p))
        if int(np.sum(y_t)) > 0
        else float("nan"),
        "roc_auc": float(roc_auc_score(y_t, y_p)) if len(np.unique(y_t)) == 2 else float("nan"),
        "brier_score": float(brier_score_loss(y_t, y_p)),
        "ece": point_ece,
        "f1": float(f1_score(y_t, y_b, zero_division=0)),
    }

    if n_matches == 0 or n_resamples <= 0 or len(y_t) == 0:
        return {
            metric_name: {
                "point_estimate": point[metric_name],
                "bootstrap_mean": float("nan"),
                "bootstrap_std": float("nan"),
                "ci_95_low": float("nan"),
                "ci_95_high": float("nan"),
                "n_valid_resamples": 0,
            }
            for metric_name in point
        }

    # Exact deterministic match weight matrix W of shape (n_resamples, n_matches).
    weights = _sample_match_weight_matrix(n_matches, n_resamples, random_seed)
    weights_f64 = weights.astype(np.float64)

    # Pre-indexed per-match sufficient statistics for exact vectorized Brier, ECE, and F1.
    match_n = np.bincount(match_idx, minlength=n_matches).astype(np.float64)
    match_sq_err = np.bincount(match_idx, weights=(y_t - y_p) ** 2, minlength=n_matches)
    match_tp = np.bincount(
        match_idx, weights=((y_t == 1) & (y_b == 1)).astype(np.float64), minlength=n_matches
    )
    match_pred_pos = np.bincount(
        match_idx, weights=(y_b == 1).astype(np.float64), minlength=n_matches
    )
    match_true_pos = np.bincount(
        match_idx, weights=(y_t == 1).astype(np.float64), minlength=n_matches
    )

    # Equal-width ECE: sum_b (|B_b|/N) * |mean(y_b) - mean(p_b)| = sum_b |sum(y_b - p_b)| / N.
    edges = np.linspace(0.0, 1.0, ece_bins + 1)
    bin_idx = np.searchsorted(edges[1:-1], y_p, side="right")
    flat_bin_idx = match_idx * ece_bins + bin_idx
    match_bin_diff = np.bincount(
        flat_bin_idx, weights=(y_t.astype(np.float64) - y_p), minlength=n_matches * ece_bins
    ).reshape(n_matches, ece_bins)

    total_n = weights_f64 @ match_n
    brier_arr = (weights_f64 @ match_sq_err) / total_n
    ece_arr = np.sum(np.abs(weights_f64 @ match_bin_diff), axis=1) / total_n
    tp_arr = weights_f64 @ match_tp
    f1_denom = (weights_f64 @ match_pred_pos) + (weights_f64 @ match_true_pos)
    f1_arr = np.divide(
        2.0 * tp_arr,
        f1_denom,
        out=np.zeros_like(tp_arr, dtype=np.float64),
        where=f1_denom > 0.0,
    )

    # Single descending sort + parallel worker chunks for tie-exact PR-AUC and ROC-AUC.
    order = np.argsort(-y_p, kind="mergesort")
    p_sorted = y_p[order]
    y_sorted = y_t[order].astype(np.int32)
    m_sorted = match_idx[order].astype(np.int32)
    distinct_idx = np.append(np.flatnonzero(np.diff(p_sorted)), len(p_sorted) - 1).astype(np.int64)
    has_ties = len(distinct_idx) < len(p_sorted)

    n_workers = _resolve_bootstrap_workers(n_jobs)
    if n_workers > 1 and n_resamples >= 64 and len(y_t) >= 256:
        chunk_splits = np.array_split(weights, min(n_workers, n_resamples), axis=0)
        with ThreadPoolExecutor(max_workers=len(chunk_splits)) as executor:
            futures = [
                executor.submit(
                    _bootstrap_binary_ranking_chunk,
                    chunk,
                    m_sorted,
                    y_sorted,
                    distinct_idx,
                    has_ties,
                )
                for chunk in chunk_splits
            ]
            chunk_results = [f.result() for f in futures]
        pr_all = np.concatenate([r[0] for r in chunk_results])
        roc_all = np.concatenate([r[1] for r in chunk_results])
    else:
        pr_all, roc_all = _bootstrap_binary_ranking_chunk(
            weights, m_sorted, y_sorted, distinct_idx, has_ties
        )

    sample_arrays = {
        "pr_auc": pr_all[np.isfinite(pr_all)],
        "roc_auc": roc_all[np.isfinite(roc_all)],
        "brier_score": brier_arr,
        "ece": ece_arr,
        "f1": f1_arr,
    }

    summary: dict[str, dict[str, float]] = {}
    for metric_name, arr in sample_arrays.items():
        if len(arr) == 0:
            summary[metric_name] = {
                "point_estimate": point[metric_name],
                "bootstrap_mean": float("nan"),
                "bootstrap_std": float("nan"),
                "ci_95_low": float("nan"),
                "ci_95_high": float("nan"),
                "n_valid_resamples": 0,
            }
        else:
            summary[metric_name] = {
                "point_estimate": round(float(point[metric_name]), 6),
                "bootstrap_mean": round(float(np.mean(arr)), 6),
                "bootstrap_std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 6),
                "ci_95_low": round(float(np.percentile(arr, 2.5)), 6),
                "ci_95_high": round(float(np.percentile(arr, 97.5)), 6),
                "n_valid_resamples": int(len(arr)),
            }
    return summary


def match_level_bootstrap_multiclass(
    match_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_resamples: int = 1000,
    random_seed: int = 42,
    n_jobs: int | None = None,
) -> dict[str, dict[str, float]]:
    """Compute 95% confidence intervals via match-level cluster bootstrap for Next-Action.

    Pre-aggregates exact per-match class counts and log-likelihood sums so all B resamples
    evaluate via vectorized matrix products in milliseconds with identical deterministic draws.
    """
    _ = n_jobs  # Retained for API parity with match_level_bootstrap_binary.
    m_arr = np.asarray(match_ids, dtype=np.int64)
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0)
    y_p = y_p / y_p.sum(axis=1, keepdims=True)
    n_classes = int(y_p.shape[1])

    unique_matches, match_idx = np.unique(m_arr, return_inverse=True)
    n_matches = len(unique_matches)

    point_full = compute_multiclass_metrics(y_t, y_p, n_classes=n_classes)
    point = {
        "macro_f1": float(point_full["macro_f1"]),
        "log_loss": float(point_full["log_loss"]),
        "accuracy": float(point_full["accuracy"]),
    }

    if n_matches == 0 or n_resamples <= 0 or len(y_t) == 0:
        return {
            metric_name: {
                "point_estimate": point[metric_name],
                "bootstrap_mean": float("nan"),
                "bootstrap_std": float("nan"),
                "ci_95_low": float("nan"),
                "ci_95_high": float("nan"),
                "n_valid_resamples": 0,
            }
            for metric_name in point
        }

    # Exact deterministic match weight matrix W of shape (n_resamples, n_matches).
    weights_f64 = _sample_match_weight_matrix(n_matches, n_resamples, random_seed).astype(
        np.float64
    )

    pred_all = np.argmax(y_p, axis=1)
    eps = float(np.finfo(y_p.dtype).eps)
    true_probs = np.clip(y_p[np.arange(len(y_t)), y_t], eps, 1.0 - eps)
    per_row_nll = -np.log(true_probs)

    match_n = np.bincount(match_idx, minlength=n_matches).astype(np.float64)
    match_correct = np.bincount(
        match_idx, weights=(pred_all == y_t).astype(np.float64), minlength=n_matches
    )
    match_nll = np.bincount(match_idx, weights=per_row_nll, minlength=n_matches)

    match_tp = np.zeros((n_matches, n_classes), dtype=np.float64)
    match_pred_pos = np.zeros((n_matches, n_classes), dtype=np.float64)
    match_true_pos = np.zeros((n_matches, n_classes), dtype=np.float64)
    for cls_id in range(n_classes):
        y_is_c = y_t == cls_id
        p_is_c = pred_all == cls_id
        match_tp[:, cls_id] = np.bincount(
            match_idx, weights=(y_is_c & p_is_c).astype(np.float64), minlength=n_matches
        )
        match_pred_pos[:, cls_id] = np.bincount(
            match_idx, weights=p_is_c.astype(np.float64), minlength=n_matches
        )
        match_true_pos[:, cls_id] = np.bincount(
            match_idx, weights=y_is_c.astype(np.float64), minlength=n_matches
        )

    total_n = weights_f64 @ match_n
    acc_arr = (weights_f64 @ match_correct) / total_n
    ll_arr = (weights_f64 @ match_nll) / total_n

    tp_mat = weights_f64 @ match_tp
    denom_mat = (weights_f64 @ match_pred_pos) + (weights_f64 @ match_true_pos)
    f1_per_cls = np.divide(
        2.0 * tp_mat,
        denom_mat,
        out=np.zeros_like(tp_mat, dtype=np.float64),
        where=denom_mat > 0.0,
    )
    macro_f1_arr = np.mean(f1_per_cls, axis=1)

    sample_arrays = {
        "macro_f1": macro_f1_arr,
        "log_loss": ll_arr,
        "accuracy": acc_arr,
    }

    summary: dict[str, dict[str, float]] = {}
    for metric_name, arr in sample_arrays.items():
        summary[metric_name] = {
            "point_estimate": round(float(point[metric_name]), 6),
            "bootstrap_mean": round(float(np.mean(arr)), 6),
            "bootstrap_std": round(float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0, 6),
            "ci_95_low": round(float(np.percentile(arr, 2.5)), 6),
            "ci_95_high": round(float(np.percentile(arr, 97.5)), 6),
            "n_valid_resamples": int(len(arr)),
        }
    return summary


def _safe_git_commit(repo_dir: Path | None = None) -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=str(repo_dir) if repo_dir is not None else None,
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


def _installed_library_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for pkg in TRACKED_LIBRARIES:
        try:
            versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            versions[pkg] = "not_installed"
    return versions


def build_experiment_manifest(
    config: Phase1Config,
    matches_file_sha256: str,
    match_sha256_manifest: dict[str, str],
    extra_metadata: dict[str, Any] | None = None,
    repo_dir: Path | None = None,
) -> dict[str, Any]:
    """Build a reproducible experiment manifest recording hashes, commit, versions, and config."""
    manifest: dict[str, Any] = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "package_version": "0.1.0",
        "git_commit": _safe_git_commit(repo_dir=repo_dir),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "library_versions": _installed_library_versions(),
        "config": json.loads(config.model_dump_json()),
        "data_hashes": {
            "matches_file_sha256": matches_file_sha256,
            "match_count": len(match_sha256_manifest),
            "match_events_sha256": dict(sorted(match_sha256_manifest.items())),
        },
    }
    if extra_metadata:
        manifest["metadata"] = extra_metadata
    return manifest


def write_json(data: Any, path: Path) -> Path:
    """Write a JSON artifact with deterministic indentation and key ordering."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(data, indent=2, sort_keys=True, default=_json_default), encoding="utf-8"
    )
    return path


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable.")


# Type alias exposed for custom bootstrap extensions.
MetricFn = Callable[[np.ndarray, np.ndarray], float]
