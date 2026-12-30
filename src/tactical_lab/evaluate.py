"""Evaluation metrics, 10-bin ECE, reliability curves, match-level bootstrap, and manifests."""

from __future__ import annotations

import importlib.metadata
import json
import platform
import subprocess
from collections.abc import Callable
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


def match_level_bootstrap_binary(
    match_ids: np.ndarray,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    y_pred_binary: np.ndarray,
    n_resamples: int = 1000,
    ece_bins: int = 10,
    random_seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Compute 95% confidence intervals via cluster bootstrap over match_id (B resamples).

    Each bootstrap replicate samples M matches with replacement (where M is the number of
    distinct matches) and evaluates pooled metrics across all events in the resampled matches.
    """
    m_arr = np.asarray(match_ids, dtype=np.int64)
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    y_b = np.asarray(y_pred_binary, dtype=np.int64)

    unique_matches = np.array(sorted(set(m_arr.tolist())), dtype=np.int64)
    n_matches = len(unique_matches)

    per_match_y: list[np.ndarray] = []
    per_match_p: list[np.ndarray] = []
    per_match_b: list[np.ndarray] = []
    for mid in unique_matches:
        mask = m_arr == mid
        per_match_y.append(y_t[mask])
        per_match_p.append(y_p[mask])
        per_match_b.append(y_b[mask])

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

    rng = np.random.default_rng(random_seed)
    samples: dict[str, list[float]] = {k: [] for k in point}

    for _ in range(n_resamples):
        chosen = rng.integers(0, n_matches, size=n_matches)
        yb = np.concatenate([per_match_y[i] for i in chosen])
        pb = np.concatenate([per_match_p[i] for i in chosen])
        bb = np.concatenate([per_match_b[i] for i in chosen])

        pos_sum = int(np.sum(yb))
        has_both = 0 < pos_sum < len(yb)
        if pos_sum > 0:
            samples["pr_auc"].append(float(average_precision_score(yb, pb)))
        if has_both:
            samples["roc_auc"].append(float(roc_auc_score(yb, pb)))
        samples["brier_score"].append(float(brier_score_loss(yb, pb)))
        ece_b, _ = compute_ece_and_reliability(yb, pb, n_bins=ece_bins)
        samples["ece"].append(ece_b)
        samples["f1"].append(float(f1_score(yb, bb, zero_division=0)))

    summary: dict[str, dict[str, float]] = {}
    for metric_name, vals in samples.items():
        arr = np.asarray(vals, dtype=np.float64)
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
) -> dict[str, dict[str, float]]:
    """Compute 95% confidence intervals via match-level cluster bootstrap for Next-Action."""
    m_arr = np.asarray(match_ids, dtype=np.int64)
    y_t = np.asarray(y_true, dtype=np.int64)
    y_p = np.clip(np.asarray(y_prob, dtype=np.float64), 1e-7, 1.0)
    y_p = y_p / y_p.sum(axis=1, keepdims=True)

    unique_matches = np.array(sorted(set(m_arr.tolist())), dtype=np.int64)
    n_matches = len(unique_matches)

    per_match_y = [y_t[m_arr == mid] for mid in unique_matches]
    per_match_p = [y_p[m_arr == mid] for mid in unique_matches]

    point_full = compute_multiclass_metrics(y_t, y_p)
    point = {
        "macro_f1": float(point_full["macro_f1"]),
        "log_loss": float(point_full["log_loss"]),
        "accuracy": float(point_full["accuracy"]),
    }

    rng = np.random.default_rng(random_seed)
    samples: dict[str, list[float]] = {k: [] for k in point}
    labels = list(range(y_p.shape[1]))

    for _ in range(n_resamples):
        chosen = rng.integers(0, n_matches, size=n_matches)
        yb = np.concatenate([per_match_y[i] for i in chosen])
        pb = np.concatenate([per_match_p[i] for i in chosen], axis=0)
        pred_b = np.argmax(pb, axis=1)

        samples["macro_f1"].append(
            float(f1_score(yb, pred_b, labels=labels, average="macro", zero_division=0))
        )
        samples["log_loss"].append(float(log_loss(yb, pb, labels=labels)))
        samples["accuracy"].append(float(accuracy_score(yb, pred_b)))

    summary: dict[str, dict[str, float]] = {}
    for metric_name, vals in samples.items():
        arr = np.asarray(vals, dtype=np.float64)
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
