"""Phase 3 frozen-model generalization: 4-group Leave-Teams-Out and UEFA Euro 2024 transfer."""

from __future__ import annotations

import importlib.metadata
import json
import os
import platform
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline

from tactical_lab.audit import PreTrainingAuditReport, run_pretraining_audit
from tactical_lab.config import EURO_2024_SPEC, WC_2022_SPEC, DatasetSpec, Phase3Config
from tactical_lab.data import (
    compute_sha256,
    download_statsbomb_dataset,
    load_euro2024_matches_and_events,
    load_phase1_matches_and_events,
)
from tactical_lab.evaluate import (
    TRACKED_LIBRARIES,
    _safe_git_commit,
    compute_binary_metrics,
    compute_ece_and_reliability,
    compute_multiclass_metrics,
    compute_per_match_binary_metrics,
    compute_per_match_multiclass_metrics,
    match_level_bootstrap_binary,
    match_level_bootstrap_multiclass,
    select_best_f1_threshold,
    write_json,
)
from tactical_lab.explain import (
    PRIORITY_EURO2024_MATCHUPS,
    aggregate_stp_profiles,
    compute_sequential_threat_progression,
    export_curated_replays,
)
from tactical_lab.features import CausalFeatureBundle, build_causal_feature_bundle
from tactical_lab.labeling import NEXT_ACTION_CLASSES, label_dataset
from tactical_lab.models_tabular import (
    BaselineSpec,
    BinaryCalibrator,
    _build_binary_estimator,
    _build_multiclass_estimator,
    get_phase1_baseline_specs,
    resolve_xgboost_device,
)
from tactical_lab.sequence_data import (
    CausalSequenceScaler,
    SequenceDatasetBundle,
    build_sequence_dataset,
)
from tactical_lab.splits import (
    WC_2022_LEAVE_TEAMS_OUT_GROUPS,
    generate_leave_teams_out_splits,
    split_internal_match_validation,
    verify_lto_split_zero_team_leakage,
)

TABULAR_MODEL_NAMES: tuple[str, ...] = (
    "last_state_spatial",
    "logistic_k8",
    "xgboost_k8",
)
SEQUENCE_MODEL_NAMES: tuple[Literal["temporal_cnn_1d", "small_causal_transformer"], ...] = (
    "temporal_cnn_1d",
    "small_causal_transformer",
)
ALL_MODEL_NAMES: tuple[str, ...] = (*TABULAR_MODEL_NAMES, *SEQUENCE_MODEL_NAMES)

# Frozen Phase 2 calibration policy: Platt scaling is used as primary calibration for sequence
# models, while both raw and Platt are evaluated and reported for all 5 model families.
FROZEN_PRIMARY_CALIBRATION: dict[str, str] = {
    "last_state_spatial": "platt",
    "logistic_k8": "platt",
    "xgboost_k8": "platt",
    "temporal_cnn_1d": "platt",
    "small_causal_transformer": "platt",
}

BINARY_METRIC_KEYS: tuple[str, ...] = (
    "pr_auc",
    "roc_auc",
    "brier_score",
    "ece",
    "f1",
    "log_loss",
)
MULTICLASS_METRIC_KEYS: tuple[str, ...] = (
    "macro_f1",
    "log_loss",
    "accuracy",
)


def _round_or_none(val: float | None, digits: int = 6) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    return round(float(val), digits)


def _mean_std_summary(
    metric_rows: list[dict[str, Any]],
    keys: tuple[str, ...],
) -> dict[str, Any]:
    """Summarize mean and sample standard deviation across groups or deterministic seeds."""
    out: dict[str, Any] = {}
    for k in keys:
        vals = np.asarray(
            [float(r[k]) for r in metric_rows if r.get(k) is not None and np.isfinite(r[k])],
            dtype=np.float64,
        )
        if len(vals) == 0:
            out[k] = {"mean": None, "std": None, "values": []}
        else:
            out[k] = {
                "mean": round(float(np.mean(vals)), 6),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
                "values": [round(float(v), 6) for v in vals.tolist()],
            }
    return out


def _summarize_per_match_dataframe(
    pm_df: pd.DataFrame,
    metric_cols: tuple[str, ...],
) -> dict[str, Any]:
    """Summarize per-match metric distributions across all evaluated matches."""
    summary: dict[str, Any] = {
        "n_matches": int(len(pm_df)),
        "total_samples": int(pm_df["n_samples"].sum()) if "n_samples" in pm_df.columns else 0,
    }
    for col in metric_cols:
        if col not in pm_df.columns:
            continue
        vals = pm_df[col].to_numpy(dtype=np.float64)
        vals = vals[np.isfinite(vals)]
        if len(vals) == 0:
            summary[col] = {
                "mean": None,
                "std": None,
                "median": None,
                "min": None,
                "max": None,
                "n_valid_matches": 0,
            }
        else:
            summary[col] = {
                "mean": round(float(np.mean(vals)), 6),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
                "median": round(float(np.median(vals)), 6),
                "min": round(float(np.min(vals)), 6),
                "max": round(float(np.max(vals)), 6),
                "n_valid_matches": int(len(vals)),
            }
    return summary


def _safe_hardware_info() -> dict[str, Any]:
    """Return PyTorch/CUDA hardware metadata without requiring torch at module import time."""
    try:
        from tactical_lab.models_sequence import get_runtime_hardware_info

        return get_runtime_hardware_info()
    except ImportError:
        return {
            "torch_version": "not_installed",
            "cuda_available": False,
            "cuda_version": None,
            "cudnn_version": None,
            "gpu_count": 0,
            "gpu_model": "cpu_only",
        }


def _active_device_summary(device: str | None = None) -> tuple[str, str]:
    """Return active (pytorch_device_label, xgboost_device) without requiring torch at import."""
    try:
        from tactical_lab.models_sequence import format_device_label

        torch_label = format_device_label(device)
    except ImportError:
        torch_label = "cpu"
    xgb_device = resolve_xgboost_device(device)
    return torch_label, xgb_device


def get_frozen_hyperparameters_spec(config: Phase3Config) -> dict[str, Any]:
    """Return the exact frozen Phase 1 and Phase 2 hyperparameters for all 5 model families."""
    return {
        "zero_tuning_on_test_data": True,
        "window_size": int(config.window_size),
        "danger_horizon_seconds": float(config.danger_horizon_seconds),
        "internal_val_fraction": float(config.internal_val_fraction),
        "calibration_methods": list(config.calibration_methods),
        "primary_calibration_by_model": dict(FROZEN_PRIMARY_CALIBRATION),
        "models": {
            "last_state_spatial": {
                "family": "logistic_regression",
                "feature_set": "LAST_STATE_SPATIAL_FEATURES",
                "imputer": "median",
                "scaler": "StandardScaler (fit on training split only)",
                "solver": "lbfgs",
                "max_iter": 1000,
            },
            "logistic_k8": {
                "family": "logistic_regression",
                "feature_set": "all_causal_k8_tabular_features",
                "imputer": "median",
                "scaler": "StandardScaler (fit on training split only)",
                "solver": "lbfgs",
                "max_iter": 1000,
            },
            "xgboost_k8": {
                "family": "xgboost",
                "feature_set": "all_causal_k8_tabular_features",
                "n_estimators": int(config.xgb_n_estimators),
                "max_depth": 4,
                "learning_rate": 0.05,
                "subsample": 0.8,
                "colsample_bytree": 0.8,
                "min_child_weight": 10,
                "reg_lambda": 2.0,
                "tree_method": "hist",
                "device": resolve_xgboost_device(),
            },
            "temporal_cnn_1d": {
                "family": "pytorch_sequence",
                "channels": int(config.cnn_channels),
                "kernel_size": int(config.cnn_kernel_size),
                "dilations": list(config.cnn_dilations),
                "dropout": float(config.dropout),
                "optimizer": "AdamW",
                "learning_rate": float(config.learning_rate),
                "weight_decay": float(config.weight_decay),
                "batch_size": int(config.batch_size),
                "max_epochs": int(config.max_epochs),
                "early_stopping_patience": int(config.early_stopping_patience),
                "primary_calibration": "platt",
            },
            "small_causal_transformer": {
                "family": "pytorch_sequence",
                "d_model": int(config.d_model),
                "nhead": int(config.nhead),
                "dim_feedforward": int(config.dim_feedforward),
                "num_layers": int(config.num_transformer_layers),
                "dropout": float(config.dropout),
                "optimizer": "AdamW",
                "learning_rate": float(config.learning_rate),
                "weight_decay": float(config.weight_decay),
                "batch_size": int(config.batch_size),
                "max_epochs": int(config.max_epochs),
                "early_stopping_patience": int(config.early_stopping_patience),
                "primary_calibration": "platt",
            },
        },
    }


def _align_multiclass_proba(estimator: Any, probs: np.ndarray, n_classes: int) -> np.ndarray:
    """Align predicted probability columns across all n_classes if a small split omits a class."""
    if probs.shape[1] == n_classes:
        return np.asarray(probs, dtype=np.float64)
    aligned = np.full((probs.shape[0], n_classes), 1e-7, dtype=np.float64)
    classes_ = (
        estimator.named_steps["clf"].classes_
        if isinstance(estimator, Pipeline)
        else estimator.classes_
    )
    for col_i, cls_id in enumerate(classes_):
        aligned[:, int(cls_id)] = probs[:, col_i]
    aligned /= aligned.sum(axis=1, keepdims=True)
    return aligned


def _fit_predict_tabular_danger(
    *,
    spec: BaselineSpec,
    x_fit: np.ndarray,
    y_fit: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    x_test: np.ndarray,
    fit_match_ids: tuple[int, ...],
    val_match_ids: tuple[int, ...],
    test_match_ids: tuple[int, ...],
    seed: int,
    config: Phase3Config,
    device: str | None = None,
) -> dict[str, Any]:
    """Fit one frozen tabular baseline on fit matches, calibrate on val, predict on test."""
    fit_set = set(fit_match_ids)
    val_set = set(val_match_ids)
    test_set = set(test_match_ids)
    if not fit_set.isdisjoint(val_set):
        raise ValueError("Tabular Danger-10s leakage: fit and val match IDs overlap.")
    if not (fit_set | val_set).isdisjoint(test_set):
        raise ValueError("Tabular Danger-10s leakage: test match IDs overlap fit or val.")

    estimator = _build_binary_estimator(
        spec.model_kind,
        random_seed=seed,
        xgb_n_estimators=config.xgb_n_estimators,
        xgb_n_jobs=config.xgb_n_jobs,
        device=device,
    )
    estimator.fit(x_fit, y_fit)

    raw_val = estimator.predict_proba(x_val)[:, 1]
    raw_test = estimator.predict_proba(x_test)[:, 1]

    calibrators: dict[str, BinaryCalibrator] = {}
    val_probs: dict[str, np.ndarray] = {}
    test_probs: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    val_thresholds: dict[str, float] = {}
    val_metrics: dict[str, dict[str, float]] = {}

    for cal_name in config.calibration_methods:
        calibrator = BinaryCalibrator(cal_name).fit(raw_val, y_val)
        cal_val = calibrator.transform(raw_val)
        cal_test = calibrator.transform(raw_test)

        val_thr, _ = select_best_f1_threshold(y_val, cal_val)
        val_m = compute_binary_metrics(y_val, cal_val, threshold=val_thr, ece_bins=config.ece_bins)

        calibrators[cal_name] = calibrator
        val_probs[cal_name] = cal_val
        test_probs[cal_name] = cal_test
        test_preds[cal_name] = (cal_test >= val_thr).astype(np.int64)
        val_thresholds[cal_name] = float(val_thr)
        val_metrics[cal_name] = val_m

    return {
        "estimator": estimator,
        "calibrators": calibrators,
        "val_probs": val_probs,
        "test_probs": test_probs,
        "test_preds": test_preds,
        "val_thresholds": val_thresholds,
        "val_metrics": val_metrics,
    }


def _fit_predict_tabular_next_action(
    *,
    spec: BaselineSpec,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    train_match_ids: tuple[int, ...],
    test_match_ids: tuple[int, ...],
    seed: int,
    config: Phase3Config,
    device: str | None = None,
) -> dict[str, Any]:
    """Fit one frozen tabular baseline on training matches and predict Next-Action on test."""
    if not set(train_match_ids).isdisjoint(set(test_match_ids)):
        raise ValueError("Tabular Next-Action leakage: train and test match IDs overlap.")

    n_classes = len(NEXT_ACTION_CLASSES)
    estimator = _build_multiclass_estimator(
        spec.model_kind,
        n_classes=n_classes,
        random_seed=seed,
        xgb_n_estimators=config.xgb_n_estimators,
        xgb_n_jobs=config.xgb_n_jobs,
        device=device,
    )
    estimator.fit(x_train, y_train)
    probs_test = _align_multiclass_proba(
        estimator, estimator.predict_proba(x_test), n_classes=n_classes
    )
    return {
        "estimator": estimator,
        "test_probs": probs_test,
    }


def _fit_predict_sequence_danger(
    *,
    model_name: Literal["temporal_cnn_1d", "small_causal_transformer"],
    train_dataset: SequenceDatasetBundle,
    fit_match_ids: tuple[int, ...],
    val_match_ids: tuple[int, ...],
    test_dataset: SequenceDatasetBundle,
    test_match_ids: tuple[int, ...],
    seed: int,
    config: Phase3Config,
    device: str | None = None,
) -> dict[str, Any]:
    """Fit one frozen sequence model on fit matches, calibrate on val, predict on test."""
    from tactical_lab.models_sequence import (
        build_sequence_model,
        predict_sequence_model,
        seed_everything,
        train_sequence_model,
    )

    fit_set = set(fit_match_ids)
    val_set = set(val_match_ids)
    test_set = set(test_match_ids)
    if not fit_set.isdisjoint(val_set):
        raise ValueError("Sequence Danger-10s leakage: fit and val match IDs overlap.")
    if not (fit_set | val_set).isdisjoint(test_set):
        raise ValueError("Sequence Danger-10s leakage: test match IDs overlap fit or val.")

    fit_mask = np.isin(train_dataset.match_ids, fit_match_ids)
    val_mask = np.isin(train_dataset.match_ids, val_match_ids)
    test_mask = np.isin(test_dataset.match_ids, test_match_ids)

    scaler = CausalSequenceScaler()
    x_cont_fit = scaler.fit_transform(
        train_dataset.continuous[fit_mask],
        train_dataset.mask[fit_mask],
        match_ids=train_dataset.match_ids[fit_mask],
    )
    scaler.assert_disjoint_from(val_match_ids)
    scaler.assert_disjoint_from(test_match_ids)

    x_cont_val = scaler.transform(train_dataset.continuous[val_mask], train_dataset.mask[val_mask])
    x_cont_test = scaler.transform(test_dataset.continuous[test_mask], test_dataset.mask[test_mask])

    seed_everything(seed)
    model = build_sequence_model(
        model_name=model_name,
        continuous_dim=train_dataset.continuous.shape[2],
        out_dim=1,
        categorical_vocab_sizes=train_dataset.categorical_vocab_sizes,
        dropout=config.dropout,
        d_model=config.d_model,
        nhead=config.nhead,
        dim_feedforward=config.dim_feedforward,
        num_transformer_layers=config.num_transformer_layers,
        cnn_channels=config.cnn_channels,
        cnn_kernel_size=config.cnn_kernel_size,
        cnn_dilations=config.cnn_dilations,
    )

    train_res = train_sequence_model(
        model,
        x_cont_fit=x_cont_fit,
        x_cat_fit=train_dataset.categorical[fit_mask],
        mask_fit=train_dataset.mask[fit_mask],
        y_fit=train_dataset.targets[fit_mask],
        x_cont_val=x_cont_val,
        x_cat_val=train_dataset.categorical[val_mask],
        mask_val=train_dataset.mask[val_mask],
        y_val=train_dataset.targets[val_mask],
        task="danger_10s",
        seed=seed,
        batch_size=config.batch_size,
        max_epochs=config.max_epochs,
        early_stopping_patience=config.early_stopping_patience,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        use_amp=config.use_amp,
        num_workers=config.num_workers,
        device=device,
    )

    raw_val = predict_sequence_model(
        train_res.model,
        x_cont=x_cont_val,
        x_cat=train_dataset.categorical[val_mask],
        mask=train_dataset.mask[val_mask],
        task="danger_10s",
        batch_size=max(config.batch_size, 1024),
        use_amp=config.use_amp,
        device=device,
    )
    raw_test = predict_sequence_model(
        train_res.model,
        x_cont=x_cont_test,
        x_cat=test_dataset.categorical[test_mask],
        mask=test_dataset.mask[test_mask],
        task="danger_10s",
        batch_size=max(config.batch_size, 1024),
        use_amp=config.use_amp,
        device=device,
    )
    assert isinstance(raw_val, np.ndarray) and isinstance(raw_test, np.ndarray)

    y_val = train_dataset.targets[val_mask]
    calibrators: dict[str, BinaryCalibrator] = {}
    val_probs: dict[str, np.ndarray] = {}
    test_probs: dict[str, np.ndarray] = {}
    test_preds: dict[str, np.ndarray] = {}
    val_thresholds: dict[str, float] = {}
    val_metrics: dict[str, dict[str, float]] = {}

    for cal_name in config.calibration_methods:
        calibrator = BinaryCalibrator(cal_name).fit(raw_val, y_val)
        cal_val = calibrator.transform(raw_val)
        cal_test = calibrator.transform(raw_test)

        val_thr, _ = select_best_f1_threshold(y_val, cal_val)
        val_m = compute_binary_metrics(y_val, cal_val, threshold=val_thr, ece_bins=config.ece_bins)

        calibrators[cal_name] = calibrator
        val_probs[cal_name] = cal_val
        test_probs[cal_name] = cal_test
        test_preds[cal_name] = (cal_test >= val_thr).astype(np.int64)
        val_thresholds[cal_name] = float(val_thr)
        val_metrics[cal_name] = val_m

    return {
        "model": train_res.model,
        "scaler": scaler,
        "calibrators": calibrators,
        "val_probs": val_probs,
        "test_probs": test_probs,
        "test_preds": test_preds,
        "val_thresholds": val_thresholds,
        "val_metrics": val_metrics,
        "train_log": {
            "seed": int(seed),
            "best_epoch": int(train_res.best_epoch),
            "epochs_ran": int(train_res.epochs_ran),
            "best_val_loss": round(float(train_res.best_val_loss), 6),
        },
    }


def _fit_predict_sequence_next_action(
    *,
    model_name: Literal["temporal_cnn_1d", "small_causal_transformer"],
    train_dataset: SequenceDatasetBundle,
    fit_match_ids: tuple[int, ...],
    val_match_ids: tuple[int, ...],
    test_dataset: SequenceDatasetBundle,
    test_match_ids: tuple[int, ...],
    seed: int,
    config: Phase3Config,
    device: str | None = None,
) -> dict[str, Any]:
    """Fit one frozen sequence model on fit matches (early stop on val) for Next-Action."""
    from tactical_lab.models_sequence import (
        build_sequence_model,
        predict_sequence_model,
        seed_everything,
        train_sequence_model,
    )

    fit_set = set(fit_match_ids)
    val_set = set(val_match_ids)
    test_set = set(test_match_ids)
    if not fit_set.isdisjoint(val_set):
        raise ValueError("Sequence Next-Action leakage: fit and val match IDs overlap.")
    if not (fit_set | val_set).isdisjoint(test_set):
        raise ValueError("Sequence Next-Action leakage: test match IDs overlap fit or val.")

    fit_mask = np.isin(train_dataset.match_ids, fit_match_ids)
    val_mask = np.isin(train_dataset.match_ids, val_match_ids)
    test_mask = np.isin(test_dataset.match_ids, test_match_ids)

    scaler = CausalSequenceScaler()
    x_cont_fit = scaler.fit_transform(
        train_dataset.continuous[fit_mask],
        train_dataset.mask[fit_mask],
        match_ids=train_dataset.match_ids[fit_mask],
    )
    scaler.assert_disjoint_from(val_match_ids)
    scaler.assert_disjoint_from(test_match_ids)

    x_cont_val = scaler.transform(train_dataset.continuous[val_mask], train_dataset.mask[val_mask])
    x_cont_test = scaler.transform(test_dataset.continuous[test_mask], test_dataset.mask[test_mask])

    n_classes = len(NEXT_ACTION_CLASSES)
    seed_everything(seed)
    model = build_sequence_model(
        model_name=model_name,
        continuous_dim=train_dataset.continuous.shape[2],
        out_dim=n_classes,
        categorical_vocab_sizes=train_dataset.categorical_vocab_sizes,
        dropout=config.dropout,
        d_model=config.d_model,
        nhead=config.nhead,
        dim_feedforward=config.dim_feedforward,
        num_transformer_layers=config.num_transformer_layers,
        cnn_channels=config.cnn_channels,
        cnn_kernel_size=config.cnn_kernel_size,
        cnn_dilations=config.cnn_dilations,
    )

    train_res = train_sequence_model(
        model,
        x_cont_fit=x_cont_fit,
        x_cat_fit=train_dataset.categorical[fit_mask],
        mask_fit=train_dataset.mask[fit_mask],
        y_fit=train_dataset.targets[fit_mask],
        x_cont_val=x_cont_val,
        x_cat_val=train_dataset.categorical[val_mask],
        mask_val=train_dataset.mask[val_mask],
        y_val=train_dataset.targets[val_mask],
        task="next_action",
        seed=seed,
        batch_size=config.batch_size,
        max_epochs=config.max_epochs,
        early_stopping_patience=config.early_stopping_patience,
        learning_rate=config.learning_rate,
        weight_decay=config.weight_decay,
        use_amp=config.use_amp,
        num_workers=config.num_workers,
        device=device,
    )

    probs_test = predict_sequence_model(
        train_res.model,
        x_cont=x_cont_test,
        x_cat=test_dataset.categorical[test_mask],
        mask=test_dataset.mask[test_mask],
        task="next_action",
        batch_size=max(config.batch_size, 1024),
        use_amp=config.use_amp,
        device=device,
    )
    assert isinstance(probs_test, np.ndarray)
    return {
        "model": train_res.model,
        "scaler": scaler,
        "test_probs": probs_test,
        "train_log": {
            "seed": int(seed),
            "best_epoch": int(train_res.best_epoch),
            "epochs_ran": int(train_res.epochs_ran),
            "best_val_loss": round(float(train_res.best_val_loss), 6),
        },
    }


def run_multi_group_lto_evaluation(
    *,
    matches_df: pd.DataFrame,
    events_by_match: dict[int, pd.DataFrame],
    danger_bundle: CausalFeatureBundle,
    danger_seq_ds: SequenceDatasetBundle,
    na_bundle: CausalFeatureBundle,
    na_seq_ds: SequenceDatasetBundle,
    config: Phase3Config,
    team_groups: dict[str, tuple[str, ...]] | None = None,
    device: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Evaluate all 5 frozen model families across the 4 Leave-Teams-Out groups on Qatar 2022.

    For each group:
    - Excludes ALL matches involving any held-out test team (possession or opponent) from train.
    - Carves an internal match-grouped validation split inside the group's training matches.
    - Fits scalers, Platt calibration, early stopping, and F1 thresholds strictly on train/val.
    - Evaluates on the group's held-out test matches with zero tuning on test data.
    """
    lto_splits = generate_leave_teams_out_splits(
        matches_df=matches_df,
        team_groups=team_groups if team_groups is not None else WC_2022_LEAVE_TEAMS_OUT_GROUPS,
    )

    tab_specs = get_phase1_baseline_specs(danger_bundle.feature_names)
    d_meta = danger_bundle.meta_df.reset_index(drop=True)
    d_tab = danger_bundle.tabular_df.reset_index(drop=True)
    d_matches = d_meta["match_id"].to_numpy(dtype=np.int64)
    d_y = d_meta["danger_10s"].to_numpy(dtype=np.int64)

    na_meta = na_bundle.meta_df.reset_index(drop=True)
    na_tab = na_bundle.tabular_df.reset_index(drop=True)
    na_matches = na_meta["match_id"].to_numpy(dtype=np.int64)
    na_y = na_meta["next_action_id"].to_numpy(dtype=np.int64)

    group_specs_summary: list[dict[str, Any]] = []
    danger_per_group: dict[str, dict[str, list[dict[str, Any]]]] = {
        m: {cal: [] for cal in config.calibration_methods} for m in ALL_MODEL_NAMES
    }
    na_per_group: dict[str, list[dict[str, Any]]] = {m: [] for m in ALL_MODEL_NAMES}

    # Pooled test predictions across the 4 disjoint LTO test sets for match-level bootstrap CIs.
    pooled_d_matches: list[np.ndarray] = []
    pooled_d_y: list[np.ndarray] = []
    pooled_d_probs: dict[tuple[str, str], list[np.ndarray]] = {
        (m, cal): [] for m in ALL_MODEL_NAMES for cal in config.calibration_methods
    }
    pooled_d_preds: dict[tuple[str, str], list[np.ndarray]] = {
        (m, cal): [] for m in ALL_MODEL_NAMES for cal in config.calibration_methods
    }

    pooled_na_matches: list[np.ndarray] = []
    pooled_na_y: list[np.ndarray] = []
    pooled_na_probs: dict[str, list[np.ndarray]] = {m: [] for m in ALL_MODEL_NAMES}

    seen_test_matches: set[int] = set()
    torch_dev_label, xgb_dev_label = _active_device_summary(device)

    for g_idx, split in enumerate(lto_splits):
        t_group = time.perf_counter()
        fit_ids, val_ids = split_internal_match_validation(
            match_ids=split.train_match_ids,
            internal_val_fraction=config.internal_val_fraction,
            random_seed=config.split_seed + 100 + g_idx,
        )
        # Strict match-level and event-level zero team overlap verification.
        verify_lto_split_zero_team_leakage(
            split=split,
            matches_df=matches_df,
            fit_match_ids=fit_ids,
            val_match_ids=val_ids,
            events_by_match=events_by_match,
        )

        test_set = set(split.test_match_ids)
        if not seen_test_matches.isdisjoint(test_set):
            raise ValueError(f"LTO test matches overlap across groups at {split.group_name}.")
        seen_test_matches |= test_set

        d_fit_mask = np.isin(d_matches, fit_ids)
        d_val_mask = np.isin(d_matches, val_ids)
        d_test_mask = np.isin(d_matches, split.test_match_ids)

        na_train_mask = np.isin(na_matches, split.train_match_ids)
        na_test_mask = np.isin(na_matches, split.test_match_ids)

        if verbose:
            print(
                f"  [LTO {g_idx + 1}/{len(lto_splits)}] {split.group_name}: "
                f"fit={len(fit_ids)}, val={len(val_ids)}, test={len(split.test_match_ids)}, "
                f"bridge_excluded={len(split.excluded_bridge_match_ids)} matches "
                f"| device={torch_dev_label}, xgb={xgb_dev_label}"
            )

        group_specs_summary.append(
            {
                "group_name": split.group_name,
                "test_teams": list(split.test_teams),
                "train_teams_count": len(split.train_teams),
                "n_train_matches": len(split.train_match_ids),
                "n_fit_matches": len(fit_ids),
                "n_val_matches": len(val_ids),
                "n_test_matches": len(split.test_match_ids),
                "n_excluded_bridge_matches": len(split.excluded_bridge_match_ids),
                "n_danger_test_samples": int(np.sum(d_test_mask)),
                "danger_test_positive_rate": _round_or_none(float(np.mean(d_y[d_test_mask]))),
                "n_next_action_test_samples": int(np.sum(na_test_mask)),
            }
        )

        pooled_d_matches.append(d_matches[d_test_mask])
        pooled_d_y.append(d_y[d_test_mask])
        pooled_na_matches.append(na_matches[na_test_mask])
        pooled_na_y.append(na_y[na_test_mask])

        # 1. Classical tabular models (last_state_spatial, logistic_k8, xgboost_k8).
        for spec in tab_specs:
            x_d = d_tab[spec.feature_columns].to_numpy(dtype=np.float64)
            tab_d = _fit_predict_tabular_danger(
                spec=spec,
                x_fit=x_d[d_fit_mask],
                y_fit=d_y[d_fit_mask],
                x_val=x_d[d_val_mask],
                y_val=d_y[d_val_mask],
                x_test=x_d[d_test_mask],
                fit_match_ids=fit_ids,
                val_match_ids=val_ids,
                test_match_ids=split.test_match_ids,
                seed=config.lto_seed + g_idx,
                config=config,
                device=device,
            )
            for cal_name in config.calibration_methods:
                probs_t = tab_d["test_probs"][cal_name]
                preds_t = tab_d["test_preds"][cal_name]
                thr = tab_d["val_thresholds"][cal_name]
                test_m = compute_binary_metrics(
                    d_y[d_test_mask], probs_t, threshold=thr, ece_bins=config.ece_bins
                )
                pooled_d_probs[(spec.name, cal_name)].append(probs_t)
                pooled_d_preds[(spec.name, cal_name)].append(preds_t)
                danger_per_group[spec.name][cal_name].append(
                    {
                        "group_name": split.group_name,
                        "n_test_matches": len(split.test_match_ids),
                        "n_test_samples": int(np.sum(d_test_mask)),
                        "val_selected_threshold": _round_or_none(thr),
                        "val_brier_score": _round_or_none(
                            tab_d["val_metrics"][cal_name]["brier_score"]
                        ),
                        "val_ece": _round_or_none(tab_d["val_metrics"][cal_name]["ece"]),
                        **{k: _round_or_none(test_m[k]) for k in BINARY_METRIC_KEYS},
                        "positive_rate": _round_or_none(test_m["positive_rate"]),
                    }
                )

            x_na = na_tab[spec.feature_columns].to_numpy(dtype=np.float64)
            tab_na = _fit_predict_tabular_next_action(
                spec=spec,
                x_train=x_na[na_train_mask],
                y_train=na_y[na_train_mask],
                x_test=x_na[na_test_mask],
                train_match_ids=split.train_match_ids,
                test_match_ids=split.test_match_ids,
                seed=config.lto_seed + g_idx,
                config=config,
                device=device,
            )
            na_m = compute_multiclass_metrics(
                na_y[na_test_mask], tab_na["test_probs"], n_classes=len(NEXT_ACTION_CLASSES)
            )
            pooled_na_probs[spec.name].append(tab_na["test_probs"])
            na_per_group[spec.name].append(
                {
                    "group_name": split.group_name,
                    "n_test_matches": len(split.test_match_ids),
                    "n_test_samples": int(np.sum(na_test_mask)),
                    "macro_f1": _round_or_none(na_m["macro_f1"]),
                    "log_loss": _round_or_none(na_m["log_loss"]),
                    "accuracy": _round_or_none(na_m["accuracy"]),
                    "per_class_f1": {
                        k: _round_or_none(v) for k, v in na_m["per_class_f1"].items()
                    },
                }
            )

        # 2. PyTorch sequence models (temporal_cnn_1d, small_causal_transformer).
        for seq_name in SEQUENCE_MODEL_NAMES:
            run_seed = config.lto_seed * 100 + g_idx
            seq_d = _fit_predict_sequence_danger(
                model_name=seq_name,
                train_dataset=danger_seq_ds,
                fit_match_ids=fit_ids,
                val_match_ids=val_ids,
                test_dataset=danger_seq_ds,
                test_match_ids=split.test_match_ids,
                seed=run_seed,
                config=config,
                device=device,
            )
            for cal_name in config.calibration_methods:
                probs_t = seq_d["test_probs"][cal_name]
                preds_t = seq_d["test_preds"][cal_name]
                thr = seq_d["val_thresholds"][cal_name]
                test_m = compute_binary_metrics(
                    d_y[d_test_mask], probs_t, threshold=thr, ece_bins=config.ece_bins
                )
                pooled_d_probs[(seq_name, cal_name)].append(probs_t)
                pooled_d_preds[(seq_name, cal_name)].append(preds_t)
                danger_per_group[seq_name][cal_name].append(
                    {
                        "group_name": split.group_name,
                        "n_test_matches": len(split.test_match_ids),
                        "n_test_samples": int(np.sum(d_test_mask)),
                        "val_selected_threshold": _round_or_none(thr),
                        "val_brier_score": _round_or_none(
                            seq_d["val_metrics"][cal_name]["brier_score"]
                        ),
                        "val_ece": _round_or_none(seq_d["val_metrics"][cal_name]["ece"]),
                        "best_epoch": seq_d["train_log"]["best_epoch"],
                        "epochs_ran": seq_d["train_log"]["epochs_ran"],
                        **{k: _round_or_none(test_m[k]) for k in BINARY_METRIC_KEYS},
                        "positive_rate": _round_or_none(test_m["positive_rate"]),
                    }
                )

            seq_na = _fit_predict_sequence_next_action(
                model_name=seq_name,
                train_dataset=na_seq_ds,
                fit_match_ids=fit_ids,
                val_match_ids=val_ids,
                test_dataset=na_seq_ds,
                test_match_ids=split.test_match_ids,
                seed=run_seed,
                config=config,
                device=device,
            )
            na_m = compute_multiclass_metrics(
                na_y[na_test_mask], seq_na["test_probs"], n_classes=len(NEXT_ACTION_CLASSES)
            )
            pooled_na_probs[seq_name].append(seq_na["test_probs"])
            na_per_group[seq_name].append(
                {
                    "group_name": split.group_name,
                    "n_test_matches": len(split.test_match_ids),
                    "n_test_samples": int(np.sum(na_test_mask)),
                    "best_epoch": seq_na["train_log"]["best_epoch"],
                    "epochs_ran": seq_na["train_log"]["epochs_ran"],
                    "macro_f1": _round_or_none(na_m["macro_f1"]),
                    "log_loss": _round_or_none(na_m["log_loss"]),
                    "accuracy": _round_or_none(na_m["accuracy"]),
                    "per_class_f1": {
                        k: _round_or_none(v) for k, v in na_m["per_class_f1"].items()
                    },
                }
            )

        if verbose:
            print(
                f"    -> [LTO {g_idx + 1}/{len(lto_splits)}] {split.group_name} complete "
                f"| device={torch_dev_label} | elapsed={time.perf_counter() - t_group:.1f}s"
            )

    # Aggregate 4-group mean +/- std and match-level bootstrap 95% CIs across pooled LTO tests.
    t_boot = time.perf_counter()
    all_d_matches = np.concatenate(pooled_d_matches)
    all_d_y = np.concatenate(pooled_d_y)
    all_na_matches = np.concatenate(pooled_na_matches)
    all_na_y = np.concatenate(pooled_na_y)

    danger_models_out: dict[str, Any] = {}
    for mname in ALL_MODEL_NAMES:
        per_cal_summary: dict[str, Any] = {}
        for cal_name in config.calibration_methods:
            probs_all = np.concatenate(pooled_d_probs[(mname, cal_name)])
            preds_all = np.concatenate(pooled_d_preds[(mname, cal_name)])
            boot_ci = match_level_bootstrap_binary(
                match_ids=all_d_matches,
                y_true=all_d_y,
                y_prob=probs_all,
                y_pred_binary=preds_all,
                n_resamples=config.bootstrap_resamples,
                ece_bins=config.ece_bins,
                random_seed=config.split_seed,
            )
            _, rel_bins = compute_ece_and_reliability(all_d_y, probs_all, n_bins=config.ece_bins)
            per_cal_summary[cal_name] = {
                "per_group": danger_per_group[mname][cal_name],
                "group_mean_std": _mean_std_summary(
                    danger_per_group[mname][cal_name], BINARY_METRIC_KEYS
                ),
                "pooled_bootstrap_ci": boot_ci,
                "pooled_reliability_curve": rel_bins,
            }
        danger_models_out[mname] = {
            "primary_calibration": FROZEN_PRIMARY_CALIBRATION[mname],
            "calibrations": per_cal_summary,
        }

    na_models_out: dict[str, Any] = {}
    for mname in ALL_MODEL_NAMES:
        probs_all = np.concatenate(pooled_na_probs[mname], axis=0)
        boot_ci = match_level_bootstrap_multiclass(
            match_ids=all_na_matches,
            y_true=all_na_y,
            y_prob=probs_all,
            n_resamples=config.bootstrap_resamples,
            random_seed=config.split_seed,
        )
        na_models_out[mname] = {
            "per_group": na_per_group[mname],
            "group_mean_std": _mean_std_summary(na_per_group[mname], MULTICLASS_METRIC_KEYS),
            "pooled_bootstrap_ci": boot_ci,
        }

    if verbose:
        print(
            f"  [LTO] Pooled match-level bootstrap (B={config.bootstrap_resamples}) complete "
            f"| elapsed={time.perf_counter() - t_boot:.1f}s"
        )

    return {
        "dataset": WC_2022_SPEC.name,
        "lto_seed": int(config.lto_seed),
        "n_groups": len(lto_splits),
        "n_pooled_test_matches": int(len(seen_test_matches)),
        "groups": group_specs_summary,
        "danger_10s": {
            "n_pooled_test_samples": int(len(all_d_y)),
            "pooled_positive_rate": _round_or_none(float(np.mean(all_d_y))),
            "models": danger_models_out,
        },
        "next_action": {
            "n_pooled_test_samples": int(len(all_na_y)),
            "models": na_models_out,
        },
    }


def audit_euro2024_dataset(
    *,
    raw_data_dir: Path,
    danger_horizon_seconds: float = 10.0,
    output_path: Path | None = None,
    max_matches: int | None = None,
    matches_df_override: pd.DataFrame | None = None,
    events_by_match_override: dict[int, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Run deterministic pre-training audit and labeling distribution check on UEFA Euro 2024."""
    if matches_df_override is not None and events_by_match_override is not None:
        matches_df = matches_df_override.copy()
        events_by_match = events_by_match_override
        # Compute lightweight audit fields directly from override frames in test mode.
        from tactical_lab.audit import check_chronological_dataframe
        from tactical_lab.data import verify_statsbomb_orientation

        total_events = int(sum(len(df) for df in events_by_match.values()))
        chrono_violations = sum(
            0 if check_chronological_dataframe(df) else 1 for df in events_by_match.values()
        )
        aligned_count = sum(
            1
            for df in events_by_match.values()
            if verify_statsbomb_orientation(df)["all_groups_aligned"]
        )
        audit_dict: dict[str, Any] = {
            "dataset_name": EURO_2024_SPEC.name,
            "competition_id": EURO_2024_SPEC.competition_id,
            "season_id": EURO_2024_SPEC.season_id,
            "match_count": int(len(matches_df)),
            "matches_file_sha256": "",
            "total_events": total_events,
            "total_chronological_order_violations": int(chrono_violations),
            "total_duplicate_event_indices": 0,
            "total_coordinates_checked": 0,
            "total_out_of_bounds_coordinates": 0,
            "total_possession_team_mismatches": 0,
            "total_possession_non_positive": 0,
            "total_possession_unknown_team": 0,
            "matches_with_aligned_orientation": int(aligned_count),
            "match_sha256_manifest": {},
            "matches": [],
        }
    else:
        report: PreTrainingAuditReport = run_pretraining_audit(
            spec=EURO_2024_SPEC,
            raw_data_dir=raw_data_dir,
            output_path=None,
            max_matches=max_matches,
        )
        audit_dict = report.model_dump()
        matches_df, events_by_match = load_euro2024_matches_and_events(
            raw_data_dir=raw_data_dir,
            max_matches=max_matches,
        )

    labeled = label_dataset(
        events_by_match=events_by_match,
        horizon_seconds=danger_horizon_seconds,
    )
    audit_payload = {
        **audit_dict,
        "coordinate_canonicalization_frame": "possession_team_id_attacking_toward_x120",
        "labeling": {
            "danger_audit": labeled["danger_audit"],
            "danger_distribution": labeled["danger_distribution"],
            "next_action_audit": labeled["next_action_audit"],
            "next_action_distribution": labeled["next_action_distribution"],
            "transition_matrix": labeled["transition_matrix"],
        },
    }
    if output_path is not None:
        write_json(audit_payload, output_path)

    return {
        "audit": audit_payload,
        "matches_df": matches_df,
        "events_by_match": events_by_match,
        "labeled": labeled,
    }


def compute_team_overlap_analysis(
    wc_matches_df: pd.DataFrame,
    euro_matches_df: pd.DataFrame,
) -> dict[str, Any]:
    """Document exact team overlap between FIFA World Cup 2022 and UEFA Euro 2024."""
    wc_teams = sorted(
        set(wc_matches_df["home_team_name"].astype(str))
        | set(wc_matches_df["away_team_name"].astype(str))
    )
    euro_teams = sorted(
        set(euro_matches_df["home_team_name"].astype(str))
        | set(euro_matches_df["away_team_name"].astype(str))
    )
    wc_set = set(wc_teams)
    euro_set = set(euro_teams)

    overlapping = sorted(wc_set & euro_set)
    euro_only = sorted(euro_set - wc_set)

    both_in_wc: list[int] = []
    one_in_wc: list[int] = []
    neither_in_wc: list[int] = []
    for row in euro_matches_df.sort_values("match_id").itertuples(index=False):
        mid = int(row.match_id)
        h_in = str(row.home_team_name) in wc_set
        a_in = str(row.away_team_name) in wc_set
        if h_in and a_in:
            both_in_wc.append(mid)
        elif h_in or a_in:
            one_in_wc.append(mid)
        else:
            neither_in_wc.append(mid)

    return {
        "wc2022_team_count": len(wc_teams),
        "euro2024_team_count": len(euro_teams),
        "overlapping_team_count": len(overlapping),
        "euro2024_only_team_count": len(euro_only),
        "wc2022_teams": wc_teams,
        "euro2024_teams": euro_teams,
        "overlapping_teams": overlapping,
        "euro2024_only_teams": euro_only,
        "euro2024_match_composition": {
            "total_matches": int(len(euro_matches_df)),
            "both_teams_in_wc2022": {
                "count": len(both_in_wc),
                "match_ids": both_in_wc,
            },
            "one_team_in_wc2022": {
                "count": len(one_in_wc),
                "match_ids": one_in_wc,
            },
            "neither_team_in_wc2022": {
                "count": len(neither_in_wc),
                "match_ids": neither_in_wc,
            },
        },
    }


def _team_id_to_name_map(
    matches_df: pd.DataFrame,
    events_by_match: dict[int, pd.DataFrame] | None = None,
) -> dict[int, str]:
    """Build deterministic team_id -> team_name mapping from match metadata and events."""
    mapping: dict[int, str] = {}
    for row in matches_df.itertuples(index=False):
        mapping[int(row.home_team_id)] = str(row.home_team_name)
        mapping[int(row.away_team_id)] = str(row.away_team_name)
    if events_by_match is not None:
        for ev_df in events_by_match.values():
            if ev_df.empty:
                continue
            for tid, tname in (
                ev_df[["possession_team_id", "possession_team_name"]]
                .drop_duplicates()
                .itertuples(index=False)
            ):
                if int(tid) not in mapping and str(tname):
                    mapping[int(tid)] = str(tname)
    return mapping


def evaluate_stratified_euro2024_breakdown(
    *,
    team_overlap: dict[str, Any],
    euro_matches_df: pd.DataFrame,
    danger_meta_df: pd.DataFrame,
    danger_model_outputs: dict[str, dict[str, np.ndarray]],
    na_meta_df: pd.DataFrame,
    na_model_probs: dict[str, np.ndarray],
    ece_bins: int = 10,
    bootstrap_resamples: int = 1000,
    random_seed: int = 42,
    events_by_match: dict[int, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Stratify Euro 2024 evaluation by teams appearing in WC 2022 vs teams absent from WC 2022.

    Every eligible event is assigned to 'in_wc2022' or 'absent_from_wc2022' based on its
    possession_team_id mapped to team name. Guarantees exhaustive, disjoint partitioning.
    """
    overlap_set = set(team_overlap["overlapping_teams"])
    euro_only_set = set(team_overlap["euro2024_only_teams"])
    tid_to_name = _team_id_to_name_map(euro_matches_df, events_by_match=events_by_match)

    def _assign_stratum_masks(meta_df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        team_names = [tid_to_name.get(int(tid), "") for tid in meta_df["possession_team_id"]]
        unknown = sorted({t for t in team_names if t not in overlap_set and t not in euro_only_set})
        if unknown:
            raise ValueError(
                f"Euro 2024 events contain teams not mapped in overlap analysis: {unknown}"
            )
        in_wc = np.array([t in overlap_set for t in team_names], dtype=np.bool_)
        absent_wc = np.array([t in euro_only_set for t in team_names], dtype=np.bool_)
        assert not np.any(in_wc & absent_wc)
        assert int(np.sum(in_wc) + np.sum(absent_wc)) == len(meta_df)
        return in_wc, absent_wc

    d_in_mask, d_abs_mask = _assign_stratum_masks(danger_meta_df)
    na_in_mask, na_abs_mask = _assign_stratum_masks(na_meta_df)

    d_matches = danger_meta_df["match_id"].to_numpy(dtype=np.int64)
    d_y = danger_meta_df["danger_10s"].to_numpy(dtype=np.int64)
    na_matches = na_meta_df["match_id"].to_numpy(dtype=np.int64)
    na_y = na_meta_df["next_action_id"].to_numpy(dtype=np.int64)

    strata_masks = {
        "in_wc2022": (d_in_mask, na_in_mask, sorted(overlap_set)),
        "absent_from_wc2022": (d_abs_mask, na_abs_mask, sorted(euro_only_set)),
    }

    out: dict[str, Any] = {
        "stratification_key": "possession_team_in_wc2022",
        "strata": {},
    }

    for stratum_name, (dm, nm, teams_list) in strata_masks.items():
        d_sub_y = d_y[dm]
        d_sub_m = d_matches[dm]
        na_sub_y = na_y[nm]
        na_sub_m = na_matches[nm]

        danger_models: dict[str, Any] = {}
        for model_key, pred_dict in danger_model_outputs.items():
            probs_sub = pred_dict["probs"][dm]
            preds_sub = pred_dict["preds"][dm]
            thr = float(pred_dict["threshold"])
            if len(d_sub_y) == 0:
                danger_models[model_key] = {"n_samples": 0, "metrics": {}, "bootstrap_ci": {}}
                continue
            metrics = compute_binary_metrics(d_sub_y, probs_sub, threshold=thr, ece_bins=ece_bins)
            metrics["f1"] = float(f1_score(d_sub_y, preds_sub, zero_division=0))
            boot_ci = match_level_bootstrap_binary(
                match_ids=d_sub_m,
                y_true=d_sub_y,
                y_prob=probs_sub,
                y_pred_binary=preds_sub,
                n_resamples=bootstrap_resamples,
                ece_bins=ece_bins,
                random_seed=random_seed,
            )
            danger_models[model_key] = {
                "calibration": pred_dict.get("calibration", "platt"),
                "frozen_wc2022_threshold": _round_or_none(thr),
                "metrics": {k: _round_or_none(metrics[k]) for k in BINARY_METRIC_KEYS},
                "bootstrap_ci": boot_ci,
            }

        na_models: dict[str, Any] = {}
        for model_key, probs_full in na_model_probs.items():
            probs_sub = probs_full[nm]
            if len(na_sub_y) == 0:
                na_models[model_key] = {"n_samples": 0, "metrics": {}, "bootstrap_ci": {}}
                continue
            metrics = compute_multiclass_metrics(
                na_sub_y, probs_sub, n_classes=len(NEXT_ACTION_CLASSES)
            )
            boot_ci = match_level_bootstrap_multiclass(
                match_ids=na_sub_m,
                y_true=na_sub_y,
                y_prob=probs_sub,
                n_resamples=bootstrap_resamples,
                random_seed=random_seed,
            )
            na_models[model_key] = {
                "metrics": {
                    "macro_f1": _round_or_none(metrics["macro_f1"]),
                    "log_loss": _round_or_none(metrics["log_loss"]),
                    "accuracy": _round_or_none(metrics["accuracy"]),
                    "per_class_f1": {
                        k: _round_or_none(v) for k, v in metrics["per_class_f1"].items()
                    },
                },
                "bootstrap_ci": boot_ci,
            }

        out["strata"][stratum_name] = {
            "teams": teams_list,
            "team_count": len(teams_list),
            "danger_10s": {
                "n_samples": int(len(d_sub_y)),
                "n_matches_represented": int(len(set(d_sub_m.tolist()))),
                "positive_rate": _round_or_none(float(np.mean(d_sub_y)))
                if len(d_sub_y) > 0
                else None,
                "models": danger_models,
            },
            "next_action": {
                "n_samples": int(len(na_sub_y)),
                "n_matches_represented": int(len(set(na_sub_m.tolist()))),
                "models": na_models,
            },
        }

    return out


def run_euro2024_external_transfer(
    *,
    wc_matches_df: pd.DataFrame,
    wc_danger_bundle: CausalFeatureBundle,
    wc_danger_seq_ds: SequenceDatasetBundle,
    wc_na_bundle: CausalFeatureBundle,
    wc_na_seq_ds: SequenceDatasetBundle,
    euro_matches_df: pd.DataFrame,
    euro_events_by_match: dict[int, pd.DataFrame],
    euro_danger_bundle: CausalFeatureBundle,
    euro_danger_seq_ds: SequenceDatasetBundle,
    euro_na_bundle: CausalFeatureBundle,
    euro_na_seq_ds: SequenceDatasetBundle,
    config: Phase3Config,
    artifacts_dir: Path,
    device: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train all 5 frozen models exclusively on WC 2022 and evaluate on Euro 2024 (zero tuning)."""
    wc_match_ids = tuple(sorted(int(m) for m in wc_matches_df["match_id"].tolist()))
    euro_match_ids = tuple(sorted(int(m) for m in euro_matches_df["match_id"].tolist()))
    if not set(wc_match_ids).isdisjoint(set(euro_match_ids)):
        raise ValueError("Match ID collision between WC 2022 and Euro 2024 datasets.")

    wc_fit_ids, wc_val_ids = split_internal_match_validation(
        match_ids=wc_match_ids,
        internal_val_fraction=config.internal_val_fraction,
        random_seed=config.split_seed,
    )
    assert set(wc_fit_ids).isdisjoint(wc_val_ids)
    assert set(wc_fit_ids).isdisjoint(euro_match_ids)
    assert set(wc_val_ids).isdisjoint(euro_match_ids)

    tab_specs = get_phase1_baseline_specs(wc_danger_bundle.feature_names)

    # WC 2022 masks and arrays.
    wc_d_meta = wc_danger_bundle.meta_df.reset_index(drop=True)
    wc_d_tab = wc_danger_bundle.tabular_df.reset_index(drop=True)
    wc_d_matches = wc_d_meta["match_id"].to_numpy(dtype=np.int64)
    wc_d_y = wc_d_meta["danger_10s"].to_numpy(dtype=np.int64)
    wc_d_fit_mask = np.isin(wc_d_matches, wc_fit_ids)
    wc_d_val_mask = np.isin(wc_d_matches, wc_val_ids)

    wc_na_meta = wc_na_bundle.meta_df.reset_index(drop=True)
    wc_na_tab = wc_na_bundle.tabular_df.reset_index(drop=True)
    wc_na_y = wc_na_meta["next_action_id"].to_numpy(dtype=np.int64)

    # Euro 2024 arrays.
    eu_d_meta = euro_danger_bundle.meta_df.reset_index(drop=True)
    eu_d_tab = euro_danger_bundle.tabular_df.reset_index(drop=True)
    eu_d_matches = eu_d_meta["match_id"].to_numpy(dtype=np.int64)
    eu_d_y = eu_d_meta["danger_10s"].to_numpy(dtype=np.int64)

    eu_na_meta = euro_na_bundle.meta_df.reset_index(drop=True)
    eu_na_tab = euro_na_bundle.tabular_df.reset_index(drop=True)
    eu_na_matches = eu_na_meta["match_id"].to_numpy(dtype=np.int64)
    eu_na_y = eu_na_meta["next_action_id"].to_numpy(dtype=np.int64)

    danger_models_summary: dict[str, Any] = {}
    na_models_summary: dict[str, Any] = {}
    danger_per_match_frames: list[pd.DataFrame] = []
    na_per_match_frames: list[pd.DataFrame] = []

    # Primary outputs per model for stratified WC22-overlap vs non-overlap analysis.
    strat_danger_outputs: dict[str, dict[str, Any]] = {}
    strat_na_probs: dict[str, np.ndarray] = {}

    euro_pred_df = eu_d_meta[
        [
            "match_id",
            "row_position",
            "event_index",
            "period",
            "possession",
            "possession_team_id",
            "event_type",
            "danger_10s",
        ]
    ].copy()

    torch_dev_label, xgb_dev_label = _active_device_summary(device)

    # 1. Classical tabular baselines trained strictly on WC 2022.
    for spec in tab_specs:
        t_tab = time.perf_counter()
        tab_dev = xgb_dev_label if spec.model_kind == "xgboost" else "cpu"
        if verbose:
            print(
                f"  [Euro 2024 Transfer] Training frozen {spec.name} on WC 2022 "
                f"(device={tab_dev})..."
            )
        x_wc_d = wc_d_tab[spec.feature_columns].to_numpy(dtype=np.float64)
        x_eu_d = eu_d_tab[spec.feature_columns].to_numpy(dtype=np.float64)

        tab_d = _fit_predict_tabular_danger(
            spec=spec,
            x_fit=x_wc_d[wc_d_fit_mask],
            y_fit=wc_d_y[wc_d_fit_mask],
            x_val=x_wc_d[wc_d_val_mask],
            y_val=wc_d_y[wc_d_val_mask],
            x_test=x_eu_d,
            fit_match_ids=wc_fit_ids,
            val_match_ids=wc_val_ids,
            test_match_ids=euro_match_ids,
            seed=config.split_seed,
            config=config,
            device=device,
        )

        cal_summary: dict[str, Any] = {}
        for cal_name in config.calibration_methods:
            probs = tab_d["test_probs"][cal_name]
            preds = tab_d["test_preds"][cal_name]
            thr = tab_d["val_thresholds"][cal_name]
            euro_pred_df[f"{spec.name}_{cal_name}_prob"] = probs

            metrics = compute_binary_metrics(eu_d_y, probs, threshold=thr, ece_bins=config.ece_bins)
            _, rel_bins = compute_ece_and_reliability(eu_d_y, probs, n_bins=config.ece_bins)
            boot_ci = match_level_bootstrap_binary(
                match_ids=eu_d_matches,
                y_true=eu_d_y,
                y_prob=probs,
                y_pred_binary=preds,
                n_resamples=config.bootstrap_resamples,
                ece_bins=config.ece_bins,
                random_seed=config.split_seed,
            )
            pm_df = compute_per_match_binary_metrics(
                match_ids=eu_d_matches,
                y_true=eu_d_y,
                y_prob=probs,
                thresholds=thr,
                ece_bins=config.ece_bins,
            )
            pm_df.insert(0, "calibration", cal_name)
            pm_df.insert(0, "model", spec.name)
            danger_per_match_frames.append(pm_df)

            cal_summary[cal_name] = {
                "wc2022_val_selected_threshold": _round_or_none(thr),
                "wc2022_val_metrics": {
                    k: _round_or_none(tab_d["val_metrics"][cal_name][k]) for k in BINARY_METRIC_KEYS
                },
                "metrics": {k: _round_or_none(metrics[k]) for k in BINARY_METRIC_KEYS},
                "bootstrap_ci": boot_ci,
                "reliability_curve": rel_bins,
                "per_match_summary": _summarize_per_match_dataframe(pm_df, BINARY_METRIC_KEYS),
            }

        prim_cal = FROZEN_PRIMARY_CALIBRATION[spec.name]
        strat_danger_outputs[spec.name] = {
            "probs": tab_d["test_probs"][prim_cal],
            "preds": tab_d["test_preds"][prim_cal],
            "threshold": tab_d["val_thresholds"][prim_cal],
            "calibration": prim_cal,
        }
        danger_models_summary[spec.name] = {
            "primary_calibration": prim_cal,
            "calibrations": cal_summary,
        }

        x_wc_na = wc_na_tab[spec.feature_columns].to_numpy(dtype=np.float64)
        x_eu_na = eu_na_tab[spec.feature_columns].to_numpy(dtype=np.float64)
        tab_na = _fit_predict_tabular_next_action(
            spec=spec,
            x_train=x_wc_na,
            y_train=wc_na_y,
            x_test=x_eu_na,
            train_match_ids=wc_match_ids,
            test_match_ids=euro_match_ids,
            seed=config.split_seed,
            config=config,
            device=device,
        )
        na_probs = tab_na["test_probs"]
        na_m = compute_multiclass_metrics(eu_na_y, na_probs, n_classes=len(NEXT_ACTION_CLASSES))
        na_boot = match_level_bootstrap_multiclass(
            match_ids=eu_na_matches,
            y_true=eu_na_y,
            y_prob=na_probs,
            n_resamples=config.bootstrap_resamples,
            random_seed=config.split_seed,
        )
        na_pm = compute_per_match_multiclass_metrics(
            match_ids=eu_na_matches,
            y_true=eu_na_y,
            y_prob=na_probs,
        )
        na_pm.insert(0, "model", spec.name)
        na_per_match_frames.append(na_pm)

        strat_na_probs[spec.name] = na_probs
        na_models_summary[spec.name] = {
            "metrics": {
                "macro_f1": _round_or_none(na_m["macro_f1"]),
                "log_loss": _round_or_none(na_m["log_loss"]),
                "accuracy": _round_or_none(na_m["accuracy"]),
                "per_class_f1": {k: _round_or_none(v) for k, v in na_m["per_class_f1"].items()},
            },
            "bootstrap_ci": na_boot,
            "per_match_summary": _summarize_per_match_dataframe(na_pm, MULTICLASS_METRIC_KEYS),
        }
        if verbose:
            print(
                f"    -> [Euro 2024 Transfer] {spec.name} complete "
                f"| device={tab_dev} | elapsed={time.perf_counter() - t_tab:.1f}s"
            )

    # 2. PyTorch sequence models: 5 deterministic seeds + 5-seed ensemble on Euro 2024.
    retained_transformer: dict[str, Any] = {}
    y_wc_d_val = wc_danger_seq_ds.targets[np.isin(wc_danger_seq_ds.match_ids, wc_val_ids)]

    for seq_name in SEQUENCE_MODEL_NAMES:
        t_seq_model = time.perf_counter()
        per_seed_d_metrics: dict[str, list[dict[str, float]]] = {
            cal: [] for cal in config.calibration_methods
        }
        seed_d_val_probs: dict[str, list[np.ndarray]] = {
            cal: [] for cal in config.calibration_methods
        }
        seed_d_eu_probs: dict[str, list[np.ndarray]] = {
            cal: [] for cal in config.calibration_methods
        }
        seed_d_eu_preds_primary: dict[str, np.ndarray] = {}
        seed_d_eu_probs_primary: dict[str, np.ndarray] = {}
        seed_d_thr_primary: dict[str, float] = {}
        d_train_logs: list[dict[str, Any]] = []

        per_seed_na_metrics: list[dict[str, float]] = []
        seed_na_eu_probs: list[np.ndarray] = []
        na_train_logs: list[dict[str, Any]] = []

        for seed_idx, seed in enumerate(config.seeds):
            t_seed = time.perf_counter()
            if verbose:
                print(
                    f"  [Euro 2024 Transfer] {seq_name} | seed {seed} "
                    f"({seed_idx + 1}/{len(config.seeds)}) | device={torch_dev_label}..."
                )
            seq_d = _fit_predict_sequence_danger(
                model_name=seq_name,
                train_dataset=wc_danger_seq_ds,
                fit_match_ids=wc_fit_ids,
                val_match_ids=wc_val_ids,
                test_dataset=euro_danger_seq_ds,
                test_match_ids=euro_match_ids,
                seed=seed,
                config=config,
                device=device,
            )
            d_train_logs.append(seq_d["train_log"])

            for cal_name in config.calibration_methods:
                probs_eu = seq_d["test_probs"][cal_name]
                preds_eu = seq_d["test_preds"][cal_name]
                thr = seq_d["val_thresholds"][cal_name]
                m_eu = compute_binary_metrics(
                    eu_d_y, probs_eu, threshold=thr, ece_bins=config.ece_bins
                )
                per_seed_d_metrics[cal_name].append(m_eu)
                seed_d_val_probs[cal_name].append(seq_d["val_probs"][cal_name])
                seed_d_eu_probs[cal_name].append(probs_eu)
                if seed_idx == 0:
                    seed_d_eu_probs_primary[cal_name] = probs_eu
                    seed_d_eu_preds_primary[cal_name] = preds_eu
                    seed_d_thr_primary[cal_name] = thr

            if seq_name == "small_causal_transformer" and seed_idx == 0:
                retained_transformer = {
                    "seed": int(seed),
                    "model": seq_d["model"],
                    "scaler": seq_d["scaler"],
                    "calibrators": seq_d["calibrators"],
                    "val_thresholds": seq_d["val_thresholds"],
                }

            seq_na = _fit_predict_sequence_next_action(
                model_name=seq_name,
                train_dataset=wc_na_seq_ds,
                fit_match_ids=wc_fit_ids,
                val_match_ids=wc_val_ids,
                test_dataset=euro_na_seq_ds,
                test_match_ids=euro_match_ids,
                seed=seed,
                config=config,
                device=device,
            )
            na_train_logs.append(seq_na["train_log"])
            na_m_eu = compute_multiclass_metrics(
                eu_na_y, seq_na["test_probs"], n_classes=len(NEXT_ACTION_CLASSES)
            )
            per_seed_na_metrics.append(
                {
                    "macro_f1": float(na_m_eu["macro_f1"]),
                    "log_loss": float(na_m_eu["log_loss"]),
                    "accuracy": float(na_m_eu["accuracy"]),
                }
            )
            seed_na_eu_probs.append(seq_na["test_probs"])
            if verbose:
                print(
                    f"    -> {seq_name} seed {seed} complete "
                    f"(danger ep={seq_d['train_log']['epochs_ran']}, "
                    f"na ep={seq_na['train_log']['epochs_ran']}) "
                    f"| device={torch_dev_label} | elapsed={time.perf_counter() - t_seed:.1f}s"
                )

        # Danger-10s summaries for single-seed mean +/- std and 5-seed ensemble.
        cal_summary_seq: dict[str, Any] = {}
        ens_outputs_by_cal: dict[str, dict[str, Any]] = {}
        for cal_name in config.calibration_methods:
            # 5-seed ensemble threshold selected strictly on WC 2022 internal validation split.
            ens_val_probs = np.mean(np.vstack(seed_d_val_probs[cal_name]), axis=0)
            ens_eu_probs = np.mean(np.vstack(seed_d_eu_probs[cal_name]), axis=0)
            ens_thr, _ = select_best_f1_threshold(y_wc_d_val, ens_val_probs)
            ens_eu_preds = (ens_eu_probs >= ens_thr).astype(np.int64)

            euro_pred_df[f"{seq_name}_{cal_name}_prob_seed{config.seeds[0]}"] = (
                seed_d_eu_probs_primary[cal_name]
            )
            euro_pred_df[f"{seq_name}_{cal_name}_prob_ensemble"] = ens_eu_probs

            ens_metrics = compute_binary_metrics(
                eu_d_y, ens_eu_probs, threshold=ens_thr, ece_bins=config.ece_bins
            )
            _, ens_rel_bins = compute_ece_and_reliability(
                eu_d_y, ens_eu_probs, n_bins=config.ece_bins
            )
            primary_boot = match_level_bootstrap_binary(
                match_ids=eu_d_matches,
                y_true=eu_d_y,
                y_prob=seed_d_eu_probs_primary[cal_name],
                y_pred_binary=seed_d_eu_preds_primary[cal_name],
                n_resamples=config.bootstrap_resamples,
                ece_bins=config.ece_bins,
                random_seed=config.split_seed,
            )
            ens_boot = match_level_bootstrap_binary(
                match_ids=eu_d_matches,
                y_true=eu_d_y,
                y_prob=ens_eu_probs,
                y_pred_binary=ens_eu_preds,
                n_resamples=config.bootstrap_resamples,
                ece_bins=config.ece_bins,
                random_seed=config.split_seed,
            )
            ens_pm = compute_per_match_binary_metrics(
                match_ids=eu_d_matches,
                y_true=eu_d_y,
                y_prob=ens_eu_probs,
                thresholds=ens_thr,
                ece_bins=config.ece_bins,
            )
            ens_pm.insert(0, "calibration", cal_name)
            ens_pm.insert(0, "model", f"{seq_name}_ensemble")
            danger_per_match_frames.append(ens_pm)

            ens_outputs_by_cal[cal_name] = {
                "probs": ens_eu_probs,
                "preds": ens_eu_preds,
                "threshold": ens_thr,
                "calibration": cal_name,
            }
            cal_summary_seq[cal_name] = {
                "seed_mean_std": _mean_std_summary(
                    per_seed_d_metrics[cal_name], BINARY_METRIC_KEYS
                ),
                "primary_seed_threshold": _round_or_none(seed_d_thr_primary[cal_name]),
                "primary_seed_bootstrap_ci": primary_boot,
                "ensemble_wc2022_val_threshold": _round_or_none(ens_thr),
                "ensemble_metrics": {
                    k: _round_or_none(ens_metrics[k]) for k in BINARY_METRIC_KEYS
                },
                "ensemble_bootstrap_ci": ens_boot,
                "ensemble_reliability_curve": ens_rel_bins,
                "ensemble_per_match_summary": _summarize_per_match_dataframe(
                    ens_pm, BINARY_METRIC_KEYS
                ),
            }

        prim_cal = FROZEN_PRIMARY_CALIBRATION[seq_name]
        strat_danger_outputs[seq_name] = {
            "probs": seed_d_eu_probs_primary[prim_cal],
            "preds": seed_d_eu_preds_primary[prim_cal],
            "threshold": seed_d_thr_primary[prim_cal],
            "calibration": prim_cal,
        }
        strat_danger_outputs[f"{seq_name}_ensemble"] = ens_outputs_by_cal[prim_cal]

        danger_models_summary[seq_name] = {
            "seeds": list(config.seeds),
            "primary_calibration": prim_cal,
            "calibrations": cal_summary_seq,
            "training_logs": d_train_logs,
        }

        # Next-Action summaries for single-seed mean +/- std and 5-seed ensemble.
        primary_na_probs = seed_na_eu_probs[0]
        ens_na_probs = np.mean(np.stack(seed_na_eu_probs, axis=0), axis=0)
        ens_na_probs = ens_na_probs / np.clip(ens_na_probs.sum(axis=1, keepdims=True), 1e-12, None)

        ens_na_m = compute_multiclass_metrics(
            eu_na_y, ens_na_probs, n_classes=len(NEXT_ACTION_CLASSES)
        )
        primary_na_boot = match_level_bootstrap_multiclass(
            match_ids=eu_na_matches,
            y_true=eu_na_y,
            y_prob=primary_na_probs,
            n_resamples=config.bootstrap_resamples,
            random_seed=config.split_seed,
        )
        ens_na_boot = match_level_bootstrap_multiclass(
            match_ids=eu_na_matches,
            y_true=eu_na_y,
            y_prob=ens_na_probs,
            n_resamples=config.bootstrap_resamples,
            random_seed=config.split_seed,
        )
        ens_na_pm = compute_per_match_multiclass_metrics(
            match_ids=eu_na_matches,
            y_true=eu_na_y,
            y_prob=ens_na_probs,
        )
        ens_na_pm.insert(0, "model", f"{seq_name}_ensemble")
        na_per_match_frames.append(ens_na_pm)

        strat_na_probs[seq_name] = primary_na_probs
        strat_na_probs[f"{seq_name}_ensemble"] = ens_na_probs

        na_models_summary[seq_name] = {
            "seeds": list(config.seeds),
            "seed_mean_std": _mean_std_summary(per_seed_na_metrics, MULTICLASS_METRIC_KEYS),
            "primary_seed_bootstrap_ci": primary_na_boot,
            "ensemble_metrics": {
                "macro_f1": _round_or_none(ens_na_m["macro_f1"]),
                "log_loss": _round_or_none(ens_na_m["log_loss"]),
                "accuracy": _round_or_none(ens_na_m["accuracy"]),
                "per_class_f1": {
                    k: _round_or_none(v) for k, v in ens_na_m["per_class_f1"].items()
                },
            },
            "ensemble_bootstrap_ci": ens_na_boot,
            "ensemble_per_match_summary": _summarize_per_match_dataframe(
                ens_na_pm, MULTICLASS_METRIC_KEYS
            ),
            "training_logs": na_train_logs,
        }
        if verbose:
            print(
                f"  -> [Euro 2024 Transfer] {seq_name} "
                f"({len(config.seeds)} seeds + ensemble + CIs) complete "
                f"| device={torch_dev_label} "
                f"| elapsed={time.perf_counter() - t_seq_model:.1f}s"
            )

    # 3. Document WC 2022 vs Euro 2024 team overlap and compute stratified breakdown.
    t_strat = time.perf_counter()
    team_overlap = compute_team_overlap_analysis(wc_matches_df, euro_matches_df)
    stratified_breakdown = evaluate_stratified_euro2024_breakdown(
        team_overlap=team_overlap,
        euro_matches_df=euro_matches_df,
        danger_meta_df=eu_d_meta,
        danger_model_outputs=strat_danger_outputs,
        na_meta_df=eu_na_meta,
        na_model_probs=strat_na_probs,
        ece_bins=config.ece_bins,
        bootstrap_resamples=config.bootstrap_resamples,
        random_seed=config.split_seed,
        events_by_match=euro_events_by_match,
    )
    if verbose:
        print(
            f"  [Euro 2024 Transfer] Stratified WC22 overlap/non-overlap bootstrap CIs complete "
            f"| elapsed={time.perf_counter() - t_strat:.1f}s"
        )

    # 4. Compute Euro 2024 STP and export 10 curated real Euro 2024 replays with occlusion.
    t_replays = time.perf_counter()
    tf_cal_name = FROZEN_PRIMARY_CALIBRATION["small_causal_transformer"]
    tf_prob_col = f"small_causal_transformer_{tf_cal_name}_prob_seed{config.seeds[0]}"
    stp_df = compute_sequential_threat_progression(
        predictions_df=euro_pred_df,
        prob_col=tf_prob_col,
        events_by_match=euro_events_by_match,
    )
    stp_profiles = aggregate_stp_profiles(
        stp_df=stp_df,
        prob_col=tf_prob_col,
        matches_df=euro_matches_df,
    )
    overlap_set = set(team_overlap["overlapping_teams"])
    for tp in stp_profiles["team_profiles"]:
        tp["in_wc2022"] = tp["team_name"] in overlap_set
    stp_profiles["dataset"] = EURO_2024_SPEC.name
    stp_profiles["trained_on"] = WC_2022_SPEC.name
    stp_profiles["source_model"] = "small_causal_transformer"
    stp_profiles["source_calibration"] = tf_cal_name
    stp_profiles["source_seed"] = int(config.seeds[0])

    # Every Euro 2024 match is evaluated with the single frozen WC 2022 Transformer (key 0).
    match_to_frozen = {int(mid): 0 for mid in euro_match_ids}
    replays = export_curated_replays(
        matches_df=euro_matches_df,
        events_by_match=euro_events_by_match,
        sequence_dataset=euro_danger_seq_ds,
        stp_df=stp_df,
        prob_col=tf_prob_col,
        fold_models={0: retained_transformer["model"]},
        fold_scalers={0: retained_transformer["scaler"]},
        fold_calibrators={0: retained_transformer["calibrators"][tf_cal_name]},
        match_to_fold=match_to_frozen,
        output_path=artifacts_dir / "euro2024_curated_replays.json",
        count=config.curated_replay_count,
        use_amp=config.use_amp,
        device=device,
        priority_matchups=PRIORITY_EURO2024_MATCHUPS,
        max_per_priority_match=1,
        evaluation_regime="external_transfer_euro2024",
    )
    if verbose:
        print(
            f"  [Euro 2024 Transfer] STP profiles + {len(replays)} curated occlusion replays "
            f"complete | device={torch_dev_label} "
            f"| elapsed={time.perf_counter() - t_replays:.1f}s"
        )

    return {
        "training_split_wc2022": {
            "n_total_wc2022_matches": len(wc_match_ids),
            "n_fit_matches": len(wc_fit_ids),
            "n_val_matches": len(wc_val_ids),
            "fit_match_ids": list(wc_fit_ids),
            "val_match_ids": list(wc_val_ids),
        },
        "external_test_dataset": {
            "name": EURO_2024_SPEC.name,
            "competition_id": EURO_2024_SPEC.competition_id,
            "season_id": EURO_2024_SPEC.season_id,
            "n_matches": len(euro_match_ids),
            "zero_tuning_on_test": True,
        },
        "danger_10s": {
            "n_samples": int(len(eu_d_y)),
            "positive_rate": _round_or_none(float(np.mean(eu_d_y))),
            "models": danger_models_summary,
        },
        "next_action": {
            "n_samples": int(len(eu_na_y)),
            "models": na_models_summary,
        },
        "team_overlap": team_overlap,
        "stratified_breakdown": stratified_breakdown,
        "stp_team_profiles": stp_profiles,
        "curated_replays": replays,
        "euro_predictions_df": euro_pred_df,
        "danger_per_match_df": pd.concat(danger_per_match_frames, ignore_index=True),
        "next_action_per_match_df": pd.concat(na_per_match_frames, ignore_index=True),
    }


def _collect_dataset_hashes(
    spec: DatasetSpec,
    raw_data_dir: Path,
    match_ids: list[int],
) -> dict[str, Any]:
    """Compute SHA-256 hashes of cached matches index and event JSON files for a dataset."""
    matches_path = (
        Path(raw_data_dir) / "matches" / str(spec.competition_id) / f"{spec.season_id}.json"
    )
    matches_sha = compute_sha256(matches_path) if matches_path.exists() else None
    event_shas: dict[str, str] = {}
    for mid in sorted(match_ids):
        ev_path = Path(raw_data_dir) / "events" / f"{int(mid)}.json"
        if ev_path.exists():
            event_shas[str(mid)] = compute_sha256(ev_path)
    return {
        "dataset_name": spec.name,
        "competition_id": spec.competition_id,
        "season_id": spec.season_id,
        "matches_file_sha256": matches_sha,
        "match_count": len(event_shas),
        "match_events_sha256": dict(sorted(event_shas.items())),
    }


def build_phase3_manifest(
    *,
    config: Phase3Config,
    wc2022_hashes: dict[str, Any],
    euro2024_hashes: dict[str, Any],
    extra_metadata: dict[str, Any] | None = None,
    repo_dir: Path | None = None,
) -> dict[str, Any]:
    """Build reproducible Phase 3 manifest with all 115 match hashes, GPU, libs, and frozen spec."""
    lib_versions: dict[str, str] = {}
    for pkg in (*TRACKED_LIBRARIES, "torch"):
        try:
            lib_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            lib_versions[pkg] = "not_installed"

    manifest: dict[str, Any] = {
        "phase": "phase3",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "package_version": "0.3.0",
        "git_commit": _safe_git_commit(repo_dir=repo_dir),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "hardware": _safe_hardware_info(),
        "library_versions": lib_versions,
        "split_seed": int(config.split_seed),
        "lto_seed": int(config.lto_seed),
        "seeds": list(config.seeds),
        "frozen_hyperparameters": get_frozen_hyperparameters_spec(config),
        "config": json.loads(config.model_dump_json()),
        "data_hashes": {
            "total_match_files_hashed": int(
                wc2022_hashes["match_count"] + euro2024_hashes["match_count"]
            ),
            "fifa_world_cup_2022": wc2022_hashes,
            "uefa_euro_2024": euro2024_hashes,
        },
    }
    if extra_metadata:
        manifest["metadata"] = extra_metadata
    return manifest


def _fmt_f(val: float | None, digits: int = 4) -> str:
    if val is None or not np.isfinite(val):
        return "n/a"
    return f"{float(val):.{digits}f}"


def _render_phase3_markdown(summary: dict[str, Any], stp_profiles: dict[str, Any]) -> str:
    """Format concise, factual plain-English Markdown tables for Phase 3 results."""
    lto = summary["leave_teams_out_wc2022"]
    eu = summary["external_transfer_euro2024"]
    overlap = eu["team_overlap"]
    strat = eu["stratified_breakdown"]["strata"]

    lines = [
        "# Phase 3 Generalization and External Transfer Summary",
        "",
        "## 1. Multi-Group Leave-Teams-Out on FIFA World Cup 2022 (4 Disjoint Team Groups)",
        "",
        "### Danger-10s (4-Group Mean +/- Std and Match-Level Bootstrap 95% CI)",
        "",
        (
            "| Model | Calibration | PR-AUC (4-Group Mean +/- Std) | PR-AUC 95% CI (Pooled LTO) "
            "| ROC-AUC (Mean +/- Std) | Brier (Mean +/- Std) | ECE (Mean +/- Std) | F1 |"
        ),
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for mname in ALL_MODEL_NAMES:
        for cal_name, cinfo in lto["danger_10s"]["models"][mname]["calibrations"].items():
            gm = cinfo["group_mean_std"]
            ci = cinfo["pooled_bootstrap_ci"]["pr_auc"]
            lines.append(
                f"| {mname} | {cal_name} "
                f"| {_fmt_f(gm['pr_auc']['mean'])} +/- {_fmt_f(gm['pr_auc']['std'])} "
                f"| {_fmt_f(ci['point_estimate'])} [{_fmt_f(ci['ci_95_low'])}, "
                f"{_fmt_f(ci['ci_95_high'])}] "
                f"| {_fmt_f(gm['roc_auc']['mean'])} +/- {_fmt_f(gm['roc_auc']['std'])} "
                f"| {_fmt_f(gm['brier_score']['mean'])} +/- {_fmt_f(gm['brier_score']['std'])} "
                f"| {_fmt_f(gm['ece']['mean'])} +/- {_fmt_f(gm['ece']['std'])} "
                f"| {_fmt_f(gm['f1']['mean'])} |"
            )

    lines.extend(
        [
            "",
            "### Next-Action (4-Group Mean +/- Std and Match-Level Bootstrap 95% CI)",
            "",
            (
                "| Model | Macro-F1 (4-Group Mean +/- Std) | Macro-F1 95% CI (Pooled LTO) "
                "| Log-Loss (Mean +/- Std) | Accuracy (Mean +/- Std) |"
            ),
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for mname in ALL_MODEL_NAMES:
        minfo = lto["next_action"]["models"][mname]
        gm = minfo["group_mean_std"]
        ci = minfo["pooled_bootstrap_ci"]["macro_f1"]
        lines.append(
            f"| {mname} "
            f"| {_fmt_f(gm['macro_f1']['mean'])} +/- {_fmt_f(gm['macro_f1']['std'])} "
            f"| {_fmt_f(ci['point_estimate'])} [{_fmt_f(ci['ci_95_low'])}, "
            f"{_fmt_f(ci['ci_95_high'])}] "
            f"| {_fmt_f(gm['log_loss']['mean'])} +/- {_fmt_f(gm['log_loss']['std'])} "
            f"| {_fmt_f(gm['accuracy']['mean'])} +/- {_fmt_f(gm['accuracy']['std'])} |"
        )

    lines.extend(
        [
            "",
            "## 2. External Cross-Competition Transfer to UEFA Euro 2024 (Zero Tuning on Test)",
            "",
            "### Danger-10s (Match-Level Bootstrap 95% CI on Euro 2024)",
            "",
            (
                "| Model | Calibration | PR-AUC [95% CI] | ROC-AUC [95% CI] "
                "| Brier [95% CI] | ECE (10-bin) | F1 [95% CI] |"
            ),
            "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for mname in TABULAR_MODEL_NAMES:
        for cal_name, cinfo in eu["danger_10s"]["models"][mname]["calibrations"].items():
            ci = cinfo["bootstrap_ci"]
            lines.append(
                f"| {mname} | {cal_name} "
                f"| {_fmt_f(ci['pr_auc']['point_estimate'])} [{_fmt_f(ci['pr_auc']['ci_95_low'])}, "
                f"{_fmt_f(ci['pr_auc']['ci_95_high'])}] "
                f"| {_fmt_f(ci['roc_auc']['point_estimate'])} "
                f"[{_fmt_f(ci['roc_auc']['ci_95_low'])}, {_fmt_f(ci['roc_auc']['ci_95_high'])}] "
                f"| {_fmt_f(ci['brier_score']['point_estimate'])} "
                f"[{_fmt_f(ci['brier_score']['ci_95_low'])}, "
                f"{_fmt_f(ci['brier_score']['ci_95_high'])}] "
                f"| {_fmt_f(ci['ece']['point_estimate'])} "
                f"| {_fmt_f(ci['f1']['point_estimate'])} [{_fmt_f(ci['f1']['ci_95_low'])}, "
                f"{_fmt_f(ci['f1']['ci_95_high'])}] |"
            )
    for mname in SEQUENCE_MODEL_NAMES:
        for cal_name, cinfo in eu["danger_10s"]["models"][mname]["calibrations"].items():
            ms = cinfo["seed_mean_std"]
            ci_ens = cinfo["ensemble_bootstrap_ci"]
            lines.append(
                f"| {mname} (5-seed mean +/- std) | {cal_name} "
                f"| {_fmt_f(ms['pr_auc']['mean'])} +/- {_fmt_f(ms['pr_auc']['std'])} "
                f"| {_fmt_f(ms['roc_auc']['mean'])} +/- {_fmt_f(ms['roc_auc']['std'])} "
                f"| {_fmt_f(ms['brier_score']['mean'])} +/- {_fmt_f(ms['brier_score']['std'])} "
                f"| {_fmt_f(ms['ece']['mean'])} +/- {_fmt_f(ms['ece']['std'])} "
                f"| {_fmt_f(ms['f1']['mean'])} +/- {_fmt_f(ms['f1']['std'])} |"
            )
            lines.append(
                f"| {mname} (5-seed ensemble) | {cal_name} "
                f"| {_fmt_f(ci_ens['pr_auc']['point_estimate'])} "
                f"[{_fmt_f(ci_ens['pr_auc']['ci_95_low'])}, "
                f"{_fmt_f(ci_ens['pr_auc']['ci_95_high'])}] "
                f"| {_fmt_f(ci_ens['roc_auc']['point_estimate'])} "
                f"[{_fmt_f(ci_ens['roc_auc']['ci_95_low'])}, "
                f"{_fmt_f(ci_ens['roc_auc']['ci_95_high'])}] "
                f"| {_fmt_f(ci_ens['brier_score']['point_estimate'])} "
                f"[{_fmt_f(ci_ens['brier_score']['ci_95_low'])}, "
                f"{_fmt_f(ci_ens['brier_score']['ci_95_high'])}] "
                f"| {_fmt_f(ci_ens['ece']['point_estimate'])} "
                f"| {_fmt_f(ci_ens['f1']['point_estimate'])} "
                f"[{_fmt_f(ci_ens['f1']['ci_95_low'])}, {_fmt_f(ci_ens['f1']['ci_95_high'])}] |"
            )

    lines.extend(
        [
            "",
            "### Next-Action (Match-Level Bootstrap 95% CI on Euro 2024)",
            "",
            "| Model | Macro-F1 [95% CI] | Log-Loss [95% CI] | Accuracy [95% CI] |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for mname in TABULAR_MODEL_NAMES:
        ci = eu["next_action"]["models"][mname]["bootstrap_ci"]
        lines.append(
            f"| {mname} "
            f"| {_fmt_f(ci['macro_f1']['point_estimate'])} [{_fmt_f(ci['macro_f1']['ci_95_low'])}, "
            f"{_fmt_f(ci['macro_f1']['ci_95_high'])}] "
            f"| {_fmt_f(ci['log_loss']['point_estimate'])} [{_fmt_f(ci['log_loss']['ci_95_low'])}, "
            f"{_fmt_f(ci['log_loss']['ci_95_high'])}] "
            f"| {_fmt_f(ci['accuracy']['point_estimate'])} [{_fmt_f(ci['accuracy']['ci_95_low'])}, "
            f"{_fmt_f(ci['accuracy']['ci_95_high'])}] |"
        )
    for mname in SEQUENCE_MODEL_NAMES:
        minfo = eu["next_action"]["models"][mname]
        ms = minfo["seed_mean_std"]
        ci_ens = minfo["ensemble_bootstrap_ci"]
        lines.append(
            f"| {mname} (5-seed mean +/- std) "
            f"| {_fmt_f(ms['macro_f1']['mean'])} +/- {_fmt_f(ms['macro_f1']['std'])} "
            f"| {_fmt_f(ms['log_loss']['mean'])} +/- {_fmt_f(ms['log_loss']['std'])} "
            f"| {_fmt_f(ms['accuracy']['mean'])} +/- {_fmt_f(ms['accuracy']['std'])} |"
        )
        lines.append(
            f"| {mname} (5-seed ensemble) "
            f"| {_fmt_f(ci_ens['macro_f1']['point_estimate'])} "
            f"[{_fmt_f(ci_ens['macro_f1']['ci_95_low'])}, "
            f"{_fmt_f(ci_ens['macro_f1']['ci_95_high'])}] "
            f"| {_fmt_f(ci_ens['log_loss']['point_estimate'])} "
            f"[{_fmt_f(ci_ens['log_loss']['ci_95_low'])}, "
            f"{_fmt_f(ci_ens['log_loss']['ci_95_high'])}] "
            f"| {_fmt_f(ci_ens['accuracy']['point_estimate'])} "
            f"[{_fmt_f(ci_ens['accuracy']['ci_95_low'])}, "
            f"{_fmt_f(ci_ens['accuracy']['ci_95_high'])}] |"
        )

    lines.extend(
        [
            "",
            "## 3. Team Overlap and Stratified Euro 2024 Breakdown (Danger-10s)",
            "",
            (
                f"Teams appearing in both WC 2022 and Euro 2024 "
                f"({overlap['overlapping_team_count']}): "
                f"{', '.join(overlap['overlapping_teams'])}."
            ),
            "",
            (
                f"Euro 2024 teams absent from WC 2022 "
                f"({overlap['euro2024_only_team_count']}): "
                f"{', '.join(overlap['euro2024_only_teams'])}."
            ),
            "",
            (
                "| Model | In-WC22 PR-AUC [95% CI] | Absent-WC22 PR-AUC [95% CI] "
                "| In-WC22 ECE | Absent-WC22 ECE |"
            ),
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    in_d = strat["in_wc2022"]["danger_10s"]["models"]
    ab_d = strat["absent_from_wc2022"]["danger_10s"]["models"]
    for mkey in in_d:
        ci_in = in_d[mkey].get("bootstrap_ci", {})
        ci_ab = ab_d[mkey].get("bootstrap_ci", {})
        if not ci_in or not ci_ab:
            continue
        lines.append(
            f"| {mkey} "
            f"| {_fmt_f(ci_in['pr_auc']['point_estimate'])} "
            f"[{_fmt_f(ci_in['pr_auc']['ci_95_low'])}, {_fmt_f(ci_in['pr_auc']['ci_95_high'])}] "
            f"| {_fmt_f(ci_ab['pr_auc']['point_estimate'])} "
            f"[{_fmt_f(ci_ab['pr_auc']['ci_95_low'])}, {_fmt_f(ci_ab['pr_auc']['ci_95_high'])}] "
            f"| {_fmt_f(ci_in['ece']['point_estimate'])} "
            f"| {_fmt_f(ci_ab['ece']['point_estimate'])} |"
        )

    lines.extend(
        [
            "",
            "## 4. Euro 2024 Sequential Threat Progression (STP) by Action Type",
            "",
            "| Action Type | Count | Mean STP | Median STP | Positive Rate | Mean Danger Prob |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for cat, stats in stp_profiles["by_action_type"].items():
        lines.append(
            f"| {cat} | {stats['count']} | {stats['mean_stp']:+.6f} "
            f"| {stats['median_stp']:+.6f} | {stats['positive_stp_rate']:.4f} "
            f"| {stats['mean_danger_prob']:.4f} |"
        )

    return "\n".join(lines) + "\n"


def run_phase3_pipeline(
    config: Phase3Config,
    *,
    download: bool = False,
    max_wc_matches: int | None = None,
    max_euro_matches: int | None = None,
    device: str | None = None,
    verbose: bool = True,
    wc_matches_df_override: pd.DataFrame | None = None,
    wc_events_by_match_override: dict[int, pd.DataFrame] | None = None,
    euro_matches_df_override: pd.DataFrame | None = None,
    euro_events_by_match_override: dict[int, pd.DataFrame] | None = None,
    lto_team_groups_override: dict[str, tuple[str, ...]] | None = None,
) -> dict[str, Any]:
    """Execute full Phase 3 pipeline (4-group LTO + Euro 2024 external transfer) and export."""
    t_pipeline_start = time.perf_counter()
    artifacts_dir = Path(config.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    torch_dev_label, xgb_dev_label = _active_device_summary(device)

    if verbose:
        print(
            f"Phase 3 runtime | PyTorch device={torch_dev_label} | "
            f"XGBoost device={xgb_dev_label} | "
            f"bootstrap_workers={os.cpu_count() or 1} | "
            f"sequence_batch_size={config.batch_size}"
        )

    if download and wc_events_by_match_override is None and euro_events_by_match_override is None:
        t_dl = time.perf_counter()
        if verbose:
            print("Downloading FIFA World Cup 2022 (64 matches) and UEFA Euro 2024 (51 matches)...")
        download_statsbomb_dataset(
            spec=WC_2022_SPEC,
            raw_data_dir=config.raw_data_dir,
            base_url=config.statsbomb_base_url,
            timeout=config.request_timeout_seconds,
        )
        download_statsbomb_dataset(
            spec=EURO_2024_SPEC,
            raw_data_dir=config.raw_data_dir,
            base_url=config.statsbomb_base_url,
            timeout=config.request_timeout_seconds,
        )
        if verbose:
            print(f"  -> Download complete | elapsed={time.perf_counter() - t_dl:.1f}s")

    t_step = time.perf_counter()
    if verbose:
        print("1/6 Loading FIFA World Cup 2022 matches and building causal k=8 datasets...")
    if wc_matches_df_override is not None and wc_events_by_match_override is not None:
        wc_matches_df = wc_matches_df_override.copy()
        wc_events_by_match = wc_events_by_match_override
    else:
        wc_matches_df, wc_events_by_match = load_phase1_matches_and_events(
            raw_data_dir=config.raw_data_dir,
            max_matches=max_wc_matches,
        )

    wc_labeled = label_dataset(
        events_by_match=wc_events_by_match,
        horizon_seconds=config.danger_horizon_seconds,
    )
    wc_danger_bundle = build_causal_feature_bundle(
        events_by_match=wc_events_by_match,
        labels_df=wc_labeled["danger_df"],
        window_size=config.window_size,
    )
    wc_na_bundle = build_causal_feature_bundle(
        events_by_match=wc_events_by_match,
        labels_df=wc_labeled["next_action_df"],
        window_size=config.window_size,
    )
    wc_danger_seq_ds = build_sequence_dataset(
        events_by_match=wc_events_by_match,
        labels_df=wc_labeled["danger_df"],
        task="danger_10s",
        window_size=config.window_size,
        feature_bundle=wc_danger_bundle,
    )
    wc_na_seq_ds = build_sequence_dataset(
        events_by_match=wc_events_by_match,
        labels_df=wc_labeled["next_action_df"],
        task="next_action",
        window_size=config.window_size,
        feature_bundle=wc_na_bundle,
    )
    if verbose:
        print(
            f"  -> Step 1/6 complete | device={torch_dev_label} "
            f"| elapsed={time.perf_counter() - t_step:.1f}s"
        )

    t_step = time.perf_counter()
    if verbose:
        print(
            f"2/6 Running 4-group Leave-Teams-Out evaluation across all 5 frozen models "
            f"(device={torch_dev_label}, xgb={xgb_dev_label})..."
        )
    lto_results = run_multi_group_lto_evaluation(
        matches_df=wc_matches_df,
        events_by_match=wc_events_by_match,
        danger_bundle=wc_danger_bundle,
        danger_seq_ds=wc_danger_seq_ds,
        na_bundle=wc_na_bundle,
        na_seq_ds=wc_na_seq_ds,
        config=config,
        team_groups=lto_team_groups_override,
        device=device,
        verbose=verbose,
    )
    if verbose:
        print(
            f"  -> Step 2/6 complete | device={torch_dev_label} "
            f"| elapsed={time.perf_counter() - t_step:.1f}s"
        )

    t_step = time.perf_counter()
    if verbose:
        print("3/6 Running pre-training audit and labeling check on UEFA Euro 2024...")
    euro_audit_bundle = audit_euro2024_dataset(
        raw_data_dir=config.raw_data_dir,
        danger_horizon_seconds=config.danger_horizon_seconds,
        output_path=artifacts_dir / "euro2024_audit.json",
        max_matches=max_euro_matches,
        matches_df_override=euro_matches_df_override,
        events_by_match_override=euro_events_by_match_override,
    )
    euro_audit = euro_audit_bundle["audit"]
    euro_matches_df = euro_audit_bundle["matches_df"]
    euro_events_by_match = euro_audit_bundle["events_by_match"]
    euro_labeled = euro_audit_bundle["labeled"]
    if verbose:
        print(
            f"  -> Step 3/6 complete | device={torch_dev_label} "
            f"| elapsed={time.perf_counter() - t_step:.1f}s"
        )

    t_step = time.perf_counter()
    if verbose:
        print("4/6 Building causal k=8 feature bundles and sequence tensors for UEFA Euro 2024...")
    euro_danger_bundle = build_causal_feature_bundle(
        events_by_match=euro_events_by_match,
        labels_df=euro_labeled["danger_df"],
        window_size=config.window_size,
    )
    euro_na_bundle = build_causal_feature_bundle(
        events_by_match=euro_events_by_match,
        labels_df=euro_labeled["next_action_df"],
        window_size=config.window_size,
    )
    euro_danger_seq_ds = build_sequence_dataset(
        events_by_match=euro_events_by_match,
        labels_df=euro_labeled["danger_df"],
        task="danger_10s",
        window_size=config.window_size,
        feature_bundle=euro_danger_bundle,
    )
    euro_na_seq_ds = build_sequence_dataset(
        events_by_match=euro_events_by_match,
        labels_df=euro_labeled["next_action_df"],
        task="next_action",
        window_size=config.window_size,
        feature_bundle=euro_na_bundle,
    )
    if verbose:
        print(
            f"  -> Step 4/6 complete | device={torch_dev_label} "
            f"| elapsed={time.perf_counter() - t_step:.1f}s"
        )

    t_step = time.perf_counter()
    if verbose:
        print(
            f"5/6 Training frozen models on WC 2022 and evaluating on UEFA Euro 2024 "
            f"(zero tuning, 5 seeds + 5-seed ensemble, STP, 10 curated replays | "
            f"device={torch_dev_label}, xgb={xgb_dev_label})..."
        )
    euro_transfer = run_euro2024_external_transfer(
        wc_matches_df=wc_matches_df,
        wc_danger_bundle=wc_danger_bundle,
        wc_danger_seq_ds=wc_danger_seq_ds,
        wc_na_bundle=wc_na_bundle,
        wc_na_seq_ds=wc_na_seq_ds,
        euro_matches_df=euro_matches_df,
        euro_events_by_match=euro_events_by_match,
        euro_danger_bundle=euro_danger_bundle,
        euro_danger_seq_ds=euro_danger_seq_ds,
        euro_na_bundle=euro_na_bundle,
        euro_na_seq_ds=euro_na_seq_ds,
        config=config,
        artifacts_dir=artifacts_dir,
        device=device,
        verbose=verbose,
    )
    if verbose:
        print(
            f"  -> Step 5/6 complete | device={torch_dev_label} "
            f"| elapsed={time.perf_counter() - t_step:.1f}s"
        )

    t_step = time.perf_counter()
    if verbose:
        print("6/6 Exporting Phase 3 JSON summaries, STP profiles, and SHA-256 manifest...")

    phase3_summary = {
        "phase": "phase3",
        "zero_tuning_on_held_out_data": True,
        "leave_teams_out_wc2022": lto_results,
        "external_transfer_euro2024": {
            "training_split_wc2022": euro_transfer["training_split_wc2022"],
            "external_test_dataset": euro_transfer["external_test_dataset"],
            "danger_10s": euro_transfer["danger_10s"],
            "next_action": euro_transfer["next_action"],
            "team_overlap": euro_transfer["team_overlap"],
            "stratified_breakdown": euro_transfer["stratified_breakdown"],
            "stp_overall_summary": {
                "overall": euro_transfer["stp_team_profiles"]["overall"],
                "by_action_type": euro_transfer["stp_team_profiles"]["by_action_type"],
            },
            "curated_replays_count": int(len(euro_transfer["curated_replays"])),
        },
        "euro2024_audit_overview": {
            "match_count": euro_audit["match_count"],
            "total_events": euro_audit["total_events"],
            "total_chronological_order_violations": euro_audit[
                "total_chronological_order_violations"
            ],
            "total_out_of_bounds_coordinates": euro_audit["total_out_of_bounds_coordinates"],
            "matches_with_aligned_orientation": euro_audit["matches_with_aligned_orientation"],
            "danger_distribution": euro_audit["labeling"]["danger_distribution"],
            "next_action_distribution": euro_audit["labeling"]["next_action_distribution"],
        },
    }

    wc_hashes = _collect_dataset_hashes(
        WC_2022_SPEC,
        raw_data_dir=config.raw_data_dir,
        match_ids=[int(m) for m in wc_matches_df["match_id"].tolist()],
    )
    euro_hashes = _collect_dataset_hashes(
        EURO_2024_SPEC,
        raw_data_dir=config.raw_data_dir,
        match_ids=[int(m) for m in euro_matches_df["match_id"].tolist()],
    )
    manifest = build_phase3_manifest(
        config=config,
        wc2022_hashes=wc_hashes,
        euro2024_hashes=euro_hashes,
        extra_metadata={
            "wc2022_matches_used": int(len(wc_matches_df)),
            "euro2024_matches_used": int(len(euro_matches_df)),
            "wc2022_danger_samples": int(len(wc_danger_seq_ds)),
            "euro2024_danger_samples": int(len(euro_danger_seq_ds)),
            "wc2022_next_action_samples": int(len(wc_na_seq_ds)),
            "euro2024_next_action_samples": int(len(euro_na_seq_ds)),
            "overlapping_team_count": euro_transfer["team_overlap"]["overlapping_team_count"],
            "euro2024_only_team_count": euro_transfer["team_overlap"]["euro2024_only_team_count"],
            "euro2024_curated_replays_count": int(len(euro_transfer["curated_replays"])),
        },
        repo_dir=Path.cwd(),
    )

    write_json(phase3_summary, artifacts_dir / "phase3_summary.json")
    write_json(
        euro_transfer["stp_team_profiles"],
        artifacts_dir / "euro2024_stp_team_profiles.json",
    )
    write_json(manifest, artifacts_dir / "phase3_manifest.json")

    summary_md = _render_phase3_markdown(phase3_summary, euro_transfer["stp_team_profiles"])
    (artifacts_dir / "phase3_summary.md").write_text(summary_md, encoding="utf-8")

    # Save per-match metrics and prediction caches as gitignored parquet files.
    euro_transfer["euro_predictions_df"].to_parquet(
        artifacts_dir / "euro2024_danger_10s_predictions.parquet", index=False
    )
    euro_transfer["danger_per_match_df"].to_parquet(
        artifacts_dir / "euro2024_danger_10s_match_metrics.parquet", index=False
    )
    euro_transfer["next_action_per_match_df"].to_parquet(
        artifacts_dir / "euro2024_next_action_match_metrics.parquet", index=False
    )

    if verbose:
        total_sec = time.perf_counter() - t_pipeline_start
        print(
            f"  -> Step 6/6 complete | device={torch_dev_label} "
            f"| elapsed={time.perf_counter() - t_step:.1f}s"
        )
        print(
            f"Phase 3 complete | device={torch_dev_label} | total_elapsed={total_sec:.1f}s "
            f"({total_sec / 60.0:.2f} min) | artifacts={artifacts_dir.resolve()}"
        )

    return {
        "phase3_summary": phase3_summary,
        "euro2024_audit": euro_audit,
        "euro2024_stp_team_profiles": euro_transfer["stp_team_profiles"],
        "euro2024_curated_replays": euro_transfer["curated_replays"],
        "phase3_manifest": manifest,
        "summary_markdown": summary_md,
    }
