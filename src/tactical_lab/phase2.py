"""Phase 2 benchmark: 5-fold x 5-seed sequence models, ablations, occlusion, and STP."""

from __future__ import annotations

import importlib.metadata
import json
import platform
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from tactical_lab.config import WC_2022_SPEC, Phase2Config
from tactical_lab.data import (
    compute_sha256,
    download_statsbomb_dataset,
    load_phase1_matches_and_events,
)
from tactical_lab.evaluate import (
    TRACKED_LIBRARIES,
    _safe_git_commit,
    compute_binary_metrics,
    compute_ece_and_reliability,
    compute_multiclass_metrics,
    match_level_bootstrap_binary,
    match_level_bootstrap_multiclass,
    select_best_f1_threshold,
    write_json,
)
from tactical_lab.explain import (
    OcclusionBatchResult,
    aggregate_stp_profiles,
    compute_sequential_threat_progression,
    compute_transformer_occlusion,
    export_curated_replays,
    summarize_occlusion_results,
)
from tactical_lab.features import CausalFeatureBundle, build_causal_feature_bundle
from tactical_lab.labeling import NEXT_ACTION_CLASSES, label_dataset
from tactical_lab.models_sequence import (
    build_sequence_model,
    get_runtime_hardware_info,
    predict_sequence_model,
    train_sequence_model,
)
from tactical_lab.models_tabular import BinaryCalibrator, _build_binary_estimator
from tactical_lab.sequence_data import (
    ABLATION_NAMES,
    CausalSequenceScaler,
    SequenceDatasetBundle,
    apply_sequence_ablation,
    build_sequence_dataset,
    filter_tabular_ablation_columns,
)
from tactical_lab.splits import GroupFoldSplit, generate_group_kfold_splits

SEQUENCE_MODEL_NAMES: tuple[Literal["temporal_cnn_1d", "small_causal_transformer"], ...] = (
    "temporal_cnn_1d",
    "small_causal_transformer",
)


def _mean_std_summary(metric_rows: list[dict[str, float]], keys: tuple[str, ...]) -> dict[str, Any]:
    """Summarize mean and sample standard deviation across deterministic seeds."""
    out: dict[str, Any] = {}
    for k in keys:
        vals = np.asarray([float(r[k]) for r in metric_rows if np.isfinite(r[k])], dtype=np.float64)
        if len(vals) == 0:
            out[k] = {"mean": None, "std": None, "values": []}
        else:
            out[k] = {
                "mean": round(float(np.mean(vals)), 6),
                "std": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
                "values": [round(float(v), 6) for v in vals.tolist()],
            }
    return out


def _analyze_calibration_methods(
    val_metrics_by_cal: dict[str, list[dict[str, float]]],
    oof_seed_summary_by_cal: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Compare raw vs Platt vs Isotonic strictly on internal validation and OOF results.

    Explicitly reports when raw or Platt outperforms Isotonic on PR-AUC and ECE.
    """
    val_means: dict[str, dict[str, float]] = {}
    for cal_name, rows in val_metrics_by_cal.items():
        val_means[cal_name] = {
            "pr_auc": round(float(np.mean([r["pr_auc"] for r in rows])), 6),
            "brier_score": round(float(np.mean([r["brier_score"] for r in rows])), 6),
            "ece": round(float(np.mean([r["ece"] for r in rows])), 6),
            "log_loss": round(float(np.mean([r["log_loss"] for r in rows])), 6),
        }

    # Select calibration strictly from internal validation metrics: prefer highest validation
    # PR-AUC among methods with competitive calibration (raw/platt tie-broken by lower val ECE).
    available = list(val_means.keys())
    best_val_pr = max(val_means[c]["pr_auc"] for c in available)
    near_best_pr = [c for c in available if val_means[c]["pr_auc"] >= best_val_pr - 0.001]
    selected_cal = min(
        near_best_pr, key=lambda c: (val_means[c]["ece"], val_means[c]["brier_score"])
    )

    best_oof_pr_cal = max(
        available,
        key=lambda c: float(oof_seed_summary_by_cal[c]["pr_auc"]["mean"] or -1.0),
    )
    best_oof_ece_cal = min(
        available,
        key=lambda c: float(oof_seed_summary_by_cal[c]["ece"]["mean"] or 1e9),
    )

    notes: list[str] = []
    raw_or_platt_beats_iso_pr = False
    raw_or_platt_beats_iso_ece = False

    if "isotonic" in available:
        iso_val_pr = val_means["isotonic"]["pr_auc"]
        iso_val_ece = val_means["isotonic"]["ece"]
        iso_oof_pr = float(oof_seed_summary_by_cal["isotonic"]["pr_auc"]["mean"] or 0.0)
        iso_oof_ece = float(oof_seed_summary_by_cal["isotonic"]["ece"]["mean"] or 0.0)

        rp_methods = [m for m in ("raw", "platt") if m in available]
        if rp_methods:
            best_rp_pr_m = max(
                rp_methods,
                key=lambda m: float(oof_seed_summary_by_cal[m]["pr_auc"]["mean"] or 0.0),
            )
            best_rp_ece_m = min(
                rp_methods,
                key=lambda m: float(oof_seed_summary_by_cal[m]["ece"]["mean"] or 1e9),
            )
            best_rp_oof_pr = float(oof_seed_summary_by_cal[best_rp_pr_m]["pr_auc"]["mean"] or 0.0)
            best_rp_oof_ece = float(oof_seed_summary_by_cal[best_rp_ece_m]["ece"]["mean"] or 0.0)

            raw_or_platt_beats_iso_pr = best_rp_oof_pr > iso_oof_pr
            raw_or_platt_beats_iso_ece = best_rp_oof_ece < iso_oof_ece

            if raw_or_platt_beats_iso_pr and raw_or_platt_beats_iso_ece:
                notes.append(
                    f"{best_rp_pr_m}/{best_rp_ece_m} outperforms isotonic on both OOF PR-AUC "
                    f"({best_rp_oof_pr:.4f} vs {iso_oof_pr:.4f}) and OOF ECE "
                    f"({best_rp_oof_ece:.4f} vs {iso_oof_ece:.4f}); piecewise-constant isotonic "
                    "steps introduce ranking ties and can overfit validation folds."
                )
            elif raw_or_platt_beats_iso_pr:
                notes.append(
                    f"{best_rp_pr_m} outperforms isotonic on OOF PR-AUC "
                    f"({best_rp_oof_pr:.4f} vs {iso_oof_pr:.4f}) while isotonic achieved "
                    f"OOF ECE {iso_oof_ece:.4f} vs {best_rp_ece_m} {best_rp_oof_ece:.4f}."
                )
            elif raw_or_platt_beats_iso_ece:
                notes.append(
                    f"{best_rp_ece_m} outperforms isotonic on OOF ECE "
                    f"({best_rp_oof_ece:.4f} vs {iso_oof_ece:.4f}) while isotonic achieved "
                    f"OOF PR-AUC {iso_oof_pr:.4f} vs {best_rp_pr_m} {best_rp_oof_pr:.4f}."
                )
            else:
                notes.append(
                    f"Isotonic matched or exceeded raw/platt on OOF PR-AUC ({iso_oof_pr:.4f}) "
                    f"and OOF ECE ({iso_oof_ece:.4f}); internal val PR-AUC={iso_val_pr:.4f}, "
                    f"ECE={iso_val_ece:.4f}."
                )

    return {
        "selected_calibration": selected_cal,
        "selection_criterion": (
            "Internal validation PR-AUC within 0.001 of best, tie-broken by lowest internal "
            "validation ECE and Brier score."
        ),
        "internal_validation_means": val_means,
        "best_oof_method_by_pr_auc": best_oof_pr_cal,
        "best_oof_method_by_ece": best_oof_ece_cal,
        "raw_or_platt_outperforms_isotonic_pr_auc": raw_or_platt_beats_iso_pr,
        "raw_or_platt_outperforms_isotonic_ece": raw_or_platt_beats_iso_ece,
        "comparison_note": " ".join(notes),
    }


def _run_single_seed_danger_cv(
    model_name: Literal["temporal_cnn_1d", "small_causal_transformer"],
    dataset: SequenceDatasetBundle,
    splits: list[GroupFoldSplit],
    config: Phase2Config,
    seed: int,
    *,
    keep_fold_artifacts: bool = False,
    device: str | None = None,
) -> dict[str, Any]:
    """Run one deterministic seed across all 5 match-grouped folds for Danger-10s."""
    n_samples = len(dataset)
    y_all = dataset.targets
    match_arr = dataset.match_ids

    oof_probs: dict[str, np.ndarray] = {
        cal: np.full(n_samples, np.nan, dtype=np.float64) for cal in config.calibration_methods
    }
    oof_preds: dict[str, np.ndarray] = {
        cal: np.zeros(n_samples, dtype=np.int64) for cal in config.calibration_methods
    }
    oof_thrs: dict[str, np.ndarray] = {
        cal: np.full(n_samples, 0.5, dtype=np.float64) for cal in config.calibration_methods
    }
    val_metrics_by_cal: dict[str, list[dict[str, float]]] = {
        cal: [] for cal in config.calibration_methods
    }
    fold_train_logs: list[dict[str, Any]] = []

    fold_models: dict[int, Any] = {}
    fold_scalers: dict[int, CausalSequenceScaler] = {}
    fold_calibrators: dict[int, dict[str, BinaryCalibrator]] = {}

    for split in splits:
        fit_mask = np.isin(match_arr, split.fit_match_ids)
        val_mask = np.isin(match_arr, split.val_match_ids)
        test_mask = np.isin(match_arr, split.test_match_ids)

        assert not np.any(fit_mask & val_mask)
        assert not np.any((fit_mask | val_mask) & test_mask)

        # Fit continuous standardization strictly on fit_match_ids only.
        scaler = CausalSequenceScaler()
        x_cont_fit = scaler.fit_transform(
            dataset.continuous[fit_mask],
            dataset.mask[fit_mask],
            match_ids=match_arr[fit_mask],
        )
        scaler.assert_disjoint_from(split.val_match_ids)
        scaler.assert_disjoint_from(split.test_match_ids)

        x_cont_val = scaler.transform(dataset.continuous[val_mask], dataset.mask[val_mask])
        x_cont_test = scaler.transform(dataset.continuous[test_mask], dataset.mask[test_mask])

        run_seed = seed * 100 + split.fold
        model = build_sequence_model(
            model_name=model_name,
            continuous_dim=dataset.continuous.shape[2],
            out_dim=1,
            categorical_vocab_sizes=dataset.categorical_vocab_sizes,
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
            x_cat_fit=dataset.categorical[fit_mask],
            mask_fit=dataset.mask[fit_mask],
            y_fit=y_all[fit_mask],
            x_cont_val=x_cont_val,
            x_cat_val=dataset.categorical[val_mask],
            mask_val=dataset.mask[val_mask],
            y_val=y_all[val_mask],
            task="danger_10s",
            seed=run_seed,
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
            x_cat=dataset.categorical[val_mask],
            mask=dataset.mask[val_mask],
            task="danger_10s",
            batch_size=max(config.batch_size, 1024),
            use_amp=config.use_amp,
            device=device,
        )
        raw_test = predict_sequence_model(
            train_res.model,
            x_cont=x_cont_test,
            x_cat=dataset.categorical[test_mask],
            mask=dataset.mask[test_mask],
            task="danger_10s",
            batch_size=max(config.batch_size, 1024),
            use_amp=config.use_amp,
            device=device,
        )
        assert isinstance(raw_val, np.ndarray) and isinstance(raw_test, np.ndarray)

        y_val = y_all[val_mask]
        fold_cals: dict[str, BinaryCalibrator] = {}
        for cal_name in config.calibration_methods:
            calibrator = BinaryCalibrator(cal_name).fit(raw_val, y_val)
            cal_val = calibrator.transform(raw_val)
            cal_test = calibrator.transform(raw_test)

            val_thr, _ = select_best_f1_threshold(y_val, cal_val)
            val_m = compute_binary_metrics(
                y_val, cal_val, threshold=val_thr, ece_bins=config.ece_bins
            )
            val_metrics_by_cal[cal_name].append(val_m)

            oof_probs[cal_name][test_mask] = cal_test
            oof_preds[cal_name][test_mask] = (cal_test >= val_thr).astype(np.int64)
            oof_thrs[cal_name][test_mask] = val_thr
            if keep_fold_artifacts:
                fold_cals[cal_name] = calibrator

        fold_train_logs.append(
            {
                "fold": split.fold,
                "best_epoch": train_res.best_epoch,
                "epochs_ran": train_res.epochs_ran,
                "best_val_loss": round(train_res.best_val_loss, 6),
            }
        )

        if keep_fold_artifacts:
            fold_models[split.fold] = train_res.model
            fold_scalers[split.fold] = scaler
            fold_calibrators[split.fold] = fold_cals

    # Pooled OOF metrics for this seed across all 5 folds.
    oof_metrics_by_cal: dict[str, dict[str, float]] = {}
    for cal_name in config.calibration_methods:
        probs = oof_probs[cal_name]
        preds = oof_preds[cal_name]
        m = compute_binary_metrics(y_all, probs, threshold=0.5, ece_bins=config.ece_bins)
        # Replace fixed-0.5 F1 with validation-selected fold thresholds F1.
        from sklearn.metrics import f1_score

        m["f1"] = float(f1_score(y_all, preds, zero_division=0))
        oof_metrics_by_cal[cal_name] = m

    return {
        "seed": seed,
        "oof_probs": oof_probs,
        "oof_preds": oof_preds,
        "oof_thrs": oof_thrs,
        "oof_metrics_by_cal": oof_metrics_by_cal,
        "val_metrics_by_cal": val_metrics_by_cal,
        "fold_train_logs": fold_train_logs,
        "fold_models": fold_models,
        "fold_scalers": fold_scalers,
        "fold_calibrators": fold_calibrators,
    }


def run_danger_10s_sequence_benchmark(
    dataset: SequenceDatasetBundle,
    splits: list[GroupFoldSplit],
    config: Phase2Config,
    *,
    device: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run 5-fold x 5-seed Danger-10s benchmark for TemporalCNN1D and SmallCausalTransformer."""
    y_all = dataset.targets
    match_arr = dataset.match_ids
    binary_keys = ("pr_auc", "roc_auc", "brier_score", "ece", "f1")

    models_summary: dict[str, Any] = {}
    calibration_curves: dict[str, dict[str, list[dict[str, Any]]]] = {}
    oof_df = dataset.meta_df[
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
    oof_df["fold"] = -1
    for split in splits:
        oof_df.loc[np.isin(match_arr, split.test_match_ids), "fold"] = split.fold

    retained_artifacts: dict[str, dict[str, Any]] = {}

    for model_name in SEQUENCE_MODEL_NAMES:
        per_seed_metrics: dict[str, list[dict[str, float]]] = {
            cal: [] for cal in config.calibration_methods
        }
        val_metrics_accum: dict[str, list[dict[str, float]]] = {
            cal: [] for cal in config.calibration_methods
        }
        seed_probs_accum: dict[str, list[np.ndarray]] = {
            cal: [] for cal in config.calibration_methods
        }
        seed_preds_primary: dict[str, np.ndarray] = {}
        seed_probs_primary: dict[str, np.ndarray] = {}
        seed_thrs_accum: dict[str, list[np.ndarray]] = {
            cal: [] for cal in config.calibration_methods
        }
        seed_logs: list[dict[str, Any]] = []

        for seed_idx, seed in enumerate(config.seeds):
            if verbose:
                print(
                    f"  [Danger-10s] {model_name} | seed {seed} "
                    f"({seed_idx + 1}/{len(config.seeds)})..."
                )
            keep = seed_idx == 0
            res = _run_single_seed_danger_cv(
                model_name=model_name,
                dataset=dataset,
                splits=splits,
                config=config,
                seed=seed,
                keep_fold_artifacts=keep,
                device=device,
            )
            seed_logs.append({"seed": seed, "folds": res["fold_train_logs"]})
            for cal_name in config.calibration_methods:
                per_seed_metrics[cal_name].append(res["oof_metrics_by_cal"][cal_name])
                val_metrics_accum[cal_name].extend(res["val_metrics_by_cal"][cal_name])
                seed_probs_accum[cal_name].append(res["oof_probs"][cal_name])
                seed_thrs_accum[cal_name].append(res["oof_thrs"][cal_name])
                if keep:
                    seed_probs_primary[cal_name] = res["oof_probs"][cal_name]
                    seed_preds_primary[cal_name] = res["oof_preds"][cal_name]

            if keep:
                retained_artifacts[model_name] = {
                    "seed": seed,
                    "fold_models": res["fold_models"],
                    "fold_scalers": res["fold_scalers"],
                    "fold_calibrators": res["fold_calibrators"],
                }

        seed_mean_std: dict[str, Any] = {}
        primary_bootstrap_ci: dict[str, Any] = {}
        ensemble_bootstrap_ci: dict[str, Any] = {}
        calibration_curves[model_name] = {}

        for cal_name in config.calibration_methods:
            seed_mean_std[cal_name] = _mean_std_summary(per_seed_metrics[cal_name], binary_keys)

            # Bootstrap 95% CI on primary seed (seed 42) OOF predictions.
            primary_bootstrap_ci[cal_name] = match_level_bootstrap_binary(
                match_ids=match_arr,
                y_true=y_all,
                y_prob=seed_probs_primary[cal_name],
                y_pred_binary=seed_preds_primary[cal_name],
                n_resamples=config.bootstrap_resamples,
                ece_bins=config.ece_bins,
                random_seed=config.split_seed,
            )

            # Bootstrap 95% CI on 5-seed mean OOF probabilities.
            ens_probs = np.mean(np.vstack(seed_probs_accum[cal_name]), axis=0)
            ens_thrs = np.mean(np.vstack(seed_thrs_accum[cal_name]), axis=0)
            ens_preds = (ens_probs >= ens_thrs).astype(np.int64)
            ensemble_bootstrap_ci[cal_name] = match_level_bootstrap_binary(
                match_ids=match_arr,
                y_true=y_all,
                y_prob=ens_probs,
                y_pred_binary=ens_preds,
                n_resamples=config.bootstrap_resamples,
                ece_bins=config.ece_bins,
                random_seed=config.split_seed,
            )

            _, rel_bins = compute_ece_and_reliability(y_all, ens_probs, n_bins=config.ece_bins)
            calibration_curves[model_name][cal_name] = rel_bins

            oof_df[f"{model_name}_{cal_name}_prob_seed{config.seeds[0]}"] = seed_probs_primary[
                cal_name
            ]
            oof_df[f"{model_name}_{cal_name}_prob_mean"] = ens_probs

        cal_analysis = _analyze_calibration_methods(
            val_metrics_by_cal=val_metrics_accum,
            oof_seed_summary_by_cal=seed_mean_std,
        )

        models_summary[model_name] = {
            "seeds": list(config.seeds),
            "seed_mean_std": seed_mean_std,
            "primary_seed_bootstrap_ci": primary_bootstrap_ci,
            "seed_ensemble_bootstrap_ci": ensemble_bootstrap_ci,
            "calibration_analysis": cal_analysis,
            "training_logs": seed_logs,
        }

    # Select best sequence model strictly by mean Danger-10s PR-AUC under its selected calibration.
    def _model_primary_pr_auc(mname: str) -> float:
        sel_cal = models_summary[mname]["calibration_analysis"]["selected_calibration"]
        return float(models_summary[mname]["seed_mean_std"][sel_cal]["pr_auc"]["mean"] or 0.0)

    best_seq_model: Literal["temporal_cnn_1d", "small_causal_transformer"] = max(
        SEQUENCE_MODEL_NAMES,
        key=_model_primary_pr_auc,
    )

    return {
        "models": models_summary,
        "best_sequence_model": best_seq_model,
        "calibration_curves": calibration_curves,
        "oof_predictions": oof_df,
        "retained_primary_seed_artifacts": retained_artifacts,
    }


def _run_single_seed_next_action_cv(
    model_name: Literal["temporal_cnn_1d", "small_causal_transformer"],
    dataset: SequenceDatasetBundle,
    splits: list[GroupFoldSplit],
    config: Phase2Config,
    seed: int,
    *,
    device: str | None = None,
) -> dict[str, Any]:
    """Run one deterministic seed across all 5 match-grouped folds for 4-class Next-Action."""
    n_samples = len(dataset)
    n_classes = len(NEXT_ACTION_CLASSES)
    y_all = dataset.targets
    match_arr = dataset.match_ids

    oof_probs = np.full((n_samples, n_classes), np.nan, dtype=np.float64)
    fold_logs: list[dict[str, Any]] = []

    for split in splits:
        fit_mask = np.isin(match_arr, split.fit_match_ids)
        val_mask = np.isin(match_arr, split.val_match_ids)
        test_mask = np.isin(match_arr, split.test_match_ids)

        assert not np.any(fit_mask & val_mask)
        assert not np.any((fit_mask | val_mask) & test_mask)

        scaler = CausalSequenceScaler()
        x_cont_fit = scaler.fit_transform(
            dataset.continuous[fit_mask],
            dataset.mask[fit_mask],
            match_ids=match_arr[fit_mask],
        )
        scaler.assert_disjoint_from(split.val_match_ids)
        scaler.assert_disjoint_from(split.test_match_ids)

        x_cont_val = scaler.transform(dataset.continuous[val_mask], dataset.mask[val_mask])
        x_cont_test = scaler.transform(dataset.continuous[test_mask], dataset.mask[test_mask])

        run_seed = seed * 100 + split.fold
        model = build_sequence_model(
            model_name=model_name,
            continuous_dim=dataset.continuous.shape[2],
            out_dim=n_classes,
            categorical_vocab_sizes=dataset.categorical_vocab_sizes,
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
            x_cat_fit=dataset.categorical[fit_mask],
            mask_fit=dataset.mask[fit_mask],
            y_fit=y_all[fit_mask],
            x_cont_val=x_cont_val,
            x_cat_val=dataset.categorical[val_mask],
            mask_val=dataset.mask[val_mask],
            y_val=y_all[val_mask],
            task="next_action",
            seed=run_seed,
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
            x_cat=dataset.categorical[test_mask],
            mask=dataset.mask[test_mask],
            task="next_action",
            batch_size=max(config.batch_size, 1024),
            use_amp=config.use_amp,
            device=device,
        )
        assert isinstance(probs_test, np.ndarray)
        oof_probs[test_mask] = probs_test
        fold_logs.append(
            {
                "fold": split.fold,
                "best_epoch": train_res.best_epoch,
                "epochs_ran": train_res.epochs_ran,
                "best_val_loss": round(train_res.best_val_loss, 6),
            }
        )

    metrics = compute_multiclass_metrics(y_all, oof_probs, n_classes=n_classes)
    return {
        "seed": seed,
        "oof_probs": oof_probs,
        "oof_metrics": metrics,
        "fold_train_logs": fold_logs,
    }


def run_next_action_sequence_benchmark(
    dataset: SequenceDatasetBundle,
    splits: list[GroupFoldSplit],
    config: Phase2Config,
    *,
    device: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run 5-fold x 5-seed Next-Action benchmark for TemporalCNN1D and SmallCausalTransformer."""
    y_all = dataset.targets
    match_arr = dataset.match_ids
    mc_keys = ("macro_f1", "log_loss", "accuracy")

    models_summary: dict[str, Any] = {}
    oof_df = dataset.meta_df[
        [
            "match_id",
            "event_index",
            "period",
            "possession",
            "possession_team_id",
            "next_action_id",
            "next_action_label",
        ]
    ].copy()
    oof_df["fold"] = -1
    for split in splits:
        oof_df.loc[np.isin(match_arr, split.test_match_ids), "fold"] = split.fold

    for model_name in SEQUENCE_MODEL_NAMES:
        per_seed_metrics: list[dict[str, float]] = []
        seed_probs: list[np.ndarray] = []
        seed_logs: list[dict[str, Any]] = []

        for seed_idx, seed in enumerate(config.seeds):
            if verbose:
                print(
                    f"  [Next-Action] {model_name} | seed {seed} "
                    f"({seed_idx + 1}/{len(config.seeds)})..."
                )
            res = _run_single_seed_next_action_cv(
                model_name=model_name,
                dataset=dataset,
                splits=splits,
                config=config,
                seed=seed,
                device=device,
            )
            per_seed_metrics.append(
                {
                    "macro_f1": float(res["oof_metrics"]["macro_f1"]),
                    "log_loss": float(res["oof_metrics"]["log_loss"]),
                    "accuracy": float(res["oof_metrics"]["accuracy"]),
                }
            )
            seed_probs.append(res["oof_probs"])
            seed_logs.append({"seed": seed, "folds": res["fold_train_logs"]})

        primary_probs = seed_probs[0]
        ens_probs = np.mean(np.stack(seed_probs, axis=0), axis=0)
        ens_probs = ens_probs / np.clip(ens_probs.sum(axis=1, keepdims=True), 1e-12, None)

        primary_ci = match_level_bootstrap_multiclass(
            match_ids=match_arr,
            y_true=y_all,
            y_prob=primary_probs,
            n_resamples=config.bootstrap_resamples,
            random_seed=config.split_seed,
        )
        ens_ci = match_level_bootstrap_multiclass(
            match_ids=match_arr,
            y_true=y_all,
            y_prob=ens_probs,
            n_resamples=config.bootstrap_resamples,
            random_seed=config.split_seed,
        )

        for c_idx, cls_name in enumerate(NEXT_ACTION_CLASSES):
            oof_df[f"{model_name}_prob_{cls_name.lower()}"] = ens_probs[:, c_idx]
        oof_df[f"{model_name}_pred_id"] = np.argmax(ens_probs, axis=1)

        models_summary[model_name] = {
            "seeds": list(config.seeds),
            "seed_mean_std": _mean_std_summary(per_seed_metrics, mc_keys),
            "primary_seed_bootstrap_ci": primary_ci,
            "seed_ensemble_bootstrap_ci": ens_ci,
            "training_logs": seed_logs,
        }

    return {
        "models": models_summary,
        "oof_predictions": oof_df,
    }


def _evaluate_xgb_ablation_cv(
    feature_bundle: CausalFeatureBundle,
    feature_columns: list[str],
    splits: list[GroupFoldSplit],
    config: Phase2Config,
) -> dict[str, Any]:
    """Evaluate XGBoost on Danger-10s for a specific ablation column set on the exact 5 folds."""
    meta_df = feature_bundle.meta_df.reset_index(drop=True)
    tab_df = feature_bundle.tabular_df.reset_index(drop=True)
    match_arr = meta_df["match_id"].to_numpy(dtype=np.int64)
    y_all = meta_df["danger_10s"].to_numpy(dtype=np.int64)
    x_mat = tab_df[feature_columns].to_numpy(dtype=np.float64)

    oof_prob = np.full(len(meta_df), np.nan, dtype=np.float64)
    oof_pred = np.zeros(len(meta_df), dtype=np.int64)

    for split in splits:
        fit_mask = np.isin(match_arr, split.fit_match_ids)
        val_mask = np.isin(match_arr, split.val_match_ids)
        test_mask = np.isin(match_arr, split.test_match_ids)

        estimator = _build_binary_estimator(
            "xgboost",
            random_seed=config.split_seed + split.fold,
            xgb_n_estimators=config.xgb_n_estimators,
            xgb_n_jobs=config.xgb_n_jobs,
        )
        estimator.fit(x_mat[fit_mask], y_all[fit_mask])
        raw_val = estimator.predict_proba(x_mat[val_mask])[:, 1]
        raw_test = estimator.predict_proba(x_mat[test_mask])[:, 1]

        val_thr, _ = select_best_f1_threshold(y_all[val_mask], raw_val)
        oof_prob[test_mask] = raw_test
        oof_pred[test_mask] = (raw_test >= val_thr).astype(np.int64)

    bootstrap_ci = match_level_bootstrap_binary(
        match_ids=match_arr,
        y_true=y_all,
        y_prob=oof_prob,
        y_pred_binary=oof_pred,
        n_resamples=config.bootstrap_resamples,
        ece_bins=config.ece_bins,
        random_seed=config.split_seed,
    )
    return {
        "n_features": int(len(feature_columns)),
        "calibration": "raw",
        "bootstrap_ci": bootstrap_ci,
    }


def run_controlled_ablations(
    *,
    feature_bundle: CausalFeatureBundle,
    sequence_dataset: SequenceDatasetBundle,
    splits: list[GroupFoldSplit],
    best_sequence_model: Literal["temporal_cnn_1d", "small_causal_transformer"],
    config: Phase2Config,
    device: str | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Run 4 controlled ablations (+ full reference) for XGBoost vs best sequence model."""
    ablation_order = ("full", *ABLATION_NAMES)
    results: dict[str, dict[str, Any]] = {}
    seed = config.seeds[0]

    for abl_name in ablation_order:
        if verbose:
            print(
                f"  [Ablation] {abl_name} (xgboost_k8 vs {best_sequence_model}, seed={seed})..."
            )
        xgb_cols = filter_tabular_ablation_columns(feature_bundle.feature_names, abl_name)
        xgb_res = _evaluate_xgb_ablation_cv(
            feature_bundle=feature_bundle,
            feature_columns=xgb_cols,
            splits=splits,
            config=config,
        )

        abl_seq_ds = apply_sequence_ablation(sequence_dataset, abl_name)
        seq_run = _run_single_seed_danger_cv(
            model_name=best_sequence_model,
            dataset=abl_seq_ds,
            splits=splits,
            config=config,
            seed=seed,
            keep_fold_artifacts=False,
            device=device,
        )
        # Use raw probabilities for direct apples-to-apples ablation comparison (consistent with
        # XGBoost raw probabilities, avoiding post-hoc calibrator noise across ablations).
        cal_key = "raw" if "raw" in config.calibration_methods else config.calibration_methods[0]
        seq_ci = match_level_bootstrap_binary(
            match_ids=abl_seq_ds.match_ids,
            y_true=abl_seq_ds.targets,
            y_prob=seq_run["oof_probs"][cal_key],
            y_pred_binary=seq_run["oof_preds"][cal_key],
            n_resamples=config.bootstrap_resamples,
            ece_bins=config.ece_bins,
            random_seed=config.split_seed,
        )
        seq_res = {
            "window_size": int(abl_seq_ds.window_size),
            "n_continuous_features": int(len(abl_seq_ds.continuous_feature_names)),
            "continuous_features": list(abl_seq_ds.continuous_feature_names),
            "calibration": cal_key,
            "bootstrap_ci": seq_ci,
        }

        results[abl_name] = {
            "xgboost": xgb_res,
            best_sequence_model: seq_res,
        }

    # Attach exact deltas relative to 'full' for each of the 4 controlled ablations.
    deltas: dict[str, dict[str, dict[str, float]]] = {}
    metric_names = ("pr_auc", "roc_auc", "brier_score", "ece", "f1")
    for abl_name in ABLATION_NAMES:
        deltas[abl_name] = {}
        for mkey in ("xgboost", best_sequence_model):
            full_ci = results["full"][mkey]["bootstrap_ci"]
            abl_ci = results[abl_name][mkey]["bootstrap_ci"]
            deltas[abl_name][mkey] = {
                f"delta_{m}": round(
                    float(abl_ci[m]["point_estimate"] - full_ci[m]["point_estimate"]),
                    6,
                )
                for m in metric_names
            }

    return {
        "task": "danger_10s",
        "seed": seed,
        "compared_models": ["xgboost", best_sequence_model],
        "ablation_descriptions": {
            "no_pressure": "Drop under_pressure and pressure count/rate features.",
            "k1_no_history": "Window length k=1 (current event e_t only, zero sequence history).",
            "no_spatial": "Drop pitch coordinates, goal distance/angle, zones, and displacements.",
            "no_tempo_score": "Drop delta_t, poss_elapsed_sec, match_minute, and goal_diff_at_t.",
        },
        "results": results,
        "deltas_vs_full": deltas,
    }


def _run_transformer_occlusion_audit(
    *,
    dataset: SequenceDatasetBundle,
    splits: list[GroupFoldSplit],
    fold_models: dict[int, Any],
    fold_scalers: dict[int, CausalSequenceScaler],
    fold_calibrators: dict[int, BinaryCalibrator],
    max_sequences: int,
    seed: int,
    use_amp: bool,
    device: str | None = None,
) -> dict[str, Any]:
    """Run out-of-fold event-level occlusion across test folds for SmallCausalTransformer."""
    n_total = len(dataset)
    if n_total == 0:
        return summarize_occlusion_results(
            OcclusionBatchResult(
                base_probs=np.zeros(0, dtype=np.float64),
                occlusion_delta_p=np.zeros((0, dataset.window_size), dtype=np.float64),
                descriptive_attention=np.zeros((0, dataset.window_size), dtype=np.float64),
                mask=np.zeros((0, dataset.window_size), dtype=np.bool_),
            ),
            np.zeros((0, dataset.window_size, 3), dtype=np.int64),
        )

    rng = np.random.default_rng(seed)
    per_fold_budget = max(1, int(np.ceil(max_sequences / max(1, len(splits)))))

    base_parts: list[np.ndarray] = []
    delta_parts: list[np.ndarray] = []
    attn_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []
    cat_parts: list[np.ndarray] = []

    for split in splits:
        test_indices = np.flatnonzero(np.isin(dataset.match_ids, split.test_match_ids))
        if len(test_indices) == 0:
            continue
        if len(test_indices) > per_fold_budget:
            chosen = np.sort(rng.choice(test_indices, size=per_fold_budget, replace=False))
        else:
            chosen = test_indices

        scaler = fold_scalers[split.fold]
        cont_scaled = scaler.transform(dataset.continuous[chosen], dataset.mask[chosen])
        cat_sub = dataset.categorical[chosen]
        mask_sub = dataset.mask[chosen]

        occ = compute_transformer_occlusion(
            model=fold_models[split.fold],
            continuous_scaled=cont_scaled,
            categorical=cat_sub,
            mask=mask_sub,
            calibrator=fold_calibrators[split.fold],
            batch_size=512,
            use_amp=use_amp,
            device=device,
        )
        base_parts.append(occ.base_probs)
        delta_parts.append(occ.occlusion_delta_p)
        attn_parts.append(occ.descriptive_attention)
        mask_parts.append(occ.mask)
        cat_parts.append(cat_sub)

    combined = OcclusionBatchResult(
        base_probs=np.concatenate(base_parts, axis=0),
        occlusion_delta_p=np.concatenate(delta_parts, axis=0),
        descriptive_attention=np.concatenate(attn_parts, axis=0),
        mask=np.concatenate(mask_parts, axis=0),
    )
    combined_cat = np.concatenate(cat_parts, axis=0)
    return summarize_occlusion_results(combined, combined_cat)


def _collect_wc2022_data_hashes(
    raw_data_dir: Path,
    match_ids: list[int],
) -> tuple[str | None, dict[str, str]]:
    """Compute SHA-256 hashes of cached FIFA World Cup 2022 matches and event JSON files."""
    matches_path = (
        Path(raw_data_dir)
        / "matches"
        / str(WC_2022_SPEC.competition_id)
        / f"{WC_2022_SPEC.season_id}.json"
    )
    matches_sha = compute_sha256(matches_path) if matches_path.exists() else None
    event_shas: dict[str, str] = {}
    for mid in sorted(match_ids):
        ev_path = Path(raw_data_dir) / "events" / f"{int(mid)}.json"
        if ev_path.exists():
            event_shas[str(mid)] = compute_sha256(ev_path)
    return matches_sha, event_shas


def build_phase2_manifest(
    *,
    config: Phase2Config,
    matches_file_sha256: str | None,
    match_sha256_manifest: dict[str, str],
    extra_metadata: dict[str, Any] | None = None,
    repo_dir: Path | None = None,
) -> dict[str, Any]:
    """Build reproducible Phase 2 manifest with GPU, CUDA, PyTorch, seeds, git, and SHA-256s."""
    lib_versions: dict[str, str] = {}
    for pkg in (*TRACKED_LIBRARIES, "torch"):
        try:
            lib_versions[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            lib_versions[pkg] = "not_installed"

    manifest: dict[str, Any] = {
        "phase": "phase2",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "package_version": "0.2.0",
        "git_commit": _safe_git_commit(repo_dir=repo_dir),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "hardware": get_runtime_hardware_info(),
        "library_versions": lib_versions,
        "seeds": list(config.seeds),
        "split_seed": int(config.split_seed),
        "dataset": {
            "name": WC_2022_SPEC.name,
            "competition_id": WC_2022_SPEC.competition_id,
            "season_id": WC_2022_SPEC.season_id,
            "euro_2024_touched": False,
        },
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


def _render_phase2_markdown(
    summary: dict[str, Any],
    ablations: dict[str, Any],
    stp_profiles: dict[str, Any],
) -> str:
    """Format concise plain-English Markdown tables summarizing Phase 2 results."""
    lines = [
        "# Phase 2 Evaluation Summary",
        "",
        "## Danger-10s (5-Fold x 5-Seed Mean +/- Std and Match-Level Bootstrap 95% CI)",
        "",
        (
            "| Model | Calibration | PR-AUC (Seed Mean +/- Std) | PR-AUC 95% CI (Ensemble OOF) "
            "| ROC-AUC (Mean +/- Std) | Brier (Mean +/- Std) | ECE (Mean +/- Std) | F1 |"
        ),
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for mname, minfo in summary["danger_10s"]["models"].items():
        for cal_name, ms in minfo["seed_mean_std"].items():
            ci_pr = minfo["seed_ensemble_bootstrap_ci"][cal_name]["pr_auc"]
            lines.append(
                f"| {mname} | {cal_name} "
                f"| {ms['pr_auc']['mean']:.4f} +/- {ms['pr_auc']['std']:.4f} "
                f"| {ci_pr['point_estimate']:.4f} [{ci_pr['ci_95_low']:.4f}, "
                f"{ci_pr['ci_95_high']:.4f}] "
                f"| {ms['roc_auc']['mean']:.4f} +/- {ms['roc_auc']['std']:.4f} "
                f"| {ms['brier_score']['mean']:.4f} +/- {ms['brier_score']['std']:.4f} "
                f"| {ms['ece']['mean']:.4f} +/- {ms['ece']['std']:.4f} "
                f"| {ms['f1']['mean']:.4f} |"
            )

    lines.extend(["", "## Calibration Comparison Notes (Danger-10s)", ""])
    for mname, minfo in summary["danger_10s"]["models"].items():
        cal = minfo["calibration_analysis"]
        lines.append(
            f"- **{mname}** (selected `{cal['selected_calibration']}`): {cal['comparison_note']}"
        )

    lines.extend(
        [
            "",
            "## Next-Action (4-Class, 5-Fold x 5-Seed Mean +/- Std)",
            "",
            (
                "| Model | Macro-F1 (Mean +/- Std) | Macro-F1 95% CI (Ensemble OOF) "
                "| Log-Loss (Mean +/- Std) | Accuracy (Mean +/- Std) |"
            ),
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for mname, minfo in summary["next_action"]["models"].items():
        ms = minfo["seed_mean_std"]
        ci_f1 = minfo["seed_ensemble_bootstrap_ci"]["macro_f1"]
        lines.append(
            f"| {mname} "
            f"| {ms['macro_f1']['mean']:.4f} +/- {ms['macro_f1']['std']:.4f} "
            f"| {ci_f1['point_estimate']:.4f} [{ci_f1['ci_95_low']:.4f}, "
            f"{ci_f1['ci_95_high']:.4f}] "
            f"| {ms['log_loss']['mean']:.4f} +/- {ms['log_loss']['std']:.4f} "
            f"| {ms['accuracy']['mean']:.4f} +/- {ms['accuracy']['std']:.4f} |"
        )

    best_seq = ablations["compared_models"][1]
    lines.extend(
        [
            "",
            f"## Controlled Ablations (Danger-10s, XGBoost vs {best_seq})",
            "",
            (
                f"| Variant | XGBoost PR-AUC (Delta) | {best_seq} PR-AUC (Delta) "
                f"| XGBoost ROC-AUC | {best_seq} ROC-AUC |"
            ),
            "| :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for variant in ("full", *ABLATION_NAMES):
        x_ci = ablations["results"][variant]["xgboost"]["bootstrap_ci"]
        s_ci = ablations["results"][variant][best_seq]["bootstrap_ci"]
        if variant == "full":
            xd_str = "0.0000"
            sd_str = "0.0000"
        else:
            xd_str = f"{ablations['deltas_vs_full'][variant]['xgboost']['delta_pr_auc']:+.4f}"
            sd_str = f"{ablations['deltas_vs_full'][variant][best_seq]['delta_pr_auc']:+.4f}"
        lines.append(
            f"| {variant} "
            f"| {x_ci['pr_auc']['point_estimate']:.4f} ({xd_str}) "
            f"| {s_ci['pr_auc']['point_estimate']:.4f} ({sd_str}) "
            f"| {x_ci['roc_auc']['point_estimate']:.4f} "
            f"| {s_ci['roc_auc']['point_estimate']:.4f} |"
        )

    lines.extend(
        [
            "",
            "## Sequential Threat Progression (STP) by Action Type",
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


def run_phase2_pipeline(
    config: Phase2Config,
    *,
    download: bool = False,
    max_matches: int | None = None,
    device: str | None = None,
    verbose: bool = True,
    matches_df_override: pd.DataFrame | None = None,
    events_by_match_override: dict[int, pd.DataFrame] | None = None,
) -> dict[str, Any]:
    """Execute the full Phase 2 pipeline on FIFA World Cup 2022 and persist all artifacts."""
    if download and events_by_match_override is None:
        if verbose:
            print("Downloading FIFA World Cup 2022 StatsBomb Open Data (64 matches)...")
        download_statsbomb_dataset(
            spec=WC_2022_SPEC,
            raw_data_dir=config.raw_data_dir,
            base_url=config.statsbomb_base_url,
            timeout=config.request_timeout_seconds,
        )

    if matches_df_override is not None and events_by_match_override is not None:
        matches_df = matches_df_override.copy()
        events_by_match = events_by_match_override
    else:
        if verbose:
            print("1/7 Loading FIFA World Cup 2022 matches and canonicalized events...")
        # Strictly loads WC_2022_SPEC with allow_external_test=False (Euro 2024 untouched).
        matches_df, events_by_match = load_phase1_matches_and_events(
            raw_data_dir=config.raw_data_dir,
            max_matches=max_matches,
        )

    matches_sha, event_shas = _collect_wc2022_data_hashes(
        raw_data_dir=config.raw_data_dir,
        match_ids=[int(m) for m in matches_df["match_id"].tolist()],
    )

    if verbose:
        print("2/7 Building exact Phase 1 labels and causal k=8 sequence tensors...")
    labeled = label_dataset(
        events_by_match=events_by_match,
        horizon_seconds=config.danger_horizon_seconds,
    )
    danger_bundle = build_causal_feature_bundle(
        events_by_match=events_by_match,
        labels_df=labeled["danger_df"],
        window_size=config.window_size,
    )
    na_bundle = build_causal_feature_bundle(
        events_by_match=events_by_match,
        labels_df=labeled["next_action_df"],
        window_size=config.window_size,
    )

    danger_seq_ds = build_sequence_dataset(
        events_by_match=events_by_match,
        labels_df=labeled["danger_df"],
        task="danger_10s",
        window_size=config.window_size,
        feature_bundle=danger_bundle,
    )
    na_seq_ds = build_sequence_dataset(
        events_by_match=events_by_match,
        labels_df=labeled["next_action_df"],
        task="next_action",
        window_size=config.window_size,
        feature_bundle=na_bundle,
    )

    splits = generate_group_kfold_splits(
        match_ids=matches_df["match_id"].to_numpy(),
        n_splits=config.n_splits,
        internal_val_fraction=config.internal_val_fraction,
        random_seed=config.split_seed,
    )
    match_to_fold: dict[int, int] = {}
    for sp in splits:
        for mid in sp.test_match_ids:
            match_to_fold[int(mid)] = int(sp.fold)

    if verbose:
        print("3/7 Running 5-fold x 5-seed Danger-10s sequence benchmark...")
    danger_res = run_danger_10s_sequence_benchmark(
        dataset=danger_seq_ds,
        splits=splits,
        config=config,
        device=device,
        verbose=verbose,
    )

    if verbose:
        print("4/7 Running 5-fold x 5-seed Next-Action sequence benchmark...")
    na_res = run_next_action_sequence_benchmark(
        dataset=na_seq_ds,
        splits=splits,
        config=config,
        device=device,
        verbose=verbose,
    )

    best_seq_model = danger_res["best_sequence_model"]
    if verbose:
        print(
            f"5/7 Running 4 controlled ablations (xgboost vs {best_seq_model}) on Danger-10s..."
        )
    ablations_res = run_controlled_ablations(
        feature_bundle=danger_bundle,
        sequence_dataset=danger_seq_ds,
        splits=splits,
        best_sequence_model=best_seq_model,
        config=config,
        device=device,
        verbose=verbose,
    )

    # Extract Transformer primary-seed fold models + selected calibrators for occlusion and replays.
    tf_sel_cal = danger_res["models"]["small_causal_transformer"]["calibration_analysis"][
        "selected_calibration"
    ]
    tf_primary = danger_res["retained_primary_seed_artifacts"]["small_causal_transformer"]
    tf_fold_cals: dict[int, BinaryCalibrator] = {
        fold_id: cal_map[tf_sel_cal]
        for fold_id, cal_map in tf_primary["fold_calibrators"].items()
    }

    if verbose:
        print("6/7 Running Transformer event-level occlusion, STP, and curated replay export...")
    occlusion_summary = _run_transformer_occlusion_audit(
        dataset=danger_seq_ds,
        splits=splits,
        fold_models=tf_primary["fold_models"],
        fold_scalers=tf_primary["fold_scalers"],
        fold_calibrators=tf_fold_cals,
        max_sequences=config.occlusion_max_sequences,
        seed=config.split_seed,
        use_amp=config.use_amp,
        device=device,
    )

    # Compute STP strictly within the same possession using the Transformer's calibrated OOF probs.
    tf_prob_col = f"small_causal_transformer_{tf_sel_cal}_prob_seed{config.seeds[0]}"
    stp_df = compute_sequential_threat_progression(
        predictions_df=danger_res["oof_predictions"],
        prob_col=tf_prob_col,
        events_by_match=events_by_match,
    )
    stp_profiles = aggregate_stp_profiles(
        stp_df=stp_df,
        prob_col=tf_prob_col,
        matches_df=matches_df,
    )
    stp_profiles["source_model"] = "small_causal_transformer"
    stp_profiles["source_calibration"] = tf_sel_cal
    stp_profiles["source_seed"] = int(config.seeds[0])

    artifacts_dir = Path(config.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    replays = export_curated_replays(
        matches_df=matches_df,
        events_by_match=events_by_match,
        sequence_dataset=danger_seq_ds,
        stp_df=stp_df,
        prob_col=tf_prob_col,
        fold_models=tf_primary["fold_models"],
        fold_scalers=tf_primary["fold_scalers"],
        fold_calibrators=tf_fold_cals,
        match_to_fold=match_to_fold,
        output_path=artifacts_dir / "curated_replays.json",
        count=config.curated_replay_count,
        use_amp=config.use_amp,
        device=device,
    )

    if verbose:
        print("7/7 Saving Phase 2 summary JSONs, manifest, and OOF prediction caches...")

    phase2_summary = {
        "dataset": WC_2022_SPEC.name,
        "n_matches": int(len(matches_df)),
        "seeds": list(config.seeds),
        "split_seed": int(config.split_seed),
        "danger_10s": {
            "n_samples": int(len(danger_seq_ds)),
            "best_sequence_model": best_seq_model,
            "models": danger_res["models"],
            "calibration_curves": danger_res["calibration_curves"],
        },
        "next_action": {
            "n_samples": int(len(na_seq_ds)),
            "models": na_res["models"],
        },
        "transformer_occlusion_summary": occlusion_summary,
        "stp_overall_summary": {
            "overall": stp_profiles["overall"],
            "by_action_type": stp_profiles["by_action_type"],
        },
        "curated_replays_count": int(len(replays)),
    }

    manifest = build_phase2_manifest(
        config=config,
        matches_file_sha256=matches_sha,
        match_sha256_manifest=event_shas,
        extra_metadata={
            "n_matches_used": int(len(matches_df)),
            "danger_samples": int(len(danger_seq_ds)),
            "next_action_samples": int(len(na_seq_ds)),
            "best_sequence_model": best_seq_model,
            "transformer_selected_calibration": tf_sel_cal,
            "curated_replays_count": int(len(replays)),
        },
        repo_dir=Path.cwd(),
    )

    write_json(phase2_summary, artifacts_dir / "phase2_summary.json")
    write_json(ablations_res, artifacts_dir / "ablations_summary.json")
    write_json(stp_profiles, artifacts_dir / "stp_team_profiles.json")
    write_json(manifest, artifacts_dir / "phase2_manifest.json")

    summary_md = _render_phase2_markdown(phase2_summary, ablations_res, stp_profiles)
    (artifacts_dir / "phase2_summary.md").write_text(summary_md, encoding="utf-8")

    # Save OOF prediction caches as parquet (gitignored heavy artifacts).
    danger_res["oof_predictions"].to_parquet(
        artifacts_dir / "danger_10s_sequence_oof.parquet", index=False
    )
    na_res["oof_predictions"].to_parquet(
        artifacts_dir / "next_action_sequence_oof.parquet", index=False
    )

    if verbose:
        print(f"Phase 2 complete. Artifacts saved to {artifacts_dir.resolve()}")

    return {
        "phase2_summary": phase2_summary,
        "ablations_summary": ablations_res,
        "stp_team_profiles": stp_profiles,
        "curated_replays": replays,
        "phase2_manifest": manifest,
        "summary_markdown": summary_md,
    }
