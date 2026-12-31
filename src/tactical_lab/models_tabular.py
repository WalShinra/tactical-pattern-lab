"""Phase 1 classical baselines, probability calibration, and SHAP explainability."""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import shap
from sklearn.impute import SimpleImputer
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from tactical_lab.config import Phase1Config
from tactical_lab.evaluate import (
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
from tactical_lab.features import LAST_STATE_SPATIAL_FEATURES, CausalFeatureBundle
from tactical_lab.labeling import NEXT_ACTION_CLASSES
from tactical_lab.splits import GroupFoldSplit, generate_group_kfold_splits

_LR_USES_ALPHA = "alpha" in inspect.signature(LogisticRegression.__init__).parameters


def _make_logistic_regression(
    *,
    weak_reg: bool = False,
    random_seed: int | None = None,
) -> LogisticRegression:
    """Instantiate LogisticRegression without deprecation warnings across sklearn 1.4..1.10+."""
    kwargs: dict[str, Any] = {"solver": "lbfgs", "max_iter": 1000}
    if random_seed is not None:
        kwargs["random_state"] = random_seed
    if weak_reg:
        if _LR_USES_ALPHA:
            kwargs["alpha"] = 1e-6
        else:
            kwargs["C"] = 1e6
    return LogisticRegression(**kwargs)


@dataclass(frozen=True)
class BaselineSpec:
    """Configuration for one Phase 1 tabular baseline model."""

    name: str
    feature_columns: list[str]
    model_kind: str  # "logistic" or "xgboost"


def _logit(p: np.ndarray) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(clipped / (1.0 - clipped))


class BinaryCalibrator:
    """Post-hoc binary probability calibrator fitted strictly on an internal validation split."""

    def __init__(self, method: str) -> None:
        if method not in ("raw", "platt", "isotonic"):
            raise ValueError(f"Unsupported calibration method: {method!r}")
        self.method = method
        self._platt: LogisticRegression | None = None
        self._isotonic: IsotonicRegression | None = None

    def fit(self, p_val: np.ndarray, y_val: np.ndarray) -> BinaryCalibrator:
        p = np.clip(np.asarray(p_val, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        y = np.asarray(y_val, dtype=np.int64)
        if self.method == "raw" or len(np.unique(y)) < 2:
            return self
        if self.method == "platt":
            lr = _make_logistic_regression(weak_reg=True)
            lr.fit(_logit(p).reshape(-1, 1), y)
            self._platt = lr
        elif self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(p, y)
            self._isotonic = iso
        return self

    def transform(self, p_raw: np.ndarray) -> np.ndarray:
        p = np.clip(np.asarray(p_raw, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if self.method == "raw":
            return p
        if self.method == "platt" and self._platt is not None:
            return self._platt.predict_proba(_logit(p).reshape(-1, 1))[:, 1]
        if self.method == "isotonic" and self._isotonic is not None:
            return np.clip(self._isotonic.predict(p), 1e-6, 1.0 - 1e-6)
        return p


def resolve_xgboost_device(device: str | None = None) -> str:
    """Resolve XGBoost device: 'cuda' when CUDA is available, falling back cleanly to 'cpu'."""
    if device is not None:
        return "cuda" if str(device).lower().startswith("cuda") else "cpu"
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _build_binary_estimator(
    model_kind: str,
    random_seed: int,
    xgb_n_estimators: int = 250,
    xgb_n_jobs: int = 4,
    device: str | None = None,
) -> Any:
    """Create a binary classifier with scaling fitted strictly inside each training fold."""
    if model_kind == "logistic":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", _make_logistic_regression(random_seed=random_seed)),
            ]
        )
    if model_kind == "xgboost":
        return XGBClassifier(
            n_estimators=xgb_n_estimators,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=10,
            reg_lambda=2.0,
            objective="binary:logistic",
            eval_metric="logloss",
            tree_method="hist",
            device=resolve_xgboost_device(device),
            n_jobs=xgb_n_jobs,
            random_state=random_seed,
        )
    raise ValueError(f"Unknown model_kind: {model_kind!r}")


def _build_multiclass_estimator(
    model_kind: str,
    n_classes: int,
    random_seed: int,
    xgb_n_estimators: int = 250,
    xgb_n_jobs: int = 4,
    device: str | None = None,
) -> Any:
    """Create a multiclass classifier with scaling fitted strictly inside each training fold."""
    if model_kind == "logistic":
        return Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", _make_logistic_regression(random_seed=random_seed)),
            ]
        )
    if model_kind == "xgboost":
        return XGBClassifier(
            n_estimators=xgb_n_estimators,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            min_child_weight=10,
            reg_lambda=2.0,
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            tree_method="hist",
            device=resolve_xgboost_device(device),
            n_jobs=xgb_n_jobs,
            random_state=random_seed,
        )
    raise ValueError(f"Unknown model_kind: {model_kind!r}")


def get_phase1_baseline_specs(feature_names: list[str]) -> list[BaselineSpec]:
    """Return the three Phase 1 baselines in canonical evaluation order."""
    spatial_cols = [c for c in LAST_STATE_SPATIAL_FEATURES if c in feature_names]
    if len(spatial_cols) != len(LAST_STATE_SPATIAL_FEATURES):
        missing = sorted(set(LAST_STATE_SPATIAL_FEATURES) - set(spatial_cols))
        raise ValueError(f"Missing required spatial baseline features: {missing}")

    return [
        BaselineSpec(
            name="last_state_spatial",
            feature_columns=spatial_cols,
            model_kind="logistic",
        ),
        BaselineSpec(
            name="logistic_k8",
            feature_columns=list(feature_names),
            model_kind="logistic",
        ),
        BaselineSpec(
            name="xgboost_k8",
            feature_columns=list(feature_names),
            model_kind="xgboost",
        ),
    ]


def _compute_xgb_shap_importance(
    model: XGBClassifier,
    x_eval: np.ndarray,
    max_rows: int = 2000,
    random_seed: int = 42,
) -> np.ndarray:
    """Compute mean absolute SHAP values per feature for a binary XGBClassifier."""
    if len(x_eval) == 0:
        return np.zeros(x_eval.shape[1], dtype=np.float64)
    if len(x_eval) > max_rows:
        rng = np.random.default_rng(random_seed)
        idx = rng.choice(len(x_eval), size=max_rows, replace=False)
        x_sub = x_eval[idx]
    else:
        x_sub = x_eval

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(x_sub)
    if isinstance(shap_values, list):
        sv = np.asarray(shap_values[-1], dtype=np.float64)
    else:
        sv = np.asarray(shap_values, dtype=np.float64)
    if sv.ndim == 3:
        sv = sv[:, :, -1]
    return np.mean(np.abs(sv), axis=0)


def run_danger_10s_baselines(
    bundle: CausalFeatureBundle,
    config: Phase1Config,
    splits: list[GroupFoldSplit] | None = None,
    shap_max_rows_per_fold: int = 2000,
) -> dict[str, Any]:
    """Train and evaluate all three Phase 1 baselines on Danger-10s with calibration and SHAP.

    For each fold:
    - Fits each baseline strictly on fit_match_ids (scalers fitted on fit_match_ids only).
    - Fits raw, Platt scaling, and Isotonic calibrators strictly on val_match_ids.
    - Selects F1 threshold strictly on val_match_ids.
    - Evaluates on held-out test_match_ids.
    - Computes match-level bootstrap 95% confidence intervals (B=config.bootstrap_resamples).
    - Exports SHAP feature importances for xgboost_k8.
    """
    meta_df = bundle.meta_df.reset_index(drop=True)
    tab_df = bundle.tabular_df.reset_index(drop=True)
    match_arr = meta_df["match_id"].to_numpy(dtype=np.int64)
    y_all = meta_df["danger_10s"].to_numpy(dtype=np.int64)

    fold_splits = (
        splits
        if splits is not None
        else generate_group_kfold_splits(
            match_ids=match_arr,
            n_splits=config.n_splits,
            internal_val_fraction=config.internal_val_fraction,
            random_seed=config.random_seed,
        )
    )

    specs = get_phase1_baseline_specs(bundle.feature_names)
    oof_df = meta_df[
        ["match_id", "event_index", "period", "possession", "possession_team_id", "danger_10s"]
    ].copy()
    oof_df["fold"] = -1

    fold_metrics_out: dict[str, dict[str, list[dict[str, Any]]]] = {
        spec.name: {cal: [] for cal in config.calibration_methods} for spec in specs
    }
    calibration_curves_out: dict[str, dict[str, list[dict[str, Any]]]] = {
        spec.name: {} for spec in specs
    }
    bootstrap_ci_out: dict[str, dict[str, dict[str, dict[str, float]]]] = {
        spec.name: {} for spec in specs
    }
    per_match_frames: list[pd.DataFrame] = []
    xgb_shap_folds: list[np.ndarray] = []

    # Pre-allocate OOF prediction arrays for every (model, calibration) combination.
    oof_probs: dict[tuple[str, str], np.ndarray] = {}
    oof_preds: dict[tuple[str, str], np.ndarray] = {}
    oof_thrs: dict[tuple[str, str], np.ndarray] = {}
    for spec in specs:
        for cal in config.calibration_methods:
            oof_probs[(spec.name, cal)] = np.full(len(meta_df), np.nan, dtype=np.float64)
            oof_preds[(spec.name, cal)] = np.zeros(len(meta_df), dtype=np.int64)
            oof_thrs[(spec.name, cal)] = np.full(len(meta_df), 0.5, dtype=np.float64)

    for split in fold_splits:
        fit_mask = np.isin(match_arr, split.fit_match_ids)
        val_mask = np.isin(match_arr, split.val_match_ids)
        test_mask = np.isin(match_arr, split.test_match_ids)

        assert not np.any(fit_mask & val_mask)
        assert not np.any((fit_mask | val_mask) & test_mask)

        oof_df.loc[test_mask, "fold"] = split.fold
        y_fit = y_all[fit_mask]
        y_val = y_all[val_mask]
        y_test = y_all[test_mask]

        for spec in specs:
            x_mat = tab_df[spec.feature_columns].to_numpy(dtype=np.float64)
            x_fit = x_mat[fit_mask]
            x_val = x_mat[val_mask]
            x_test = x_mat[test_mask]

            estimator = _build_binary_estimator(
                spec.model_kind,
                random_seed=config.random_seed + split.fold,
                xgb_n_estimators=config.xgb_n_estimators,
                xgb_n_jobs=config.xgb_n_jobs,
            )
            estimator.fit(x_fit, y_fit)

            raw_val = estimator.predict_proba(x_val)[:, 1]
            raw_test = estimator.predict_proba(x_test)[:, 1]

            if spec.name == "xgboost_k8":
                shap_fold = _compute_xgb_shap_importance(
                    model=estimator,
                    x_eval=x_test,
                    max_rows=shap_max_rows_per_fold,
                    random_seed=config.random_seed + split.fold,
                )
                xgb_shap_folds.append(shap_fold)

            for cal_name in config.calibration_methods:
                calibrator = BinaryCalibrator(cal_name).fit(raw_val, y_val)
                cal_val = calibrator.transform(raw_val)
                cal_test = calibrator.transform(raw_test)

                val_thr, val_f1 = select_best_f1_threshold(y_val, cal_val)
                val_metrics = compute_binary_metrics(
                    y_val, cal_val, threshold=val_thr, ece_bins=config.ece_bins
                )
                test_metrics = compute_binary_metrics(
                    y_test, cal_test, threshold=val_thr, ece_bins=config.ece_bins
                )

                oof_probs[(spec.name, cal_name)][test_mask] = cal_test
                oof_preds[(spec.name, cal_name)][test_mask] = (cal_test >= val_thr).astype(np.int64)
                oof_thrs[(spec.name, cal_name)][test_mask] = val_thr

                fold_metrics_out[spec.name][cal_name].append(
                    {
                        "fold": split.fold,
                        "n_fit": int(np.sum(fit_mask)),
                        "n_val": int(np.sum(val_mask)),
                        "n_test": int(np.sum(test_mask)),
                        "val_selected_threshold": round(float(val_thr), 6),
                        "val_f1": round(float(val_f1), 6),
                        "val_brier_score": round(float(val_metrics["brier_score"]), 6),
                        "val_ece": round(float(val_metrics["ece"]), 6),
                        **{
                            k: round(float(v), 6) if not np.isnan(v) else None
                            for k, v in test_metrics.items()
                        },
                    }
                )

    # Aggregate OOF reliability curves, per-match metrics, and match-level bootstrap CIs.
    best_calibration_by_model: dict[str, str] = {}
    for spec in specs:
        best_cal = "raw"
        best_val_brier = float("inf")

        for cal_name in config.calibration_methods:
            probs = oof_probs[(spec.name, cal_name)]
            preds = oof_preds[(spec.name, cal_name)]
            thrs = oof_thrs[(spec.name, cal_name)]

            oof_df[f"{spec.name}_{cal_name}_prob"] = probs
            oof_df[f"{spec.name}_{cal_name}_pred"] = preds
            oof_df[f"{spec.name}_{cal_name}_thr"] = thrs

            _, rel_bins = compute_ece_and_reliability(y_all, probs, n_bins=config.ece_bins)
            calibration_curves_out[spec.name][cal_name] = rel_bins

            ci = match_level_bootstrap_binary(
                match_ids=match_arr,
                y_true=y_all,
                y_prob=probs,
                y_pred_binary=preds,
                n_resamples=config.bootstrap_resamples,
                ece_bins=config.ece_bins,
                random_seed=config.random_seed,
            )
            bootstrap_ci_out[spec.name][cal_name] = ci

            pm_df = compute_per_match_binary_metrics(
                match_ids=match_arr,
                y_true=y_all,
                y_prob=probs,
                thresholds=thrs,
                ece_bins=config.ece_bins,
            )
            pm_df.insert(0, "calibration", cal_name)
            pm_df.insert(0, "model", spec.name)
            per_match_frames.append(pm_df)

            mean_val_brier = float(
                np.mean([f["val_brier_score"] for f in fold_metrics_out[spec.name][cal_name]])
            )
            if mean_val_brier < best_val_brier:
                best_val_brier = mean_val_brier
                best_cal = cal_name

        best_calibration_by_model[spec.name] = best_cal

    # Summarize SHAP feature importances across folds for xgboost_k8.
    shap_matrix = (
        np.vstack(xgb_shap_folds) if xgb_shap_folds else np.zeros((1, len(bundle.feature_names)))
    )
    shap_mean = np.mean(shap_matrix, axis=0)
    shap_std = (
        np.std(shap_matrix, axis=0, ddof=1)
        if shap_matrix.shape[0] > 1
        else np.zeros_like(shap_mean)
    )
    shap_df = (
        pd.DataFrame(
            {
                "feature": bundle.feature_names,
                "mean_abs_shap": shap_mean,
                "std_abs_shap": shap_std,
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )
    shap_df["rank"] = np.arange(1, len(shap_df) + 1)

    return {
        "oof_predictions": oof_df,
        "fold_metrics": fold_metrics_out,
        "calibration_curves": calibration_curves_out,
        "bootstrap_ci": bootstrap_ci_out,
        "best_calibration_by_model": best_calibration_by_model,
        "per_match_metrics": pd.concat(per_match_frames, ignore_index=True),
        "shap_importance": shap_df,
    }


def run_next_action_baselines(
    bundle: CausalFeatureBundle,
    config: Phase1Config,
    splits: list[GroupFoldSplit] | None = None,
) -> dict[str, Any]:
    """Train and evaluate Phase 1 baselines on 4-class Next-Action (macro-F1 and log-loss)."""
    meta_df = bundle.meta_df.reset_index(drop=True)
    tab_df = bundle.tabular_df.reset_index(drop=True)
    match_arr = meta_df["match_id"].to_numpy(dtype=np.int64)
    y_all = meta_df["next_action_id"].to_numpy(dtype=np.int64)
    n_classes = len(NEXT_ACTION_CLASSES)

    fold_splits = (
        splits
        if splits is not None
        else generate_group_kfold_splits(
            match_ids=match_arr,
            n_splits=config.n_splits,
            internal_val_fraction=config.internal_val_fraction,
            random_seed=config.random_seed,
        )
    )

    specs = get_phase1_baseline_specs(bundle.feature_names)
    oof_df = meta_df[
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

    fold_metrics_out: dict[str, list[dict[str, Any]]] = {spec.name: [] for spec in specs}
    bootstrap_ci_out: dict[str, dict[str, dict[str, float]]] = {}
    per_match_frames: list[pd.DataFrame] = []

    oof_probs: dict[str, np.ndarray] = {
        spec.name: np.full((len(meta_df), n_classes), np.nan, dtype=np.float64) for spec in specs
    }

    for split in fold_splits:
        # Use full training fold (fit + val) for Next-Action multiclass baselines;
        # scalers are still fitted strictly on train_match_ids only.
        train_mask = np.isin(match_arr, split.train_match_ids)
        test_mask = np.isin(match_arr, split.test_match_ids)
        assert not np.any(train_mask & test_mask)

        oof_df.loc[test_mask, "fold"] = split.fold
        y_train = y_all[train_mask]
        y_test = y_all[test_mask]

        for spec in specs:
            x_mat = tab_df[spec.feature_columns].to_numpy(dtype=np.float64)
            estimator = _build_multiclass_estimator(
                spec.model_kind,
                n_classes=n_classes,
                random_seed=config.random_seed + split.fold,
                xgb_n_estimators=config.xgb_n_estimators,
                xgb_n_jobs=config.xgb_n_jobs,
            )
            estimator.fit(x_mat[train_mask], y_train)
            probs_test = estimator.predict_proba(x_mat[test_mask])

            # Align predicted probability columns if a small test fixture omits a class.
            if probs_test.shape[1] != n_classes:
                aligned = np.full((probs_test.shape[0], n_classes), 1e-7, dtype=np.float64)
                classes_ = (
                    estimator.named_steps["clf"].classes_
                    if isinstance(estimator, Pipeline)
                    else estimator.classes_
                )
                for col_i, cls_id in enumerate(classes_):
                    aligned[:, int(cls_id)] = probs_test[:, col_i]
                aligned /= aligned.sum(axis=1, keepdims=True)
                probs_test = aligned

            oof_probs[spec.name][test_mask] = probs_test
            metrics = compute_multiclass_metrics(y_test, probs_test, n_classes=n_classes)
            fold_metrics_out[spec.name].append(
                {
                    "fold": split.fold,
                    "n_train": int(np.sum(train_mask)),
                    "n_test": int(np.sum(test_mask)),
                    "macro_f1": round(float(metrics["macro_f1"]), 6),
                    "log_loss": round(float(metrics["log_loss"]), 6),
                    "accuracy": round(float(metrics["accuracy"]), 6),
                    "per_class_f1": {
                        k: round(float(v), 6) for k, v in metrics["per_class_f1"].items()
                    },
                }
            )

    for spec in specs:
        probs = oof_probs[spec.name]
        for c_idx, cls_name in enumerate(NEXT_ACTION_CLASSES):
            oof_df[f"{spec.name}_prob_{cls_name.lower()}"] = probs[:, c_idx]
        oof_df[f"{spec.name}_pred_id"] = np.argmax(probs, axis=1)

        bootstrap_ci_out[spec.name] = match_level_bootstrap_multiclass(
            match_ids=match_arr,
            y_true=y_all,
            y_prob=probs,
            n_resamples=config.bootstrap_resamples,
            random_seed=config.random_seed,
        )

        pm_df = compute_per_match_multiclass_metrics(
            match_ids=match_arr,
            y_true=y_all,
            y_prob=probs,
        )
        pm_df.insert(0, "model", spec.name)
        per_match_frames.append(pm_df)

    return {
        "oof_predictions": oof_df,
        "fold_metrics": fold_metrics_out,
        "bootstrap_ci": bootstrap_ci_out,
        "per_match_metrics": pd.concat(per_match_frames, ignore_index=True),
    }


def save_phase1_artifacts(
    artifacts_dir: Path,
    danger_results: dict[str, Any],
    next_action_results: dict[str, Any],
    labeling_summary: dict[str, Any],
    experiment_manifest: dict[str, Any],
) -> Path:
    """Persist Phase 1 model outputs, calibration curves, SHAP tables, and summary reports."""
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # Experiment manifest and labeling audit.
    write_json(experiment_manifest, artifacts_dir / "experiment_manifest.json")
    write_json(labeling_summary, artifacts_dir / "labeling_audit.json")

    # Danger-10s outputs.
    danger_results["oof_predictions"].to_parquet(
        artifacts_dir / "danger_10s_oof_predictions.parquet", index=False
    )
    danger_results["per_match_metrics"].to_parquet(
        artifacts_dir / "danger_10s_match_metrics.parquet", index=False
    )
    write_json(danger_results["fold_metrics"], artifacts_dir / "danger_10s_fold_metrics.json")
    write_json(
        danger_results["calibration_curves"],
        artifacts_dir / "danger_10s_calibration_curves.json",
    )
    write_json(danger_results["bootstrap_ci"], artifacts_dir / "danger_10s_bootstrap_ci.json")

    shap_df: pd.DataFrame = danger_results["shap_importance"]
    shap_df.to_csv(artifacts_dir / "shap_importance_danger_10s.csv", index=False)
    write_json(
        shap_df.to_dict(orient="records"),
        artifacts_dir / "shap_importance_danger_10s.json",
    )

    # Next-Action outputs.
    next_action_results["oof_predictions"].to_parquet(
        artifacts_dir / "next_action_oof_predictions.parquet", index=False
    )
    next_action_results["per_match_metrics"].to_parquet(
        artifacts_dir / "next_action_match_metrics.parquet", index=False
    )
    write_json(next_action_results["fold_metrics"], artifacts_dir / "next_action_fold_metrics.json")
    write_json(next_action_results["bootstrap_ci"], artifacts_dir / "next_action_bootstrap_ci.json")

    # Compact summary JSON + Markdown report.
    summary_payload = {
        "danger_10s": {
            "best_calibration_by_model": danger_results["best_calibration_by_model"],
            "bootstrap_ci": danger_results["bootstrap_ci"],
            "top_15_shap_features": shap_df.head(15).to_dict(orient="records"),
        },
        "next_action": {
            "bootstrap_ci": next_action_results["bootstrap_ci"],
        },
        "labeling": labeling_summary,
    }
    summary_path = write_json(summary_payload, artifacts_dir / "phase1_summary.json")

    md_lines = [
        "# Phase 1 Evaluation Summary",
        "",
        "## Danger-10s (Primary Binary Task, Match-Level Bootstrap 95% CI)",
        "",
        (
            "| Model | Calibration | PR-AUC [95% CI] | ROC-AUC [95% CI] "
            "| Brier [95% CI] | ECE (10-bin) | F1 [95% CI] |"
        ),
        "| :--- | :--- | :--- | :--- | :--- | :--- | :--- |",
    ]
    for model_name, cal_map in danger_results["bootstrap_ci"].items():
        for cal_name, metrics in cal_map.items():
            pr = metrics["pr_auc"]
            roc = metrics["roc_auc"]
            br = metrics["brier_score"]
            ece = metrics["ece"]
            f1 = metrics["f1"]
            md_lines.append(
                f"| {model_name} | {cal_name} "
                f"| {pr['point_estimate']:.4f} [{pr['ci_95_low']:.4f}, {pr['ci_95_high']:.4f}] "
                f"| {roc['point_estimate']:.4f} [{roc['ci_95_low']:.4f}, {roc['ci_95_high']:.4f}] "
                f"| {br['point_estimate']:.4f} [{br['ci_95_low']:.4f}, {br['ci_95_high']:.4f}] "
                f"| {ece['point_estimate']:.4f} "
                f"| {f1['point_estimate']:.4f} [{f1['ci_95_low']:.4f}, {f1['ci_95_high']:.4f}] |"
            )

    md_lines.extend(
        [
            "",
            "## Next-Action (Secondary 4-Class Task, Match-Level Bootstrap 95% CI)",
            "",
            "| Model | Macro-F1 [95% CI] | Log-Loss [95% CI] | Accuracy [95% CI] |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for model_name, metrics in next_action_results["bootstrap_ci"].items():
        mf1 = metrics["macro_f1"]
        ll = metrics["log_loss"]
        acc = metrics["accuracy"]
        md_lines.append(
            f"| {model_name} "
            f"| {mf1['point_estimate']:.4f} [{mf1['ci_95_low']:.4f}, {mf1['ci_95_high']:.4f}] "
            f"| {ll['point_estimate']:.4f} [{ll['ci_95_low']:.4f}, {ll['ci_95_high']:.4f}] "
            f"| {acc['point_estimate']:.4f} [{acc['ci_95_low']:.4f}, {acc['ci_95_high']:.4f}] |"
        )

    md_lines.extend(
        [
            "",
            "## Top 10 XGBoost SHAP Features (Danger-10s)",
            "",
            "| Rank | Feature | Mean |SHAP| | Fold Std |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    for row in shap_df.head(10).itertuples(index=False):
        md_lines.append(
            f"| {int(row.rank)} | `{row.feature}` "
            f"| {float(row.mean_abs_shap):.5f} | {float(row.std_abs_shap):.5f} |"
        )

    (artifacts_dir / "phase1_summary.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return summary_path
