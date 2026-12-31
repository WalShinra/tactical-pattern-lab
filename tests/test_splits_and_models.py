"""Unit tests for match/team splits, calibration, SHAP, ECE, and match-level bootstrap."""

from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    roc_auc_score,
)

from tactical_lab.config import Phase1Config
from tactical_lab.data import parse_match_events
from tactical_lab.evaluate import (
    build_experiment_manifest,
    compute_ece_and_reliability,
    match_level_bootstrap_binary,
    match_level_bootstrap_multiclass,
)
from tactical_lab.features import build_causal_feature_bundle
from tactical_lab.labeling import label_dataset
from tactical_lab.models_tabular import (
    _build_binary_estimator,
    _build_multiclass_estimator,
    resolve_xgboost_device,
    run_danger_10s_baselines,
    run_next_action_baselines,
    save_phase1_artifacts,
)
from tactical_lab.splits import (
    WC_2022_LEAVE_TEAMS_OUT_GROUPS,
    generate_group_kfold_splits,
    generate_leave_teams_out_splits,
)
from tests.conftest import make_sb_event


def test_group_kfold_splits_zero_match_overlap() -> None:
    """Verify Group 5-Fold CV yields disjoint fit, val, and test match sets covering all games."""
    match_ids = list(range(1000, 1064))
    splits = generate_group_kfold_splits(
        match_ids=match_ids,
        n_splits=5,
        internal_val_fraction=0.2,
        random_seed=42,
    )
    assert len(splits) == 5

    all_test: list[int] = []
    for sp in splits:
        fit_set = set(sp.fit_match_ids)
        val_set = set(sp.val_match_ids)
        train_set = set(sp.train_match_ids)
        test_set = set(sp.test_match_ids)

        assert fit_set.isdisjoint(val_set)
        assert fit_set.isdisjoint(test_set)
        assert val_set.isdisjoint(test_set)
        assert train_set.isdisjoint(test_set)
        assert fit_set | val_set == train_set
        assert train_set | test_set == set(match_ids)
        all_test.extend(sp.test_match_ids)

    assert sorted(all_test) == match_ids


def test_leave_teams_out_splits_zero_team_and_match_overlap() -> None:
    """Verify Leave-Teams-Out splits exclude ALL matches with test teams from training."""
    # Construct a schedule covering all 32 WC 2022 teams including internal and cross-group games.
    groups = WC_2022_LEAVE_TEAMS_OUT_GROUPS
    assert len(groups) == 4
    for gteams in groups.values():
        assert 6 <= len(gteams) <= 8

    rows = []
    mid = 1
    group_names = sorted(groups)
    # Within-group matches
    for gname in group_names:
        teams = list(groups[gname])
        for i in range(0, len(teams), 2):
            rows.append(
                {
                    "match_id": mid,
                    "home_team_name": teams[i],
                    "away_team_name": teams[i + 1],
                }
            )
            mid += 1
    # Cross-group bridge matches
    for idx in range(len(group_names) - 1):
        rows.append(
            {
                "match_id": mid,
                "home_team_name": groups[group_names[idx]][0],
                "away_team_name": groups[group_names[idx + 1]][0],
            }
        )
        mid += 1

    matches_df = pd.DataFrame(rows)
    lto_splits = generate_leave_teams_out_splits(matches_df)
    assert len(lto_splits) == 4

    for sp in lto_splits:
        test_teams = set(sp.test_teams)
        train_matches = matches_df[matches_df["match_id"].isin(sp.train_match_ids)]
        test_matches = matches_df[matches_df["match_id"].isin(sp.test_match_ids)]

        train_teams = set(train_matches["home_team_name"]) | set(train_matches["away_team_name"])
        observed_test_teams = set(test_matches["home_team_name"]) | set(
            test_matches["away_team_name"]
        )

        # Strict zero team overlap and zero match overlap.
        assert train_teams.isdisjoint(test_teams)
        assert train_teams.isdisjoint(observed_test_teams)
        assert set(sp.train_match_ids).isdisjoint(sp.test_match_ids)
        assert len(sp.test_match_ids) > 0
        assert len(sp.train_match_ids) > 0


def test_ece_10_equal_width_bins_and_bootstrap_ci() -> None:
    """Verify 10-bin ECE calculation and match-level bootstrap confidence interval bounds."""
    y_true = np.array([0, 0, 0, 1, 0, 1, 1, 1, 0, 1, 1, 0], dtype=np.int64)
    y_prob = np.array([0.05, 0.1, 0.2, 0.85, 0.15, 0.9, 0.75, 0.95, 0.3, 0.65, 0.8, 0.25])
    match_ids = np.array([1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3], dtype=np.int64)

    ece, bins = compute_ece_and_reliability(y_true, y_prob, n_bins=10)
    assert len(bins) == 10
    assert sum(b["count"] for b in bins) == len(y_true)
    assert 0.0 <= ece <= 1.0

    ci = match_level_bootstrap_binary(
        match_ids=match_ids,
        y_true=y_true,
        y_prob=y_prob,
        y_pred_binary=(y_prob >= 0.5).astype(np.int64),
        n_resamples=50,
        ece_bins=10,
        random_seed=42,
    )
    for metric in ("pr_auc", "roc_auc", "brier_score", "ece", "f1"):
        assert ci[metric]["ci_95_low"] <= ci[metric]["ci_95_high"]


def _build_minimal_match_events(match_id: int) -> pd.DataFrame:
    """Build a small fixture match with all 4 Next-Action classes and both Danger-10s classes."""
    raw = []
    idx = 1
    sec = 10

    def t_str(s: int) -> str:
        return f"00:{s // 60:02d}:{s % 60:02d}.000"

    # 6 possessions per match covering Danger=1, Danger=0, Pass, Carry, Shot, Turnover.
    for p_num in range(1, 7):
        is_danger = (p_num % 2) == 1
        start_x = 82.0 if is_danger else 35.0

        raw.append(
            make_sb_event(
                index=idx,
                timestamp=t_str(sec),
                minute=sec // 60,
                second=sec % 60,
                possession=p_num,
                event_type="Pass",
                location=[start_x, 40.0],
                end_location=[start_x + 8.0, 42.0],
            )
        )
        idx += 1
        sec += 2
        raw.append(
            make_sb_event(
                index=idx,
                timestamp=t_str(sec),
                minute=sec // 60,
                second=sec % 60,
                possession=p_num,
                event_type="Carry",
                location=[start_x + 8.0, 42.0],
                end_location=[105.0 if is_danger else start_x + 12.0, 40.0],
            )
        )
        idx += 1
        sec += 2
        if is_danger:
            raw.append(
                make_sb_event(
                    index=idx,
                    timestamp=t_str(sec),
                    minute=sec // 60,
                    second=sec % 60,
                    possession=p_num,
                    event_type="Shot",
                    location=[105.0, 40.0],
                    shot_type="Open Play",
                    shot_outcome="Saved",
                )
            )
            idx += 1
            sec += 3
        else:
            raw.append(
                make_sb_event(
                    index=idx,
                    timestamp=t_str(sec),
                    minute=sec // 60,
                    second=sec % 60,
                    possession=p_num,
                    event_type="Pass",
                    location=[start_x + 12.0, 40.0],
                    end_location=[start_x + 15.0, 45.0],
                )
            )
            idx += 1
            sec += 2
            raw.append(
                make_sb_event(
                    index=idx,
                    timestamp=t_str(sec),
                    minute=sec // 60,
                    second=sec % 60,
                    possession=p_num,
                    event_type="Dispossessed",
                    location=[start_x + 15.0, 45.0],
                )
            )
            idx += 1
            sec += 3

    raw.append(
        make_sb_event(
            index=idx,
            timestamp="00:45:00.000",
            minute=45,
            second=0,
            possession=7,
            event_type="Half End",
        )
    )
    return parse_match_events(raw, match_id=match_id)


def test_phase1_baselines_calibration_shap_and_artifacts_smoke(tmp_path: Path) -> None:
    """End-to-end smoke test of all 3 baselines, calibration, SHAP, bootstrap, and artifact save."""
    events_by_match = {mid: _build_minimal_match_events(mid) for mid in range(1, 11)}
    labeled = label_dataset(events_by_match, horizon_seconds=10.0)

    danger_bundle = build_causal_feature_bundle(
        events_by_match, labeled["danger_df"], window_size=8
    )
    na_bundle = build_causal_feature_bundle(
        events_by_match, labeled["next_action_df"], window_size=8
    )

    config = Phase1Config(
        raw_data_dir=tmp_path / "raw",
        artifacts_dir=tmp_path / "artifacts",
        n_splits=5,
        internal_val_fraction=0.25,
        bootstrap_resamples=30,
        random_seed=42,
        xgb_n_estimators=20,
        xgb_n_jobs=1,
    )
    splits = generate_group_kfold_splits(
        match_ids=list(events_by_match.keys()),
        n_splits=config.n_splits,
        internal_val_fraction=config.internal_val_fraction,
        random_seed=config.random_seed,
    )

    danger_res = run_danger_10s_baselines(danger_bundle, config=config, splits=splits)
    na_res = run_next_action_baselines(na_bundle, config=config, splits=splits)

    assert set(danger_res["bootstrap_ci"].keys()) == {
        "last_state_spatial",
        "logistic_k8",
        "xgboost_k8",
    }
    for model_name in ("last_state_spatial", "logistic_k8", "xgboost_k8"):
        assert set(danger_res["bootstrap_ci"][model_name].keys()) == {"raw", "platt", "isotonic"}
        assert len(danger_res["calibration_curves"][model_name]["platt"]) == 10

    assert len(danger_res["shap_importance"]) == len(danger_bundle.feature_names)
    assert set(na_res["bootstrap_ci"].keys()) == {
        "last_state_spatial",
        "logistic_k8",
        "xgboost_k8",
    }

    manifest = build_experiment_manifest(
        config=config,
        matches_file_sha256="dummy_matches_sha",
        match_sha256_manifest={str(m): f"sha_{m}" for m in events_by_match},
    )
    summary_path = save_phase1_artifacts(
        artifacts_dir=config.artifacts_dir,
        danger_results=danger_res,
        next_action_results=na_res,
        labeling_summary={
            "danger_audit": labeled["danger_audit"],
            "danger_distribution": labeled["danger_distribution"],
            "next_action_audit": labeled["next_action_audit"],
            "next_action_distribution": labeled["next_action_distribution"],
            "transition_matrix": labeled["transition_matrix"],
        },
        experiment_manifest=manifest,
    )
    assert summary_path.exists()
    assert (config.artifacts_dir / "phase1_summary.md").exists()
    assert (config.artifacts_dir / "experiment_manifest.json").exists()
    assert (config.artifacts_dir / "shap_importance_danger_10s.csv").exists()
    assert (config.artifacts_dir / "danger_10s_oof_predictions.parquet").exists()
    assert (config.artifacts_dir / "next_action_oof_predictions.parquet").exists()


def test_xgboost_device_resolution_cuda_and_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify XGBoost uses tree_method='hist' and auto-selects cuda/cpu via torch.cuda."""
    fake_torch_cuda = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_cuda)
    assert resolve_xgboost_device() == "cuda"
    bin_cuda = _build_binary_estimator("xgboost", random_seed=42)
    mc_cuda = _build_multiclass_estimator("xgboost", n_classes=4, random_seed=42)
    assert bin_cuda.get_params()["tree_method"] == "hist"
    assert bin_cuda.get_params()["device"] == "cuda"
    assert mc_cuda.get_params()["tree_method"] == "hist"
    assert mc_cuda.get_params()["device"] == "cuda"

    # Explicit CPU override always forces CPU even when CUDA is available.
    assert resolve_xgboost_device("cpu") == "cpu"
    bin_cpu_override = _build_binary_estimator("xgboost", random_seed=42, device="cpu")
    assert bin_cpu_override.get_params()["device"] == "cpu"

    # Clean CPU fallback when CUDA is unavailable.
    fake_torch_cpu = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False)
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch_cpu)
    assert resolve_xgboost_device() == "cpu"
    assert _build_binary_estimator("xgboost", random_seed=42).get_params()["device"] == "cpu"


def test_parallel_bootstrap_exact_match_and_determinism() -> None:
    """Verify accelerated parallel match-level bootstrap matches reference sklearn loop exactly."""
    rng = np.random.default_rng(123)
    n_rows = 600
    match_ids = rng.integers(10, 22, size=n_rows, dtype=np.int64)
    y_bin = rng.binomial(1, 0.15, size=n_rows).astype(np.int64)
    # Include tied probabilities to exercise tie-grouping branch alongside untied floats.
    p_tied = np.round(rng.uniform(0.01, 0.99, size=n_rows), 2)
    b_tied = (p_tied >= 0.5).astype(np.int64)

    fast_1 = match_level_bootstrap_binary(
        match_ids, y_bin, p_tied, b_tied, n_resamples=80, ece_bins=10, random_seed=42, n_jobs=1
    )
    fast_4 = match_level_bootstrap_binary(
        match_ids, y_bin, p_tied, b_tied, n_resamples=80, ece_bins=10, random_seed=42, n_jobs=4
    )
    assert fast_1 == fast_4

    # Reference sklearn loop with exact same RNG seed.
    uniq = np.array(sorted(set(match_ids.tolist())), dtype=np.int64)
    p_clip = np.clip(p_tied.astype(np.float64), 1e-7, 1.0 - 1e-7)
    pm_y = [y_bin[match_ids == u] for u in uniq]
    pm_p = [p_clip[match_ids == u] for u in uniq]
    pm_b = [b_tied[match_ids == u] for u in uniq]
    ref_rng = np.random.default_rng(42)
    ref_bin: dict[str, list[float]] = {
        k: [] for k in ("pr_auc", "roc_auc", "brier_score", "ece", "f1")
    }
    for _ in range(80):
        chosen = ref_rng.integers(0, len(uniq), size=len(uniq))
        yb = np.concatenate([pm_y[i] for i in chosen])
        pb = np.concatenate([pm_p[i] for i in chosen])
        bb = np.concatenate([pm_b[i] for i in chosen])
        if int(np.sum(yb)) > 0:
            ref_bin["pr_auc"].append(float(average_precision_score(yb, pb)))
        if 0 < int(np.sum(yb)) < len(yb):
            ref_bin["roc_auc"].append(float(roc_auc_score(yb, pb)))
        ref_bin["brier_score"].append(float(brier_score_loss(yb, pb)))
        ref_bin["ece"].append(compute_ece_and_reliability(yb, pb, n_bins=10)[0])
        ref_bin["f1"].append(float(f1_score(yb, bb, zero_division=0)))

    for metric, vals in ref_bin.items():
        arr = np.asarray(vals, dtype=np.float64)
        assert fast_4[metric]["n_valid_resamples"] == len(arr)
        assert abs(fast_4[metric]["bootstrap_mean"] - round(float(np.mean(arr)), 6)) <= 1e-6
        assert abs(fast_4[metric]["ci_95_low"] - round(float(np.percentile(arr, 2.5)), 6)) <= 1e-6
        assert abs(fast_4[metric]["ci_95_high"] - round(float(np.percentile(arr, 97.5)), 6)) <= 1e-6

    # Multiclass bootstrap exactness and determinism.
    y_mc = rng.integers(0, 4, size=n_rows, dtype=np.int64)
    p_mc = rng.dirichlet([1.0, 1.0, 1.0, 1.0], size=n_rows)
    fast_mc = match_level_bootstrap_multiclass(
        match_ids, y_mc, p_mc, n_resamples=80, random_seed=42
    )
    pm_ymc = [y_mc[match_ids == u] for u in uniq]
    pm_pmc = [p_mc[match_ids == u] for u in uniq]
    ref_rng_mc = np.random.default_rng(42)
    ref_mc: dict[str, list[float]] = {k: [] for k in ("macro_f1", "log_loss", "accuracy")}
    for _ in range(80):
        chosen = ref_rng_mc.integers(0, len(uniq), size=len(uniq))
        yb = np.concatenate([pm_ymc[i] for i in chosen])
        pb = np.concatenate([pm_pmc[i] for i in chosen], axis=0)
        pred = np.argmax(pb, axis=1)
        ref_mc["macro_f1"].append(
            float(f1_score(yb, pred, labels=[0, 1, 2, 3], average="macro", zero_division=0))
        )
        ref_mc["log_loss"].append(float(log_loss(yb, pb, labels=[0, 1, 2, 3])))
        ref_mc["accuracy"].append(float(accuracy_score(yb, pred)))

    for metric, vals in ref_mc.items():
        arr = np.asarray(vals, dtype=np.float64)
        assert fast_mc[metric]["n_valid_resamples"] == len(arr)
        assert abs(fast_mc[metric]["bootstrap_mean"] - round(float(np.mean(arr)), 6)) <= 1e-6
        ci_lo = round(float(np.percentile(arr, 2.5)), 6)
        ci_hi = round(float(np.percentile(arr, 97.5)), 6)
        assert abs(fast_mc[metric]["ci_95_low"] - ci_lo) <= 1e-6
        assert abs(fast_mc[metric]["ci_95_high"] - ci_hi) <= 1e-6

