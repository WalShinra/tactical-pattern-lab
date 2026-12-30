"""Unit tests for match/team splits, calibration, SHAP, ECE, and match-level bootstrap."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from tactical_lab.config import Phase1Config
from tactical_lab.data import parse_match_events
from tactical_lab.evaluate import (
    build_experiment_manifest,
    compute_ece_and_reliability,
    match_level_bootstrap_binary,
)
from tactical_lab.features import build_causal_feature_bundle
from tactical_lab.labeling import label_dataset
from tactical_lab.models_tabular import (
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
