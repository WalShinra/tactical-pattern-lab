"""Unit tests for Phase 3 LTO zero-team-leakage, Euro 2024 zero-leakage, and stratification."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from tactical_lab.config import Phase3Config
from tactical_lab.data import parse_match_events
from tactical_lab.features import build_causal_feature_bundle
from tactical_lab.labeling import label_dataset
from tactical_lab.models_tabular import get_phase1_baseline_specs
from tactical_lab.phase3 import (
    ALL_MODEL_NAMES,
    SEQUENCE_MODEL_NAMES,
    _fit_predict_sequence_danger,
    _fit_predict_tabular_danger,
    _fit_predict_tabular_next_action,
    build_phase3_manifest,
    compute_team_overlap_analysis,
    evaluate_stratified_euro2024_breakdown,
    run_phase3_pipeline,
)
from tactical_lab.sequence_data import build_sequence_dataset
from tactical_lab.splits import (
    WC_2022_LEAVE_TEAMS_OUT_GROUPS,
    generate_leave_teams_out_splits,
    split_internal_match_validation,
    verify_lto_split_zero_team_leakage,
)
from tests.conftest import make_sb_event


def _build_fixture_match(
    match_id: int,
    home_team: str,
    away_team: str,
    home_id: int,
    away_id: int,
) -> pd.DataFrame:
    """Build a StatsBomb-schema match with Danger-10s, Next-Action classes, and opponent events."""
    raw = []
    idx = 1
    sec = 10

    def t_str(s: int) -> str:
        return f"00:{s // 60:02d}:{s % 60:02d}.000"

    for p_num in range(1, 7):
        is_danger = (p_num % 2) == 1
        start_x = 80.0 if is_danger else 35.0
        pp = "From Counter" if p_num == 3 else "Regular Play"
        if (p_num % 2) == 1:
            tid, tname = home_id, home_team
            opp_id, opp_name = away_id, away_team
        else:
            tid, tname = away_id, away_team
            opp_id, opp_name = home_id, home_team

        raw.append(
            make_sb_event(
                index=idx,
                timestamp=t_str(sec),
                minute=sec // 60,
                second=sec % 60,
                possession=p_num,
                possession_team_id=tid,
                possession_team_name=tname,
                team_id=tid,
                team_name=tname,
                event_type="Ball Recovery",
                play_pattern=pp,
                location=[start_x - 5.0, 38.0],
            )
        )
        idx += 1
        sec += 1

        # Include an opponent defensive Pressure event in opposing team frame.
        raw.append(
            make_sb_event(
                index=idx,
                timestamp=t_str(sec),
                minute=sec // 60,
                second=sec % 60,
                possession=p_num,
                possession_team_id=tid,
                possession_team_name=tname,
                team_id=opp_id,
                team_name=opp_name,
                event_type="Pressure",
                play_pattern=pp,
                location=[120.0 - (start_x - 3.0), 80.0 - 39.0],
            )
        )
        idx += 1
        sec += 1

        raw.append(
            make_sb_event(
                index=idx,
                timestamp=t_str(sec),
                minute=sec // 60,
                second=sec % 60,
                possession=p_num,
                possession_team_id=tid,
                possession_team_name=tname,
                team_id=tid,
                team_name=tname,
                event_type="Pass",
                play_pattern=pp,
                location=[start_x, 40.0],
                end_location=[start_x + 8.0, 42.0],
                under_pressure=(p_num % 3 == 0),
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
                possession_team_id=tid,
                possession_team_name=tname,
                team_id=tid,
                team_name=tname,
                event_type="Carry",
                play_pattern=pp,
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
                    possession_team_id=tid,
                    possession_team_name=tname,
                    team_id=tid,
                    team_name=tname,
                    event_type="Shot",
                    play_pattern=pp,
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
                    possession_team_id=tid,
                    possession_team_name=tname,
                    team_id=tid,
                    team_name=tname,
                    event_type="Pass",
                    play_pattern=pp,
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
                    possession_team_id=tid,
                    possession_team_name=tname,
                    team_id=tid,
                    team_name=tname,
                    event_type="Dispossessed",
                    play_pattern=pp,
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
            possession_team_id=home_id,
            possession_team_name=home_team,
            team_id=home_id,
            team_name=home_team,
            event_type="Half End",
        )
    )
    return parse_match_events(raw, match_id=match_id)


def _make_match_row(
    match_id: int,
    competition_id: int,
    season_id: int,
    home: str,
    away: str,
    hid: int,
    aid: int,
    stage: str = "Group Stage",
) -> dict[str, object]:
    return {
        "match_id": match_id,
        "competition_id": competition_id,
        "season_id": season_id,
        "match_date": "2024-06-20" if competition_id == 55 else "2022-11-25",
        "kick_off": "18:00:00.000",
        "home_team_id": hid,
        "home_team_name": home,
        "away_team_id": aid,
        "away_team_name": away,
        "home_score": 1,
        "away_score": 0,
        "stage_name": stage,
    }


def test_lto_zero_team_overlap_home_away_and_opponent_events() -> None:
    """Verify all 4 LTO groups have zero test-team presence in train/val (home/away/opponents)."""
    groups = WC_2022_LEAVE_TEAMS_OUT_GROUPS
    group_names = sorted(groups)
    team_ids: dict[str, int] = {}
    next_tid = 100
    for gname in group_names:
        for team in groups[gname]:
            team_ids[team] = next_tid
            next_tid += 1

    rows = []
    events_by_match: dict[int, pd.DataFrame] = {}
    mid = 1001
    # Within-group matches (4 per group = 16 matches)
    for gname in group_names:
        teams = list(groups[gname])
        for i in range(0, len(teams), 2):
            h, a = teams[i], teams[i + 1]
            rows.append(_make_match_row(mid, 43, 106, h, a, team_ids[h], team_ids[a]))
            events_by_match[mid] = _build_fixture_match(mid, h, a, team_ids[h], team_ids[a])
            mid += 1

    # Cross-group knockout bridge matches (6 matches)
    bridge_pairs = [
        ("England", "France"),
        ("Argentina", "Netherlands"),
        ("Morocco", "Portugal"),
        ("Croatia", "Brazil"),
        ("Spain", "England"),
        ("Germany", "Argentina"),
    ]
    for h, a in bridge_pairs:
        rows.append(_make_match_row(mid, 43, 106, h, a, team_ids[h], team_ids[a], stage="Knockout"))
        events_by_match[mid] = _build_fixture_match(mid, h, a, team_ids[h], team_ids[a])
        mid += 1

    matches_df = pd.DataFrame(rows)
    lto_splits = generate_leave_teams_out_splits(matches_df)
    assert len(lto_splits) == 4

    for g_idx, split in enumerate(lto_splits):
        fit_ids, val_ids = split_internal_match_validation(
            match_ids=split.train_match_ids,
            internal_val_fraction=0.25,
            random_seed=42 + 100 + g_idx,
        )
        verify_lto_split_zero_team_leakage(
            split=split,
            matches_df=matches_df,
            fit_match_ids=fit_ids,
            val_match_ids=val_ids,
            events_by_match=events_by_match,
        )

        test_team_set = set(split.test_teams)
        for subset_ids in (fit_ids, val_ids):
            sub_meta = matches_df[matches_df["match_id"].isin(subset_ids)]
            assert set(sub_meta["home_team_name"]).isdisjoint(test_team_set)
            assert set(sub_meta["away_team_name"]).isdisjoint(test_team_set)
            for m_id in subset_ids:
                ev_df = events_by_match[m_id]
                # Neither possession team nor opponent defensive acting team may be a test team.
                assert set(ev_df["possession_team_name"]).isdisjoint(test_team_set)
                assert set(ev_df["team_name"]).isdisjoint(test_team_set)

        # Bridge matches involving any test team must not enter fit, val, or test.
        assert len(split.excluded_bridge_match_ids) > 0
        assert set(split.excluded_bridge_match_ids).isdisjoint(fit_ids)
        assert set(split.excluded_bridge_match_ids).isdisjoint(val_ids)
        assert set(split.excluded_bridge_match_ids).isdisjoint(split.test_match_ids)

    # Negative check: injecting a single opponent event by a held-out test team raises ValueError.
    first_split = lto_splits[0]
    corrupted_events = {k: v.copy() for k, v in events_by_match.items()}
    leaked_mid = first_split.train_match_ids[0]
    corrupted_events[leaked_mid].loc[0, "team_name"] = first_split.test_teams[0]
    with pytest.raises(ValueError, match="held-out test team events leaked"):
        verify_lto_split_zero_team_leakage(
            split=first_split,
            matches_df=matches_df,
            events_by_match=corrupted_events,
        )


def test_zero_euro2024_leakage_into_tabular_training_calibration_and_thresholds() -> None:
    """Mutating Euro 2024 test features/labels must not alter fitted models, scalers, or thr."""
    wc_pairs = [
        ("Argentina", "France", 1, 2),
        ("Spain", "Germany", 3, 4),
        ("England", "Netherlands", 5, 6),
        ("Brazil", "Croatia", 7, 8),
        ("Portugal", "Morocco", 9, 10),
        ("Belgium", "Denmark", 11, 12),
    ]
    eu_pairs = [
        ("Spain", "Italy", 3, 20),
        ("England", "Austria", 5, 21),
    ]

    wc_events = {
        100 + i: _build_fixture_match(100 + i, h, a, hid, aid)
        for i, (h, a, hid, aid) in enumerate(wc_pairs)
    }
    eu_events = {
        500 + i: _build_fixture_match(500 + i, h, a, hid, aid)
        for i, (h, a, hid, aid) in enumerate(eu_pairs)
    }

    wc_labeled = label_dataset(wc_events, horizon_seconds=10.0)
    eu_labeled = label_dataset(eu_events, horizon_seconds=10.0)

    wc_d_bundle = build_causal_feature_bundle(wc_events, wc_labeled["danger_df"], window_size=8)
    eu_d_bundle = build_causal_feature_bundle(eu_events, eu_labeled["danger_df"], window_size=8)
    wc_na_bundle = build_causal_feature_bundle(
        wc_events, wc_labeled["next_action_df"], window_size=8
    )
    eu_na_bundle = build_causal_feature_bundle(
        eu_events, eu_labeled["next_action_df"], window_size=8
    )

    wc_ids = tuple(sorted(wc_events.keys()))
    eu_ids = tuple(sorted(eu_events.keys()))
    fit_ids, val_ids = split_internal_match_validation(wc_ids, internal_val_fraction=0.33)

    wc_d_m = wc_d_bundle.meta_df["match_id"].to_numpy(dtype=np.int64)
    wc_d_y = wc_d_bundle.meta_df["danger_10s"].to_numpy(dtype=np.int64)
    fit_mask = np.isin(wc_d_m, fit_ids)
    val_mask = np.isin(wc_d_m, val_ids)

    config = Phase3Config(xgb_n_estimators=15, xgb_n_jobs=1, bootstrap_resamples=20)
    specs = get_phase1_baseline_specs(wc_d_bundle.feature_names)

    for spec in specs:
        x_wc = wc_d_bundle.tabular_df[spec.feature_columns].to_numpy(dtype=np.float64)
        x_eu_clean = eu_d_bundle.tabular_df[spec.feature_columns].to_numpy(dtype=np.float64)
        x_eu_perturbed = (x_eu_clean * 50.0) + 999.0

        res_clean = _fit_predict_tabular_danger(
            spec=spec,
            x_fit=x_wc[fit_mask],
            y_fit=wc_d_y[fit_mask],
            x_val=x_wc[val_mask],
            y_val=wc_d_y[val_mask],
            x_test=x_eu_clean,
            fit_match_ids=fit_ids,
            val_match_ids=val_ids,
            test_match_ids=eu_ids,
            seed=42,
            config=config,
        )
        res_pert = _fit_predict_tabular_danger(
            spec=spec,
            x_fit=x_wc[fit_mask],
            y_fit=wc_d_y[fit_mask],
            x_val=x_wc[val_mask],
            y_val=wc_d_y[val_mask],
            x_test=x_eu_perturbed,
            fit_match_ids=fit_ids,
            val_match_ids=val_ids,
            test_match_ids=eu_ids,
            seed=42,
            config=config,
        )

        # Fitted scalers, validation probabilities, Platt calibrators, and F1 thresholds identical.
        if spec.model_kind == "logistic":
            np.testing.assert_array_equal(
                res_clean["estimator"].named_steps["scaler"].mean_,
                res_pert["estimator"].named_steps["scaler"].mean_,
            )
            np.testing.assert_array_equal(
                res_clean["estimator"].named_steps["scaler"].scale_,
                res_pert["estimator"].named_steps["scaler"].scale_,
            )
            np.testing.assert_array_equal(
                res_clean["estimator"].named_steps["clf"].coef_,
                res_pert["estimator"].named_steps["clf"].coef_,
            )
        for cal_name in config.calibration_methods:
            assert res_clean["val_thresholds"][cal_name] == res_pert["val_thresholds"][cal_name]
            np.testing.assert_allclose(
                res_clean["val_probs"][cal_name],
                res_pert["val_probs"][cal_name],
                atol=1e-12,
            )
        assert res_clean["calibrators"]["platt"]._platt is not None
        assert res_pert["calibrators"]["platt"]._platt is not None
        np.testing.assert_array_equal(
            res_clean["calibrators"]["platt"]._platt.coef_,
            res_pert["calibrators"]["platt"]._platt.coef_,
        )

        # Attempting to include a Euro 2024 match ID inside fit or val raises ValueError.
        with pytest.raises(ValueError, match="leakage"):
            _fit_predict_tabular_danger(
                spec=spec,
                x_fit=x_wc[fit_mask],
                y_fit=wc_d_y[fit_mask],
                x_val=x_wc[val_mask],
                y_val=wc_d_y[val_mask],
                x_test=x_eu_clean,
                fit_match_ids=(*fit_ids, eu_ids[0]),
                val_match_ids=val_ids,
                test_match_ids=eu_ids,
                seed=42,
                config=config,
            )

        # Next-Action train/test disjointness guard also rejects overlapping match IDs.
        x_wc_na = wc_na_bundle.tabular_df[spec.feature_columns].to_numpy(dtype=np.float64)
        x_eu_na = eu_na_bundle.tabular_df[spec.feature_columns].to_numpy(dtype=np.float64)
        wc_na_y = wc_na_bundle.meta_df["next_action_id"].to_numpy(dtype=np.int64)
        with pytest.raises(ValueError, match="leakage"):
            _fit_predict_tabular_next_action(
                spec=spec,
                x_train=x_wc_na,
                y_train=wc_na_y,
                x_test=x_eu_na,
                train_match_ids=(*wc_ids, eu_ids[0]),
                test_match_ids=eu_ids,
                seed=42,
                config=config,
            )


def test_zero_euro2024_leakage_into_sequence_training_scaler_and_calibration() -> None:
    """Mutating Euro 2024 test tensors/targets must not alter sequence weights, scaler, or thr."""
    torch = pytest.importorskip("torch")

    wc_pairs = [
        ("Argentina", "France", 1, 2),
        ("Spain", "Germany", 3, 4),
        ("England", "Netherlands", 5, 6),
        ("Brazil", "Croatia", 7, 8),
        ("Portugal", "Morocco", 9, 10),
        ("Belgium", "Denmark", 11, 12),
    ]
    eu_pairs = [
        ("Spain", "Italy", 3, 20),
        ("England", "Austria", 5, 21),
    ]
    wc_events = {
        100 + i: _build_fixture_match(100 + i, h, a, hid, aid)
        for i, (h, a, hid, aid) in enumerate(wc_pairs)
    }
    eu_events = {
        500 + i: _build_fixture_match(500 + i, h, a, hid, aid)
        for i, (h, a, hid, aid) in enumerate(eu_pairs)
    }

    wc_labeled = label_dataset(wc_events, horizon_seconds=10.0)
    eu_labeled = label_dataset(eu_events, horizon_seconds=10.0)
    wc_seq = build_sequence_dataset(wc_events, wc_labeled["danger_df"], task="danger_10s")
    eu_seq_clean = build_sequence_dataset(eu_events, eu_labeled["danger_df"], task="danger_10s")

    # Perturb Euro 2024 continuous inputs and flip all Euro 2024 targets.
    eu_seq_pert = type(eu_seq_clean)(
        meta_df=eu_seq_clean.meta_df.copy(),
        continuous=eu_seq_clean.continuous * 25.0 + 100.0,
        categorical=eu_seq_clean.categorical.copy(),
        mask=eu_seq_clean.mask.copy(),
        targets=1 - eu_seq_clean.targets,
        match_ids=eu_seq_clean.match_ids.copy(),
        continuous_feature_names=eu_seq_clean.continuous_feature_names,
        categorical_feature_names=eu_seq_clean.categorical_feature_names,
        categorical_vocab_sizes=eu_seq_clean.categorical_vocab_sizes,
        task=eu_seq_clean.task,
        window_size=eu_seq_clean.window_size,
        window_event_indices=eu_seq_clean.window_event_indices,
    )

    wc_ids = tuple(sorted(wc_events.keys()))
    eu_ids = tuple(sorted(eu_events.keys()))
    fit_ids, val_ids = split_internal_match_validation(wc_ids, internal_val_fraction=0.33)

    config = Phase3Config(
        max_epochs=2,
        early_stopping_patience=2,
        batch_size=32,
        d_model=16,
        nhead=2,
        dim_feedforward=32,
        cnn_channels=16,
        use_amp=False,
        bootstrap_resamples=20,
    )

    for seq_name in SEQUENCE_MODEL_NAMES:
        out_clean = _fit_predict_sequence_danger(
            model_name=seq_name,
            train_dataset=wc_seq,
            fit_match_ids=fit_ids,
            val_match_ids=val_ids,
            test_dataset=eu_seq_clean,
            test_match_ids=eu_ids,
            seed=42,
            config=config,
            device="cpu",
        )
        out_pert = _fit_predict_sequence_danger(
            model_name=seq_name,
            train_dataset=wc_seq,
            fit_match_ids=fit_ids,
            val_match_ids=val_ids,
            test_dataset=eu_seq_pert,
            test_match_ids=eu_ids,
            seed=42,
            config=config,
            device="cpu",
        )

        # Scaler mean/std fitted strictly on WC 2022 fit matches.
        assert out_clean["scaler"].fit_match_ids_ == frozenset(fit_ids)
        np.testing.assert_array_equal(out_clean["scaler"].mean_, out_pert["scaler"].mean_)
        np.testing.assert_array_equal(out_clean["scaler"].std_, out_pert["scaler"].std_)

        # Model parameters bit-for-bit identical regardless of Euro 2024 perturbation.
        for k, v in out_clean["model"].state_dict().items():
            torch.testing.assert_close(v, out_pert["model"].state_dict()[k], atol=0.0, rtol=0.0)

        # Platt calibration and F1 thresholds bit-for-bit identical.
        for cal_name in config.calibration_methods:
            assert out_clean["val_thresholds"][cal_name] == out_pert["val_thresholds"][cal_name]
            np.testing.assert_allclose(
                out_clean["val_probs"][cal_name],
                out_pert["val_probs"][cal_name],
                atol=1e-12,
            )


def test_wc2022_overlap_vs_non_overlap_team_stratification() -> None:
    """Verify exact WC 2022 overlap vs non-overlap team partition and stratified metrics."""
    wc_matches_df = pd.DataFrame(
        [
            _make_match_row(1, 43, 106, "Spain", "Germany", 1, 2),
            _make_match_row(2, 43, 106, "France", "England", 3, 4),
            _make_match_row(3, 43, 106, "Argentina", "Brazil", 5, 6),
        ]
    )
    euro_matches_df = pd.DataFrame(
        [
            # Both teams in WC 2022
            _make_match_row(101, 55, 282, "Spain", "England", 1, 4),
            # One team in WC 2022 (France), one absent (Italy)
            _make_match_row(102, 55, 282, "France", "Italy", 3, 10),
            # Neither team in WC 2022 (Austria vs Georgia)
            _make_match_row(103, 55, 282, "Austria", "Georgia", 11, 12),
        ]
    )

    overlap = compute_team_overlap_analysis(wc_matches_df, euro_matches_df)
    assert overlap["wc2022_team_count"] == 6
    assert overlap["euro2024_team_count"] == 6
    assert overlap["overlapping_teams"] == ["England", "France", "Spain"]
    assert overlap["euro2024_only_teams"] == ["Austria", "Georgia", "Italy"]
    comp = overlap["euro2024_match_composition"]
    assert comp["both_teams_in_wc2022"]["match_ids"] == [101]
    assert comp["one_team_in_wc2022"]["match_ids"] == [102]
    assert comp["neither_team_in_wc2022"]["match_ids"] == [103]

    # Build deterministic Danger-10s and Next-Action meta tables with known exact performance:
    # - In-WC22 events (team_ids 1, 3, 4): perfect predictions (PR-AUC = 1.0, accuracy = 1.0).
    # - Absent-WC22 events (team_ids 10, 11, 12): imperfect predictions (accuracy = 0.5).
    d_meta = pd.DataFrame(
        [
            {"match_id": 101, "possession_team_id": 1, "danger_10s": 1},
            {"match_id": 101, "possession_team_id": 4, "danger_10s": 0},
            {"match_id": 102, "possession_team_id": 3, "danger_10s": 1},
            {"match_id": 102, "possession_team_id": 3, "danger_10s": 0},
            {"match_id": 102, "possession_team_id": 10, "danger_10s": 1},
            {"match_id": 102, "possession_team_id": 10, "danger_10s": 0},
            {"match_id": 103, "possession_team_id": 11, "danger_10s": 1},
            {"match_id": 103, "possession_team_id": 12, "danger_10s": 0},
        ]
    )
    d_probs = np.array([0.95, 0.05, 0.90, 0.10, 0.30, 0.70, 0.40, 0.60], dtype=np.float64)
    d_preds = (d_probs >= 0.5).astype(np.int64)

    na_meta = pd.DataFrame(
        [
            {"match_id": 101, "possession_team_id": 1, "next_action_id": 0},
            {"match_id": 101, "possession_team_id": 4, "next_action_id": 1},
            {"match_id": 102, "possession_team_id": 3, "next_action_id": 2},
            {"match_id": 102, "possession_team_id": 3, "next_action_id": 3},
            {"match_id": 102, "possession_team_id": 10, "next_action_id": 0},
            {"match_id": 103, "possession_team_id": 11, "next_action_id": 1},
            {"match_id": 103, "possession_team_id": 12, "next_action_id": 2},
            {"match_id": 103, "possession_team_id": 12, "next_action_id": 3},
        ]
    )
    # First 4 rows (in_wc2022): 100% accurate; last 4 rows (absent_from_wc2022): 50% accurate.
    na_probs = np.array(
        [
            [0.85, 0.05, 0.05, 0.05],
            [0.05, 0.85, 0.05, 0.05],
            [0.05, 0.05, 0.85, 0.05],
            [0.05, 0.05, 0.05, 0.85],
            [0.85, 0.05, 0.05, 0.05],  # correct (0)
            [0.05, 0.85, 0.05, 0.05],  # correct (1)
            [0.85, 0.05, 0.05, 0.05],  # wrong (true 2)
            [0.85, 0.05, 0.05, 0.05],  # wrong (true 3)
        ],
        dtype=np.float64,
    )

    strat = evaluate_stratified_euro2024_breakdown(
        team_overlap=overlap,
        euro_matches_df=euro_matches_df,
        danger_meta_df=d_meta,
        danger_model_outputs={
            "small_causal_transformer": {
                "probs": d_probs,
                "preds": d_preds,
                "threshold": 0.5,
                "calibration": "platt",
            }
        },
        na_meta_df=na_meta,
        na_model_probs={"small_causal_transformer": na_probs},
        ece_bins=10,
        bootstrap_resamples=30,
        random_seed=42,
    )

    in_stratum = strat["strata"]["in_wc2022"]
    ab_stratum = strat["strata"]["absent_from_wc2022"]

    assert in_stratum["danger_10s"]["n_samples"] == 4
    assert ab_stratum["danger_10s"]["n_samples"] == 4
    assert (
        in_stratum["danger_10s"]["n_samples"] + ab_stratum["danger_10s"]["n_samples"] == len(d_meta)
    )
    assert (
        in_stratum["danger_10s"]["models"]["small_causal_transformer"]["metrics"]["pr_auc"] == 1.0
    )
    assert (
        ab_stratum["danger_10s"]["models"]["small_causal_transformer"]["metrics"]["pr_auc"] < 0.6
    )

    assert in_stratum["next_action"]["n_samples"] == 4
    assert ab_stratum["next_action"]["n_samples"] == 4
    assert (
        in_stratum["next_action"]["models"]["small_causal_transformer"]["metrics"]["accuracy"]
        == 1.0
    )
    assert (
        ab_stratum["next_action"]["models"]["small_causal_transformer"]["metrics"]["accuracy"]
        == 0.5
    )


def test_phase3_manifest_records_115_file_hashes_and_frozen_hyperparams() -> None:
    """Verify Phase 3 manifest captures all 64 WC + 51 Euro hashes and frozen model specs."""
    config = Phase3Config()
    wc_hashes = {
        "dataset_name": "fifa_world_cup_2022",
        "competition_id": 43,
        "season_id": 106,
        "matches_file_sha256": "a" * 64,
        "match_count": 64,
        "match_events_sha256": {str(3857000 + i): f"{i:064x}" for i in range(64)},
    }
    eu_hashes = {
        "dataset_name": "uefa_euro_2024",
        "competition_id": 55,
        "season_id": 282,
        "matches_file_sha256": "b" * 64,
        "match_count": 51,
        "match_events_sha256": {str(3930000 + i): f"{i:064x}" for i in range(51)},
    }
    manifest = build_phase3_manifest(
        config=config,
        wc2022_hashes=wc_hashes,
        euro2024_hashes=eu_hashes,
    )
    assert manifest["phase"] == "phase3"
    assert manifest["data_hashes"]["total_match_files_hashed"] == 115
    assert manifest["frozen_hyperparameters"]["zero_tuning_on_test_data"] is True
    assert set(manifest["frozen_hyperparameters"]["models"].keys()) == set(ALL_MODEL_NAMES)
    assert "gpu_model" in manifest["hardware"]


def test_phase3_pipeline_end_to_end_smoke(tmp_path: Path) -> None:
    """End-to-end Phase 3 smoke test across all 5 frozen models, 4 LTO groups, and Euro 2024."""
    pytest.importorskip("torch")

    # 4 compact LTO groups (4 teams per group -> 2 within-group matches per group = 8 matches
    # + 2 bridge matches = 10 WC 2022 matches total).
    lto_groups = {
        "group_AB": ("England", "Netherlands", "Qatar", "Senegal"),
        "group_CD": ("Argentina", "Denmark", "France", "Poland"),
        "group_EF": ("Belgium", "Croatia", "Germany", "Spain"),
        "group_GH": ("Brazil", "Portugal", "Serbia", "Switzerland"),
    }
    team_ids: dict[str, int] = {}
    tid_cursor = 10
    for gname in sorted(lto_groups):
        for tname in lto_groups[gname]:
            team_ids[tname] = tid_cursor
            tid_cursor += 1
    for euro_only_team in ("Italy", "Austria", "Turkey", "Georgia"):
        team_ids[euro_only_team] = tid_cursor
        tid_cursor += 1

    wc_rows = []
    wc_events: dict[int, pd.DataFrame] = {}
    mid = 1001
    for gname in sorted(lto_groups):
        teams = lto_groups[gname]
        for i in range(0, len(teams), 2):
            h, a = teams[i], teams[i + 1]
            wc_rows.append(_make_match_row(mid, 43, 106, h, a, team_ids[h], team_ids[a]))
            wc_events[mid] = _build_fixture_match(mid, h, a, team_ids[h], team_ids[a])
            mid += 1
    # Bridge matches across groups.
    for h, a in (("Argentina", "Netherlands"), ("Spain", "England")):
        wc_rows.append(_make_match_row(mid, 43, 106, h, a, team_ids[h], team_ids[a], "Knockout"))
        wc_events[mid] = _build_fixture_match(mid, h, a, team_ids[h], team_ids[a])
        mid += 1

    euro_pairs = [
        ("Spain", "England"),
        ("Spain", "Italy"),
        ("France", "Portugal"),
        ("Netherlands", "Turkey"),
        ("Austria", "Georgia"),
        ("Germany", "Switzerland"),
    ]
    euro_rows = []
    euro_events: dict[int, pd.DataFrame] = {}
    for idx, (h, a) in enumerate(euro_pairs, start=2001):
        euro_rows.append(
            _make_match_row(idx, 55, 282, h, a, team_ids[h], team_ids[a], stage="Knockout")
        )
        euro_events[idx] = _build_fixture_match(idx, h, a, team_ids[h], team_ids[a])

    config = Phase3Config(
        raw_data_dir=tmp_path / "raw",
        artifacts_dir=tmp_path / "phase3_artifacts",
        internal_val_fraction=0.25,
        split_seed=42,
        lto_seed=42,
        seeds=[42, 43],
        bootstrap_resamples=15,
        batch_size=32,
        max_epochs=2,
        early_stopping_patience=2,
        d_model=16,
        nhead=2,
        dim_feedforward=32,
        cnn_channels=16,
        use_amp=False,
        xgb_n_estimators=10,
        xgb_n_jobs=1,
        curated_replay_count=4,
    )

    out = run_phase3_pipeline(
        config=config,
        device="cpu",
        verbose=False,
        wc_matches_df_override=pd.DataFrame(wc_rows),
        wc_events_by_match_override=wc_events,
        euro_matches_df_override=pd.DataFrame(euro_rows),
        euro_events_by_match_override=euro_events,
        lto_team_groups_override=lto_groups,
    )

    art = config.artifacts_dir
    for fname in (
        "phase3_summary.json",
        "phase3_summary.md",
        "euro2024_audit.json",
        "euro2024_stp_team_profiles.json",
        "euro2024_curated_replays.json",
        "phase3_manifest.json",
    ):
        assert (art / fname).exists(), f"Missing expected Phase 3 artifact: {fname}"

    lto = out["phase3_summary"]["leave_teams_out_wc2022"]
    assert lto["n_groups"] == 4
    assert set(lto["danger_10s"]["models"].keys()) == set(ALL_MODEL_NAMES)
    assert set(lto["next_action"]["models"].keys()) == set(ALL_MODEL_NAMES)
    for mname in ALL_MODEL_NAMES:
        assert len(lto["danger_10s"]["models"][mname]["calibrations"]["platt"]["per_group"]) == 4
        assert len(lto["next_action"]["models"][mname]["per_group"]) == 4

    eu = out["phase3_summary"]["external_transfer_euro2024"]
    assert eu["external_test_dataset"]["zero_tuning_on_test"] is True
    assert eu["team_overlap"]["overlapping_team_count"] == 7
    assert eu["team_overlap"]["euro2024_only_team_count"] == 4
    for seq_name in SEQUENCE_MODEL_NAMES:
        seq_d = eu["danger_10s"]["models"][seq_name]["calibrations"]["platt"]
        assert "ensemble_bootstrap_ci" in seq_d
        assert "seed_mean_std" in seq_d
        assert "ensemble_bootstrap_ci" in eu["next_action"]["models"][seq_name]

    # Verify STP team profiles carry WC 2022 overlap tag and curated replays include occlusion.
    team_profiles = out["euro2024_stp_team_profiles"]["team_profiles"]
    assert len(team_profiles) > 0
    assert all("in_wc2022" in tp for tp in team_profiles)

    replays = out["euro2024_curated_replays"]
    assert len(replays) == 4
    assert replays[0]["evaluation_regime"] == "external_transfer_euro2024"
    elig_events = [e for e in replays[0]["events"] if e["is_eligible_danger_event"]]
    assert len(elig_events) >= 3
    assert elig_events[0]["occlusion_attributions"] is not None
    assert elig_events[0]["descriptive_attention_weights"]["is_causal_explanation"] is False


def test_colab_phase3_notebook_structure_and_no_shutdown_cell() -> None:
    """Verify train_phase3_colab.ipynb keeps setup + zip download and has no runtime.unassign()."""
    import json

    nb_path = Path(__file__).resolve().parents[1] / "notebooks" / "train_phase3_colab.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    cells = nb["cells"]
    all_source = "\n".join("".join(c.get("source", [])) for c in cells)

    # Setup cell essentials preserved.
    assert "git clone https://github.com/WalShinra/tactical-pattern-lab.git" in all_source
    assert "%cd /content/tactical-pattern-lab" in all_source
    assert 'pip install -q -e ".[deep]"' in all_source
    assert "sys.path.insert(0, src_path)" in all_source
    assert "torch.cuda.is_available()" in all_source

    # GPU batch size and zip/download cell preserved.
    assert "batch_size=1024" in all_source
    assert "phase3_artifacts" in all_source
    assert "files.download(archive_path)" in all_source

    # Automatic runtime shutdown removed completely.
    assert "runtime.unassign" not in all_source
    assert "from google.colab import runtime" not in all_source


def test_sequence_training_seeding_cosine_lr_and_early_stopping() -> None:
    """Verify train_sequence_model keeps exact deterministic seeding, LR decay, and early stop."""
    torch = pytest.importorskip("torch")
    from tactical_lab.models_sequence import TemporalCNN1D, train_sequence_model
    from tactical_lab.sequence_data import CATEGORICAL_VOCAB_SIZES, CONTINUOUS_STEP_FEATURES

    rng = np.random.default_rng(7)
    n_fit, n_val, seq_len, c_dim = 64, 24, 8, len(CONTINUOUS_STEP_FEATURES)
    x_cont_fit = rng.normal(size=(n_fit, seq_len, c_dim)).astype(np.float32)
    x_cat_fit = np.stack(
        [
            rng.integers(1, CATEGORICAL_VOCAB_SIZES[0], size=(n_fit, seq_len)),
            rng.integers(1, CATEGORICAL_VOCAB_SIZES[1], size=(n_fit, seq_len)),
            rng.integers(1, CATEGORICAL_VOCAB_SIZES[2], size=(n_fit, seq_len)),
        ],
        axis=-1,
    ).astype(np.int64)
    mask_fit = np.ones((n_fit, seq_len), dtype=np.bool_)
    y_fit = rng.integers(0, 2, size=n_fit).astype(np.int64)

    x_cont_val = rng.normal(size=(n_val, seq_len, c_dim)).astype(np.float32)
    x_cat_val = np.stack(
        [
            rng.integers(1, CATEGORICAL_VOCAB_SIZES[0], size=(n_val, seq_len)),
            rng.integers(1, CATEGORICAL_VOCAB_SIZES[1], size=(n_val, seq_len)),
            rng.integers(1, CATEGORICAL_VOCAB_SIZES[2], size=(n_val, seq_len)),
        ],
        axis=-1,
    ).astype(np.int64)
    mask_val = np.ones((n_val, seq_len), dtype=np.bool_)
    y_val = rng.integers(0, 2, size=n_val).astype(np.int64)

    def _run_once(seed: int, patience: int, max_epochs: int) -> object:
        torch.manual_seed(seed)
        model = TemporalCNN1D(continuous_dim=c_dim, out_dim=1, channels=16, dropout=0.1)
        return train_sequence_model(
            model,
            x_cont_fit=x_cont_fit,
            x_cat_fit=x_cat_fit,
            mask_fit=mask_fit,
            y_fit=y_fit,
            x_cont_val=x_cont_val,
            x_cat_val=x_cat_val,
            mask_val=mask_val,
            y_val=y_val,
            task="danger_10s",
            seed=seed,
            batch_size=32,
            max_epochs=max_epochs,
            early_stopping_patience=patience,
            learning_rate=1e-3,
            use_amp=False,
            device="cpu",
        )

    res_a = _run_once(seed=42, patience=5, max_epochs=4)
    res_b = _run_once(seed=42, patience=5, max_epochs=4)
    assert res_a.history == res_b.history
    assert res_a.best_epoch == res_b.best_epoch
    for k, v in res_a.model.state_dict().items():
        torch.testing.assert_close(v, res_b.model.state_dict()[k], atol=0.0, rtol=0.0)

    # Verify cosine LR strictly decreases across epochs.
    lrs = [row["lr"] for row in res_a.history]
    assert len(lrs) == 4
    assert all(lrs[i] > lrs[i + 1] for i in range(len(lrs) - 1))

