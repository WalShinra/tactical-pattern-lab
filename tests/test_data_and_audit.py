"""Unit tests for StatsBomb ingestion, coordinate canonicalization, and pre-training audit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from tactical_lab.audit import (
    audit_raw_match_events,
    check_chronological_dataframe,
    run_pretraining_audit,
)
from tactical_lab.config import EURO_2024_SPEC, DatasetSpec
from tactical_lab.data import (
    compute_sha256,
    load_matches_metadata,
    parse_match_events,
    verify_statsbomb_orientation,
)
from tests.conftest import make_sb_event


def test_opponent_coordinate_flip_both_teams_and_both_halves() -> None:
    """Verify (120 - x, 80 - y) flipping for opponent events across both teams and halves."""
    raw = [
        # Period 1, Team A (100) in possession near (80, 20); Team B (200) presses at raw (41, 59)
        make_sb_event(
            index=1,
            period=1,
            timestamp="00:05:00.000",
            possession=1,
            possession_team_id=100,
            possession_team_name="Team A",
            team_id=100,
            team_name="Team A",
            event_type="Carry",
            location=[80.0, 20.0],
            end_location=[85.0, 22.0],
        ),
        make_sb_event(
            index=2,
            period=1,
            timestamp="00:05:00.500",
            possession=1,
            possession_team_id=100,
            possession_team_name="Team A",
            team_id=200,
            team_name="Team B",
            event_type="Pressure",
            location=[41.0, 59.0],
        ),
        # Period 1, Team B (200) in possession near (90, 65); Team A (100) clears at raw (29, 14)
        make_sb_event(
            index=3,
            period=1,
            timestamp="00:10:00.000",
            possession=2,
            possession_team_id=200,
            possession_team_name="Team B",
            team_id=200,
            team_name="Team B",
            event_type="Pass",
            location=[90.0, 65.0],
            end_location=[98.0, 60.0],
        ),
        make_sb_event(
            index=4,
            period=1,
            timestamp="00:10:00.400",
            possession=2,
            possession_team_id=200,
            possession_team_name="Team B",
            team_id=100,
            team_name="Team A",
            event_type="Clearance",
            location=[29.0, 14.0],
        ),
        # Period 2, Team A (100) in possession near (70, 70); Team B (200) tackles at raw (49, 11)
        make_sb_event(
            index=5,
            period=2,
            timestamp="00:02:00.000",
            possession=3,
            possession_team_id=100,
            possession_team_name="Team A",
            team_id=100,
            team_name="Team A",
            event_type="Carry",
            location=[70.0, 70.0],
            end_location=[75.0, 68.0],
        ),
        make_sb_event(
            index=6,
            period=2,
            timestamp="00:02:00.600",
            possession=3,
            possession_team_id=100,
            possession_team_name="Team A",
            team_id=200,
            team_name="Team B",
            event_type="Pressure",
            location=[49.0, 11.0],
        ),
        # Period 2, Team B (200) in possession near (100, 30); Team A (100) presses at raw (19, 51)
        make_sb_event(
            index=7,
            period=2,
            timestamp="00:08:00.000",
            possession=4,
            possession_team_id=200,
            possession_team_name="Team B",
            team_id=200,
            team_name="Team B",
            event_type="Pass",
            location=[100.0, 30.0],
            end_location=[105.0, 35.0],
        ),
        make_sb_event(
            index=8,
            period=2,
            timestamp="00:08:00.300",
            possession=4,
            possession_team_id=200,
            possession_team_name="Team B",
            team_id=100,
            team_name="Team A",
            event_type="Pass",
            location=[19.0, 51.0],
            end_location=[40.0, 40.0],
        ),
        make_sb_event(
            index=9,
            period=2,
            timestamp="00:08:00.400",
            possession=4,
            possession_team_id=200,
            possession_team_name="Team B",
            team_id=100,
            team_name="Team A",
            event_type="Pressure",
            location=[19.0, 51.0],
        ),
    ]

    df = parse_match_events(raw, match_id=1, canonicalize=True)

    # Possession team events remain unflipped.
    for idx in (1, 3, 5, 7):
        row = df.loc[df["event_index"] == idx].iloc[0]
        assert not bool(row["coords_flipped"])
        assert row["x"] == pytest.approx(row["raw_x"])
        assert row["y"] == pytest.approx(row["raw_y"])

    # Opponent events are flipped via (120 - x, 80 - y), including end_location.
    r2 = df.loc[df["event_index"] == 2].iloc[0]
    assert bool(r2["coords_flipped"])
    assert (r2["x"], r2["y"]) == pytest.approx((79.0, 21.0))

    r4 = df.loc[df["event_index"] == 4].iloc[0]
    assert bool(r4["coords_flipped"])
    assert (r4["x"], r4["y"]) == pytest.approx((91.0, 66.0))

    r6 = df.loc[df["event_index"] == 6].iloc[0]
    assert bool(r6["coords_flipped"])
    assert (r6["x"], r6["y"]) == pytest.approx((71.0, 69.0))

    r8 = df.loc[df["event_index"] == 8].iloc[0]
    assert bool(r8["coords_flipped"])
    assert (r8["x"], r8["y"]) == pytest.approx((101.0, 29.0))
    assert (r8["end_x"], r8["end_y"]) == pytest.approx((80.0, 40.0))

    # Orientation verification passes across all 4 (team, half) groups.
    orient = verify_statsbomb_orientation(df)
    assert orient["pair_count"] == 4
    assert orient["all_groups_aligned"] is True
    assert len(orient["by_team_period"]) == 4
    assert orient["median_canonical_distance"] < 5.0
    assert orient["median_raw_distance"] > 40.0


def test_chronological_ordering_and_audit_checks(tmp_path: Path) -> None:
    """Audit detects ordering errors, out-of-bounds coords, possession mismatches, and SHA-256."""
    raw = [
        make_sb_event(
            index=2,
            period=1,
            timestamp="00:00:12.000",
            possession=1,
            possession_team_id=100,
            team_id=100,
            location=[50.0, 40.0],
        ),
        # Out-of-order earlier timestamp
        make_sb_event(
            index=1,
            period=1,
            timestamp="00:00:10.000",
            possession=1,
            possession_team_id=100,
            team_id=100,
            location=[125.0, 40.0],  # out of bounds x > 120
        ),
        # Same possession ID with conflicting possession_team_id
        make_sb_event(
            index=3,
            period=1,
            timestamp="00:00:15.000",
            possession=1,
            possession_team_id=200,
            possession_team_name="Team B",
            team_id=200,
            team_name="Team B",
            location=[60.0, -2.0],  # out of bounds y < 0
        ),
    ]

    result = audit_raw_match_events(raw, match_id=99, sha256="abc", valid_team_ids={100, 200})
    assert result.chronological_order_violations == 1
    assert result.out_of_bounds_coordinates == 2
    assert result.possession_team_mismatches == 1
    assert result.duplicate_event_indices == 0

    # Parsed DataFrame is strictly sorted by (period, timestamp_ms, event_index).
    df = parse_match_events(raw, match_id=99)
    assert check_chronological_dataframe(df)
    assert df["event_index"].tolist() == [1, 2, 3]

    # End-to-end file audit with SHA-256 manifest.
    raw_dir = tmp_path / "statsbomb"
    (raw_dir / "matches" / "43").mkdir(parents=True)
    (raw_dir / "events").mkdir(parents=True)

    matches_file = raw_dir / "matches" / "43" / "106.json"
    matches_file.write_text(
        json.dumps(
            [
                {
                    "match_id": 99,
                    "match_date": "2022-12-01",
                    "home_team": {"home_team_id": 100, "home_team_name": "Team A"},
                    "away_team": {"away_team_id": 200, "away_team_name": "Team B"},
                    "home_score": 0,
                    "away_score": 0,
                }
            ]
        ),
        encoding="utf-8",
    )
    events_file = raw_dir / "events" / "99.json"
    events_file.write_text(json.dumps(raw), encoding="utf-8")

    spec = DatasetSpec(
        name="mini_test",
        competition_id=43,
        season_id=106,
        expected_matches=1,
        reserved_for_external_test=False,
    )
    report = run_pretraining_audit(spec, raw_data_dir=raw_dir, output_path=tmp_path / "audit.json")
    assert report.match_count == 1
    assert report.matches_file_sha256 == compute_sha256(matches_file)
    assert report.match_sha256_manifest["99"] == compute_sha256(events_file)
    assert (tmp_path / "audit.json").exists()


def test_euro_2024_blocked_in_phase1_by_default(tmp_path: Path) -> None:
    """UEFA Euro 2024 cannot be loaded during Phase 1 model selection without explicit override."""
    with pytest.raises(ValueError, match="reserved strictly for Phase 3 external transfer"):
        load_matches_metadata(EURO_2024_SPEC, raw_data_dir=tmp_path, allow_external_test=False)
