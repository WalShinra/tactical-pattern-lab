"""Validation tests for StatsBomb 360 curated replay artifacts and coordinate alignment."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
from scripts.fetch_360_replays import convert_360_frame, transform_xy

REPO_ROOT = Path(__file__).resolve().parents[1]

DATASETS = [
    (
        "wc2022",
        REPO_ROOT / "results" / "phase2" / "curated_replays.json",
        REPO_ROOT / "results" / "phase2" / "curated_replays_360.json",
        20,
    ),
    (
        "euro2024",
        REPO_ROOT / "results" / "phase3" / "euro2024_curated_replays.json",
        REPO_ROOT / "results" / "phase3" / "euro2024_curated_replays_360.json",
        10,
    ),
]


def test_transform_xy_possession_and_opponent() -> None:
    assert transform_xy(80.0, 25.0, flip=False) == (80.0, 25.0)
    assert transform_xy(40.0, 55.0, flip=True) == (80.0, 25.0)
    with pytest.raises(ValueError):
        transform_xy(float("nan"), 10.0, flip=False)


def test_convert_360_frame_flips_opponent_coordinates_and_teammate_flag() -> None:
    raw_frame = {
        "visible_area": [0.0, 0.0, 60.0, 0.0, 60.0, 80.0, 0.0, 80.0],
        "freeze_frame": [
            {"location": [18.2, 44.9], "teammate": True, "actor": True, "keeper": False},
            {"location": [7.8, 42.8], "teammate": True, "actor": False, "keeper": True},
            {"location": [21.5, 47.6], "teammate": False, "actor": False, "keeper": False},
        ],
    }
    # Opponent defensive event (is_possession_team=False) canonicalized to (101.8, 35.1)
    compact, actor_dist, was_mirror = convert_360_frame(
        raw_frame,
        is_possession_team=False,
        event_type="Pressure",
        event_x=101.8,
        event_y=35.1,
    )
    assert was_mirror is False
    assert actor_dist is not None and actor_dist < 0.05
    assert compact["va"][0] == [120.0, 80.0]
    # Actor was defending team -> canonical teammate_01 must be 0
    assert compact["ff"][0] == [101.8, 35.1, 0, 1, 0]
    # Defending keeper at x=112.2 -> canonical teammate_01 must be 0, keeper_01=1
    assert compact["ff"][1] == [112.2, 37.2, 0, 0, 1]
    # Attacking ball-carrier -> canonical teammate_01 must be 1
    assert compact["ff"][2] == [98.5, 32.4, 1, 0, 0]


@pytest.mark.parametrize("dataset_name,replays_path,frames_path,expected_replays", DATASETS)
def test_360_artifact_schema_bounds_and_alignment(
    dataset_name: str,
    replays_path: Path,
    frames_path: Path,
    expected_replays: int,
) -> None:
    assert replays_path.exists(), f"Missing curated replays file: {replays_path}"
    assert frames_path.exists(), f"Missing 360 artifact file: {frames_path}"

    replays = json.loads(replays_path.read_text(encoding="utf-8"))
    artifact = json.loads(frames_path.read_text(encoding="utf-8"))

    assert len(replays) == expected_replays
    assert artifact["dataset"] == dataset_name
    assert artifact["coordinate_frame"] == "possession_team_id_attacking_toward_x120"

    frames = artifact["frames"]
    players = artifact["players"]
    uuids = artifact["uuids"]
    coverage = artifact["coverage"]

    total_events = 0
    matched_events = 0
    actor_within_2_5 = 0
    actor_checked = 0
    keeper_checked = 0

    for replay in replays:
        match_id = int(replay["match"]["match_id"])
        for ev in replay["events"]:
            total_events += 1
            key = f"{match_id}:{int(ev['event_index'])}"
            assert key in frames, f"Missing event key {key} in 360 frames map"
            assert key in players, f"Missing event key {key} in 360 players map"
            assert key in uuids and isinstance(uuids[key], str) and len(uuids[key]) >= 8

            frame = frames[key]
            if frame is None:
                continue

            matched_events += 1
            assert set(frame.keys()) == {"va", "ff"}
            assert isinstance(frame["va"], list)
            assert isinstance(frame["ff"], list)

            for pt in frame["va"]:
                assert len(pt) == 2
                vx, vy = float(pt[0]), float(pt[1])
                assert math.isfinite(vx) and math.isfinite(vy)
                assert -5.0 <= vx <= 125.0, f"va x out of bounds at {key}: {vx}"
                assert -5.0 <= vy <= 85.0, f"va y out of bounds at {key}: {vy}"

            actors: list[tuple[float, float]] = []
            for p in frame["ff"]:
                assert len(p) == 5
                px, py, tm, act, gk = p
                assert math.isfinite(float(px)) and math.isfinite(float(py))
                assert -10.0 <= float(px) <= 130.0, f"ff x out of bounds at {key}: {px}"
                assert -10.0 <= float(py) <= 90.0, f"ff y out of bounds at {key}: {py}"
                assert tm in (0, 1)
                assert act in (0, 1)
                assert gk in (0, 1)

                if act == 1:
                    actors.append((float(px), float(py)))
                if gk == 1 and abs(float(px) - 60.0) > 15.0:
                    keeper_checked += 1
                    expected_tm = 1 if float(px) < 60.0 else 0
                    assert tm == expected_tm, (
                        f"GK team mismatch at {key}: x={px}, tm={tm}, expected={expected_tm}"
                    )

            if actors and ev["x"] is not None and ev["y"] is not None:
                actor_checked += 1
                ax, ay = actors[0]
                ex, ey = float(ev["x"]), float(ev["y"])
                dist = math.hypot(ax - ex, ay - ey)
                mirror_dist = math.hypot((120.0 - ax) - ex, (80.0 - ay) - ey)
                # Aligned actor must never be closer to the opposite mirrored pitch end
                assert dist <= mirror_dist + 0.25, (
                    f"Actor appears unflipped at {key}: dist={dist:.2f} vs mirror={mirror_dist:.2f}"
                )
                assert dist <= 12.0, f"Actor too far from event at {key}: dist={dist:.2f}"
                if dist <= 2.5:
                    actor_within_2_5 += 1

    assert coverage["total_events"] == total_events
    assert coverage["matched_frames"] == matched_events
    assert coverage["missing_frames"] == total_events - matched_events
    assert matched_events > 0
    assert keeper_checked > 0
    # Over 95% of all matched 360 frames have exact actor proximity <= 2.5 yards
    assert actor_checked > 0
    assert (actor_within_2_5 / actor_checked) >= 0.95
    assert coverage["max_standard_actor_error_yards"] <= 2.5
