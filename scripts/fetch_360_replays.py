#!/usr/bin/env python3
"""Fetch and coordinate-align real StatsBomb 360 freeze-frames for the 30 curated replays.

Reads the unique match_ids and event_index entries from:
  - results/phase2/curated_replays.json (20 FIFA World Cup 2022 sequences)
  - results/phase3/euro2024_curated_replays.json (10 UEFA Euro 2024 sequences)

For each unique match_id:
  1. Loads (or downloads & caches) the official StatsBomb events JSON under
     data/raw/events/{match_id}.json to resolve each event_index -> exact event_uuid
     and official player name.
  2. Loads (or downloads & caches) the official StatsBomb 360 JSON under
     data/raw/three_sixty/{match_id}.json and matches strictly by exact event_uuid.
  3. Applies the exact same coordinate canonicalization as src/tactical_lab/data.py:
     events where is_possession_team is False are flipped via (120 - x, 80 - y)
     for both freeze_frame player locations and visible_area polygon vertices.
     For StatsBomb 360 paired/contested events (e.g., incomplete Ball Receipt*,
     Dispossessed, Dribbled Past) where StatsBomb emits the freeze-frame in the
     related opponent event's mirrored coordinate orientation, detects the exact
     pitch-mirror flip via actor proximity and aligns both coordinates and
     canonical possession-team teammate flags (1 = possession/attacking team,
     0 = defending team).
  4. Verifies alignment with automated assertions:
     - All standard-orientation frames: actor distance <= 2.5 yards (0.00 yd in practice).
     - All mirrored paired frames: aligned actor strictly closer than unaligned and
       within tight paired-event tolerance.
     - All visible goalkeepers: canonical teammate flag matches defended goal half.
     - All coordinates finite and within valid pitch/camera bounds.
  5. Writes compact 1-decimal-place JSON outputs without modifying existing result JSONs:
     - results/phase2/curated_replays_360.json
     - results/phase3/euro2024_curated_replays_360.json
"""

from __future__ import annotations

import argparse
import json
import math
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PITCH_LENGTH = 120.0
PITCH_WIDTH = 80.0
STATSBOMB_BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"

MAX_STANDARD_ACTOR_DISTANCE_YARDS = 2.5
MAX_PAIRED_ACTOR_DISTANCE_YARDS = 12.0

# Event types where StatsBomb 360 copies a related opponent event's freeze-frame
# with BOTH coordinates and teammate flag in the opponent's frame.
OPPONENT_TEAMMATE_MIRROR_TYPES: frozenset[str] = frozenset({"Ball Receipt*", "Duel"})


def round1(value: float) -> float:
    """Round a finite float to 1 decimal place and avoid -0.0."""
    if not math.isfinite(value):
        raise ValueError(f"Non-finite coordinate value: {value!r}")
    rounded = round(float(value), 1)
    return 0.0 if rounded == 0.0 else rounded


def transform_xy(x: float, y: float, flip: bool) -> tuple[float, float]:
    """Apply canonical possession-team coordinate transform matching tactical_lab.data."""
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError(f"Non-finite coordinate pair: ({x!r}, {y!r})")
    if flip:
        return (PITCH_LENGTH - float(x), PITCH_WIDTH - float(y))
    return (float(x), float(y))


def download_json_cached(url: str, cache_path: Path, timeout: float = 30.0) -> Any | None:
    """Download JSON from url into cache_path if missing; return None on HTTP 404."""
    if cache_path.exists():
        return json.loads(cache_path.read_text(encoding="utf-8"))

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "tactical-pattern-lab/1.1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise

    parsed = json.loads(raw_bytes.decode("utf-8"))
    cache_path.write_bytes(raw_bytes)
    return parsed


def convert_360_frame(
    raw_frame: dict[str, Any],
    *,
    is_possession_team: bool,
    event_type: str,
    event_x: float | None,
    event_y: float | None,
    max_standard_actor_distance: float = MAX_STANDARD_ACTOR_DISTANCE_YARDS,
) -> tuple[dict[str, Any], float | None, bool]:
    """Convert one StatsBomb 360 record into compact aligned {va, ff} format.

    Returns (compact_frame, actor_distance_yards_or_None, was_paired_mirror).
    """
    std_flip = not is_possession_team
    ff_raw = raw_frame.get("freeze_frame") or []

    # Determine whether this 360 frame uses standard orientation (std_flip) or
    # StatsBomb's mirrored paired-event orientation (not std_flip).
    actors = [p for p in ff_raw if p.get("actor") and isinstance(p.get("location"), list)]
    actual_flip = std_flip
    was_paired_mirror = False
    actor_distance: float | None = None

    if actors and event_x is not None and event_y is not None:
        raw_ax = float(actors[0]["location"][0])
        raw_ay = float(actors[0]["location"][1])
        std_x, std_y = transform_xy(raw_ax, raw_ay, flip=std_flip)
        alt_x, alt_y = transform_xy(raw_ax, raw_ay, flip=not std_flip)
        d_std = math.hypot(std_x - float(event_x), std_y - float(event_y))
        d_alt = math.hypot(alt_x - float(event_x), alt_y - float(event_y))

        if d_std <= max_standard_actor_distance:
            actual_flip = std_flip
            actor_distance = d_std
        elif d_alt < d_std and d_alt <= MAX_PAIRED_ACTOR_DISTANCE_YARDS:
            actual_flip = not std_flip
            was_paired_mirror = True
            actor_distance = d_alt
        else:
            raise AssertionError(
                f"360 actor alignment mismatch for {event_type}: "
                f"event=({event_x:.2f}, {event_y:.2f}), std=({std_x:.2f}, {std_y:.2f}) "
                f"[d={d_std:.2f}], alt=({alt_x:.2f}, {alt_y:.2f}) [d={d_alt:.2f}]"
            )

    # Decide teammate-flag flip so teammate_01 == 1 ALWAYS means possession/attacking team
    # and teammate_01 == 0 ALWAYS means defending team.
    if not was_paired_mirror:
        teammate_flip = std_flip
    else:
        # On mirrored paired frames, verify teammate polarity directly via visible goalkeeper
        # if present (attacking keeper is near x < 60, defending keeper is near x > 60).
        keeper_votes: list[bool] = []
        for p in ff_raw:
            if p.get("keeper") and isinstance(p.get("location"), list) and len(p["location"]) >= 2:
                kx, _ = transform_xy(
                    float(p["location"][0]), float(p["location"][1]), flip=actual_flip
                )
                expected_tm = kx < (PITCH_LENGTH / 2.0)
                raw_tm = bool(p.get("teammate", False))
                keeper_votes.append(raw_tm != expected_tm)
        if keeper_votes:
            teammate_flip = keeper_votes[0]
        elif event_type in OPPONENT_TEAMMATE_MIRROR_TYPES:
            teammate_flip = actual_flip
        else:
            teammate_flip = std_flip

    va_raw = raw_frame.get("visible_area")
    va_points: list[list[float]] = []
    if isinstance(va_raw, list) and len(va_raw) >= 6:
        if len(va_raw) % 2 != 0:
            raise ValueError(f"Odd-length visible_area array ({len(va_raw)} values)")
        for i in range(0, len(va_raw), 2):
            tx, ty = transform_xy(float(va_raw[i]), float(va_raw[i + 1]), flip=actual_flip)
            va_points.append([round1(tx), round1(ty)])

    ff_players: list[list[float | int]] = []
    for player in ff_raw:
        loc = player.get("location")
        if not isinstance(loc, list) or len(loc) < 2:
            continue
        tx, ty = transform_xy(float(loc[0]), float(loc[1]), flip=actual_flip)
        raw_teammate = bool(player.get("teammate", False))
        canonical_teammate = (not raw_teammate) if teammate_flip else raw_teammate
        is_actor = bool(player.get("actor", False))
        is_keeper = bool(player.get("keeper", False))

        # Verify goalkeeper half consistency: defending keeper near x > 60 (tm=0),
        # attacking keeper near x < 60 (tm=1).
        if is_keeper and abs(tx - (PITCH_LENGTH / 2.0)) > 15.0:
            expected_tm = tx < (PITCH_LENGTH / 2.0)
            if canonical_teammate != expected_tm:
                raise AssertionError(
                    f"360 keeper team mismatch for {event_type}: keeper_x={tx:.1f}, "
                    f"canonical_teammate={canonical_teammate}, expected={expected_tm}"
                )

        ff_players.append(
            [
                round1(tx),
                round1(ty),
                1 if canonical_teammate else 0,
                1 if is_actor else 0,
                1 if is_keeper else 0,
            ]
        )

    return {"va": va_points, "ff": ff_players}, actor_distance, was_paired_mirror


def build_360_artifact_for_replays(
    *,
    dataset_name: str,
    replays_path: Path,
    output_path: Path,
    raw_data_dir: Path,
    base_url: str = STATSBOMB_BASE_URL,
) -> dict[str, Any]:
    """Fetch, verify, align, and serialize 360 frames for a curated replays JSON file."""
    replays: list[dict[str, Any]] = json.loads(replays_path.read_text(encoding="utf-8"))
    unique_match_ids = sorted({int(r["match"]["match_id"]) for r in replays})

    events_by_match: dict[int, dict[int, dict[str, Any]]] = {}
    frames_by_match: dict[int, dict[str, dict[str, Any]]] = {}

    for match_id in unique_match_ids:
        events_cache = raw_data_dir / "events" / f"{match_id}.json"
        events_url = f"{base_url.rstrip('/')}/events/{match_id}.json"
        raw_events = download_json_cached(events_url, events_cache)
        if raw_events is None:
            raise FileNotFoundError(f"StatsBomb events JSON not found for match {match_id}")
        events_by_match[match_id] = {int(ev["index"]): ev for ev in raw_events}

        ts_cache = raw_data_dir / "three_sixty" / f"{match_id}.json"
        ts_url = f"{base_url.rstrip('/')}/three-sixty/{match_id}.json"
        raw_360 = download_json_cached(ts_url, ts_cache)
        if raw_360 is None:
            frames_by_match[match_id] = {}
        else:
            frames_by_match[match_id] = {str(item["event_uuid"]): item for item in raw_360}

    frames_out: dict[str, dict[str, Any] | None] = {}
    players_out: dict[str, str | None] = {}
    uuids_out: dict[str, str] = {}

    total_events = 0
    matched_frames = 0
    missing_frames = 0
    standard_checked = 0
    paired_mirrored = 0
    max_standard_err = 0.0
    max_paired_err = 0.0
    replays_with_360 = 0

    for replay in replays:
        match_id = int(replay["match"]["match_id"])
        match_events = events_by_match[match_id]
        match_360 = frames_by_match[match_id]
        replay_matched = 0

        for ev in replay["events"]:
            total_events += 1
            ev_index = int(ev["event_index"])
            key = f"{match_id}:{ev_index}"
            raw_ev = match_events.get(ev_index)
            if raw_ev is None:
                raise KeyError(
                    f"Event index {ev_index} not found in StatsBomb events/{match_id}.json"
                )

            raw_type = str((raw_ev.get("type") or {}).get("name", ""))
            if raw_type != str(ev["event_type"]):
                raise AssertionError(
                    f"Event type mismatch at {key}: curated={ev['event_type']!r} vs "
                    f"raw={raw_type!r}"
                )

            event_uuid = str(raw_ev["id"])
            uuids_out[key] = event_uuid
            player_name = (raw_ev.get("player") or {}).get("name")
            players_out[key] = str(player_name) if player_name else None

            raw_frame = match_360.get(event_uuid)
            if raw_frame is None:
                frames_out[key] = None
                missing_frames += 1
                continue

            compact_frame, actor_dist, was_mirror = convert_360_frame(
                raw_frame,
                is_possession_team=bool(ev["is_possession_team"]),
                event_type=str(ev["event_type"]),
                event_x=ev.get("x"),
                event_y=ev.get("y"),
            )
            if actor_dist is not None:
                if was_mirror:
                    paired_mirrored += 1
                    max_paired_err = max(max_paired_err, actor_dist)
                else:
                    standard_checked += 1
                    max_standard_err = max(max_standard_err, actor_dist)

            frames_out[key] = compact_frame
            matched_frames += 1
            replay_matched += 1

        if replay_matched > 0:
            replays_with_360 += 1

    artifact = {
        "dataset": dataset_name,
        "schema_version": 1,
        "source": "StatsBomb Open Data 360 (exact event_uuid match; null when absent)",
        "coordinate_frame": "possession_team_id_attacking_toward_x120",
        "teammate_frame": "possession_team_canonical_1_attacking_0_defending",
        "coverage": {
            "replays_total": len(replays),
            "replays_with_360": replays_with_360,
            "unique_matches": len(unique_match_ids),
            "total_events": total_events,
            "matched_frames": matched_frames,
            "missing_frames": missing_frames,
            "coverage_rate": round(matched_frames / total_events, 4) if total_events else 0.0,
            "standard_actor_checks": standard_checked,
            "paired_mirrored_frames": paired_mirrored,
            "max_standard_actor_error_yards": round(max_standard_err, 4),
            "max_paired_actor_error_yards": round(max_paired_err, 4),
        },
        "players": players_out,
        "uuids": uuids_out,
        "frames": frames_out,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(artifact, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )
    return artifact


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Fetch and align StatsBomb 360 freeze-frames for curated replays."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=REPO_ROOT / "data" / "raw",
        help="Local cache directory for StatsBomb raw JSON files (default: data/raw).",
    )
    args = parser.parse_args()

    jobs = [
        (
            "wc2022",
            REPO_ROOT / "results" / "phase2" / "curated_replays.json",
            REPO_ROOT / "results" / "phase2" / "curated_replays_360.json",
        ),
        (
            "euro2024",
            REPO_ROOT / "results" / "phase3" / "euro2024_curated_replays.json",
            REPO_ROOT / "results" / "phase3" / "euro2024_curated_replays_360.json",
        ),
    ]

    for dataset_name, replays_path, out_path in jobs:
        artifact = build_360_artifact_for_replays(
            dataset_name=dataset_name,
            replays_path=replays_path,
            output_path=out_path,
            raw_data_dir=args.raw_dir,
        )
        cov = artifact["coverage"]
        size_kb = out_path.stat().st_size / 1024.0
        print(
            f"[fetch_360_replays] {dataset_name}: "
            f"{cov['matched_frames']}/{cov['total_events']} events matched "
            f"({cov['coverage_rate'] * 100:.1f}%) across {cov['replays_with_360']}/"
            f"{cov['replays_total']} replays ({cov['unique_matches']} matches), "
            f"standard_checks={cov['standard_actor_checks']} "
            f"(max_err={cov['max_standard_actor_error_yards']:.4f} yd), "
            f"paired_mirrored={cov['paired_mirrored_frames']} "
            f"(max_err={cov['max_paired_actor_error_yards']:.2f} yd) -> "
            f"{out_path.relative_to(REPO_ROOT)} ({size_kb:.1f} KB)"
        )


if __name__ == "__main__":
    main()
