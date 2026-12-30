"""StatsBomb Open Data download, caching, parsing, and coordinate canonicalization."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from tactical_lab.config import (
    EURO_2024_SPEC,
    PITCH_LENGTH,
    PITCH_WIDTH,
    STATSBOMB_OPEN_DATA_BASE_URL,
    WC_2022_SPEC,
    DatasetSpec,
)

# Defensive / opponent event types typically co-occurring near the ball carrier.
OPPONENT_PROXIMITY_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "Pressure",
        "Duel",
        "Interception",
        "Clearance",
        "Block",
        "Dribbled Past",
        "Ball Recovery",
        "Foul Committed",
    }
)


def compute_sha256(file_path: Path) -> str:
    """Compute the hex SHA-256 checksum of a file on disk."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_timestamp_ms(timestamp: str) -> int:
    """Parse a StatsBomb HH:MM:SS.mmm timestamp string into integer milliseconds."""
    parts = timestamp.strip().split(":")
    if len(parts) != 3:
        raise ValueError(f"Invalid StatsBomb timestamp format: {timestamp!r}")
    hours = int(parts[0])
    minutes = int(parts[1])
    sec_parts = parts[2].split(".")
    seconds = int(sec_parts[0])
    if len(sec_parts) == 1:
        millis = 0
    else:
        frac = sec_parts[1][:3].ljust(3, "0")
        millis = int(frac)
    return ((hours * 3600) + (minutes * 60) + seconds) * 1000 + millis


def parse_timestamp_seconds(timestamp: str) -> float:
    """Parse a StatsBomb HH:MM:SS.mmm timestamp string into seconds."""
    return parse_timestamp_ms(timestamp) / 1000.0


def canonicalize_coordinates(
    x: float | None,
    y: float | None,
    flip: bool,
) -> tuple[float, float]:
    """Map a 2D pitch coordinate into the attacking frame of possession_team_id.

    StatsBomb stores coordinates in the acting team's attacking frame (left to right,
    toward x = 120). When an event belongs to the defending team
    (event.team_id != possession_team_id), flipping via (120 - x, 80 - y) places the
    coordinate in the possession team's attacking frame.
    """
    if x is None or y is None or np.isnan(x) or np.isnan(y):
        return (float("nan"), float("nan"))
    if flip:
        return (PITCH_LENGTH - float(x), PITCH_WIDTH - float(y))
    return (float(x), float(y))


def _download_json_if_missing(
    url: str,
    dest_path: Path,
    session: requests.Session,
    timeout: float = 30.0,
    overwrite: bool = False,
) -> Path:
    """Download a JSON resource from StatsBomb Open Data and cache it locally."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    if dest_path.exists() and not overwrite:
        return dest_path

    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    # Validate valid JSON before writing to disk.
    response.json()
    dest_path.write_bytes(response.content)
    return dest_path


def download_statsbomb_dataset(
    spec: DatasetSpec,
    raw_data_dir: Path,
    base_url: str = STATSBOMB_OPEN_DATA_BASE_URL,
    timeout: float = 30.0,
    overwrite: bool = False,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Download and cache official StatsBomb Open Data files for a competition season.

    Returns a deterministic manifest dictionary containing SHA-256 checksums for the
    matches index and every match event file.
    """
    raw_data_dir = Path(raw_data_dir)
    own_session = session is None
    http = session if session is not None else requests.Session()

    try:
        matches_rel = Path("matches") / str(spec.competition_id) / f"{spec.season_id}.json"
        matches_path = raw_data_dir / matches_rel
        matches_url = f"{base_url.rstrip('/')}/{matches_rel.as_posix()}"
        _download_json_if_missing(
            matches_url,
            matches_path,
            session=http,
            timeout=timeout,
            overwrite=overwrite,
        )

        matches_data: list[dict[str, Any]] = json.loads(matches_path.read_text(encoding="utf-8"))
        if len(matches_data) != spec.expected_matches:
            raise ValueError(
                f"Expected {spec.expected_matches} matches for {spec.name}, "
                f"found {len(matches_data)}."
            )

        matches_sorted = sorted(matches_data, key=lambda m: int(m["match_id"]))
        match_entries: list[dict[str, Any]] = []

        for match in matches_sorted:
            match_id = int(match["match_id"])
            events_rel = Path("events") / f"{match_id}.json"
            events_path = raw_data_dir / events_rel
            events_url = f"{base_url.rstrip('/')}/{events_rel.as_posix()}"
            _download_json_if_missing(
                events_url,
                events_path,
                session=http,
                timeout=timeout,
                overwrite=overwrite,
            )
            match_entries.append(
                {
                    "match_id": match_id,
                    "match_date": match.get("match_date"),
                    "home_team_id": int(match["home_team"]["home_team_id"]),
                    "home_team_name": str(match["home_team"]["home_team_name"]),
                    "away_team_id": int(match["away_team"]["away_team_id"]),
                    "away_team_name": str(match["away_team"]["away_team_name"]),
                    "relative_path": events_rel.as_posix(),
                    "sha256": compute_sha256(events_path),
                }
            )

        manifest = {
            "dataset_name": spec.name,
            "competition_id": spec.competition_id,
            "season_id": spec.season_id,
            "reserved_for_external_test": spec.reserved_for_external_test,
            "source_base_url": base_url,
            "match_count": len(match_entries),
            "matches_file": {
                "relative_path": matches_rel.as_posix(),
                "sha256": compute_sha256(matches_path),
            },
            "matches": match_entries,
        }

        manifest_path = raw_data_dir.parent / f"manifest_{spec.name}.json"
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
        return manifest
    finally:
        if own_session:
            http.close()


def load_matches_metadata(
    spec: DatasetSpec,
    raw_data_dir: Path,
    allow_external_test: bool = False,
) -> pd.DataFrame:
    """Load cached StatsBomb matches metadata for a competition season.

    Refuses to load datasets marked reserved_for_external_test (such as UEFA Euro 2024)
    unless allow_external_test=True is explicitly specified.
    """
    if spec.reserved_for_external_test and not allow_external_test:
        raise ValueError(
            f"Dataset {spec.name!r} (competition_id={spec.competition_id}, "
            f"season_id={spec.season_id}) is reserved strictly for Phase 3 external transfer "
            "evaluation and cannot be loaded during Phase 1 model development."
        )

    matches_path = (
        Path(raw_data_dir) / "matches" / str(spec.competition_id) / f"{spec.season_id}.json"
    )
    if not matches_path.exists():
        raise FileNotFoundError(f"Matches file not found: {matches_path}")

    matches_data = json.loads(matches_path.read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    for match in sorted(matches_data, key=lambda m: int(m["match_id"])):
        rows.append(
            {
                "match_id": int(match["match_id"]),
                "competition_id": spec.competition_id,
                "season_id": spec.season_id,
                "match_date": match.get("match_date"),
                "kick_off": match.get("kick_off"),
                "home_team_id": int(match["home_team"]["home_team_id"]),
                "home_team_name": str(match["home_team"]["home_team_name"]),
                "away_team_id": int(match["away_team"]["away_team_id"]),
                "away_team_name": str(match["away_team"]["away_team_name"]),
                "home_score": int(match["home_score"]),
                "away_score": int(match["away_score"]),
                "stage_name": (match.get("competition_stage") or {}).get("name"),
            }
        )
    return pd.DataFrame(rows)


def _extract_end_location(event: dict[str, Any]) -> tuple[float | None, float | None]:
    """Extract raw end_location [x, y] from Pass, Carry, Shot, or Goal Keeper sub-objects."""
    for key in ("pass", "carry", "shot", "goalkeeper"):
        sub = event.get(key)
        if isinstance(sub, dict) and sub.get("end_location"):
            end_loc = sub["end_location"]
            if len(end_loc) >= 2:
                return (float(end_loc[0]), float(end_loc[1]))
    return (None, None)


def parse_match_events(
    raw_events: list[dict[str, Any]],
    match_id: int,
    canonicalize: bool = True,
) -> pd.DataFrame:
    """Parse raw StatsBomb match event dictionaries into a chronologically ordered DataFrame.

    Preserves all event types (including Ball Receipt*, Duel, Pressure, Foul) and
    canonicalizes coordinates into the attacking frame of possession_team_id.
    """
    records: list[dict[str, Any]] = []
    for raw_pos, event in enumerate(raw_events):
        period = int(event["period"])
        event_index = int(event["index"])
        timestamp = str(event["timestamp"])
        ts_ms = parse_timestamp_ms(timestamp)
        ts_sec = ts_ms / 1000.0

        team_obj = event.get("team") or {}
        poss_team_obj = event.get("possession_team") or {}
        team_id = int(team_obj["id"])
        team_name = str(team_obj.get("name", ""))
        poss_team_id = int(poss_team_obj["id"])
        poss_team_name = str(poss_team_obj.get("name", ""))
        is_poss_team = team_id == poss_team_id
        should_flip = canonicalize and (not is_poss_team)

        event_type = str((event.get("type") or {}).get("name", ""))
        play_pattern = str((event.get("play_pattern") or {}).get("name", "Unknown"))

        loc = event.get("location")
        raw_x = float(loc[0]) if isinstance(loc, list) and len(loc) >= 2 else float("nan")
        raw_y = float(loc[1]) if isinstance(loc, list) and len(loc) >= 2 else float("nan")
        raw_end_x_opt, raw_end_y_opt = _extract_end_location(event)
        raw_end_x = float(raw_end_x_opt) if raw_end_x_opt is not None else float("nan")
        raw_end_y = float(raw_end_y_opt) if raw_end_y_opt is not None else float("nan")

        canon_x, canon_y = canonicalize_coordinates(raw_x, raw_y, flip=should_flip)
        canon_end_x, canon_end_y = canonicalize_coordinates(raw_end_x, raw_end_y, flip=should_flip)

        pass_obj = event.get("pass") or {}
        shot_obj = event.get("shot") or {}
        foul_won_obj = event.get("foul_won") or {}
        foul_comm_obj = event.get("foul_committed") or {}
        interception_obj = event.get("interception") or {}
        duel_obj = event.get("duel") or {}
        dribble_obj = event.get("dribble") or {}
        ball_rec_obj = event.get("ball_recovery") or {}

        pass_type = (pass_obj.get("type") or {}).get("name")
        pass_outcome = (pass_obj.get("outcome") or {}).get("name")
        shot_type = (shot_obj.get("type") or {}).get("name")
        shot_outcome = (shot_obj.get("outcome") or {}).get("name")
        interception_outcome = (interception_obj.get("outcome") or {}).get("name")
        duel_type = (duel_obj.get("type") or {}).get("name")
        duel_outcome = (duel_obj.get("outcome") or {}).get("name")
        dribble_outcome = (dribble_obj.get("outcome") or {}).get("name")
        foul_won_penalty = bool(foul_won_obj.get("penalty", False))
        foul_committed_penalty = bool(foul_comm_obj.get("penalty", False))
        ball_recovery_failure = bool(ball_rec_obj.get("recovery_failure", False))

        # Regular/extra-time goals only (exclude period 5 penalty shootouts).
        # Count Own Goal For (not Own Goal Against) to prevent double-counting.
        is_goal = (event_type == "Shot" and shot_outcome == "Goal" and period <= 4) or (
            event_type == "Own Goal For" and period <= 4
        )
        scoring_team_id = team_id if is_goal else -1

        records.append(
            {
                "match_id": int(match_id),
                "raw_position": raw_pos,
                "event_id": str(event.get("id", f"{match_id}_{event_index}")),
                "event_index": event_index,
                "period": period,
                "minute": int(event.get("minute", 0)),
                "second": int(event.get("second", 0)),
                "timestamp": timestamp,
                "timestamp_ms": ts_ms,
                "timestamp_seconds": ts_sec,
                "possession": int(event["possession"]),
                "possession_team_id": poss_team_id,
                "possession_team_name": poss_team_name,
                "team_id": team_id,
                "team_name": team_name,
                "is_possession_team": is_poss_team,
                "event_type": event_type,
                "play_pattern": play_pattern,
                "under_pressure": bool(event.get("under_pressure", False)),
                "duration": float(event["duration"]) if event.get("duration") is not None else 0.0,
                "raw_x": raw_x,
                "raw_y": raw_y,
                "raw_end_x": raw_end_x,
                "raw_end_y": raw_end_y,
                "x": canon_x,
                "y": canon_y,
                "end_x": canon_end_x,
                "end_y": canon_end_y,
                "coords_flipped": bool(should_flip and not np.isnan(raw_x)),
                "pass_type": pass_type,
                "pass_outcome": pass_outcome,
                "shot_type": shot_type,
                "shot_outcome": shot_outcome,
                "interception_outcome": interception_outcome,
                "duel_type": duel_type,
                "duel_outcome": duel_outcome,
                "dribble_outcome": dribble_outcome,
                "foul_won_penalty": foul_won_penalty,
                "foul_committed_penalty": foul_committed_penalty,
                "ball_recovery_failure": ball_recovery_failure,
                "is_goal": is_goal,
                "scoring_team_id": scoring_team_id,
            }
        )

    df = pd.DataFrame(records)
    if df.empty:
        return df

    df = df.sort_values(
        by=["period", "timestamp_ms", "event_index"],
        ascending=[True, True, True],
        kind="mergesort",
    ).reset_index(drop=True)
    return df


def load_match_events(
    match_id: int,
    raw_data_dir: Path,
    canonicalize: bool = True,
) -> pd.DataFrame:
    """Load and parse a cached StatsBomb match event JSON file."""
    events_path = Path(raw_data_dir) / "events" / f"{int(match_id)}.json"
    if not events_path.exists():
        raise FileNotFoundError(f"Match events file not found: {events_path}")
    raw_events = json.loads(events_path.read_text(encoding="utf-8"))
    return parse_match_events(raw_events, match_id=int(match_id), canonicalize=canonicalize)


def load_dataset_matches_and_events(
    spec: DatasetSpec,
    raw_data_dir: Path,
    allow_external_test: bool = False,
    max_matches: int | None = None,
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Load matches metadata and canonicalized event tables for a StatsBomb dataset."""
    matches_df = load_matches_metadata(
        spec,
        raw_data_dir=raw_data_dir,
        allow_external_test=allow_external_test,
    )
    if max_matches is not None:
        matches_df = matches_df.head(max_matches).reset_index(drop=True)

    events_by_match: dict[int, pd.DataFrame] = {}
    for match_id in matches_df["match_id"].tolist():
        events_by_match[int(match_id)] = load_match_events(
            int(match_id),
            raw_data_dir=raw_data_dir,
            canonicalize=True,
        )
    return matches_df, events_by_match


def load_phase1_matches_and_events(
    raw_data_dir: Path,
    max_matches: int | None = None,
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Load FIFA World Cup 2022 matches and canonicalized event tables for Phase 1."""
    return load_dataset_matches_and_events(
        spec=WC_2022_SPEC,
        raw_data_dir=raw_data_dir,
        allow_external_test=False,
        max_matches=max_matches,
    )


def load_euro2024_matches_and_events(
    raw_data_dir: Path,
    max_matches: int | None = None,
) -> tuple[pd.DataFrame, dict[int, pd.DataFrame]]:
    """Load UEFA Euro 2024 matches and canonicalized event tables for Phase 3 external transfer."""
    return load_dataset_matches_and_events(
        spec=EURO_2024_SPEC,
        raw_data_dir=raw_data_dir,
        allow_external_test=True,
        max_matches=max_matches,
    )


def verify_statsbomb_orientation(events_df: pd.DataFrame) -> dict[str, Any]:
    """Verify team-relative coordinate orientation across teams and periods.

    For opponent defensive events occurring within 2 seconds of an adjacent possession-team
    event in the same possession and period, compares Euclidean distance before flipping
    against distance after flipping via (120 - x, 80 - y).
    """
    if events_df.empty:
        return {"pair_count": 0, "by_team_period": {}, "all_groups_aligned": True}

    records: list[dict[str, Any]] = []
    valid = events_df[events_df["raw_x"].notna() & events_df["raw_y"].notna()].reset_index(
        drop=True
    )

    last_poss_event: dict[tuple[int, int], tuple[float, float, int]] = {}
    for row in valid.itertuples(index=False):
        key = (int(row.period), int(row.possession))
        if bool(row.is_possession_team):
            last_poss_event[key] = (float(row.raw_x), float(row.raw_y), int(row.timestamp_ms))
        elif row.event_type in OPPONENT_PROXIMITY_EVENT_TYPES and key in last_poss_event:
            px, py, pts_ms = last_poss_event[key]
            if 0 <= int(row.timestamp_ms) - pts_ms <= 2000:
                raw_dist = float(np.hypot(float(row.raw_x) - px, float(row.raw_y) - py))
                canon_dist = float(np.hypot(float(row.x) - px, float(row.y) - py))
                records.append(
                    {
                        "possession_team_id": int(row.possession_team_id),
                        "period": int(row.period),
                        "raw_dist": raw_dist,
                        "canon_dist": canon_dist,
                    }
                )

    if not records:
        return {"pair_count": 0, "by_team_period": {}, "all_groups_aligned": True}

    pair_df = pd.DataFrame(records)
    by_team_period: dict[str, dict[str, Any]] = {}
    all_aligned = True
    for (team_id, period), grp in pair_df.groupby(["possession_team_id", "period"]):
        med_raw = float(grp["raw_dist"].median())
        med_canon = float(grp["canon_dist"].median())
        aligned = med_canon <= med_raw
        if not aligned:
            all_aligned = False
        by_team_period[f"team_{team_id}_period_{period}"] = {
            "count": int(len(grp)),
            "median_raw_distance": round(med_raw, 3),
            "median_canonical_distance": round(med_canon, 3),
            "canonical_closer": aligned,
        }

    return {
        "pair_count": int(len(pair_df)),
        "median_raw_distance": round(float(pair_df["raw_dist"].median()), 3),
        "median_canonical_distance": round(float(pair_df["canon_dist"].median()), 3),
        "by_team_period": by_team_period,
        "all_groups_aligned": all_aligned,
    }


def get_dataset_spec(name: str) -> DatasetSpec:
    """Resolve a dataset specification by short name."""
    mapping = {
        "wc2022": WC_2022_SPEC,
        "fifa_world_cup_2022": WC_2022_SPEC,
        "euro2024": EURO_2024_SPEC,
        "uefa_euro_2024": EURO_2024_SPEC,
    }
    key = name.strip().lower()
    if key not in mapping:
        raise ValueError(f"Unknown dataset name: {name!r}. Expected one of {sorted(mapping)}.")
    return mapping[key]
