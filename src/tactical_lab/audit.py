"""Deterministic pre-training data audit for StatsBomb Open Data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from tactical_lab.config import PITCH_LENGTH, PITCH_WIDTH, DatasetSpec
from tactical_lab.data import (
    compute_sha256,
    parse_match_events,
    parse_timestamp_ms,
    verify_statsbomb_orientation,
)


class MatchAuditResult(BaseModel):
    """Audit metrics for a single StatsBomb match file."""

    match_id: int
    sha256: str
    event_count: int
    chronological_order_violations: int
    duplicate_event_indices: int
    coordinates_checked: int
    out_of_bounds_coordinates: int
    min_x: float | None
    max_x: float | None
    min_y: float | None
    max_y: float | None
    possession_team_mismatches: int
    possession_non_positive: int
    possession_unknown_team: int
    orientation_pair_count: int
    orientation_all_groups_aligned: bool


class PreTrainingAuditReport(BaseModel):
    """Aggregate pre-training audit summary across a StatsBomb dataset."""

    dataset_name: str
    competition_id: int
    season_id: int
    match_count: int
    matches_file_sha256: str
    total_events: int
    total_chronological_order_violations: int
    total_duplicate_event_indices: int
    total_coordinates_checked: int
    total_out_of_bounds_coordinates: int
    total_possession_team_mismatches: int
    total_possession_non_positive: int
    total_possession_unknown_team: int
    matches_with_aligned_orientation: int
    match_sha256_manifest: dict[str, str] = Field(default_factory=dict)
    matches: list[MatchAuditResult] = Field(default_factory=list)


def audit_raw_match_events(
    raw_events: list[dict[str, Any]],
    match_id: int,
    sha256: str = "",
    valid_team_ids: set[int] | None = None,
) -> MatchAuditResult:
    """Run deterministic integrity checks on raw StatsBomb events for a single match."""
    chrono_violations = 0
    prev_key: tuple[int, int, int] | None = None
    seen_indices: set[int] = set()
    dup_indices = 0

    coords_checked = 0
    oob_coords = 0
    xs: list[float] = []
    ys: list[float] = []

    poss_to_teams: dict[int, set[int]] = {}
    poss_non_positive = 0
    poss_unknown_team = 0

    for event in raw_events:
        period = int(event["period"])
        event_index = int(event["index"])
        ts_ms = parse_timestamp_ms(str(event["timestamp"]))

        if event_index in seen_indices:
            dup_indices += 1
        seen_indices.add(event_index)

        cur_key = (period, ts_ms, event_index)
        if prev_key is not None and cur_key <= prev_key:
            chrono_violations += 1
        prev_key = cur_key

        poss_id = int(event["possession"])
        poss_team_id = int(event["possession_team"]["id"])
        if poss_id <= 0:
            poss_non_positive += 1
        poss_to_teams.setdefault(poss_id, set()).add(poss_team_id)
        if valid_team_ids is not None and poss_team_id not in valid_team_ids:
            poss_unknown_team += 1

        loc = event.get("location")
        if isinstance(loc, list) and len(loc) >= 2:
            x, y = float(loc[0]), float(loc[1])
            coords_checked += 1
            xs.append(x)
            ys.append(y)
            if not (0.0 <= x <= PITCH_LENGTH and 0.0 <= y <= PITCH_WIDTH):
                oob_coords += 1

        for key in ("pass", "carry", "shot", "goalkeeper"):
            sub = event.get(key)
            if isinstance(sub, dict) and sub.get("end_location"):
                end_loc = sub["end_location"]
                if len(end_loc) >= 2:
                    ex, ey = float(end_loc[0]), float(end_loc[1])
                    coords_checked += 1
                    xs.append(ex)
                    ys.append(ey)
                    if not (0.0 <= ex <= PITCH_LENGTH and 0.0 <= ey <= PITCH_WIDTH):
                        oob_coords += 1

    poss_team_mismatches = sum(1 for teams in poss_to_teams.values() if len(teams) > 1)

    parsed_df = parse_match_events(raw_events, match_id=match_id, canonicalize=True)
    orientation = verify_statsbomb_orientation(parsed_df)

    return MatchAuditResult(
        match_id=int(match_id),
        sha256=sha256,
        event_count=len(raw_events),
        chronological_order_violations=chrono_violations,
        duplicate_event_indices=dup_indices,
        coordinates_checked=coords_checked,
        out_of_bounds_coordinates=oob_coords,
        min_x=round(float(np.min(xs)), 4) if xs else None,
        max_x=round(float(np.max(xs)), 4) if xs else None,
        min_y=round(float(np.min(ys)), 4) if ys else None,
        max_y=round(float(np.max(ys)), 4) if ys else None,
        possession_team_mismatches=poss_team_mismatches,
        possession_non_positive=poss_non_positive,
        possession_unknown_team=poss_unknown_team,
        orientation_pair_count=int(orientation["pair_count"]),
        orientation_all_groups_aligned=bool(orientation["all_groups_aligned"]),
    )


def run_pretraining_audit(
    spec: DatasetSpec,
    raw_data_dir: Path,
    output_path: Path | None = None,
    max_matches: int | None = None,
) -> PreTrainingAuditReport:
    """Run deterministic pre-training audit across all cached match files in a dataset."""
    raw_data_dir = Path(raw_data_dir)
    matches_path = raw_data_dir / "matches" / str(spec.competition_id) / f"{spec.season_id}.json"
    if not matches_path.exists():
        raise FileNotFoundError(f"Matches file not found: {matches_path}")

    matches_sha256 = compute_sha256(matches_path)
    matches_data = sorted(
        json.loads(matches_path.read_text(encoding="utf-8")),
        key=lambda m: int(m["match_id"]),
    )
    if max_matches is not None:
        matches_data = matches_data[:max_matches]

    match_results: list[MatchAuditResult] = []
    sha_manifest: dict[str, str] = {}

    for match in matches_data:
        match_id = int(match["match_id"])
        valid_teams = {
            int(match["home_team"]["home_team_id"]),
            int(match["away_team"]["away_team_id"]),
        }
        events_path = raw_data_dir / "events" / f"{match_id}.json"
        if not events_path.exists():
            raise FileNotFoundError(f"Match events file not found: {events_path}")

        file_sha = compute_sha256(events_path)
        sha_manifest[str(match_id)] = file_sha
        raw_events = json.loads(events_path.read_text(encoding="utf-8"))
        result = audit_raw_match_events(
            raw_events=raw_events,
            match_id=match_id,
            sha256=file_sha,
            valid_team_ids=valid_teams,
        )
        match_results.append(result)

    report = PreTrainingAuditReport(
        dataset_name=spec.name,
        competition_id=spec.competition_id,
        season_id=spec.season_id,
        match_count=len(match_results),
        matches_file_sha256=matches_sha256,
        total_events=sum(r.event_count for r in match_results),
        total_chronological_order_violations=sum(
            r.chronological_order_violations for r in match_results
        ),
        total_duplicate_event_indices=sum(r.duplicate_event_indices for r in match_results),
        total_coordinates_checked=sum(r.coordinates_checked for r in match_results),
        total_out_of_bounds_coordinates=sum(r.out_of_bounds_coordinates for r in match_results),
        total_possession_team_mismatches=sum(r.possession_team_mismatches for r in match_results),
        total_possession_non_positive=sum(r.possession_non_positive for r in match_results),
        total_possession_unknown_team=sum(r.possession_unknown_team for r in match_results),
        matches_with_aligned_orientation=sum(
            1 for r in match_results if r.orientation_all_groups_aligned
        ),
        match_sha256_manifest=sha_manifest,
        matches=match_results,
    )

    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report.model_dump(), indent=2, sort_keys=True),
            encoding="utf-8",
        )

    return report


def check_chronological_dataframe(events_df: pd.DataFrame) -> bool:
    """Return True if events_df is strictly ordered by (period, timestamp_ms, event_index)."""
    if len(events_df) <= 1:
        return True
    keys = list(
        zip(
            events_df["period"].astype(int),
            events_df["timestamp_ms"].astype(int),
            events_df["event_index"].astype(int),
            strict=True,
        )
    )
    return all(keys[i] < keys[i + 1] for i in range(len(keys) - 1))
