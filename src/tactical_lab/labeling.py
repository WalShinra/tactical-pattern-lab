"""Strict, non-circular labeling for Task 1 (Danger-10s) and Task 2 (Next-Action FSM)."""

from __future__ import annotations

import json
from collections import Counter
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from tactical_lab.config import (
    PENALTY_BOX_X_MIN,
    PENALTY_BOX_Y_MAX,
    PENALTY_BOX_Y_MIN,
)

# Active ball-in-play event types eligible for Danger-10s sampling (excluding Shot).
DANGER_ELIGIBLE_EVENT_TYPES: frozenset[str] = frozenset(
    {
        "Pass",
        "Carry",
        "Ball Receipt*",
        "Dribble",
        "Ball Recovery",
        "Duel",
        "50/50",
        "Miscontrol",
        "Dispossessed",
        "Clearance",
        "Interception",
        "Block",
        "Error",
        "Shield",
    }
)

# Decision events eligible as anchors for Task 2 (Next-Action FSM).
NEXT_ACTION_ANCHOR_TYPES: frozenset[str] = frozenset({"Pass", "Carry", "Dribble"})

# Set-piece restart subtypes excluded at time t.
SET_PIECE_PASS_TYPES: frozenset[str] = frozenset(
    {"Corner", "Free Kick", "Throw-in", "Goal Kick", "Kick Off"}
)
SET_PIECE_SHOT_TYPES: frozenset[str] = frozenset({"Penalty", "Free Kick", "Corner"})

# Non-admissible stoppage event types that terminate a Next-Action scan as excluded.
STOPPAGE_EVENT_TYPES: frozenset[str] = frozenset(
    {"Half End", "Injury Stoppage", "Referee Ball-Drop", "Offside"}
)

# Outcomes representing a successful defensive tackle or interception by the opponent.
SUCCESSFUL_DEFENSIVE_OUTCOMES: frozenset[str] = frozenset(
    {"Won", "Success", "Success In Play", "Success Out"}
)


class NextActionState(StrEnum):
    """Explicit terminal and exclusion states for the Next-Action finite-state machine."""

    PASS = "Pass"
    CARRY = "Carry"
    SHOT = "Shot"
    TURNOVER = "Turnover"
    EXCLUDED_FOUL_WON = "excluded_foul_won"
    EXCLUDED_STOPPAGE = "excluded_stoppage"
    EXCLUDED_END_OF_PERIOD = "excluded_end_of_period"


NEXT_ACTION_CLASSES: tuple[str, ...] = (
    NextActionState.PASS.value,
    NextActionState.CARRY.value,
    NextActionState.SHOT.value,
    NextActionState.TURNOVER.value,
)
NEXT_ACTION_LABEL_TO_INT: dict[str, int] = {
    label: idx for idx, label in enumerate(NEXT_ACTION_CLASSES)
}
NEXT_ACTION_INT_TO_LABEL: dict[int, str] = {
    idx: label for idx, label in enumerate(NEXT_ACTION_CLASSES)
}


def is_in_opponent_penalty_box(x: float, y: float) -> bool:
    """Return True if canonicalized coordinates (x, y) lie inside the opponent penalty box."""
    if np.isnan(x) or np.isnan(y):
        return False
    return bool(x >= PENALTY_BOX_X_MIN and PENALTY_BOX_Y_MIN <= y <= PENALTY_BOX_Y_MAX)


def is_set_piece_restart(row: Any) -> bool:
    """Return True if an event is a set-piece restart (Penalty, Free Kick, Corner, Throw-in)."""
    pass_type = getattr(row, "pass_type", None)
    shot_type = getattr(row, "shot_type", None)
    if pass_type in SET_PIECE_PASS_TYPES:
        return True
    if shot_type in SET_PIECE_SHOT_TYPES:
        return True
    return getattr(row, "event_type", None) == "Foul Won" and bool(
        getattr(row, "foul_won_penalty", False)
    )


def _is_danger_terminal_event(row: Any, possession_team_id: int) -> bool:
    """Return True if event e_i qualifies as a Danger-10s positive outcome."""
    if int(row.team_id) != possession_team_id:
        return False
    event_type = str(row.event_type)
    if event_type == "Shot":
        return row.shot_type != "Penalty"
    if event_type == "Carry":
        return is_in_opponent_penalty_box(float(row.end_x), float(row.end_y))
    return False


def label_danger_10s_match(
    events_df: pd.DataFrame,
    horizon_seconds: float = 10.0,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Assign strict, non-circular Danger-10s labels for a single chronologically ordered match.

    Rules:
    - Eligible samples are open-play ball-in-play events belonging to possession_team_id
      in regular or extra-time periods (period <= 4), with valid starting coordinates.
    - Excludes set-piece restart events at time t.
    - Excludes events whose starting coordinates are inside the opponent penalty box
      (x >= 102 and 18 <= y <= 62) or that are already a Shot.
    - Right-censors any sample where t + horizon_seconds exceeds the end of the current period.
    - y_t = 1 iff there exists a subsequent event e_i in the same possession and same period
      with strict chronological order (t_i > t, or t_i == t and event_index_i > event_index_t)
      and t_i <= t + horizon_seconds that is a non-penalty Shot or a StatsBomb Carry
      (event_type == "Carry") ending inside the opponent penalty box.
    """
    audit_counts: Counter[str] = Counter()
    if events_df.empty:
        return pd.DataFrame(), dict(audit_counts)

    horizon_ms = int(round(horizon_seconds * 1000.0))

    # Compute period end timestamps strictly from events in each period.
    period_end_ms: dict[int, int] = (
        events_df.groupby("period")["timestamp_ms"].max().astype(int).to_dict()
    )

    rows = list(events_df.itertuples(index=False))

    # Index positions by (period, possession) for O(k) forward scanning.
    poss_groups: dict[tuple[int, int], list[int]] = {}
    for pos, row in enumerate(rows):
        poss_groups.setdefault((int(row.period), int(row.possession)), []).append(pos)

    labeled_records: list[dict[str, Any]] = []

    for pos, row in enumerate(rows):
        audit_counts["total_events"] += 1
        period = int(row.period)
        if period > 4:
            audit_counts["excluded_penalty_shootout_period"] += 1
            continue
        if not bool(row.is_possession_team):
            audit_counts["excluded_opponent_event"] += 1
            continue
        if str(row.event_type) == "Shot":
            audit_counts["excluded_already_shot"] += 1
            continue
        if is_set_piece_restart(row):
            audit_counts["excluded_set_piece_restart"] += 1
            continue
        if str(row.event_type) not in DANGER_ELIGIBLE_EVENT_TYPES:
            audit_counts["excluded_non_ball_in_play"] += 1
            continue
        if np.isnan(float(row.x)) or np.isnan(float(row.y)):
            audit_counts["excluded_missing_coordinates"] += 1
            continue
        if is_in_opponent_penalty_box(float(row.x), float(row.y)):
            audit_counts["excluded_already_in_penalty_box"] += 1
            continue

        t_ms = int(row.timestamp_ms)
        if t_ms + horizon_ms > period_end_ms[period]:
            audit_counts["excluded_right_censored"] += 1
            continue

        poss_id = int(row.possession)
        poss_team_id = int(row.possession_team_id)
        t_idx = int(row.event_index)
        horizon_limit_ms = t_ms + horizon_ms

        y_val = 0
        trigger_event_index: int | None = None
        trigger_event_type: str | None = None
        trigger_dt_seconds: float | None = None

        group_positions = poss_groups[(period, poss_id)]
        for cand_pos in group_positions:
            if cand_pos <= pos:
                continue
            cand = rows[cand_pos]
            cand_ms = int(cand.timestamp_ms)
            cand_idx = int(cand.event_index)

            if cand_ms > horizon_limit_ms:
                break

            # Strict temporal condition with equal-timestamp tie-breaking by event_index.
            is_strictly_after = (cand_ms > t_ms) or (cand_ms == t_ms and cand_idx > t_idx)
            if not is_strictly_after:
                continue

            if _is_danger_terminal_event(cand, poss_team_id):
                y_val = 1
                trigger_event_index = cand_idx
                trigger_event_type = str(cand.event_type)
                trigger_dt_seconds = round((cand_ms - t_ms) / 1000.0, 3)
                break

        audit_counts["eligible_samples"] += 1
        audit_counts["positive_samples" if y_val == 1 else "negative_samples"] += 1

        labeled_records.append(
            {
                "match_id": int(row.match_id),
                "row_position": pos,
                "event_id": str(row.event_id),
                "event_index": t_idx,
                "period": period,
                "possession": poss_id,
                "possession_team_id": poss_team_id,
                "timestamp_ms": t_ms,
                "timestamp_seconds": float(row.timestamp_seconds),
                "event_type": str(row.event_type),
                "danger_10s": int(y_val),
                "danger_trigger_event_index": trigger_event_index,
                "danger_trigger_event_type": trigger_event_type,
                "danger_trigger_dt_seconds": trigger_dt_seconds,
            }
        )

    return pd.DataFrame(labeled_records), dict(audit_counts)


def _classify_fsm_candidate(
    cand: Any,
    anchor_team_id: int,
    anchor_possession: int,
) -> tuple[NextActionState | None, str | None]:
    """Evaluate a single subsequent event in the Next-Action finite-state machine.

    Returns (terminal_or_exclusion_state, reason) if the event ends the scan,
    or (None, None) if the event is non-terminal and the scan should continue.
    """
    cand_type = str(cand.event_type)
    cand_team_id = int(cand.team_id)
    cand_poss_team_id = int(cand.possession_team_id)
    cand_poss = int(cand.possession)

    # 1. Non-admissible stoppage events terminate as excluded before anything else.
    if cand_type in STOPPAGE_EVENT_TYPES:
        return (NextActionState.EXCLUDED_STOPPAGE, f"stoppage:{cand_type}")

    # 2. Foul Won by team A terminates as excluded.
    if cand_type == "Foul Won" and cand_team_id == anchor_team_id:
        return (NextActionState.EXCLUDED_FOUL_WON, "foul_won_by_possession_team")

    # 3. Possession team changed to the opponent -> Turnover.
    if cand_poss_team_id != anchor_team_id:
        return (NextActionState.TURNOVER, "possession_team_id_changed")

    # 4. Same possession team but a new possession ID -> dead-ball restart / stoppage.
    if cand_poss != anchor_possession:
        return (NextActionState.EXCLUDED_STOPPAGE, "new_possession_same_team_restart")

    # 5. Direct loss events by team A.
    if cand_team_id == anchor_team_id:
        if cand_type in ("Dispossessed", "Miscontrol"):
            return (NextActionState.TURNOVER, f"possession_team:{cand_type}")
        if cand_type == "Foul Committed":
            return (NextActionState.TURNOVER, "possession_team:Foul Committed")
        if cand_type == "Own Goal Against":
            return (NextActionState.TURNOVER, "possession_team:Own Goal Against")

        # Next decision actions by team A.
        if cand_type == "Pass":
            if is_set_piece_restart(cand):
                return (NextActionState.EXCLUDED_STOPPAGE, f"set_piece_restart:{cand.pass_type}")
            return (NextActionState.PASS, "next_decision:Pass")
        if cand_type == "Carry":
            return (NextActionState.CARRY, "next_decision:Carry")
        if cand_type == "Shot":
            if cand.shot_type == "Penalty":
                return (NextActionState.EXCLUDED_STOPPAGE, "set_piece_restart:Penalty")
            return (NextActionState.SHOT, "next_decision:Shot")
        return (None, None)

    # 6. Opponent defensive takeover events while still inside the same possession record.
    if cand_type == "Clearance":
        return (NextActionState.TURNOVER, "opponent:Clearance")
    if cand_type == "Ball Recovery" and not bool(cand.ball_recovery_failure):
        return (NextActionState.TURNOVER, "opponent:Ball Recovery")
    if cand_type == "Interception" and (
        cand.interception_outcome is None
        or cand.interception_outcome in SUCCESSFUL_DEFENSIVE_OUTCOMES
    ):
        return (NextActionState.TURNOVER, "opponent:Interception")
    if (
        cand_type == "Duel"
        and cand.duel_type == "Tackle"
        and (cand.duel_outcome in SUCCESSFUL_DEFENSIVE_OUTCOMES)
    ):
        return (NextActionState.TURNOVER, "opponent:Tackle")

    # Non-terminal opponent events (e.g., Pressure, unsuccessful Duel, Dribbled Past).
    return (None, None)


def label_next_action_match(
    events_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int], dict[str, dict[str, int]]]:
    """Assign 4-class Next-Action labels via an explicit finite-state machine.

    Scans forward strictly by event index for each eligible decision event e_t of
    possession_team A and stops at the first terminal or exclusion transition.
    """
    audit_counts: Counter[str] = Counter()
    transition_counts: dict[str, Counter[str]] = {}

    if events_df.empty:
        return pd.DataFrame(), dict(audit_counts), {}

    rows = list(events_df.itertuples(index=False))
    n = len(rows)
    labeled_records: list[dict[str, Any]] = []

    for pos, row in enumerate(rows):
        audit_counts["total_events"] += 1
        period = int(row.period)
        if period > 4:
            audit_counts["ineligible_penalty_shootout"] += 1
            continue
        if not bool(row.is_possession_team):
            audit_counts["ineligible_opponent_event"] += 1
            continue
        event_type = str(row.event_type)
        if event_type not in NEXT_ACTION_ANCHOR_TYPES:
            audit_counts["ineligible_non_decision_event"] += 1
            continue
        if is_set_piece_restart(row):
            audit_counts["ineligible_set_piece_restart"] += 1
            continue
        if np.isnan(float(row.x)) or np.isnan(float(row.y)):
            audit_counts["ineligible_missing_coordinates"] += 1
            continue

        anchor_team_id = int(row.possession_team_id)
        anchor_poss = int(row.possession)
        anchor_idx = int(row.event_index)

        terminal_state: NextActionState | None = None
        terminal_reason: str | None = None
        terminal_event_index: int | None = None
        terminal_event_type: str | None = None
        steps_scanned = 0

        for cand_pos in range(pos + 1, n):
            cand = rows[cand_pos]
            if int(cand.period) != period:
                terminal_state = NextActionState.EXCLUDED_END_OF_PERIOD
                terminal_reason = "period_changed_before_terminal"
                break
            if int(cand.event_index) <= anchor_idx:
                continue

            steps_scanned += 1
            state, reason = _classify_fsm_candidate(
                cand=cand,
                anchor_team_id=anchor_team_id,
                anchor_possession=anchor_poss,
            )
            if state is not None:
                terminal_state = state
                terminal_reason = reason
                terminal_event_index = int(cand.event_index)
                terminal_event_type = str(cand.event_type)
                break

        if terminal_state is None:
            terminal_state = NextActionState.EXCLUDED_END_OF_PERIOD
            terminal_reason = "end_of_match_period_before_terminal"

        if terminal_state in (
            NextActionState.EXCLUDED_FOUL_WON,
            NextActionState.EXCLUDED_STOPPAGE,
            NextActionState.EXCLUDED_END_OF_PERIOD,
        ):
            audit_counts[terminal_state.value] += 1
            continue

        label_str = terminal_state.value
        audit_counts["labeled_samples"] += 1
        audit_counts[f"class_{label_str}"] += 1
        transition_counts.setdefault(event_type, Counter())[label_str] += 1

        labeled_records.append(
            {
                "match_id": int(row.match_id),
                "row_position": pos,
                "event_id": str(row.event_id),
                "event_index": anchor_idx,
                "period": period,
                "possession": anchor_poss,
                "possession_team_id": anchor_team_id,
                "timestamp_ms": int(row.timestamp_ms),
                "timestamp_seconds": float(row.timestamp_seconds),
                "event_type": event_type,
                "next_action_label": label_str,
                "next_action_id": NEXT_ACTION_LABEL_TO_INT[label_str],
                "fsm_reason": terminal_reason,
                "fsm_terminal_event_index": terminal_event_index,
                "fsm_terminal_event_type": terminal_event_type,
                "fsm_steps_scanned": steps_scanned,
            }
        )

    transition_dict = {src: dict(cnt) for src, cnt in sorted(transition_counts.items())}
    return pd.DataFrame(labeled_records), dict(audit_counts), transition_dict


def label_dataset(
    events_by_match: dict[int, pd.DataFrame],
    horizon_seconds: float = 10.0,
) -> dict[str, Any]:
    """Run Task 1 (Danger-10s) and Task 2 (Next-Action FSM) labeling across all matches."""
    danger_frames: list[pd.DataFrame] = []
    next_action_frames: list[pd.DataFrame] = []
    danger_audit: Counter[str] = Counter()
    next_action_audit: Counter[str] = Counter()
    transition_matrix: dict[str, Counter[str]] = {}

    for match_id in sorted(events_by_match):
        events_df = events_by_match[match_id]

        d_df, d_counts = label_danger_10s_match(events_df, horizon_seconds=horizon_seconds)
        if not d_df.empty:
            danger_frames.append(d_df)
        danger_audit.update(d_counts)

        na_df, na_counts, na_trans = label_next_action_match(events_df)
        if not na_df.empty:
            next_action_frames.append(na_df)
        next_action_audit.update(na_counts)
        for src_type, dst_counts in na_trans.items():
            transition_matrix.setdefault(src_type, Counter()).update(dst_counts)

    danger_df = pd.concat(danger_frames, ignore_index=True) if danger_frames else pd.DataFrame()
    next_action_df = (
        pd.concat(next_action_frames, ignore_index=True) if next_action_frames else pd.DataFrame()
    )

    transition_summary: dict[str, dict[str, Any]] = {}
    for src_type, dst_counter in sorted(transition_matrix.items()):
        total = sum(dst_counter.values())
        transition_summary[src_type] = {
            "counts": {cls: int(dst_counter.get(cls, 0)) for cls in NEXT_ACTION_CLASSES},
            "proportions": {
                cls: round(float(dst_counter.get(cls, 0)) / total, 6) if total > 0 else 0.0
                for cls in NEXT_ACTION_CLASSES
            },
            "total": int(total),
        }

    danger_total = int(len(danger_df))
    danger_pos = int(danger_df["danger_10s"].sum()) if danger_total > 0 else 0
    danger_distribution = {
        "total": danger_total,
        "positive": danger_pos,
        "negative": danger_total - danger_pos,
        "positive_rate": round(danger_pos / danger_total, 6) if danger_total > 0 else 0.0,
    }

    na_total = int(len(next_action_df))
    na_counts_by_class = (
        next_action_df["next_action_label"].value_counts().to_dict() if na_total > 0 else {}
    )
    next_action_distribution = {
        "total": na_total,
        "counts": {cls: int(na_counts_by_class.get(cls, 0)) for cls in NEXT_ACTION_CLASSES},
        "proportions": {
            cls: round(float(na_counts_by_class.get(cls, 0)) / na_total, 6) if na_total > 0 else 0.0
            for cls in NEXT_ACTION_CLASSES
        },
    }

    return {
        "danger_df": danger_df,
        "next_action_df": next_action_df,
        "danger_audit": dict(sorted(danger_audit.items())),
        "next_action_audit": dict(sorted(next_action_audit.items())),
        "danger_distribution": danger_distribution,
        "next_action_distribution": next_action_distribution,
        "transition_matrix": transition_summary,
    }


def export_audit_sequences(
    events_by_match: dict[int, pd.DataFrame],
    danger_df: pd.DataFrame,
    next_action_df: pd.DataFrame,
    output_path: Path,
    sample_size: int = 100,
    window_size: int = 8,
    random_seed: int = 42,
) -> list[dict[str, Any]]:
    """Export a deterministic sample of chronological sequences for manual label inspection.

    Each entry shows the causal history window up to e_t, forward chronological events
    following e_t, and the assigned Danger-10s and Next-Action FSM labels.
    """
    if next_action_df.empty:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text("[]", encoding="utf-8")
        return []

    danger_lookup: dict[tuple[int, int], dict[str, Any]] = {}
    if not danger_df.empty:
        for row in danger_df.itertuples(index=False):
            danger_lookup[(int(row.match_id), int(row.event_index))] = {
                "danger_10s": int(row.danger_10s),
                "trigger_event_index": (
                    int(row.danger_trigger_event_index)
                    if pd.notna(row.danger_trigger_event_index)
                    else None
                ),
                "trigger_event_type": (
                    str(row.danger_trigger_event_type)
                    if pd.notna(row.danger_trigger_event_type)
                    else None
                ),
                "trigger_dt_seconds": (
                    float(row.danger_trigger_dt_seconds)
                    if pd.notna(row.danger_trigger_dt_seconds)
                    else None
                ),
            }

    sorted_na = next_action_df.sort_values(
        by=["match_id", "event_index"], kind="mergesort"
    ).reset_index(drop=True)

    rng = np.random.default_rng(random_seed)
    n_avail = len(sorted_na)
    n_pick = min(sample_size, n_avail)
    chosen_indices = np.sort(rng.choice(n_avail, size=n_pick, replace=False))

    def _serialize_event(ev: Any) -> dict[str, Any]:
        return {
            "event_index": int(ev.event_index),
            "period": int(ev.period),
            "timestamp": str(ev.timestamp),
            "timestamp_seconds": round(float(ev.timestamp_seconds), 3),
            "possession": int(ev.possession),
            "possession_team_id": int(ev.possession_team_id),
            "team_id": int(ev.team_id),
            "is_possession_team": bool(ev.is_possession_team),
            "event_type": str(ev.event_type),
            "x": round(float(ev.x), 2) if pd.notna(ev.x) else None,
            "y": round(float(ev.y), 2) if pd.notna(ev.y) else None,
            "end_x": round(float(ev.end_x), 2) if pd.notna(ev.end_x) else None,
            "end_y": round(float(ev.end_y), 2) if pd.notna(ev.end_y) else None,
            "under_pressure": bool(ev.under_pressure),
            "play_pattern": str(ev.play_pattern),
        }

    records: list[dict[str, Any]] = []
    for seq_num, df_idx in enumerate(chosen_indices.tolist(), start=1):
        anchor = sorted_na.iloc[df_idx]
        match_id = int(anchor["match_id"])
        row_pos = int(anchor["row_position"])
        period = int(anchor["period"])
        poss = int(anchor["possession"])
        event_index = int(anchor["event_index"])

        match_df = events_by_match[match_id]

        # Causal context: last k events in the same period and same possession up to row_pos.
        same_slice = match_df.iloc[: row_pos + 1]
        causal_slice = same_slice[
            (same_slice["period"] == period) & (same_slice["possession"] == poss)
        ].tail(window_size)

        # Forward context for manual inspection only (up to 6 events after e_t in same period).
        after_slice = match_df.iloc[row_pos + 1 : row_pos + 7]
        after_slice = after_slice[after_slice["period"] == period]

        records.append(
            {
                "sample_id": seq_num,
                "match_id": match_id,
                "anchor_event_index": event_index,
                "period": period,
                "possession": poss,
                "possession_team_id": int(anchor["possession_team_id"]),
                "assigned_labels": {
                    "next_action": str(anchor["next_action_label"]),
                    "fsm_reason": str(anchor["fsm_reason"]),
                    "fsm_terminal_event_index": (
                        int(anchor["fsm_terminal_event_index"])
                        if pd.notna(anchor["fsm_terminal_event_index"])
                        else None
                    ),
                    "fsm_terminal_event_type": (
                        str(anchor["fsm_terminal_event_type"])
                        if pd.notna(anchor["fsm_terminal_event_type"])
                        else None
                    ),
                    "danger_10s": danger_lookup.get((match_id, event_index)),
                },
                "causal_window_events": [
                    _serialize_event(ev) for ev in causal_slice.itertuples(index=False)
                ],
                "subsequent_context_events": [
                    _serialize_event(ev) for ev in after_slice.itertuples(index=False)
                ],
            }
        )

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(records, indent=2), encoding="utf-8")
    return records
