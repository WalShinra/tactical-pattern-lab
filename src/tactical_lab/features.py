"""Strictly causal window extraction and tabular feature engineering with window parity."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from tactical_lab.config import (
    GOAL_POST_LEFT_Y,
    GOAL_POST_RIGHT_Y,
    GOAL_X,
    GOAL_Y,
    PITCH_LENGTH,
    PITCH_WIDTH,
)

# Canonical vocabularies for one-hot encoding current and historical event attributes.
CURRENT_EVENT_TYPES: tuple[str, ...] = (
    "Pass",
    "Carry",
    "Ball Receipt*",
    "Dribble",
    "Ball Recovery",
    "Duel",
    "Clearance",
    "Interception",
    "Miscontrol",
    "Dispossessed",
    "Other",
)

PLAY_PATTERN_VOCAB: tuple[str, ...] = (
    "Regular Play",
    "From Counter",
    "From Corner",
    "From Free Kick",
    "From Throw In",
    "From Goal Kick",
    "From Keeper",
    "From Kick Off",
    "Other",
)

WINDOW_COUNT_EVENT_TYPES: tuple[str, ...] = (
    "Pass",
    "Carry",
    "Ball Receipt*",
    "Dribble",
    "Pressure",
    "Duel",
    "Ball Recovery",
    "Foul Committed",
    "Foul Won",
    "Clearance",
    "Interception",
)

# 3 longitudinal thirds x 3 lateral channels = 9 tactical zones.
NUM_PITCH_ZONES: int = 9

# Exact feature columns used by the k=1 Last-State Spatial Baseline (no history).
LAST_STATE_SPATIAL_FEATURES: tuple[str, ...] = (
    "cur_dist_to_goal",
    "cur_angle_to_goal",
    "cur_goal_diff_at_t",
    *(f"cur_zone_{z}" for z in range(NUM_PITCH_ZONES)),
)

# Per-step feature names for the sequential tensor representation (shape: N x k x D_step).
SEQUENCE_STEP_FEATURE_NAMES: tuple[str, ...] = (
    "x",
    "y",
    "dist_to_goal",
    "angle_to_goal",
    "dx_past_only",
    "dy_past_only",
    "disp_len_past_only",
    "has_past_disp",
    "delta_t",
    "poss_elapsed_sec",
    "under_pressure",
    "is_possession_team",
    "goal_diff_at_t",
    "match_minute",
    "event_type_id",
    "play_pattern_id",
)

_EVENT_TYPE_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(CURRENT_EVENT_TYPES)}
_PLAY_PATTERN_TO_ID: dict[str, int] = {name: idx for idx, name in enumerate(PLAY_PATTERN_VOCAB)}


@dataclass(frozen=True)
class CausalFeatureBundle:
    """Aligned tabular features and sequential window tensors built over the exact same k-window."""

    meta_df: pd.DataFrame
    tabular_df: pd.DataFrame
    sequence_tensor: np.ndarray
    sequence_mask: np.ndarray
    feature_names: list[str]
    spatial_feature_names: list[str]
    step_feature_names: list[str]


def distance_to_goal(x: float, y: float) -> float:
    """Euclidean distance from (x, y) to the center of the opponent goal at (120, 40)."""
    if np.isnan(x) or np.isnan(y):
        return float("nan")
    return float(np.hypot(GOAL_X - x, GOAL_Y - y))


def angle_to_goal(x: float, y: float) -> float:
    """Angle in radians subtended by the opponent goal posts (120, 36) and (120, 44)."""
    if np.isnan(x) or np.isnan(y):
        return float("nan")
    v1x = GOAL_X - x
    v1y = GOAL_POST_LEFT_Y - y
    v2x = GOAL_X - x
    v2y = GOAL_POST_RIGHT_Y - y
    n1 = float(np.hypot(v1x, v1y))
    n2 = float(np.hypot(v2x, v2y))
    if n1 == 0.0 or n2 == 0.0:
        return float(np.pi)
    cos_val = float(np.clip((v1x * v2x + v1y * v2y) / (n1 * n2), -1.0, 1.0))
    return float(np.arccos(cos_val))


def pitch_zone_id(x: float, y: float) -> int:
    """Map canonicalized coordinates (x, y) to a 3x3 tactical pitch zone in [0, 8].

    Longitudinal thirds: [0, 40), [40, 80), [80, 120].
    Lateral channels: [0, 26.67), [26.67, 53.33), [53.33, 80].
    """
    if np.isnan(x) or np.isnan(y):
        return 4
    cx = float(np.clip(x, 0.0, PITCH_LENGTH - 1e-6))
    cy = float(np.clip(y, 0.0, PITCH_WIDTH - 1e-6))
    x_bin = min(2, int(cx // (PITCH_LENGTH / 3.0)))
    y_bin = min(2, int(cy // (PITCH_WIDTH / 3.0)))
    return x_bin * 3 + y_bin


def compute_chronological_goal_diff(events_df: pd.DataFrame) -> np.ndarray:
    """Compute goal_diff_at_t strictly chronologically from goals scored before index(e_t).

    For each event row i, returns:
        goals_by_possession_team_before_i - goals_by_opponent_before_i.
    Goals are counted strictly from rows at strictly earlier chronological positions
    (and strictly earlier event_index), never from the final match score.
    """
    n = len(events_df)
    if n == 0:
        return np.zeros(0, dtype=np.int32)

    goal_diffs = np.zeros(n, dtype=np.int32)
    team_scores: dict[int, int] = {}

    is_goal_arr = events_df["is_goal"].to_numpy(dtype=bool)
    scoring_team_arr = events_df["scoring_team_id"].to_numpy(dtype=np.int64)
    poss_team_arr = events_df["possession_team_id"].to_numpy(dtype=np.int64)
    team_arr = events_df["team_id"].to_numpy(dtype=np.int64)

    # Discover all team IDs present in this match (always 2 teams).
    match_teams = sorted(set(team_arr.tolist()) | set(poss_team_arr.tolist()))
    for tid in match_teams:
        team_scores[int(tid)] = 0

    for i in range(n):
        poss_tid = int(poss_team_arr[i])
        poss_goals = team_scores.get(poss_tid, 0)
        opp_goals = sum(score for tid, score in team_scores.items() if tid != poss_tid)
        goal_diffs[i] = poss_goals - opp_goals

        # Update cumulative score strictly AFTER recording goal_diff_at_t for event i.
        if is_goal_arr[i]:
            scorer_tid = int(scoring_team_arr[i])
            if scorer_tid >= 0:
                team_scores[scorer_tid] = team_scores.get(scorer_tid, 0) + 1

    return goal_diffs


def _slug(name: str) -> str:
    return name.lower().replace("*", "").replace(" ", "_").replace("-", "_").replace("/", "_")


def build_causal_features_for_match(
    events_df: pd.DataFrame,
    anchors_df: pd.DataFrame,
    window_size: int = 8,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Build causal k-event windows and aggregated tabular features for one match.

    Strict anti-leakage guarantees:
    - Each window contains at most k chronological events in the SAME period and SAME
      possession up to and including e_t (zero events after index(e_t)).
    - For e_t (the final event in the window), ONLY starting coordinates (x, y) and
      pre-outcome attributes are read. end_x and end_y of e_t are never accessed.
    - Displacements (dx, dy) are computed strictly for completed past events e_{t-k+1}..e_{t-1}.
    - goal_diff_at_t is reconstructed strictly from goals prior to index(e_t).
    - Tabular window aggregations are computed strictly over the exact same k-event window
      stored in sequence_tensor.
    """
    n_anchors = len(anchors_df)
    n_step_feats = len(SEQUENCE_STEP_FEATURE_NAMES)
    if n_anchors == 0 or events_df.empty:
        return (
            pd.DataFrame(),
            np.zeros((0, window_size, n_step_feats), dtype=np.float32),
            np.zeros((0, window_size), dtype=np.bool_),
        )

    goal_diff_arr = compute_chronological_goal_diff(events_df)

    # Pre-extract arrays for fast, deterministic indexing without touching e_t end_x/end_y.
    periods = events_df["period"].to_numpy(dtype=np.int64)
    possessions = events_df["possession"].to_numpy(dtype=np.int64)
    event_indices = events_df["event_index"].to_numpy(dtype=np.int64)
    ts_sec = events_df["timestamp_seconds"].to_numpy(dtype=np.float64)
    minutes = events_df["minute"].to_numpy(dtype=np.float64)
    seconds = events_df["second"].to_numpy(dtype=np.float64)
    xs = events_df["x"].to_numpy(dtype=np.float64)
    ys = events_df["y"].to_numpy(dtype=np.float64)
    end_xs = events_df["end_x"].to_numpy(dtype=np.float64)
    end_ys = events_df["end_y"].to_numpy(dtype=np.float64)
    under_pressure = events_df["under_pressure"].to_numpy(dtype=np.bool_)
    is_poss_team = events_df["is_possession_team"].to_numpy(dtype=np.bool_)
    event_types = events_df["event_type"].astype(str).to_numpy()
    play_patterns = events_df["play_pattern"].astype(str).to_numpy()

    # Map each (period, possession) to its start timestamp and ordered row positions.
    poss_positions: dict[tuple[int, int], list[int]] = {}
    poss_start_sec: dict[tuple[int, int], float] = {}
    for pos in range(len(events_df)):
        key = (int(periods[pos]), int(possessions[pos]))
        if key not in poss_positions:
            poss_positions[key] = []
            poss_start_sec[key] = float(ts_sec[pos])
        poss_positions[key].append(pos)

    # Map row_position -> position inside its (period, possession) list.
    pos_in_group: dict[int, int] = {}
    for positions in poss_positions.values():
        for local_i, global_pos in enumerate(positions):
            pos_in_group[global_pos] = local_i

    seq_tensor = np.zeros((n_anchors, window_size, n_step_feats), dtype=np.float32)
    seq_mask = np.zeros((n_anchors, window_size), dtype=np.bool_)
    tabular_rows: list[dict[str, float]] = []

    for out_i, anchor in enumerate(anchors_df.itertuples(index=False)):
        row_pos = int(anchor.row_position)
        period = int(periods[row_pos])
        poss = int(possessions[row_pos])
        key = (period, poss)
        group_list = poss_positions[key]
        local_end = pos_in_group[row_pos]
        local_start = max(0, local_end - window_size + 1)
        win_positions = group_list[local_start : local_end + 1]

        # Sanity invariant: strictly causal, same period, same possession.
        anchor_event_index = int(event_indices[row_pos])
        if win_positions[-1] != row_pos:
            raise RuntimeError("Causal window invariant violated: last element is not e_t.")

        p_start = poss_start_sec[key]
        win_len = len(win_positions)
        pad_offset = window_size - win_len

        # Collect window step values (left-padded so e_t is always at slot window_size - 1).
        win_xs: list[float] = []
        win_ys: list[float] = []
        win_dists: list[float] = []
        win_dts: list[float] = []
        win_pressures: list[float] = []
        win_opp_flags: list[float] = []
        win_type_counts: dict[str, int] = {t: 0 for t in WINDOW_COUNT_EVENT_TYPES}

        past_dxs: list[float] = []
        past_dys: list[float] = []
        past_disp_lens: list[float] = []

        for step_offset, gpos in enumerate(win_positions):
            if int(event_indices[gpos]) > anchor_event_index:
                raise RuntimeError("Causal window leaked a future event after index(e_t).")
            if int(periods[gpos]) != period or int(possessions[gpos]) != poss:
                raise RuntimeError("Causal window crossed period or possession boundary.")

            is_current = gpos == row_pos
            sx = float(xs[gpos])
            sy = float(ys[gpos])
            dist = distance_to_goal(sx, sy)
            ang = angle_to_goal(sx, sy)

            # Elapsed possession time and delta_t relative to immediate prior event in possession.
            t_cur = float(ts_sec[gpos])
            poss_elapsed = max(0.0, t_cur - p_start)
            g_local = pos_in_group[gpos]
            if g_local > 0:
                prev_gpos = group_list[g_local - 1]
                dt = max(0.0, t_cur - float(ts_sec[prev_gpos]))
            else:
                dt = 0.0

            # Displacement strictly for completed past events e_{t-k+1}..e_{t-1}, NEVER for e_t.
            if not is_current:
                ex = float(end_xs[gpos])
                ey = float(end_ys[gpos])
                if not (np.isnan(sx) or np.isnan(sy) or np.isnan(ex) or np.isnan(ey)):
                    dx = ex - sx
                    dy = ey - sy
                    disp_len = float(np.hypot(dx, dy))
                    has_disp = 1.0
                    past_dxs.append(dx)
                    past_dys.append(dy)
                    past_disp_lens.append(disp_len)
                else:
                    dx = 0.0
                    dy = 0.0
                    disp_len = 0.0
                    has_disp = 0.0
            else:
                # Explicitly zero out displacement for current event e_t to forbid end_x/end_y use.
                dx = 0.0
                dy = 0.0
                disp_len = 0.0
                has_disp = 0.0

            ev_type = str(event_types[gpos])
            pp = str(play_patterns[gpos])
            ev_type_id = _EVENT_TYPE_TO_ID.get(ev_type, _EVENT_TYPE_TO_ID["Other"])
            pp_id = _PLAY_PATTERN_TO_ID.get(pp, _PLAY_PATTERN_TO_ID["Other"])
            press_val = 1.0 if bool(under_pressure[gpos]) else 0.0
            poss_team_flag = 1.0 if bool(is_poss_team[gpos]) else 0.0
            gd_val = float(goal_diff_arr[gpos])
            match_min = float(minutes[gpos]) + float(seconds[gpos]) / 60.0

            slot = pad_offset + step_offset
            seq_mask[out_i, slot] = True
            seq_tensor[out_i, slot, :] = np.array(
                [
                    0.0 if np.isnan(sx) else sx,
                    0.0 if np.isnan(sy) else sy,
                    0.0 if np.isnan(dist) else dist,
                    0.0 if np.isnan(ang) else ang,
                    dx,
                    dy,
                    disp_len,
                    has_disp,
                    dt,
                    poss_elapsed,
                    press_val,
                    poss_team_flag,
                    gd_val,
                    match_min,
                    float(ev_type_id),
                    float(pp_id),
                ],
                dtype=np.float32,
            )

            if not np.isnan(sx) and not np.isnan(sy):
                win_xs.append(sx)
                win_ys.append(sy)
                win_dists.append(dist)
            win_dts.append(dt)
            win_pressures.append(press_val)
            win_opp_flags.append(0.0 if poss_team_flag == 1.0 else 1.0)
            if ev_type in win_type_counts:
                win_type_counts[ev_type] += 1

        # Current event e_t features (starting coordinates and pre-outcome attributes only).
        cur_x = float(xs[row_pos])
        cur_y = float(ys[row_pos])
        cur_dist = distance_to_goal(cur_x, cur_y)
        cur_angle = angle_to_goal(cur_x, cur_y)
        cur_zone = pitch_zone_id(cur_x, cur_y)
        cur_gd = float(goal_diff_arr[row_pos])
        cur_press = 1.0 if bool(under_pressure[row_pos]) else 0.0
        cur_t = float(ts_sec[row_pos])
        cur_poss_elapsed = max(0.0, cur_t - p_start)
        cur_dt = win_dts[-1]
        cur_minute = float(minutes[row_pos]) + float(seconds[row_pos]) / 60.0
        cur_ev_type = str(event_types[row_pos])
        cur_pp = str(play_patterns[row_pos])

        win_first_t = float(ts_sec[win_positions[0]])
        win_time_span = max(0.0, cur_t - win_first_t)
        win_tempo = float(win_len) / max(win_time_span, 0.5)

        feat: dict[str, float] = {
            # Current state (starting coordinates and pre-outcome attributes only)
            "cur_x": cur_x,
            "cur_y": cur_y,
            "cur_dist_to_goal": cur_dist,
            "cur_angle_to_goal": cur_angle,
            "cur_goal_diff_at_t": cur_gd,
            "cur_under_pressure": cur_press,
            "cur_poss_elapsed_sec": cur_poss_elapsed,
            "cur_delta_t": cur_dt,
            "cur_match_minute": cur_minute,
            "cur_period": float(period),
            # Window-level aggregates computed strictly over the same k-event window
            "win_len": float(win_len),
            "win_past_len": float(win_len - 1),
            "win_time_span_sec": win_time_span,
            "win_tempo_events_per_sec": win_tempo,
            "win_mean_delta_t": float(np.mean(win_dts)) if win_dts else 0.0,
            "win_max_delta_t": float(np.max(win_dts)) if win_dts else 0.0,
            "win_x_mean": float(np.mean(win_xs)) if win_xs else cur_x,
            "win_x_std": float(np.std(win_xs)) if len(win_xs) > 1 else 0.0,
            "win_x_min": float(np.min(win_xs)) if win_xs else cur_x,
            "win_x_max": float(np.max(win_xs)) if win_xs else cur_x,
            "win_y_mean": float(np.mean(win_ys)) if win_ys else cur_y,
            "win_y_std": float(np.std(win_ys)) if len(win_ys) > 1 else 0.0,
            "win_net_progress_x": (cur_x - win_xs[0]) if win_xs else 0.0,
            "win_net_progress_y": (cur_y - win_ys[0]) if win_ys else 0.0,
            "win_dist_to_goal_change": (win_dists[0] - cur_dist) if win_dists else 0.0,
            "win_pressure_rate": float(np.mean(win_pressures)) if win_pressures else 0.0,
            "win_opponent_event_count": float(np.sum(win_opp_flags)),
            "win_opponent_event_rate": float(np.mean(win_opp_flags)) if win_opp_flags else 0.0,
            # Past-only displacements (strictly e_{t-k+1}..e_{t-1}, zero leakage from e_t)
            "past_disp_count": float(len(past_dxs)),
            "past_dx_sum": float(np.sum(past_dxs)) if past_dxs else 0.0,
            "past_dx_mean": float(np.mean(past_dxs)) if past_dxs else 0.0,
            "past_dx_max": float(np.max(past_dxs)) if past_dxs else 0.0,
            "past_dy_sum": float(np.sum(past_dys)) if past_dys else 0.0,
            "past_dy_abs_mean": float(np.mean(np.abs(past_dys))) if past_dys else 0.0,
            "past_disp_len_sum": float(np.sum(past_disp_lens)) if past_disp_lens else 0.0,
            "past_disp_len_mean": float(np.mean(past_disp_lens)) if past_disp_lens else 0.0,
            "past_disp_len_max": float(np.max(past_disp_lens)) if past_disp_lens else 0.0,
            "past_forward_disp_count": float(sum(1 for v in past_dxs if v > 0.0)),
        }

        for z in range(NUM_PITCH_ZONES):
            feat[f"cur_zone_{z}"] = 1.0 if cur_zone == z else 0.0

        cur_ev_bucket = cur_ev_type if cur_ev_type in CURRENT_EVENT_TYPES else "Other"
        for et in CURRENT_EVENT_TYPES:
            feat[f"cur_type_{_slug(et)}"] = 1.0 if cur_ev_bucket == et else 0.0

        cur_pp_bucket = cur_pp if cur_pp in PLAY_PATTERN_VOCAB else "Other"
        for pp in PLAY_PATTERN_VOCAB:
            feat[f"cur_pattern_{_slug(pp)}"] = 1.0 if cur_pp_bucket == pp else 0.0

        for et in WINDOW_COUNT_EVENT_TYPES:
            feat[f"win_count_{_slug(et)}"] = float(win_type_counts[et])

        tabular_rows.append(feat)

    tabular_df = pd.DataFrame(tabular_rows)
    return tabular_df, seq_tensor, seq_mask


def build_causal_feature_bundle(
    events_by_match: dict[int, pd.DataFrame],
    labels_df: pd.DataFrame,
    window_size: int = 8,
) -> CausalFeatureBundle:
    """Build aligned causal tabular features and k-step sequential tensors across matches."""
    if labels_df.empty:
        return CausalFeatureBundle(
            meta_df=labels_df.copy(),
            tabular_df=pd.DataFrame(),
            sequence_tensor=np.zeros(
                (0, window_size, len(SEQUENCE_STEP_FEATURE_NAMES)), dtype=np.float32
            ),
            sequence_mask=np.zeros((0, window_size), dtype=np.bool_),
            feature_names=[],
            spatial_feature_names=list(LAST_STATE_SPATIAL_FEATURES),
            step_feature_names=list(SEQUENCE_STEP_FEATURE_NAMES),
        )

    sorted_labels = labels_df.sort_values(
        by=["match_id", "row_position", "event_index"], kind="mergesort"
    ).reset_index(drop=True)

    tab_parts: list[pd.DataFrame] = []
    seq_parts: list[np.ndarray] = []
    mask_parts: list[np.ndarray] = []

    for match_id, grp in sorted_labels.groupby("match_id", sort=True):
        events_df = events_by_match[int(match_id)]
        tab_df, seq_arr, mask_arr = build_causal_features_for_match(
            events_df=events_df,
            anchors_df=grp,
            window_size=window_size,
        )
        tab_parts.append(tab_df)
        seq_parts.append(seq_arr)
        mask_parts.append(mask_arr)

    full_tab = pd.concat(tab_parts, ignore_index=True)
    full_seq = np.concatenate(seq_parts, axis=0)
    full_mask = np.concatenate(mask_parts, axis=0)

    return CausalFeatureBundle(
        meta_df=sorted_labels,
        tabular_df=full_tab,
        sequence_tensor=full_seq,
        sequence_mask=full_mask,
        feature_names=list(full_tab.columns),
        spatial_feature_names=list(LAST_STATE_SPATIAL_FEATURES),
        step_feature_names=list(SEQUENCE_STEP_FEATURE_NAMES),
    )
