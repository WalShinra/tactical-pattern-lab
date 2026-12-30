"""Faithful event-level occlusion explainability, Sequential Threat Progression, and replays."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from tactical_lab.evaluate import write_json
from tactical_lab.features import CURRENT_EVENT_TYPES
from tactical_lab.labeling import STOPPAGE_EVENT_TYPES, is_set_piece_restart
from tactical_lab.models_tabular import BinaryCalibrator
from tactical_lab.sequence_data import (
    PAD_TOKEN_ID,
    CausalSequenceScaler,
    SequenceDatasetBundle,
)

STP_ACTION_CATEGORIES: tuple[str, ...] = ("Pass", "Carry", "Recovery", "Transition")

DESCRIPTIVE_ATTENTION_LABEL: str = (
    "Supplementary descriptive visualization only (not a causal explanation)."
)

# Priority Qatar 2022 pairings for curated replay selection (order-independent team pairs).
PRIORITY_QATAR_MATCHUPS: tuple[frozenset[str], ...] = (
    frozenset({"Morocco", "Spain"}),
    frozenset({"Argentina", "France"}),
    frozenset({"France", "England"}),
    frozenset({"Morocco", "Portugal"}),
    frozenset({"Argentina", "Netherlands"}),
    frozenset({"Croatia", "Brazil"}),
    frozenset({"Germany", "Japan"}),
    frozenset({"Argentina", "Croatia"}),
    frozenset({"France", "Morocco"}),
    frozenset({"Spain", "Germany"}),
    frozenset({"Portugal", "Switzerland"}),
    frozenset({"England", "Senegal"}),
)

# Priority UEFA Euro 2024 pairings for external-transfer curated replay selection.
PRIORITY_EURO2024_MATCHUPS: tuple[frozenset[str], ...] = (
    frozenset({"Spain", "England"}),
    frozenset({"Spain", "France"}),
    frozenset({"Netherlands", "England"}),
    frozenset({"Spain", "Germany"}),
    frozenset({"Portugal", "France"}),
    frozenset({"England", "Switzerland"}),
    frozenset({"Netherlands", "Turkey"}),
    frozenset({"Spain", "Italy"}),
    frozenset({"Austria", "Netherlands"}),
    frozenset({"Spain", "Georgia"}),
    frozenset({"Germany", "Denmark"}),
    frozenset({"France", "Belgium"}),
)

_TOKEN_ID_TO_EVENT_TYPE: dict[int, str] = {
    idx + 1: name for idx, name in enumerate(CURRENT_EVENT_TYPES)
}


@dataclass(frozen=True)
class OcclusionBatchResult:
    """Faithful event-level occlusion attributions alongside descriptive attention weights."""

    base_probs: np.ndarray  # shape (N,)
    occlusion_delta_p: np.ndarray  # shape (N, k), delta_p_j = p_t - p_occ_j
    descriptive_attention: np.ndarray  # shape (N, k), supplementary descriptive only
    mask: np.ndarray  # shape (N, k), bool
    attention_label: str = DESCRIPTIVE_ATTENTION_LABEL
    attention_is_causal_explanation: bool = False


def compute_transformer_occlusion(
    model: Any,
    continuous_scaled: np.ndarray,
    categorical: np.ndarray,
    mask: np.ndarray,
    *,
    calibrator: BinaryCalibrator | None = None,
    batch_size: int = 512,
    use_amp: bool = True,
    device: str | None = None,
) -> OcclusionBatchResult:
    """Compute faithful event-level occlusion delta_p_t for SmallCausalTransformer.

    For each valid event e_j in the k-event window:
    - If j < last_valid_index (past context event): masks slot j out completely
      (mask[j] = False, continuous[j] = 0.0, categorical[j] = PAD_TOKEN_ID).
    - If j == last_valid_index (current event e_t): zeroes e_t's continuous and
      categorical content while retaining mask[j] = True so readout stays at e_t's
      timestep and aggregates only prior context.
    - Measures delta_p_j = p_t - p_occ_j (positive means e_j increased predicted danger).
    - Also exports last-layer descriptive attention weights tagged explicitly as
      supplementary descriptive visualization only.
    """
    from tactical_lab.models_sequence import SmallCausalTransformer, predict_sequence_model

    if not isinstance(model, SmallCausalTransformer):
        raise TypeError("compute_transformer_occlusion requires a SmallCausalTransformer model.")

    cont = np.asarray(continuous_scaled, dtype=np.float32)
    cat = np.asarray(categorical, dtype=np.int64)
    msk = np.asarray(mask, dtype=np.bool_)
    n_samples, seq_len, _ = cont.shape

    if n_samples == 0:
        return OcclusionBatchResult(
            base_probs=np.zeros(0, dtype=np.float64),
            occlusion_delta_p=np.zeros((0, seq_len), dtype=np.float64),
            descriptive_attention=np.zeros((0, seq_len), dtype=np.float64),
            mask=msk.copy(),
        )

    raw_base, desc_attn = predict_sequence_model(
        model,
        x_cont=cont,
        x_cat=cat,
        mask=msk,
        task="danger_10s",
        batch_size=batch_size,
        use_amp=use_amp,
        device=device,
        return_attention=True,
    )
    base_probs = (
        calibrator.transform(raw_base) if calibrator is not None else raw_base.astype(np.float64)
    )

    # Identify each sample's last valid index (always seq_len - 1 for left-padded windows).
    last_valid_idx = np.zeros(n_samples, dtype=np.int64)
    for i in range(n_samples):
        valid_positions = np.flatnonzero(msk[i])
        last_valid_idx[i] = int(valid_positions[-1]) if len(valid_positions) > 0 else seq_len - 1

    delta_p = np.zeros((n_samples, seq_len), dtype=np.float64)

    for slot in range(seq_len):
        active_rows = np.flatnonzero(msk[:, slot])
        if len(active_rows) == 0:
            continue

        occ_cont = cont[active_rows].copy()
        occ_cat = cat[active_rows].copy()
        occ_mask = msk[active_rows].copy()

        occ_cont[:, slot, :] = 0.0
        occ_cat[:, slot, :] = PAD_TOKEN_ID
        is_past = last_valid_idx[active_rows] != slot
        occ_mask[is_past, slot] = False

        raw_occ = predict_sequence_model(
            model,
            x_cont=occ_cont,
            x_cat=occ_cat,
            mask=occ_mask,
            task="danger_10s",
            batch_size=batch_size,
            use_amp=use_amp,
            device=device,
            return_attention=False,
        )
        assert isinstance(raw_occ, np.ndarray)
        occ_probs = (
            calibrator.transform(raw_occ) if calibrator is not None else raw_occ.astype(np.float64)
        )
        delta_p[active_rows, slot] = base_probs[active_rows] - occ_probs

    return OcclusionBatchResult(
        base_probs=base_probs,
        occlusion_delta_p=delta_p,
        descriptive_attention=desc_attn.astype(np.float64),
        mask=msk.copy(),
    )


def summarize_occlusion_results(
    occlusion: OcclusionBatchResult,
    categorical: np.ndarray,
) -> dict[str, Any]:
    """Aggregate occlusion statistics by lag and event type, plus attention alignment."""
    delta_p = occlusion.occlusion_delta_p
    attn = occlusion.descriptive_attention
    mask = occlusion.mask
    n_samples, seq_len = delta_p.shape

    by_lag: list[dict[str, Any]] = []
    for slot in range(seq_len):
        lag = seq_len - 1 - slot  # lag=0 is current event e_t, lag=7 is e_{t-7}
        valid = mask[:, slot]
        count = int(np.sum(valid))
        if count == 0:
            by_lag.append(
                {
                    "slot": slot,
                    "lag_from_current": lag,
                    "count": 0,
                    "mean_abs_delta_p": 0.0,
                    "mean_signed_delta_p": 0.0,
                    "mean_descriptive_attention": 0.0,
                }
            )
            continue
        vals = delta_p[valid, slot]
        a_vals = attn[valid, slot]
        by_lag.append(
            {
                "slot": slot,
                "lag_from_current": lag,
                "count": count,
                "mean_abs_delta_p": round(float(np.mean(np.abs(vals))), 6),
                "mean_signed_delta_p": round(float(np.mean(vals)), 6),
                "mean_descriptive_attention": round(float(np.mean(a_vals)), 6),
            }
        )

    ev_tokens = categorical[:, :, 0]
    by_event_type: list[dict[str, Any]] = []
    for tok_id, ev_name in sorted(_TOKEN_ID_TO_EVENT_TYPE.items()):
        sel = mask & (ev_tokens == tok_id)
        cnt = int(np.sum(sel))
        if cnt == 0:
            continue
        vals = delta_p[sel]
        by_event_type.append(
            {
                "event_type": ev_name,
                "count": cnt,
                "mean_abs_delta_p": round(float(np.mean(np.abs(vals))), 6),
                "mean_signed_delta_p": round(float(np.mean(vals)), 6),
            }
        )
    by_event_type.sort(key=lambda r: r["mean_abs_delta_p"], reverse=True)

    # Compare faithful occlusion magnitude against descriptive attention on multi-event windows.
    rhos: list[float] = []
    for i in range(n_samples):
        valid_pos = np.flatnonzero(mask[i])
        if len(valid_pos) < 3:
            continue
        occ_abs = np.abs(delta_p[i, valid_pos])
        att_v = attn[i, valid_pos]
        if np.std(occ_abs) > 1e-12 and np.std(att_v) > 1e-12:
            corr = spearmanr(occ_abs, att_v).statistic
            if np.isfinite(corr):
                rhos.append(float(corr))

    return {
        "n_sequences_analyzed": int(n_samples),
        "occlusion_definition": "delta_p_j = p_hat_t - p_hat_occluded(e_j)",
        "descriptive_attention_note": DESCRIPTIVE_ATTENTION_LABEL,
        "descriptive_attention_is_causal_explanation": False,
        "by_lag": by_lag,
        "by_event_type": by_event_type,
        "occlusion_vs_descriptive_attention_spearman": {
            "n_multievent_sequences": len(rhos),
            "mean_spearman_rho": round(float(np.mean(rhos)), 6) if rhos else None,
            "median_spearman_rho": round(float(np.median(rhos)), 6) if rhos else None,
        },
    }


def classify_stp_action_type(event_type: str, play_pattern: str) -> str:
    """Map an open-play StatsBomb event to Pass, Carry, Recovery, Transition, or Other."""
    if play_pattern == "From Counter":
        return "Transition"
    if event_type in ("Ball Recovery", "Interception"):
        return "Recovery"
    if event_type == "Pass":
        return "Pass"
    if event_type in ("Carry", "Dribble"):
        return "Carry"
    return "Other"


def _has_intervening_boundary_event(
    match_events: pd.DataFrame,
    prev_row_pos: int,
    cur_row_pos: int,
    period: int,
    possession: int,
    possession_team_id: int,
) -> bool:
    """Return True if any event between prev_row_pos and cur_row_pos breaks open-play continuity."""
    if cur_row_pos <= prev_row_pos + 1:
        return False
    between = match_events.iloc[prev_row_pos + 1 : cur_row_pos]
    for ev in between.itertuples(index=False):
        if int(ev.period) != period:
            return True
        if int(ev.possession) != possession:
            return True
        if int(ev.possession_team_id) != possession_team_id:
            return True
        if str(ev.event_type) in STOPPAGE_EVENT_TYPES:
            return True
        if is_set_piece_restart(ev):
            return True
    return False


def compute_sequential_threat_progression(
    predictions_df: pd.DataFrame,
    prob_col: str,
    events_by_match: dict[int, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """Compute STP_t = p_hat_t - p_hat_{t-1} strictly between consecutive same-possession events.

    Boundary guarantees:
    - Never computed across match boundaries, period boundaries, or possession changes.
    - Never computed across possession_team_id changes.
    - When events_by_match is provided, checks all intermediate raw events between the two
      consecutive eligible events and suppresses STP across any stoppage or set-piece restart.
    - First eligible event of every possession always receives stp = NaN and stp_valid = False.
    """
    required = {
        "match_id",
        "period",
        "possession",
        "possession_team_id",
        "event_index",
        "event_type",
        prob_col,
    }
    missing = required - set(predictions_df.columns)
    if missing:
        raise ValueError(f"predictions_df missing required columns: {sorted(missing)}")

    if predictions_df.empty:
        out = predictions_df.copy()
        out["play_pattern"] = pd.Series(dtype=str)
        out["possession_team_name"] = pd.Series(dtype=str)
        out["stp_action_category"] = pd.Series(dtype=str)
        out["stp"] = pd.Series(dtype=np.float64)
        out["stp_valid"] = pd.Series(dtype=bool)
        out["stp_prev_event_index"] = pd.Series(dtype=np.float64)
        out["stp_prev_prob"] = pd.Series(dtype=np.float64)
        return out

    sort_cols = ["match_id", "period"]
    if "row_position" in predictions_df.columns:
        sort_cols.append("row_position")
    sort_cols.append("event_index")
    df = predictions_df.sort_values(by=sort_cols, kind="mergesort").reset_index(drop=True)

    # Enrich play_pattern, possession_team_name, and row_position from raw match events if needed.
    row_pos_lookup: dict[tuple[int, int], int] = {}
    play_pattern_lookup: dict[tuple[int, int], str] = {}
    team_name_lookup: dict[int, str] = {}
    if events_by_match is not None:
        for mid, ev_df in events_by_match.items():
            for pos, ev in enumerate(ev_df.itertuples(index=False)):
                key = (int(mid), int(ev.event_index))
                row_pos_lookup[key] = pos
                play_pattern_lookup[key] = str(ev.play_pattern)
                tid = int(ev.possession_team_id)
                if tid not in team_name_lookup and str(ev.possession_team_name):
                    team_name_lookup[tid] = str(ev.possession_team_name)

    if "play_pattern" not in df.columns:
        df["play_pattern"] = [
            play_pattern_lookup.get((int(r.match_id), int(r.event_index)), "Regular Play")
            for r in df.itertuples(index=False)
        ]
    if "possession_team_name" not in df.columns:
        df["possession_team_name"] = [
            team_name_lookup.get(int(r.possession_team_id), f"Team_{int(r.possession_team_id)}")
            for r in df.itertuples(index=False)
        ]

    n = len(df)
    stp_vals = np.full(n, np.nan, dtype=np.float64)
    stp_valid = np.zeros(n, dtype=np.bool_)
    prev_ev_idx = np.full(n, np.nan, dtype=np.float64)
    prev_probs = np.full(n, np.nan, dtype=np.float64)
    action_cats: list[str] = []

    match_arr = df["match_id"].to_numpy(dtype=np.int64)
    period_arr = df["period"].to_numpy(dtype=np.int64)
    poss_arr = df["possession"].to_numpy(dtype=np.int64)
    team_arr = df["possession_team_id"].to_numpy(dtype=np.int64)
    ev_idx_arr = df["event_index"].to_numpy(dtype=np.int64)
    prob_arr = df[prob_col].to_numpy(dtype=np.float64)
    ev_type_arr = df["event_type"].astype(str).to_numpy()
    pp_arr = df["play_pattern"].astype(str).to_numpy()
    has_row_pos_col = "row_position" in df.columns
    row_pos_arr = df["row_position"].to_numpy(dtype=np.int64) if has_row_pos_col else None

    for i in range(n):
        action_cats.append(classify_stp_action_type(str(ev_type_arr[i]), str(pp_arr[i])))
        if i == 0:
            continue

        same_match = match_arr[i] == match_arr[i - 1]
        same_period = period_arr[i] == period_arr[i - 1]
        same_poss = poss_arr[i] == poss_arr[i - 1]
        same_team = team_arr[i] == team_arr[i - 1]
        strictly_forward = ev_idx_arr[i] > ev_idx_arr[i - 1]

        if not (same_match and same_period and same_poss and same_team and strictly_forward):
            continue

        if np.isnan(prob_arr[i]) or np.isnan(prob_arr[i - 1]):
            continue

        mid = int(match_arr[i])
        if events_by_match is not None and mid in events_by_match:
            match_events = events_by_match[mid]
            if row_pos_arr is not None:
                prev_rpos = int(row_pos_arr[i - 1])
                cur_rpos = int(row_pos_arr[i])
            else:
                prev_rpos = row_pos_lookup.get((mid, int(ev_idx_arr[i - 1])), -1)
                cur_rpos = row_pos_lookup.get((mid, int(ev_idx_arr[i])), -1)

            if prev_rpos >= 0 and cur_rpos > prev_rpos:
                cur_raw = match_events.iloc[cur_rpos]
                prev_raw = match_events.iloc[prev_rpos]
                if (
                    str(cur_raw["event_type"]) in STOPPAGE_EVENT_TYPES
                    or is_set_piece_restart(cur_raw)
                    or str(prev_raw["event_type"]) in STOPPAGE_EVENT_TYPES
                    or is_set_piece_restart(prev_raw)
                ):
                    continue
                if _has_intervening_boundary_event(
                    match_events=match_events,
                    prev_row_pos=prev_rpos,
                    cur_row_pos=cur_rpos,
                    period=int(period_arr[i]),
                    possession=int(poss_arr[i]),
                    possession_team_id=int(team_arr[i]),
                ):
                    continue

        stp_vals[i] = float(prob_arr[i] - prob_arr[i - 1])
        stp_valid[i] = True
        prev_ev_idx[i] = float(ev_idx_arr[i - 1])
        prev_probs[i] = float(prob_arr[i - 1])

    df["stp_action_category"] = action_cats
    df["stp"] = stp_vals
    df["stp_valid"] = stp_valid
    df["stp_prev_event_index"] = prev_ev_idx
    df["stp_prev_prob"] = prev_probs
    return df


def aggregate_stp_profiles(
    stp_df: pd.DataFrame,
    prob_col: str,
    matches_df: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """Aggregate Sequential Threat Progression by action type and by team across Qatar 2022."""
    valid_df = stp_df[stp_df["stp_valid"]].copy()

    def _stats(sub: pd.DataFrame) -> dict[str, Any]:
        if sub.empty:
            return {
                "count": 0,
                "mean_stp": 0.0,
                "std_stp": 0.0,
                "median_stp": 0.0,
                "positive_stp_rate": 0.0,
                "mean_danger_prob": 0.0,
            }
        vals = sub["stp"].to_numpy(dtype=np.float64)
        probs = sub[prob_col].to_numpy(dtype=np.float64)
        return {
            "count": int(len(vals)),
            "mean_stp": round(float(np.mean(vals)), 6),
            "std_stp": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
            "median_stp": round(float(np.median(vals)), 6),
            "positive_stp_rate": round(float(np.mean(vals > 0.0)), 6),
            "mean_danger_prob": round(float(np.mean(probs)), 6),
        }

    # Action-type summary covering Pass, Carry, Recovery, Transition (plus Other).
    by_action_type: dict[str, dict[str, Any]] = {}
    for cat in (*STP_ACTION_CATEGORIES, "Other"):
        by_action_type[cat] = _stats(valid_df[valid_df["stp_action_category"] == cat])

    by_raw_event_type: dict[str, dict[str, Any]] = {}
    if not valid_df.empty:
        for ev_type, grp in valid_df.groupby("event_type", sort=True):
            by_raw_event_type[str(ev_type)] = _stats(grp)

    # Map team_id -> matches played from matches_df if available.
    matches_played_map: dict[int, int] = {}
    team_name_from_matches: dict[int, str] = {}
    if matches_df is not None and not matches_df.empty:
        for row in matches_df.itertuples(index=False):
            hid = int(row.home_team_id)
            aid = int(row.away_team_id)
            matches_played_map[hid] = matches_played_map.get(hid, 0) + 1
            matches_played_map[aid] = matches_played_map.get(aid, 0) + 1
            team_name_from_matches[hid] = str(row.home_team_name)
            team_name_from_matches[aid] = str(row.away_team_name)

    team_profiles: list[dict[str, Any]] = []
    if not valid_df.empty:
        for tid_raw, grp in valid_df.groupby("possession_team_id", sort=True):
            tid = int(tid_raw)
            tname = team_name_from_matches.get(
                tid,
                str(grp["possession_team_name"].iloc[0]),
            )
            vals = grp["stp"].to_numpy(dtype=np.float64)
            probs = grp[prob_col].to_numpy(dtype=np.float64)
            n_poss = int(grp[["match_id", "period", "possession"]].drop_duplicates().shape[0])
            n_matches = matches_played_map.get(tid, int(grp["match_id"].nunique()))

            action_breakdown = {
                cat: {
                    "count": int(np.sum(grp["stp_action_category"] == cat)),
                    "mean_stp": (
                        round(
                            float(grp.loc[grp["stp_action_category"] == cat, "stp"].mean()),
                            6,
                        )
                        if bool(np.any(grp["stp_action_category"] == cat))
                        else 0.0
                    ),
                }
                for cat in STP_ACTION_CATEGORIES
            }
            team_profiles.append(
                {
                    "team_id": tid,
                    "team_name": tname,
                    "matches_played": int(n_matches),
                    "n_stp_transitions": int(len(vals)),
                    "n_possessions": n_poss,
                    "mean_stp": round(float(np.mean(vals)), 6),
                    "std_stp": round(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0, 6),
                    "median_stp": round(float(np.median(vals)), 6),
                    "positive_stp_rate": round(float(np.mean(vals > 0.0)), 6),
                    "sum_positive_stp": round(float(np.sum(vals[vals > 0.0])), 6),
                    "mean_danger_prob": round(float(np.mean(probs)), 6),
                    "max_danger_prob": round(float(np.max(probs)), 6),
                    "by_action_type": action_breakdown,
                }
            )

    team_profiles.sort(key=lambda r: r["mean_stp"], reverse=True)

    return {
        "stp_definition": (
            "STP_t = p_hat_t - p_hat_{t-1} computed strictly between consecutive eligible "
            "open-play events within the same match, period, and possession."
        ),
        "overall": {
            "total_eligible_events": int(len(stp_df)),
            "valid_same_possession_transitions": int(len(valid_df)),
            "excluded_boundary_events": int(len(stp_df) - len(valid_df)),
            **_stats(valid_df),
        },
        "by_action_type": by_action_type,
        "by_raw_event_type": by_raw_event_type,
        "team_profiles": team_profiles,
    }


def export_curated_replays(
    *,
    matches_df: pd.DataFrame,
    events_by_match: dict[int, pd.DataFrame],
    sequence_dataset: SequenceDatasetBundle,
    stp_df: pd.DataFrame,
    prob_col: str,
    fold_models: dict[int, Any],
    fold_scalers: dict[int, CausalSequenceScaler],
    fold_calibrators: dict[int, BinaryCalibrator],
    match_to_fold: dict[int, int],
    output_path: Path,
    count: int = 20,
    use_amp: bool = True,
    device: str | None = None,
    priority_matchups: tuple[frozenset[str], ...] | None = None,
    max_per_priority_match: int = 2,
    evaluation_regime: str = "oof_group_5fold",
) -> list[dict[str, Any]]:
    """Export curated possessions with probabilities, STP, and Transformer event occlusion.

    Every sequence is evaluated strictly using the held-out Transformer model, scaler, and
    calibrator mapped for that match_id (either out-of-fold CV or frozen external transfer).
    """
    if stp_df.empty or matches_df.empty:
        write_json([], output_path)
        return []

    active_priorities = (
        priority_matchups if priority_matchups is not None else PRIORITY_QATAR_MATCHUPS
    )

    # Build match metadata lookup.
    match_meta_map: dict[int, dict[str, Any]] = {}
    match_priority: dict[int, int] = {}
    for row in matches_df.itertuples(index=False):
        mid = int(row.match_id)
        home = str(row.home_team_name)
        away = str(row.away_team_name)
        match_meta_map[mid] = {
            "match_id": mid,
            "home_team": home,
            "away_team": away,
            "home_score": int(row.home_score),
            "away_score": int(row.away_score),
            "stage_name": str(row.stage_name) if pd.notna(row.stage_name) else None,
            "match_date": str(row.match_date) if pd.notna(row.match_date) else None,
        }
        pair = frozenset({home, away})
        if pair in active_priorities:
            match_priority[mid] = active_priorities.index(pair)
        else:
            match_priority[mid] = 1000

    # Score candidate possessions with sufficient length and interesting threat progression.
    poss_candidates: list[dict[str, Any]] = []
    for (mid_raw, per_raw, poss_raw), grp in stp_df.groupby(
        ["match_id", "period", "possession"], sort=True
    ):
        mid = int(mid_raw)
        if mid not in match_to_fold:
            continue
        n_elig = int(len(grp))
        if n_elig < 3:
            continue
        probs = grp[prob_col].to_numpy(dtype=np.float64)
        valid_stp = grp.loc[grp["stp_valid"], "stp"].to_numpy(dtype=np.float64)
        peak_prob = float(np.nanmax(probs))
        max_stp = float(np.max(valid_stp)) if len(valid_stp) > 0 else 0.0
        ended_danger = bool(np.any(grp["danger_10s"].to_numpy(dtype=np.int64) == 1))
        score = peak_prob + 0.75 * max(0.0, max_stp) + (0.1 if ended_danger else 0.0)
        poss_candidates.append(
            {
                "match_id": mid,
                "period": int(per_raw),
                "possession": int(poss_raw),
                "possession_team_id": int(grp["possession_team_id"].iloc[0]),
                "possession_team_name": str(grp["possession_team_name"].iloc[0]),
                "n_eligible": n_elig,
                "peak_prob": peak_prob,
                "max_stp": max_stp,
                "ended_danger": ended_danger,
                "priority_rank": match_priority.get(mid, 1000),
                "score": score,
            }
        )

    # Select up to `count` diverse possessions, prioritizing iconic Qatar matchups first
    # (at most 2 possessions per match so all 20 showcase tournament variety).
    poss_candidates.sort(key=lambda c: (c["priority_rank"], -c["score"]))
    selected: list[dict[str, Any]] = []
    per_match_used: dict[int, int] = {}

    for cand in poss_candidates:
        if len(selected) >= count:
            break
        mid = cand["match_id"]
        max_per_match = max_per_priority_match if cand["priority_rank"] < 1000 else 1
        if per_match_used.get(mid, 0) >= max_per_match:
            continue
        selected.append(cand)
        per_match_used[mid] = per_match_used.get(mid, 0) + 1

    # Top up if fewer than `count` possessions were selected (e.g., on small test fixtures).
    if len(selected) < count:
        selected_keys = {(c["match_id"], c["period"], c["possession"]) for c in selected}
        remaining = sorted(poss_candidates, key=lambda c: -c["score"])
        for cand in remaining:
            if len(selected) >= count:
                break
            key = (cand["match_id"], cand["period"], cand["possession"])
            if key in selected_keys:
                continue
            selected.append(cand)
            selected_keys.add(key)

    # Map (match_id, event_index) -> row index in sequence_dataset and stp_df.
    seq_row_map: dict[tuple[int, int], int] = {}
    for row_i, row in enumerate(sequence_dataset.meta_df.itertuples(index=False)):
        seq_row_map[(int(row.match_id), int(row.event_index))] = row_i

    stp_row_map: dict[tuple[int, int], Any] = {}
    for row in stp_df.itertuples(index=False):
        stp_row_map[(int(row.match_id), int(row.event_index))] = row

    replays: list[dict[str, Any]] = []
    for replay_idx, cand in enumerate(selected, start=1):
        mid = cand["match_id"]
        period = cand["period"]
        poss = cand["possession"]
        fold_id = match_to_fold[mid]

        model = fold_models[fold_id]
        scaler = fold_scalers[fold_id]
        calibrator = fold_calibrators[fold_id]

        match_df = events_by_match[mid]
        poss_events = match_df[
            (match_df["period"] == period) & (match_df["possession"] == poss)
        ].reset_index(drop=True)

        # Event index -> event type lookup for annotating occlusion window slots.
        ev_type_by_idx = {
            int(r.event_index): str(r.event_type) for r in poss_events.itertuples(index=False)
        }

        # Identify eligible events in this possession that exist in sequence_dataset.
        elig_seq_indices: list[int] = []
        elig_event_indices: list[int] = []
        for ev in poss_events.itertuples(index=False):
            key = (mid, int(ev.event_index))
            if key in seq_row_map:
                elig_seq_indices.append(seq_row_map[key])
                elig_event_indices.append(int(ev.event_index))

        # Run batched out-of-fold occlusion + descriptive attention for all eligible events.
        occ_by_ev_idx: dict[int, dict[str, Any]] = {}
        if elig_seq_indices:
            idx_arr = np.array(elig_seq_indices, dtype=np.int64)
            cont_scaled = scaler.transform(
                sequence_dataset.continuous[idx_arr],
                sequence_dataset.mask[idx_arr],
            )
            cat_sub = sequence_dataset.categorical[idx_arr]
            mask_sub = sequence_dataset.mask[idx_arr]

            occ_res = compute_transformer_occlusion(
                model=model,
                continuous_scaled=cont_scaled,
                categorical=cat_sub,
                mask=mask_sub,
                calibrator=calibrator,
                batch_size=max(32, len(elig_seq_indices)),
                use_amp=use_amp,
                device=device,
            )

            win_ev_indices = (
                sequence_dataset.window_event_indices[idx_arr]
                if sequence_dataset.window_event_indices is not None
                else None
            )

            for local_i, anchor_ev_idx in enumerate(elig_event_indices):
                occ_steps: list[dict[str, Any]] = []
                attn_steps: list[dict[str, Any]] = []
                for slot in range(mask_sub.shape[1]):
                    if not bool(mask_sub[local_i, slot]):
                        continue
                    w_ev_idx = (
                        int(win_ev_indices[local_i, slot])
                        if win_ev_indices is not None
                        else None
                    )
                    w_ev_type = (
                        ev_type_by_idx.get(w_ev_idx)
                        if w_ev_idx is not None
                        else _TOKEN_ID_TO_EVENT_TYPE.get(int(cat_sub[local_i, slot, 0]), "Other")
                    )
                    occ_steps.append(
                        {
                            "slot": int(slot),
                            "event_index": w_ev_idx,
                            "event_type": w_ev_type,
                            "delta_p": round(float(occ_res.occlusion_delta_p[local_i, slot]), 6),
                        }
                    )
                    attn_steps.append(
                        {
                            "slot": int(slot),
                            "event_index": w_ev_idx,
                            "event_type": w_ev_type,
                            "weight": round(float(occ_res.descriptive_attention[local_i, slot]), 6),
                        }
                    )
                occ_by_ev_idx[anchor_ev_idx] = {
                    "base_prob": round(float(occ_res.base_probs[local_i]), 6),
                    "occlusion_attributions": occ_steps,
                    "descriptive_attention_weights": {
                        "is_causal_explanation": False,
                        "label": DESCRIPTIVE_ATTENTION_LABEL,
                        "values": attn_steps,
                    },
                }

        serialized_events: list[dict[str, Any]] = []
        for ev in poss_events.itertuples(index=False):
            ev_idx = int(ev.event_index)
            stp_row = stp_row_map.get((mid, ev_idx))
            occ_info = occ_by_ev_idx.get(ev_idx)
            cal_prob = (
                round(float(getattr(stp_row, prob_col)), 6)
                if stp_row is not None
                else (occ_info["base_prob"] if occ_info is not None else None)
            )
            stp_delta = (
                round(float(stp_row.stp), 6)
                if (stp_row is not None and bool(stp_row.stp_valid) and pd.notna(stp_row.stp))
                else None
            )
            serialized_events.append(
                {
                    "event_index": ev_idx,
                    "timestamp": str(ev.timestamp),
                    "timestamp_seconds": round(float(ev.timestamp_seconds), 3),
                    "minute": int(ev.minute),
                    "second": int(ev.second),
                    "event_type": str(ev.event_type),
                    "play_pattern": str(ev.play_pattern),
                    "team_id": int(ev.team_id),
                    "team_name": str(ev.team_name),
                    "is_possession_team": bool(ev.is_possession_team),
                    "under_pressure": bool(ev.under_pressure),
                    "x": round(float(ev.x), 2) if pd.notna(ev.x) else None,
                    "y": round(float(ev.y), 2) if pd.notna(ev.y) else None,
                    "end_x": round(float(ev.end_x), 2) if pd.notna(ev.end_x) else None,
                    "end_y": round(float(ev.end_y), 2) if pd.notna(ev.end_y) else None,
                    "is_eligible_danger_event": stp_row is not None,
                    "danger_10s_label": int(stp_row.danger_10s) if stp_row is not None else None,
                    "calibrated_danger_prob": cal_prob,
                    "stp_delta": stp_delta,
                    "occlusion_attributions": (
                        occ_info["occlusion_attributions"] if occ_info is not None else None
                    ),
                    "descriptive_attention_weights": (
                        occ_info["descriptive_attention_weights"] if occ_info is not None else None
                    ),
                }
            )

        replays.append(
            {
                "replay_id": replay_idx,
                "evaluation_regime": evaluation_regime,
                "oof_test_fold": int(fold_id),
                "match": match_meta_map[mid],
                "period": period,
                "possession": poss,
                "possession_team_id": cand["possession_team_id"],
                "possession_team_name": cand["possession_team_name"],
                "play_pattern": str(poss_events["play_pattern"].iloc[0]),
                "ended_in_danger": cand["ended_danger"],
                "peak_danger_prob": round(cand["peak_prob"], 6),
                "max_stp_delta": round(cand["max_stp"], 6),
                "total_events": int(len(serialized_events)),
                "eligible_events": cand["n_eligible"],
                "events": serialized_events,
            }
        )

    write_json(replays, output_path)
    return replays
