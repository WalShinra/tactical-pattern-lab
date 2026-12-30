"""Causal sequence tensor builder, fold-isolated standardization, and ablation transforms."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from tactical_lab.features import (
    CURRENT_EVENT_TYPES,
    PLAY_PATTERN_VOCAB,
    SEQUENCE_STEP_FEATURE_NAMES,
    CausalFeatureBundle,
    build_causal_feature_bundle,
)

# Explicit padding token index shared by all categorical embeddings.
PAD_TOKEN_ID: int = 0

# Continuous causal step features extracted from SEQUENCE_STEP_FEATURE_NAMES.
CONTINUOUS_STEP_FEATURES: tuple[str, ...] = (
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
    "goal_diff_at_t",
    "match_minute",
)

# Categorical step token channels (index 0 reserved for PAD_TOKEN_ID).
CATEGORICAL_STEP_FEATURES: tuple[str, ...] = (
    "event_type",
    "play_pattern",
    "is_possession_team",
)

EVENT_TYPE_VOCAB_SIZE: int = len(CURRENT_EVENT_TYPES) + 1
PLAY_PATTERN_VOCAB_SIZE: int = len(PLAY_PATTERN_VOCAB) + 1
IS_POSSESSION_TEAM_VOCAB_SIZE: int = 3  # 0=PAD, 1=opponent, 2=possession_team

CATEGORICAL_VOCAB_SIZES: tuple[int, int, int] = (
    EVENT_TYPE_VOCAB_SIZE,
    PLAY_PATTERN_VOCAB_SIZE,
    IS_POSSESSION_TEAM_VOCAB_SIZE,
)

# Controlled Phase 2 ablation names.
ABLATION_NAMES: tuple[str, ...] = (
    "no_pressure",
    "k1_no_history",
    "no_spatial",
    "no_tempo_score",
)

_SEQUENCE_ABLATION_DROP_CONTINUOUS: dict[str, frozenset[str]] = {
    "no_pressure": frozenset({"under_pressure"}),
    "no_spatial": frozenset(
        {
            "x",
            "y",
            "dist_to_goal",
            "angle_to_goal",
            "dx_past_only",
            "dy_past_only",
            "disp_len_past_only",
            "has_past_disp",
        }
    ),
    "no_tempo_score": frozenset(
        {
            "delta_t",
            "poss_elapsed_sec",
            "match_minute",
            "goal_diff_at_t",
        }
    ),
}

_TABULAR_ABLATION_DROP_EXACT: dict[str, frozenset[str]] = {
    "no_pressure": frozenset(
        {
            "cur_under_pressure",
            "win_pressure_rate",
            "win_count_pressure",
        }
    ),
    "no_spatial": frozenset(
        {
            "cur_x",
            "cur_y",
            "cur_dist_to_goal",
            "cur_angle_to_goal",
            *(f"cur_zone_{z}" for z in range(9)),
            "win_x_mean",
            "win_x_std",
            "win_x_min",
            "win_x_max",
            "win_y_mean",
            "win_y_std",
            "win_net_progress_x",
            "win_net_progress_y",
            "win_dist_to_goal_change",
            "past_disp_count",
            "past_dx_sum",
            "past_dx_mean",
            "past_dx_max",
            "past_dy_sum",
            "past_dy_abs_mean",
            "past_disp_len_sum",
            "past_disp_len_mean",
            "past_disp_len_max",
            "past_forward_disp_count",
        }
    ),
    "no_tempo_score": frozenset(
        {
            "cur_delta_t",
            "cur_poss_elapsed_sec",
            "cur_match_minute",
            "cur_goal_diff_at_t",
            "cur_period",
            "win_time_span_sec",
            "win_tempo_events_per_sec",
            "win_mean_delta_t",
            "win_max_delta_t",
        }
    ),
}


@dataclass(frozen=True)
class SequenceDatasetBundle:
    """Causal k-step sequence dataset aligned 1-to-1 with Phase 1 eligible samples."""

    meta_df: pd.DataFrame
    continuous: np.ndarray  # shape (N, k, C), float32, unstandardized
    categorical: np.ndarray  # shape (N, k, 3), int64, 0=PAD
    mask: np.ndarray  # shape (N, k), bool (True=valid event, False=left padding)
    targets: np.ndarray  # shape (N,), int64
    match_ids: np.ndarray  # shape (N,), int64
    continuous_feature_names: tuple[str, ...]
    categorical_feature_names: tuple[str, ...]
    categorical_vocab_sizes: tuple[int, ...]
    task: Literal["danger_10s", "next_action"]
    window_size: int
    window_event_indices: np.ndarray | None = None  # shape (N, k), int64, -1 for padding

    def __len__(self) -> int:
        return int(len(self.targets))


class CausalSequenceScaler:
    """Standardizes continuous sequence channels strictly on training fold valid steps.

    Fits per-channel mean and standard deviation using ONLY unmasked (mask == True)
    time steps from the fold's training matches. Padded positions are forced to 0.0
    after transformation so padding tokens never carry non-zero shifted constants.
    """

    def __init__(self, eps: float = 1e-6) -> None:
        self.eps = float(eps)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.fit_match_ids_: frozenset[int] | None = None

    def fit(
        self,
        continuous: np.ndarray,
        mask: np.ndarray,
        match_ids: np.ndarray | None = None,
    ) -> CausalSequenceScaler:
        """Fit mean and std strictly over valid steps (mask == True) of training data."""
        cont = np.asarray(continuous, dtype=np.float64)
        valid_mask = np.asarray(mask, dtype=np.bool_)
        if cont.ndim != 3:
            raise ValueError(f"Expected 3D continuous tensor (N, T, C), got shape {cont.shape}.")
        if valid_mask.shape != cont.shape[:2]:
            raise ValueError(
                f"Mask shape {valid_mask.shape} does not match sequence dims {cont.shape[:2]}."
            )

        n_channels = cont.shape[2]
        if n_channels == 0:
            self.mean_ = np.zeros(0, dtype=np.float32)
            self.std_ = np.ones(0, dtype=np.float32)
        else:
            valid_steps = cont[valid_mask]
            if len(valid_steps) == 0:
                self.mean_ = np.zeros(n_channels, dtype=np.float32)
                self.std_ = np.ones(n_channels, dtype=np.float32)
            else:
                clean_steps = np.nan_to_num(valid_steps, nan=0.0, posinf=0.0, neginf=0.0)
                mean = np.mean(clean_steps, axis=0)
                std = np.std(clean_steps, axis=0)
                std = np.where(std < self.eps, 1.0, std)
                self.mean_ = mean.astype(np.float32)
                self.std_ = std.astype(np.float32)

        if match_ids is not None:
            self.fit_match_ids_ = frozenset(int(m) for m in np.asarray(match_ids).tolist())
        else:
            self.fit_match_ids_ = None
        return self

    def transform(
        self,
        continuous: np.ndarray,
        mask: np.ndarray,
    ) -> np.ndarray:
        """Standardize continuous features and zero out all left-padded positions."""
        if self.mean_ is None or self.std_ is None:
            raise RuntimeError("CausalSequenceScaler must be fitted before calling transform().")
        cont = np.asarray(continuous, dtype=np.float32)
        valid_mask = np.asarray(mask, dtype=np.bool_)
        if cont.shape[2] == 0:
            return np.zeros_like(cont, dtype=np.float32)

        clean = np.nan_to_num(cont, nan=0.0, posinf=0.0, neginf=0.0)
        scaled = (clean - self.mean_[None, None, :]) / self.std_[None, None, :]
        scaled = np.where(valid_mask[:, :, None], scaled, 0.0)
        return scaled.astype(np.float32, copy=False)

    def fit_transform(
        self,
        continuous: np.ndarray,
        mask: np.ndarray,
        match_ids: np.ndarray | None = None,
    ) -> np.ndarray:
        """Fit strictly on training data and return standardized training tensor."""
        self.fit(continuous, mask, match_ids=match_ids)
        return self.transform(continuous, mask)

    def assert_disjoint_from(
        self, eval_match_ids: np.ndarray | list[int] | tuple[int, ...]
    ) -> None:
        """Raise ValueError if any evaluation match_id appeared in the scaler fit set."""
        if self.fit_match_ids_ is None:
            return
        eval_set = {int(m) for m in eval_match_ids}
        overlap = self.fit_match_ids_ & eval_set
        if overlap:
            raise ValueError(
                f"Scaler leakage detected: overlap with evaluation matches {sorted(overlap)[:5]}."
            )


def extract_window_event_indices(
    events_by_match: dict[int, pd.DataFrame],
    sorted_labels: pd.DataFrame,
    window_size: int = 8,
) -> np.ndarray:
    """Extract left-padded StatsBomb event_index values for each causal k-step window.

    Uses the exact same period and possession grouping rules as build_causal_feature_bundle.
    Padded slots hold -1; valid slots hold the event_index of the corresponding match event.
    """
    n_samples = len(sorted_labels)
    if n_samples == 0:
        return np.full((0, window_size), -1, dtype=np.int64)

    out = np.full((n_samples, window_size), -1, dtype=np.int64)
    cursor = 0

    for match_id, grp in sorted_labels.groupby("match_id", sort=True):
        events_df = events_by_match[int(match_id)]
        periods = events_df["period"].to_numpy(dtype=np.int64)
        possessions = events_df["possession"].to_numpy(dtype=np.int64)
        event_indices = events_df["event_index"].to_numpy(dtype=np.int64)

        poss_positions: dict[tuple[int, int], list[int]] = {}
        pos_in_group: dict[int, int] = {}
        for pos in range(len(events_df)):
            key = (int(periods[pos]), int(possessions[pos]))
            grp_list = poss_positions.setdefault(key, [])
            pos_in_group[pos] = len(grp_list)
            grp_list.append(pos)

        for anchor in grp.itertuples(index=False):
            row_pos = int(anchor.row_position)
            key = (int(periods[row_pos]), int(possessions[row_pos]))
            grp_list = poss_positions[key]
            local_end = pos_in_group[row_pos]
            local_start = max(0, local_end - window_size + 1)
            win_positions = grp_list[local_start : local_end + 1]

            pad_offset = window_size - len(win_positions)
            for step_offset, gpos in enumerate(win_positions):
                out[cursor, pad_offset + step_offset] = int(event_indices[gpos])
            cursor += 1

    if cursor != n_samples:
        raise RuntimeError(
            f"Window index alignment mismatch: populated {cursor} of {n_samples} rows."
        )
    return out


def sequence_bundle_from_feature_bundle(
    bundle: CausalFeatureBundle,
    task: Literal["danger_10s", "next_action"],
    window_event_indices: np.ndarray | None = None,
) -> SequenceDatasetBundle:
    """Split a Phase 1 CausalFeatureBundle into continuous and categorical sequence tensors.

    Preserves exact 1-to-1 sample alignment with Phase 1 eligible rows, left-padding mask,
    zero end_x/end_y leakage on e_t, chronological goal_diff_at_t, and canonical coordinates.
    """
    if task == "danger_10s":
        target_col = "danger_10s"
    elif task == "next_action":
        target_col = "next_action_id"
    else:
        raise ValueError(f"Unsupported task: {task!r}. Expected 'danger_10s' or 'next_action'.")

    meta_df = bundle.meta_df.reset_index(drop=True)
    seq_raw = np.asarray(bundle.sequence_tensor, dtype=np.float32)
    mask = np.asarray(bundle.sequence_mask, dtype=np.bool_)
    n_samples, window_size, _ = seq_raw.shape

    step_idx = {name: i for i, name in enumerate(bundle.step_feature_names)}
    if not step_idx:
        step_idx = {name: i for i, name in enumerate(SEQUENCE_STEP_FEATURE_NAMES)}

    cont_indices = [step_idx[name] for name in CONTINUOUS_STEP_FEATURES]
    continuous = seq_raw[:, :, cont_indices].astype(np.float32, copy=True)
    continuous = np.nan_to_num(continuous, nan=0.0, posinf=0.0, neginf=0.0)
    continuous[~mask] = 0.0

    # Shift valid categorical IDs by +1 so index 0 is strictly reserved for PAD_TOKEN_ID.
    ev_raw = np.rint(seq_raw[:, :, step_idx["event_type_id"]]).astype(np.int64)
    pp_raw = np.rint(seq_raw[:, :, step_idx["play_pattern_id"]]).astype(np.int64)
    poss_raw = np.rint(seq_raw[:, :, step_idx["is_possession_team"]]).astype(np.int64)

    ev_tok = np.where(mask, np.clip(ev_raw, 0, len(CURRENT_EVENT_TYPES) - 1) + 1, PAD_TOKEN_ID)
    pp_tok = np.where(mask, np.clip(pp_raw, 0, len(PLAY_PATTERN_VOCAB) - 1) + 1, PAD_TOKEN_ID)
    poss_tok = np.where(mask, np.clip(poss_raw, 0, 1) + 1, PAD_TOKEN_ID)

    categorical = np.stack([ev_tok, pp_tok, poss_tok], axis=-1).astype(np.int64)

    if n_samples == 0:
        targets = np.zeros(0, dtype=np.int64)
        match_ids = np.zeros(0, dtype=np.int64)
    else:
        targets = meta_df[target_col].to_numpy(dtype=np.int64)
        match_ids = meta_df["match_id"].to_numpy(dtype=np.int64)

    return SequenceDatasetBundle(
        meta_df=meta_df,
        continuous=continuous,
        categorical=categorical,
        mask=mask.copy(),
        targets=targets,
        match_ids=match_ids,
        continuous_feature_names=CONTINUOUS_STEP_FEATURES,
        categorical_feature_names=CATEGORICAL_STEP_FEATURES,
        categorical_vocab_sizes=CATEGORICAL_VOCAB_SIZES,
        task=task,
        window_size=window_size,
        window_event_indices=(
            window_event_indices.copy() if window_event_indices is not None else None
        ),
    )


def build_sequence_dataset(
    events_by_match: dict[int, pd.DataFrame],
    labels_df: pd.DataFrame,
    task: Literal["danger_10s", "next_action"],
    window_size: int = 8,
    feature_bundle: CausalFeatureBundle | None = None,
) -> SequenceDatasetBundle:
    """Build causal k-step sequence tensors aligned strictly with Phase 1 eligible samples."""
    bundle = (
        feature_bundle
        if feature_bundle is not None
        else build_causal_feature_bundle(
            events_by_match=events_by_match,
            labels_df=labels_df,
            window_size=window_size,
        )
    )
    win_indices = extract_window_event_indices(
        events_by_match=events_by_match,
        sorted_labels=bundle.meta_df,
        window_size=window_size,
    )
    return sequence_bundle_from_feature_bundle(
        bundle=bundle,
        task=task,
        window_event_indices=win_indices,
    )


def apply_sequence_ablation(
    dataset: SequenceDatasetBundle,
    ablation_name: str,
) -> SequenceDatasetBundle:
    """Apply one of the controlled Phase 2 feature/window ablations to a SequenceDatasetBundle."""
    if ablation_name == "full":
        return dataset

    if ablation_name == "k1_no_history":
        # Keep only the final slot (current event e_t, window length k=1).
        # Past displacement channels are already strictly 0.0 on e_t, and dropping them
        # avoids dead constant channels.
        drop_past = {"dx_past_only", "dy_past_only", "disp_len_past_only", "has_past_disp"}
        keep_idx = [
            i for i, name in enumerate(dataset.continuous_feature_names) if name not in drop_past
        ]
        keep_names = tuple(dataset.continuous_feature_names[i] for i in keep_idx)
        return SequenceDatasetBundle(
            meta_df=dataset.meta_df,
            continuous=dataset.continuous[:, -1:, keep_idx].copy(),
            categorical=dataset.categorical[:, -1:, :].copy(),
            mask=dataset.mask[:, -1:].copy(),
            targets=dataset.targets,
            match_ids=dataset.match_ids,
            continuous_feature_names=keep_names,
            categorical_feature_names=dataset.categorical_feature_names,
            categorical_vocab_sizes=dataset.categorical_vocab_sizes,
            task=dataset.task,
            window_size=1,
            window_event_indices=(
                dataset.window_event_indices[:, -1:].copy()
                if dataset.window_event_indices is not None
                else None
            ),
        )

    if ablation_name not in _SEQUENCE_ABLATION_DROP_CONTINUOUS:
        raise ValueError(
            f"Unknown ablation_name: {ablation_name!r}. "
            f"Expected 'full' or one of {ABLATION_NAMES}."
        )

    drop_set = _SEQUENCE_ABLATION_DROP_CONTINUOUS[ablation_name]
    keep_idx = [
        i for i, name in enumerate(dataset.continuous_feature_names) if name not in drop_set
    ]
    keep_names = tuple(dataset.continuous_feature_names[i] for i in keep_idx)

    return SequenceDatasetBundle(
        meta_df=dataset.meta_df,
        continuous=dataset.continuous[:, :, keep_idx].copy(),
        categorical=dataset.categorical.copy(),
        mask=dataset.mask.copy(),
        targets=dataset.targets,
        match_ids=dataset.match_ids,
        continuous_feature_names=keep_names,
        categorical_feature_names=dataset.categorical_feature_names,
        categorical_vocab_sizes=dataset.categorical_vocab_sizes,
        task=dataset.task,
        window_size=dataset.window_size,
        window_event_indices=(
            dataset.window_event_indices.copy()
            if dataset.window_event_indices is not None
            else None
        ),
    )


def filter_tabular_ablation_columns(
    feature_names: list[str],
    ablation_name: str,
) -> list[str]:
    """Return the retained tabular feature columns for a controlled Phase 2 ablation."""
    if ablation_name == "full":
        return list(feature_names)

    if ablation_name == "k1_no_history":
        # Current event attributes only (no window aggregates or past displacements).
        return [c for c in feature_names if c.startswith("cur_")]

    if ablation_name not in _TABULAR_ABLATION_DROP_EXACT:
        raise ValueError(
            f"Unknown ablation_name: {ablation_name!r}. "
            f"Expected 'full' or one of {ABLATION_NAMES}."
        )

    drop_set = _TABULAR_ABLATION_DROP_EXACT[ablation_name]
    return [c for c in feature_names if c not in drop_set]
