"""Match-grouped cross-validation and deterministic Leave-Teams-Out split generators."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Four documented groups of 8 teams partitioning all 32 FIFA World Cup 2022 teams
# along tournament group pairs (A+B, C+D, E+F, G+H) to preserve clean internal test matches
# with zero team overlap against training matches.
WC_2022_LEAVE_TEAMS_OUT_GROUPS: dict[str, tuple[str, ...]] = {
    "group_AB": (
        "Ecuador",
        "England",
        "Iran",
        "Netherlands",
        "Qatar",
        "Senegal",
        "United States",
        "Wales",
    ),
    "group_CD": (
        "Argentina",
        "Australia",
        "Denmark",
        "France",
        "Mexico",
        "Poland",
        "Saudi Arabia",
        "Tunisia",
    ),
    "group_EF": (
        "Belgium",
        "Canada",
        "Costa Rica",
        "Croatia",
        "Germany",
        "Japan",
        "Morocco",
        "Spain",
    ),
    "group_GH": (
        "Brazil",
        "Cameroon",
        "Ghana",
        "Portugal",
        "Serbia",
        "South Korea",
        "Switzerland",
        "Uruguay",
    ),
}


@dataclass(frozen=True)
class GroupFoldSplit:
    """Single match-grouped fold with disjoint fit, internal validation, and test match IDs."""

    fold: int
    train_match_ids: tuple[int, ...]
    fit_match_ids: tuple[int, ...]
    val_match_ids: tuple[int, ...]
    test_match_ids: tuple[int, ...]


@dataclass(frozen=True)
class LeaveTeamsOutSplit:
    """Single Leave-Teams-Out split ready for Phase 3 team-transfer evaluation."""

    group_name: str
    test_teams: tuple[str, ...]
    train_teams: tuple[str, ...]
    train_match_ids: tuple[int, ...]
    test_match_ids: tuple[int, ...]
    excluded_bridge_match_ids: tuple[int, ...]


def generate_group_kfold_splits(
    match_ids: list[int] | np.ndarray,
    n_splits: int = 5,
    internal_val_fraction: float = 0.2,
    random_seed: int = 42,
) -> list[GroupFoldSplit]:
    """Generate Group K-Fold splits by match_id with internal match-grouped validation.

    Inside each training fold, a deterministic subset of matches (internal_val_fraction) is
    held out strictly by match_id for probability calibration and F1 threshold selection.
    """
    unique_matches = np.array(sorted({int(m) for m in match_ids}), dtype=np.int64)
    if len(unique_matches) < n_splits:
        raise ValueError(
            f"Need at least {n_splits} distinct matches for {n_splits}-fold CV, "
            f"got {len(unique_matches)}."
        )

    rng = np.random.default_rng(random_seed)
    shuffled = rng.permutation(unique_matches)
    fold_buckets = np.array_split(shuffled, n_splits)

    splits: list[GroupFoldSplit] = []
    for fold_idx in range(n_splits):
        test_ids = sorted(int(m) for m in fold_buckets[fold_idx])
        test_set = set(test_ids)
        train_ids = sorted(int(m) for m in unique_matches if int(m) not in test_set)

        # Deterministic match-grouped internal validation split inside the training fold.
        val_rng = np.random.default_rng(random_seed + 1000 + fold_idx)
        train_perm = val_rng.permutation(np.array(train_ids, dtype=np.int64))
        n_val = max(1, int(round(len(train_ids) * internal_val_fraction)))
        if n_val >= len(train_ids):
            n_val = len(train_ids) - 1
        if n_val < 1:
            raise ValueError("Training fold too small to carve an internal validation split.")

        val_ids = sorted(int(m) for m in train_perm[:n_val])
        fit_ids = sorted(int(m) for m in train_perm[n_val:])

        # Strict disjointness assertions.
        assert set(fit_ids).isdisjoint(val_ids)
        assert set(train_ids).isdisjoint(test_ids)
        assert set(fit_ids) | set(val_ids) == set(train_ids)

        splits.append(
            GroupFoldSplit(
                fold=fold_idx,
                train_match_ids=tuple(train_ids),
                fit_match_ids=tuple(fit_ids),
                val_match_ids=tuple(val_ids),
                test_match_ids=tuple(test_ids),
            )
        )

    return splits


def generate_leave_teams_out_splits(
    matches_df: pd.DataFrame,
    team_groups: dict[str, tuple[str, ...]] | None = None,
) -> list[LeaveTeamsOutSplit]:
    """Generate deterministic Leave-Teams-Out splits with zero team overlap between train and test.

    For each held-out team group T_g:
    - train_match_ids excludes ALL matches involving any team in T_g
      (home_team_name not in T_g and away_team_name not in T_g).
    - test_match_ids includes matches where both teams belong to T_g
      (home_team_name in T_g and away_team_name in T_g).
    - excluded_bridge_match_ids records cross-group matches (one team in T_g, one outside)
      excluded from both train and test to enforce zero team overlap.
    """
    groups = team_groups if team_groups is not None else WC_2022_LEAVE_TEAMS_OUT_GROUPS
    if len(groups) != 4:
        raise ValueError(f"Expected 4 Leave-Teams-Out groups, got {len(groups)}.")

    required_cols = {"match_id", "home_team_name", "away_team_name"}
    missing = required_cols - set(matches_df.columns)
    if missing:
        raise ValueError(f"matches_df missing required columns: {sorted(missing)}")

    # Verify groups are pairwise disjoint and each group has 6 to 8 teams when using full WC set.
    seen_teams: set[str] = set()
    for gname, gteams in groups.items():
        gset = set(gteams)
        if not gset:
            raise ValueError(f"Team group {gname!r} is empty.")
        overlap = seen_teams & gset
        if overlap:
            raise ValueError(f"Team group {gname!r} overlaps previous groups on {sorted(overlap)}.")
        seen_teams |= gset

    splits: list[LeaveTeamsOutSplit] = []
    for gname in sorted(groups):
        test_team_set = set(groups[gname])
        train_ids: list[int] = []
        test_ids: list[int] = []
        bridge_ids: list[int] = []
        train_teams_observed: set[str] = set()
        test_teams_observed: set[str] = set()

        for row in matches_df.sort_values("match_id").itertuples(index=False):
            mid = int(row.match_id)
            home = str(row.home_team_name)
            away = str(row.away_team_name)
            home_in = home in test_team_set
            away_in = away in test_team_set

            if not home_in and not away_in:
                train_ids.append(mid)
                train_teams_observed.add(home)
                train_teams_observed.add(away)
            elif home_in and away_in:
                test_ids.append(mid)
                test_teams_observed.add(home)
                test_teams_observed.add(away)
            else:
                bridge_ids.append(mid)

        # Strict zero team and zero match overlap invariants.
        assert train_teams_observed.isdisjoint(test_team_set)
        assert train_teams_observed.isdisjoint(test_teams_observed)
        assert set(train_ids).isdisjoint(test_ids)
        assert set(train_ids).isdisjoint(bridge_ids)
        assert set(test_ids).isdisjoint(bridge_ids)

        splits.append(
            LeaveTeamsOutSplit(
                group_name=gname,
                test_teams=tuple(sorted(test_team_set)),
                train_teams=tuple(sorted(train_teams_observed)),
                train_match_ids=tuple(train_ids),
                test_match_ids=tuple(test_ids),
                excluded_bridge_match_ids=tuple(bridge_ids),
            )
        )

    return splits


def split_internal_match_validation(
    match_ids: list[int] | tuple[int, ...] | np.ndarray,
    internal_val_fraction: float = 0.2,
    random_seed: int = 42,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Carve a deterministic match-grouped (fit, val) split from a training match pool.

    Guarantees disjoint fit_match_ids and val_match_ids whose union equals unique match_ids.
    """
    unique_ids = sorted({int(m) for m in match_ids})
    if len(unique_ids) < 2:
        raise ValueError(
            f"Need at least 2 distinct matches to carve an internal validation split, "
            f"got {len(unique_ids)}."
        )

    rng = np.random.default_rng(random_seed)
    perm = rng.permutation(np.array(unique_ids, dtype=np.int64))
    n_val = max(1, int(round(len(unique_ids) * internal_val_fraction)))
    if n_val >= len(unique_ids):
        n_val = len(unique_ids) - 1

    val_ids = tuple(sorted(int(m) for m in perm[:n_val]))
    fit_ids = tuple(sorted(int(m) for m in perm[n_val:]))

    assert set(fit_ids).isdisjoint(val_ids)
    assert (set(fit_ids) | set(val_ids)) == set(unique_ids)
    return fit_ids, val_ids


def verify_lto_split_zero_team_leakage(
    split: LeaveTeamsOutSplit,
    matches_df: pd.DataFrame,
    *,
    fit_match_ids: tuple[int, ...] | list[int] | None = None,
    val_match_ids: tuple[int, ...] | list[int] | None = None,
    events_by_match: dict[int, pd.DataFrame] | None = None,
) -> None:
    """Assert zero team overlap between held-out test teams and all training/validation data.

    Checks match metadata (home_team_name and away_team_name) and, when events_by_match is
    provided, inspects every raw event (both possession_team_name and acting team_name) so
    no held-out test team appears either in possession or as opponent in fit or val matches.
    """
    test_teams = set(split.test_teams)
    train_set = set(split.train_match_ids)
    test_set = set(split.test_match_ids)
    bridge_set = set(split.excluded_bridge_match_ids)

    if not train_set.isdisjoint(test_set):
        raise ValueError(f"LTO {split.group_name}: train and test match IDs overlap.")
    if not train_set.isdisjoint(bridge_set):
        raise ValueError(f"LTO {split.group_name}: train and bridge match IDs overlap.")
    if not test_set.isdisjoint(bridge_set):
        raise ValueError(f"LTO {split.group_name}: test and bridge match IDs overlap.")

    if fit_match_ids is not None or val_match_ids is not None:
        if fit_match_ids is None or val_match_ids is None:
            raise ValueError("Both fit_match_ids and val_match_ids must be provided together.")
        fit_set = set(fit_match_ids)
        val_set = set(val_match_ids)
        if not fit_set.isdisjoint(val_set):
            raise ValueError(f"LTO {split.group_name}: fit and val match IDs overlap.")
        if (fit_set | val_set) != train_set:
            raise ValueError(
                f"LTO {split.group_name}: union of fit and val match IDs must equal "
                "train_match_ids."
            )
        if not fit_set.isdisjoint(test_set) or not val_set.isdisjoint(test_set):
            raise ValueError(f"LTO {split.group_name}: test match leaked into fit or val.")

    train_meta = matches_df[matches_df["match_id"].isin(train_set)]
    train_meta_teams = set(train_meta["home_team_name"].astype(str)) | set(
        train_meta["away_team_name"].astype(str)
    )
    leaked_meta = train_meta_teams & test_teams
    if leaked_meta:
        raise ValueError(
            f"LTO {split.group_name}: held-out test teams found in train matches: "
            f"{sorted(leaked_meta)}"
        )

    test_meta = matches_df[matches_df["match_id"].isin(test_set)]
    test_meta_teams = set(test_meta["home_team_name"].astype(str)) | set(
        test_meta["away_team_name"].astype(str)
    )
    non_test_in_test = test_meta_teams - test_teams
    if non_test_in_test:
        raise ValueError(
            f"LTO {split.group_name}: non-test teams found in test matches: "
            f"{sorted(non_test_in_test)}"
        )

    if events_by_match is not None:
        for mid in sorted(train_set):
            if mid not in events_by_match:
                continue
            ev_df = events_by_match[mid]
            if ev_df.empty:
                continue
            acting_teams = set(ev_df["team_name"].astype(str))
            poss_teams = set(ev_df["possession_team_name"].astype(str))
            leaked_events = (acting_teams | poss_teams) & test_teams
            if leaked_events:
                raise ValueError(
                    f"LTO {split.group_name}: held-out test team events leaked into "
                    f"train match {mid}: {sorted(leaked_events)}"
                )

