"""Anti-leakage unit tests for causal features, score reconstruction, and window parity."""

from __future__ import annotations

import numpy as np
import pandas as pd

from tactical_lab.data import parse_match_events
from tactical_lab.features import (
    SEQUENCE_STEP_FEATURE_NAMES,
    build_causal_feature_bundle,
    compute_chronological_goal_diff,
)
from tests.conftest import make_sb_event


def test_zero_end_x_end_y_leakage_for_current_event_et() -> None:
    """Mutating end_x/end_y of e_t must produce bit-for-bit identical features and tensors."""
    raw_base = [
        make_sb_event(
            index=1,
            timestamp="00:01:00.000",
            possession=1,
            event_type="Pass",
            location=[30.0, 40.0],
            end_location=[50.0, 45.0],
        ),
        make_sb_event(
            index=2,
            timestamp="00:01:02.000",
            possession=1,
            event_type="Carry",
            location=[50.0, 45.0],
            end_location=[62.0, 38.0],
        ),
        make_sb_event(
            index=3,
            timestamp="00:01:04.000",
            possession=1,
            event_type="Pass",
            location=[62.0, 38.0],
            end_location=[85.0, 40.0],
        ),
    ]
    raw_mutated = [dict(ev) for ev in raw_base]
    raw_mutated[2] = make_sb_event(
        index=3,
        timestamp="00:01:04.000",
        possession=1,
        event_type="Pass",
        location=[62.0, 38.0],
        end_location=[9999.0, -9999.0],  # Extreme mutation on e_t end_location
    )

    df_base = parse_match_events(raw_base, match_id=10)
    df_mut = parse_match_events(raw_mutated, match_id=10)

    anchors = pd.DataFrame([{"match_id": 10, "row_position": 2, "event_index": 3, "danger_10s": 0}])
    b_base = build_causal_feature_bundle({10: df_base}, anchors, window_size=8)
    b_mut = build_causal_feature_bundle({10: df_mut}, anchors, window_size=8)

    pd.testing.assert_frame_equal(b_base.tabular_df, b_mut.tabular_df)
    np.testing.assert_array_equal(b_base.sequence_tensor, b_mut.sequence_tensor)
    np.testing.assert_array_equal(b_base.sequence_mask, b_mut.sequence_mask)

    # Verify e_t slot (index -1) explicitly has zero displacement and has_past_disp == 0.
    dx_i = SEQUENCE_STEP_FEATURE_NAMES.index("dx_past_only")
    dy_i = SEQUENCE_STEP_FEATURE_NAMES.index("dy_past_only")
    has_i = SEQUENCE_STEP_FEATURE_NAMES.index("has_past_disp")
    assert b_base.sequence_tensor[0, -1, dx_i] == 0.0
    assert b_base.sequence_tensor[0, -1, dy_i] == 0.0
    assert b_base.sequence_tensor[0, -1, has_i] == 0.0

    # Past events e_{t-2} (dx=+20, dy=+5) and e_{t-1} (dx=+12, dy=-7) ARE aggregated.
    assert b_base.tabular_df.loc[0, "past_dx_sum"] == 32.0
    assert b_base.tabular_df.loc[0, "past_dy_sum"] == -2.0
    assert b_base.tabular_df.loc[0, "past_disp_count"] == 2.0


def test_causal_window_zero_future_bleed_and_boundary_isolation() -> None:
    """Verify causal k=8 window never bleeds across future events, possessions, or periods."""
    raw = [
        # Period 1, Possession 1 (2 events)
        make_sb_event(
            index=1,
            period=1,
            timestamp="00:01:00.000",
            possession=1,
            event_type="Pass",
            location=[20.0, 20.0],
            end_location=[40.0, 20.0],
        ),
        make_sb_event(
            index=2,
            period=1,
            timestamp="00:01:02.000",
            possession=1,
            event_type="Carry",
            location=[40.0, 20.0],
            end_location=[50.0, 20.0],
        ),
        # Period 1, Possession 2 (1 event) -> must NOT include Possession 1 events
        make_sb_event(
            index=3,
            period=1,
            timestamp="00:01:04.000",
            possession=2,
            event_type="Pass",
            location=[70.0, 50.0],
            end_location=[80.0, 50.0],
        ),
        # Period 2, Possession 2 (same possession ID, new period): must NOT include Period 1
        make_sb_event(
            index=4,
            period=2,
            timestamp="00:00:05.000",
            possession=2,
            event_type="Pass",
            location=[60.0, 40.0],
            end_location=[75.0, 40.0],
        ),
        # Future event in Period 2, Possession 2 after idx=4 -> must NOT affect idx=4
        make_sb_event(
            index=5,
            period=2,
            timestamp="00:00:07.000",
            possession=2,
            event_type="Shot",
            location=[105.0, 40.0],
            shot_type="Open Play",
            shot_outcome="Goal",
        ),
    ]
    df = parse_match_events(raw, match_id=20)
    anchors = pd.DataFrame(
        [
            {"match_id": 20, "row_position": 2, "event_index": 3, "danger_10s": 0},
            {"match_id": 20, "row_position": 3, "event_index": 4, "danger_10s": 1},
        ]
    )
    bundle = build_causal_feature_bundle({20: df}, anchors, window_size=8)

    # Anchor at idx=3 (start of possession 2): window length strictly 1, zero past displacements.
    assert bundle.tabular_df.loc[0, "win_len"] == 1.0
    assert int(bundle.sequence_mask[0].sum()) == 1
    assert bundle.tabular_df.loc[0, "past_disp_count"] == 0.0

    # Anchor at idx=4 (start of period 2): window length strictly 1 (no Period 1 or future bleed).
    assert bundle.tabular_df.loc[1, "win_len"] == 1.0
    assert int(bundle.sequence_mask[1].sum()) == 1
    assert bundle.tabular_df.loc[1, "cur_x"] == 60.0
    assert bundle.tabular_df.loc[1, "win_x_mean"] == 60.0

    # Tabular-sequential parity check: win_len == mask sum and x mean matches tensor valid entries.
    x_idx = SEQUENCE_STEP_FEATURE_NAMES.index("x")
    for i in range(len(anchors)):
        valid_mask = bundle.sequence_mask[i]
        assert int(valid_mask.sum()) == int(bundle.tabular_df.loc[i, "win_len"])
        np.testing.assert_allclose(
            bundle.tabular_df.loc[i, "win_x_mean"],
            float(bundle.sequence_tensor[i, valid_mask, x_idx].mean()),
            rtol=1e-5,
        )


def test_chronological_score_reconstruction_no_final_score_leakage() -> None:
    """goal_diff_at_t tracks prior goals and Own Goal For without double counting."""
    raw = [
        # Event 1 (Team A): score is 0-0 -> goal_diff_at_t = 0
        make_sb_event(
            index=1,
            period=1,
            timestamp="00:05:00.000",
            possession=1,
            possession_team_id=100,
            team_id=100,
            event_type="Pass",
            location=[50.0, 40.0],
        ),
        # Event 2 (Team A Shot Goal): AT event 2, score BEFORE event 2 is still 0-0 -> goal_diff = 0
        make_sb_event(
            index=2,
            period=1,
            timestamp="00:10:00.000",
            possession=1,
            possession_team_id=100,
            team_id=100,
            event_type="Shot",
            location=[105.0, 40.0],
            shot_type="Open Play",
            shot_outcome="Goal",
        ),
        # Event 3 (Team B): score is now A=1, B=0 -> from Team B perspective goal_diff = -1
        make_sb_event(
            index=3,
            period=1,
            timestamp="00:11:00.000",
            possession=2,
            possession_team_id=200,
            team_id=200,
            event_type="Pass",
            location=[60.0, 40.0],
        ),
        # Events 4 & 5: Own Goal For (Team B) + Own Goal Against (Team A) -> increment Team B once
        make_sb_event(
            index=4,
            period=1,
            timestamp="00:20:00.000",
            possession=2,
            possession_team_id=200,
            team_id=200,
            event_type="Own Goal For",
            location=[110.0, 40.0],
        ),
        make_sb_event(
            index=5,
            period=1,
            timestamp="00:20:00.000",
            possession=2,
            possession_team_id=200,
            team_id=100,
            event_type="Own Goal Against",
            location=[10.0, 40.0],
        ),
        # Event 6 (Team A): score is A=1, B=1 -> goal_diff = 0
        make_sb_event(
            index=6,
            period=2,
            timestamp="00:01:00.000",
            possession=3,
            possession_team_id=100,
            team_id=100,
            event_type="Pass",
            location=[60.0, 40.0],
        ),
        # Event 7 (Period 5 penalty shootout Goal by Team A): must NOT alter regular-time score diff
        make_sb_event(
            index=7,
            period=5,
            timestamp="00:00:10.000",
            possession=4,
            possession_team_id=100,
            team_id=100,
            event_type="Shot",
            location=[108.0, 40.0],
            shot_type="Penalty",
            shot_outcome="Goal",
        ),
        make_sb_event(
            index=8,
            period=5,
            timestamp="00:00:40.000",
            possession=5,
            possession_team_id=200,
            team_id=200,
            event_type="Shot",
            location=[108.0, 40.0],
            shot_type="Penalty",
            shot_outcome="Saved",
        ),
    ]
    df = parse_match_events(raw, match_id=30)
    gds = compute_chronological_goal_diff(df)
    assert gds.tolist() == [0, 0, -1, -1, 0, 0, 0, 0]
