"""Anti-leakage unit tests for Danger-10s labeling and Next-Action FSM."""

from __future__ import annotations

import json
from pathlib import Path

from tactical_lab.data import parse_match_events
from tactical_lab.labeling import (
    export_audit_sequences,
    label_danger_10s_match,
    label_dataset,
    label_next_action_match,
)
from tests.conftest import make_sb_event


def test_danger_10s_equal_timestamp_tie_breaking_and_horizon_bounds() -> None:
    """Equal timestamps break strictly by event_index; exact 10.0s included, 10.001s excluded."""
    raw = [
        # Event 1 at t=10.000s (outside box): Carry into box at exact t=20.000s (10.0s) -> y=1
        make_sb_event(
            index=1,
            period=1,
            timestamp="00:00:10.000",
            possession=1,
            event_type="Pass",
            location=[70.0, 40.0],
            end_location=[80.0, 40.0],
        ),
        # Event 2 at t=19.999s (outside box), idx=2
        make_sb_event(
            index=2,
            period=1,
            timestamp="00:00:19.999",
            possession=1,
            event_type="Ball Receipt*",
            location=[80.0, 40.0],
        ),
        # Event 3 at t=20.000s, idx=3: Ball Receipt* at same timestamp as Carry into box (idx=4)
        make_sb_event(
            index=3,
            period=1,
            timestamp="00:00:20.000",
            possession=1,
            event_type="Ball Receipt*",
            location=[95.0, 40.0],
        ),
        # Event 4 at t=20.000s, idx=4: Carry into box triggers idx=3 (same ts, higher index),
        # and does NOT trigger itself (strictly subsequent).
        make_sb_event(
            index=4,
            period=1,
            timestamp="00:00:20.000",
            possession=1,
            event_type="Carry",
            location=[95.0, 40.0],
            end_location=[105.0, 40.0],
        ),
        # Event 5 at t=20.000s, idx=5: Pass outside box after idx=4 -> idx=4 cannot leak
        # backward, and no subsequent danger event exists -> y=0!
        make_sb_event(
            index=5,
            period=1,
            timestamp="00:00:20.000",
            possession=1,
            event_type="Pass",
            location=[90.0, 40.0],
            end_location=[85.0, 40.0],
        ),
        # Possession 2: event at t=40.000s, Shot at t=50.001s (10.001s later) -> y=0!
        make_sb_event(
            index=6,
            period=1,
            timestamp="00:00:40.000",
            possession=2,
            event_type="Pass",
            location=[75.0, 40.0],
            end_location=[88.0, 40.0],
        ),
        make_sb_event(
            index=7,
            period=1,
            timestamp="00:00:50.001",
            possession=2,
            event_type="Shot",
            location=[106.0, 40.0],
            shot_type="Open Play",
            shot_outcome="Saved",
        ),
        # Period end well after all events so none are right-censored
        make_sb_event(
            index=8,
            period=1,
            timestamp="00:02:00.000",
            possession=2,
            event_type="Half End",
        ),
    ]

    df = parse_match_events(raw, match_id=1)
    labeled, _ = label_danger_10s_match(df, horizon_seconds=10.0)
    by_idx = dict(zip(labeled["event_index"], labeled["danger_10s"], strict=True))

    assert by_idx[1] == 1  # exactly 10.0s before Carry into box at idx=4
    assert by_idx[2] == 1  # 0.001s before Carry into box at idx=4
    assert by_idx[3] == 1  # equal timestamp, strictly greater event_index (4 > 3)
    assert by_idx[4] == 0  # Carry itself cannot self-label; no later danger event
    assert by_idx[5] == 0  # equal timestamp, idx=4 < idx=5 must NOT leak
    assert by_idx[6] == 0  # Shot at 10.001s exceeds 10.0s horizon
    assert 7 not in by_idx  # Shot is excluded at time t


def test_danger_10s_period_censoring_possession_isolation_and_exclusions() -> None:
    """Verify period right-censoring, possession boundary isolation, box/set-piece/penalty rules."""
    raw = [
        # Set-piece restart (Corner) -> excluded at time t
        make_sb_event(
            index=1,
            period=1,
            timestamp="00:01:00.000",
            possession=1,
            event_type="Pass",
            pass_type="Corner",
            location=[120.0, 0.0],
            end_location=[100.0, 40.0],
        ),
        # Already inside opponent penalty box (x=102, y=40) -> excluded at time t
        make_sb_event(
            index=2,
            period=1,
            timestamp="00:01:02.000",
            possession=1,
            event_type="Pass",
            location=[102.0, 40.0],
            end_location=[105.0, 40.0],
        ),
        # Open-play Pass outside box followed only by Penalty Shot -> Penalty does not trigger
        make_sb_event(
            index=3,
            period=1,
            timestamp="00:02:00.000",
            possession=2,
            event_type="Pass",
            location=[80.0, 40.0],
            end_location=[95.0, 40.0],
        ),
        make_sb_event(
            index=4,
            period=1,
            timestamp="00:02:04.000",
            possession=2,
            event_type="Shot",
            location=[108.0, 40.0],
            shot_type="Penalty",
            shot_outcome="Goal",
        ),
        # Possession 3 ends before 10s, followed 2s later by Shot in Possession 4 -> y=0
        make_sb_event(
            index=5,
            period=1,
            timestamp="00:03:00.000",
            possession=3,
            event_type="Carry",
            location=[70.0, 40.0],
            end_location=[75.0, 40.0],
        ),
        make_sb_event(
            index=6,
            period=1,
            timestamp="00:03:02.000",
            possession=4,
            event_type="Shot",
            location=[105.0, 40.0],
            shot_type="Open Play",
            shot_outcome="Off T",
        ),
        # Open-play event at 44:55.000 when Period 1 ends at 45:00.000 -> right-censored!
        make_sb_event(
            index=7,
            period=1,
            timestamp="00:44:55.000",
            possession=5,
            event_type="Pass",
            location=[85.0, 40.0],
            end_location=[95.0, 40.0],
        ),
        make_sb_event(
            index=8,
            period=1,
            timestamp="00:45:00.000",
            possession=5,
            event_type="Half End",
        ),
        # Period 2 early Shot must never leak back to Period 1
        make_sb_event(
            index=9,
            period=2,
            timestamp="00:00:02.000",
            possession=5,
            event_type="Shot",
            location=[105.0, 40.0],
            shot_type="Open Play",
            shot_outcome="Off T",
        ),
        make_sb_event(
            index=10,
            period=2,
            timestamp="00:05:00.000",
            possession=6,
            event_type="Half End",
        ),
    ]

    df = parse_match_events(raw, match_id=2)
    labeled, audit = label_danger_10s_match(df, horizon_seconds=10.0)
    by_idx = dict(zip(labeled["event_index"], labeled["danger_10s"], strict=True))

    assert 1 not in by_idx  # Corner set-piece excluded
    assert 2 not in by_idx  # Starting inside penalty box excluded
    assert by_idx[3] == 0  # Penalty Shot does not count as Danger-10s positive
    assert by_idx[5] == 0  # Possession 4 Shot must not cross into Possession 3
    assert 7 not in by_idx  # Right-censored at period 1 end
    assert audit["excluded_set_piece_restart"] == 1
    assert audit["excluded_already_in_penalty_box"] == 1
    assert audit["excluded_right_censored"] == 1


def test_next_action_fsm_first_terminal_and_exclusions(tmp_path: Path) -> None:
    """Verify Next-Action FSM stops at first terminal transition and logs exact exclusions."""
    raw = [
        # Sequence 1: Pass -> Ball Receipt* -> Pressure -> Carry => Carry
        make_sb_event(
            index=1,
            timestamp="00:01:00.000",
            possession=1,
            event_type="Pass",
            location=[40.0, 40.0],
            end_location=[55.0, 40.0],
        ),
        make_sb_event(
            index=2,
            timestamp="00:01:01.000",
            possession=1,
            event_type="Ball Receipt*",
            location=[55.0, 40.0],
        ),
        make_sb_event(
            index=3,
            timestamp="00:01:01.200",
            possession=1,
            team_id=200,
            team_name="Team B",
            event_type="Pressure",
            location=[64.0, 40.0],
        ),
        # Carry -> Shot => Shot
        make_sb_event(
            index=4,
            timestamp="00:01:01.500",
            possession=1,
            event_type="Carry",
            location=[55.0, 40.0],
            end_location=[95.0, 40.0],
        ),
        make_sb_event(
            index=5,
            timestamp="00:01:03.000",
            possession=1,
            event_type="Shot",
            location=[95.0, 40.0],
            shot_type="Open Play",
            shot_outcome="Saved",
        ),
        # Sequence 2: Carry -> Dispossessed -> Opponent Ball Recovery -> possession_team change
        # Must stop at first terminal transition (Dispossessed, idx=7) -> single Turnover.
        make_sb_event(
            index=6,
            timestamp="00:02:00.000",
            possession=2,
            event_type="Carry",
            location=[60.0, 30.0],
            end_location=[62.0, 30.0],
        ),
        make_sb_event(
            index=7,
            timestamp="00:02:01.000",
            possession=2,
            event_type="Dispossessed",
            location=[62.0, 30.0],
        ),
        make_sb_event(
            index=8,
            timestamp="00:02:01.100",
            possession=2,
            team_id=200,
            team_name="Team B",
            event_type="Ball Recovery",
            location=[58.0, 50.0],
        ),
        make_sb_event(
            index=9,
            timestamp="00:02:02.000",
            possession=3,
            possession_team_id=200,
            possession_team_name="Team B",
            team_id=200,
            team_name="Team B",
            event_type="Pass",
            location=[58.0, 50.0],
            end_location=[70.0, 50.0],
        ),
        # Team B Pass -> Team B Pass => Pass
        make_sb_event(
            index=10,
            timestamp="00:02:04.000",
            possession=3,
            possession_team_id=200,
            possession_team_name="Team B",
            team_id=200,
            team_name="Team B",
            event_type="Pass",
            location=[70.0, 50.0],
            end_location=[80.0, 50.0],
        ),
        # Sequence 3: Carry -> Foul Won by team B => excluded_foul_won
        make_sb_event(
            index=11,
            timestamp="00:02:06.000",
            possession=3,
            possession_team_id=200,
            possession_team_name="Team B",
            team_id=200,
            team_name="Team B",
            event_type="Carry",
            location=[80.0, 50.0],
            end_location=[84.0, 50.0],
        ),
        make_sb_event(
            index=12,
            timestamp="00:02:07.000",
            possession=3,
            possession_team_id=200,
            possession_team_name="Team B",
            team_id=200,
            team_name="Team B",
            event_type="Foul Won",
            location=[84.0, 50.0],
        ),
        # Sequence 4: Pass -> Offside stoppage => excluded_stoppage
        make_sb_event(
            index=13,
            timestamp="00:03:00.000",
            possession=4,
            event_type="Pass",
            location=[50.0, 40.0],
            end_location=[90.0, 40.0],
        ),
        make_sb_event(
            index=14,
            timestamp="00:03:02.000",
            possession=4,
            event_type="Offside",
            location=[90.0, 40.0],
        ),
        # Sequence 5: Carry -> period ends before any terminal event => excluded_end_of_period
        make_sb_event(
            index=15,
            timestamp="00:44:59.000",
            possession=5,
            event_type="Carry",
            location=[50.0, 40.0],
            end_location=[55.0, 40.0],
        ),
        make_sb_event(
            index=16,
            period=2,
            timestamp="00:00:01.000",
            possession=6,
            event_type="Pass",
            location=[60.0, 40.0],
            end_location=[70.0, 40.0],
        ),
    ]

    df = parse_match_events(raw, match_id=3)
    na_df, audit, trans = label_next_action_match(df)
    by_idx = dict(zip(na_df["event_index"], na_df["next_action_label"], strict=True))
    term_idx = dict(zip(na_df["event_index"], na_df["fsm_terminal_event_index"], strict=True))

    assert by_idx[1] == "Carry"
    assert term_idx[1] == 4
    assert by_idx[4] == "Shot"
    assert term_idx[4] == 5
    assert by_idx[6] == "Turnover"
    assert term_idx[6] == 7  # Stopped at first terminal event (Dispossessed), not idx 8 or 9
    assert by_idx[9] == "Pass"
    assert by_idx[10] == "Carry"

    # Excluded transitions are logged with exact counts.
    assert 11 not in by_idx
    assert 13 not in by_idx
    assert 15 not in by_idx
    assert audit["excluded_foul_won"] == 1
    assert audit["excluded_stoppage"] == 1
    assert audit["excluded_end_of_period"] == 2  # idx 15 (period changed) + idx 16 (end of match)
    assert trans["Carry"]["Shot"] == 1
    assert trans["Carry"]["Turnover"] == 1

    # Verify full dataset summary and deterministic audit sequence export.
    summary = label_dataset({3: df}, horizon_seconds=10.0)
    out_file = tmp_path / "audit_100_sequences.json"
    exported = export_audit_sequences(
        events_by_match={3: df},
        danger_df=summary["danger_df"],
        next_action_df=summary["next_action_df"],
        output_path=out_file,
        sample_size=100,
        window_size=8,
        random_seed=42,
    )
    assert len(exported) == len(na_df)
    loaded = json.loads(out_file.read_text(encoding="utf-8"))
    assert len(loaded) == len(na_df)
    assert "causal_window_events" in loaded[0]
    assert "assigned_labels" in loaded[0]
