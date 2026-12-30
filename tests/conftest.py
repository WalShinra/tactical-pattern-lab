"""Minimal StatsBomb-schema event builders for deterministic anti-leakage unit tests."""

from __future__ import annotations

from typing import Any


def make_sb_event(
    *,
    index: int,
    period: int = 1,
    timestamp: str = "00:00:10.000",
    minute: int = 0,
    second: int = 10,
    possession: int = 1,
    possession_team_id: int = 100,
    possession_team_name: str = "Team A",
    team_id: int = 100,
    team_name: str = "Team A",
    event_type: str = "Pass",
    play_pattern: str = "Regular Play",
    location: list[float] | None = None,
    end_location: list[float] | None = None,
    under_pressure: bool = False,
    pass_type: str | None = None,
    pass_outcome: str | None = None,
    shot_type: str | None = None,
    shot_outcome: str | None = None,
    duel_type: str | None = None,
    duel_outcome: str | None = None,
    interception_outcome: str | None = None,
    foul_won_penalty: bool = False,
    ball_recovery_failure: bool = False,
) -> dict[str, Any]:
    """Construct a minimal raw event dict matching the official StatsBomb Open Data JSON schema."""
    ev: dict[str, Any] = {
        "id": f"ev-{index}",
        "index": index,
        "period": period,
        "timestamp": timestamp,
        "minute": minute,
        "second": second,
        "type": {"id": 1, "name": event_type},
        "possession": possession,
        "possession_team": {"id": possession_team_id, "name": possession_team_name},
        "play_pattern": {"id": 1, "name": play_pattern},
        "team": {"id": team_id, "name": team_name},
        "under_pressure": under_pressure,
    }
    if location is not None:
        ev["location"] = list(location)

    if event_type == "Pass":
        p_obj: dict[str, Any] = {}
        if end_location is not None:
            p_obj["end_location"] = list(end_location)
        if pass_type is not None:
            p_obj["type"] = {"id": 1, "name": pass_type}
        if pass_outcome is not None:
            p_obj["outcome"] = {"id": 1, "name": pass_outcome}
        if p_obj:
            ev["pass"] = p_obj
    elif event_type == "Carry":
        if end_location is not None:
            ev["carry"] = {"end_location": list(end_location)}
    elif event_type == "Shot":
        s_obj: dict[str, Any] = {}
        if end_location is not None:
            s_obj["end_location"] = list(end_location)
        if shot_type is not None:
            s_obj["type"] = {"id": 1, "name": shot_type}
        if shot_outcome is not None:
            s_obj["outcome"] = {"id": 1, "name": shot_outcome}
        if s_obj:
            ev["shot"] = s_obj
    elif event_type == "Duel":
        d_obj: dict[str, Any] = {}
        if duel_type is not None:
            d_obj["type"] = {"id": 1, "name": duel_type}
        if duel_outcome is not None:
            d_obj["outcome"] = {"id": 1, "name": duel_outcome}
        if d_obj:
            ev["duel"] = d_obj
    elif event_type == "Interception":
        if interception_outcome is not None:
            ev["interception"] = {"outcome": {"id": 1, "name": interception_outcome}}
    elif event_type == "Foul Won":
        if foul_won_penalty:
            ev["foul_won"] = {"penalty": True}
    elif event_type == "Ball Recovery" and ball_recovery_failure:
        ev["ball_recovery"] = {"recovery_failure": True}

    return ev
