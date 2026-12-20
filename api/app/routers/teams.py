"""Teams router: GET /api/teams and GET /api/teams/{team_id}."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Query

from api.app.exceptions import TeamNotFoundError, ValidationError
from api.app.schemas import TeamDetailResponse, TeamsListResponse
from api.shared.series_service import get_series_service
from api.shared.storage import get_storage

router = APIRouter()


@router.get("/teams", response_model=TeamsListResponse)
async def list_teams(
    conf: Optional[str] = Query(default=None, description="Optional conference filter: East or West"),
    q: Optional[str] = Query(default=None, description="Optional team name/abbr substring filter"),
) -> TeamsListResponse:
    """List all 30 NBA teams with efficiency ratings and championship odds."""
    conf_clean: Optional[str] = None
    if conf is not None and conf.strip():
        c = conf.strip().lower()
        if c == "east":
            conf_clean = "East"
        elif c == "west":
            conf_clean = "West"
        else:
            raise ValidationError("conf must be 'East' or 'West'")

    storage = get_storage()
    sim = get_series_service().simulate_playoffs(n_sims=10000, seed=42)
    champ_map = {t.team_id: t.champ_pct for t in sim.team_odds}
    rows = storage.get_ranking_rows(conf=conf_clean, champ_pct_map=champ_map)

    if q and q.strip():
        needle = q.strip().lower()
        rows = [
            r
            for r in rows
            if needle in r.team_id.lower()
            or needle in r.name.lower()
            or needle in r.abbr.lower()
            or needle in r.short.lower()
        ]

    return TeamsListResponse(season=storage.season, count=len(rows), teams=rows)


@router.get("/teams/{team_id}", response_model=TeamDetailResponse)
async def get_team_detail(team_id: str) -> TeamDetailResponse:
    """Return efficiency profile, active roster PAR, injuries, schedule, and playoff odds."""
    storage = get_storage()
    canonical = storage.resolve_team_id(team_id)
    if not canonical:
        raise TeamNotFoundError(team_id)

    profiles = storage.get_team_profiles()
    prof = profiles[canonical]

    sim = get_series_service().simulate_playoffs(n_sims=10000, seed=42)
    champ_map = {t.team_id: t.champ_pct for t in sim.team_odds}
    odds_map = {t.team_id: t for t in sim.team_odds}

    all_rows = storage.get_ranking_rows(champ_pct_map=champ_map)
    team_row = next(r for r in all_rows if r.team_id == canonical)

    roster = prof.get("roster", [])
    injuries = [p for p in roster if p.injury_status != "Active"]
    upcoming: List[Dict[str, Any]] = list(prof.get("upcoming_schedule") or [])
    as_of, _ = storage.get_metadata_dates()

    return TeamDetailResponse(
        season=storage.season,
        as_of_date=as_of,
        team=team_row,
        arena=prof["arena"],
        city=prof["city"],
        elev_ft=prof["elev_ft"],
        tz_offset=prof["tz_offset"],
        lat=prof["lat"],
        lon=prof["lon"],
        roster=roster,
        injuries=injuries,
        upcoming_schedule=upcoming,
        playoff_odds=odds_map.get(canonical),
    )
