"""Supplementary Pydantic schemas for HoopsLab API endpoints.

Core domain schemas live in api/shared/contracts.py; this module defines
API envelopes and helper models that build on those frozen contracts.
"""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from api.shared.contracts import (
    LiveGameRow,
    PlayerImpactRow,
    PlayoffTeamOdds,
    SteamSignal,
    TeamRankingRow,
)


class ErrorDetail(BaseModel):
    code: str
    message: str


class ErrorResponse(BaseModel):
    type: Literal["error"] = "error"
    detail: str = ""
    error: ErrorDetail


class HealthResponse(BaseModel):
    status: Literal["healthy", "unhealthy"] = "healthy"
    service: str = "hoopslab-api"
    version: str = "1.0.0"
    season: int = 2027
    models_loaded: Dict[str, bool] = Field(default_factory=dict)


class TeamsListResponse(BaseModel):
    season: int
    count: int
    teams: List[TeamRankingRow]


class TeamDetailResponse(BaseModel):
    season: int
    as_of_date: str
    team: TeamRankingRow
    arena: str
    city: str
    elev_ft: int
    tz_offset: int
    lat: float
    lon: float
    roster: List[PlayerImpactRow] = Field(default_factory=list)
    injuries: List[PlayerImpactRow] = Field(default_factory=list)
    upcoming_schedule: List[Dict[str, Any]] = Field(default_factory=list)
    playoff_odds: Optional[PlayoffTeamOdds] = None


class SlateGameRow(BaseModel):
    event_id: str
    state: Literal["pre", "in", "post"]
    status_detail: str
    start_time: Optional[str] = None
    home_team: str
    away_team: str
    home_abbr: str
    away_abbr: str
    home_name: str
    away_name: str
    home_color: str
    away_color: str
    win_prob_home: float
    win_prob_away: float
    fair_spread_home: float
    sigma_margin: Optional[float] = None
    injury_adj_pts: float = 0.0
    home_b2b: bool = False
    away_b2b: bool = False
    home_rest_days: Optional[int] = None
    away_rest_days: Optional[int] = None
    is_national_tv: bool = False
    dk_open_spread: Optional[float] = None
    dk_close_spread: Optional[float] = None
    dk_implied_home_prob: Optional[float] = None
    pretip_locked: bool = False
    officials: List[str] = Field(default_factory=list)
    confirmed_starters_home: List[str] = Field(default_factory=list)
    confirmed_starters_away: List[str] = Field(default_factory=list)
    home_injury_count: int = 0
    away_injury_count: int = 0
    steam: Optional[SteamSignal] = None
    model_version: str
    decision_tier: Optional[Dict[str, Any]] = None
    first_half_prob_home: Optional[float] = None
    first_half_margin_home: Optional[float] = None
    first_half_tier: Optional[str] = None
    first_quarter_prob_home: Optional[float] = None
    first_quarter_margin_home: Optional[float] = None
    predicted_total: Optional[float] = None
    dk_over_under: Optional[float] = None
    ou_pick: Optional[str] = None
    ou_edge_pts: Optional[float] = None
    props_soft_scratch_count: int = 0
    props_restriction_count: int = 0
    props_par_adj_pts: Optional[float] = None
    bet_action: Optional[str] = None
    bet_market: Optional[str] = None
    bet_pick_label: Optional[str] = None
    bet_ev_pct: Optional[float] = None


class SlateResponse(BaseModel):
    season: int
    date: str
    count: int
    games: List[SlateGameRow] = Field(default_factory=list)


class PlayoffSimRequest(BaseModel):
    n_sims: int = Field(default=10000, ge=100, le=50000)
    seed: int = Field(default=42)


class LiveGamesResponse(BaseModel):
    updated_at: str
    count: int
    games: List[LiveGameRow] = Field(default_factory=list)


class LiveGameDetailResponse(BaseModel):
    updated_at: str
    game: LiveGameRow
    home_box: List[Dict[str, Any]] = Field(default_factory=list)
    away_box: List[Dict[str, Any]] = Field(default_factory=list)
    foul_trouble_par: Dict[str, float] = Field(default_factory=dict)
