"""Live scoreboard & 48-minute win probability router."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from fastapi import APIRouter, Query

from api.app.exceptions import GameNotFoundError
from api.app.schemas import LiveGameDetailResponse, LiveGamesResponse
from api.shared.contracts import (
    LiveCalculateRequest,
    LiveProbOutput,
    SecondHalfRequest,
    SecondHalfResponse,
)
from api.shared.inference_service import get_inference_service
from api.shared.live_poller import calculate_live_win_prob, get_live_poller

router = APIRouter()


@router.get("/live/games", response_model=LiveGamesResponse)
async def get_live_games(
    state: Optional[str] = Query(default=None, description="Filter by state: all, pre, in, post"),
) -> LiveGamesResponse:
    """Return today's NBA games with live 48-minute win probabilities (20s-TTL cached)."""
    state_filter = None if not state or state.strip().lower() == "all" else state.strip().lower()
    games = get_live_poller().get_live_games(state_filter=state_filter)
    return LiveGamesResponse(
        updated_at=datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        count=len(games),
        games=games,
    )


@router.get("/live/games/{event_id}", response_model=LiveGameDetailResponse)
async def get_live_game_detail(event_id: str) -> LiveGameDetailResponse:
    """Return detailed ESPN box score, foul-trouble PAR, and live 48m probability for a game."""
    detail = get_live_poller().get_game_detail(event_id)
    if detail is None:
        raise GameNotFoundError(event_id)
    return LiveGameDetailResponse(**detail)


@router.post("/live/calculate", response_model=LiveProbOutput)
async def calculate_live(request: LiveCalculateRequest) -> LiveProbOutput:
    """Evaluate 48-minute NBA live win probability with 3PT regression & 6-foul adjustments."""
    return calculate_live_win_prob(request)


@router.post("/live/second-half", response_model=SecondHalfResponse)
async def calculate_second_half(request: SecondHalfRequest) -> SecondHalfResponse:
    """Evaluate dedicated Halftime 2H winner/margin & full-game win prob via second_half_v1.json."""
    return get_inference_service().predict_second_half(request)
