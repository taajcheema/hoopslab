"""Playoffs simulation router: GET & POST /api/playoffs/simulate."""

from __future__ import annotations

from fastapi import APIRouter, Query

from api.app.schemas import PlayoffSimRequest
from api.shared.contracts import PlayoffSimResponse
from api.shared.series_service import get_series_service

router = APIRouter()


@router.get("/playoffs/simulate", response_model=PlayoffSimResponse)
async def get_playoffs_simulation(
    n_sims: int = Query(default=10000, ge=100, le=50000, description="Monte Carlo simulation count"),
    seed: int = Query(default=42, description="Deterministic RNG seed"),
) -> PlayoffSimResponse:
    """Run (or serve cached) NBA Play-In & Best-of-7 Playoffs Monte Carlo simulation."""
    return get_series_service().simulate_playoffs(n_sims=n_sims, seed=seed)


@router.post("/playoffs/simulate", response_model=PlayoffSimResponse)
async def post_playoffs_simulation(request: PlayoffSimRequest) -> PlayoffSimResponse:
    """Run NBA Play-In & Best-of-7 Playoffs Monte Carlo simulation via JSON body."""
    return get_series_service().simulate_playoffs(n_sims=request.n_sims, seed=request.seed)
