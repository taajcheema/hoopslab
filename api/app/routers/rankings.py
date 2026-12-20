"""Rankings router: GET /api/rankings."""

from __future__ import annotations

from typing import Optional
from fastapi import APIRouter, Query

from api.app.exceptions import ValidationError
from api.shared.contracts import RankingsResponse
from api.shared.inference_service import get_inference_service
from api.shared.series_service import get_series_service
from api.shared.storage import get_storage

router = APIRouter()


@router.get("/rankings", response_model=RankingsResponse)
async def get_rankings(
    conf: Optional[str] = Query(default=None, description="Optional conference filter: East or West"),
) -> RankingsResponse:
    """Return 30-team (or conference-filtered) NBA power ratings and championship odds."""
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
    series_svc = get_series_service()
    inference = get_inference_service()

    sim = series_svc.simulate_playoffs(n_sims=10000, seed=42)
    champ_map = {t.team_id: t.champ_pct for t in sim.team_odds}
    rows = storage.get_ranking_rows(conf=conf_clean, champ_pct_map=champ_map)
    as_of, updated_at = storage.get_metadata_dates()

    return RankingsResponse(
        season=storage.season,
        as_of_date=as_of,
        updated_at=updated_at,
        model_version=inference.get_model_version("regseason"),
        rankings=rows,
    )
