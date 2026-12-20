"""Predictions router: POST /api/predictions and GET /api/predictions/slate."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Optional
from fastapi import APIRouter, Query

from api.app.schemas import SlateGameRow, SlateResponse
from api.shared.contracts import ModeType, PredictionRequest, PredictionResponse
from api.shared.inference_service import get_inference_service
from api.shared.live_poller import get_live_poller
from api.shared.storage import get_storage

router = APIRouter()


@router.post("/predictions", response_model=PredictionResponse)
async def create_prediction(request: PredictionRequest) -> PredictionResponse:
    """Predict NBA matchup win probability, fair spread, injury impact, and Kalshi steam."""
    return get_inference_service().predict_matchup(request)


@router.get("/predictions/slate", response_model=SlateResponse)
async def get_todays_slate(
    mode: ModeType = Query(default="regseason", description="Scoring mode: regseason or playoffs"),
    model_version: Optional[str] = Query(default=None, description="Optional explicit model version (e.g. v6, v6_market, v2)"),
) -> SlateResponse:
    """Return today's NBA slate with pre-game model probabilities, injuries, Kalshi steam, and decision tier."""
    storage = get_storage()
    inference = get_inference_service()
    poller = get_live_poller()

    live_games = poller.get_live_games()
    profiles = storage.get_team_profiles()

    slate_rows: list[SlateGameRow] = []
    for g in live_games:
        home_id = str(g.home["team_id"])
        away_id = str(g.away["team_id"])
        hp = profiles[home_id]
        ap = profiles[away_id]
        h_b2b = bool(hp.get("is_b2b_live", False))
        a_b2b = bool(ap.get("is_b2b_live", False))
        pred = inference.predict_matchup(
            PredictionRequest(
                home_team=home_id,
                away_team=away_id,
                mode=mode,
                model_version=model_version,
                neutral=False,
                home_b2b=h_b2b,
                away_b2b=a_b2b,
            )
        )
        slate_rows.append(
            SlateGameRow(
                event_id=g.event_id,
                state=g.state,
                status_detail=g.status_detail,
                start_time=g.start_time,
                home_team=home_id,
                away_team=away_id,
                home_abbr=hp["abbr"],
                away_abbr=ap["abbr"],
                home_name=hp["name"],
                away_name=ap["name"],
                home_color=hp["color"],
                away_color=ap["color"],
                win_prob_home=pred.win_prob_home,
                win_prob_away=pred.win_prob_away,
                fair_spread_home=round(pred.fair_spread_home, 2),
                injury_adj_pts=round(pred.injury_adj_pts, 2),
                home_b2b=h_b2b,
                away_b2b=a_b2b,
                home_injury_count=len(pred.home_injuries),
                away_injury_count=len(pred.away_injuries),
                steam=pred.steam,
                decision_tier=pred.decision_tier,
                model_version=pred.model_version,
            )
        )

    today_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return SlateResponse(
        season=storage.season,
        date=today_str,
        count=len(slate_rows),
        games=slate_rows,
    )
