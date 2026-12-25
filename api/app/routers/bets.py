"""Bets router: GET /api/bets/card & POST /api/bets/paper/grade."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Query
from pydantic import BaseModel, Field

from api.shared.bet_card_service import build_daily_bet_card
from api.shared.paper_trader_helpers import grade_paper_bets_batch

router = APIRouter()


class PaperBetGradeItem(BaseModel):
    id: str
    event_id: str = ""
    game_date: str
    home_abbr: str
    away_abbr: str
    market: str
    pick_team: str
    line: Optional[float] = None
    odds_format: str = "american"
    fill_price: float = -110.0
    stake_dollars: float = 10.0


class PaperGradeRequest(BaseModel):
    bets: List[PaperBetGradeItem] = Field(default_factory=list, max_length=200)


@router.get("/bets/card")
async def get_daily_bet_card(
    apply_props_oracle: bool = Query(default=True, description="Auto-apply DraftKings Props Oracle soft-scratch & minutes-cap weights"),
    bankroll: float = Query(default=1000.0, ge=10.0, le=10_000_000.0, description="Bankroll in USD for quarter-Kelly stake sizing"),
    kelly_fraction: float = Query(default=0.25, ge=0.05, le=1.0, description="Fractional Kelly multiplier (default 0.25x)"),
) -> Dict[str, Any]:
    """Return today's filtered Positive-EV Bet Card across Totals, Healthy ML, Shock ATS, and Live 48m/2H."""
    return build_daily_bet_card(
        apply_props_oracle=apply_props_oracle,
        bankroll=bankroll,
        kelly_fraction=kelly_fraction,
    )


@router.post("/bets/paper/grade")
async def grade_paper_bets(req: PaperGradeRequest) -> Dict[str, Any]:
    """Auto-grade pending client-side paper bets against live ESPN final scores & closing lines."""
    return grade_paper_bets_batch([b.model_dump() for b in req.bets])
