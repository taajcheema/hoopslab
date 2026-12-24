"""Bets router: GET /api/bets/card (Positive-EV daily bet card & CLV ledger)."""

from __future__ import annotations

from typing import Any, Dict
from fastapi import APIRouter, Query

from api.shared.bet_card_service import build_daily_bet_card

router = APIRouter()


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
