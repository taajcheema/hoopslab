"""Forward validation & OOT model scorecard router: GET /api/forward/scorecard."""

from __future__ import annotations

from fastapi import APIRouter

from api.shared.contracts import ScorecardResponse
from api.shared.storage import get_storage

router = APIRouter()


@router.get("/forward/scorecard", response_model=ScorecardResponse)
async def get_forward_scorecard() -> ScorecardResponse:
    """Return OOT holdout, unseen 2026-27 forward scorecard, and live pre-tip grading ledger."""
    return get_storage().get_scorecard()
