"""Model Arena router: GET /api/arena."""

from __future__ import annotations

from typing import Any, Dict
from fastapi import APIRouter

from api.shared.arena_service import get_arena_payload

router = APIRouter()


@router.get("/arena")
async def get_model_arena() -> Dict[str, Any]:
    """Return HoopsLab v1..v6 progression ladders, Layer-1 families, 80%+ Decision Tiers & ESPN BPI."""
    return get_arena_payload()
