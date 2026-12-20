"""Series router: POST /api/series/predict."""

from __future__ import annotations

from fastapi import APIRouter

from api.shared.contracts import SeriesPredictRequest, SeriesPredictResponse
from api.shared.series_service import get_series_service

router = APIRouter()


@router.post("/series/predict", response_model=SeriesPredictResponse)
async def predict_series(request: SeriesPredictRequest) -> SeriesPredictResponse:
    """Predict Best-of-7 2-2-1-1-1 NBA playoff series probabilities and length distribution."""
    return get_series_service().predict_series(request)
