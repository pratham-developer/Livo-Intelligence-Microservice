"""Protected API routes for aggregate Hotel Analysis."""

import hmac
from typing import Annotated

from fastapi import APIRouter, Depends, Header, HTTPException, Path, status
from pydantic import SecretStr

from livo_intelligence.api.schemas import (
    HotelAnalysisResponse,
    HotelAnalysisStatusResponse,
    build_analysis_response,
    build_status_response,
)
from livo_intelligence.db.analysis_store import AnalysisReadStore, AnalysisStoreError
from livo_intelligence.domain import HotelAnalysisSnapshot

NonBlankHotelId = Annotated[str, Path(min_length=1, pattern=r".*\S.*")]


async def _load_snapshot(
    analysis_store: AnalysisReadStore,
    hotel_id: str,
) -> HotelAnalysisSnapshot:
    try:
        return await analysis_store.get_hotel_analysis(hotel_id)
    except AnalysisStoreError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Hotel analysis storage is temporarily unavailable.",
        ) from exc


def build_analysis_router(
    *,
    analysis_store: AnalysisReadStore,
    expected_api_key: SecretStr,
    min_reviews_required: int,
) -> APIRouter:
    """Build the internal-key-protected /api/v1 Hotel Analysis router."""
    expected_bytes = expected_api_key.get_secret_value().encode("utf-8")

    async def require_internal_key(
        x_internal_api_key: Annotated[str | None, Header(alias="X-Internal-API-Key")] = None,
    ) -> None:
        if x_internal_api_key is None or not hmac.compare_digest(
            x_internal_api_key.encode("utf-8"),
            expected_bytes,
        ):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid or missing internal API key.",
            )

    router = APIRouter(
        prefix="/api/v1",
        tags=["analysis"],
        dependencies=[Depends(require_internal_key)],
    )

    @router.get(
        "/hotels/{hotelId}/analysis",
        response_model=HotelAnalysisResponse,
    )
    async def get_hotel_analysis(
        hotel_id: Annotated[NonBlankHotelId, Path(alias="hotelId")],
    ) -> HotelAnalysisResponse:
        snapshot = await _load_snapshot(analysis_store, hotel_id)
        return build_analysis_response(
            hotel_id,
            snapshot,
            min_reviews_required=min_reviews_required,
        )

    @router.get(
        "/hotels/{hotelId}/analysis/status",
        response_model=HotelAnalysisStatusResponse,
    )
    async def get_hotel_analysis_status(
        hotel_id: Annotated[NonBlankHotelId, Path(alias="hotelId")],
    ) -> HotelAnalysisStatusResponse:
        snapshot = await _load_snapshot(analysis_store, hotel_id)
        return build_status_response(
            hotel_id,
            snapshot,
            min_reviews_required=min_reviews_required,
        )

    return router
