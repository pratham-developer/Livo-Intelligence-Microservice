"""API response schemas and snapshot mapping for Hotel Analysis."""

from datetime import datetime

from pydantic import Field

from livo_intelligence.domain import (
    AnalysisStatus,
    ClusteringLifecycleStatus,
    HotelAnalysisSnapshot,
    StrictBoundaryModel,
    TopicSummary,
)


class _HotelAnalysisHeader(StrictBoundaryModel):
    """Shared freshness and count metadata across Hotel Analysis endpoints."""

    hotel_id: str = Field(alias="hotelId")
    status: AnalysisStatus
    refresh_status: ClusteringLifecycleStatus = Field(alias="refreshStatus")
    min_reviews_required: int = Field(alias="minReviewsRequired", ge=1)
    current_review_count: int = Field(alias="currentReviewCount", ge=0)
    analyzed_review_count: int | None = Field(default=None, alias="analyzedReviewCount")


class HotelAnalysisResponse(_HotelAnalysisHeader):
    """Aggregate-only Topic insights response for a Hotel."""

    generation: int | None = None
    generated_at: datetime | None = Field(default=None, alias="generatedAt")
    topics: list[TopicSummary] = Field(default_factory=list)


class HotelAnalysisStatusResponse(_HotelAnalysisHeader):
    """Operational freshness and Clustering State response for a Hotel."""

    pending_review_count: int = Field(alias="pendingReviewCount", ge=0)
    published_generation: int | None = Field(default=None, alias="publishedGeneration")
    requested_generation: int | None = Field(default=None, alias="requestedGeneration")
    last_clustered_at: datetime | None = Field(default=None, alias="lastClusteredAt")
    last_error: str | None = Field(default=None, alias="lastError")


def _extract_header_values(
    hotel_id: str,
    snapshot: HotelAnalysisSnapshot,
    *,
    min_reviews_required: int,
) -> tuple[AnalysisStatus, ClusteringLifecycleStatus, int, int | None]:
    overall_status = snapshot.resolve_status(min_reviews_required=min_reviews_required)
    state = snapshot.state
    analysis = snapshot.analysis
    if state is None:
        return overall_status, "INSUFFICIENT_DATA", 0, None
    analyzed_count = (
        analysis.review_count if analysis is not None else state.analyzed_review_count
    )
    return overall_status, state.status, state.total_review_count, analyzed_count


def build_analysis_response(
    hotel_id: str,
    snapshot: HotelAnalysisSnapshot,
    *,
    min_reviews_required: int,
) -> HotelAnalysisResponse:
    """Build an aggregate-only HotelAnalysisResponse from a read snapshot."""
    overall_status, refresh_status, current_count, analyzed_count = _extract_header_values(
        hotel_id,
        snapshot,
        min_reviews_required=min_reviews_required,
    )
    analysis = snapshot.analysis
    return HotelAnalysisResponse(
        hotel_id=hotel_id,
        status=overall_status,
        refresh_status=refresh_status,
        min_reviews_required=min_reviews_required,
        current_review_count=current_count,
        analyzed_review_count=analyzed_count,
        generation=analysis.generation if analysis is not None else None,
        generated_at=analysis.generated_at if analysis is not None else None,
        topics=analysis.topics if analysis is not None else [],
    )


def build_status_response(
    hotel_id: str,
    snapshot: HotelAnalysisSnapshot,
    *,
    min_reviews_required: int,
) -> HotelAnalysisStatusResponse:
    """Build a HotelAnalysisStatusResponse from a read snapshot."""
    overall_status, refresh_status, current_count, analyzed_count = _extract_header_values(
        hotel_id,
        snapshot,
        min_reviews_required=min_reviews_required,
    )
    state = snapshot.state
    return HotelAnalysisStatusResponse(
        hotel_id=hotel_id,
        status=overall_status,
        refresh_status=refresh_status,
        min_reviews_required=min_reviews_required,
        current_review_count=current_count,
        analyzed_review_count=analyzed_count,
        pending_review_count=state.pending_review_count if state is not None else 0,
        published_generation=state.published_generation if state is not None else None,
        requested_generation=state.requested_generation if state is not None else None,
        last_clustered_at=state.last_clustered_at if state is not None else None,
        last_error=state.last_error if state is not None else None,
    )
