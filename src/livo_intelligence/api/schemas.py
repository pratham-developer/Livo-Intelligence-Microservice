"""API response schemas and snapshot mapping for hotel insights."""

from datetime import datetime

from pydantic import Field

from livo_intelligence.domain import (
    AnalysisStatus,
    ClusteringLifecycleStatus,
    DomainModel,
    HotelInsightSnapshot,
    TopicSummary,
)


class _HotelInsightBase(DomainModel):
    """Shared freshness and count metadata across analysis endpoints."""

    hotel_id: str = Field(alias="hotelId")
    status: AnalysisStatus
    refresh_status: ClusteringLifecycleStatus = Field(alias="refreshStatus")
    min_reviews_required: int = Field(alias="minReviewsRequired", ge=1)
    current_review_count: int = Field(alias="currentReviewCount", ge=0)
    analyzed_review_count: int | None = Field(default=None, alias="analyzedReviewCount")


class HotelAnalysisResponse(_HotelInsightBase):
    """Aggregate-only Topic insights response for a Hotel."""

    generation: int | None = None
    generated_at: datetime | None = Field(default=None, alias="generatedAt")
    topics: list[TopicSummary] = Field(default_factory=list)


class HotelAnalysisStatusResponse(_HotelInsightBase):
    """Operational freshness and Clustering State response for a Hotel."""

    pending_review_count: int = Field(alias="pendingReviewCount", ge=0)
    published_generation: int | None = Field(default=None, alias="publishedGeneration")
    requested_generation: int | None = Field(default=None, alias="requestedGeneration")
    last_clustered_at: datetime | None = Field(default=None, alias="lastClusteredAt")
    last_error: str | None = Field(default=None, alias="lastError")


def _resolve_overall_status(
    snapshot: HotelInsightSnapshot,
    *,
    min_reviews_required: int,
) -> AnalysisStatus:
    if snapshot.analysis is not None:
        return "READY"
    if snapshot.state is None:
        return "INSUFFICIENT_DATA"
    if snapshot.state.total_review_count < min_reviews_required:
        return "INSUFFICIENT_DATA"
    if snapshot.state.status == "IDLE":
        return "PENDING"
    return snapshot.state.status


def build_analysis_response(
    hotel_id: str,
    snapshot: HotelInsightSnapshot,
    *,
    min_reviews_required: int,
) -> HotelAnalysisResponse:
    """Build an aggregate-only HotelAnalysisResponse from a read snapshot."""
    state = snapshot.state
    analysis = snapshot.analysis
    overall_status = _resolve_overall_status(
        snapshot,
        min_reviews_required=min_reviews_required,
    )

    if state is None:
        return HotelAnalysisResponse(
            hotel_id=hotel_id,
            status=overall_status,
            refresh_status="INSUFFICIENT_DATA",
            min_reviews_required=min_reviews_required,
            current_review_count=0,
        )

    return HotelAnalysisResponse(
        hotel_id=hotel_id,
        status=overall_status,
        refresh_status=state.status,
        min_reviews_required=min_reviews_required,
        current_review_count=state.total_review_count,
        analyzed_review_count=analysis.review_count if analysis is not None else None,
        generation=analysis.generation if analysis is not None else None,
        generated_at=analysis.generated_at if analysis is not None else None,
        topics=analysis.topics if analysis is not None else [],
    )


def build_status_response(
    hotel_id: str,
    snapshot: HotelInsightSnapshot,
    *,
    min_reviews_required: int,
) -> HotelAnalysisStatusResponse:
    """Build a HotelAnalysisStatusResponse from a read snapshot."""
    state = snapshot.state
    analysis = snapshot.analysis
    overall_status = _resolve_overall_status(
        snapshot,
        min_reviews_required=min_reviews_required,
    )

    if state is None:
        return HotelAnalysisStatusResponse(
            hotel_id=hotel_id,
            status=overall_status,
            refresh_status="INSUFFICIENT_DATA",
            min_reviews_required=min_reviews_required,
            current_review_count=0,
            pending_review_count=0,
        )

    return HotelAnalysisStatusResponse(
        hotel_id=hotel_id,
        status=overall_status,
        refresh_status=state.status,
        min_reviews_required=min_reviews_required,
        current_review_count=state.total_review_count,
        analyzed_review_count=(
            analysis.review_count if analysis is not None else state.analyzed_review_count
        ),
        pending_review_count=state.pending_review_count,
        published_generation=state.published_generation,
        requested_generation=state.requested_generation,
        last_clustered_at=state.last_clustered_at,
        last_error=state.last_error,
    )
