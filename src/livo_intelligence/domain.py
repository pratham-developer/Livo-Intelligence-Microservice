"""Core domain models and aggregate-only Hotel Analysis schemas."""

from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, field_validator


def _ensure_utc(value: datetime) -> datetime:
    if value.tzinfo is None:
        return value.replace(tzinfo=UTC)
    return value.astimezone(UTC)


def _require_non_blank_text(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("Value must not be blank.")
    return stripped


UtcDatetime = Annotated[datetime, AfterValidator(_ensure_utc)]

ClusteringLifecycleStatus = Literal[
    "INSUFFICIENT_DATA",
    "IDLE",
    "PENDING",
    "PROCESSING",
    "FAILED",
]
AnalysisStatus = Literal[
    "INSUFFICIENT_DATA",
    "READY",
    "PENDING",
    "PROCESSING",
    "FAILED",
]


class MongoDocumentModel(BaseModel):
    """Base Pydantic model for MongoDB records allowing schema evolution."""

    model_config = ConfigDict(
        populate_by_name=True,
        extra="ignore",
        validate_assignment=True,
    )


class StrictBoundaryModel(BaseModel):
    """Base Pydantic model for strict inbound/outbound JSON contracts."""

    model_config = ConfigDict(
        populate_by_name=True,
        extra="forbid",
        validate_assignment=True,
    )


class SentimentCounts(MongoDocumentModel):
    """Aggregate sentiment counts for a discovered Topic."""

    positive: int = Field(ge=0)
    neutral: int = Field(ge=0)
    negative: int = Field(ge=0)


class TopicSummary(MongoDocumentModel):
    """Aggregate-only Topic summary without review IDs or raw comments."""

    topic_id: str = Field(alias="topicId", min_length=1)
    name: str = Field(min_length=1)
    description: str = Field(min_length=1)
    summary: str = Field(min_length=1)
    review_count: int = Field(alias="reviewCount", ge=0)
    sentiment: SentimentCounts
    sentiment_label: str = Field(alias="sentimentLabel", min_length=1)
    positive_sentiment_percentage: float = Field(
        alias="positiveSentimentPercentage",
        ge=0.0,
        le=100.0,
    )


class HotelAnalysisDocument(MongoDocumentModel):
    """Published Hotel Analysis document stored in hotel_analyses."""

    id: str = Field(alias="_id", min_length=1)
    hotel_id: str = Field(alias="hotelId", min_length=1)
    analysis_schema_version: int = Field(default=1, alias="analysisSchemaVersion", ge=1)
    generation: int = Field(ge=1)
    generated_at: UtcDatetime = Field(alias="generatedAt")
    review_watermark: int | None = Field(default=None, alias="reviewWatermark", ge=1)
    review_count: int = Field(alias="reviewCount", ge=0)
    algorithm_version: str | None = Field(default=None, alias="algorithmVersion")
    embedding_model: str | None = Field(default=None, alias="embeddingModel")
    llm_model: str | None = Field(default=None, alias="llmModel")
    topics: list[TopicSummary] = Field(default_factory=list)


class HotelClusteringStateDocument(MongoDocumentModel):
    """Operational per-Hotel Clustering State stored in hotel_clustering_state."""

    hotel_id: str = Field(alias="_id", min_length=1)
    latest_seq: int = Field(default=0, alias="latestSeq", ge=0)
    last_clustered_seq: int | None = Field(default=None, alias="lastClusteredSeq")
    total_review_count: int = Field(default=0, alias="totalReviewCount", ge=0)
    analyzed_review_count: int | None = Field(default=None, alias="analyzedReviewCount")
    pending_review_count: int = Field(default=0, alias="pendingReviewCount", ge=0)
    status: ClusteringLifecycleStatus = "INSUFFICIENT_DATA"
    requested_generation: int | None = Field(default=None, alias="requestedGeneration")
    published_generation: int | None = Field(default=None, alias="publishedGeneration")
    last_clustered_at: UtcDatetime | None = Field(default=None, alias="lastClusteredAt")
    last_error: str | None = Field(default=None, alias="lastError")
    failed_at: UtcDatetime | None = Field(default=None, alias="failedAt")


class HotelAnalysisSnapshot(BaseModel):
    """Combined read snapshot of a Hotel's Clustering State and published Hotel Analysis."""

    state: HotelClusteringStateDocument | None = None
    analysis: HotelAnalysisDocument | None = None

    def resolve_status(self, *, min_reviews_required: int) -> AnalysisStatus:
        """Determine the user-facing analysis status from state and published Generation."""
        if self.analysis is not None:
            return "READY"
        if self.state is None or self.state.total_review_count < min_reviews_required:
            return "INSUFFICIENT_DATA"
        if self.state.status == "IDLE":
            return "PENDING"
        return self.state.status


class ReviewCreatedEvent(StrictBoundaryModel):
    """Inbound ReviewCreated event payload emitted by Spring Boot."""

    schema_version: Literal[1] = Field(alias="schemaVersion")
    event_id: str = Field(alias="eventId")
    event_type: Literal["ReviewCreated"] = Field(alias="eventType")
    occurred_at: UtcDatetime = Field(alias="occurredAt")
    review_id: str = Field(alias="reviewId")
    hotel_id: str = Field(alias="hotelId")
    booking_id: str | None = Field(default=None, alias="bookingId")
    rating: int = Field(ge=1, le=5)
    content: str

    @field_validator("event_id", "review_id", "hotel_id")
    @classmethod
    def _validate_identifiers(cls, value: str) -> str:
        return _require_non_blank_text(value)


class ReclusterRequestedEvent(StrictBoundaryModel):
    """Outbound HotelReclusterRequested event published to RabbitMQ."""

    schema_version: Literal[1] = Field(default=1, alias="schemaVersion")
    event_id: str = Field(alias="eventId", min_length=1)
    event_type: Literal["HotelReclusterRequested"] = Field(
        default="HotelReclusterRequested",
        alias="eventType",
    )
    occurred_at: UtcDatetime = Field(alias="occurredAt")
    hotel_id: str = Field(alias="hotelId", min_length=1)
    generation: int = Field(ge=1)
    watermark_seq: int = Field(alias="watermarkSeq", ge=1)


class PendingRevertSnapshot(BaseModel):
    """Prior Clustering State fields captured before transitioning to PENDING."""

    status: ClusteringLifecycleStatus
    requested_generation: int | None
    last_error: str | None
    failed_at: datetime | None


class IngestionOutcome(BaseModel):
    """Result of ingesting one ReviewCreated event."""

    duplicate: bool
    seq: int | None = None
    revert_snapshot: PendingRevertSnapshot | None = None
    recluster_request: ReclusterRequestedEvent | None = None
