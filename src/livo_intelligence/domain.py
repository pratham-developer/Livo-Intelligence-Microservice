"""Core domain models and aggregate-only insight schemas."""

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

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


class DomainModel(BaseModel):
    """Base Pydantic model supporting camelCase aliases and strict assignment."""

    model_config = ConfigDict(populate_by_name=True, extra="ignore")


class SentimentCounts(DomainModel):
    """Aggregate sentiment counts for a discovered Topic."""

    positive: int = Field(ge=0)
    neutral: int = Field(ge=0)
    negative: int = Field(ge=0)


class TopicSummary(DomainModel):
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


class HotelAnalysisDocument(DomainModel):
    """Published Hotel Analysis document stored in hotel_analyses."""

    id: str = Field(alias="_id", min_length=1)
    hotel_id: str = Field(alias="hotelId", min_length=1)
    analysis_schema_version: int = Field(default=1, alias="analysisSchemaVersion", ge=1)
    generation: int = Field(ge=1)
    generated_at: datetime = Field(alias="generatedAt")
    review_watermark: int = Field(alias="reviewWatermark", ge=1)
    review_count: int = Field(alias="reviewCount", ge=0)
    algorithm_version: str = Field(alias="algorithmVersion", min_length=1)
    embedding_model: str = Field(alias="embeddingModel", min_length=1)
    llm_model: str = Field(alias="llmModel", min_length=1)
    topics: list[TopicSummary] = Field(default_factory=list)


class HotelClusteringStateDocument(DomainModel):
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
    last_clustered_at: datetime | None = Field(default=None, alias="lastClusteredAt")
    last_error: str | None = Field(default=None, alias="lastError")
    failed_at: datetime | None = Field(default=None, alias="failedAt")


class HotelInsightSnapshot(BaseModel):
    """Combined read snapshot of a Hotel's Clustering State and published Hotel Analysis."""

    state: HotelClusteringStateDocument | None = None
    analysis: HotelAnalysisDocument | None = None
