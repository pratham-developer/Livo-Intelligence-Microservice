"""Orchestrates preprocessing, clustering, sentiment scoring, and Topic synthesis."""

import asyncio
from collections.abc import Sequence
from datetime import UTC, datetime

from livo_intelligence.domain import HotelAnalysisDocument, TopicSummary
from livo_intelligence.nlp.clustering import ClusteringConfig, ClusteringResult, cluster_snippets
from livo_intelligence.nlp.embeddings import EmbeddingEncoder
from livo_intelligence.nlp.llm import LLMProvider
from livo_intelligence.nlp.preprocessing import ReviewInput, Snippet, preprocess_reviews
from livo_intelligence.nlp.sentiment import classify_snippets_sentiment
from livo_intelligence.nlp.topic_synthesis import synthesize_topics


class AnalysisValidationError(ValueError):
    """Raised when pipeline inputs or synthesized Hotel Analysis invariants fail validation."""


def _cluster_cpu_stage(
    reviews: Sequence[ReviewInput],
    encoder: EmbeddingEncoder,
    config: ClusteringConfig,
) -> tuple[list[Snippet], ClusteringResult]:
    snippets = preprocess_reviews(reviews)
    clustering_result = cluster_snippets(
        snippets,
        encoder,
        review_count=len(reviews),
        config=config,
    )
    return snippets, clustering_result


def _validate_topics(topics: Sequence[TopicSummary], *, review_count: int) -> None:
    for topic in topics:
        if topic.review_count > review_count:
            raise AnalysisValidationError(
                f"Topic '{topic.name}' reviewCount ({topic.review_count}) exceeds "
                f"analyzed corpus size ({review_count})."
            )
        sentiment_sum = (
            topic.sentiment.positive + topic.sentiment.neutral + topic.sentiment.negative
        )
        if sentiment_sum != topic.review_count:
            raise AnalysisValidationError(
                f"Topic '{topic.name}' sentiment total ({sentiment_sum}) does not match "
                f"reviewCount ({topic.review_count})."
            )


async def analyze_hotel_corpus(
    *,
    hotel_id: str,
    generation: int,
    watermark_seq: int,
    reviews: Sequence[ReviewInput],
    encoder: EmbeddingEncoder,
    llm_provider: LLMProvider,
    clustering_config: ClusteringConfig | None = None,
    llm_batch_size: int = 20,
) -> HotelAnalysisDocument:
    """Run the full NLP pipeline off the event loop for CPU work and return a Generation doc."""
    cfg = clustering_config or ClusteringConfig()
    if len(reviews) < cfg.min_reviews_for_analysis:
        raise AnalysisValidationError(
            f"Hotel {hotel_id} has {len(reviews)} reviews, below minimum "
            f"{cfg.min_reviews_for_analysis}."
        )
    if watermark_seq < len(reviews):
        raise AnalysisValidationError(
            f"Hotel {hotel_id} watermark_seq ({watermark_seq}) is smaller than loaded "
            f"review count ({len(reviews)})."
        )

    snippets, clustering_result = await asyncio.to_thread(
        _cluster_cpu_stage,
        reviews,
        encoder,
        cfg,
    )

    if not snippets:
        topics: list[TopicSummary] = []
    else:
        snippet_sentiments = await classify_snippets_sentiment(
            snippets,
            llm_provider,
            batch_size=llm_batch_size,
        )
        topics = await synthesize_topics(
            clustering_result=clustering_result,
            all_snippets=snippets,
            snippet_sentiments=snippet_sentiments,
            llm_provider=llm_provider,
            generation=generation,
        )
        _validate_topics(topics, review_count=len(reviews))

    return HotelAnalysisDocument(
        id=f"{hotel_id}:gen:{generation}",
        hotel_id=hotel_id,
        analysis_schema_version=1,
        generation=generation,
        generated_at=datetime.now(UTC),
        review_watermark=watermark_seq,
        review_count=len(reviews),
        algorithm_version=clustering_result.algorithm_version,
        embedding_model=encoder.model_name,
        llm_model=llm_provider.model_name,
        topics=topics,
    )
