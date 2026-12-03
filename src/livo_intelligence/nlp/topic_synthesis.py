"""Consolidated single-call Topic synthesis and zero-cluster llm-fallback-v1."""

import json
from collections.abc import Mapping, Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from livo_intelligence.domain import SentimentCounts, TopicSummary
from livo_intelligence.nlp.clustering import ClusteringResult
from livo_intelligence.nlp.llm import LLMProvider
from livo_intelligence.nlp.preprocessing import Snippet
from livo_intelligence.nlp.sentiment import (
    LLMOutputValidationError,
    SentimentPolarity,
    aggregate_snippets_sentiment,
    aggregate_topic_sentiment,
)

_MAX_FALLBACK_SNIPPETS = 40

_CLUSTER_SYNTHESIS_SYSTEM_PROMPT = (
    "You name and summarize hotel review themes discovered across English and Hinglish "
    "guest feedback. Given numbered clusters with representative snippets and sentiment "
    "counts, return a concise English Topic name (2-4 words), a short description, and a "
    "1-2 sentence neutral analytical summary reflecting the sentiment counts. Do NOT "
    "mention individual review IDs. Respond ONLY with valid JSON matching "
    '{"topics": [{"clusterId": <int>, "name": "...", "description": "...", "summary": "..."}]}.'
)

_FALLBACK_DISCOVERY_SYSTEM_PROMPT = (
    "You extract up to 5 recurring hotel feedback themes from numbered English and Hinglish "
    "guest review snippets when density clustering found no dense groups. For each theme, "
    "provide a concise English Topic name (2-4 words), short description, 1-2 sentence "
    "summary, and matching snippetIndices from the provided list. Respond ONLY with valid "
    'JSON matching {"topics": [{"name": "...", "description": "...", "summary": "...", '
    '"snippetIndices": [<int>, ...]}]}.'
)


def _require_non_blank(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("Value must not be blank.")
    return stripped


class _SynthesizedClusterItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cluster_id: int = Field(alias="clusterId", ge=0)
    name: str
    description: str
    summary: str

    @field_validator("name", "description", "summary")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        return _require_non_blank(value)


class _ClusterSynthesisResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topics: list[_SynthesizedClusterItem]


class _FallbackTopicItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    summary: str
    snippet_indices: list[int] = Field(alias="snippetIndices", min_length=1)

    @field_validator("name", "description", "summary")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        return _require_non_blank(value)


class _FallbackDiscoveryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topics: list[_FallbackTopicItem] = Field(min_length=1, max_length=5)


def _sample_evenly(snippets: Sequence[Snippet], limit: int) -> list[Snippet]:
    if len(snippets) <= limit:
        return list(snippets)
    step = len(snippets) / limit
    return [snippets[int(i * step)] for i in range(limit)]


async def _synthesize_from_clusters(
    *,
    clustering_result: ClusteringResult,
    snippet_sentiments: Mapping[str, SentimentPolarity],
    llm_provider: LLMProvider,
    generation: int,
) -> list[TopicSummary]:
    per_cluster_stats = {}
    payload_clusters = []
    for cluster in clustering_result.clusters:
        counts, label, positive_pct = aggregate_topic_sentiment(cluster, snippet_sentiments)
        per_cluster_stats[cluster.cluster_id] = (cluster.review_count, counts, label, positive_pct)
        payload_clusters.append(
            {
                "clusterId": cluster.cluster_id,
                "reviewCount": cluster.review_count,
                "sentiment": counts.model_dump(),
                "representativeSnippets": [s.text for s in cluster.representative_snippets],
            }
        )

    raw_json = await llm_provider.complete_json(
        system_prompt=_CLUSTER_SYNTHESIS_SYSTEM_PROMPT,
        user_prompt=json.dumps({"clusters": payload_clusters}, ensure_ascii=False),
    )
    try:
        parsed = _ClusterSynthesisResponse.model_validate_json(raw_json)
    except ValidationError as exc:
        raise LLMOutputValidationError(
            f"Topic synthesis output failed schema validation: {exc}"
        ) from exc

    by_cluster_id: dict[int, _SynthesizedClusterItem] = {}
    for item in parsed.topics:
        if item.cluster_id not in per_cluster_stats or item.cluster_id in by_cluster_id:
            raise LLMOutputValidationError(
                f"Unexpected or duplicate clusterId {item.cluster_id} in synthesis output."
            )
        by_cluster_id[item.cluster_id] = item

    if len(by_cluster_id) != len(clustering_result.clusters):
        raise LLMOutputValidationError(
            "Topic synthesis did not cover every discovered cluster."
        )

    unsorted_topics: list[tuple[int, str, str, str, SentimentCounts, str, float]] = []
    for cid, synthesized in by_cluster_id.items():
        review_count, counts, label, positive_pct = per_cluster_stats[cid]
        unsorted_topics.append(
            (
                review_count,
                synthesized.name,
                synthesized.description,
                synthesized.summary,
                counts,
                label,
                positive_pct,
            )
        )

    unsorted_topics.sort(key=lambda row: row[0], reverse=True)
    return [
        TopicSummary(
            topic_id=f"gen{generation}-topic-{idx}",
            name=row[1],
            description=row[2],
            summary=row[3],
            review_count=row[0],
            sentiment=row[4],
            sentiment_label=row[5],
            positive_sentiment_percentage=row[6],
        )
        for idx, row in enumerate(unsorted_topics, start=1)
    ]


async def _discover_fallback_topics(
    *,
    all_snippets: Sequence[Snippet],
    snippet_sentiments: Mapping[str, SentimentPolarity],
    llm_provider: LLMProvider,
    generation: int,
) -> list[TopicSummary]:
    sampled = _sample_evenly(all_snippets, _MAX_FALLBACK_SNIPPETS)
    lines = [f"[{idx}] {snippet.text}" for idx, snippet in enumerate(sampled)]
    user_prompt = "Snippets:\n" + "\n".join(lines)

    raw_json = await llm_provider.complete_json(
        system_prompt=_FALLBACK_DISCOVERY_SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )
    try:
        parsed = _FallbackDiscoveryResponse.model_validate_json(raw_json)
    except ValidationError as exc:
        raise LLMOutputValidationError(
            f"Fallback topic discovery output failed schema validation: {exc}"
        ) from exc

    built_rows: list[tuple[int, str, str, str, SentimentCounts, str, float]] = []
    for topic in parsed.topics:
        matched: list[Snippet] = []
        seen_indices: set[int] = set()
        for idx in topic.snippet_indices:
            if idx < 0 or idx >= len(sampled):
                raise LLMOutputValidationError(
                    f"Fallback topic '{topic.name}' referenced out-of-range index {idx}."
                )
            if idx not in seen_indices:
                seen_indices.add(idx)
                matched.append(sampled[idx])

        counts, label, positive_pct, review_count = aggregate_snippets_sentiment(
            matched,
            snippet_sentiments,
        )
        built_rows.append(
            (
                review_count,
                topic.name,
                topic.description,
                topic.summary,
                counts,
                label,
                positive_pct,
            )
        )

    built_rows.sort(key=lambda row: row[0], reverse=True)
    return [
        TopicSummary(
            topic_id=f"gen{generation}-topic-{idx}",
            name=row[1],
            description=row[2],
            summary=row[3],
            review_count=row[0],
            sentiment=row[4],
            sentiment_label=row[5],
            positive_sentiment_percentage=row[6],
        )
        for idx, row in enumerate(built_rows, start=1)
    ]


async def synthesize_topics(
    *,
    clustering_result: ClusteringResult,
    all_snippets: Sequence[Snippet],
    snippet_sentiments: Mapping[str, SentimentPolarity],
    llm_provider: LLMProvider,
    generation: int,
) -> list[TopicSummary]:
    """Synthesize aggregate-only TopicSummary records from clusters or zero-cluster fallback."""
    if clustering_result.clusters:
        return await _synthesize_from_clusters(
            clustering_result=clustering_result,
            snippet_sentiments=snippet_sentiments,
            llm_provider=llm_provider,
            generation=generation,
        )
    if clustering_result.requires_llm_fallback and all_snippets:
        return await _discover_fallback_topics(
            all_snippets=all_snippets,
            snippet_sentiments=snippet_sentiments,
            llm_provider=llm_provider,
            generation=generation,
        )
    return []
