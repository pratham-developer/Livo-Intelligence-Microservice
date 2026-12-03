"""Consolidated single-call Topic synthesis and zero-cluster llm-fallback-v1."""

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

from livo_intelligence.domain import TopicSummary
from livo_intelligence.nlp.clustering import ClusteringResult
from livo_intelligence.nlp.llm import LLMProvider, extract_json_payload
from livo_intelligence.nlp.preprocessing import Snippet
from livo_intelligence.nlp.sentiment import (
    LLMOutputValidationError,
    SentimentPolarity,
    TopicSentimentAggregate,
    aggregate_snippets_sentiment,
    aggregate_topic_sentiment,
)

_MAX_FALLBACK_SNIPPETS = 40

_CLUSTER_SYNTHESIS_SYSTEM_PROMPT = (
    "You name and summarize hotel review themes discovered across English and Hinglish "
    "guest reviews. Given numbered clusters with representative snippets and sentiment "
    "counts, default to one English Topic per cluster. ONLY merge two or more clusterIds "
    "when they genuinely cover the exact same theme (such as polarity-split general stay "
    "reviews like 'Nice stay' and 'Stay was mediocre'). NEVER collapse distinct hotel "
    "aspects (such as cleanliness, staff, room comfort, dining, connectivity, value, or "
    "maintenance) or merge everything into 1-2 catch-all Topics; preserve 3 to 7 distinct "
    "Topics whenever 3 or more clusters exist. Assign every input clusterId to exactly one "
    "Topic with a concise name (2-4 words), short description, and 1-2 sentence neutral "
    "analytical summary reflecting the sentiment counts. Do NOT mention individual review "
    "IDs. Respond ONLY with compact single-line JSON (no indentation or extra whitespace) "
    'matching {"topics":[{"clusterIds":[<int>,...],"name":"...",'
    '"description":"...","summary":"..."}]}.'
)

_FALLBACK_DISCOVERY_SYSTEM_PROMPT = (
    "You extract recurring hotel review themes from numbered English and Hinglish "
    "guest review snippets when density clustering found no dense groups. For each theme, "
    "provide a concise English Topic name (2-4 words), short description, 1-2 sentence "
    "summary, and matching snippetIndices from the provided list. Respond ONLY with "
    "compact single-line JSON (no indentation or extra whitespace) matching "
    '{"topics":[{"name":"...","description":"...","summary":"...","snippetIndices":[<int>,...]}]}.'
)


def _require_non_blank(value: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError("Value must not be blank.")
    return stripped


class _TopicTextFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    summary: str

    @field_validator("name", "description", "summary")
    @classmethod
    def _non_blank(cls, value: str) -> str:
        return _require_non_blank(value)


class _SynthesizedTopicItem(_TopicTextFields):
    cluster_ids: list[Annotated[int, Field(ge=0)]] = Field(alias="clusterIds", min_length=1)


class _ClusterSynthesisResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topics: list[_SynthesizedTopicItem] = Field(min_length=1)


class _FallbackTopicItem(_TopicTextFields):
    snippet_indices: list[int] = Field(alias="snippetIndices", min_length=1)


class _FallbackDiscoveryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    topics: list[_FallbackTopicItem] = Field(min_length=1)


class _TopicDraft(BaseModel):
    text: _TopicTextFields
    aggregate: TopicSentimentAggregate


def _sample_representative_snippets(snippets: Sequence[Snippet], limit: int) -> list[Snippet]:
    """Select up to `limit` snippets stratified across ratings and deduplicated by review."""
    if len(snippets) <= limit:
        return list(snippets)

    by_rating: dict[int, list[Snippet]] = defaultdict(list)
    seen_reviews: set[str] = set()
    overflow: list[Snippet] = []
    for snippet in snippets:
        if snippet.review_id not in seen_reviews:
            seen_reviews.add(snippet.review_id)
            by_rating[snippet.rating].append(snippet)
        else:
            overflow.append(snippet)

    selected: list[Snippet] = []
    while len(selected) < limit and any(by_rating.values()):
        for rating in sorted(by_rating.keys()):
            bucket = by_rating[rating]
            if bucket and len(selected) < limit:
                selected.append(bucket.pop(0))

    for snippet in overflow:
        if len(selected) >= limit:
            break
        selected.append(snippet)
    return selected


def _build_sorted_topic_summaries(
    drafts: Sequence[_TopicDraft],
    *,
    generation: int,
) -> list[TopicSummary]:
    ordered = sorted(drafts, key=lambda draft: draft.aggregate.review_count, reverse=True)
    return [
        TopicSummary(
            topic_id=f"gen{generation}-topic-{idx}",
            name=draft.text.name,
            description=draft.text.description,
            summary=draft.text.summary,
            review_count=draft.aggregate.review_count,
            sentiment=draft.aggregate.counts,
            sentiment_label=draft.aggregate.label,
            positive_sentiment_percentage=draft.aggregate.positive_percentage,
        )
        for idx, draft in enumerate(ordered, start=1)
    ]


async def _synthesize_from_clusters(
    *,
    clustering_result: ClusteringResult,
    snippet_sentiments: Mapping[str, SentimentPolarity],
    llm_provider: LLMProvider,
    generation: int,
) -> list[TopicSummary]:
    cluster_by_id = {cluster.cluster_id: cluster for cluster in clustering_result.clusters}
    payload_clusters = []
    for cluster in clustering_result.clusters:
        aggregate = aggregate_topic_sentiment(cluster, snippet_sentiments)
        payload_clusters.append(
            {
                "clusterId": cluster.cluster_id,
                "reviewCount": aggregate.review_count,
                "sentiment": aggregate.counts.model_dump(),
                "representativeSnippets": [s.text for s in cluster.representative_snippets],
            }
        )

    raw_output = await llm_provider.complete_json(
        system_prompt=_CLUSTER_SYNTHESIS_SYSTEM_PROMPT,
        user_prompt=json.dumps({"clusters": payload_clusters}, ensure_ascii=False),
    )
    cleaned_json = extract_json_payload(raw_output)
    try:
        parsed = _ClusterSynthesisResponse.model_validate_json(cleaned_json)
    except ValidationError as exc:
        raise LLMOutputValidationError(
            f"Topic synthesis output failed schema validation: {exc}"
        ) from exc

    seen_cluster_ids: set[int] = set()
    drafts: list[_TopicDraft] = []
    for item in parsed.topics:
        merged_snippets: list[Snippet] = []
        for cluster_id in item.cluster_ids:
            matched_cluster = cluster_by_id.get(cluster_id)
            if matched_cluster is None or cluster_id in seen_cluster_ids:
                raise LLMOutputValidationError(
                    f"Unexpected or duplicate clusterId {cluster_id} in synthesis output."
                )
            seen_cluster_ids.add(cluster_id)
            merged_snippets.extend(matched_cluster.snippets)
        merged_aggregate = aggregate_snippets_sentiment(merged_snippets, snippet_sentiments)
        drafts.append(_TopicDraft(text=item, aggregate=merged_aggregate))

    if len(seen_cluster_ids) != len(cluster_by_id):
        raise LLMOutputValidationError(
            "Topic synthesis did not cover every discovered cluster."
        )

    return _build_sorted_topic_summaries(drafts, generation=generation)


async def _discover_fallback_topics(
    *,
    all_snippets: Sequence[Snippet],
    snippet_sentiments: Mapping[str, SentimentPolarity],
    llm_provider: LLMProvider,
    generation: int,
) -> list[TopicSummary]:
    sampled = _sample_representative_snippets(all_snippets, _MAX_FALLBACK_SNIPPETS)
    lines = [f"[{idx}] {snippet.text}" for idx, snippet in enumerate(sampled)]
    user_prompt = "Snippets:\n" + "\n".join(lines)

    raw_output = await llm_provider.complete_json(
        system_prompt=_FALLBACK_DISCOVERY_SYSTEM_PROMPT,
        user_prompt=user_prompt,
    )
    cleaned_json = extract_json_payload(raw_output)
    try:
        parsed = _FallbackDiscoveryResponse.model_validate_json(cleaned_json)
    except ValidationError as exc:
        raise LLMOutputValidationError(
            f"Fallback topic discovery output failed schema validation: {exc}"
        ) from exc

    drafts: list[_TopicDraft] = []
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

        aggregate = aggregate_snippets_sentiment(matched, snippet_sentiments)
        drafts.append(_TopicDraft(text=topic, aggregate=aggregate))

    return _build_sorted_topic_summaries(drafts, generation=generation)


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
