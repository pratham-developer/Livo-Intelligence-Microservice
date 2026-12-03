"""Batched English/Hinglish sentiment classification and unique-review aggregation."""

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from livo_intelligence.domain import SentimentCounts
from livo_intelligence.nlp.clustering import TopicCluster
from livo_intelligence.nlp.llm import LLMProvider, extract_json_payload
from livo_intelligence.nlp.preprocessing import Snippet

SentimentPolarity = Literal["positive", "neutral", "negative"]

_SENTIMENT_SYSTEM_PROMPT = (
    "You classify hotel review snippets written in English, Hindi, or Hinglish "
    "(Romanized Hindi + English). For each numbered snippet, return its sentiment "
    'as strictly one of "positive", "neutral", or "negative". '
    "Respond ONLY with a compact single-line JSON object (no indentation or extra "
    'whitespace) matching {"items":[{"index":<int>,"sentiment":"positive"|"neutral"|"negative"}]}. '
    "Cover every input index once."
)


class LLMOutputValidationError(ValueError):
    """Raised when an LLM returns malformed or schema-invalid JSON."""


class TopicSentimentAggregate(BaseModel):
    """Aggregated unique-review sentiment statistics for one Topic."""

    counts: SentimentCounts
    label: str
    positive_percentage: float = Field(ge=0.0, le=100.0)
    review_count: int = Field(ge=0)


class _SentimentItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    index: int = Field(ge=0)
    sentiment: SentimentPolarity


class _SentimentBatchResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[_SentimentItem]


async def classify_snippets_sentiment(
    snippets: Sequence[Snippet],
    llm_provider: LLMProvider,
    *,
    batch_size: int = 20,
) -> dict[str, SentimentPolarity]:
    """Classify every Snippet's sentiment in bounded batches using LLMProvider."""
    if not snippets:
        return {}

    text_to_snippet_ids: dict[str, list[str]] = defaultdict(list)
    for snippet in snippets:
        text_to_snippet_ids[snippet.text].append(snippet.snippet_id)

    unique_texts = list(text_to_snippet_ids.keys())
    sentiments: dict[str, SentimentPolarity] = {}
    for start in range(0, len(unique_texts), batch_size):
        batch = unique_texts[start : start + batch_size]
        numbered = [{"index": idx, "text": text} for idx, text in enumerate(batch)]
        user_prompt = json.dumps({"snippets": numbered}, ensure_ascii=False)
        raw_output = await llm_provider.complete_json(
            system_prompt=_SENTIMENT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
        cleaned_json = extract_json_payload(raw_output)
        try:
            parsed = _SentimentBatchResponse.model_validate_json(cleaned_json)
        except ValidationError as exc:
            raise LLMOutputValidationError(
                f"Sentiment batch output failed schema validation: {exc}"
            ) from exc

        by_index: dict[int, SentimentPolarity] = {}
        for item in parsed.items:
            if item.index >= len(batch) or item.index in by_index:
                raise LLMOutputValidationError(
                    f"Sentiment batch returned unexpected or duplicate index {item.index}."
                )
            by_index[item.index] = item.sentiment

        if len(by_index) != len(batch):
            raise LLMOutputValidationError(
                f"Sentiment batch expected {len(batch)} items, got {len(by_index)}."
            )

        for idx, text in enumerate(batch):
            polarity = by_index[idx]
            for snippet_id in text_to_snippet_ids[text]:
                sentiments[snippet_id] = polarity

    return sentiments


def _derive_sentiment_label(counts: SentimentCounts, total_reviews: int) -> str:
    if total_reviews == 0:
        return "Neutral"
    pos_pct = 100.0 * counts.positive / total_reviews
    neg_pct = 100.0 * counts.negative / total_reviews
    neu_pct = 100.0 * counts.neutral / total_reviews

    if pos_pct >= 70.0:
        return "Mostly positive"
    if neg_pct >= 70.0:
        return "Mostly negative"
    if pos_pct >= 55.0 and neg_pct < 25.0:
        return "Generally positive"
    if neg_pct >= 55.0 and pos_pct < 25.0:
        return "Generally negative"
    if neu_pct >= 50.0:
        return "Mostly neutral"
    return "Mixed"


def aggregate_snippets_sentiment(
    snippets: Sequence[Snippet],
    snippet_sentiments: Mapping[str, SentimentPolarity],
) -> TopicSentimentAggregate:
    """Aggregate unique-review sentiment counts, label, positive %, and review count."""
    per_review: dict[str, list[SentimentPolarity]] = defaultdict(list)
    for snippet in snippets:
        polarity = snippet_sentiments.get(snippet.snippet_id)
        if polarity is None:
            raise LLMOutputValidationError(
                f"Missing sentiment classification for snippet {snippet.snippet_id}."
            )
        per_review[snippet.review_id].append(polarity)

    positive = 0
    neutral = 0
    negative = 0
    for polarities in per_review.values():
        pos_count = polarities.count("positive")
        neg_count = polarities.count("negative")
        if pos_count > neg_count:
            positive += 1
        elif neg_count > pos_count:
            negative += 1
        else:
            neutral += 1

    total = len(per_review)
    counts = SentimentCounts(positive=positive, neutral=neutral, negative=negative)
    label = _derive_sentiment_label(counts, total)
    positive_pct = round(100.0 * positive / total, 1) if total > 0 else 0.0
    return TopicSentimentAggregate(
        counts=counts,
        label=label,
        positive_percentage=positive_pct,
        review_count=total,
    )


def aggregate_topic_sentiment(
    cluster: TopicCluster,
    snippet_sentiments: Mapping[str, SentimentPolarity],
) -> TopicSentimentAggregate:
    """Aggregate unique-review sentiment for one discovered TopicCluster."""
    return aggregate_snippets_sentiment(cluster.snippets, snippet_sentiments)
