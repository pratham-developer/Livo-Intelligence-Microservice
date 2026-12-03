import json

import pytest

from livo_intelligence.nlp.clustering import ClusteringResult, TopicCluster
from livo_intelligence.nlp.preprocessing import Snippet
from livo_intelligence.nlp.sentiment import (
    LLMOutputValidationError,
    SentimentPolarity,
    aggregate_topic_sentiment,
    classify_snippets_sentiment,
)
from livo_intelligence.nlp.topic_synthesis import synthesize_topics


class FakeLLMProvider:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[tuple[str, str]] = []

    @property
    def model_name(self) -> str:
        return "fake-qwen3.8-27b"

    async def complete_json(self, *, system_prompt: str, user_prompt: str) -> str:
        self.calls.append((system_prompt, user_prompt))
        return self._responses.pop(0)


def _snippet(idx: int, review_id: str, text: str, rating: int = 4) -> Snippet:
    return Snippet(
        snippet_id=f"{review_id}#s{idx}",
        review_id=review_id,
        hotel_id="hotel-7",
        text=text,
        rating=rating,
    )


async def test_classify_snippets_sentiment_batches_by_45_and_validates() -> None:
    snippets = [_snippet(i, f"r-{i}", f"Room {i}") for i in range(95)]
    batch_responses = [
        json.dumps(
            {
                "items": [
                    {"index": j, "sentiment": "positive" if j % 2 == 0 else "negative"}
                    for j in range(count)
                ]
            }
        )
        for count in (45, 45, 5)
    ]
    provider = FakeLLMProvider(batch_responses)

    result = await classify_snippets_sentiment(snippets, provider, batch_size=45)

    assert len(provider.calls) == 3
    assert len(result) == 95
    assert result["r-0#s0"] == "positive"
    assert result["r-1#s1"] == "negative"


async def test_classify_snippets_sentiment_rejects_incomplete_or_invalid_json() -> None:
    snippets = [_snippet(0, "r-0", "Room clean"), _snippet(1, "r-1", "Wifi slow")]
    bad_provider = FakeLLMProvider([json.dumps({"items": [{"index": 0, "sentiment": "positive"}]})])

    with pytest.raises(LLMOutputValidationError):
        await classify_snippets_sentiment(snippets, bad_provider, batch_size=45)


def test_aggregate_topic_sentiment_handles_multi_topic_and_multi_snippet_reviews() -> None:
    clean_s1 = _snippet(0, "r-1", "Room bahut saaf tha", rating=3)
    clean_s1_extra = _snippet(1, "r-1", "Bathroom spotless", rating=3)
    clean_s2 = _snippet(0, "r-2", "Cleanliness ok", rating=3)
    clean_s3 = _snippet(0, "r-3", "Room dusty tha", rating=2)
    wifi_s1 = _snippet(2, "r-1", "Wifi bilkul slow hai", rating=3)

    sentiments: dict[str, SentimentPolarity] = {
        clean_s1.snippet_id: "positive",
        clean_s1_extra.snippet_id: "positive",
        clean_s2.snippet_id: "neutral",
        clean_s3.snippet_id: "negative",
        wifi_s1.snippet_id: "negative",
    }

    clean_cluster = TopicCluster(
        cluster_id=0,
        snippets=[clean_s1, clean_s1_extra, clean_s2, clean_s3],
        representative_snippets=[clean_s1, clean_s2, clean_s3],
        unique_review_ids=("r-1", "r-2", "r-3"),
        review_count=3,
    )
    wifi_cluster = TopicCluster(
        cluster_id=1,
        snippets=[wifi_s1],
        representative_snippets=[wifi_s1],
        unique_review_ids=("r-1",),
        review_count=1,
    )

    clean_counts, clean_label, clean_pct = aggregate_topic_sentiment(clean_cluster, sentiments)
    wifi_counts, wifi_label, wifi_pct = aggregate_topic_sentiment(wifi_cluster, sentiments)

    # r-1 contributed 2 positive snippets to Cleanliness -> counted once!
    assert (clean_counts.positive, clean_counts.neutral, clean_counts.negative) == (1, 1, 1)
    assert clean_label == "Mixed"
    assert clean_pct == 33.3

    assert (wifi_counts.positive, wifi_counts.neutral, wifi_counts.negative) == (0, 0, 1)
    assert wifi_label == "Mostly negative"
    assert wifi_pct == 0.0


async def test_synthesize_topics_consolidates_clusters_in_single_llm_call() -> None:
    s_clean = [_snippet(i, f"r-{i}", f"Room clean {i}") for i in range(4)]
    s_food = [_snippet(i, f"f-{i}", f"Breakfast tasty {i}") for i in range(2)]
    sentiments: dict[str, SentimentPolarity] = {
        **{s.snippet_id: "positive" for s in s_clean},
        s_food[0].snippet_id: "positive",
        s_food[1].snippet_id: "negative",
    }

    clustering_result = ClusteringResult(
        clusters=[
            TopicCluster(
                cluster_id=0,
                snippets=s_food,
                representative_snippets=s_food,
                unique_review_ids=("f-0", "f-1"),
                review_count=2,
            ),
            TopicCluster(
                cluster_id=1,
                snippets=s_clean,
                representative_snippets=s_clean,
                unique_review_ids=("r-0", "r-1", "r-2", "r-3"),
                review_count=4,
            ),
        ],
        dropped_noise_count=0,
        soft_assigned_noise_count=0,
        requires_llm_fallback=False,
        algorithm_version="hdbscan-v1",
    )

    provider = FakeLLMProvider(
        [
            json.dumps(
                {
                    "topics": [
                        {
                            "clusterId": 0,
                            "name": "Food & Dining",
                            "description": "Breakfast and dining quality",
                            "summary": "Mixed feedback on breakfast taste and freshness.",
                        },
                        {
                            "clusterId": 1,
                            "name": "Cleanliness",
                            "description": "Room and bathroom hygiene",
                            "summary": "Guests consistently praise spotless rooms.",
                        },
                    ]
                }
            )
        ]
    )

    topics = await synthesize_topics(
        clustering_result=clustering_result,
        all_snippets=[*s_food, *s_clean],
        snippet_sentiments=sentiments,
        llm_provider=provider,
        generation=2,
    )

    assert len(provider.calls) == 1
    assert [t.name for t in topics] == ["Cleanliness", "Food & Dining"]
    assert topics[0].topic_id == "gen2-topic-1"
    assert topics[0].review_count == 4
    assert topics[0].positive_sentiment_percentage == 100.0
    assert topics[1].topic_id == "gen2-topic-2"
    assert topics[1].sentiment_label == "Mixed"


async def test_synthesize_topics_invokes_llm_fallback_on_zero_clusters_with_max_40_snippets() -> (
    None
):
    snippets = [_snippet(i, f"r-{i}", f"Short review {i}") for i in range(55)]
    sentiments: dict[str, SentimentPolarity] = {
        s.snippet_id: ("positive" if i % 2 == 0 else "negative")
        for i, s in enumerate(snippets)
    }
    clustering_result = ClusteringResult(
        clusters=[],
        dropped_noise_count=55,
        soft_assigned_noise_count=0,
        requires_llm_fallback=True,
        algorithm_version="llm-fallback-v1",
    )

    provider = FakeLLMProvider(
        [
            json.dumps(
                {
                    "topics": [
                        {
                            "name": "Overall Stay",
                            "description": "General guest impressions",
                            "summary": "Guests shared mixed short feedback on their stay.",
                            "snippetIndices": [0, 1, 2, 3, 4],
                        }
                    ]
                }
            )
        ]
    )

    topics = await synthesize_topics(
        clustering_result=clustering_result,
        all_snippets=snippets,
        snippet_sentiments=sentiments,
        llm_provider=provider,
        generation=1,
    )

    assert len(provider.calls) == 1
    # Ensure prompt capped representative snippets at 40 (index 40 must not appear)
    _, user_prompt = provider.calls[0]
    assert "[39]" in user_prompt
    assert "[40]" not in user_prompt
    assert len(topics) == 1
    assert topics[0].name == "Overall Stay"
    assert topics[0].review_count == 5
    assert topics[0].sentiment.positive == 3
    assert topics[0].sentiment.negative == 2
