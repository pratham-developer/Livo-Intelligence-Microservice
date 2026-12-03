import json
from collections.abc import Sequence

import numpy as np
import pytest
from numpy.typing import NDArray

from livo_intelligence.nlp.clustering import ClusteringResult, TopicCluster
from livo_intelligence.nlp.preprocessing import ReviewInput, Snippet
from livo_intelligence.nlp.sentiment import (
    LLMOutputValidationError,
    SentimentPolarity,
    aggregate_topic_sentiment,
    classify_snippets_sentiment,
)
from livo_intelligence.nlp.topic_synthesis import synthesize_topics
from livo_intelligence.pipeline.analyzer import analyze_hotel_corpus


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


async def test_classify_snippets_sentiment_batches_by_45_and_strips_think_blocks() -> None:
    snippets = [_snippet(i, f"r-{i}", f"Room {i}") for i in range(95)]
    batch_responses = [
        "<think>reasoning</think>\n"
        + json.dumps(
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


def test_aggregate_topic_sentiment_handles_multi_topic_and_missing_key_errors() -> None:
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

    clean_agg = aggregate_topic_sentiment(clean_cluster, sentiments)
    wifi_agg = aggregate_topic_sentiment(wifi_cluster, sentiments)

    assert (clean_agg.counts.positive, clean_agg.counts.neutral, clean_agg.counts.negative) == (
        1,
        1,
        1,
    )
    assert clean_agg.label == "Mixed"
    assert clean_agg.positive_percentage == 33.3

    assert (wifi_agg.counts.positive, wifi_agg.counts.neutral, wifi_agg.counts.negative) == (
        0,
        0,
        1,
    )
    assert wifi_agg.label == "Mostly negative"
    assert wifi_agg.positive_percentage == 0.0

    with pytest.raises(LLMOutputValidationError, match="Missing sentiment"):
        aggregate_topic_sentiment(wifi_cluster, {})


async def test_synthesize_topics_consolidates_clusters_in_single_llm_call_with_think() -> None:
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
            "<think>naming themes</think>\n"
            + json.dumps(
                {
                    "topics": [
                        {
                            "clusterIds": [0],
                            "name": "Food & Dining",
                            "description": "Breakfast and dining quality",
                            "summary": "Mixed reviews on breakfast taste and freshness.",
                        },
                        {
                            "clusterIds": [1],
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
    snippets = [_snippet(i, f"r-{i}", f"Short review {i}", rating=(i % 5) + 1) for i in range(55)]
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
            "<think>fallback</think>\n"
            + json.dumps(
                {
                    "topics": [
                        {
                            "name": "Overall Stay",
                            "description": "General guest impressions",
                            "summary": "Guests shared mixed short reviews on their stay.",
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
    _, user_prompt = provider.calls[0]
    assert "[39]" in user_prompt
    assert "[40]" not in user_prompt
    assert len(topics) == 1
    assert topics[0].name == "Overall Stay"
    assert topics[0].review_count == 5


async def test_synthesize_topics_consolidates_merged_clusters_and_deduplicates_reviews() -> None:
    stay_pos = [
        _snippet(0, "r-1", "Stay was great", rating=5),
        _snippet(0, "r-2", "Enjoyed stay", rating=4),
    ]
    stay_neg = [
        _snippet(1, "r-2", "Stay felt overpriced", rating=2),
        _snippet(0, "r-3", "Stay was disappointing", rating=2),
    ]
    wifi = [
        _snippet(0, "r-4", "Wifi fast", rating=5),
        _snippet(0, "r-5", "Wifi reliable", rating=5),
        _snippet(0, "r-6", "Wifi great", rating=5),
        _snippet(0, "r-7", "Wifi smooth", rating=5),
    ]
    sentiments: dict[str, SentimentPolarity] = {
        "r-1#s0": "positive",
        "r-2#s0": "positive",
        "r-2#s1": "negative",  # ties r-2 within merged Overall Stay -> neutral
        "r-3#s0": "negative",
        "r-4#s0": "positive",
        "r-5#s0": "positive",
        "r-6#s0": "positive",
        "r-7#s0": "positive",
    }

    clustering_result = ClusteringResult(
        clusters=[
            TopicCluster(
                cluster_id=0,
                snippets=stay_pos,
                representative_snippets=stay_pos,
                unique_review_ids=("r-1", "r-2"),
                review_count=2,
            ),
            TopicCluster(
                cluster_id=1,
                snippets=wifi,
                representative_snippets=wifi,
                unique_review_ids=("r-4", "r-5", "r-6", "r-7"),
                review_count=4,
            ),
            TopicCluster(
                cluster_id=2,
                snippets=stay_neg,
                representative_snippets=stay_neg,
                unique_review_ids=("r-2", "r-3"),
                review_count=2,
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
                            "clusterIds": [0, 2],
                            "name": "Overall Stay",
                            "description": "General stay experience",
                            "summary": "Guests reported mixed impressions overall.",
                        },
                        {
                            "clusterIds": [1],
                            "name": "Wi-Fi & Connectivity",
                            "description": "Internet reliability",
                            "summary": "Guests praised fast Wi-Fi.",
                        },
                    ]
                }
            )
        ]
    )

    topics = await synthesize_topics(
        clustering_result=clustering_result,
        all_snippets=[*stay_pos, *wifi, *stay_neg],
        snippet_sentiments=sentiments,
        llm_provider=provider,
        generation=3,
    )

    assert len(topics) == 2
    assert [t.name for t in topics] == ["Wi-Fi & Connectivity", "Overall Stay"]
    merged = topics[1]
    assert merged.topic_id == "gen3-topic-2"
    assert merged.review_count == 3  # r-1, r-2 (deduped), r-3 — not 4
    assert (merged.sentiment.positive, merged.sentiment.neutral, merged.sentiment.negative) == (
        1,
        1,
        1,
    )
    assert merged.sentiment_label == "Mixed"
    assert merged.positive_sentiment_percentage == 33.3


@pytest.mark.parametrize(
    "bad_topics",
    [
        # Missing cluster 1
        [
            {
                "clusterIds": [0],
                "name": "Cleanliness",
                "description": "Room hygiene",
                "summary": "Clean rooms.",
            }
        ],
        # Duplicate cluster 0 across two topics
        [
            {
                "clusterIds": [0],
                "name": "Cleanliness",
                "description": "Room hygiene",
                "summary": "Clean rooms.",
            },
            {
                "clusterIds": [0, 1],
                "name": "Dining",
                "description": "Food quality",
                "summary": "Tasty breakfast.",
            },
        ],
        # Out-of-range cluster ID 9
        [
            {
                "clusterIds": [0, 9],
                "name": "Cleanliness",
                "description": "Room hygiene",
                "summary": "Clean rooms.",
            },
            {
                "clusterIds": [1],
                "name": "Dining",
                "description": "Food quality",
                "summary": "Tasty breakfast.",
            },
        ],
        # Intra-topic duplicate [0, 0]
        [
            {
                "clusterIds": [0, 0],
                "name": "Cleanliness",
                "description": "Room hygiene",
                "summary": "Clean rooms.",
            },
            {
                "clusterIds": [1],
                "name": "Dining",
                "description": "Food quality",
                "summary": "Tasty breakfast.",
            },
        ],
        # Empty clusterIds
        [
            {
                "clusterIds": [],
                "name": "Cleanliness",
                "description": "Room hygiene",
                "summary": "Clean rooms.",
            }
        ],
    ],
)
async def test_synthesize_topics_enforces_strict_cluster_partition(
    bad_topics: list[dict[str, object]],
) -> None:
    c0 = [_snippet(0, "r-1", "Room clean")]
    c1 = [_snippet(0, "r-2", "Food good")]
    sentiments: dict[str, SentimentPolarity] = {"r-1#s0": "positive", "r-2#s0": "positive"}
    clustering_result = ClusteringResult(
        clusters=[
            TopicCluster(
                cluster_id=0,
                snippets=c0,
                representative_snippets=c0,
                unique_review_ids=("r-1",),
                review_count=1,
            ),
            TopicCluster(
                cluster_id=1,
                snippets=c1,
                representative_snippets=c1,
                unique_review_ids=("r-2",),
                review_count=1,
            ),
        ],
        dropped_noise_count=0,
        soft_assigned_noise_count=0,
        requires_llm_fallback=False,
        algorithm_version="hdbscan-v1",
    )

    with pytest.raises(LLMOutputValidationError):
        await synthesize_topics(
            clustering_result=clustering_result,
            all_snippets=[*c0, *c1],
            snippet_sentiments=sentiments,
            llm_provider=FakeLLMProvider([json.dumps({"topics": bad_topics})]),
            generation=1,
        )


async def test_analyze_hotel_corpus_consolidates_clusters_end_to_end() -> None:
    from livo_intelligence.nlp.clustering import ClusteringConfig
    from livo_intelligence.nlp.embeddings import l2_normalize_rows

    reviews: list[ReviewInput] = []
    vectors: dict[str, list[float]] = {}
    groups = (
        ("p", 5, "The stay was great", 6, 0),
        ("n", 2, "The stay was disappointing", 5, 4),
        ("c", 5, "Room cleanliness was spotless", 5, 8),
    )
    for prefix, rating, phrase, count, axis in groups:
        for i in range(count):
            text = f"{phrase} {i}"
            reviews.append(
                ReviewInput(review_id=f"{prefix}-{i}", hotel_id="h1", rating=rating, content=text)
            )
            vec = [0.0] * 12
            vec[axis] = 1.0
            vec[axis + 1] = 0.01 * i
            vectors[text] = vec

    class LocalEncoder:
        model_name = "fake-encoder"

        def encode(self, texts: Sequence[str]) -> NDArray[np.float32]:
            return l2_normalize_rows(
                np.asarray([vectors[t] for t in texts], dtype=np.float32)
            )

    class ConsolidatingLLM:
        model_name = "fake-qwen"

        async def complete_json(self, *, system_prompt: str, user_prompt: str) -> str:
            payload = json.loads(user_prompt)
            if "snippets" in payload:
                return json.dumps(
                    {
                        "items": [
                            {
                                "index": item["index"],
                                "sentiment": (
                                    "negative" if "disappointing" in item["text"] else "positive"
                                ),
                            }
                            for item in payload["snippets"]
                        ]
                    }
                )
            stay_ids = [
                c["clusterId"]
                for c in payload["clusters"]
                if "stay" in " ".join(c["representativeSnippets"]).lower()
            ]
            clean_ids = [
                c["clusterId"] for c in payload["clusters"] if c["clusterId"] not in stay_ids
            ]
            return json.dumps(
                {
                    "topics": [
                        {
                            "clusterIds": stay_ids,
                            "name": "Overall Stay",
                            "description": "General stay sentiment",
                            "summary": "Mixed stay impressions.",
                        },
                        {
                            "clusterIds": clean_ids,
                            "name": "Room Cleanliness",
                            "description": "Room hygiene",
                            "summary": "Spotless rooms.",
                        },
                    ]
                }
            )

    analysis = await analyze_hotel_corpus(
        hotel_id="h1",
        generation=2,
        watermark_seq=16,
        reviews=reviews,
        encoder=LocalEncoder(),
        llm_provider=ConsolidatingLLM(),
        clustering_config=ClusteringConfig(min_reviews_for_analysis=15),
    )

    assert [t.name for t in analysis.topics] == ["Overall Stay", "Room Cleanliness"]
    assert analysis.topics[0].review_count == 11
    assert analysis.topics[0].sentiment.positive == 6
    assert analysis.topics[0].sentiment.negative == 5
    assert analysis.topics[1].review_count == 5


async def test_classify_snippets_sentiment_deduplicates_identical_texts() -> None:
    snippets = [
        _snippet(0, "r-1", "Room was spotless"),
        _snippet(0, "r-2", "Room was spotless"),
        _snippet(0, "r-3", "Wifi was slow"),
        _snippet(1, "r-4", "Room was spotless"),
    ]
    provider = FakeLLMProvider(
        [
            json.dumps(
                {
                    "items": [
                        {"index": 0, "sentiment": "positive"},
                        {"index": 1, "sentiment": "negative"},
                    ]
                }
            )
        ]
    )

    result = await classify_snippets_sentiment(snippets, provider, batch_size=20)

    assert len(provider.calls) == 1
    payload = json.loads(provider.calls[0][1])
    assert payload["snippets"] == [
        {"index": 0, "text": "Room was spotless"},
        {"index": 1, "text": "Wifi was slow"},
    ]
    assert result == {
        "r-1#s0": "positive",
        "r-2#s0": "positive",
        "r-3#s0": "negative",
        "r-4#s1": "positive",
    }
