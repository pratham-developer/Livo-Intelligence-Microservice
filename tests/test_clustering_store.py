from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from livo_intelligence.db.clustering_store import ClusteringStoreError, MongoClusteringStore
from livo_intelligence.domain import HotelAnalysisDocument, SentimentCounts, TopicSummary


def _sample_analysis(
    hotel_id: str,
    generation: int,
    watermark: int,
    count: int,
) -> HotelAnalysisDocument:
    return HotelAnalysisDocument(
        id=f"{hotel_id}:gen:{generation}",
        hotel_id=hotel_id,
        analysis_schema_version=1,
        generation=generation,
        generated_at=datetime(2026, 12, 3, 14, 0, tzinfo=UTC),
        review_watermark=watermark,
        review_count=count,
        algorithm_version="hdbscan-v1",
        embedding_model="AkshitaS/bhasha-embed-v0",
        llm_model="qwen/qwen3.8-27b",
        topics=[
            TopicSummary(
                topic_id=f"gen{generation}-topic-1",
                name="Cleanliness",
                description="Room hygiene",
                summary="Guests praised room cleanliness.",
                review_count=count,
                sentiment=SentimentCounts(positive=count, neutral=0, negative=0),
                sentiment_label="Mostly positive",
                positive_sentiment_percentage=100.0,
            )
        ],
    )


async def test_claim_load_and_publish_subtracts_only_watermarked_pending_reviews(
    mock_db: Any,
) -> None:
    store = MongoClusteringStore(mock_db, retention_generations=2)
    now = datetime(2026, 12, 3, 13, 0, tzinfo=UTC)

    mock_db["hotel_clustering_state"].insert_one(
        {
            "_id": "hotel-7",
            "latestSeq": 15,
            "lastClusteredSeq": None,
            "totalReviewCount": 15,
            "analyzedReviewCount": None,
            "pendingReviewCount": 15,
            "status": "PENDING",
            "requestedGeneration": 1,
            "publishedGeneration": None,
        }
    )
    for seq in range(1, 16):
        mock_db["hotel_reviews"].insert_one(
            {
                "_id": f"rev-{seq}",
                "hotelId": "hotel-7",
                "rating": 5,
                "content": f"Room clean {seq}",
                "createdAt": now,
                "ingestedAt": now,
                "seq": seq,
                "stateApplied": True,
            }
        )

    claimed = await store.claim_pending_job(hotel_id="hotel-7", generation=1)
    assert claimed is not None
    assert claimed.watermark_seq == 15
    assert claimed.watermarked_new_review_count == 15

    # Stale duplicate claim for generation 1 is ignored once PROCESSING
    assert await store.claim_pending_job(hotel_id="hotel-7", generation=1) is None

    # Simulate 3 new reviews arriving mid-clustering (seq 16..18)
    for seq in range(16, 19):
        mock_db["hotel_reviews"].insert_one(
            {
                "_id": f"rev-{seq}",
                "hotelId": "hotel-7",
                "rating": 4,
                "content": f"Mid-run review {seq}",
                "createdAt": now,
                "ingestedAt": now,
                "seq": seq,
                "stateApplied": True,
            }
        )
    mock_db["hotel_clustering_state"].update_one(
        {"_id": "hotel-7"},
        {"$inc": {"latestSeq": 3, "totalReviewCount": 3, "pendingReviewCount": 3}},
    )

    loaded = await store.load_reviews_up_to_watermark("hotel-7", claimed.watermark_seq)
    assert [r.review_id for r in loaded] == [f"rev-{i}" for i in range(1, 16)]

    published = await store.publish_analysis(
        analysis=_sample_analysis("hotel-7", generation=1, watermark=15, count=15),
        watermarked_new_review_count=claimed.watermarked_new_review_count,
    )
    assert published is True

    state = mock_db["hotel_clustering_state"].find_one({"_id": "hotel-7"})
    assert state["status"] == "IDLE"
    assert state["publishedGeneration"] == 1
    assert state["lastClusteredSeq"] == 15
    assert state["analyzedReviewCount"] == 15
    # Only 15 watermarked reviews subtracted -> 3 mid-run reviews stay pending!
    assert state["pendingReviewCount"] == 3


async def test_mark_job_failed_preserves_published_generation_and_pending_count(
    mock_db: Any,
) -> None:
    store = MongoClusteringStore(mock_db)
    mock_db["hotel_analyses"].insert_one(
        _sample_analysis("hotel-9", generation=1, watermark=15, count=15).model_dump(by_alias=True)
    )
    mock_db["hotel_clustering_state"].insert_one(
        {
            "_id": "hotel-9",
            "latestSeq": 25,
            "lastClusteredSeq": 15,
            "totalReviewCount": 25,
            "analyzedReviewCount": 15,
            "pendingReviewCount": 10,
            "status": "PENDING",
            "requestedGeneration": 2,
            "publishedGeneration": 1,
        }
    )

    claimed = await store.claim_pending_job(hotel_id="hotel-9", generation=2)
    assert claimed is not None

    await store.mark_job_failed(
        hotel_id="hotel-9",
        generation=2,
        error_message="Groq rate limit exhausted",
    )

    state = mock_db["hotel_clustering_state"].find_one({"_id": "hotel-9"})
    assert state["status"] == "FAILED"
    assert state["publishedGeneration"] == 1
    assert state["pendingReviewCount"] == 10
    assert state["lastError"] == "Groq rate limit exhausted"
    assert state["failedAt"] is not None
    assert mock_db["hotel_analyses"].find_one({"_id": "hotel-9:gen:1"}) is not None


async def test_enqueue_stale_idle_hotels_triggers_only_hotels_older_than_cutoff(
    mock_db: Any,
) -> None:
    store = MongoClusteringStore(mock_db)
    now = datetime(2026, 12, 3, 14, 0, tzinfo=UTC)
    stale_time = now - timedelta(days=16)
    fresh_time = now - timedelta(days=5)

    mock_db["hotel_clustering_state"].insert_many(
        [
            {
                "_id": "hotel-stale",
                "latestSeq": 25,
                "lastClusteredSeq": 20,
                "totalReviewCount": 25,
                "analyzedReviewCount": 20,
                "pendingReviewCount": 5,
                "status": "IDLE",
                "requestedGeneration": 1,
                "publishedGeneration": 1,
                "lastClusteredAt": stale_time,
            },
            {
                "_id": "hotel-fresh",
                "latestSeq": 22,
                "lastClusteredSeq": 20,
                "totalReviewCount": 22,
                "analyzedReviewCount": 20,
                "pendingReviewCount": 2,
                "status": "IDLE",
                "requestedGeneration": 1,
                "publishedGeneration": 1,
                "lastClusteredAt": fresh_time,
            },
        ]
    )

    events = await store.enqueue_stale_idle_hotels(cutoff=now - timedelta(days=15))

    assert len(events) == 1
    assert events[0].hotel_id == "hotel-stale"
    assert events[0].generation == 2
    assert events[0].watermark_seq == 25

    stale_state = mock_db["hotel_clustering_state"].find_one({"_id": "hotel-stale"})
    fresh_state = mock_db["hotel_clustering_state"].find_one({"_id": "hotel-fresh"})
    assert stale_state["status"] == "PENDING"
    assert stale_state["requestedGeneration"] == 2
    assert fresh_state["status"] == "IDLE"


async def test_claim_caps_watermark_before_unapplied_tail_and_publish_is_immutable(
    mock_db: Any,
) -> None:
    store = MongoClusteringStore(mock_db)
    now = datetime(2026, 12, 3, 13, 0, tzinfo=UTC)
    for seq in range(1, 16):
        mock_db["hotel_reviews"].insert_one(
            {
                "_id": f"rev-{seq}",
                "hotelId": "hotel-gap",
                "rating": 5,
                "content": f"Room clean {seq}",
                "createdAt": now,
                "ingestedAt": now,
                "seq": seq,
                "stateApplied": True,
            }
        )
    # seq 16 is still mid-Step-2 (stateApplied=False)
    mock_db["hotel_reviews"].insert_one(
        {
            "_id": "rev-16",
            "hotelId": "hotel-gap",
            "rating": 4,
            "content": "In flight",
            "createdAt": now,
            "ingestedAt": now,
            "seq": 16,
            "stateApplied": False,
        }
    )
    mock_db["hotel_clustering_state"].insert_one(
        {
            "_id": "hotel-gap",
            "latestSeq": 16,
            "lastClusteredSeq": None,
            "totalReviewCount": 16,
            "analyzedReviewCount": None,
            "pendingReviewCount": 16,
            "status": "PENDING",
            "requestedGeneration": 1,
            "publishedGeneration": None,
        }
    )

    claimed = await store.claim_pending_job(hotel_id="hotel-gap", generation=1)
    assert claimed is not None
    assert claimed.watermark_seq == 15
    assert claimed.watermarked_new_review_count == 15

    # If generation 1 already exists in hotel_analyses, publish raises instead of overwriting
    mock_db["hotel_analyses"].insert_one(
        _sample_analysis("hotel-gap", generation=1, watermark=15, count=15).model_dump(
            by_alias=True
        )
    )
    with pytest.raises(ClusteringStoreError, match="already exists"):
        await store.publish_analysis(
            analysis=_sample_analysis("hotel-gap", generation=1, watermark=15, count=15),
            watermarked_new_review_count=15,
        )
