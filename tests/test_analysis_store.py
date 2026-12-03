from datetime import UTC, datetime
from typing import Any

import mongomock
import pytest

from livo_intelligence.db.analysis_store import AnalysisStoreError, MongoAnalysisReadStore


def _mock_db() -> Any:
    client: Any = mongomock.MongoClient()
    return client["livo_intelligence"]


async def test_ensure_indexes_is_idempotent() -> None:
    db = _mock_db()
    store = MongoAnalysisReadStore(db)

    await store.ensure_indexes()
    await store.ensure_indexes()

    analyses_indexes = db["hotel_analyses"].index_information()
    state_indexes = db["hotel_clustering_state"].index_information()

    assert any(
        idx["key"] == [("hotelId", 1), ("generation", -1)] and idx.get("unique") is True
        for idx in analyses_indexes.values()
    )
    assert any(
        idx["key"] == [("status", 1), ("lastClusteredAt", 1)]
        for idx in state_indexes.values()
    )


async def test_get_hotel_analysis_returns_empty_snapshot_for_unknown_hotel() -> None:
    store = MongoAnalysisReadStore(_mock_db())

    snapshot = await store.get_hotel_analysis("hotel-unknown")

    assert snapshot.state is None
    assert snapshot.analysis is None


async def test_get_hotel_analysis_selects_published_generation_only() -> None:
    db = _mock_db()
    now = datetime(2026, 12, 3, 10, 0, tzinfo=UTC)

    db["hotel_clustering_state"].insert_one(
        {
            "_id": "hotel-7",
            "latestSeq": 35,
            "lastClusteredSeq": 25,
            "totalReviewCount": 35,
            "analyzedReviewCount": 25,
            "pendingReviewCount": 10,
            "status": "PROCESSING",
            "requestedGeneration": 3,
            "publishedGeneration": 2,
            "lastClusteredAt": now,
        }
    )
    db["hotel_analyses"].insert_many(
        [
            {
                "_id": "hotel-7:gen:2",
                "hotelId": "hotel-7",
                "analysisSchemaVersion": 1,
                "generation": 2,
                "generatedAt": now,
                "reviewWatermark": 25,
                "reviewCount": 25,
                "algorithmVersion": "hdbscan-v1",
                "embeddingModel": "AkshitaS/bhasha-embed-v0",
                "llmModel": "qwen/qwen3.8-27b",
                "topics": [
                    {
                        "topicId": "gen2-topic-1",
                        "name": "Cleanliness",
                        "description": "Room and bathroom hygiene",
                        "summary": "Guests consistently praise room cleanliness.",
                        "reviewCount": 14,
                        "sentiment": {"positive": 12, "neutral": 1, "negative": 1},
                        "sentimentLabel": "Mostly positive",
                        "positiveSentimentPercentage": 85.7,
                    }
                ],
            },
            {
                "_id": "hotel-7:gen:3",
                "hotelId": "hotel-7",
                "analysisSchemaVersion": 1,
                "generation": 3,
                "generatedAt": now,
                "reviewWatermark": 35,
                "reviewCount": 35,
                "algorithmVersion": "hdbscan-v1",
                "embeddingModel": "AkshitaS/bhasha-embed-v0",
                "llmModel": "qwen/qwen3.8-27b",
                "topics": [],
            },
        ]
    )

    store = MongoAnalysisReadStore(db)
    snapshot = await store.get_hotel_analysis("hotel-7")

    assert snapshot.state is not None
    assert snapshot.state.status == "PROCESSING"
    assert snapshot.state.published_generation == 2
    assert snapshot.analysis is not None
    assert snapshot.analysis.generation == 2
    assert len(snapshot.analysis.topics) == 1
    assert snapshot.analysis.topics[0].name == "Cleanliness"


async def test_get_hotel_analysis_raises_store_error_when_published_generation_missing() -> None:
    db = _mock_db()
    db["hotel_clustering_state"].insert_one(
        {
            "_id": "hotel-broken",
            "latestSeq": 20,
            "totalReviewCount": 20,
            "pendingReviewCount": 0,
            "status": "IDLE",
            "publishedGeneration": 1,
        }
    )
    store = MongoAnalysisReadStore(db)

    with pytest.raises(AnalysisStoreError, match="missing"):
        await store.get_hotel_analysis("hotel-broken")


async def test_get_hotel_analysis_normalizes_naive_datetimes_to_utc() -> None:
    db = _mock_db()
    naive_now = datetime(2026, 12, 3, 13, 0)
    db["hotel_clustering_state"].insert_one(
        {
            "_id": "hotel-tz",
            "latestSeq": 15,
            "totalReviewCount": 15,
            "pendingReviewCount": 0,
            "status": "IDLE",
            "publishedGeneration": 1,
            "lastClusteredAt": naive_now,
        }
    )
    db["hotel_analyses"].insert_one(
        {
            "_id": "hotel-tz:gen:1",
            "hotelId": "hotel-tz",
            "generation": 1,
            "generatedAt": naive_now,
            "reviewCount": 15,
            "topics": [],
        }
    )

    snapshot = await MongoAnalysisReadStore(db).get_hotel_analysis("hotel-tz")

    assert snapshot.state is not None
    assert snapshot.state.last_clustered_at is not None
    assert snapshot.state.last_clustered_at.tzinfo == UTC
    assert snapshot.analysis is not None
    assert snapshot.analysis.generated_at.tzinfo == UTC
