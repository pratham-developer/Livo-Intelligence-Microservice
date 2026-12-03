import asyncio
from datetime import UTC, datetime
from typing import Any

import pytest

from livo_intelligence.db.ingestion_store import (
    ConflictingHotelIdError,
    MongoReviewIngestionStore,
    compute_recluster_threshold,
)
from livo_intelligence.domain import ReviewCreatedEvent


def _make_event(
    *,
    review_id: str,
    hotel_id: str = "hotel-7",
    rating: int = 4,
    content: str = "Clean room but slow wifi.",
) -> ReviewCreatedEvent:
    return ReviewCreatedEvent(
        schema_version=1,
        event_id=f"evt-{review_id}",
        event_type="ReviewCreated",
        occurred_at=datetime(2026, 12, 3, 10, 0, tzinfo=UTC),
        review_id=review_id,
        hotel_id=hotel_id,
        booking_id=f"booking-{review_id}",
        rating=rating,
        content=content,
    )


def test_compute_recluster_threshold_bounds() -> None:
    assert (
        compute_recluster_threshold(analyzed_review_count=None, min_reviews_for_analysis=15)
        == 15
    )
    assert compute_recluster_threshold(analyzed_review_count=20, min_reviews_for_analysis=15) == 10
    assert compute_recluster_threshold(analyzed_review_count=100, min_reviews_for_analysis=15) == 20
    assert compute_recluster_threshold(analyzed_review_count=500, min_reviews_for_analysis=15) == 50


async def test_ensure_indexes_is_idempotent(mock_db: Any) -> None:
    store = MongoReviewIngestionStore(mock_db, min_reviews_for_analysis=15)

    await store.ensure_indexes()
    await store.ensure_indexes()

    review_indexes = mock_db["hotel_reviews"].index_information()
    assert any(
        idx["key"] == [("hotelId", 1), ("seq", 1)]
        for idx in review_indexes.values()
    )


async def test_ingest_review_assigns_per_hotel_monotonic_seq_and_is_idempotent(
    mock_db: Any,
) -> None:
    store = MongoReviewIngestionStore(mock_db, min_reviews_for_analysis=15)

    r1 = await store.ingest_review(_make_event(review_id="rev-1", hotel_id="hotel-a"))
    r2 = await store.ingest_review(_make_event(review_id="rev-2", hotel_id="hotel-a"))
    r_other = await store.ingest_review(_make_event(review_id="rev-3", hotel_id="hotel-b"))
    dup = await store.ingest_review(_make_event(review_id="rev-1", hotel_id="hotel-a"))

    assert r1.duplicate is False
    assert r1.seq == 1
    assert r2.seq == 2
    assert r_other.seq == 1
    assert dup.duplicate is True
    assert dup.recluster_request is None

    state_a = mock_db["hotel_clustering_state"].find_one({"_id": "hotel-a"})
    assert state_a["latestSeq"] == 2
    assert state_a["totalReviewCount"] == 2
    assert state_a["pendingReviewCount"] == 2
    assert state_a["status"] == "INSUFFICIENT_DATA"


async def test_concurrent_duplicate_deliveries_do_not_double_increment(mock_db: Any) -> None:
    store = MongoReviewIngestionStore(mock_db, min_reviews_for_analysis=15)
    event = _make_event(review_id="rev-race", hotel_id="hotel-race")

    outcomes = await asyncio.gather(store.ingest_review(event), store.ingest_review(event))

    assert sorted(o.duplicate for o in outcomes) == [False, True]
    state = mock_db["hotel_clustering_state"].find_one({"_id": "hotel-race"})
    assert state["latestSeq"] == 1
    assert state["totalReviewCount"] == 1
    assert state["pendingReviewCount"] == 1


async def test_ingest_review_rejects_conflicting_hotel_id(mock_db: Any) -> None:
    store = MongoReviewIngestionStore(mock_db, min_reviews_for_analysis=15)

    await store.ingest_review(_make_event(review_id="rev-1", hotel_id="hotel-a"))

    with pytest.raises(ConflictingHotelIdError):
        await store.ingest_review(_make_event(review_id="rev-1", hotel_id="hotel-b"))


async def test_ingest_review_recovers_crash_before_and_after_state_increment(
    mock_db: Any,
) -> None:
    store = MongoReviewIngestionStore(mock_db, min_reviews_for_analysis=15)
    now = datetime(2026, 12, 3, 10, 0, tzinfo=UTC)

    # Case 1: Crash before state $inc
    mock_db["hotel_reviews"].insert_one(
        {
            "_id": "rev-before-inc",
            "hotelId": "hotel-a",
            "bookingId": "booking-1",
            "rating": 5,
            "content": "Great stay",
            "createdAt": now,
            "ingestedAt": now,
            "seq": None,
            "stateApplied": False,
        }
    )
    out1 = await store.ingest_review(_make_event(review_id="rev-before-inc", hotel_id="hotel-a"))
    assert out1.seq == 1

    # Case 2: Crash after state $inc (lastSeqReviewId already matches), before hotel_reviews $set
    mock_db["hotel_reviews"].insert_one(
        {
            "_id": "rev-after-inc",
            "hotelId": "hotel-a",
            "bookingId": "booking-2",
            "rating": 4,
            "content": "Nice view",
            "createdAt": now,
            "ingestedAt": now,
            "seq": None,
            "stateApplied": False,
        }
    )
    mock_db["hotel_clustering_state"].update_one(
        {"_id": "hotel-a"},
        {
            "$inc": {"latestSeq": 1, "totalReviewCount": 1, "pendingReviewCount": 1},
            "$set": {"lastSeqReviewId": "rev-after-inc"},
        },
    )

    out2 = await store.ingest_review(_make_event(review_id="rev-after-inc", hotel_id="hotel-a"))
    assert out2.seq == 2
    state = mock_db["hotel_clustering_state"].find_one({"_id": "hotel-a"})
    assert state["latestSeq"] == 2
    assert state["totalReviewCount"] == 2
    assert state["pendingReviewCount"] == 2
    saved = mock_db["hotel_reviews"].find_one({"_id": "rev-after-inc"})
    assert saved["seq"] == 2
    assert saved["stateApplied"] is True


async def test_burst_coalesces_to_single_recluster_request_at_threshold(mock_db: Any) -> None:
    store = MongoReviewIngestionStore(mock_db, min_reviews_for_analysis=15)

    requests = []
    for idx in range(1, 26):
        outcome = await store.ingest_review(_make_event(review_id=f"rev-{idx}", hotel_id="hotel-7"))
        if outcome.recluster_request is not None:
            requests.append(outcome.recluster_request)

    assert len(requests) == 1
    assert requests[0].hotel_id == "hotel-7"
    assert requests[0].generation == 1
    assert requests[0].watermark_seq == 15

    state = mock_db["hotel_clustering_state"].find_one({"_id": "hotel-7"})
    assert state["status"] == "PENDING"
    assert state["requestedGeneration"] == 1
    assert state["totalReviewCount"] == 25
    assert state["pendingReviewCount"] == 25


async def test_subsequent_recluster_uses_dynamic_threshold_and_recovers_from_failed(
    mock_db: Any,
) -> None:
    store = MongoReviewIngestionStore(mock_db, min_reviews_for_analysis=15)
    mock_db["hotel_clustering_state"].insert_one(
        {
            "_id": "hotel-large",
            "latestSeq": 100,
            "lastClusteredSeq": 100,
            "totalReviewCount": 100,
            "analyzedReviewCount": 100,
            "pendingReviewCount": 0,
            "status": "IDLE",
            "requestedGeneration": 1,
            "publishedGeneration": 1,
        }
    )

    # Dynamic threshold for 100 analyzed reviews = 20
    requests = []
    for idx in range(1, 20):
        out = await store.ingest_review(_make_event(review_id=f"r-{idx}", hotel_id="hotel-large"))
        if out.recluster_request is not None:
            requests.append(out.recluster_request)
    assert requests == []

    # 20th pending review triggers generation 2
    trigger = await store.ingest_review(_make_event(review_id="r-20", hotel_id="hotel-large"))
    assert trigger.recluster_request is not None
    assert trigger.recluster_request.generation == 2
    assert trigger.recluster_request.watermark_seq == 120

    # Simulate FAILED state with enough pending reviews; next arrival re-triggers generation 3
    mock_db["hotel_clustering_state"].update_one(
        {"_id": "hotel-large"},
        {
            "$set": {
                "status": "FAILED",
                "lastError": "Groq timeout",
                "failedAt": datetime(2026, 12, 3, 11, 0, tzinfo=UTC),
            }
        },
    )
    retry_trigger = await store.ingest_review(
        _make_event(review_id="r-21", hotel_id="hotel-large")
    )
    assert retry_trigger.recluster_request is not None
    assert retry_trigger.recluster_request.generation == 3
    state = mock_db["hotel_clustering_state"].find_one({"_id": "hotel-large"})
    assert state["status"] == "PENDING"
    assert state["lastError"] is None
    assert state["failedAt"] is None
