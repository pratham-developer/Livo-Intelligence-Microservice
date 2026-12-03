import json
from datetime import UTC, datetime
from typing import Any

import pytest

from livo_intelligence.db.ingestion_store import (
    IngestionStoreError,
    MongoReviewIngestionStore,
)
from livo_intelligence.domain import PendingRevertSnapshot, ReclusterRequestedEvent
from livo_intelligence.messaging.publisher import ReclusterPublishError
from livo_intelligence.workers.ingestion_consumer import (
    ReviewIngestionProcessor,
    handle_incoming_message,
)


class FakeReclusterPublisher:
    def __init__(self, *, fail_times: int = 0) -> None:
        self.published: list[ReclusterRequestedEvent] = []
        self._fail_times = fail_times

    async def publish_recluster_requested(self, event: ReclusterRequestedEvent) -> None:
        if self._fail_times > 0:
            self._fail_times -= 1
            raise ReclusterPublishError("temporary broker disconnect")
        self.published.append(event)


class FakeIncomingMessage:
    def __init__(self, body: bytes, *, headers: dict[str, Any] | None = None) -> None:
        self.body = body
        self.headers = headers or {}
        self.outcome: str | None = None

    async def ack(self, multiple: bool = False) -> None:
        self.outcome = "ack"

    async def reject(self, requeue: bool = False) -> None:
        self.outcome = f"reject:requeue={requeue}"

    async def nack(self, multiple: bool = False, requeue: bool = True) -> None:
        self.outcome = f"nack:requeue={requeue}"


def _spring_boot_payload(
    *,
    review_id: str = "review-56",
    hotel_id: str = "hotel-7",
    rating: int = 2,
    content: str = "This is a sample review generated for testing. The stay was okay!",
) -> bytes:
    return json.dumps(
        {
            "schemaVersion": 1,
            "eventId": f"evt-{review_id}",
            "eventType": "ReviewCreated",
            "occurredAt": "2025-08-18T18:30:00Z",
            "reviewId": review_id,
            "hotelId": hotel_id,
            "bookingId": f"booking-{review_id}",
            "rating": rating,
            "content": content,
        }
    ).encode("utf-8")


async def test_valid_spring_boot_message_ignores_amqp_headers_and_acks(mock_db: Any) -> None:
    store = MongoReviewIngestionStore(mock_db, min_reviews_for_analysis=15)
    publisher = FakeReclusterPublisher()
    processor = ReviewIngestionProcessor(store=store, publisher=publisher)

    msg = FakeIncomingMessage(
        _spring_boot_payload(),
        headers={
            "__TypeId__": "com.pratham.livo.dto.message.ReviewCreatedMessage",
            "spring_returned_message_correlation": "evt-d424074b-de0e-477e-90ae-646c11f94d39",
        },
    )
    await handle_incoming_message(msg, processor)

    assert msg.outcome == "ack"
    saved = mock_db["hotel_reviews"].find_one({"_id": "review-56"})
    assert saved is not None
    assert saved["hotelId"] == "hotel-7"
    assert saved["seq"] == 1
    assert saved["stateApplied"] is True
    assert publisher.published == []


@pytest.mark.parametrize(
    "bad_body",
    [
        b"\xff\xfe\xfd",
        b"{not-valid-json",
        json.dumps({"schemaVersion": 1, "eventType": "ReviewCreated"}).encode("utf-8"),
        json.dumps(
            {
                "schemaVersion": 1,
                "eventId": "evt-1",
                "eventType": "ReviewCreated",
                "occurredAt": "2025-08-18T18:30:00Z",
                "reviewId": "rev-1",
                "hotelId": "hotel-1",
                "rating": 3,
                "content": "Okay",
                "unexpectedExtraField": "reject-me",
            }
        ).encode("utf-8"),
        json.dumps(
            {
                "schemaVersion": 1,
                "eventId": "evt-1",
                "eventType": "ReviewCreated",
                "occurredAt": "2025-08-18T18:30:00Z",
                "reviewId": "rev-1",
                "hotelId": "   ",
                "rating": 3,
                "content": "Okay",
            }
        ).encode("utf-8"),
        json.dumps(
            {
                "schemaVersion": 1,
                "eventId": "evt-1",
                "eventType": "ReviewCreated",
                "occurredAt": "2025-08-18T18:30:00Z",
                "reviewId": "rev-1",
                "hotelId": "hotel-1",
                "rating": 9,
                "content": "Invalid rating",
            }
        ).encode("utf-8"),
    ],
)
async def test_malformed_or_invalid_payload_is_rejected_without_requeue(
    mock_db: Any,
    bad_body: bytes,
) -> None:
    processor = ReviewIngestionProcessor(
        store=MongoReviewIngestionStore(mock_db, min_reviews_for_analysis=15),
        publisher=FakeReclusterPublisher(),
    )
    msg = FakeIncomingMessage(bad_body)

    await handle_incoming_message(msg, processor)

    assert msg.outcome == "reject:requeue=False"


async def test_conflicting_hotel_id_is_rejected_without_requeue(mock_db: Any) -> None:
    processor = ReviewIngestionProcessor(
        store=MongoReviewIngestionStore(mock_db, min_reviews_for_analysis=15),
        publisher=FakeReclusterPublisher(),
    )

    first = FakeIncomingMessage(_spring_boot_payload(review_id="rev-1", hotel_id="hotel-1"))
    conflict = FakeIncomingMessage(_spring_boot_payload(review_id="rev-1", hotel_id="hotel-2"))

    await handle_incoming_message(first, processor)
    await handle_incoming_message(conflict, processor)

    assert first.outcome == "ack"
    assert conflict.outcome == "reject:requeue=False"


async def test_backlog_of_650_messages_coalesces_one_recluster_per_hotel(mock_db: Any) -> None:
    store = MongoReviewIngestionStore(mock_db, min_reviews_for_analysis=15)
    publisher = FakeReclusterPublisher()
    processor = ReviewIngestionProcessor(store=store, publisher=publisher)

    # 15 hotels * 43 unique reviews = 645 unique + 5 duplicates = 650 deliveries
    messages: list[FakeIncomingMessage] = []
    for hotel_idx in range(1, 16):
        hotel_id = f"hotel-{hotel_idx}"
        for rev_idx in range(1, 44):
            messages.append(
                FakeIncomingMessage(
                    _spring_boot_payload(
                        review_id=f"{hotel_id}-rev-{rev_idx}",
                        hotel_id=hotel_id,
                    )
                )
            )
    for dup_idx in range(1, 6):
        messages.append(
            FakeIncomingMessage(
                _spring_boot_payload(
                    review_id=f"hotel-{dup_idx}-rev-1",
                    hotel_id=f"hotel-{dup_idx}",
                )
            )
        )
    assert len(messages) == 650

    for msg in messages:
        await handle_incoming_message(msg, processor)
        assert msg.outcome == "ack"

    assert mock_db["hotel_reviews"].count_documents({}) == 645
    assert len(publisher.published) == 15
    assert {event.hotel_id for event in publisher.published} == {
        f"hotel-{i}" for i in range(1, 16)
    }
    assert all(event.generation == 1 and event.watermark_seq == 15 for event in publisher.published)


async def test_publish_failure_restores_prior_state_and_generation_for_retry(
    mock_db: Any,
) -> None:
    store = MongoReviewIngestionStore(mock_db, min_reviews_for_analysis=15)
    publisher = FakeReclusterPublisher(fail_times=1)
    processor = ReviewIngestionProcessor(store=store, publisher=publisher)

    for idx in range(1, 15):
        msg = FakeIncomingMessage(_spring_boot_payload(review_id=f"r-{idx}", hotel_id="hotel-1"))
        await handle_incoming_message(msg, processor)
        assert msg.outcome == "ack"

    trigger_msg = FakeIncomingMessage(_spring_boot_payload(review_id="r-15", hotel_id="hotel-1"))
    await handle_incoming_message(trigger_msg, processor)
    assert trigger_msg.outcome == "nack:requeue=True"
    assert publisher.published == []

    reverted_state = mock_db["hotel_clustering_state"].find_one({"_id": "hotel-1"})
    assert reverted_state["status"] == "INSUFFICIENT_DATA"
    assert reverted_state["requestedGeneration"] is None

    # Redelivery re-transitions cleanly using generation 1 (not skipped to generation 2)
    redelivery = FakeIncomingMessage(_spring_boot_payload(review_id="r-15", hotel_id="hotel-1"))
    await handle_incoming_message(redelivery, processor)
    assert redelivery.outcome == "ack"
    assert len(publisher.published) == 1
    assert publisher.published[0].hotel_id == "hotel-1"
    assert publisher.published[0].generation == 1
    assert publisher.published[0].watermark_seq == 15


async def test_publish_failure_from_failed_state_restores_error_metadata(mock_db: Any) -> None:
    failed_at = datetime(2026, 12, 3, 11, 0, tzinfo=UTC)
    mock_db["hotel_clustering_state"].insert_one(
        {
            "_id": "hotel-failed",
            "latestSeq": 20,
            "lastClusteredSeq": 15,
            "totalReviewCount": 20,
            "analyzedReviewCount": 15,
            "pendingReviewCount": 9,
            "status": "FAILED",
            "requestedGeneration": 2,
            "publishedGeneration": 1,
            "lastError": "upstream outage",
            "failedAt": failed_at,
        }
    )
    store = MongoReviewIngestionStore(mock_db, min_reviews_for_analysis=15)
    processor = ReviewIngestionProcessor(
        store=store,
        publisher=FakeReclusterPublisher(fail_times=1),
    )

    msg = FakeIncomingMessage(_spring_boot_payload(review_id="r-retry", hotel_id="hotel-failed"))
    await handle_incoming_message(msg, processor)

    assert msg.outcome == "nack:requeue=True"
    state = mock_db["hotel_clustering_state"].find_one({"_id": "hotel-failed"})
    assert state["status"] == "FAILED"
    assert state["requestedGeneration"] == 2
    assert state["lastError"] == "upstream outage"


async def test_transient_store_error_nacks_with_requeue() -> None:
    class BrokenStore:
        async def ensure_indexes(self) -> None:
            pass

        async def ingest_review(self, event: Any) -> Any:
            raise IngestionStoreError("temporary mongo error")

        async def revert_pending_transition(
            self, *, hotel_id: str, generation: int, snapshot: PendingRevertSnapshot
        ) -> None:
            pass

    processor = ReviewIngestionProcessor(
        store=BrokenStore(),
        publisher=FakeReclusterPublisher(),
    )
    msg = FakeIncomingMessage(_spring_boot_payload())
    await handle_incoming_message(msg, processor)

    assert msg.outcome == "nack:requeue=True"
