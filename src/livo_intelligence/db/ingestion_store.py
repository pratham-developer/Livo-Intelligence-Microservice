"""Ingestion store interface and MongoDB adapter with atomic watermark coalescing."""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Literal, Protocol
from uuid import uuid4

import structlog
from pydantic import ValidationError
from pymongo import ASCENDING, ReturnDocument
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError, PyMongoError

from livo_intelligence.domain import (
    HotelClusteringStateDocument,
    IngestionOutcome,
    PendingRevertSnapshot,
    ReclusterRequestedEvent,
    ReviewCreatedEvent,
)

_logger = structlog.get_logger(__name__)


class IngestionStoreError(RuntimeError):
    """Raised on transient or unexpected MongoDB ingestion failures."""


class ConflictingHotelIdError(ValueError):
    """Raised when a duplicate reviewId arrives with a different hotelId."""


@dataclass(frozen=True, slots=True)
class _ReviewInsertResult:
    status: Literal["NEW", "NEEDS_RECOVERY", "ALREADY_APPLIED"]
    seq: int | None = None


def compute_recluster_threshold(
    *,
    analyzed_review_count: int | None,
    min_reviews_for_analysis: int,
) -> int:
    """Compute the review threshold needed to trigger the next reclustering run."""
    if analyzed_review_count is None:
        return min_reviews_for_analysis
    return max(10, min(50, int(0.20 * analyzed_review_count)))


class ReviewIngestionStore(Protocol):
    """Narrow persistence seam for idempotent Review ingestion and job coalescing."""

    async def ensure_indexes(self) -> None:
        """Create required indexes idempotently."""
        ...

    async def ingest_review(self, event: ReviewCreatedEvent) -> IngestionOutcome:
        """Persist a Review idempotently, allocate seq, and coalesce recluster work."""
        ...

    async def revert_pending_transition(
        self,
        *,
        hotel_id: str,
        generation: int,
        snapshot: PendingRevertSnapshot,
    ) -> None:
        """Roll back a PENDING transition if RabbitMQ publication fails."""
        ...


class MongoReviewIngestionStore:
    """MongoDB-backed ReviewIngestionStore safe on standalone MongoDB instances."""

    def __init__(
        self,
        database: Database[Mapping[str, Any]],
        *,
        min_reviews_for_analysis: int = 15,
    ) -> None:
        self._reviews = database["hotel_reviews"]
        self._states = database["hotel_clustering_state"]
        self._min_reviews_for_analysis = min_reviews_for_analysis
        self._hotel_locks: dict[str, asyncio.Lock] = {}

    def _lock_for_hotel(self, hotel_id: str) -> asyncio.Lock:
        lock = self._hotel_locks.get(hotel_id)
        if lock is None:
            lock = asyncio.Lock()
            self._hotel_locks[hotel_id] = lock
        return lock

    async def ensure_indexes(self) -> None:
        """Create required indexes on hotel_reviews and hotel_clustering_state."""

        def _create() -> None:
            try:
                self._reviews.create_index(
                    [("hotelId", ASCENDING), ("seq", ASCENDING)],
                    name="idx_reviews_hotel_seq",
                )
                self._states.create_index(
                    [("status", ASCENDING), ("lastClusteredAt", ASCENDING)],
                    name="idx_state_status_last_clustered",
                )
            except PyMongoError as exc:
                _logger.error("ingestion_store.ensure_indexes_failed", exc_info=True)
                raise IngestionStoreError("Failed to initialize ingestion indexes.") from exc

        await asyncio.to_thread(_create)

    async def ingest_review(self, event: ReviewCreatedEvent) -> IngestionOutcome:
        """Execute crash-safe two-step ingestion and atomic PENDING coalescing."""

        def _ingest() -> IngestionOutcome:
            now = datetime.now(UTC)
            try:
                insert_result = self._insert_or_check_duplicate(event, now=now)
                if insert_result.status == "ALREADY_APPLIED":
                    return self._handle_duplicate_coalescing(event.hotel_id, now=now)

                state_doc = self._apply_state_and_seq(event, insert_result=insert_result)
                state = HotelClusteringStateDocument.model_validate(state_doc)
                revert_snapshot, recluster_request = self._maybe_transition_pending(
                    state,
                    now=now,
                )
                return IngestionOutcome(
                    duplicate=False,
                    seq=state.latest_seq if insert_result.seq is None else insert_result.seq,
                    revert_snapshot=revert_snapshot,
                    recluster_request=recluster_request,
                )
            except ConflictingHotelIdError:
                raise
            except (PyMongoError, ValidationError) as exc:
                _logger.error(
                    "ingestion_store.ingest_failed",
                    review_id=event.review_id,
                    hotel_id=event.hotel_id,
                    exc_info=True,
                )
                raise IngestionStoreError(
                    f"Failed to ingest review {event.review_id}."
                ) from exc

        async with self._lock_for_hotel(event.hotel_id):
            return await asyncio.to_thread(_ingest)

    async def revert_pending_transition(
        self,
        *,
        hotel_id: str,
        generation: int,
        snapshot: PendingRevertSnapshot,
    ) -> None:
        """Restore prior Clustering State if publishing a PENDING job fails."""

        def _revert() -> None:
            try:
                self._states.update_one(
                    {
                        "_id": hotel_id,
                        "status": "PENDING",
                        "requestedGeneration": generation,
                    },
                    {
                        "$set": {
                            "status": snapshot.status,
                            "requestedGeneration": snapshot.requested_generation,
                            "lastError": snapshot.last_error,
                            "failedAt": snapshot.failed_at,
                        }
                    },
                )
            except PyMongoError as exc:
                _logger.error(
                    "ingestion_store.revert_pending_failed",
                    hotel_id=hotel_id,
                    generation=generation,
                    exc_info=True,
                )
                raise IngestionStoreError(
                    f"Failed to revert pending transition for {hotel_id}."
                ) from exc

        async with self._lock_for_hotel(hotel_id):
            await asyncio.to_thread(_revert)

    def _handle_duplicate_coalescing(
        self,
        hotel_id: str,
        *,
        now: datetime,
    ) -> IngestionOutcome:
        raw_state = self._states.find_one({"_id": hotel_id})
        if raw_state is None:
            return IngestionOutcome(duplicate=True)
        state = HotelClusteringStateDocument.model_validate(raw_state)
        revert_snapshot, recluster_request = self._maybe_transition_pending(state, now=now)
        return IngestionOutcome(
            duplicate=True,
            revert_snapshot=revert_snapshot,
            recluster_request=recluster_request,
        )

    def _insert_or_check_duplicate(
        self,
        event: ReviewCreatedEvent,
        *,
        now: datetime,
    ) -> _ReviewInsertResult:
        doc = {
            "_id": event.review_id,
            "hotelId": event.hotel_id,
            "bookingId": event.booking_id,
            "rating": event.rating,
            "content": event.content,
            "createdAt": event.occurred_at,
            "ingestedAt": now,
            "seq": None,
            "stateApplied": False,
        }
        try:
            self._reviews.insert_one(doc)
            return _ReviewInsertResult(status="NEW")
        except DuplicateKeyError:
            existing = self._reviews.find_one({"_id": event.review_id})
            if existing is None:
                raise IngestionStoreError(
                    f"DuplicateKeyError for {event.review_id} but document not found."
                ) from None
            if existing.get("hotelId") != event.hotel_id:
                raise ConflictingHotelIdError(
                    f"Review {event.review_id} belongs to {existing.get('hotelId')}, "
                    f"not {event.hotel_id}."
                ) from None
            if existing.get("stateApplied") is True:
                return _ReviewInsertResult(status="ALREADY_APPLIED")
            raw_seq = existing.get("seq")
            return _ReviewInsertResult(
                status="NEEDS_RECOVERY",
                seq=int(raw_seq) if isinstance(raw_seq, int) else None,
            )

    def _apply_state_and_seq(
        self,
        event: ReviewCreatedEvent,
        *,
        insert_result: _ReviewInsertResult,
    ) -> Mapping[str, Any]:
        if insert_result.seq is not None:
            self._reviews.update_one(
                {"_id": event.review_id},
                {"$set": {"stateApplied": True}},
            )
            existing_state = self._states.find_one({"_id": event.hotel_id})
            if existing_state is not None:
                return existing_state

        # Crash recovery: if state already incremented for this reviewId before writing
        # back to hotel_reviews, reuse latestSeq without double-incrementing counts.
        if insert_result.status == "NEEDS_RECOVERY":
            already_allocated = self._states.find_one(
                {"_id": event.hotel_id, "lastSeqReviewId": event.review_id}
            )
            if already_allocated is not None:
                allocated_seq = int(already_allocated["latestSeq"])
                self._reviews.update_one(
                    {"_id": event.review_id, "seq": None},
                    {"$set": {"seq": allocated_seq, "stateApplied": True}},
                )
                return already_allocated

        updated_state = self._states.find_one_and_update(
            {"_id": event.hotel_id},
            {
                "$inc": {
                    "latestSeq": 1,
                    "totalReviewCount": 1,
                    "pendingReviewCount": 1,
                },
                "$set": {"lastSeqReviewId": event.review_id},
                "$setOnInsert": {
                    "lastClusteredSeq": None,
                    "analyzedReviewCount": None,
                    "status": "INSUFFICIENT_DATA",
                    "requestedGeneration": None,
                    "publishedGeneration": None,
                    "lastClusteredAt": None,
                    "lastError": None,
                    "failedAt": None,
                },
            },
            upsert=True,
            return_document=ReturnDocument.AFTER,
        )
        if updated_state is None:
            raise IngestionStoreError(
                f"Failed to allocate seq watermark for hotel {event.hotel_id}."
            )

        allocated_seq = int(updated_state["latestSeq"])
        self._reviews.update_one(
            {"_id": event.review_id, "seq": None},
            {"$set": {"seq": allocated_seq, "stateApplied": True}},
        )
        return updated_state

    def _maybe_transition_pending(
        self,
        state: HotelClusteringStateDocument,
        *,
        now: datetime,
    ) -> tuple[PendingRevertSnapshot | None, ReclusterRequestedEvent | None]:
        if state.status in {"PENDING", "PROCESSING"}:
            return None, None

        threshold = compute_recluster_threshold(
            analyzed_review_count=state.analyzed_review_count
            if state.published_generation is not None
            else None,
            min_reviews_for_analysis=self._min_reviews_for_analysis,
        )
        count_to_check = (
            state.total_review_count
            if state.published_generation is None
            else state.pending_review_count
        )
        if count_to_check < threshold:
            return None, None

        next_generation = (state.requested_generation or 0) + 1
        claimed = self._states.find_one_and_update(
            {
                "_id": state.hotel_id,
                "status": {"$nin": ["PENDING", "PROCESSING"]},
                "requestedGeneration": state.requested_generation,
            },
            {
                "$set": {
                    "status": "PENDING",
                    "requestedGeneration": next_generation,
                    "lastError": None,
                    "failedAt": None,
                }
            },
            return_document=ReturnDocument.AFTER,
        )
        if claimed is None:
            return None, None

        revert_snapshot = PendingRevertSnapshot(
            status=state.status,
            requested_generation=state.requested_generation,
            last_error=state.last_error,
            failed_at=state.failed_at,
        )
        request = ReclusterRequestedEvent(
            event_id=f"evt-{uuid4()}",
            occurred_at=now,
            hotel_id=state.hotel_id,
            generation=next_generation,
            watermark_seq=int(claimed["latestSeq"]),
        )
        return revert_snapshot, request
