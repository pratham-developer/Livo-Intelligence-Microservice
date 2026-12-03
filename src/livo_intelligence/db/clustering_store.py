"""Persistence interface and MongoDB adapter for watermarked clustering and publishing."""

import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol
from uuid import uuid4

import structlog
from pydantic import ValidationError
from pymongo import ASCENDING, ReturnDocument
from pymongo.database import Database
from pymongo.errors import DuplicateKeyError, PyMongoError

from livo_intelligence.db.indexes import ensure_all_indexes
from livo_intelligence.domain import (
    HotelAnalysisDocument,
    HotelClusteringStateDocument,
    ReclusterRequestedEvent,
)
from livo_intelligence.nlp.preprocessing import ReviewInput

_logger = structlog.get_logger(__name__)


class ClusteringStoreError(RuntimeError):
    """Raised when clustering persistence fails or state cannot be updated."""


@dataclass(frozen=True, slots=True)
class ClaimedClusteringJob:
    """Claimed reclustering job with captured Watermark boundaries."""

    hotel_id: str
    generation: int
    watermark_seq: int
    watermarked_new_review_count: int


class ClusteringStore(Protocol):
    """Narrow persistence seam for the clustering worker and periodic refresh sweep."""

    async def ensure_indexes(self) -> None:
        """Create required indexes idempotently."""
        ...

    async def claim_pending_job(
        self,
        *,
        hotel_id: str,
        generation: int,
    ) -> ClaimedClusteringJob | None:
        """Atomically claim a PENDING job and capture its Watermark."""
        ...

    async def load_reviews_up_to_watermark(
        self,
        hotel_id: str,
        watermark_seq: int,
    ) -> list[ReviewInput]:
        """Load all eligible Reviews for a Hotel up to watermark_seq."""
        ...

    async def publish_analysis(
        self,
        *,
        analysis: HotelAnalysisDocument,
        watermarked_new_review_count: int,
    ) -> bool:
        """Publish an immutable Generation and advance Clustering State safely."""
        ...

    async def mark_job_failed(
        self,
        *,
        hotel_id: str,
        generation: int,
        error_message: str,
    ) -> None:
        """Record failure without disturbing prior published Generations or pending counts."""
        ...

    async def enqueue_stale_idle_hotels(
        self,
        *,
        cutoff: datetime,
    ) -> list[ReclusterRequestedEvent]:
        """Transition IDLE Hotels older than cutoff to PENDING and return events."""
        ...

    async def revert_idle_pending_transition(
        self,
        *,
        hotel_id: str,
        generation: int,
    ) -> None:
        """Revert a periodic PENDING transition back to IDLE if publishing fails."""
        ...


class MongoClusteringStore:
    """MongoDB-backed ClusteringStore safe on standalone MongoDB instances."""

    def __init__(
        self,
        database: Database[Mapping[str, Any]],
        *,
        retention_generations: int = 3,
    ) -> None:
        self._reviews = database["hotel_reviews"]
        self._states = database["hotel_clustering_state"]
        self._analyses = database["hotel_analyses"]
        self._retention_generations = retention_generations

    async def ensure_indexes(self) -> None:
        """Create indexes across reviews, state, and analyses idempotently."""

        def _create() -> None:
            try:
                ensure_all_indexes(self._reviews.database)
            except PyMongoError as exc:
                _logger.error("clustering_store.ensure_indexes_failed", exc_info=True)
                raise ClusteringStoreError("Failed to initialize clustering indexes.") from exc

        await asyncio.to_thread(_create)

    def _contiguous_applied_watermark(
        self,
        *,
        hotel_id: str,
        last_clustered_seq: int,
        latest_seq: int,
    ) -> tuple[int, int]:
        """Return (contiguous_watermark_seq, new_review_count) skipping unapplied tail gaps."""
        applied_seqs = [
            int(doc["seq"])
            for doc in self._reviews.find(
                {
                    "hotelId": hotel_id,
                    "stateApplied": True,
                    "seq": {"$gt": last_clustered_seq, "$lte": latest_seq},
                },
                {"seq": 1},
            ).sort("seq", ASCENDING)
            if isinstance(doc.get("seq"), int)
        ]
        watermark = last_clustered_seq
        count = 0
        for seq in applied_seqs:
            if seq == watermark + 1:
                watermark = seq
                count += 1
            else:
                break
        return watermark, count

    async def claim_pending_job(
        self,
        *,
        hotel_id: str,
        generation: int,
    ) -> ClaimedClusteringJob | None:
        """Atomically transition PENDING -> PROCESSING and capture contiguous Watermark."""

        def _claim() -> ClaimedClusteringJob | None:
            try:
                claimed = self._states.find_one_and_update(
                    {
                        "_id": hotel_id,
                        "status": "PENDING",
                        "requestedGeneration": generation,
                    },
                    {
                        "$set": {
                            "status": "PROCESSING",
                            "lastError": None,
                            "failedAt": None,
                        }
                    },
                    return_document=ReturnDocument.AFTER,
                )
                if claimed is None:
                    return None

                state = HotelClusteringStateDocument.model_validate(claimed)
                last_seq = state.last_clustered_seq or 0
                watermark_seq, new_count = self._contiguous_applied_watermark(
                    hotel_id=hotel_id,
                    last_clustered_seq=last_seq,
                    latest_seq=state.latest_seq,
                )
                return ClaimedClusteringJob(
                    hotel_id=hotel_id,
                    generation=generation,
                    watermark_seq=watermark_seq,
                    watermarked_new_review_count=new_count,
                )
            except (PyMongoError, ValidationError) as exc:
                _logger.error(
                    "clustering_store.claim_failed",
                    hotel_id=hotel_id,
                    generation=generation,
                    exc_info=True,
                )
                raise ClusteringStoreError(
                    f"Failed to claim clustering job for {hotel_id} gen {generation}."
                ) from exc

        return await asyncio.to_thread(_claim)

    async def load_reviews_up_to_watermark(
        self,
        hotel_id: str,
        watermark_seq: int,
    ) -> list[ReviewInput]:
        """Load all eligible Reviews up to watermark_seq ordered by seq."""

        def _load() -> list[ReviewInput]:
            try:
                cursor = self._reviews.find(
                    {
                        "hotelId": hotel_id,
                        "stateApplied": True,
                        "seq": {"$lte": watermark_seq},
                    }
                ).sort("seq", ASCENDING)
                return [
                    ReviewInput(
                        review_id=str(doc["_id"]),
                        hotel_id=str(doc["hotelId"]),
                        rating=int(doc["rating"]),
                        content=str(doc["content"]),
                    )
                    for doc in cursor
                ]
            except (PyMongoError, KeyError, TypeError, ValidationError) as exc:
                _logger.error(
                    "clustering_store.load_reviews_failed",
                    hotel_id=hotel_id,
                    watermark_seq=watermark_seq,
                    exc_info=True,
                )
                raise ClusteringStoreError(
                    f"Failed to load reviews for {hotel_id} up to seq {watermark_seq}."
                ) from exc

        return await asyncio.to_thread(_load)

    async def publish_analysis(
        self,
        *,
        analysis: HotelAnalysisDocument,
        watermarked_new_review_count: int,
    ) -> bool:
        """Insert immutable Generation and atomically advance Clustering State."""

        def _publish() -> bool:
            try:
                current_state = self._states.find_one(
                    {
                        "_id": analysis.hotel_id,
                        "status": "PROCESSING",
                        "requestedGeneration": analysis.generation,
                    }
                )
                if current_state is None:
                    return False

                payload = analysis.model_dump(by_alias=True)
                try:
                    self._analyses.insert_one(payload)
                except DuplicateKeyError as exc:
                    raise ClusteringStoreError(
                        f"Generation {analysis.generation} already exists for {analysis.hotel_id}."
                    ) from exc

                updated = self._states.find_one_and_update(
                    {
                        "_id": analysis.hotel_id,
                        "status": "PROCESSING",
                        "requestedGeneration": analysis.generation,
                    },
                    {
                        "$set": {
                            "status": "IDLE",
                            "publishedGeneration": analysis.generation,
                            "lastClusteredSeq": analysis.review_watermark,
                            "analyzedReviewCount": analysis.review_count,
                            "lastClusteredAt": analysis.generated_at,
                            "lastError": None,
                            "failedAt": None,
                        },
                        "$inc": {"pendingReviewCount": -watermarked_new_review_count},
                    },
                    return_document=ReturnDocument.AFTER,
                )
                if updated is None:
                    return False

                if int(updated.get("pendingReviewCount", 0)) < 0:
                    self._states.update_one(
                        {"_id": analysis.hotel_id, "pendingReviewCount": {"$lt": 0}},
                        {"$set": {"pendingReviewCount": 0}},
                    )

                min_keep_generation = analysis.generation - self._retention_generations + 1
                if min_keep_generation > 1:
                    self._analyses.delete_many(
                        {
                            "hotelId": analysis.hotel_id,
                            "generation": {"$lt": min_keep_generation},
                        }
                    )
                return True
            except ClusteringStoreError:
                raise
            except PyMongoError as exc:
                _logger.error(
                    "clustering_store.publish_failed",
                    hotel_id=analysis.hotel_id,
                    generation=analysis.generation,
                    exc_info=True,
                )
                raise ClusteringStoreError(
                    f"Failed to publish generation {analysis.generation} for {analysis.hotel_id}."
                ) from exc

        return await asyncio.to_thread(_publish)

    async def mark_job_failed(
        self,
        *,
        hotel_id: str,
        generation: int,
        error_message: str,
    ) -> None:
        """Mark Clustering State FAILED while preserving publishedGeneration and pending count."""

        def _fail() -> None:
            try:
                self._states.update_one(
                    {
                        "_id": hotel_id,
                        "status": "PROCESSING",
                        "requestedGeneration": generation,
                    },
                    {
                        "$set": {
                            "status": "FAILED",
                            "lastError": error_message[:500],
                            "failedAt": datetime.now(UTC),
                        }
                    },
                )
            except PyMongoError as exc:
                _logger.error(
                    "clustering_store.mark_failed_error",
                    hotel_id=hotel_id,
                    generation=generation,
                    exc_info=True,
                )
                raise ClusteringStoreError(
                    f"Failed to mark clustering job failed for {hotel_id}."
                ) from exc

        await asyncio.to_thread(_fail)

    async def enqueue_stale_idle_hotels(
        self,
        *,
        cutoff: datetime,
    ) -> list[ReclusterRequestedEvent]:
        """Atomically transition IDLE Hotels older than cutoff to PENDING."""

        def _sweep() -> list[ReclusterRequestedEvent]:
            now = datetime.now(UTC)
            events: list[ReclusterRequestedEvent] = []
            try:
                stale_docs = list(
                    self._states.find(
                        {
                            "status": "IDLE",
                            "lastClusteredAt": {"$lte": cutoff},
                        }
                    )
                )
                for raw in stale_docs:
                    state = HotelClusteringStateDocument.model_validate(raw)
                    next_gen = (state.requested_generation or 0) + 1
                    claimed = self._states.find_one_and_update(
                        {
                            "_id": state.hotel_id,
                            "status": "IDLE",
                            "requestedGeneration": state.requested_generation,
                        },
                        {
                            "$set": {
                                "status": "PENDING",
                                "requestedGeneration": next_gen,
                                "lastError": None,
                                "failedAt": None,
                            }
                        },
                        return_document=ReturnDocument.AFTER,
                    )
                    if claimed is not None and int(claimed["latestSeq"]) >= 1:
                        events.append(
                            ReclusterRequestedEvent(
                                event_id=f"evt-{uuid4()}",
                                occurred_at=now,
                                hotel_id=state.hotel_id,
                                generation=next_gen,
                                watermark_seq=int(claimed["latestSeq"]),
                            )
                        )
                return events
            except (PyMongoError, ValidationError) as exc:
                _logger.error("clustering_store.stale_sweep_failed", exc_info=True)
                raise ClusteringStoreError("Failed periodic refresh sweep.") from exc

        return await asyncio.to_thread(_sweep)

    async def revert_idle_pending_transition(
        self,
        *,
        hotel_id: str,
        generation: int,
    ) -> None:
        """Revert a periodic PENDING transition back to IDLE if publishing fails."""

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
                            "status": "IDLE",
                            "requestedGeneration": generation - 1 if generation > 1 else None,
                        }
                    },
                )
            except PyMongoError as exc:
                _logger.error(
                    "clustering_store.revert_idle_failed",
                    hotel_id=hotel_id,
                    generation=generation,
                    exc_info=True,
                )
                raise ClusteringStoreError(
                    f"Failed to revert periodic PENDING transition for {hotel_id}."
                ) from exc

        await asyncio.to_thread(_revert)
