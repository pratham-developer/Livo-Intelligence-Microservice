"""RabbitMQ review ingestion consumer and message processing."""

import asyncio
import contextlib
import signal
from collections.abc import Mapping
from typing import Any, Literal, Protocol

import aio_pika
import structlog
from pydantic import ValidationError
from pymongo import MongoClient

from livo_intelligence.config import ServiceSettings
from livo_intelligence.db.ingestion_store import (
    ConflictingHotelIdError,
    IngestionStoreError,
    MongoReviewIngestionStore,
    ReviewIngestionStore,
)
from livo_intelligence.domain import ReviewCreatedEvent
from livo_intelligence.messaging.publisher import (
    RabbitMQReclusterPublisher,
    ReclusterPublisher,
    ReclusterPublishError,
)
from livo_intelligence.messaging.topology import (
    declare_recluster_topology,
    open_review_queue,
)

_logger = structlog.get_logger(__name__)

DeliveryAction = Literal["ack", "reject_dlq", "requeue"]


class IncomingMessageLike(Protocol):
    """Minimal AMQP message interface required by handle_incoming_message."""

    @property
    def body(self) -> bytes:
        """Raw message payload bytes."""
        ...

    async def ack(self, multiple: bool = False) -> None:
        """Acknowledge successful processing."""
        ...

    async def reject(self, requeue: bool = False) -> None:
        """Reject message, routing to DLQ when requeue is False."""
        ...

    async def nack(self, multiple: bool = False, requeue: bool = True) -> None:
        """Negatively acknowledge message for retry."""
        ...


class ReviewIngestionProcessor:
    """Processes ReviewCreated payloads and coordinates idempotent persistence + coalescing."""

    def __init__(
        self,
        *,
        store: ReviewIngestionStore,
        publisher: ReclusterPublisher,
    ) -> None:
        self._store = store
        self._publisher = publisher

    async def process_raw_message(self, body: bytes) -> DeliveryAction:
        """Validate, ingest idempotently, and enqueue coalesced reclustering."""
        try:
            text = body.decode("utf-8")
            event = ReviewCreatedEvent.model_validate_json(text)
        except (UnicodeDecodeError, ValidationError):
            _logger.warning("ingestion.invalid_payload", exc_info=True)
            return "reject_dlq"

        try:
            outcome = await self._store.ingest_review(event)
        except ConflictingHotelIdError:
            _logger.warning(
                "ingestion.conflicting_hotel_id",
                review_id=event.review_id,
                hotel_id=event.hotel_id,
            )
            return "reject_dlq"
        except IngestionStoreError:
            _logger.warning(
                "ingestion.store_transient_failure",
                review_id=event.review_id,
                hotel_id=event.hotel_id,
            )
            return "requeue"

        if outcome.recluster_request is not None:
            try:
                await self._publisher.publish_recluster_requested(outcome.recluster_request)
            except ReclusterPublishError:
                if outcome.revert_snapshot is not None:
                    try:
                        await self._store.revert_pending_transition(
                            hotel_id=event.hotel_id,
                            generation=outcome.recluster_request.generation,
                            snapshot=outcome.revert_snapshot,
                        )
                    except IngestionStoreError:
                        _logger.error(
                            "ingestion.revert_pending_failed",
                            hotel_id=event.hotel_id,
                            generation=outcome.recluster_request.generation,
                            exc_info=True,
                        )
                return "requeue"

        return "ack"


async def handle_incoming_message(
    message: IncomingMessageLike,
    processor: ReviewIngestionProcessor,
) -> None:
    """Process one AMQP delivery and apply the resulting ack/reject/nack."""
    action = await processor.process_raw_message(message.body)
    if action == "ack":
        await message.ack()
    elif action == "reject_dlq":
        await message.reject(requeue=False)
    else:
        await message.nack(requeue=True)


async def run_ingestion_consumer(settings: ServiceSettings) -> None:
    """Connect to MongoDB and RabbitMQ and consume review-created events until shutdown."""
    mongo_client: MongoClient[Mapping[str, Any]] = MongoClient(
        settings.mongodb_uri,
        tz_aware=True,
    )
    store = MongoReviewIngestionStore(
        mongo_client[settings.mongodb_database],
        min_reviews_for_analysis=settings.min_reviews_for_analysis,
    )
    await store.ensure_indexes()

    connection = await aio_pika.connect_robust(settings.rabbitmq_url)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    try:
        channel = await connection.channel(publisher_confirms=True)
        await channel.set_qos(prefetch_count=settings.rabbitmq_ingestion_prefetch)
        topology = await declare_recluster_topology(channel, settings)
        review_queue = await open_review_queue(channel, settings)

        publisher = RabbitMQReclusterPublisher(
            exchange=topology.exchange,
            routing_key=settings.rabbitmq_recluster_routing_key,
        )
        processor = ReviewIngestionProcessor(store=store, publisher=publisher)

        async def _on_message(message: aio_pika.abc.AbstractIncomingMessage) -> None:
            await handle_incoming_message(message, processor)

        consumer_tag = await review_queue.consume(_on_message)
        _logger.info(
            "ingestion_consumer.started",
            queue=settings.rabbitmq_review_queue,
            prefetch=settings.rabbitmq_ingestion_prefetch,
        )
        await stop_event.wait()
        await review_queue.cancel(consumer_tag)
        _logger.info("ingestion_consumer.stopped")
    finally:
        await connection.close()
        mongo_client.close()
