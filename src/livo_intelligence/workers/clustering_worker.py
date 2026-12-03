"""RabbitMQ clustering worker, periodic 15-day refresh sweep, and safe publishing."""

import asyncio
import contextlib
import signal
from collections.abc import Mapping
from datetime import UTC, datetime, timedelta
from typing import Any

import aio_pika
import structlog
from pydantic import ValidationError
from pymongo import MongoClient

from livo_intelligence.config import ServiceSettings
from livo_intelligence.db.clustering_store import (
    ClusteringStore,
    ClusteringStoreError,
    MongoClusteringStore,
)
from livo_intelligence.domain import ReclusterRequestedEvent
from livo_intelligence.messaging.consumer import (
    DeliveryAction,
    IncomingMessageLike,
    dispatch_incoming_message,
)
from livo_intelligence.messaging.publisher import (
    RabbitMQReclusterPublisher,
    ReclusterPublisher,
    ReclusterPublishError,
)
from livo_intelligence.messaging.topology import declare_recluster_topology
from livo_intelligence.nlp.clustering import ClusteringConfig
from livo_intelligence.nlp.embeddings import EmbeddingEncoder, create_embedding_encoder
from livo_intelligence.nlp.llm import LLMProvider, create_llm_provider
from livo_intelligence.pipeline.analyzer import analyze_hotel_corpus

_logger = structlog.get_logger(__name__)


class ClusteringWorkerProcessor:
    """Processes HotelReclusterRequested jobs with watermarked safe Generation publishing."""

    def __init__(
        self,
        *,
        store: ClusteringStore,
        encoder: EmbeddingEncoder,
        llm_provider: LLMProvider,
        clustering_config: ClusteringConfig | None = None,
        llm_batch_size: int = 45,
    ) -> None:
        self._store = store
        self._encoder = encoder
        self._llm_provider = llm_provider
        self._clustering_config = clustering_config or ClusteringConfig()
        self._llm_batch_size = llm_batch_size

    async def _fail_and_reject(
        self,
        *,
        hotel_id: str,
        generation: int,
        exc: Exception,
    ) -> DeliveryAction:
        _logger.error(
            "clustering_worker.job_failed",
            hotel_id=hotel_id,
            generation=generation,
            error=str(exc),
            exc_info=True,
        )
        try:
            await self._store.mark_job_failed(
                hotel_id=hotel_id,
                generation=generation,
                error_message=str(exc),
            )
        except ClusteringStoreError:
            _logger.error(
                "clustering_worker.mark_job_failed_error",
                hotel_id=hotel_id,
                generation=generation,
                exc_info=True,
            )
        return "reject_dlq"

    async def process_raw_message(
        self,
        body: bytes,
        *,
        redelivered: bool = False,
    ) -> DeliveryAction:
        """Claim job, execute watermarked pipeline, and publish or fail safely."""
        try:
            event = ReclusterRequestedEvent.model_validate_json(body.decode("utf-8"))
        except (UnicodeDecodeError, ValidationError):
            _logger.warning("clustering_worker.invalid_payload", exc_info=True)
            return "reject_dlq"

        try:
            claimed = await self._store.claim_pending_job(
                hotel_id=event.hotel_id,
                generation=event.generation,
            )
        except ClusteringStoreError as exc:
            if not redelivered:
                _logger.warning(
                    "clustering_worker.claim_store_requeue",
                    hotel_id=event.hotel_id,
                    generation=event.generation,
                    exc_info=True,
                )
                return "requeue"
            return await self._fail_and_reject(
                hotel_id=event.hotel_id,
                generation=event.generation,
                exc=exc,
            )

        if claimed is None:
            _logger.info(
                "clustering_worker.stale_or_duplicate_job",
                hotel_id=event.hotel_id,
                generation=event.generation,
            )
            return "ack"

        try:
            reviews = await self._store.load_reviews_up_to_watermark(
                claimed.hotel_id,
                claimed.watermark_seq,
            )
            analysis = await analyze_hotel_corpus(
                hotel_id=claimed.hotel_id,
                generation=claimed.generation,
                watermark_seq=claimed.watermark_seq,
                reviews=reviews,
                encoder=self._encoder,
                llm_provider=self._llm_provider,
                clustering_config=self._clustering_config,
                llm_batch_size=self._llm_batch_size,
            )
            published = await self._store.publish_analysis(
                analysis=analysis,
                watermarked_new_review_count=claimed.watermarked_new_review_count,
            )
            _logger.info(
                "clustering_worker.job_completed",
                hotel_id=claimed.hotel_id,
                generation=claimed.generation,
                watermark_seq=claimed.watermark_seq,
                published=published,
                topic_count=len(analysis.topics),
            )
            return "ack"
        except Exception as exc:
            return await self._fail_and_reject(
                hotel_id=claimed.hotel_id,
                generation=claimed.generation,
                exc=exc,
            )


async def handle_recluster_message(
    message: IncomingMessageLike,
    processor: ClusteringWorkerProcessor,
) -> None:
    """Process one reclustering AMQP delivery and apply ack/reject/nack."""
    await dispatch_incoming_message(message, processor)


async def run_periodic_refresh_sweep(
    *,
    store: ClusteringStore,
    publisher: ReclusterPublisher,
    periodic_refresh_days: int,
) -> int:
    """Enqueue reclustering for IDLE Hotels whose lastClusteredAt exceeds periodic_refresh_days."""
    cutoff = datetime.now(UTC) - timedelta(days=periodic_refresh_days)
    events = await store.enqueue_stale_idle_hotels(cutoff=cutoff)
    enqueued = 0
    for event in events:
        try:
            await publisher.publish_recluster_requested(event)
            enqueued += 1
        except ReclusterPublishError:
            _logger.warning(
                "clustering_worker.periodic_publish_failed",
                hotel_id=event.hotel_id,
                generation=event.generation,
                exc_info=True,
            )
            try:
                await store.revert_idle_pending_transition(
                    hotel_id=event.hotel_id,
                    generation=event.generation,
                )
            except ClusteringStoreError:
                _logger.error(
                    "clustering_worker.periodic_revert_failed",
                    hotel_id=event.hotel_id,
                    generation=event.generation,
                    exc_info=True,
                )
    return enqueued


async def _periodic_sweep_loop(
    *,
    store: ClusteringStore,
    publisher: ReclusterPublisher,
    periodic_refresh_days: int,
    interval_seconds: int,
    stop_event: asyncio.Event,
) -> None:
    while not stop_event.is_set():
        try:
            count = await run_periodic_refresh_sweep(
                store=store,
                publisher=publisher,
                periodic_refresh_days=periodic_refresh_days,
            )
            if count > 0:
                _logger.info("clustering_worker.periodic_refresh_enqueued", count=count)
        except Exception:
            _logger.warning("clustering_worker.periodic_sweep_error", exc_info=True)

        with contextlib.suppress(TimeoutError):
            await asyncio.wait_for(stop_event.wait(), timeout=float(interval_seconds))


async def setup_clustering_channel(
    connection: aio_pika.abc.AbstractConnection,
    settings: ServiceSettings,
) -> tuple[aio_pika.abc.AbstractChannel, aio_pika.abc.AbstractQueue, RabbitMQReclusterPublisher]:
    """Configure channel QoS=1, declare reclustering topology, and return queue + publisher."""
    channel = await connection.channel(publisher_confirms=True)
    await channel.set_qos(prefetch_count=1)
    topology = await declare_recluster_topology(channel, settings)
    publisher = RabbitMQReclusterPublisher(
        exchange=topology.exchange,
        routing_key=settings.rabbitmq_recluster_routing_key,
    )
    return channel, topology.queue, publisher


async def run_clustering_worker(settings: ServiceSettings) -> None:
    """Run the clustering worker with prefetch=1 and the hourly 15-day refresh loop."""
    encoder = create_embedding_encoder(settings)
    llm_provider = create_llm_provider(settings)
    mongo_client: MongoClient[Mapping[str, Any]] = MongoClient(
        settings.mongodb_uri,
        tz_aware=True,
    )
    store = MongoClusteringStore(
        mongo_client[settings.mongodb_database],
        retention_generations=settings.analysis_retention_generations,
    )
    await store.ensure_indexes()

    connection = await aio_pika.connect_robust(settings.rabbitmq_url)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    sweep_task: asyncio.Task[None] | None = None
    try:
        _channel, queue, publisher = await setup_clustering_channel(connection, settings)
        processor = ClusteringWorkerProcessor(
            store=store,
            encoder=encoder,
            llm_provider=llm_provider,
            clustering_config=ClusteringConfig(
                min_reviews_for_analysis=settings.min_reviews_for_analysis
            ),
            llm_batch_size=settings.llm_batch_size,
        )

        async def _on_message(message: aio_pika.abc.AbstractIncomingMessage) -> None:
            action = await processor.process_raw_message(
                message.body,
                redelivered=bool(message.redelivered),
            )
            if action == "ack":
                await message.ack()
            elif action == "reject_dlq":
                await message.reject(requeue=False)
            else:
                await message.nack(requeue=True)

        consumer_tag = await queue.consume(_on_message)
        sweep_task = asyncio.create_task(
            _periodic_sweep_loop(
                store=store,
                publisher=publisher,
                periodic_refresh_days=settings.periodic_refresh_days,
                interval_seconds=settings.periodic_sweep_interval_seconds,
                stop_event=stop_event,
            )
        )
        _logger.info(
            "clustering_worker.started",
            queue=settings.rabbitmq_recluster_queue,
            model=llm_provider.model_name,
            embedding_model=encoder.model_name,
        )
        await stop_event.wait()
        await queue.cancel(consumer_tag)
        _logger.info("clustering_worker.stopped")
    finally:
        stop_event.set()
        if sweep_task is not None:
            sweep_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await sweep_task
        await connection.close()
        mongo_client.close()
