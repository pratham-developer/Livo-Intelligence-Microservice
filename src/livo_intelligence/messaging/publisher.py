"""Reclustering job publisher interface and RabbitMQ adapter."""

from typing import Protocol

import aio_pika
import structlog

from livo_intelligence.domain import ReclusterRequestedEvent

_logger = structlog.get_logger(__name__)


class ReclusterPublishError(RuntimeError):
    """Raised when publishing a HotelReclusterRequested event fails."""


class ReclusterPublisher(Protocol):
    """Narrow outbound seam for enqueuing Hotel reclustering requests."""

    async def publish_recluster_requested(self, event: ReclusterRequestedEvent) -> None:
        """Publish a reclustering request persistently."""
        ...


class RabbitMQReclusterPublisher:
    """RabbitMQ-backed publisher for HotelReclusterRequested events."""

    def __init__(
        self,
        *,
        exchange: aio_pika.abc.AbstractExchange,
        routing_key: str,
    ) -> None:
        self._exchange = exchange
        self._routing_key = routing_key

    async def publish_recluster_requested(self, event: ReclusterRequestedEvent) -> None:
        """Publish a persistent JSON message and await broker confirmation."""
        payload = event.model_dump_json(by_alias=True).encode("utf-8")
        message = aio_pika.Message(
            body=payload,
            delivery_mode=aio_pika.DeliveryMode.PERSISTENT,
            content_type="application/json",
            content_encoding="utf-8",
            message_id=event.event_id,
            type=event.event_type,
        )
        try:
            await self._exchange.publish(message, routing_key=self._routing_key)
        except Exception as exc:
            _logger.error(
                "recluster_publisher.publish_failed",
                hotel_id=event.hotel_id,
                generation=event.generation,
                exc_info=True,
            )
            raise ReclusterPublishError(
                f"Failed to publish recluster request for {event.hotel_id}."
            ) from exc
