"""RabbitMQ exchange and queue declarations."""

from dataclasses import dataclass

import aio_pika

from livo_intelligence.config import ServiceSettings


@dataclass(frozen=True, slots=True)
class ReclusterTopology:
    """Declared RabbitMQ resources for intelligence reclustering jobs."""

    exchange: aio_pika.abc.AbstractExchange
    queue: aio_pika.abc.AbstractQueue
    dlq_exchange: aio_pika.abc.AbstractExchange
    dlq_queue: aio_pika.abc.AbstractQueue


async def declare_recluster_topology(
    channel: aio_pika.abc.AbstractChannel,
    settings: ServiceSettings,
) -> ReclusterTopology:
    """Declare the Python-owned reclustering exchange, queue, and DLQ idempotently."""
    dlq_exchange = await channel.declare_exchange(
        settings.rabbitmq_recluster_dlq_exchange,
        aio_pika.ExchangeType.DIRECT,
        durable=True,
    )
    dlq_queue = await channel.declare_queue(
        settings.rabbitmq_recluster_dlq_queue,
        durable=True,
    )
    await dlq_queue.bind(
        dlq_exchange,
        routing_key=settings.rabbitmq_recluster_dlq_routing_key,
    )

    exchange = await channel.declare_exchange(
        settings.rabbitmq_recluster_exchange,
        aio_pika.ExchangeType.DIRECT,
        durable=True,
    )
    queue = await channel.declare_queue(
        settings.rabbitmq_recluster_queue,
        durable=True,
        arguments={
            "x-dead-letter-exchange": settings.rabbitmq_recluster_dlq_exchange,
            "x-dead-letter-routing-key": settings.rabbitmq_recluster_dlq_routing_key,
        },
    )
    await queue.bind(exchange, routing_key=settings.rabbitmq_recluster_routing_key)

    return ReclusterTopology(
        exchange=exchange,
        queue=queue,
        dlq_exchange=dlq_exchange,
        dlq_queue=dlq_queue,
    )


async def open_review_queue(
    channel: aio_pika.abc.AbstractChannel,
    settings: ServiceSettings,
) -> aio_pika.abc.AbstractQueue:
    """Open Spring Boot's existing review queue passively without altering its settings."""
    return await channel.declare_queue(settings.rabbitmq_review_queue, passive=True)
