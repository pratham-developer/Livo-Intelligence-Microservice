import json
from datetime import UTC, datetime
from typing import Any

import aio_pika
import pytest

from livo_intelligence.config import ServiceSettings
from livo_intelligence.domain import ReclusterRequestedEvent
from livo_intelligence.messaging.publisher import (
    RabbitMQReclusterPublisher,
    ReclusterPublishError,
)
from livo_intelligence.messaging.topology import (
    declare_recluster_topology,
    open_review_queue,
)


class FakeQueue:
    def __init__(self, name: str) -> None:
        self.name = name
        self.bindings: list[tuple[Any, str]] = []

    async def bind(self, exchange: Any, routing_key: str) -> None:
        self.bindings.append((exchange, routing_key))


class FakeExchange:
    def __init__(self, name: str, *, fail: bool = False) -> None:
        self.name = name
        self.fail = fail
        self.published: list[tuple[aio_pika.Message, str]] = []

    async def publish(self, message: aio_pika.Message, routing_key: str) -> None:
        if self.fail:
            raise OSError("broker closed")
        self.published.append((message, routing_key))


class FakeChannel:
    def __init__(self) -> None:
        self.declared_exchanges: list[dict[str, Any]] = []
        self.declared_queues: list[dict[str, Any]] = []

    async def declare_exchange(
        self,
        name: str,
        exchange_type: aio_pika.ExchangeType,
        *,
        durable: bool = False,
    ) -> FakeExchange:
        self.declared_exchanges.append(
            {"name": name, "type": exchange_type, "durable": durable}
        )
        return FakeExchange(name)

    async def declare_queue(
        self,
        name: str,
        *,
        durable: bool = False,
        passive: bool = False,
        arguments: dict[str, Any] | None = None,
    ) -> FakeQueue:
        self.declared_queues.append(
            {
                "name": name,
                "durable": durable,
                "passive": passive,
                "arguments": arguments,
            }
        )
        return FakeQueue(name)


async def test_open_review_queue_declares_passively() -> None:
    settings = ServiceSettings(_env_file=None)
    channel = FakeChannel()

    queue = await open_review_queue(channel, settings)  # type: ignore[arg-type]

    assert queue.name == "review.create.msg.queue"
    assert channel.declared_queues == [
        {
            "name": "review.create.msg.queue",
            "durable": False,
            "passive": True,
            "arguments": None,
        }
    ]


async def test_declare_recluster_topology_wires_exchange_queue_and_dlq() -> None:
    settings = ServiceSettings(_env_file=None)
    channel = FakeChannel()

    topology = await declare_recluster_topology(channel, settings)  # type: ignore[arg-type]

    assert topology.exchange.name == "intelligence.exchange"
    assert topology.queue.name == "hotel.recluster.msg.queue"
    assert topology.dlq_exchange.name == "intelligence.dlq.exchange"
    assert topology.dlq_queue.name == "hotel.recluster.dlq.queue"
    assert channel.declared_queues[1]["arguments"] == {
        "x-dead-letter-exchange": "intelligence.dlq.exchange",
        "x-dead-letter-routing-key": "hotel.recluster.dlq.key",
    }


async def test_rabbitmq_publisher_emits_persistent_json_message() -> None:
    exchange = FakeExchange("intelligence.exchange")
    publisher = RabbitMQReclusterPublisher(
        exchange=exchange,  # type: ignore[arg-type]
        routing_key="hotel.recluster.key",
    )
    event = ReclusterRequestedEvent(
        event_id="evt-123",
        occurred_at=datetime(2026, 12, 3, 13, 0, tzinfo=UTC),
        hotel_id="hotel-7",
        generation=2,
        watermark_seq=35,
    )

    await publisher.publish_recluster_requested(event)

    assert len(exchange.published) == 1
    msg, routing_key = exchange.published[0]
    assert routing_key == "hotel.recluster.key"
    assert msg.delivery_mode == aio_pika.DeliveryMode.PERSISTENT
    assert msg.content_type == "application/json"
    assert msg.message_id == "evt-123"
    body = json.loads(msg.body.decode("utf-8"))
    assert body["hotelId"] == "hotel-7"
    assert body["generation"] == 2
    assert body["watermarkSeq"] == 35


async def test_rabbitmq_publisher_wraps_broker_errors() -> None:
    exchange = FakeExchange("intelligence.exchange", fail=True)
    publisher = RabbitMQReclusterPublisher(
        exchange=exchange,  # type: ignore[arg-type]
        routing_key="hotel.recluster.key",
    )
    event = ReclusterRequestedEvent(
        event_id="evt-123",
        occurred_at=datetime(2026, 12, 3, 13, 0, tzinfo=UTC),
        hotel_id="hotel-7",
        generation=1,
        watermark_seq=15,
    )

    with pytest.raises(ReclusterPublishError):
        await publisher.publish_recluster_requested(event)
