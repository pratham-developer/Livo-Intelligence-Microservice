"""Shared AMQP message delivery interface and action dispatcher."""

from typing import Literal, Protocol

DeliveryAction = Literal["ack", "reject_dlq", "requeue"]


class IncomingMessageLike(Protocol):
    """Minimal AMQP incoming message interface."""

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


class MessageProcessor(Protocol):
    """Processor returning a DeliveryAction for a raw AMQP body."""

    async def process_raw_message(self, body: bytes) -> DeliveryAction:
        """Process raw payload bytes and decide ack/reject/requeue."""
        ...


async def dispatch_incoming_message(
    message: IncomingMessageLike,
    processor: MessageProcessor,
) -> None:
    """Process one AMQP delivery and apply the resulting ack/reject/nack."""
    action = await processor.process_raw_message(message.body)
    if action == "ack":
        await message.ack()
    elif action == "reject_dlq":
        await message.reject(requeue=False)
    else:
        await message.nack(requeue=True)
