"""Dependency connectivity probes for readiness checks."""

import asyncio
from collections.abc import Awaitable, Callable

import aio_pika
import structlog
from pymongo import MongoClient

ReadinessCheck = Callable[[], Awaitable[bool]]

_logger = structlog.get_logger(__name__)


def make_mongodb_probe(uri: str, timeout_seconds: float) -> ReadinessCheck:
    """Create an async readiness probe that pings MongoDB within timeout_seconds."""
    timeout_ms = max(100, int(timeout_seconds * 1000))

    async def _check() -> bool:
        def _ping() -> bool:
            client: MongoClient[dict[str, object]] = MongoClient(
                uri,
                serverSelectionTimeoutMS=timeout_ms,
                connectTimeoutMS=timeout_ms,
                socketTimeoutMS=timeout_ms,
            )
            try:
                client.admin.command("ping")
                return True
            finally:
                client.close()

        try:
            return await asyncio.wait_for(asyncio.to_thread(_ping), timeout=timeout_seconds)
        except Exception:
            _logger.warning("readiness.mongodb_failed", exc_info=True)
            return False

    return _check


def make_rabbitmq_probe(url: str, timeout_seconds: float) -> ReadinessCheck:
    """Create an async readiness probe that connects to RabbitMQ within timeout_seconds."""

    async def _check() -> bool:
        connection: aio_pika.abc.AbstractConnection | None = None
        try:
            connection = await asyncio.wait_for(
                aio_pika.connect(url, timeout=timeout_seconds),
                timeout=timeout_seconds,
            )
            return True
        except Exception:
            _logger.warning("readiness.rabbitmq_failed", exc_info=True)
            return False
        finally:
            if connection is not None:
                await connection.close()

    return _check


def default_readiness_checks(
    *,
    mongodb_uri: str,
    rabbitmq_url: str,
    timeout_seconds: float,
) -> dict[str, ReadinessCheck]:
    """Build default MongoDB and RabbitMQ readiness checks."""
    return {
        "mongodb": make_mongodb_probe(mongodb_uri, timeout_seconds),
        "rabbitmq": make_rabbitmq_probe(rabbitmq_url, timeout_seconds),
    }
