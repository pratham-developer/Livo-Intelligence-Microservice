"""Structured logging configuration using structlog."""

import logging

import structlog

from livo_intelligence.config import LogLevel


def configure_logging(level: LogLevel = "INFO", *, json_logs: bool = True) -> None:
    """Configure standard logging and structlog processors."""
    numeric_level = getattr(logging, level)
    logging.basicConfig(level=numeric_level, format="%(message)s", force=True)

    renderer: structlog.types.Processor = (
        structlog.processors.JSONRenderer()
        if json_logs
        else structlog.dev.ConsoleRenderer()
    )

    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.StackInfoRenderer(),
            structlog.processors.format_exc_info,
            renderer,
        ],
        wrapper_class=structlog.make_filtering_bound_logger(numeric_level),
        cache_logger_on_first_use=False,
    )
