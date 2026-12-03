"""CLI entrypoints for API and worker processes."""

import argparse
import asyncio
import contextlib
import signal
import sys

import structlog
import uvicorn

from livo_intelligence.api.app import create_app
from livo_intelligence.config import ServiceSettings
from livo_intelligence.logging import configure_logging
from livo_intelligence.workers.ingestion_consumer import run_ingestion_consumer


async def _wait_for_shutdown(process_name: str) -> None:
    logger = structlog.get_logger(__name__)
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()

    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    logger.info("worker.standby_started", process=process_name)
    await stop_event.wait()
    logger.info("worker.shutdown_completed", process=process_name)


def run_process(
    process_name: str,
    settings: ServiceSettings,
    *,
    run_api_server: bool = True,
) -> int:
    """Start the requested microservice process."""
    configure_logging(settings.log_level, json_logs=settings.log_json)

    if process_name == "api":
        app = create_app(settings=settings)
        if run_api_server:
            uvicorn.run(
                app,
                host=settings.api_host,
                port=settings.api_port,
                log_config=None,
            )
        return 0

    if process_name == "ingestion-consumer":
        asyncio.run(run_ingestion_consumer(settings))
        return 0

    asyncio.run(_wait_for_shutdown(process_name))
    return 0


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments and run the selected Livo Intelligence Service process."""
    parser = argparse.ArgumentParser(prog="livo-intelligence")
    parser.add_argument(
        "process",
        choices=["api", "ingestion-consumer", "clustering-worker"],
        help="Service process to run.",
    )
    args = parser.parse_args(argv)
    return run_process(args.process, ServiceSettings())


if __name__ == "__main__":
    sys.exit(main())
