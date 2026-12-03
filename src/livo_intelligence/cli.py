"""CLI entrypoints for API and worker processes."""

import argparse
import asyncio
import sys

import uvicorn

from livo_intelligence.api.app import create_app
from livo_intelligence.config import ServiceSettings
from livo_intelligence.logging import configure_logging
from livo_intelligence.workers.clustering_worker import run_clustering_worker
from livo_intelligence.workers.ingestion_consumer import run_ingestion_consumer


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

    asyncio.run(run_clustering_worker(settings))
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
