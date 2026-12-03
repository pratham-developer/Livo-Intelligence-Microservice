"""CLI entrypoints for API and worker processes."""

import argparse
import sys

import structlog
import uvicorn

from livo_intelligence.api.app import create_app
from livo_intelligence.config import ServiceSettings
from livo_intelligence.logging import configure_logging


def main(argv: list[str] | None = None) -> int:
    """Run the selected Livo Intelligence Service process."""
    parser = argparse.ArgumentParser(prog="livo-intelligence")
    parser.add_argument(
        "process",
        choices=["api", "ingestion-consumer", "clustering-worker"],
        help="Service process to run.",
    )
    args = parser.parse_args(argv)

    settings = ServiceSettings()
    configure_logging(settings.log_level, json_logs=settings.log_json)
    logger = structlog.get_logger(__name__)

    if args.process == "api":
        app = create_app(settings=settings)
        uvicorn.run(app, host=settings.api_host, port=settings.api_port)
        return 0

    logger.error("entrypoint.not_implemented", process=args.process)
    return 1


if __name__ == "__main__":
    sys.exit(main())
