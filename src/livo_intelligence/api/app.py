"""FastAPI application factory and operational probe endpoints."""

import asyncio
from collections.abc import Mapping
from typing import Literal

import structlog
from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from livo_intelligence.config import ServiceSettings
from livo_intelligence.probes import ReadinessCheck, default_readiness_checks

_logger = structlog.get_logger(__name__)

CheckStatus = Literal["ok", "error"]


class HealthResponse(BaseModel):
    """Liveness probe response."""

    status: Literal["ok"]


class ReadinessResponse(BaseModel):
    """Readiness probe response."""

    status: Literal["ready", "not_ready"]
    checks: dict[str, CheckStatus]


async def _run_probe(name: str, probe: ReadinessCheck) -> tuple[str, CheckStatus]:
    try:
        healthy = await probe()
    except Exception:
        _logger.warning("readiness.probe_exception", dependency=name, exc_info=True)
        return name, "error"
    return name, ("ok" if healthy else "error")


def create_app(
    settings: ServiceSettings | None = None,
    readiness_checks: Mapping[str, ReadinessCheck] | None = None,
) -> FastAPI:
    """Create a configured FastAPI application, failing closed on missing API key."""
    resolved_settings = settings or ServiceSettings()
    resolved_settings.require_internal_api_key()

    checks: Mapping[str, ReadinessCheck] = (
        readiness_checks
        if readiness_checks is not None
        else default_readiness_checks(
            mongodb_uri=resolved_settings.mongodb_uri,
            rabbitmq_url=resolved_settings.rabbitmq_url,
            timeout_seconds=resolved_settings.readiness_timeout_seconds,
        )
    )

    app = FastAPI(title="Livo Intelligence Service", version="0.1.0")

    @app.get("/health", response_model=HealthResponse, tags=["operations"])
    async def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get(
        "/ready",
        response_model=ReadinessResponse,
        responses={503: {"model": ReadinessResponse}},
        tags=["operations"],
    )
    async def ready() -> JSONResponse:
        probe_results = await asyncio.gather(
            *(_run_probe(name, probe) for name, probe in checks.items())
        )
        results: dict[str, CheckStatus] = dict(probe_results)
        all_ok = all(check_status == "ok" for check_status in results.values())

        body = ReadinessResponse(
            status="ready" if all_ok else "not_ready",
            checks=results,
        )
        http_status = (
            status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
        )
        return JSONResponse(status_code=http_status, content=body.model_dump())

    return app
