"""FastAPI application factory, lifecycle management, and routes."""

import asyncio
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from typing import Any, Literal

import structlog
from fastapi import FastAPI, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from pymongo import MongoClient

from livo_intelligence.api.routes import build_insights_router
from livo_intelligence.config import ServiceSettings
from livo_intelligence.db.analysis_store import AnalysisReadStore, MongoAnalysisReadStore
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
    analysis_store: AnalysisReadStore | None = None,
) -> FastAPI:
    """Create a configured FastAPI application, failing closed on missing API key."""
    resolved_settings = settings or ServiceSettings()
    api_key = resolved_settings.require_internal_api_key().get_secret_value()

    owned_mongo_client: MongoClient[Mapping[str, Any]] | None = None
    if analysis_store is None:
        owned_mongo_client = MongoClient(resolved_settings.mongodb_uri)
        resolved_store: AnalysisReadStore = MongoAnalysisReadStore(
            owned_mongo_client[resolved_settings.mongodb_database]
        )
    else:
        resolved_store = analysis_store

    checks: Mapping[str, ReadinessCheck] = (
        readiness_checks
        if readiness_checks is not None
        else default_readiness_checks(
            mongodb_uri=resolved_settings.mongodb_uri,
            rabbitmq_url=resolved_settings.rabbitmq_url,
            timeout_seconds=resolved_settings.readiness_timeout_seconds,
        )
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        await resolved_store.ensure_indexes()
        try:
            yield
        finally:
            if owned_mongo_client is not None:
                owned_mongo_client.close()

    app = FastAPI(
        title="Livo Intelligence Service",
        version="0.1.0",
        lifespan=lifespan,
    )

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

    app.include_router(
        build_insights_router(
            analysis_store=resolved_store,
            expected_api_key=api_key,
            min_reviews_required=resolved_settings.min_reviews_for_analysis,
        )
    )

    return app
