"""FastAPI application factory and operational probe endpoints."""

from collections.abc import Mapping

from fastapi import FastAPI, status
from fastapi.responses import JSONResponse

from livo_intelligence.config import ServiceSettings
from livo_intelligence.logging import configure_logging
from livo_intelligence.probes import ReadinessCheck, default_readiness_checks


def create_app(
    settings: ServiceSettings | None = None,
    readiness_checks: Mapping[str, ReadinessCheck] | None = None,
) -> FastAPI:
    """Create a configured FastAPI application, failing closed on missing API key."""
    resolved_settings = settings or ServiceSettings()
    resolved_settings.require_internal_api_key()
    configure_logging(resolved_settings.log_level, json_logs=resolved_settings.log_json)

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
    app.state.settings = resolved_settings

    @app.get("/health", tags=["operations"])
    async def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/ready", tags=["operations"])
    async def ready() -> JSONResponse:
        results: dict[str, str] = {}
        all_ok = True
        for name, probe in checks.items():
            try:
                healthy = await probe()
            except Exception:
                healthy = False
            results[name] = "ok" if healthy else "error"
            if not healthy:
                all_ok = False

        http_status = (
            status.HTTP_200_OK if all_ok else status.HTTP_503_SERVICE_UNAVAILABLE
        )
        payload = {
            "status": "ready" if all_ok else "not_ready",
            "checks": results,
        }
        return JSONResponse(status_code=http_status, content=payload)

    return app
