import mongomock
import pytest
from fastapi.testclient import TestClient

from livo_intelligence.api.app import create_app
from livo_intelligence.config import ConfigurationError, ServiceSettings
from livo_intelligence.db.analysis_store import MongoAnalysisReadStore


def _valid_settings() -> ServiceSettings:
    return ServiceSettings(_env_file=None, internal_api_key="test-internal-key")


def _test_store() -> MongoAnalysisReadStore:
    return MongoAnalysisReadStore(mongomock.MongoClient()["livo_intelligence"])


def test_create_app_fails_closed_without_internal_api_key() -> None:
    missing = ServiceSettings(_env_file=None, internal_api_key=None)
    blank = ServiceSettings(_env_file=None, internal_api_key="  ")

    with pytest.raises(ConfigurationError, match="INTERNAL_API_KEY"):
        create_app(settings=missing, analysis_store=_test_store())

    with pytest.raises(ConfigurationError, match="INTERNAL_API_KEY"):
        create_app(settings=blank, analysis_store=_test_store())


def test_health_returns_200_without_auth() -> None:
    app = create_app(
        settings=_valid_settings(),
        readiness_checks={},
        analysis_store=_test_store(),
    )

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_ready_returns_200_when_all_dependencies_pass() -> None:
    async def ok_probe() -> bool:
        return True

    app = create_app(
        settings=_valid_settings(),
        readiness_checks={"mongodb": ok_probe, "rabbitmq": ok_probe},
        analysis_store=_test_store(),
    )

    with TestClient(app) as client:
        response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "checks": {"mongodb": "ok", "rabbitmq": "ok"},
    }


def test_ready_returns_503_when_a_dependency_fails_or_raises() -> None:
    async def ok_probe() -> bool:
        return True

    async def failing_probe() -> bool:
        return False

    async def crashing_probe() -> bool:
        raise ConnectionError("broker unreachable")

    app_false = create_app(
        settings=_valid_settings(),
        readiness_checks={"mongodb": ok_probe, "rabbitmq": failing_probe},
        analysis_store=_test_store(),
    )
    app_error = create_app(
        settings=_valid_settings(),
        readiness_checks={"mongodb": crashing_probe, "rabbitmq": ok_probe},
        analysis_store=_test_store(),
    )

    with TestClient(app_false) as client:
        resp_false = client.get("/ready")
    with TestClient(app_error) as client:
        resp_error = client.get("/ready")

    assert resp_false.status_code == 503
    assert resp_false.json() == {
        "status": "not_ready",
        "checks": {"mongodb": "ok", "rabbitmq": "error"},
    }
    assert resp_error.status_code == 503
    assert resp_error.json() == {
        "status": "not_ready",
        "checks": {"mongodb": "error", "rabbitmq": "ok"},
    }
