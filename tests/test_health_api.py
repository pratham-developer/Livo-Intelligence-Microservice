import pytest
from fastapi.testclient import TestClient

from livo_intelligence.api.app import create_app
from livo_intelligence.config import ConfigurationError, ServiceSettings


def _valid_settings() -> ServiceSettings:
    return ServiceSettings(_env_file=None, internal_api_key="test-internal-key")


def test_create_app_fails_closed_without_internal_api_key() -> None:
    missing = ServiceSettings(_env_file=None, internal_api_key=None)
    blank = ServiceSettings(_env_file=None, internal_api_key="  ")

    with pytest.raises(ConfigurationError, match="INTERNAL_API_KEY"):
        create_app(settings=missing)

    with pytest.raises(ConfigurationError, match="INTERNAL_API_KEY"):
        create_app(settings=blank)


def test_health_returns_200_without_auth() -> None:
    app = create_app(settings=_valid_settings(), readiness_checks={})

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
    )
    app_error = create_app(
        settings=_valid_settings(),
        readiness_checks={"mongodb": crashing_probe, "rabbitmq": ok_probe},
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
