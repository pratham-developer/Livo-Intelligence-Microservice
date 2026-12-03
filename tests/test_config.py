import pytest
from pydantic import ValidationError

from livo_intelligence.config import ConfigurationError, ServiceSettings


def test_service_settings_uses_expected_local_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MONGODB_URI", raising=False)
    monkeypatch.delenv("RABBITMQ_URL", raising=False)
    monkeypatch.delenv("INTERNAL_API_KEY", raising=False)

    settings = ServiceSettings(_env_file=None)

    assert settings.mongodb_uri == "mongodb://localhost:27017"
    assert settings.rabbitmq_url == "amqp://guest:guest@localhost:5672/"
    assert settings.internal_api_key is None


def test_require_internal_api_key_fails_when_missing_or_blank() -> None:
    missing = ServiceSettings(_env_file=None, internal_api_key=None)
    blank = ServiceSettings(_env_file=None, internal_api_key="   ")

    with pytest.raises(ConfigurationError, match="INTERNAL_API_KEY"):
        missing.require_internal_api_key()

    with pytest.raises(ConfigurationError, match="INTERNAL_API_KEY"):
        blank.require_internal_api_key()


def test_require_internal_api_key_returns_stripped_secret() -> None:
    settings = ServiceSettings(_env_file=None, internal_api_key="super-secret-key")

    secret = settings.require_internal_api_key()

    assert secret.get_secret_value() == "super-secret-key"


@pytest.mark.parametrize(
    "payload",
    [
        {"readiness_timeout_seconds": 0},
        {"log_level": "TRACE"},
        {"api_host": "   "},
        {"mongodb_uri": "   "},
        {"mongodb_uri": "http://localhost:27017"},
        {"rabbitmq_url": "   "},
        {"rabbitmq_url": "http://localhost:5672"},
    ],
)
def test_service_settings_rejects_invalid_boundary_values(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        ServiceSettings.model_validate(payload)
