import pytest
from pydantic import ValidationError

from livo_intelligence.config import ConfigurationError, ServiceSettings


def test_service_settings_uses_expected_local_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MONGODB_URI", raising=False)
    monkeypatch.delenv("RABBITMQ_URL", raising=False)
    monkeypatch.delenv("INTERNAL_API_KEY", raising=False)

    settings = ServiceSettings(_env_file=None)

    assert settings.mongodb_uri == "mongodb://localhost:27017"
    assert settings.mongodb_database == "livo_intelligence"
    assert settings.rabbitmq_url == "amqp://guest:guest@localhost:5672/"
    assert settings.rabbitmq_review_exchange == "msg.exchange"
    assert settings.rabbitmq_review_routing_key == "review.create.key"
    assert settings.rabbitmq_review_queue == "review.create.msg.queue"
    assert settings.rabbitmq_recluster_exchange == "intelligence.exchange"
    assert settings.rabbitmq_recluster_routing_key == "hotel.recluster.key"
    assert settings.rabbitmq_recluster_queue == "hotel.recluster.msg.queue"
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


def test_service_settings_rejects_invalid_timeout_and_log_level() -> None:
    with pytest.raises(ValidationError):
        ServiceSettings(_env_file=None, readiness_timeout_seconds=0)

    with pytest.raises(ValidationError):
        ServiceSettings.model_validate({"log_level": "TRACE"})
