"""Service configuration backed by Pydantic v2 settings."""

from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class ConfigurationError(ValueError):
    """Raised when required runtime configuration is missing or invalid."""


class ServiceSettings(BaseSettings):
    """Validated runtime settings for API and worker processes."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    log_json: bool = True

    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    internal_api_key: SecretStr | None = None
    readiness_timeout_seconds: float = Field(default=2.0, gt=0.0)

    mongodb_uri: str = Field(default="mongodb://localhost:27017", min_length=1)
    mongodb_database: str = Field(default="livo_intelligence", min_length=1)

    rabbitmq_url: str = Field(
        default="amqp://guest:guest@localhost:5672/",
        min_length=1,
    )
    rabbitmq_review_exchange: str = Field(default="msg.exchange", min_length=1)
    rabbitmq_review_routing_key: str = Field(default="review.create.key", min_length=1)
    rabbitmq_review_queue: str = Field(default="review.create.msg.queue", min_length=1)

    rabbitmq_recluster_exchange: str = Field(default="intelligence.exchange", min_length=1)
    rabbitmq_recluster_routing_key: str = Field(default="hotel.recluster.key", min_length=1)
    rabbitmq_recluster_queue: str = Field(default="hotel.recluster.msg.queue", min_length=1)
    rabbitmq_recluster_dlq_exchange: str = Field(
        default="intelligence.dlq.exchange",
        min_length=1,
    )
    rabbitmq_recluster_dlq_routing_key: str = Field(
        default="hotel.recluster.dlq.key",
        min_length=1,
    )
    rabbitmq_recluster_dlq_queue: str = Field(
        default="hotel.recluster.dlq.queue",
        min_length=1,
    )

    def require_internal_api_key(self) -> SecretStr:
        """Return a non-blank internal API key or fail closed."""
        if self.internal_api_key is None:
            raise ConfigurationError("INTERNAL_API_KEY must be configured for the API service.")
        stripped = self.internal_api_key.get_secret_value().strip()
        if not stripped:
            raise ConfigurationError("INTERNAL_API_KEY must not be blank.")
        return SecretStr(stripped)
