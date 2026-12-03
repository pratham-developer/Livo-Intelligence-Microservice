"""Service configuration backed by Pydantic v2 settings."""

from typing import Literal
from urllib.parse import urlparse

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class ConfigurationError(ValueError):
    """Raised when required runtime configuration is missing or invalid."""


def _require_non_blank(value: str, field_name: str) -> str:
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be blank.")
    return stripped


class ServiceSettings(BaseSettings):
    """Validated runtime settings for API and worker processes."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    log_level: LogLevel = "INFO"
    log_json: bool = True

    api_host: str = "0.0.0.0"
    api_port: int = Field(default=8000, ge=1, le=65535)
    internal_api_key: SecretStr | None = None
    readiness_timeout_seconds: float = Field(default=2.0, gt=0.0)

    mongodb_uri: str = "mongodb://localhost:27017"
    mongodb_database: str = "livo_intelligence"
    rabbitmq_url: str = "amqp://guest:guest@localhost:5672/"
    rabbitmq_review_exchange: str = "msg.exchange"
    rabbitmq_review_routing_key: str = "review.create.key"
    rabbitmq_review_queue: str = "review.create.msg.queue"
    rabbitmq_recluster_exchange: str = "intelligence.exchange"
    rabbitmq_recluster_routing_key: str = "hotel.recluster.key"
    rabbitmq_recluster_queue: str = "hotel.recluster.msg.queue"
    rabbitmq_recluster_dlq_exchange: str = "intelligence.dlq.exchange"
    rabbitmq_recluster_dlq_routing_key: str = "hotel.recluster.dlq.key"
    rabbitmq_recluster_dlq_queue: str = "hotel.recluster.dlq.queue"
    rabbitmq_ingestion_prefetch: int = Field(default=50, ge=1)
    min_reviews_for_analysis: int = Field(default=15, ge=1)
    embedding_model: str = "AkshitaS/bhasha-embed-v0"

    llm_provider: str = "groq"
    groq_api_key: SecretStr | None = None
    groq_model: str = "qwen/qwen3.8-27b"
    llm_batch_size: int = Field(default=20, ge=1, le=200)
    llm_max_retries: int = Field(default=4, ge=0, le=10)
    llm_base_backoff_seconds: float = Field(default=1.0, gt=0.0)
    llm_timeout_seconds: float = Field(default=45.0, gt=0.0)
    periodic_refresh_days: int = Field(default=15, ge=1)
    periodic_sweep_interval_seconds: int = Field(default=3600, ge=1)
    analysis_retention_generations: int = Field(default=3, ge=1)

    @field_validator(
        "api_host",
        "mongodb_database",
        "embedding_model",
        "llm_provider",
        "groq_model",
        "rabbitmq_review_exchange",
        "rabbitmq_review_routing_key",
        "rabbitmq_review_queue",
        "rabbitmq_recluster_exchange",
        "rabbitmq_recluster_routing_key",
        "rabbitmq_recluster_queue",
        "rabbitmq_recluster_dlq_exchange",
        "rabbitmq_recluster_dlq_routing_key",
        "rabbitmq_recluster_dlq_queue",
    )
    @classmethod
    def _validate_non_blank_strings(cls, value: str, info: object) -> str:
        field_name = getattr(info, "field_name", "value")
        return _require_non_blank(value, str(field_name))

    @field_validator("mongodb_uri")
    @classmethod
    def _validate_mongodb_uri(cls, value: str) -> str:
        cleaned = _require_non_blank(value, "mongodb_uri")
        scheme = urlparse(cleaned).scheme.lower()
        if scheme not in {"mongodb", "mongodb+srv"}:
            raise ValueError("mongodb_uri must use mongodb:// or mongodb+srv:// scheme.")
        return cleaned

    @field_validator("rabbitmq_url")
    @classmethod
    def _validate_rabbitmq_url(cls, value: str) -> str:
        cleaned = _require_non_blank(value, "rabbitmq_url")
        scheme = urlparse(cleaned).scheme.lower()
        if scheme not in {"amqp", "amqps"}:
            raise ValueError("rabbitmq_url must use amqp:// or amqps:// scheme.")
        return cleaned

    def _require_secret(self, secret: SecretStr | None, env_name: str) -> SecretStr:
        if secret is None:
            raise ConfigurationError(f"{env_name} must be configured.")
        stripped = secret.get_secret_value().strip()
        if not stripped:
            raise ConfigurationError(f"{env_name} must not be blank.")
        return SecretStr(stripped)

    def require_internal_api_key(self) -> SecretStr:
        """Return a non-blank internal API key or fail closed."""
        return self._require_secret(self.internal_api_key, "INTERNAL_API_KEY")

    def require_groq_api_key(self) -> SecretStr:
        """Return a non-blank Groq API key or fail closed."""
        return self._require_secret(self.groq_api_key, "GROQ_API_KEY")
