"""Swappable LLM provider interface, Groq adapter, and rate-limit retry handling."""

import asyncio
import re
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, Protocol

import groq
import structlog

from livo_intelligence.config import ConfigurationError, ServiceSettings

_logger = structlog.get_logger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)
_BODY_RETRY_DELAY_RE = re.compile(
    r"try again in\s+(\d+(?:\.\d+)?)\s*(ms|s)\b",
    re.IGNORECASE,
)


class LLMProviderError(RuntimeError):
    """Raised when an LLM provider request fails permanently or exhausts retries."""


class LLMProvider(Protocol):
    """Narrow interface for JSON-structured LLM completions."""

    @property
    def model_name(self) -> str:
        """Identifier of the backing LLM model."""
        ...

    async def complete_json(self, *, system_prompt: str, user_prompt: str) -> str:
        """Execute a completion and return cleaned JSON text."""
        ...


LLMProviderBuilder = Callable[[ServiceSettings], LLMProvider]


def extract_json_payload(raw_text: str) -> str:
    """Strip model <think> blocks and optional Markdown code fences from LLM output."""
    without_think = _THINK_BLOCK_RE.sub("", raw_text).strip()
    fence_match = _CODE_FENCE_RE.match(without_think)
    if fence_match is not None:
        return fence_match.group(1).strip()
    return without_think


def _parse_retry_after(error: groq.APIStatusError) -> float | None:
    response = getattr(error, "response", None)
    headers = getattr(response, "headers", None)
    if headers is not None:
        raw_value = headers.get("retry-after") or headers.get("Retry-After")
        if raw_value is not None:
            try:
                return max(0.0, float(raw_value))
            except (TypeError, ValueError):
                pass
            try:
                target = parsedate_to_datetime(str(raw_value))
                if target.tzinfo is None:
                    target = target.replace(tzinfo=UTC)
                return max(0.0, (target - datetime.now(UTC)).total_seconds())
            except (TypeError, ValueError):
                pass

    body_match = _BODY_RETRY_DELAY_RE.search(str(error))
    if body_match is not None:
        amount = float(body_match.group(1))
        unit = body_match.group(2).lower()
        return max(0.0, amount / 1000.0 if unit == "ms" else amount)

    return None


def _is_retryable_status_error(error: groq.APIStatusError) -> bool:
    status_code = getattr(error, "status_code", None)
    return status_code == 429 or (isinstance(status_code, int) and status_code >= 500)


class GroqLLMProvider:
    """Groq API adapter with Retry-After + exponential backoff resilience."""

    def __init__(
        self,
        *,
        api_key: str,
        model_name: str = "qwen/qwen3.8-27b",
        max_retries: int = 4,
        base_backoff_seconds: float = 1.0,
        timeout_seconds: float = 45.0,
        client: Any | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._model_name = model_name
        self._max_retries = max_retries
        self._base_backoff_seconds = base_backoff_seconds
        self._sleep = sleep_fn
        self._client: Any = (
            client
            if client is not None
            else groq.AsyncGroq(
                api_key=api_key,
                timeout=timeout_seconds,
                max_retries=0,
            )
        )

    @property
    def model_name(self) -> str:
        """Configured Groq model identifier."""
        return self._model_name

    async def _sleep_for_retry(
        self,
        *,
        attempt: int,
        reason: str,
        exc: Exception,
        retry_after: float | None = None,
        status_code: int | None = None,
    ) -> None:
        if attempt >= self._max_retries:
            raise LLMProviderError(
                f"Groq {reason} retries exhausted after {self._max_retries} retries."
            ) from exc
        backoff = self._base_backoff_seconds * (2**attempt)
        delay = (retry_after + backoff) if retry_after is not None else backoff
        _logger.warning(
            "llm.groq_retrying",
            reason=reason,
            status_code=status_code,
            attempt=attempt + 1,
            delay_seconds=delay,
        )
        await self._sleep(delay)

    async def complete_json(self, *, system_prompt: str, user_prompt: str) -> str:
        """Call Groq chat completions expecting JSON, retrying 429 and transient errors."""
        for attempt in range(self._max_retries + 1):
            try:
                response = await self._client.chat.completions.create(
                    model=self._model_name,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt},
                    ],
                    temperature=0.1,
                    response_format={"type": "json_object"},
                )
                choices = getattr(response, "choices", None) or []
                if not choices:
                    raise LLMProviderError("Groq returned no completion choices.")
                content = getattr(choices[0].message, "content", None)
                if not isinstance(content, str):
                    raise LLMProviderError("Groq returned a non-text completion payload.")
                cleaned = extract_json_payload(content)
                if not cleaned:
                    raise LLMProviderError("Groq returned an empty completion payload.")
                return cleaned
            except LLMProviderError:
                raise
            except groq.AuthenticationError as exc:
                raise LLMProviderError("Groq authentication failed.") from exc
            except groq.APIStatusError as exc:
                if not _is_retryable_status_error(exc):
                    raise LLMProviderError(
                        f"Groq request failed with non-retryable status {exc.status_code}."
                    ) from exc
                await self._sleep_for_retry(
                    attempt=attempt,
                    reason="status_error",
                    exc=exc,
                    retry_after=_parse_retry_after(exc),
                    status_code=exc.status_code,
                )
            except (groq.APITimeoutError, groq.APIConnectionError) as exc:
                await self._sleep_for_retry(
                    attempt=attempt,
                    reason="connection_error",
                    exc=exc,
                )
            except groq.APIError as exc:
                raise LLMProviderError(f"Groq API request failed: {exc}") from exc

        raise LLMProviderError("Groq retries exhausted.")


def _build_groq_provider(settings: ServiceSettings) -> LLMProvider:
    api_key = settings.require_groq_api_key().get_secret_value()
    return GroqLLMProvider(
        api_key=api_key,
        model_name=settings.groq_model,
        max_retries=settings.llm_max_retries,
        base_backoff_seconds=settings.llm_base_backoff_seconds,
        timeout_seconds=settings.llm_timeout_seconds,
    )


_PROVIDER_REGISTRY: dict[str, LLMProviderBuilder] = {
    "groq": _build_groq_provider,
}


def create_llm_provider(
    settings: ServiceSettings,
    *,
    registry: dict[str, LLMProviderBuilder] | None = None,
) -> LLMProvider:
    """Instantiate the configured LLMProvider from ServiceSettings."""
    builders = registry if registry is not None else _PROVIDER_REGISTRY
    builder = builders.get(settings.llm_provider.lower())
    if builder is None:
        raise ConfigurationError(f"Unsupported LLM provider: {settings.llm_provider}")
    return builder(settings)
