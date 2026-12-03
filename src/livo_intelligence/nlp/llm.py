"""Swappable LLM provider interface, Groq adapter, and rate-limit retry handling."""

import asyncio
import re
from collections.abc import Awaitable, Callable
from typing import Any, Protocol

import groq
import structlog

from livo_intelligence.config import ConfigurationError, ServiceSettings

_logger = structlog.get_logger(__name__)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)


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
    if headers is None:
        return None
    raw_value = headers.get("retry-after")
    if raw_value is None:
        return None
    try:
        parsed = float(raw_value)
    except (TypeError, ValueError):
        return None
    return max(0.0, parsed)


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

    async def complete_json(self, *, system_prompt: str, user_prompt: str) -> str:
        """Call Groq chat completions expecting JSON, retrying 429 and transient 5xx/network."""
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
                content = response.choices[0].message.content
                if not isinstance(content, str) or not content.strip():
                    raise LLMProviderError("Groq returned an empty completion payload.")
                return extract_json_payload(content)
            except groq.AuthenticationError as exc:
                raise LLMProviderError("Groq authentication failed.") from exc
            except groq.APIStatusError as exc:
                if not _is_retryable_status_error(exc):
                    raise LLMProviderError(
                        f"Groq request failed with non-retryable status {exc.status_code}."
                    ) from exc
                if attempt >= self._max_retries:
                    raise LLMProviderError(
                        f"Groq retries exhausted after {self._max_retries} retries."
                    ) from exc
                backoff = self._base_backoff_seconds * (2**attempt)
                retry_after = _parse_retry_after(exc)
                delay = max(backoff, retry_after) if retry_after is not None else backoff
                _logger.warning(
                    "llm.groq_retrying",
                    status_code=exc.status_code,
                    attempt=attempt + 1,
                    delay_seconds=delay,
                )
                await self._sleep(delay)
            except (groq.APITimeoutError, groq.APIConnectionError) as exc:
                if attempt >= self._max_retries:
                    raise LLMProviderError(
                        f"Groq connection retries exhausted after {self._max_retries} retries."
                    ) from exc
                delay = self._base_backoff_seconds * (2**attempt)
                _logger.warning(
                    "llm.groq_connection_retrying",
                    attempt=attempt + 1,
                    delay_seconds=delay,
                )
                await self._sleep(delay)

        raise LLMProviderError("Groq retries exhausted.")


def create_llm_provider(settings: ServiceSettings) -> LLMProvider:
    """Instantiate the configured LLMProvider from ServiceSettings."""
    if settings.llm_provider == "groq":
        api_key = settings.require_groq_api_key().get_secret_value()
        return GroqLLMProvider(
            api_key=api_key,
            model_name=settings.groq_model,
            max_retries=settings.llm_max_retries,
            base_backoff_seconds=settings.llm_base_backoff_seconds,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    raise ConfigurationError(f"Unsupported LLM provider: {settings.llm_provider}")
