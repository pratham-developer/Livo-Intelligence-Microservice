from types import SimpleNamespace
from typing import Any

import groq
import httpx
import pytest

from livo_intelligence.config import ConfigurationError, ServiceSettings
from livo_intelligence.nlp.llm import (
    GroqLLMProvider,
    LLMProviderError,
    create_llm_provider,
    extract_json_payload,
)


def _http_response(status_code: int, *, headers: dict[str, str] | None = None) -> httpx.Response:
    request = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    return httpx.Response(status_code=status_code, headers=headers or {}, request=request)


def test_create_llm_provider_fails_closed_without_groq_key() -> None:
    missing = ServiceSettings(_env_file=None, groq_api_key=None)
    blank = ServiceSettings(_env_file=None, groq_api_key="   ")

    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        create_llm_provider(missing)
    with pytest.raises(ConfigurationError, match="GROQ_API_KEY"):
        create_llm_provider(blank)


def test_create_llm_provider_uses_configured_qwen_model_and_supports_swapping() -> None:
    settings = ServiceSettings(_env_file=None, groq_api_key="gsk_test")
    provider = create_llm_provider(settings)
    assert provider.model_name == "qwen/qwen3.8-27b"

    custom_settings = ServiceSettings(_env_file=None, llm_provider="custom-mock")

    class CustomProvider:
        model_name = "custom-model"

        async def complete_json(self, *, system_prompt: str, user_prompt: str) -> str:
            return "{}"

    swapped = create_llm_provider(
        custom_settings,
        registry={"custom-mock": lambda _cfg: CustomProvider()},
    )
    assert swapped.model_name == "custom-model"

    with pytest.raises(ConfigurationError, match="Unsupported LLM provider"):
        create_llm_provider(custom_settings)


def test_extract_json_payload_strips_think_blocks_and_markdown_fences() -> None:
    raw = (
        "<think>\nLet me analyze the reviews carefully...\n</think>\n"
        "```json\n"
        '{"topics": [{"name": "Cleanliness"}]}\n'
        "```"
    )

    assert extract_json_payload(raw) == '{"topics": [{"name": "Cleanliness"}]}'


async def test_groq_provider_retries_429_respecting_retry_after_plus_backoff() -> None:
    sleep_delays: list[float] = []
    attempts = 0

    class StubCompletions:
        async def create(self, **kwargs: Any) -> Any:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise groq.RateLimitError(
                    "Rate limit exceeded",
                    response=_http_response(429, headers={"Retry-After": "3.5"}),
                    body=None,
                )
            if attempts == 2:
                raise groq.RateLimitError(
                    "Rate limit exceeded",
                    response=_http_response(429),
                    body=None,
                )
            return SimpleNamespace(
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(content='<think>ok</think>{"ok": true}')
                    )
                ]
            )

    async def fake_sleep(seconds: float) -> None:
        sleep_delays.append(seconds)

    stub_client = SimpleNamespace(chat=SimpleNamespace(completions=StubCompletions()))
    provider = GroqLLMProvider(
        api_key="gsk_test",
        model_name="qwen/qwen3.8-27b",
        max_retries=3,
        base_backoff_seconds=1.0,
        client=stub_client,
        sleep_fn=fake_sleep,
    )

    result = await provider.complete_json(system_prompt="sys", user_prompt="usr")

    assert result == '{"ok": true}'
    assert attempts == 3
    # Attempt 1: Retry-After (3.5) + base backoff (1.0) = 4.5s; attempt 2: 2.0s exponential backoff
    assert sleep_delays == [4.5, 2.0]


async def test_groq_provider_guards_empty_choices_and_think_only_output() -> None:
    class EmptyChoicesCompletions:
        async def create(self, **kwargs: Any) -> Any:
            return SimpleNamespace(choices=[])

    class ThinkOnlyCompletions:
        async def create(self, **kwargs: Any) -> Any:
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="<think>only</think>"))]
            )

    p1 = GroqLLMProvider(
        api_key="gsk_test",
        client=SimpleNamespace(chat=SimpleNamespace(completions=EmptyChoicesCompletions())),
    )
    p2 = GroqLLMProvider(
        api_key="gsk_test",
        client=SimpleNamespace(chat=SimpleNamespace(completions=ThinkOnlyCompletions())),
    )

    with pytest.raises(LLMProviderError, match="no completion choices"):
        await p1.complete_json(system_prompt="sys", user_prompt="usr")
    with pytest.raises(LLMProviderError, match="empty completion"):
        await p2.complete_json(system_prompt="sys", user_prompt="usr")


async def test_groq_provider_does_not_retry_auth_error_and_raises_on_exhaustion() -> None:
    sleep_delays: list[float] = []
    auth_attempts = 0

    class AuthFailCompletions:
        async def create(self, **kwargs: Any) -> Any:
            nonlocal auth_attempts
            auth_attempts += 1
            raise groq.AuthenticationError(
                "Invalid key",
                response=_http_response(401),
                body=None,
            )

    async def fake_sleep(seconds: float) -> None:
        sleep_delays.append(seconds)

    provider = GroqLLMProvider(
        api_key="gsk_bad",
        max_retries=3,
        client=SimpleNamespace(chat=SimpleNamespace(completions=AuthFailCompletions())),
        sleep_fn=fake_sleep,
    )

    with pytest.raises(LLMProviderError, match="authentication"):
        await provider.complete_json(system_prompt="sys", user_prompt="usr")
    assert auth_attempts == 1
    assert sleep_delays == []

    class Always503Completions:
        async def create(self, **kwargs: Any) -> Any:
            raise groq.InternalServerError(
                "Upstream unavailable",
                response=_http_response(503),
                body=None,
            )

    exhausted_provider = GroqLLMProvider(
        api_key="gsk_test",
        max_retries=2,
        base_backoff_seconds=0.5,
        client=SimpleNamespace(chat=SimpleNamespace(completions=Always503Completions())),
        sleep_fn=fake_sleep,
    )

    with pytest.raises(LLMProviderError, match="exhausted"):
        await exhausted_provider.complete_json(system_prompt="sys", user_prompt="usr")
    assert sleep_delays == [0.5, 1.0]


async def test_groq_provider_parses_retry_delay_from_429_message_body() -> None:
    sleep_delays: list[float] = []
    attempts = 0

    class BodyDelayCompletions:
        async def create(self, **kwargs: Any) -> Any:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise groq.RateLimitError(
                    "Rate limit reached on OTPM: Limit 1000. Please try again in 12.5s.",
                    response=_http_response(429),
                    body=None,
                )
            if attempts == 2:
                raise groq.RateLimitError(
                    "Rate limit reached. Please try again in 450ms.",
                    response=_http_response(429),
                    body=None,
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content='{"ok": true}'))]
            )

    async def fake_sleep(seconds: float) -> None:
        sleep_delays.append(seconds)

    provider = GroqLLMProvider(
        api_key="gsk_test",
        max_retries=3,
        base_backoff_seconds=1.0,
        client=SimpleNamespace(chat=SimpleNamespace(completions=BodyDelayCompletions())),
        sleep_fn=fake_sleep,
    )

    result = await provider.complete_json(system_prompt="sys", user_prompt="usr")

    assert result == '{"ok": true}'
    assert sleep_delays == [13.5, 2.45]
