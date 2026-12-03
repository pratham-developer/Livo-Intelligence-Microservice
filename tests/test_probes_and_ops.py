import json

import pytest
import structlog

from livo_intelligence.cli import run_process
from livo_intelligence.config import ConfigurationError, ServiceSettings
from livo_intelligence.logging import configure_logging
from livo_intelligence.probes import default_readiness_checks


async def test_default_readiness_probes_return_false_when_dependencies_unreachable() -> None:
    checks = default_readiness_checks(
        mongodb_uri="mongodb://127.0.0.1:59998",
        rabbitmq_url="amqp://guest:guest@127.0.0.1:59999/",
        timeout_seconds=0.2,
    )

    assert set(checks.keys()) == {"mongodb", "rabbitmq"}
    assert await checks["mongodb"]() is False
    assert await checks["rabbitmq"]() is False


def test_configure_logging_emits_valid_json(capsys: pytest.CaptureFixture[str]) -> None:
    configure_logging("INFO", json_logs=True)
    structlog.get_logger("test.logger").info("service.started", port=8000)

    output_lines = [line for line in capsys.readouterr().out.splitlines() if line.strip()]
    assert output_lines
    parsed = json.loads(output_lines[-1])
    assert parsed["event"] == "service.started"
    assert parsed["level"] == "info"
    assert parsed["port"] == 8000
    assert "timestamp" in parsed


def test_cli_run_process_validates_api_key_fail_closed() -> None:
    bad_settings = ServiceSettings(_env_file=None, internal_api_key=None)
    ok_settings = ServiceSettings(_env_file=None, internal_api_key="test-secret")

    with pytest.raises(ConfigurationError, match="INTERNAL_API_KEY"):
        run_process("api", bad_settings, run_api_server=False)

    assert run_process("api", ok_settings, run_api_server=False) == 0
