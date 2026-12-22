from unittest.mock import Mock

import pytest

from generic_rag.components.transform.page_description import PageDescriptionConfig
from generic_rag.dial_client import DialClient
from generic_rag.types import LlmConfig

# LangChain drops an unsupported temperature by itself when the name starts with "gpt-5", so the
# tests use a name with a prefix, for which it sends whatever temperature the client has.
DEPLOYMENT_NAME = "provider.gpt-5.6-terra"


def _request_payload(config: LlmConfig) -> dict:
    client = DialClient(session=Mock(), dial_url="http://localhost:8080", api_key="test-key")
    return client.get_llm(config)._get_request_payload("a question")  # noqa: SLF001


def test_temperature_is_not_sent_by_default():
    payload = _request_payload(LlmConfig(deployment_name=DEPLOYMENT_NAME))

    assert payload["model"] == DEPLOYMENT_NAME
    assert "temperature" not in payload


def test_page_description_llm_does_not_send_temperature_by_default():
    config = PageDescriptionConfig.model_validate({"llm": {"deployment_name": DEPLOYMENT_NAME}})

    assert "temperature" not in _request_payload(config.llm)


@pytest.mark.parametrize("temperature", [0.0, 0.7, 1.0])
def test_configured_temperature_is_sent(temperature: float):
    """Zero is a valid setting and must not be treated as a missing one."""
    payload = _request_payload(LlmConfig(deployment_name=DEPLOYMENT_NAME, temperature=temperature))

    assert payload["temperature"] == temperature
