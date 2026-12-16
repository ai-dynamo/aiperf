# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``--max-context-tokens``: reject chat requests that do not fit the context window."""

from unittest.mock import MagicMock

import httpx
import pytest
from aiperf_mock_server import app as mock_app
from aiperf_mock_server import config as mock_config
from aiperf_mock_server import utils as mock_utils
from aiperf_mock_server.config import MockServerConfig
from aiperf_mock_server.metrics import AIPERF_MOCK_REGISTRY
from fastapi.testclient import TestClient

LIMIT = 100
ENDPOINT = "/v1/chat/completions"


@pytest.fixture
def client_with_limit(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    config = MockServerConfig(max_context_tokens=LIMIT, fast=True)
    # Patch the bound references directly: set_server_config would also export
    # MOCK_SERVER_* env vars that later MockServerConfig() calls would inherit.
    for module in (mock_app, mock_config, mock_utils):
        monkeypatch.setattr(module, "server_config", config)
    # TimingMiddleware stamps request.state.start_time, which chat needs.
    return TestClient(mock_app.TimingMiddleware(mock_app.app))


def _chat(
    client: TestClient, messages: list[dict[str, str]], max_tokens: int | None
) -> httpx.Response:
    body = {"model": "test-model", "messages": messages}
    if max_tokens is not None:
        body["max_tokens"] = max_tokens
    return client.post(ENDPOINT, json=body)


def _user(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": prompt}]


def _count(metric: str, **labels: str) -> float:
    return AIPERF_MOCK_REGISTRY.get_sample_value(metric, labels) or 0.0


def test_default_config_has_no_context_limit() -> None:
    assert MockServerConfig().max_context_tokens is None


def test_request_within_limit_succeeds(client_with_limit: TestClient) -> None:
    response = _chat(client_with_limit, _user("hello there"), max_tokens=10)

    assert response.status_code == 200


def test_prompt_plus_max_tokens_over_limit_is_rejected_like_vllm(
    client_with_limit: TestClient,
) -> None:
    # The prompt alone fits; the prompt plus the requested output does not.
    # vLLM validates the sum, so the mock must too.
    response = _chat(client_with_limit, _user("word " * 60), max_tokens=60)

    assert response.status_code == 400
    body = response.json()
    assert body["object"] == "error"
    assert body["code"] == 400
    assert f"maximum context length is {LIMIT} tokens" in body["message"]


def test_system_and_assistant_messages_count_toward_limit(
    client_with_limit: TestClient,
) -> None:
    messages = [
        {"role": "system", "content": "word " * 60},
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "word " * 60},
        {"role": "user", "content": "hello again"},
    ]

    response = _chat(client_with_limit, messages, max_tokens=10)

    assert response.status_code == 400


def test_rejection_is_recorded_in_request_and_error_metrics(
    client_with_limit: TestClient,
) -> None:
    requests_400 = {"endpoint": ENDPOINT, "method": "POST", "status": "400"}
    errors = {"endpoint": ENDPOINT, "error_type": "ContextLengthExceeded"}
    requests_before = _count("aiperf_mock_requests_total", **requests_400)
    errors_before = _count("aiperf_mock_errors_total", **errors)

    _chat(client_with_limit, _user("word " * 120), max_tokens=10)

    assert _count("aiperf_mock_requests_total", **requests_400) == requests_before + 1
    assert _count("aiperf_mock_errors_total", **errors) == errors_before + 1


def test_omitted_max_tokens_reserves_the_generated_output(
    client_with_limit: TestClient,
) -> None:
    # The prompt fits, but without a cap the mock generates more output than
    # the window has left, so it must reject rather than overrun the limit.
    response = _chat(client_with_limit, _user("word " * 60), max_tokens=None)

    assert response.status_code == 400


def test_omitted_max_tokens_within_limit_stays_under_limit(
    client_with_limit: TestClient,
) -> None:
    response = _chat(client_with_limit, _user("hello there"), max_tokens=None)

    assert response.status_code == 200
    assert response.json()["usage"]["total_tokens"] <= LIMIT


def test_rejected_request_is_still_recorded(
    client_with_limit: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    recorder = MagicMock()
    monkeypatch.setattr(mock_utils, "get_global_recorder", lambda: recorder)

    response = _chat(client_with_limit, _user("word " * 120), max_tokens=10)

    assert response.status_code == 400
    recorder.record_request.assert_called_once()
