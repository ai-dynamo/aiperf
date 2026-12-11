# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``--max-context-tokens``: reject chat requests that do not fit the context window."""

from collections.abc import Iterator

import pytest
from aiperf_mock_server import app as mock_app
from aiperf_mock_server.config import MockServerConfig, set_server_config
from fastapi.testclient import TestClient

LIMIT = 100


@pytest.fixture
def client_with_limit() -> Iterator[TestClient]:
    original_config = mock_app.server_config
    config = MockServerConfig(max_context_tokens=LIMIT, fast=True)
    set_server_config(config)
    mock_app.server_config = config
    try:
        # TimingMiddleware stamps request.state.start_time, which chat needs.
        yield TestClient(mock_app.TimingMiddleware(mock_app.app))
    finally:
        set_server_config(original_config)
        mock_app.server_config = original_config


def _chat(client: TestClient, prompt: str, max_tokens: int):
    return client.post(
        "/v1/chat/completions",
        json={
            "model": "test-model",
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
        },
    )


def test_default_config_has_no_context_limit() -> None:
    assert MockServerConfig().max_context_tokens is None


def test_request_within_limit_succeeds(client_with_limit: TestClient) -> None:
    response = _chat(client_with_limit, "hello there", max_tokens=10)

    assert response.status_code == 200


def test_prompt_plus_max_tokens_over_limit_is_rejected_like_vllm(
    client_with_limit: TestClient,
) -> None:
    # The prompt alone fits; the prompt plus the requested output does not.
    # vLLM validates the sum, so the mock must too.
    response = _chat(client_with_limit, "word " * 60, max_tokens=60)

    assert response.status_code == 400
    body = response.json()
    assert body["object"] == "error"
    assert body["code"] == 400
    assert f"maximum context length is {LIMIT} tokens" in body["message"]
