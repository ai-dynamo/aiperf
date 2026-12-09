# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A pooled connection that the server closes once it has been idle for the
server's keep-alive timeout."""

import time

import orjson
import pytest

from aiperf.transports.aiohttp_client import AioHttpClient


@pytest.mark.integration
@pytest.mark.asyncio
async def test_post_on_connection_closed_by_server_idle_timeout_succeeds(
    mock_server_factory,
) -> None:
    body = orjson.dumps(
        {
            "model": "mock-model",
            "messages": [{"role": "user", "content": "hello"}],
            "max_tokens": 4,
        }
    )
    headers = {"Content-Type": "application/json"}
    async with mock_server_factory(
        fast=True, workers=1, timeout_keep_alive=1
    ) as server:
        url = f"{server.url}/v1/chat/completions"
        # A client pool that outlives the server's idle timeout.
        client = AioHttpClient(timeout=30.0, tcp_kwargs={"keepalive_timeout": 300})
        try:
            first = await client.post_request(url, body, headers)
            # Block the event loop past the server's idle timeout, as a busy
            # worker's loop does: the client has not processed the server's
            # close when it reuses the pooled connection.
            time.sleep(1.5)
            second = await client.post_request(url, body, headers)
        finally:
            await client.close()

    assert first.error is None
    assert second.error is None, second.error
    assert second.status == 200
    # Answered on a new connection: the server closed the pooled one.
    assert second.trace_data.connection_reused_perf_ns is None
    assert second.trace_data.tcp_connect_end_perf_ns is not None
