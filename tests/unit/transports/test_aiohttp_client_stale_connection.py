# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A pooled connection that the server closes as a request arrives on it.

A server closes a keep-alive connection once it has been idle for its own
timeout (uvicorn: 5 s). A request sent on that connection just as the server
closes it is never read, and the client sees the connection drop before any
response byte. The local server here drops every connection on its second
request, which reproduces that without timing.
"""

import asyncio

import pytest

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.transports.aiohttp_client import AioHttpClient

_RESPONSE = (
    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"
)
_SSE_BODY = b'data: {"id":"1"}\n\n'
_SSE_RESPONSE = (
    b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
    + f"Content-Length: {len(_SSE_BODY)}\r\n\r\n".encode()
    + _SSE_BODY
)


async def _read_request(reader: asyncio.StreamReader) -> None:
    head = await reader.readuntil(b"\r\n\r\n")
    for line in head.split(b"\r\n"):
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            await reader.readexactly(int(value))


class _DropsSecondRequest:
    """Answers the first request on each of the first `answered` connections (all
    when None) and drops a connection when an unanswered request arrives."""

    def __init__(self, answered: int | None, response: bytes) -> None:
        self.answered = answered
        self.response = response
        self.connections = 0

    async def handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self.connections += 1
        try:
            if self.answered is None or self.connections <= self.answered:
                await _read_request(reader)
                writer.write(self.response)
                await writer.drain()
            await reader.read(1)
        finally:
            writer.close()


@pytest.fixture
async def drop_server():
    servers: list[asyncio.Server] = []

    async def start(
        answered: int | None = None, response: bytes = _RESPONSE
    ) -> tuple[_DropsSecondRequest, str]:
        handler = _DropsSecondRequest(answered, response)
        server = await asyncio.start_server(handler.handle, "127.0.0.1", 0)
        servers.append(server)
        port = server.sockets[0].getsockname()[1]
        return handler, f"http://127.0.0.1:{port}/v1/chat/completions"

    yield start
    for server in servers:
        server.close()
        await server.wait_closed()


@pytest.fixture
async def client():
    client = AioHttpClient(timeout=10.0)
    yield client
    await client.close()


async def test_post_request_dropped_pooled_connection_resends_on_new_connection(
    drop_server, client: AioHttpClient
) -> None:
    handler, url = await drop_server()
    starts: list[int] = []

    first = await client.post_request(url, b"{}", {})
    second = await client.post_request(
        url, b"{}", {}, transport_start_callback=starts.append
    )

    assert first.error is None
    assert second.error is None, second.error
    assert second.status == 200
    # Sent on the pooled connection, then once more on a new one.
    assert handler.connections == 2
    # The request was dispatched once, whatever the attempts.
    assert len(starts) == 1
    assert second.start_perf_ns == starts[0]
    # The trace describes the attempt that was answered: a new connection.
    assert second.trace_data.connection_reused_perf_ns is None
    assert second.trace_data.tcp_connect_end_perf_ns is not None


async def test_post_request_dropped_new_connection_not_resent(
    drop_server, client: AioHttpClient
) -> None:
    handler, url = await drop_server(answered=0)

    record = await client.post_request(url, b"{}", {})

    assert record.error is not None
    assert handler.connections == 1


async def test_post_request_two_dropped_pooled_connections_resends_on_new_connection(
    drop_server, client: AioHttpClient
) -> None:
    handler, url = await drop_server()
    # Two pooled connections, both answered once.
    await asyncio.gather(
        client.post_request(url, b"{}", {}), client.post_request(url, b"{}", {})
    )
    assert handler.connections == 2

    record = await client.post_request(url, b"{}", {})

    # The resend skips the other dropped pooled connection.
    assert record.error is None, record.error
    assert handler.connections == 3


async def test_post_request_resend_dropped_again_not_resent_twice(
    drop_server, client: AioHttpClient
) -> None:
    handler, url = await drop_server(answered=1)
    await client.post_request(url, b"{}", {})

    record = await client.post_request(url, b"{}", {})

    assert record.error is not None
    assert handler.connections == 2


async def test_post_request_cancellation_managed_dropped_pooled_connection_not_resent(
    drop_server, client: AioHttpClient
) -> None:
    handler, url = await drop_server()
    await client.post_request(url, b"{}", {})

    record = await client.post_request(url, b"{}", {}, cancel_after_ns=NANOS_PER_SECOND)

    # Its cancellation timer may already run, so it fails as before.
    assert record.error is not None
    assert record.error.type == "ServerDisconnectedError"
    assert record.cancellation_perf_ns is None
    assert handler.connections == 1


async def test_post_request_resend_first_token_ttft_counts_from_first_attempt(
    drop_server, client: AioHttpClient
) -> None:
    handler, url = await drop_server(response=_SSE_RESPONSE)
    await client.post_request(url, b"{}", {})
    starts: list[int] = []
    ttfts: list[int] = []

    async def on_first_token(ttft_ns: int, message: object) -> bool:
        ttfts.append(ttft_ns)
        return True

    record = await client.post_request(
        url,
        b"{}",
        {},
        first_token_callback=on_first_token,
        transport_start_callback=starts.append,
    )

    assert record.error is None, record.error
    assert handler.connections == 2
    assert record.start_perf_ns == starts[0]
    assert ttfts == [record.responses[0].perf_ns - record.start_perf_ns]
