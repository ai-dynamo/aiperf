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

from aiperf.transports.aiohttp_client import AioHttpClient

_RESPONSE = (
    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"
)


async def _read_request(reader: asyncio.StreamReader) -> None:
    head = await reader.readuntil(b"\r\n\r\n")
    for line in head.split(b"\r\n"):
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            await reader.readexactly(int(value))


class _DropsSecondRequest:
    """Answers the first request on each connection and drops the connection
    when the next request arrives, unanswered. With answer_first=False it drops
    the first request too."""

    def __init__(self, answer_first: bool = True) -> None:
        self.answer_first = answer_first
        self.connections = 0

    async def handle(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ) -> None:
        self.connections += 1
        try:
            if self.answer_first:
                await _read_request(reader)
                writer.write(_RESPONSE)
                await writer.drain()
            await reader.read(1)
        finally:
            writer.close()


@pytest.fixture
async def drop_server():
    servers: list[asyncio.Server] = []

    async def start(answer_first: bool = True) -> tuple[_DropsSecondRequest, str]:
        handler = _DropsSecondRequest(answer_first)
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
    handler, url = await drop_server(answer_first=False)

    record = await client.post_request(url, b"{}", {})

    assert record.error is not None
    assert handler.connections == 1


async def test_post_request_resend_dropped_again_not_resent_twice(
    drop_server, client: AioHttpClient
) -> None:
    handler, url = await drop_server()
    # Two pooled connections, both answered once.
    await asyncio.gather(
        client.post_request(url, b"{}", {}), client.post_request(url, b"{}", {})
    )
    assert handler.connections == 2

    # The retry takes the other dropped pooled connection, and the request fails.
    record = await client.post_request(url, b"{}", {})

    assert record.error is not None
    assert handler.connections == 2
