# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A pooled connection that the server has closed.

A server closes a keep-alive connection once it has been idle for its own
timeout (uvicorn: 5 s). aiohttp drops it from the pool when the event loop
processes the close; on a busy loop a request could take it first.
"""

import asyncio
import socketserver
import threading
import time

import pytest

from aiperf.transports.aiohttp_client import AioHttpClient

_RESPONSE = (
    b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 2\r\n\r\n{}"
)


class _AnswersThenCloses(socketserver.StreamRequestHandler):
    """Answers one request, then closes the connection after a short wait, as
    a server does when the connection goes idle. Counts requests per
    connection."""

    def handle(self) -> None:
        requests = self.server.requests
        requests.append(0)
        index = len(requests) - 1
        if not self.rfile.readline():
            return
        length = 0
        while (line := self.rfile.readline()) not in (b"\r\n", b""):
            name, _, value = line.partition(b":")
            if name.strip().lower() == b"content-length":
                length = int(value)
        self.rfile.read(length)
        requests[index] += 1
        self.wfile.write(_RESPONSE)
        self.wfile.flush()
        time.sleep(0.05)


@pytest.fixture
def idle_closing_server():
    """A server on its own thread, so it closes connections while the test
    blocks the client's event loop."""
    server = socketserver.ThreadingTCPServer(("127.0.0.1", 0), _AnswersThenCloses)
    server.daemon_threads = True
    server.requests = []
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server, f"http://127.0.0.1:{server.server_address[1]}/v1/chat/completions"
    server.shutdown()
    server.server_close()


async def _read_request(reader: asyncio.StreamReader) -> None:
    head = await reader.readuntil(b"\r\n\r\n")
    for line in head.split(b"\r\n"):
        name, _, value = line.partition(b":")
        if name.strip().lower() == b"content-length":
            await reader.readexactly(int(value))


@pytest.fixture
async def local_server():
    servers: list[asyncio.Server] = []

    async def start(handle) -> str:
        server = await asyncio.start_server(handle, "127.0.0.1", 0)
        servers.append(server)
        return (
            f"http://127.0.0.1:{server.sockets[0].getsockname()[1]}/v1/chat/completions"
        )

    yield start
    for server in servers:
        server.close()
        await server.wait_closed()


@pytest.fixture
async def client():
    client = AioHttpClient(timeout=10.0)
    yield client
    await client.close()


async def test_post_request_pooled_connection_closed_by_server_uses_new_connection(
    idle_closing_server, client: AioHttpClient
) -> None:
    server, url = idle_closing_server
    first = await client.post_request(url, b"{}", {})
    # Block the event loop past the server's close, as a busy worker's loop
    # does: the close waits in the kernel, and aiohttp still pools the
    # connection.
    time.sleep(0.3)

    second = await client.post_request(url, b"{}", {})

    assert first.error is None
    assert second.error is None, second.error
    assert second.status == 200
    # Nothing was written on the closed connection.
    assert server.requests == [1, 1]
    assert second.trace_data.connection_reused_perf_ns is None
    assert second.trace_data.tcp_connect_end_perf_ns is not None


async def test_post_request_dropped_after_send_is_not_resent(
    local_server, client: AioHttpClient
) -> None:
    connections = 0

    async def answer_once_then_drop(reader, writer) -> None:
        nonlocal connections
        connections += 1
        try:
            await _read_request(reader)
            writer.write(_RESPONSE)
            await writer.drain()
            # The next request arrives and the connection drops unanswered:
            # the server may have started on it, so it is not sent again.
            await reader.read(1)
        finally:
            writer.close()

    url = await local_server(answer_once_then_drop)
    await client.post_request(url, b"{}", {})

    record = await client.post_request(url, b"{}", {})

    assert record.error is not None
    assert connections == 1


async def test_post_request_new_connection_is_not_checked(
    local_server, client: AioHttpClient
) -> None:
    connections = 0

    async def writes_first(reader, writer) -> None:
        nonlocal connections
        connections += 1
        writer.write(b"x")
        await writer.drain()
        await reader.read(1)
        writer.close()

    url = await local_server(writes_first)

    record = await asyncio.wait_for(client.post_request(url, b"{}", {}), 5)

    # Readable from the start, yet used: only a connection taken from the
    # pool is checked.
    assert record.error is not None
    assert connections == 1
