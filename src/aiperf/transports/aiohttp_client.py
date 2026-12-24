# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import contextlib
import errno
import select
import socket
import time
import weakref
from typing import TYPE_CHECKING, Any, ClassVar

import aiohttp
from yarl import URL

from aiperf.common.constants import IS_WINDOWS, NANOS_PER_SECOND
from aiperf.common.environment import Environment
from aiperf.common.exceptions import ResponseBodyIncompleteError, SSEResponseError
from aiperf.common.mixins import AIPerfLoggerMixin
from aiperf.common.models import (
    AioHttpTraceData,
    BinaryResponse,
    ErrorDetails,
    RequestRecord,
    TextResponse,
)
from aiperf.common.monotonic_clock import process_clock
from aiperf.transports.aiohttp_trace import (
    create_aiohttp_trace_config,
    start_request_trace,
)
from aiperf.transports.aws.eventstream import (
    EVENTSTREAM_CONTENT_TYPE,
    AwsEventStreamError,
    AwsEventStreamReader,
)
from aiperf.transports.http_defaults import AioHttpDefaults, SocketDefaults
from aiperf.transports.sse_utils import AsyncSSEStreamReader

if TYPE_CHECKING:
    from aiperf.transports.base_transports import (
        FirstTokenCallback,
        TransportBoundaryCallback,
    )


def _expected_request_body_size(data: Any) -> int | None:
    """Return the byte length of an HTTP request body, or None if unknown.

    The aiohttp trace callback uses this to fire ``on_request_sent`` once
    ``bytes_sent`` reaches the expected total. For multipart bodies (image_edit,
    video_generation) the size is not directly len-able, so we serialize the
    FormData payload once and read its computed size.
    """
    if isinstance(data, bytes):
        return len(data)
    if isinstance(data, aiohttp.FormData):
        # TODO: compute size analytically from `data._fields` to avoid the
        # extra MultipartWriter materialization that session.request() will do.
        try:
            return data().size
        except (ValueError, TypeError, AttributeError):
            return None
    return None


def _record_response_body_eof(
    response: aiohttp.ClientResponse,
    record: RequestRecord,
    callback: "TransportBoundaryCallback | None" = None,
) -> None:
    """Keep the first observed body EOF; optionally notify finite replay.

    Ordinary profiling records EOF without a callback. Finite replay requires
    a complete body before passing its timestamp to completion dependencies;
    an unfinished body raises ResponseBodyIncompleteError when a callback is set.
    Without a callback, an unfinished body is left unread and unstamped.
    """
    if not response.content.at_eof():
        if callback is not None:
            raise ResponseBodyIncompleteError(
                "Successful HTTP response did not reach body EOF"
            )
        return
    if record.response_body_eof_perf_ns is None:
        record.response_body_eof_perf_ns = time.perf_counter_ns()
    if callback is not None:
        callback(record.response_body_eof_perf_ns)


VIDEO_DOWNLOAD_REDIRECT_STATUSES = frozenset({301, 302, 303, 307, 308})


def _is_local_port_exhaustion(e: BaseException) -> bool:
    """Return True if a connect failed because no local port was free."""
    return (
        isinstance(e, aiohttp.ClientConnectorError)
        and e.os_error.errno == errno.EADDRNOTAVAIL
    )


class AioHttpClient(AIPerfLoggerMixin):
    """A high-performance HTTP client for communicating with HTTP based REST APIs using aiohttp.

    This class is optimized for maximum performance and accurate timing measurements,
    making it ideal for benchmarking scenarios.
    """

    _port_exhaustion_logged: ClassVar[bool] = False

    def __init__(
        self,
        timeout: float | None = None,
        tcp_kwargs: dict[str, Any] | None = None,
        collect_trace_chunks: bool = False,
        **kwargs,
    ) -> None:
        """Initialize the AioHttpClient."""
        super().__init__(**kwargs)
        self.tcp_connector = create_tcp_connector(**tcp_kwargs or {})
        self.timeout = aiohttp.ClientTimeout(total=timeout)
        self.collect_trace_chunks = collect_trace_chunks
        # Read by the worker's health report; see WorkerTaskStats.stream_chunks_received.
        self.stream_chunks_received = 0
        self._trace_config = create_aiohttp_trace_config()

    async def close(self) -> None:
        """Close the client."""
        if self.tcp_connector:
            await self.tcp_connector.close()
            self.tcp_connector = None

    async def _request(
        self,
        method: str,
        url: str | URL,
        headers: dict[str, str],
        *,
        data: bytes | aiohttp.FormData | None = None,
        on_request_sent: asyncio.Event | None = None,
        first_token_callback: "FirstTokenCallback | None" = None,
        transport_start_callback: "TransportBoundaryCallback | None" = None,
        transport_eof_callback: "TransportBoundaryCallback | None" = None,
        trace_data: AioHttpTraceData | None = None,
        record: RequestRecord | None = None,
        connector: aiohttp.TCPConnector | None = None,
        connector_owner: bool = False,
        capture_redirects: bool = False,
        trust_env: bool | None = None,
        **kwargs: Any,
    ) -> RequestRecord:
        """Generic request method that handles common logic for all HTTP methods.

        Args:
            method: HTTP method (GET, POST, etc.)
            url: The URL to send the request to
            headers: Request headers
            data: Request payload (for POST, PUT, etc.)
            on_request_sent: Optional event to set when the full request is sent
            first_token_callback: Optional per-message callback; see FirstTokenCallback
            trace_data: Optional trace data to populate (for cancellation scenarios)
            record: Shared record so cancellation during cleanup retains observed EOF.
            connector: Optional TCP connector to use instead of the shared pool.
                If None, uses self.tcp_connector (shared pool).
            connector_owner: If True, the session will close the connector when done.
                Use True for per-request connections that should be closed after use.
            capture_redirects: Capture download redirect headers without reading the body.
                Requires GET and explicit allow_redirects=False.
            trust_env: Override environment proxy and netrc use for this session.
            **kwargs: Additional arguments to pass to the request

        Returns:
            RequestRecord with the response data
        """
        if capture_redirects and (
            method != "GET" or kwargs.get("allow_redirects") is not False
        ):
            raise ValueError("Redirect capture requires GET with allow_redirects=False")
        self.debug(lambda: f"Sending {method} request to {url}")

        # Use provided trace_data or create new one
        if trace_data is None:
            trace_data = record.trace_data if record is not None else AioHttpTraceData()

        if record is None:
            record = RequestRecord(
                start_perf_ns=time.perf_counter_ns(), trace_data=trace_data
            )

        # Start this request's trace state; the client's shared TraceConfig reads it.
        # The trace fires `on_request_sent` once `bytes_sent` reaches this size, so
        # the cancellation timer can start. Without it, multipart bodies wait until
        # the send-timeout safety net and surface as RequestSendTimeout.
        expected_request_body_size = _expected_request_body_size(data)
        collect_chunks = self.collect_trace_chunks
        request_trace = start_request_trace(
            record.trace_data,
            on_request_sent_event=on_request_sent,
            expected_request_body_size=expected_request_body_size,
            collect_chunks=collect_chunks,
        )

        try:
            # Make raw HTTP request with precise timing using aiohttp
            # Create a new session for each request; they share one trace config
            # connector_owner controls whether session closes the connector:
            # - False (default): connector is shared/pooled, don't close it
            # - True: connector is owned by this request, close when done
            async with aiohttp.ClientSession(
                connector=connector or self.tcp_connector,
                timeout=self.timeout,
                headers=headers,
                skip_auto_headers=[
                    *list(headers.keys()),
                    "User-Agent",
                    "Accept-Encoding",
                ],
                connector_owner=connector_owner,
                trace_configs=[self._trace_config],
                trust_env=AioHttpDefaults.TRUST_ENV if trust_env is None else trust_env,
            ) as session:
                # Session setup moved start_perf_ns past record construction; re-derive
                # timestamp_ns from it.
                record.start_perf_ns = time.perf_counter_ns()
                record.timestamp_ns = process_clock().wall_ns_at(record.start_perf_ns)
                if transport_start_callback is not None:
                    transport_start_callback(record.start_perf_ns)

                async with session.request(
                    method,
                    url,
                    data=data,
                    headers=headers,
                    trace_request_ctx=request_trace,
                    **kwargs,
                ) as response:
                    record.status = response.status

                    if (
                        capture_redirects
                        and response.status in VIDEO_DOWNLOAD_REDIRECT_STATUSES
                    ):
                        record._redirect_locations = tuple(
                            response.headers.getall("Location", ())
                        )
                        record.end_perf_ns = time.perf_counter_ns()
                        # An unfinished redirect body must not delay the next hop.
                        response.close()
                        return record

                    # Treat the full 2xx range as success so async job APIs can
                    # return accepted/created responses without being rejected.
                    if response.status < 200 or response.status >= 300:
                        await response.read()
                        _record_response_body_eof(response, record)
                        error_text = await response.text()
                        record.end_perf_ns = time.perf_counter_ns()
                        record.error = ErrorDetails(
                            code=response.status,
                            type=response.reason,
                            message=error_text,
                        )
                        return record

                    record.recv_start_perf_ns = time.perf_counter_ns()

                    is_eventstream = response.content_type == EVENTSTREAM_CONTENT_TYPE
                    if method == "POST" and (
                        response.content_type == "text/event-stream" or is_eventstream
                    ):
                        # Parse SSE stream with optimal performance
                        # Hoist trace accumulators out of the async generator so
                        # the outer finally flushes them synchronously even when
                        # iteration stops early (SSE error, callback error, or
                        # task cancellation) before generator finalization runs.
                        _trace = record.trace_data
                        _chunks_append = (
                            _trace.response_chunks.append if collect_chunks else None
                        )
                        _perf_counter_ns = time.perf_counter_ns
                        chunks_count = 0
                        bytes_total = 0
                        first_chunk_ns: int | None = None
                        last_chunk_ns: int | None = None

                        async def tracked_content_stream():
                            """Wrapper that tracks chunk timing while yielding chunks for SSE parsing."""
                            # iter_any() yields raw bytes immediately as they arrive from the network,
                            # unlike default iteration which buffers until newlines. Critical for
                            # accurate chunk timing measurements.
                            #
                            # Note: We manually track chunks here because iter_any() bypasses aiohttp's
                            # trace callback system. We also set response_receive_start/end_perf_ns
                            # since on_response_chunk_received won't be called.
                            nonlocal \
                                chunks_count, \
                                bytes_total, \
                                first_chunk_ns, \
                                last_chunk_ns
                            async for chunk in response.content.iter_any():
                                chunk_ns = _perf_counter_ns()
                                chunk_len = len(chunk)
                                self.stream_chunks_received += 1
                                chunks_count += 1
                                bytes_total += chunk_len
                                if _chunks_append is not None:
                                    _chunks_append((chunk_ns, chunk_len))
                                if first_chunk_ns is None:
                                    first_chunk_ns = chunk_ns
                                last_chunk_ns = chunk_ns
                                yield chunk

                        # AWS services stream over binary eventstream framing
                        # rather than raw SSE. AwsEventStreamReader mirrors
                        # AsyncSSEStreamReader's interface exactly (__aiter__
                        # yielding a message implementing InferenceServerResponse,
                        # inspect_message_for_error), so the reader class is the
                        # only thing that varies below -- downstream code relies
                        # on that shared protocol, not on SSEMessage specifically.
                        # Selection is by content type alone, never by service,
                        # which is what lets Bedrock reuse this unchanged.
                        reader_cls = (
                            AwsEventStreamReader
                            if is_eventstream
                            else AsyncSSEStreamReader
                        )
                        sse_messages = reader_cls(tracked_content_stream())

                        # Separate code paths for performance: avoid callback checks
                        # when no callback is registered
                        try:
                            if first_token_callback:
                                first_token_acquired = False
                                async for message in sse_messages:
                                    reader_cls.inspect_message_for_error(message)
                                    record.responses.append(message)
                                    # Fire callback until it returns True (meaningful content found)
                                    if not first_token_acquired:
                                        ttft_ns = message.perf_ns - record.start_perf_ns
                                        first_token_acquired = (
                                            await first_token_callback(ttft_ns, message)
                                        )
                            else:
                                # Fast path: no callback, just collect responses
                                async for message in sse_messages:
                                    reader_cls.inspect_message_for_error(message)
                                    record.responses.append(message)
                        finally:
                            if chunks_count:
                                _trace.response_chunks_count += chunks_count
                                _trace.response_bytes_total += bytes_total
                                _trace.response_receive_start_perf_ns = first_chunk_ns
                                _trace.response_receive_end_perf_ns = last_chunk_ns
                            # Parsing can fail after HTTP EOF; replay still requires success.
                            _record_response_body_eof(response, record)
                        # Only finite replay needs EOF validation for completion dependencies.
                        # Ordinary profiling captures EOF in the finally block above.
                        if transport_eof_callback is not None:
                            _record_response_body_eof(
                                response, record, transport_eof_callback
                            )
                        record.end_perf_ns = time.perf_counter_ns()
                    else:
                        # Non-SSE response (e.g., JSON or binary)
                        response_start_ns = time.perf_counter_ns()

                        # Check if content type is binary (video, image, audio, octet-stream)
                        content_type = response.content_type or ""
                        is_binary = (
                            content_type.startswith("video/")
                            or content_type.startswith("image/")
                            or content_type.startswith("audio/")
                            or content_type == "application/octet-stream"
                        )

                        if is_binary:
                            raw_bytes = await response.read()
                            _record_response_body_eof(
                                response, record, transport_eof_callback
                            )
                            record.end_perf_ns = time.perf_counter_ns()
                            record.responses.append(
                                BinaryResponse(
                                    perf_ns=record.end_perf_ns,
                                    content_type=content_type,
                                    raw_bytes=raw_bytes,
                                )
                            )
                        else:
                            await response.read()
                            _record_response_body_eof(
                                response, record, transport_eof_callback
                            )
                            raw_response = await response.text()
                            record.end_perf_ns = time.perf_counter_ns()
                            record.responses.append(
                                TextResponse(
                                    perf_ns=record.end_perf_ns,
                                    content_type=content_type,
                                    text=raw_response,
                                )
                            )

                        if record.trace_data.response_receive_start_perf_ns is None:
                            record.trace_data.response_receive_start_perf_ns = (
                                response_start_ns
                            )
                        # Note: response.text()/read() should trigger aiohttp trace callbacks,
                        # but we set response_receive_end_perf_ns explicitly for consistency
                        record.trace_data.response_receive_end_perf_ns = (
                            record.end_perf_ns
                        )

                    self.debug(
                        lambda: (
                            f"{method} request to {url} completed in {(record.end_perf_ns - record.start_perf_ns) / NANOS_PER_SECOND} seconds"
                        )
                    )
        except (
            ResponseBodyIncompleteError,
            SSEResponseError,
            AwsEventStreamError,
        ) as e:
            record.end_perf_ns = time.perf_counter_ns()
            self.error(f"Error in HTTP response: {e!r}")
            record.error = ErrorDetails.from_exception(e)
            if isinstance(e, AwsEventStreamError) and e.exception_type:
                # Preserve AWS's own label (ModelStreamError,
                # InternalStreamFailure, ...) so the error table groups
                # distinct server-side failures separately.
                record.error.type = e.exception_type
        except asyncio.CancelledError:
            # Task was cancelled externally (e.g., credit cancellation from router)
            # Record the cancellation and re-raise to allow proper cleanup
            record.end_perf_ns = time.perf_counter_ns()
            record.cancellation_perf_ns = record.end_perf_ns
            record.error = ErrorDetails(
                type="RequestCancellationError",
                message="Request cancelled by external signal",
                code=499,  # Client Closed Request
            )
            self.debug("Request cancelled by external signal")
            raise
        except Exception as e:
            record.end_perf_ns = time.perf_counter_ns()
            self.error(f"Error in aiohttp request: {e!r}")
            record.error = ErrorDetails.from_exception(e)
            if (
                _is_local_port_exhaustion(e)
                and not AioHttpClient._port_exhaustion_logged
            ):
                AioHttpClient._port_exhaustion_logged = True
                self.warning(
                    f"Connect to {e.host}:{e.port} failed with EADDRNOTAVAIL: likely "
                    "out of local ports (net.ipv4.ip_local_port_range). Lower the "
                    "concurrency, add --url addresses, or widen the port range."
                )

        return record

    async def post_request(
        self,
        url: str,
        payload: bytes | aiohttp.FormData,
        headers: dict[str, str],
        *,
        cancel_after_ns: int | None = None,
        first_token_callback: "FirstTokenCallback | None" = None,
        transport_start_callback: "TransportBoundaryCallback | None" = None,
        transport_eof_callback: "TransportBoundaryCallback | None" = None,
        connector: aiohttp.TCPConnector | None = None,
        connector_owner: bool = False,
        **kwargs: Any,
    ) -> RequestRecord:
        """Send a POST request to the specified URL.

        Args:
            url: Target URL
            payload: Request body as bytes or FormData for multipart
            headers: Request headers
            cancel_after_ns: If set, cancel the request this many nanoseconds after
                it's fully sent. The request is always sent before cancellation.
            first_token_callback: Optional per-message callback; see FirstTokenCallback
            connector: Optional TCP connector to use instead of the shared pool.
            connector_owner: If True, the session will close the connector when done.
            **kwargs: Additional arguments passed to aiohttp

        Returns:
            RequestRecord with response data, timing, and any errors
        """
        if cancel_after_ns is None:
            return await self._request(
                "POST",
                url,
                headers,
                data=payload,
                first_token_callback=first_token_callback,
                transport_start_callback=transport_start_callback,
                transport_eof_callback=transport_eof_callback,
                connector=connector,
                connector_owner=connector_owner,
                **kwargs,
            )
        return await self._request_with_cancellation(
            url,
            payload,
            headers,
            cancel_after_ns,
            first_token_callback=first_token_callback,
            transport_start_callback=transport_start_callback,
            transport_eof_callback=transport_eof_callback,
            connector=connector,
            connector_owner=connector_owner,
            **kwargs,
        )

    async def _request_with_cancellation(
        self,
        url: str,
        payload: bytes | aiohttp.FormData,
        headers: dict[str, str],
        cancel_after_ns: int,
        *,
        first_token_callback: "FirstTokenCallback | None" = None,
        connector: aiohttp.TCPConnector | None = None,
        connector_owner: bool = False,
        **kwargs: Any,
    ) -> RequestRecord:
        """Send POST request with cancellation after specified delay.

        Wraps _request with cancellation logic. The timer starts when the full
        request (headers + body) is written to the socket.

        When cancelled, the task is cancelled and aiohttp's response context manager
        exit handler will close the connection (not return it to pool) since the
        response was not fully consumed. This is aiohttp's default behavior for
        partial/dirty responses.
        """
        start_perf_ns = time.perf_counter_ns()
        timeout_s = cancel_after_ns / NANOS_PER_SECOND

        # Track when request is sent via trace callback
        request_sent = asyncio.Event()

        # Create trace data outside the task so we can access it after cancellation
        trace_data = AioHttpTraceData()
        record = RequestRecord(start_perf_ns=start_perf_ns, trace_data=trace_data)

        request_task = asyncio.create_task(
            self._request(
                "POST",
                url,
                headers,
                data=payload,
                on_request_sent=request_sent,
                first_token_callback=first_token_callback,
                record=record,
                connector=connector,
                connector_owner=connector_owner,
                **kwargs,
            )
        )

        # Wait for request to be sent, then apply cancellation timeout.
        # Use wait_for with a safety net timeout - the request_task should complete
        # (with error) or set the event on exception, but if something goes wrong
        # we don't want to hang forever.
        send_timeout = (
            self.timeout.total or Environment.HTTP.REQUEST_CANCELLATION_SEND_TIMEOUT
        )
        try:
            await asyncio.wait_for(request_sent.wait(), timeout=send_timeout)
        except TimeoutError:
            # Unknown-length uploads can reach response EOF without setting request_sent.
            request_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await request_task
            end_perf_ns = time.perf_counter_ns()
            return RequestRecord(
                start_perf_ns=start_perf_ns,
                end_perf_ns=end_perf_ns,
                response_body_eof_perf_ns=record.response_body_eof_perf_ns,
                trace_data=trace_data,
                error=ErrorDetails(
                    type="RequestSendTimeout",
                    message="Timed out waiting for request to be sent",
                    code=0,
                ),
            )

        # Check if request already completed (e.g., with connection error)
        if request_task.done():
            return await request_task

        try:
            return await asyncio.wait_for(request_task, timeout=timeout_s)
        except TimeoutError:
            request_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await request_task

            end_perf_ns = time.perf_counter_ns()
            self.debug(f"Request cancelled {timeout_s:.3f}s after being sent")
            return RequestRecord(
                start_perf_ns=start_perf_ns,
                end_perf_ns=end_perf_ns,
                cancellation_perf_ns=end_perf_ns,
                response_body_eof_perf_ns=record.response_body_eof_perf_ns,
                trace_data=trace_data,
                error=ErrorDetails(
                    type="RequestCancellationError",
                    message=f"Request cancelled {timeout_s:.3f}s after being sent",
                    code=499,  # Client Closed Request
                ),
            )

    async def get_request(
        self, url: str | URL, headers: dict[str, str], **kwargs: Any
    ) -> RequestRecord:
        """Send a GET request to the specified URL with the given headers.

        The response will be parsed into a TextResponse object.
        """
        return await self._request("GET", url, headers, **kwargs)


def _idle_socket_has_pending_events(conn: aiohttp.connector.Connection) -> bool:
    """Return True if an idle connection's socket is readable: the server has
    closed it, or sent bytes no request asked for (such as a 408 before
    closing), and the event loop has not processed that yet. Either way the
    connection is not safe to send a request on."""
    transport = conn.transport
    sock = transport.get_extra_info("socket") if transport is not None else None
    if sock is None:
        return False
    if IS_WINDOWS:
        readable, _, _ = select.select([sock], [], [], 0)
        return bool(readable)
    poller = select.poll()
    poller.register(sock, select.POLLIN)
    return bool(poller.poll(0))


class PoolCheckingTCPConnector(aiohttp.TCPConnector):
    """A TCPConnector that does not hand out a pooled connection the server has
    already closed or written to unasked.

    A server closes a keep-alive connection once it has been idle for the
    server's own timeout (uvicorn, vLLM, SGLang and TensorRT-LLM: 5 s). aiohttp
    drops such a connection from its pool when the event loop processes the
    close; on a busy loop a request can take the connection first, and the
    server never reads it. aiohttp resends that only for idempotent methods, so
    a POST failed with ServerDisconnectedError. Checking the socket before
    reuse catches the close while it waits in the kernel, before anything is
    written, as urllib3's is_connection_dropped does. A close that has not
    reached the client when the request goes out is not caught; keeping
    AIPERF_HTTP_KEEPALIVE_TIMEOUT below the server's idle timeout avoids it.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._handed_out: weakref.WeakSet[Any] = weakref.WeakSet()

    async def connect(self, *args: Any, **kwargs: Any) -> aiohttp.connector.Connection:
        while True:
            conn = await super().connect(*args, **kwargs)
            protocol = conn.protocol
            # A new connection is not checked, so a server that writes first
            # cannot make this loop forever.
            if protocol is None or protocol not in self._handed_out:
                if protocol is not None:
                    self._handed_out.add(protocol)
                return conn
            if not _idle_socket_has_pending_events(conn):
                return conn
            conn.close()


def create_tcp_connector(**kwargs) -> aiohttp.TCPConnector:
    """Create a new connector with the given configuration."""

    def socket_factory(addr_info):
        """Custom socket factory optimized for SSE streaming performance."""
        family, sock_type, proto, _, _ = addr_info
        sock = socket.socket(family=family, type=sock_type, proto=proto)
        SocketDefaults.apply_to_socket(sock)
        return sock

    default_kwargs: dict[str, Any] = AioHttpDefaults.get_default_kwargs()
    default_kwargs["socket_factory"] = socket_factory
    default_kwargs.update(kwargs)

    return PoolCheckingTCPConnector(
        **default_kwargs,
    )
