# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from typing import Protocol, runtime_checkable
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

from aiperf.auth.base_signer import SignedRequest
from aiperf.common.environment import Environment
from aiperf.common.mixins import AIPerfLifecycleMixin
from aiperf.common.models import (
    AwsEventStreamMessage,
    RequestInfo,
    RequestRecord,
    SSEMessage,
)
from aiperf.common.models.model_endpoint_info import ModelEndpointInfo
from aiperf.common.protocols import AIPerfLifecycleProtocol
from aiperf.common.types import RequestInputT
from aiperf.plugin import plugins
from aiperf.plugin.enums import PluginType
from aiperf.plugin.schema.schemas import TransportMetadata

FirstTokenCallback = Callable[
    [int, SSEMessage | AwsEventStreamMessage], Awaitable[bool]
]
"""
Callback invoked for each streamed message until it returns True.

The message type depends on the response framing the transport decoded: an
``SSEMessage`` for ``text/event-stream``, an ``AwsEventStreamMessage`` for AWS
binary eventstream. Callbacks read it through the ``InferenceServerResponse``
protocol, so they do not branch on which one arrived.

Args:
    ttft_ns: elapsed duration from request start to this message
    message: the current streamed message

Returns:
    True to stop observing; False to continue receiving subsequent messages.

The worker uses this to release prefill concurrency once on meaningful content.
Scenario coverage keeps observing afterward to retain the latest content timestamp.
"""

TransportBoundaryCallback = Callable[[int], None]


def _remove_headers_case_insensitive(
    headers: dict[str, str], names: tuple[str, ...]
) -> None:
    """Remove every key in ``headers`` that case-insensitively matches ``names``."""
    lowered = {name.lower() for name in names}
    for key in [k for k in headers if k.lower() in lowered]:
        del headers[key]


def _apply_agentic_source_headers(
    headers: dict[str, str], request_info: RequestInfo
) -> None:
    if (
        not request_info.turns
        or request_info.turns[-1].source_kind != "agentic_mooncake_v2"
    ):
        return
    if (
        request_info.x_correlation_id
        and Environment.HTTP.X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID
    ):
        raise ValueError(
            "Agentic Mooncake v2 requires source session IDs; disable "
            "AIPERF_HTTP_X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID"
        )
    source_headers = request_info.turns[-1].extra_headers or {}
    dynamo_headers = ("x-dynamo-session-id", "x-dynamo-parent-session-id")
    _remove_headers_case_insensitive(headers, dynamo_headers)
    headers.update(
        (key, value)
        for key, value in source_headers.items()
        if key.lower() in dynamo_headers
    )


@runtime_checkable
class TransportProtocol(AIPerfLifecycleProtocol, Protocol):
    """Protocol for a transport that sends requests to an inference server."""

    def __init__(self, **kwargs) -> None: ...

    @classmethod
    def metadata(cls) -> TransportMetadata: ...

    def get_transport_headers(self, request_info: RequestInfo) -> dict[str, str]: ...

    def build_headers(self, request_info: RequestInfo) -> dict[str, str]: ...

    def build_url(self, request_info: RequestInfo) -> str: ...

    def get_url(self, request_info: RequestInfo) -> str: ...

    @property
    def stream_chunks_received(self) -> int: ...

    async def send_request(
        self,
        request_info: RequestInfo,
        payload: RequestInputT,
        *,
        first_token_callback: FirstTokenCallback | None = None,
        transport_start_callback: TransportBoundaryCallback | None = None,
        transport_eof_callback: TransportBoundaryCallback | None = None,
    ) -> RequestRecord: ...


class BaseTransport(AIPerfLifecycleMixin, ABC):
    """Base class for all transport protocol implementations.

    Transports handle the protocol layer (HTTP, gRPC, etc.).
    """

    def __init__(self, model_endpoint: ModelEndpointInfo, **kwargs) -> None:
        super().__init__(**kwargs)
        self.model_endpoint: ModelEndpointInfo = model_endpoint
        from aiperf import __version__

        self.user_agent: str = f"aiperf/{__version__}"
        self.base_headers: dict[str, str] = {
            "User-Agent": self.user_agent,
        }

        auth_type = self.model_endpoint.endpoint.auth_type
        if auth_type:
            SignerClass = plugins.get_class(PluginType.REQUEST_SIGNER, auth_type)
            self.request_signer = SignerClass(model_endpoint=self.model_endpoint)
            self.attach_child_lifecycle(self.request_signer)
        else:
            self.request_signer = None

    @classmethod
    @abstractmethod
    def metadata(cls) -> TransportMetadata:
        """Return transport metadata for discovery and registration.

        Returns:
            Metadata describing transport type and supported URL schemes
        """
        ...

    def get_transport_headers(self, request_info: RequestInfo) -> dict[str, str]:
        """Get protocol-specific headers (e.g., Content-Type, Accept).

        Override in subclasses to add transport-specific headers.

        Args:
            request_info: Request context

        Returns:
            Dictionary of transport-specific HTTP headers
        """
        return {}

    @property
    def stream_chunks_received(self) -> int:
        """Running count of streamed response chunks received by this transport.

        Reported in worker health so the progress-stall watchdog can tell a
        request that is still streaming from one that is stuck. Transports that
        do not stream report 0, which leaves the watchdog on completions alone.
        """
        return 0

    def build_headers(self, request_info: RequestInfo) -> dict[str, str]:
        """Compose final headers from universal, endpoint, and transport sources.

        Merges headers in priority order:
        1. Universal headers (User-Agent, correlation IDs)
        2. Endpoint-specific headers (auth, custom)
        3. Transport-specific headers (Content-Type, Accept)

        Args:
            request_info: Request context with endpoint headers

        Returns:
            Complete header dictionary for request
        """
        headers: dict[str, str] = self.base_headers.copy()

        if request_info.x_request_id:
            headers["X-Request-ID"] = request_info.x_request_id
        if request_info.x_correlation_id:
            correlation_header = (
                request_info.model_endpoint.endpoint.session_header
                or "X-Correlation-ID"
            )
            headers[correlation_header] = request_info.x_correlation_id

        headers.update(request_info.endpoint_headers)
        if request_info.turns and request_info.turns[-1].extra_headers:
            headers.update(request_info.turns[-1].extra_headers)
        headers.update(self.get_transport_headers(request_info))

        _apply_agentic_source_headers(headers, request_info)

        # Apply derived session-affinity headers last so they are authoritative
        # and cannot be silently overwritten by endpoint, extra, or transport
        # headers. Strip caller-supplied variants case-insensitively first, since
        # HTTP header names are case-insensitive and these merge into a plain dict.
        if request_info.x_correlation_id:
            # Additive (distinct from --session-header, which RENAMES the single
            # correlation header above): some routers require X-Session-ID
            # ALONGSIDE the correlation header for session affinity.
            if Environment.HTTP.X_SESSION_ID_FROM_CORRELATION_ID:
                _remove_headers_case_insensitive(headers, ("X-Session-ID",))
                headers["X-Session-ID"] = request_info.x_correlation_id
            if Environment.HTTP.X_SESSION_AFFINITY_FROM_CORRELATION_ID:
                _remove_headers_case_insensitive(headers, ("X-Session-Affinity",))
                headers["X-Session-Affinity"] = request_info.x_correlation_id
            # Additive SGLang Model Gateway routing key: co-locate a session's
            # requests on one worker via the stable correlation ID.
            if Environment.HTTP.X_SMG_ROUTING_KEY_FROM_CORRELATION_ID:
                _remove_headers_case_insensitive(headers, ("X-SMG-Routing-Key",))
                headers["X-SMG-Routing-Key"] = request_info.x_correlation_id

        # Apply derived Dynamo session headers last so they are authoritative
        # and cannot be overwritten by endpoint, extra, or transport headers.
        # Strip any caller-supplied variants case-insensitively first, since HTTP
        # header names are case-insensitive and these are merged into a plain dict.
        if (
            request_info.x_correlation_id
            and Environment.HTTP.X_DYNAMO_SESSION_ID_FROM_CORRELATION_ID
        ):
            _remove_headers_case_insensitive(
                headers, ("X-Dynamo-Session-ID", "X-Dynamo-Parent-Session-ID")
            )
            headers["X-Dynamo-Session-ID"] = request_info.x_correlation_id
            if request_info.parent_correlation_id:
                headers["X-Dynamo-Parent-Session-ID"] = (
                    request_info.parent_correlation_id
                )

        return headers

    def build_url(self, request_info: RequestInfo) -> str:
        """Build complete URL with query parameters from the request context.

        Preserves existing query params from base URL and merges with
        endpoint-specific params (endpoint params take precedence).

        Args:
            request_info: Request context with endpoint params

        Returns:
            Complete URL with merged query parameters
        """
        base_url = self.get_url(request_info)
        parsed = urlparse(base_url)

        # Parse existing query params from URL
        params = parse_qsl(parsed.query, keep_blank_values=True)

        # Merge endpoint params (these override existing params)
        if request_info.endpoint_params:
            params = [
                (key, value)
                for key, value in params
                if key not in request_info.endpoint_params
            ]
            params.extend(request_info.endpoint_params.items())

        # Rebuild URL with merged params
        if params:
            return urlunparse(parsed._replace(query=urlencode(params, doseq=True)))

        return base_url

    async def _sign_if_needed(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        body: bytes | None = None,
    ) -> SignedRequest:
        """Apply request signer if configured. Returns a resolved SignedRequest
        with all fields populated (no Nones for url/body unless body was None).

        Args:
            method: Request method (GET, POST, etc.)
            url: Request URL
            headers: Request headers
            body: Request body

        Returns:
            SignedRequest with resolved url, headers, and body
        """
        if self.request_signer:
            signed = await self.request_signer.sign(method, url, headers, body)
            return SignedRequest(
                url=signed.url if signed.url is not None else url,
                headers=signed.headers,
                body=signed.body if signed.body is not None else body,
            )
        return SignedRequest(url=url, headers=headers, body=body)

    @abstractmethod
    def get_url(self, request_info: RequestInfo) -> str:
        """Build base URL without query parameters.

        Args:
            request_info: Request context with model endpoint info

        Returns:
            Base URL for the request
        """
        ...

    @abstractmethod
    async def send_request(
        self,
        request_info: RequestInfo,
        payload: RequestInputT,
        *,
        first_token_callback: FirstTokenCallback | None = None,
        transport_start_callback: TransportBoundaryCallback | None = None,
        transport_eof_callback: TransportBoundaryCallback | None = None,
    ) -> RequestRecord:
        """Execute request via this transport protocol.

        Args:
            request_info: Request context and metadata
            payload: Request payload (format depends on transport)
            first_token_callback: Optional per-message callback; see FirstTokenCallback
            transport_start_callback: Optional request-invocation timestamp callback.
            transport_eof_callback: Optional successful response-body EOF callback.

        Returns:
            Record containing responses, timing, and any errors
        """
        ...
