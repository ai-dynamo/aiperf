# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import ClassVar

from pydantic import ConfigDict, Field, computed_field

from aiperf.common.models.base_models import AIPerfBaseModel


class TraceDataExport(AIPerfBaseModel):
    """Export model with wall-clock timestamps following k6 and HAR conventions.

    Validate native artifact dictionaries with ``TraceDataExport.model_validate``
    or JSON with ``model_validate_json``. The native producer supplies ``*_ns``
    wall-clock timestamps for correlation with logs, metadata, and cross-system
    analysis; this reader does not convert performance-counter timestamps.

    Timing Diagram
    ```
    request_send_start ──────────────────────────────────────────────────────►
            │                    │                    │                      │
            │◄── sending_ns ────►│◄── waiting_ns ────►│◄── receiving_ns ────►│
            │                    │              │     │                      │
        request start      request_send_end     first body chunk        last body chunk
                            (last chunk sent)   (response_receive_start)
                                                │
                                                ├── response_headers_received_ns
    ```
    ```
    Request Lifecycle ──────────────────────────────────────────────────────────────────────────────►
        │              │              │                │                    │                       │
        │◄dns_lookup_ns►│◄connecting_ns►│◄─ sending_ns ─►│◄──── waiting_ns ──►│◄──── receiving_ns ───►│
        │              │              │                │                 |  │                       │
    dns resolution   TCP+TLS      request send     request_send_end    first body chunk      last body chunk
    (cache miss)    handshake     (last chunk)     (ready for server)  (response starts)     (response complete)
        │              │                                                 │
        └─ dns_cache_hit_ns (skip lookup)                                └── response_headers_received_ns
                        │
                        └─ connection_reused_ns (skip TCP/TLS)
    ```

    k6 vs AIPerf vs HAR: Complete Metrics Equivalence

    Timing Metrics Comparison

    | Phase                | HAR                | k6                       | AIPerf                      |
    |----------------------|--------------------|--------------------------|-----------------------------|
    | Connection Pool Wait | blocked            | http_req_blocked         | http_req_blocked            |
    | DNS Resolution       | dns                | http_req_looking_up      | http_req_dns_lookup         |
    | TCP Handshake        | Part of connect    | http_req_connecting      | Part of http_req_connecting |
    | TLS/SSL Handshake    | ssl (+ in connect) | http_req_tls_handshaking | Part of http_req_connecting |
    | Request Send         | send               | http_req_sending         | http_req_sending            |
    | Server Wait (TTFB)   | wait               | http_req_waiting         | http_req_waiting            |
    | Response Receive     | receive            | http_req_receiving       | http_req_receiving          |
    | Total Duration       | time               | http_req_duration        | http_req_duration           |


    Computed Durations (k6/HAR compatible):
        - sending_ns: Request send time (k6: http_req_sending, HAR: send)
        - waiting_ns: TTFB to first body byte (k6: http_req_waiting, HAR: wait)
        - receiving_ns: Response transfer time (k6: http_req_receiving, HAR: receive)
        - duration_ns: Total request duration (k6: http_req_duration, HAR: time)

    Note: All timestamps are in wall-clock time (time.time_ns()) for cross-system correlation.
    """

    # For auto-routed-model serialization and deserialization
    discriminator_field: ClassVar[str] = "trace_type"

    trace_type: str = Field(
        ...,
        description="The type of the trace. This is typically the name of the library used "
        "and must match the trace_type of the corresponding trace data model.",
    )

    # Enable computed fields in serialization
    model_config = ConfigDict(use_attribute_docstrings=True)

    # Request Send Phase (native artifact wall-clock timestamps)
    request_send_start_ns: int | None = Field(
        default=None,
        description="When the HTTP request started being sent (wall-clock time.time_ns()).",
    )
    request_headers: dict[str, str] | None = Field(
        default=None,
        description="The headers of the request.",
    )
    request_headers_sent_ns: int | None = Field(
        default=None,
        description="When the request headers were sent to the server (wall-clock time.time_ns()).",
    )
    request_chunks: list[tuple[int, int]] = Field(
        default_factory=list,
        description="Request chunks as (timestamp_ns, size_bytes) tuples. "
        "Only populated when --export-http-trace is enabled. "
        "Transport-layer writes, not application messages.",
    )
    request_send_end_ns: int | None = Field(
        default=None,
        description="When the request body finished being sent - last chunk written to socket (wall-clock time.time_ns()).",
    )
    request_chunks_count: int = Field(
        default=0,
        ge=0,
        description="Number of request chunks sent.",
    )
    request_bytes_total: int = Field(
        default=0,
        ge=0,
        description="Total bytes sent in request chunks.",
    )

    # Response Receive Phase (native artifact wall-clock timestamps)
    response_status_code: int | None = Field(
        default=None,
        description="The status code of the response.",
    )
    response_reason: str | None = Field(
        default=None,
        description="The HTTP status reason phrase (e.g., 'OK', 'Not Found').",
    )
    response_receive_start_ns: int | None = Field(
        default=None,
        description="When the response started being received from the server (wall-clock time.time_ns()).",
    )
    response_headers: dict[str, str] | None = Field(
        default=None,
        description="The headers of the response.",
    )
    response_headers_received_ns: int | None = Field(
        default=None,
        description="When the response headers were received from the server (wall-clock time.time_ns()).",
    )
    response_chunks: list[tuple[int, int]] = Field(
        default_factory=list,
        description="Response chunks as (timestamp_ns, size_bytes) tuples. "
        "Only populated when --export-http-trace is enabled. "
        "Transport-layer reads, not application messages.",
    )
    response_chunks_count: int = Field(
        default=0,
        ge=0,
        description="Number of response chunks received.",
    )
    response_bytes_total: int = Field(
        default=0,
        ge=0,
        description="Total bytes received in response chunks.",
    )
    response_receive_end_ns: int | None = Field(
        default=None,
        description="When the response finished being received from the server (wall-clock time.time_ns()).",
    )

    # Error Tracking
    error_timestamp_ns: int | None = Field(
        default=None,
        description="When an exception occurred during the request (wall-clock time.time_ns()).",
    )

    # Computed Durations (k6/HAR compatible)
    @computed_field  # type: ignore[prop-decorator]
    @property
    def sending_ns(self) -> int | None:
        """Request send time (k6: http_req_sending, HAR: send)."""
        if self.request_send_start_ns and self.request_send_end_ns:
            return self.request_send_end_ns - self.request_send_start_ns
        return None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def waiting_ns(self) -> int | None:
        """TTFB (body) / server processing time (k6: http_req_waiting, HAR: wait)."""
        if self.request_send_end_ns and self.response_receive_start_ns:
            return self.response_receive_start_ns - self.request_send_end_ns
        return None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def receiving_ns(self) -> int | None:
        """Response transfer time (k6: http_req_receiving, HAR: receive)."""
        if self.response_chunks_count == 0:
            return None
        if self.response_chunks_count == 1:
            return 0
        if self.response_receive_start_ns and self.response_receive_end_ns:
            return self.response_receive_end_ns - self.response_receive_start_ns
        return None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def duration_ns(self) -> int | None:
        """Total request duration (k6: http_req_duration, HAR: time)."""
        if self.request_send_start_ns and self.response_receive_end_ns:
            return self.response_receive_end_ns - self.request_send_start_ns
        return None
