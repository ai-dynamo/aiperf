# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Self

import orjson
from pydantic import ConfigDict, Field, SerializeAsAny, model_validator
from pydantic.dataclasses import dataclass as pydantic_dataclass

from aiperf.common.enums import CacheBustTarget, CreditPhase
from aiperf.common.finite import FiniteFloat
from aiperf.common.models.base_models import AIPerfBaseModel
from aiperf.common.models.error_models import ErrorDetails
from aiperf.common.models.record_models import MetricRecordMetadata
from aiperf.common.types import PhaseKind
from aiperf.common.utils import load_json_str

_SSE_DATA_FIELD_NAME = "data"


@dataclass(slots=True)
class SSEField:
    """Lightweight field in an SSE message.

    Using dataclass(slots=True) instead of Pydantic for memory efficiency during
    high-throughput streaming. Each SSE message can have multiple fields, and with
    thousands of concurrent requests each generating hundreds of chunks, Pydantic overhead
    was the #1 memory allocator.
    """

    name: str
    """The name of the field. e.g. 'data', 'event', 'id', 'retry', 'comment'."""

    value: str | None = None
    """The value of the field."""


@dataclass(slots=True)
class TextResponse:
    """Raw text response from an inference client including an optional content type."""

    # Reject extra fields so Pydantic's union discrimination (e.g. in
    # RequestRecord.responses) doesn't match the wrong dataclass type.
    __pydantic_config__ = ConfigDict(extra="forbid")

    perf_ns: int
    """The performance timestamp of the response in nanoseconds (perf_counter_ns)."""

    text: str
    """The raw text body of the response."""

    content_type: str | None = None
    """The content type of the response. e.g. 'text/plain', 'application/json'."""

    def get_raw(self) -> Any | None:
        """Get the raw representation of the response."""
        return self.text

    def get_text(self) -> str | None:
        """Get the text representation of the response."""
        return self.text

    def get_json(self) -> dict[str, Any] | None:
        """Get the JSON representation of the response."""
        try:
            if not self.text:
                return None
            return load_json_str(self.text)
        except orjson.JSONDecodeError:
            return None


@pydantic_dataclass(
    slots=True,
    config=ConfigDict(extra="forbid", ser_json_bytes="base64", val_json_bytes="base64"),
)
class BinaryResponse:
    """Raw binary response from an inference client for non-text content types."""

    perf_ns: int
    """The performance timestamp of the response in nanoseconds (perf_counter_ns)."""

    raw_bytes: bytes
    """The original response bytes; JSON encodes them as URL-safe base64."""

    content_type: str | None = None
    """The content type of the response. e.g. 'video/mp4', 'application/octet-stream'."""

    def get_raw(self) -> Any | None:
        """Get the raw representation of the response."""
        return self.raw_bytes

    def get_text(self) -> str | None:
        """Get the text representation of the response."""
        return None

    def get_json(self) -> dict[str, Any] | None:
        """Get the JSON representation of the response."""
        return None


@dataclass(slots=True)
class SSEMessage:
    """Individual SSE message from an SSE stream. Delimited by \\n\\n.

    Uses dataclass(slots=True) instead of Pydantic for ~6x faster construction
    and ~10x smaller memory footprint per instance. Pydantic handles serialization
    and deserialization automatically when this appears inside Pydantic model fields.
    """

    # Reject extra fields so Pydantic's union discrimination (e.g. in
    # RequestRecord.responses) doesn't match the wrong dataclass type.
    __pydantic_config__ = ConfigDict(extra="forbid")

    perf_ns: int
    """The performance timestamp of the message in nanoseconds (perf_counter_ns)."""

    packets: list[SSEField] = field(default_factory=list)
    """The parsed SSE fields (data, event, id, retry, comment) in this message."""

    def extract_data_content(self) -> str:
        """Extract and combine the data contents from the SSE message.

        Per the SSE spec, multiple data fields are combined and delimited by a single newline.

        Returns:
            str: The combined data contents of the SSE message, joined by newlines.
        """
        if len(self.packets) == 1 and self.packets[0].name == _SSE_DATA_FIELD_NAME:
            return self.packets[0].value or ""

        return "\n".join(
            packet.value
            for packet in self.packets
            if packet.name == _SSE_DATA_FIELD_NAME and packet.value
        )

    def get_raw(self) -> Any | None:
        """Get the raw representation of the SSE message."""
        return self.packets

    def get_text(self) -> str | None:
        """Get the text representation of the SSE message."""
        if data_content := self.extract_data_content():
            return data_content
        return None

    def get_json(self) -> dict[str, Any] | None:
        """Get the JSON representation of the response."""
        data_content = None
        try:
            if len(self.packets) == 1 and self.packets[0].name == _SSE_DATA_FIELD_NAME:
                data_content = self.packets[0].value
            else:
                data_content = self.get_text()
            if data_content in ("", None, "[DONE]"):
                return None
            return load_json_str(data_content)
        except orjson.JSONDecodeError:
            return None


class RawRecordInfo(AIPerfBaseModel):
    """The full info of a raw record including the request record for export."""

    metadata: MetricRecordMetadata = Field(
        ...,
        description="The metadata of the record. Should match the metadata in the MetricRecordsMessage.",
    )
    start_perf_ns: int = Field(
        default_factory=time.perf_counter_ns,
        description="The start reference time of the request in nanoseconds used for latency calculations (perf_counter_ns).",
    )
    payload: dict[str, Any] | None = Field(
        default=None,
        description="The raw request payload sent to the server. Exactly one "
        "of ``payload`` or ``payload_bytes`` is populated per record — "
        "``payload_bytes`` is preferred by the JSONL writer (bytes are "
        "spliced as a JSON fragment without a loads+dumps round-trip).",
    )
    payload_bytes: bytes | None = Field(
        default=None,
        exclude=True,
        description="Canonical pre-encoded JSON bytes of the request body, "
        "inherited from ``RequestInfo.payload_bytes``. Spliced directly into "
        "the JSONL line via ``orjson.Fragment`` to avoid the pointless "
        "decode-then-encode round-trip ``payload: dict`` would require.",
    )
    request_headers: dict[str, str] | None = Field(
        default=None,
        description="The headers of the request.",
    )
    status: int | None = Field(
        default=None,
        description="The status code of the response.",
    )
    response_headers: dict[str, str] | None = Field(
        default=None,
        description="The headers of the response.",
    )
    responses: SerializeAsAny[list[SSEMessage | TextResponse | BinaryResponse]] = Field(
        ...,
        description="The raw responses received from the request.",
    )
    error: ErrorDetails | None = Field(
        default=None,
        description="The error details if the request failed.",
    )
    cache_bust_marker: str | None = Field(
        default=None,
        description="Cache-bust marker text injected into the wire payload for "
        "this request, copied from the originating ``Credit``. None when the "
        "cache-bust feature is disabled. Surfaced here so raw-JSONL consumers "
        "can correlate inserted bytes with the originating session without "
        "re-parsing ``payload``.",
    )
    cache_bust_target: CacheBustTarget | None = Field(
        default=None,
        description="Where the marker was injected (``system_prefix``, "
        "``system_suffix``, ``first_turn_prefix``, or ``first_turn_suffix``). "
        "None when cache-bust is disabled.",
    )


class MetricSample(AIPerfBaseModel):
    """Single metric sample from Prometheus exposition format.

    Represents one data point from a Prometheus metric scrape. Format depends
    on metric type:
    - Counter/Gauge: Uses `value` field only
    - Histogram: Uses `buckets`, `sum`, and `count` fields

    Labels provide dimensional data for grouping and filtering (e.g., HTTP method,
    status code, instance ID). Histogram labels exclude the special "le" label
    which is used for bucket boundaries instead.

    Validation ensures mutual exclusivity between value and histogram fields
    to prevent malformed samples.
    """

    labels: dict[str, str] | None = Field(
        default=None,
        description="Metric labels (excluding histogram special labels). None if no labels.",
    )
    value: FiniteFloat | None = Field(
        default=None, description="Simple metric value (counter/gauge)"
    )
    buckets: dict[str, FiniteFloat] | None = Field(
        default=None,
        description='Histogram bucket upper bounds (le="less than or equal") to counts. Keys are strings like "0.01", "0.1", "1.0"',
    )
    sum: FiniteFloat | None = Field(
        default=None,
        description="Sum of all observed values (for histogram only)",
    )
    count: FiniteFloat | None = Field(
        default=None,
        description="Total number of observations (for histogram only)",
    )

    @model_validator(mode="after")
    def _validate_mutual_exclusivity(self) -> Self:
        """Ensure metric sample has valid field combination.

        Validates that:
        1. Exactly one of {value, buckets} is set (not both, not neither)
        2. If value set (counter/gauge), then sum/count must be None
        3. If buckets set (histogram), value must be None

        Raises:
            ValueError: If field combination is invalid

        Returns:
            Self for method chaining
        """
        if self.value is not None and self.buckets is not None:
            raise ValueError("Only one of value or buckets can be set")
        if self.value is None and self.buckets is None:
            raise ValueError("One of value or buckets must be set")
        if self.value is not None and (self.sum is not None or self.count is not None):
            raise ValueError("If value is set, sum and count must not be set")
        return self


class SlimRecord(AIPerfBaseModel):
    """Slim server metrics record containing only time-varying data.

    This record excludes static metadata (metric types, help text)
    to reduce JSONL file size. Includes HTTP trace timing fields for
    precise correlation with client request timestamps.
    """

    endpoint_url: str = Field(
        description="Source Prometheus metrics endpoint URL (e.g., 'http://localhost:8081/metrics')"
    )
    timestamp_ns: int = Field(
        description="Nanosecond wall-clock timestamp representing when server generated metrics"
    )
    endpoint_latency_ns: int = Field(
        description="Nanoseconds for total HTTP round-trip (request start to completion)"
    )
    metrics: dict[str, list[MetricSample]] = Field(
        description="Metrics grouped by family name, mapping directly to metric sample list"
    )
    request_sent_ns: int | None = Field(
        default=None,
        description="Wall-clock timestamp in nanoseconds when HTTP request was initiated",
    )
    first_byte_ns: int | None = Field(
        default=None,
        description="Wall-clock timestamp in nanoseconds when first response byte received from server",
    )
    benchmark_phase: CreditPhase | None = Field(
        default=None,
        description="Benchmark phase active when this scrape was collected. "
        "None for setup/baseline scrapes outside a timing phase.",
    )
    phase_index: int | None = Field(
        default=None, ge=0, description="Absolute index of the concrete phase."
    )
    profiling_index: int | None = Field(
        default=None,
        ge=0,
        description="Index among profiling-kind phases; None for warmup.",
    )
    phase_name: str | None = Field(
        default=None, description="User-facing name of the concrete phase."
    )
    phase_kind: PhaseKind | None = Field(
        default=None, description="Semantic kind of the concrete phase."
    )
