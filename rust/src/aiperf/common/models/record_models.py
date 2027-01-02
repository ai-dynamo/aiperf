# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, ClassVar

from pydantic import Field, SerializationInfo, SerializeAsAny, model_serializer

from aiperf.common.enums import CreditPhase, MetricConsoleGroup, MetricValueTypeT
from aiperf.common.models.base_models import AIPerfBaseModel
from aiperf.common.models.error_models import ErrorDetails
from aiperf.common.models.export_models import JsonMetricResult
from aiperf.common.models.spec_decode_models import SpecDecodeAcceptanceRecord
from aiperf.common.models.trace_models import TraceDataExport
from aiperf.common.types import MetricTagT, PhaseKind


class MetricResult(JsonMetricResult):
    """The result values of a single metric."""

    tag: MetricTagT = Field(description="The unique identifier of the metric")
    # Keep the serialized unit as a string so native report artifacts round-trip
    # without importing Python execution-time metric definitions.
    header: str = Field(
        description="The user friendly name of the metric (e.g. 'Inter Token Latency')"
    )
    count: int | None = Field(
        default=None,
        description="The total number of records used to calculate the metric",
    )
    current: float | None = Field(
        default=None,
        description="The most recent value of the metric (used for realtime dashboard display only)",
    )
    sum: int | float | None = Field(
        default=None,
        description="The sum of all the metric values across all records",
    )
    console_group: MetricConsoleGroup | None = Field(
        default=None,
        description="Optional console-grouping override for analyzer-injected results "
        "whose tags need an explicit artifact-facing group. "
        "Dropped from every public dump (CSV / JSON exports / REST API); only IPC "
        "passes `context={'include_internal': True}` to keep it across process boundaries.",
    )

    @model_serializer(mode="wrap")
    def _drop_internal_fields(self, handler, info: SerializationInfo) -> dict[str, Any]:
        """Strip internal-only fields (`console_group`) from every dump unless
        the caller opts in with ``context={'include_internal': True}`` -- i.e.
        cross-process IPC. User-facing CSV/JSON/REST exports never set the
        flag, so they always see the public shape."""
        data = handler(self)
        if isinstance(data, dict) and not (
            info.context and info.context.get("include_internal")
        ):
            data.pop("console_group", None)
        return data


class RecordData(AIPerfBaseModel):
    """Base for typed records that travel on the generic ``RecordsMessage`` envelope.

    Subclasses declare a SERIALIZED ``record_type`` discriminator (a ``Literal``
    field, not a ClassVar) so AutoRoutedModel can reconstruct the concrete type
    on the receiving side of the ZMQ boundary. A ClassVar discriminator would not
    serialize, so the receiver would see bare dicts and fail to route them. This
    mirrors the ``BaseTraceData`` / ``trace_type`` discriminated-union pattern.

    ``RecordData.from_json(dict)`` routes to the registered subclass by its
    ``record_type`` value; ``getattr(instance, "record_type")`` returns the field
    value, so the records-manager routing table keys off instances unchanged.
    """

    discriminator_field: ClassVar[str] = "record_type"
    # The base RecordData has no standalone shape (typed fields live on subclasses),
    # so an unregistered record_type must raise rather than silently degrade.
    strict_routing: ClassVar[bool] = True

    record_type: str = Field(
        description="Discriminator: the record_type channel this record routes on.",
    )


class MetricValue(AIPerfBaseModel):
    """The value of a metric converted to display units for export."""

    value: MetricValueTypeT
    unit: str


class MetricRecordMetadata(AIPerfBaseModel):
    """The metadata of a metric record for export."""

    session_num: int = Field(
        ...,
        description="The sequential number of the session in the benchmark. For single-turn datasets, this will be the"
        " request index. For multi-turn datasets, this will be the session index.",
    )
    x_request_id: str | None = Field(
        default=None,
        description="The X-Request-ID header of the request. This is a unique ID for the request.",
    )
    x_correlation_id: str | None = Field(
        default=None,
        description="The X-Correlation-ID header of the request. This is a shared ID for each user session/conversation in multi-turn.",
    )
    conversation_id: str | None = Field(
        default=None,
        description="The ID of the conversation (if applicable). This can be used to lookup the original request data from the inputs.json file.",
    )
    turn_index: int | None = Field(
        default=None,
        description="The index of the turn in the conversation (if applicable). This can be used to lookup the original request data from the inputs.json file.",
    )
    source_trace_id: str | None = Field(
        default=None,
        description=(
            "Original trace/conversation id that produced this reconstructed "
            "request, when provided by the dataset loader."
        ),
    )
    source_outer_idx: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Zero-based index of the original top-level source request within "
            "source_trace_id, when provided by the dataset loader."
        ),
    )
    source_inner_idx: int | None = Field(
        default=None,
        ge=0,
        description=(
            "Zero-based index within the nested source request list identified "
            "by source_outer_idx, when provided by the dataset loader."
        ),
    )
    source_kind: str | None = Field(
        default=None,
        description=(
            "Loader-specific source classification for this request, when "
            "provided by the dataset loader."
        ),
    )
    credit_issued_ns: int | None = Field(
        default=None,
        description="Wall clock timestamp (time.time_ns) when credit was issued by the rate limiter. "
        "Omitted when no credit-issue stamp exists or no representable wall-clock projection exists.",
    )
    credit_issued_monotonic_ns: int | None = Field(
        default=None,
        description="Run-origin-relative timestamp when credit was issued. Native-only; not an epoch timestamp.",
    )
    request_start_ns: int | None = Field(
        default=None,
        description="The wall clock timestamp of the request start time measured as time.time_ns(). "
        "Omitted when the native run has no representable wall-clock projection.",
    )
    request_start_monotonic_ns: int | None = Field(
        default=None,
        description="Run-origin-relative request start timestamp. Native-only; not an epoch timestamp.",
    )
    request_ack_ns: int | None = Field(
        default=None,
        description="Wall clock timestamp when 2xx response headers were observed. "
        "Omitted when no such headers arrived or no representable wall-clock projection exists.",
    )
    first_token_monotonic_ns: int | None = Field(
        default=None,
        description="Run-origin-relative first-token timestamp. Native-only; not an epoch timestamp.",
    )
    request_end_ns: int | None = Field(
        default=None,
        description="The wall clock timestamp of the request end time measured as time.time_ns(). If the request failed, "
        "this will be the time of the error. Omitted when the native run has no representable wall-clock projection.",
    )
    request_end_monotonic_ns: int | None = Field(
        default=None,
        description="Run-origin-relative transport terminal timestamp. Native-only; not an epoch timestamp.",
    )
    worker_id: str = Field(
        ..., description="The ID of the AIPerf worker that processed the request."
    )
    record_processor_id: str = Field(
        ...,
        description="The ID of the AIPerf record processor that processed the record.",
    )
    benchmark_phase: CreditPhase = Field(
        ...,
        description="The benchmark phase of the record, either warmup or profiling.",
    )
    phase_index: int | None = Field(
        default=None, ge=0, description="Absolute index in the ordered phases list."
    )
    profiling_index: int | None = Field(
        default=None,
        ge=0,
        description="Index among profiling-kind phases; None for warmup.",
    )
    phase_name: str | None = Field(
        default=None, description="User-provided unique phase name."
    )
    phase_kind: PhaseKind | None = Field(
        default=None, description="Phase semantic kind: warmup or profiling."
    )
    was_cancelled: bool = Field(
        default=False,
        description="Whether the request was cancelled during execution.",
    )
    cancellation_time_ns: int | None = Field(
        default=None,
        description="Observed cancellation instant, or the settled end of a cancellation with no observed instant. "
        "Omitted for uncancelled requests or when no representable wall-clock projection exists.",
    )
    cancellation_time_monotonic_ns: int | None = Field(
        default=None,
        description="Run-origin-relative cancellation timestamp. Native-only; not an epoch timestamp.",
    )
    context_overflow_skip: bool = Field(
        default=False,
        description="True iff the record was classified as a context-overflow event "
        "AND the active scenario uses AGENTIC_REPLAY timing. Set on the worker side "
        "by ``RecordProcessor`` and consumed by ``RecordsManager``: the record still "
        "increments ``total_records`` (so the records-side counter stays in lockstep "
        "with the credit-side ``final_requests_completed`` and the completion barrier "
        "converges), but it is skipped from the error tracker, the per-record "
        "accumulators (latency/throughput/etc.), and the stream exporters. Net effect: "
        "the overflow event doesn't show up in any user-facing metric, while the run "
        "still terminates cleanly.",
    )
    agent_depth: int = Field(
        default=0,
        description="The DAG agent depth of the session that produced this record. 0 for root sessions, "
        "incremented by 1 for each nested subagent fork. Use to filter records by DAG layer.",
    )
    parent_correlation_id: str | None = Field(
        default=None,
        description="The x_correlation_id of the parent session that spawned this record's session via a "
        "DAG subagent fork. None for root sessions. Use to group sibling branches of the same DAG.",
    )
    root_correlation_id: str | None = Field(
        default=None,
        description="The x_correlation_id of the depth-0 root of this record's session TREE. Stable "
        "across the whole tree (root + every descendant subagent at any depth); equals x_correlation_id "
        "for a root session. Groups every record of one agentic session (root + subagents) under a single "
        "lane and lets analysis reconstruct exactly-N session-tree concurrency.",
    )
    # Planned agent-workload columns (generated_agent). Each is absent from
    # the record when the request carries no agent facts.
    agent_request_class: str | None = Field(
        default=None,
        description="The request class: main, subagent or compaction (the planner's request_class).",
    )
    compaction_operation_id: str | None = Field(
        default=None,
        description="The logical compaction operation this attempt belongs to.",
    )
    compaction_attempt: int | None = Field(
        default=None,
        ge=0,
        description="The physical attempt number within the compaction operation.",
    )
    compaction_expected_effect: str | None = Field(
        default=None,
        description="The compaction attempt's expected effect: no_mutation_aborted, apply_once or duplicate_noop.",
    )
    input_trigger: str | None = Field(
        default=None,
        description="What triggered the request, for example a new user prompt.",
    )
    tool_classes: list[str] | None = Field(
        default=None,
        description="The classes of the planned tool events that precede the request.",
    )
    planned_input_tokens: int | None = Field(
        default=None,
        ge=0,
        description="The planned input token count, beside the server-reported prompt tokens; "
        "the difference is the text-mode token drift.",
    )
    predecessor_failed: bool | None = Field(
        default=None,
        description="Whether any planned dependency of the request failed and released it under the continue failure policy.",
    )
    cancelled_by_plan: bool | None = Field(
        default=None,
        description="Present only on planned-abort rows: True when the planned abort deadline canceled the "
        "request, False when the attempt was expected to abort but did not. A True row is excluded from error "
        "counts and, being errored, from latency and throughput metrics.",
    )


class MetricRecordInfo(AIPerfBaseModel):
    """The full info of a metric record including the metadata, metrics, and error for export."""

    metadata: MetricRecordMetadata = Field(
        ...,
        description="The metadata of the record. Should match the metadata in the MetricRecordsMessage.",
    )
    metrics: dict[str, MetricValue] = Field(
        ...,
        description="A dictionary containing all metric values along with their units.",
    )
    trace_data: SerializeAsAny[TraceDataExport] | None = Field(
        default=None,
        description="Comprehensive trace data captured via a trace config with wall-clock timestamps. "
        "Includes detailed timing for connection establishment, DNS resolution, request/response events, etc. "
        "The type of the trace data is determined by the transport and library used.",
    )
    spec_decode_acceptance: SpecDecodeAcceptanceRecord | None = Field(
        default=None,
        description="Engine-neutral per-request speculative-decoding acceptance "
        "record (histogram, per-step counts, and aggregate tallies) carried into "
        "the records trace at --export-level records. None when spec decode is off "
        "or the request had no verify steps.",
    )
    error: ErrorDetails | None = Field(
        default=None,
        description="The error details if the request failed.",
    )
