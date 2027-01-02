# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping
from datetime import datetime
from typing import Any, ClassVar

from pydantic import ConfigDict, Field, NonNegativeInt, field_validator

from aiperf.common.constants import UNKNOWN_GPU_TELEMETRY_PLATFORM
from aiperf.common.models.base_models import AIPerfBaseModel
from aiperf.common.models.error_models import ErrorDetails
from aiperf.common.models.export_models import JsonMetricResult
from tests.harness.branch_stats import BranchStats


def _artifact_config_mapping(value: object) -> dict[str, Any]:
    """Normalize a resolved config object to its artifact representation."""
    if isinstance(value, Mapping):
        return dict(value)
    model_dump = getattr(value, "model_dump", None)
    if callable(model_dump):
        dumped = model_dump(mode="python")
        if isinstance(dumped, Mapping):
            return dict(dumped)
    raise TypeError("input_config must be a mapping or model_dump-capable object")


# =============================================================================
# Telemetry Export Data
# =============================================================================


class TelemetrySummary(AIPerfBaseModel):
    """Summary information for telemetry collection."""

    endpoints_configured: list[str] | None = None
    endpoints_successful: list[str] | None = None
    start_time: datetime
    end_time: datetime


class GpuSummary(AIPerfBaseModel):
    """Summary of GPU telemetry data."""

    gpu_index: int
    gpu_name: str
    gpu_uuid: str
    platform: str = Field(
        default=UNKNOWN_GPU_TELEMETRY_PLATFORM,
        description="GPU telemetry platform namespace, e.g. 'nvidia', 'amd', or 'unknown'",
    )
    hostname: str | None = None
    namespace: str | None = None
    pod_name: str | None = None
    metrics: dict[str, JsonMetricResult]  # metric_key -> {stat_key -> value}


class EndpointData(AIPerfBaseModel):
    """Data for a single endpoint."""

    gpus: dict[str, GpuSummary]


class TelemetryExportData(AIPerfBaseModel):
    """Telemetry data structure for JSON export."""

    summary: TelemetrySummary
    endpoints: dict[str, EndpointData]
    error_summary: list[ErrorDetailsCount] | None = Field(
        default=None,
        description="A list of the unique error details and their counts",
    )


# =============================================================================
# Run Metadata
# =============================================================================


class RunInfo(AIPerfBaseModel):
    """Per-run reproducibility metadata.

    Captures the variation/trial coordinates and the actual seed the run used,
    so a downstream reader of ``profile_export_aiperf.json`` alone can locate
    the run's place in a sweep and reproduce its workload deterministically
    without needing the internal ``run_config.json`` handoff file.
    """

    benchmark_id: str | None = Field(
        default=None,
        description=(
            "Unique identifier for this benchmark run. Duplicates the top-level "
            "`benchmark_id` for readers that consume `run_info` as a "
            "self-contained reproducibility block."
        ),
    )
    sweep_id: str | None = Field(
        default=None,
        description=(
            "UUID of the outer sweep this run belongs to. Stable across every variation and "
            "trial of one plan; lets readers join all per-run JSON exports "
            "from the same sweep without consulting the parent multi-run "
            "artifact directory. None for runs constructed outside the "
            "multi-run orchestrator."
        ),
    )
    random_seed: int | None = Field(
        default=None,
        ge=0,
        description=("Resolved per-run random seed. None when no seed was selected."),
    )
    trial: int | None = Field(
        default=None,
        ge=0,
        description="Zero-based trial index within this variation.",
    )
    run_label: str | None = Field(
        default=None,
        description=("Human-readable run label (e.g. `concurrency_10`, `run_0001`)."),
    )
    variation_label: str | None = Field(
        default=None,
        description="Sweep variation label, or `base` for non-sweep runs.",
    )
    variation_index: int | None = Field(
        default=None,
        ge=0,
        description="Sweep variation index (0 for non-sweep / first cell).",
    )
    variation_values: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Sweep parameter point as `{path: value}`. Empty dict for "
            "non-sweep runs; populated for grid/zip/scenario/adaptive cells."
        ),
    )
    cli_command: str | None = Field(
        default=None,
        description=(
            "Redacted CLI command that launched this run, captured from sys.argv. None when "
            "the run was constructed without a CLI context."
        ),
    )


# =============================================================================
# Main JSON Export Data
# =============================================================================


class JsonExportData(AIPerfBaseModel):
    """Summary data to be exported to a JSON file.

    NOTE:
    This model has been designed to mimic the structure of the GenAI-Perf JSON output
    as closely as possible. Be careful when modifying this model to not break the
    compatibility with the GenAI-Perf JSON output.
    """

    # NOTE: The extra="allow" setting is needed to allow additional metrics not defined in this class
    #       to be added to the export data. It is also already set in the AIPerfBaseModel,
    #       but we are setting it here to guard against base model changes.
    model_config = ConfigDict(extra="allow")

    # Increment on breaking changes to the export structure
    SCHEMA_VERSION: ClassVar[str] = "1.7"

    schema_version: str | None = Field(
        default=None,
        description="Schema version for this export format (for backward compatibility)",
    )
    aiperf_version: str | None = Field(
        default=None,
        description="AIPerf version that generated this export (for backward compatibility)",
    )
    benchmark_id: str | None = Field(
        default=None,
        description="Unique identifier for this benchmark run (for backward compatibility)",
    )
    request_throughput: JsonMetricResult | None = None
    request_latency: JsonMetricResult | None = None
    request_count: JsonMetricResult | None = None
    time_to_first_token: JsonMetricResult | None = None
    time_to_second_token: JsonMetricResult | None = None
    inter_token_latency: JsonMetricResult | None = None
    output_token_throughput: JsonMetricResult | None = None
    output_token_throughput_per_user: JsonMetricResult | None = None
    full_decode_duration: JsonMetricResult | None = Field(
        default=None,
        description="Client-observed duration from first parsed content through full request completion.",
    )
    full_response_inter_token_latency: JsonMetricResult | None = Field(
        default=None,
        description="Average token interval from first parsed content through full request completion.",
    )
    full_response_output_token_throughput_per_user: JsonMetricResult | None = Field(
        default=None,
        description="Per-request output token rate over the full decode duration.",
    )
    output_sequence_length: JsonMetricResult | None = None
    input_sequence_length: JsonMetricResult | None = None
    goodput: JsonMetricResult | None = None
    good_request_count: JsonMetricResult | None = None
    output_token_count: JsonMetricResult | None = None
    reasoning_token_count: JsonMetricResult | None = None
    min_request_timestamp: JsonMetricResult | None = None
    max_response_timestamp: JsonMetricResult | None = None
    inter_chunk_latency: JsonMetricResult | None = None
    total_output_tokens: JsonMetricResult | None = None
    total_reasoning_tokens: JsonMetricResult | None = None
    benchmark_duration: JsonMetricResult | None = None
    total_isl: JsonMetricResult | None = None
    total_osl: JsonMetricResult | None = None
    error_request_count: JsonMetricResult | None = None
    error_isl: JsonMetricResult | None = None
    total_error_isl: JsonMetricResult | None = None
    telemetry_data: TelemetryExportData | None = None
    input_config: dict[str, Any] | None = None
    run_info: RunInfo | None = None
    was_cancelled: bool | None = None
    runtime_submission_invalid_reasons: list[str] = Field(
        default_factory=list,
        description="Runtime reason tags that invalidate this run's scenario "
        "submission (e.g. context-overflow rate exceeded), sourced from "
        "ProfileResults.runtime_submission_invalid_reasons. Surfaced at the "
        "top level (distinct from ``metadata.submission_invalid_reasons``, "
        "which already merges these in) so multi-run aggregation can read "
        "them back out of each run's export file without re-deriving the "
        "merged verdict.",
    )
    is_complete: bool | None = Field(
        default=None,
        description=(
            "False when the run degraded before finishing (for example the "
            "record-stall watchdog fired), so tooling can reject the artifact "
            "instead of comparing it against complete runs."
        ),
    )
    incomplete_reason: str | None = Field(
        default=None,
        description="Human-readable cause when is_complete is False, else None.",
    )
    server_metrics_error_summary: list[ErrorDetailsCount] | None = Field(
        default=None,
        description="Server-metrics collection failures, independent of inference "
        "request errors. Present when collection reports errors or its container "
        "restarted; completed inference measurements remain available.",
    )
    error_summary: list[ErrorDetailsCount] | None = None
    start_time: datetime | None = None
    end_time: datetime | None = None
    branch_stats: BranchStats | None = Field(
        default=None,
        description=(
            "DAG branch orchestration counters (children spawned/completed/"
            "errored/truncated, parents suspended/resumed). Present only on "
            "DAG-shaped runs; absent for non-DAG benchmarks."
        ),
    )
    conversations_ended_on_truncation: int | None = Field(
        default=None,
        ge=0,
        description="Conversation sessions ended early because a turn was truncated "
        "by the output-token cap; a conversation replayed to fill --request-count "
        "counts once per replay (end_conversation_on_truncation). Absent when "
        "the option is off.",
    )
    turns_skipped_on_truncation: int | None = Field(
        default=None,
        ge=0,
        description="Turns never sent because their conversation ended early on "
        "a truncated turn, excluding turns the run's stop condition would not "
        "have sent anyway. Absent when end_conversation_on_truncation is off.",
    )
    warmup_metrics: dict[str, JsonMetricResult] | None = Field(
        default=None,
        description="Metrics computed from warmup-phase requests only. Profiling "
        "metrics remain in the top-level metric fields.",
    )
    pooled_spec_decode_acceptance_histogram: (
        dict[NonNegativeInt, NonNegativeInt] | None
    ) = Field(
        default=None,
        description=(
            "Run-level pooled speculative-decoding acceptance histogram: "
            "accepted-draft count j mapped to the total number of verify steps "
            "that accepted exactly j draft tokens, summed across every request. "
            "Its counts sum to total_spec_decode_steps. Present only when spec "
            "decode was active; absent otherwise."
        ),
    )

    @field_validator("input_config", mode="before")
    @classmethod
    def _normalize_input_config(cls, value: object) -> dict[str, Any] | None:
        return None if value is None else _artifact_config_mapping(value)


class ErrorDetailsCount(AIPerfBaseModel):
    """Count of error details."""

    error_details: ErrorDetails
    count: int = Field(
        ...,
        description="The count of the error details.",
    )


JsonExportData.model_rebuild()
TelemetryExportData.model_rebuild()
