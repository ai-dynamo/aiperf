# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import asyncio
import time
import uuid
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import orjson

from aiperf.accuracy.models import AccuracySummary, ProcessAccuracyResult
from aiperf.common.accumulator_protocols import (
    AccumulatorProtocol,
    ExportContext,
    StreamExporterProtocol,
    SummaryContext,
)
from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.common.base_component_service import BaseComponentService
from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.control_structs import (
    Command,
    CommandAck,
    CommandErr,
    CommandOk,
    CommandUnhandled,
)
from aiperf.common.enums import (
    CommAddress,
    CommandType,
    CreditPhase,
    MessageType,
    ProfileCancelReason,
    make_result_producer_capability,
)
from aiperf.common.environment import Environment
from aiperf.common.hooks import background_task, on_command, on_message, on_pull_message
from aiperf.common.messages import (
    AllRecordsReceivedMessage,
    DatasetConfiguredNotification,
    NetworkLatencyRecordMessage,
    ProcessAccuracyResultMessage,
    ProcessAllResultsMessage,
    ProcessRecordsResultMessage,
    ProcessTelemetryResultMessage,
    RealtimeMetricsMessage,
    RealtimeServerMetricsMessage,
    RecordsMessage,
    RecordsProcessingStatsMessage,
    TelemetryRecordsMessage,
    WorkerGroupStatsMessage,
    WorkerHealthMessage,
)
from aiperf.common.messages.inference_messages import MetricRecordsData
from aiperf.common.mixins import PullClientMixin
from aiperf.common.models import (
    BasePhaseStats,
    BranchStats,
    CreditPhaseStats,
    ErrorDetails,
    ErrorDetailsCount,
    MetricResult,
    PhaseProfileResults,
    PhaseRecordsStats,
    ProcessRecordsResult,
    ProcessTelemetryResult,
    ProfileMetricDurationCoverage,
    ProfileResults,
    TimesliceResult,
    WorkerProcessingStats,
)
from aiperf.common.results_markers import CHECKPOINTS_DIR_NAME
from aiperf.common.scenario.registry import get_scenario
from aiperf.common.types import MetricTagT
from aiperf.common.utils import yield_to_event_loop
from aiperf.config.comm import ZMQDualBindConfig
from aiperf.config.dataset.truncation import end_conversation_on_truncation_enabled
from aiperf.credit.messages import (
    CreditPhaseCompleteMessage,
    CreditPhaseProgressMessage,
    CreditPhaseSendingCompleteMessage,
    CreditPhaseStartMessage,
    CreditsCompleteMessage,
)
from aiperf.gpu_telemetry.protocols import GPUTelemetryAccumulatorProtocol
from aiperf.metrics.accumulator_models import AccumulatorMetricsSummary
from aiperf.metrics.cache_reporting_hint import (
    CACHE_REPORTING_HINT,
    usage_without_cache_in_record,
)
from aiperf.network_latency.accumulator import NetworkLatencyAccumulator
from aiperf.plugin import plugins
from aiperf.plugin.enums import (
    AccumulatorType,
    PluginType,
    StreamExporterType,
    UIType,
)
from aiperf.records import records_manager_processing
from aiperf.records.dataset_gate import DatasetConfigCatchUp, await_dataset_configured
from aiperf.records.error_tracker import ErrorTracker
from aiperf.records.records_manager_export import (
    build_checkpoint_snapshot,
    write_json_file_atomic,
)
from aiperf.records.records_manager_processing import (
    LoadedAnalyzer,
    generate_realtime_metrics,
    load_accumulators,
    load_analyzers,
    load_stream_exporters,
)
from aiperf.records.records_tracker import RecordsTracker

if TYPE_CHECKING:
    from aiperf.config.config import BenchmarkConfig
    from aiperf.config.resolution.plan import BenchmarkRun


ERROR_FATAL_DETAIL_KEY = "fatal"
"""``ErrorDetails.details`` key classifying an aggregation-side error.

``True`` means the run produced no trustworthy results and must terminate as a
failure; ``False`` (or absent) means the error is diagnostic only -- report it,
but never suppress an otherwise valid export because of it.
"""

_PROFILE_METRIC_COVERAGE_ERROR = "ProfileMetricCoverageError"
_PROFILE_METRIC_COVERAGE_VALIDATION_ERROR = "ProfileMetricCoverageValidationError"
_PROFILE_METRIC_COVERAGE_REASON = "insufficient_profile_metric_coverage"
_PROFILE_METRIC_COVERAGE_VALIDATION_REASON = "profile_metric_coverage_validation_failed"


def _profile_metric_coverage_reasons(
    fatal_errors: Sequence[ErrorDetails],
) -> list[str]:
    """Translate coverage failures to stable runtime submission reason tags."""
    error_types = {error.type for error in fatal_errors}
    reasons: list[str] = []
    if _PROFILE_METRIC_COVERAGE_ERROR in error_types:
        reasons.append(_PROFILE_METRIC_COVERAGE_REASON)
    if _PROFILE_METRIC_COVERAGE_VALIDATION_ERROR in error_types:
        reasons.append(_PROFILE_METRIC_COVERAGE_VALIDATION_REASON)
    return reasons


def build_failed_request_abort_config(
    profiling_phases: Sequence[Any],
) -> tuple[dict[int, float | None], dict[int, int]]:
    """Map each profiling phase's index to its abort threshold and grace floor.

    ``failed_request_threshold`` and ``concurrency`` are per-phase config fields
    (``config/phases.py``), so a multi-phase run must evaluate each phase against
    its own configuration rather than against the first phase's. Keys are
    ``profiling_index`` values -- the index among profiling-kind phases carried
    on every record's metadata -- not absolute phase indices.
    """
    thresholds: dict[int, float | None] = {}
    grace_floors: dict[int, int] = {}
    for profiling_index, phase in enumerate(profiling_phases):
        thresholds[profiling_index] = phase.failed_request_threshold
        concurrency = phase.concurrency
        grace_floors[profiling_index] = max(
            int(concurrency) if isinstance(concurrency, (int, float)) else 1, 10
        )
    return thresholds, grace_floors


_LATENCY_LINE_LABELS: tuple[tuple[str, str], ...] = (
    ("ttft", "time_to_first_token"),
    # Use the scalar per-record metric (avg gap across the response), not the
    # list-valued ``inter_chunk_latency``. List metrics don't aggregate into
    # displayable percentiles in the realtime path, so the row used to show
    # only dashes mid-run even when the per-record JSONL had real values.
    ("itl", "inter_token_latency"),
    ("e2e", "request_latency"),
)
_INTERACTIVITY_LABEL: tuple[str, str] = (
    "intvty",
    "output_token_throughput_per_user",
)
_SEQ_LENGTH_LABELS: tuple[tuple[str, str], ...] = (
    ("isl", "input_sequence_length"),
    ("osl", "output_sequence_length"),
)
# Each block line is its own log record (carries its own log prefix), so the
# continuation rows sit at a small fixed indent under the header line rather
# than aligning under the old inline "[realtime MM:SS profiling] " text.
_REALTIME_ROW_INDENT = 2
# Percentile names per row group. Latency/interactivity rows report p95 in the
# third column; sequence-length rows report p90 there (the agentic long-tail is
# more interesting at p90 for token counts). Each row keeps its own ``pNN=``
# labels, so the column can hold p95 on one row and p90 on the next.
_LATENCY_PERCENTILES: tuple[str, ...] = ("p50", "p75", "p95", "p99")
_TOKEN_PERCENTILES: tuple[str, ...] = ("p50", "p75", "p90", "p99")
_SERVER_SNAPSHOT_METRIC_DISPLAY: dict[str, tuple[str, str]] = {
    "prefix_cache_hit_rate": ("Prefix Cache Hit Rate", "%"),
    "external_prefix_cache_hit_rate": ("External Prefix Cache Hit Rate", "%"),
    "kv_cache_usage_pct": ("KV Cache Usage", "%"),
    "cpu_kv_cache_usage_pct": ("CPU KV Cache Usage", "%"),
    "num_running": ("Server Running Requests", "req"),
    "num_waiting": ("Server Waiting Requests", "req"),
    "num_preemptions": ("Server Preemptions", "req"),
    "input_token_throughput_srv": ("Server Input Throughput", "tokens/s"),
    "output_token_throughput_srv": ("Server Output Throughput", "tokens/s"),
    "unique_input_tokens_srv": ("Unique Input Tokens", "tokens"),
}


def _format_elapsed(seconds: float) -> str:
    total = int(seconds)
    if total < 3600:
        return f"{total // 60:02d}:{total % 60:02d}"
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}"


def _format_ms(value: float | None) -> str:
    if value is None:
        return "-"
    if value < 1.0:
        return "<1ms"
    return f"{int(round(value)):,}ms"


def _format_int(value: float | None) -> str:
    """Compact int formatter for token-rate percentiles. Returns ``-`` for None."""
    if value is None:
        return "-"
    return f"{int(round(value)):,}"


def _server_snapshot_to_metric_results(
    server_snapshot: dict[str, float],
) -> list[MetricResult]:
    """Convert live server snapshot scalars into realtime MetricResult rows."""
    metrics: list[MetricResult] = []
    for tag, value in server_snapshot.items():
        header, unit = _SERVER_SNAPSHOT_METRIC_DISPLAY.get(
            tag,
            (tag.replace("_", " ").title(), ""),
        )
        metrics.append(
            MetricResult(
                tag=tag,
                header=header,
                unit=unit,
                avg=value,
                current=value,
            )
        )
    return metrics


def _render_realtime_block(
    metric_results: list[MetricResult],
    phase_stats: PhaseRecordsStats,
    prev_snapshot: tuple[int, float] | None,
    server_snapshot: dict[str, float] | None = None,
) -> str:
    """Render a compact realtime stats block for the aiperf logger.

    Format (``[realtime MM:SS profiling]`` header, a summary counter row, then
    one labeled percentile row per metric)::

        [realtime 00:49 profiling]
          rps=14.2 (avg 13.1)  tput_in=1,097,271/s  tput_out=10,441/s  done=641 ok=641 err=0
          ttft    p50=   30ms  p75=   48ms  p95=   106ms  p99=   155ms
          itl     p50=    5ms  p75=    5ms  p95=     5ms  p99=     5ms
          e2e     p50=2,241ms  p75=4,853ms  p95=13,526ms  p99=22,003ms
          intvty  p50=    200  p75=    201  p95=     211  p99=     254  (1/tpot tok/s)
          isl     p50= 67,234  p75= 97,141  p90= 179,564  p99= 384,325  (tokens)
          osl     p50=    443  p75=    967  p90=   2,034  p99=   4,396  (tokens)
          tot     in=53,555,186  out=509,605
          trace   theoretical_prefix_cache_hit=97.5%

    The header sits on its own line and the summary counters drop to the
    first indented row so the line no longer wraps in narrow terminals; each
    line is emitted as a separate log record (see ``_report_realtime_metrics``).
    Every row keeps its own ``pNN=`` labels (so it stays readable even when log
    lines from other services interleave), while the values are right-aligned in
    per-column widths so the digits and ``ms`` suffixes line up into a grid.

    Latency MetricResult percentile values are already in display units
    (milliseconds for time-based metrics, see ``to_display_unit`` and the
    accumulator's ``summarize`` path), so ``_format_ms`` consumes them as-is.
    Returns an empty string when no requests have completed yet so callers
    can suppress the block entirely on the first tick.

    Records-side stats only — ``in_flight_requests`` is a credit-side concept
    that this function doesn't have access to and is therefore omitted from
    the output.
    """
    if phase_stats.total_records == 0:
        return ""

    by_tag: dict[str, MetricResult] = {m.tag: m for m in metric_results}
    elapsed = phase_stats.records_elapsed_time

    rps_avg_mr = by_tag.get("request_throughput")
    rps_avg = getattr(rps_avg_mr, "avg", None)
    rps_avg_str = f"{rps_avg:.1f}" if rps_avg is not None else "-"

    if prev_snapshot is not None:
        prev_completed, prev_elapsed = prev_snapshot
        dt = elapsed - prev_elapsed
        rps_delta = (phase_stats.total_records - prev_completed) / dt if dt > 0 else 0.0
        rps_delta_str = f"{rps_delta:.1f}"
    else:
        rps_delta_str = rps_avg_str

    tput_out_mr = by_tag.get("output_token_throughput")
    tput_out_avg = getattr(tput_out_mr, "avg", None)
    tput_out_str = f"{int(round(tput_out_avg)):,}" if tput_out_avg is not None else "-"

    tput_in_mr = by_tag.get("input_token_throughput")
    tput_in_avg = getattr(tput_in_mr, "avg", None)
    tput_in_str = f"{int(round(tput_in_avg)):,}" if tput_in_avg is not None else "-"

    header = f"[realtime {_format_elapsed(elapsed)} profiling]"

    indent = " " * _REALTIME_ROW_INDENT

    # Build the percentile rows as (label, percentile_names, value_strings,
    # suffix) tuples first, so column widths can be derived from the actual
    # rendered values before any line is formatted. Latency/interactivity rows
    # use ms-formatted values; sequence-length rows use comma-grouped ints.
    #
    # Interactivity = 1 / inter-token-latency per request, percentiled across
    # requests. Characterizes the user-perceived decode speed; tail (low
    # percentile) is the slowest-decoding user, head (high percentile) is the
    # snappiest. Aggregate tput_in/tput_out on line 1 are bandwidth.
    StatRow = tuple[str, tuple[str, ...], list[str], str]
    stat_rows: list[StatRow] = []
    for label, tag in _LATENCY_LINE_LABELS:
        mr = by_tag.get(tag)
        values = [_format_ms(getattr(mr, p, None)) for p in _LATENCY_PERCENTILES]
        stat_rows.append((label, _LATENCY_PERCENTILES, values, ""))
    intvty_label, intvty_tag = _INTERACTIVITY_LABEL
    mr = by_tag.get(intvty_tag)
    stat_rows.append(
        (
            intvty_label,
            _LATENCY_PERCENTILES,
            [_format_int(getattr(mr, p, None)) for p in _LATENCY_PERCENTILES],
            "(1/tpot tok/s)",
        )
    )

    # Sequence-length distribution rows — useful for spotting long-tail
    # agentic prompts mid-run. Reads the same MetricResults the aggregator
    # already publishes; no extra plumbing. A row is omitted entirely when its
    # metric has no data, rather than rendering a row of dashes.
    for label, tag in _SEQ_LENGTH_LABELS:
        mr = by_tag.get(tag)
        values = [_format_int(getattr(mr, p, None)) for p in _TOKEN_PERCENTILES]
        if all(v == "-" for v in values):
            continue
        stat_rows.append((label, _TOKEN_PERCENTILES, values, "(tokens)"))

    label_w = max(len(label) for label, *_ in stat_rows)
    col_w = [max(len(values[i]) for _, _, values, _ in stat_rows) for i in range(4)]

    rows: list[str] = [
        f"{indent}rps={rps_delta_str} (avg {rps_avg_str})  "
        f"tput_in={tput_in_str}/s  "
        f"tput_out={tput_out_str}/s  "
        f"done={phase_stats.total_records:,} "
        f"ok={phase_stats.success_records:,} "
        f"err={phase_stats.error_records:,}"
    ]
    for label, percentiles, values, suffix in stat_rows:
        cells = "  ".join(
            f"{name}={value.rjust(col_w[i])}"
            for i, (name, value) in enumerate(zip(percentiles, values, strict=True))
        )
        line = f"{indent}{label:<{label_w}}  {cells}"
        rows.append(f"{line}  {suffix}" if suffix else line)

    # Cumulative token totals — running counters, useful for spotting
    # whether the ratio of output:input tokens is matching the workload's
    # expected agentic pattern.
    total_isl_mr = by_tag.get("total_isl")
    total_osl_mr = by_tag.get("total_osl")
    total_isl = getattr(total_isl_mr, "avg", None)
    total_osl = getattr(total_osl_mr, "avg", None)
    if total_isl is not None or total_osl is not None:
        in_str = f"{int(round(total_isl)):,}" if total_isl is not None else "-"
        out_str = f"{int(round(total_osl)):,}" if total_osl is not None else "-"
        rows.append(f"{indent}{'tot':<{label_w}}  in={in_str}  out={out_str}")

    theoretical_prefix_mr = by_tag.get("theoretical_prefix_cache_hit")
    theoretical_prefix_hit = getattr(theoretical_prefix_mr, "current", None)
    if theoretical_prefix_hit is None:
        theoretical_prefix_hit = getattr(theoretical_prefix_mr, "avg", None)
    if theoretical_prefix_hit is not None:
        rows.append(
            f"{indent}{'trace':<{label_w}} theoretical_prefix_cache_hit={theoretical_prefix_hit:.1f}%"
        )

    # Server-side row — cumulative cache hit rate, KV usage, and scheduler
    # queue depth from the live ServerMetricsAccumulator snapshot. Sourced
    # from the /metrics scrape, so populates only when server-metrics
    # collection is enabled and the inference server actually serves
    # Prometheus. Each part is rendered only when its backing metric is
    # present, so e.g. cpu_kv / ext_cache_hit show up only on offload=cpu
    # runs.
    if server_snapshot:
        srv_parts: list[str] = []
        if "prefix_cache_hit_rate" in server_snapshot:
            srv_parts.append(
                f"prefix_cache_hit={server_snapshot['prefix_cache_hit_rate']:.1f}%"
            )
        if "unique_input_tokens_srv" in server_snapshot:
            srv_parts.append(
                f"unique_in_srv={int(round(server_snapshot['unique_input_tokens_srv'])):,}"
            )
        if "external_prefix_cache_hit_rate" in server_snapshot:
            srv_parts.append(
                f"ext_cache_hit={server_snapshot['external_prefix_cache_hit_rate']:.1f}%"
            )
        if "kv_cache_usage_pct" in server_snapshot:
            srv_parts.append(f"kv_usage={server_snapshot['kv_cache_usage_pct']:.1f}%")
        if "cpu_kv_cache_usage_pct" in server_snapshot:
            srv_parts.append(
                f"cpu_kv_usage={server_snapshot['cpu_kv_cache_usage_pct']:.1f}%"
            )
        if "num_running" in server_snapshot or "num_waiting" in server_snapshot:
            running = int(server_snapshot.get("num_running", 0))
            waiting = int(server_snapshot.get("num_waiting", 0))
            srv_parts.append(f"queue={running}r/{waiting}w")
        if "input_token_throughput_srv" in server_snapshot:
            srv_parts.append(
                f"tput_in_srv={int(round(server_snapshot['input_token_throughput_srv'])):,}/s"
            )
        if "output_token_throughput_srv" in server_snapshot:
            srv_parts.append(
                f"tput_out_srv={int(round(server_snapshot['output_token_throughput_srv'])):,}/s"
            )
        if srv_parts:
            rows.append(f"{indent}{'srv':<{label_w}} {' '.join(srv_parts)}")

    return "\n".join([header, *rows])


@dataclass
class ErrorTrackingState:
    """State container for tracking errors with counts and thread-safe access.

    Provides common error tracking functionality for all metrics subsystems
    still owned by this manager (GPU telemetry, network latency); server
    metrics moved to the dedicated ServerMetricsManager.
    """

    error_counts: dict[ErrorDetails, int] = field(
        default_factory=lambda: defaultdict(int)
    )


_logger = AIPerfLogger(__name__)


def _pooled_spec_decode_histogram(
    summary_ctx: SummaryContext,
) -> dict[int, int] | None:
    """Pull the pooled acceptance histogram off the metric_records summary.

    The dict rides on ``AccumulatorMetricsSummary`` (not in ``records``) because
    it is a dict aggregate outside the scalar/list metric machinery. Only the
    ``metric_results`` accumulator pools one, so exactly one populated histogram
    is expected; if more than one accumulator populates one the single-source
    assumption has broken, so warn and use the first rather than silently
    picking a dict-ordering winner. None when spec decode was off for the
    exported phase. A module-level function (not a method) so mocked
    RecordsManager instances in unit tests cannot shadow it with an auto-mock.
    """
    populated = [
        summary.pooled_spec_decode_acceptance_histogram
        for summary in summary_ctx.accumulator_outputs.values()
        if isinstance(summary, AccumulatorMetricsSummary)
        and summary.pooled_spec_decode_acceptance_histogram
    ]
    if len(populated) > 1:
        _logger.warning(
            f"Expected one accumulator to pool a spec-decode acceptance "
            f"histogram, found {len(populated)}; using the first. Reconciliation "
            "with total_spec_decode_steps may be unreliable."
        )
    return populated[0] if populated else None


class RecordsManager(PullClientMixin, BaseComponentService):
    """Collects and processes benchmark results from workers.

    The RecordsManager receives metric records from workers and accumulates them
    for final processing. The timing manager is the ground truth for what requests
    completed within the benchmark window - when it signals phase completion with
    a final_completed_count, the RecordsManager waits until it has processed that
    many records before finalizing results.
    """

    def _has_multiple_phase_instances(self, phase: CreditPhase) -> bool:
        """Return whether this run has more than one concrete phase of a kind."""
        try:
            phases = self.run.cfg.phases
        except AttributeError:
            return False
        phase_kind = "warmup" if phase == CreditPhase.WARMUP else "profiling"
        return sum(1 for cfg_phase in phases if cfg_phase.kind == phase_kind) > 1

    def _can_finalize_phase(self, phase: CreditPhase) -> bool:
        """Return whether final result processing can start for a phase kind.

        Profiling results span every profiling phase in the run, so only the
        run-level credits-complete signal proves that no later named phase can
        contribute records. Warmup completion remains phase-local.
        """
        return phase != CreditPhase.PROFILING or self._credits_complete_received

    def _check_all_records_received(self, phase: CreditPhase) -> bool:
        """Check record completion for a phase kind."""
        return self._records_tracker.check_and_set_all_records_received_for_phase(phase)

    def _remember_profiling_credit_stats(self, stats: BasePhaseStats) -> None:
        """Keep the newest profiling credit-phase snapshot for the watchdog.

        ``RecordsTracker.create_aggregate_stats_for_phase`` returns a
        ``PhaseRecordsStats``, which counts *records* and has no
        ``in_flight_requests``/``requests_completed``. Only the credit side
        tracks what was sent versus what came back, so the watchdog reads this
        snapshot instead.

        Keyed by ``phase_index`` rather than held in a single slot: under
        ``seamless`` a later profiling phase starts while the previous one
        drains, and both keep publishing every interval. Sharing one slot let
        the two interleave, and because each carries its own
        ``requests_completed`` the count moved on nearly every tick -- which
        reads as progress and resets the stall clock, so a stuck request in
        either phase was never caught.
        """
        if isinstance(stats, CreditPhaseStats) and stats.phase == CreditPhase.PROFILING:
            self._latest_profiling_credit_stats[stats.phase_index] = stats

    def _stream_activity_since_last_check(self) -> bool:
        """Whether any worker's streamed-chunk count changed since the previous tick.

        A long generation completes nothing for minutes while it streams, so
        completions alone cannot tell it from a request that will never
        return. Compared per worker, not as a sum, so a restarted worker's
        drop cannot cancel out another worker's gain; any change, including
        that drop, means the run is not frozen. A worker that stops reporting
        keeps its last value and so never reads as activity.
        """
        current = self._worker_stream_chunks
        last = self._progress_stall_last_stream_chunks
        if all(count == last.get(worker_id, 0) for worker_id, count in current.items()):
            return False
        self._progress_stall_last_stream_chunks = dict(current)
        return True

    def _longest_stalled_phase(
        self, now: float, *, streaming: bool = False
    ) -> tuple[int | None, CreditPhaseStats, float] | None:
        """The profiling phase stuck longest, or ``None`` if all are moving.

        Each phase is judged on its own counters, and advances its own clock as
        a side effect. A single shared clock cannot work here: under
        ``seamless`` two profiling phases publish concurrently, and either one
        alone failing to complete is enough to hang the run.

        ``streaming`` is process-wide, not attributable to a request or a
        phase, so it resets every phase's clock. A request stuck alongside one
        that is still streaming, in any phase, is therefore caught once that
        streaming stops, not before.
        """
        worst: tuple[int | None, CreditPhaseStats, float] | None = None
        for phase_index, stats in self._latest_profiling_credit_stats.items():
            # A missing entry reads as "never seen", so the first sight of a
            # phase starts its clock rather than judging it.
            progressed = streaming or (
                stats.requests_completed
                != self._progress_stall_last_total.get(phase_index)
            )
            if stats.in_flight_requests <= 0 or progressed:
                # Nothing outstanding, or progress since the last tick. Reset
                # this phase's clock so a quiet stretch does not accumulate
                # toward a later, unrelated stall.
                self._progress_stall_last_total[phase_index] = stats.requests_completed
                self._progress_stall_since[phase_index] = now
                continue
            stalled_for = now - self._progress_stall_since.get(phase_index, now)
            if worst is None or stalled_for > worst[2]:
                worst = (phase_index, stats, stalled_for)
        return worst

    @background_task(
        interval=lambda self: Environment.RECORD.PROGRESS_STALL_CHECK_INTERVAL,
        immediate=False,
    )
    async def _watch_for_progress_stall(self) -> None:
        """Fail a run whose in-flight requests stop completing.

        Distinct from :meth:`_watch_for_record_stall`, which handles aggregation
        falling behind *after* every credit has come back and finalizes with
        partial results. Here no credit ever comes back: a request that is
        dispatched and never completes leaves ``final_requests_completed``
        unset, so the completion barrier is not merely unmet but unevaluable,
        and nothing downstream can re-trigger it.
        ``--request-timeout-seconds`` is not a backstop -- it defaults to six
        hours and never applies to a request that was never dispatched.

        The condition is "requests are in flight and none are completing", not
        "no records arrived". Zero records is normal and expected whenever
        nothing is pending: a low request rate, a fixed-schedule replay sitting
        in a recorded idle gap, a slow dataset build. Only an outstanding
        request that never lands is a stall, and that is what makes the run
        unable to finish on its own.

        That also removes the need to gate on phase completion. A completed
        phase has nothing in flight, and ``_complete_credit_phases`` holds the
        phase *kind*, so gating on it would have disarmed the watchdog for
        every profiling phase after the first in a multi-phase run.
        """
        timeout = Environment.RECORD.PROGRESS_STALL_TIMEOUT
        if timeout <= 0:
            raise asyncio.CancelledError("progress stall watchdog disabled")
        if not self._profiling_started:
            return

        if not self._latest_profiling_credit_stats:
            # No profiling progress has been reported yet; there is nothing to
            # judge, and no clock may start before the first snapshot.
            return

        worst = self._longest_stalled_phase(
            time.monotonic(), streaming=self._stream_activity_since_last_check()
        )
        if worst is None:
            return
        stalled_index, stats, stalled_for = worst
        in_flight = stats.in_flight_requests
        total = stats.requests_completed
        phase_label = "" if stalled_index is None else f" in phase {stalled_index}"

        if stalled_for < timeout:
            # Stay quiet until a full check interval has genuinely elapsed:
            # the tick right after the clock resets would otherwise report
            # "0s with no completion", which reads as alarming and is not.
            if stalled_for >= Environment.RECORD.PROGRESS_STALL_CHECK_INTERVAL:
                self.warning(
                    f"{in_flight:,} request(s) in flight{phase_label} with no "
                    f"completion or streamed response data for {stalled_for:.0f}s "
                    f"({total:,} completed so far). "
                    f"Failing at {timeout:.0f}s "
                    "(AIPERF_RECORD_PROGRESS_STALL_TIMEOUT=0 to wait "
                    "indefinitely)."
                )
            return

        # Raising here would only be logged: @background_task defaults to
        # stop_on_error=False, so the task would retry forever and the run
        # would still hang -- the exact outcome this watchdog exists to end.
        # Cancel rather than publish a terminal result directly: a terminal
        # result fills only the profile domain, and the controller would still
        # wait on server_metrics, which cannot arrive until the profiling phase
        # completes -- which the stuck request is what prevents.
        if self._progress_stall_triggered:
            return
        self._progress_stall_triggered = True
        await self._request_profile_cancel(
            ProfileCancelReason.PROGRESS_STALL,
            f"Benchmark stalled: {in_flight:,} request(s) in flight"
            f"{phase_label} with no completion or streamed response data for "
            f"{stalled_for:.0f}s ({total:,} completed). A "
            f"request was dispatched but never returned, so the phase can "
            f"never report complete. Set "
            f"AIPERF_RECORD_PROGRESS_STALL_TIMEOUT=0 to disable this check.",
        )

    @background_task(
        interval=lambda self: Environment.RECORD.CHECKPOINT_INTERVAL,
        immediate=False,
    )
    async def _write_partial_checkpoint_task(self) -> None:
        """Persist an in-flight progress snapshot for live inspection.

        Kubernetes only: the sidecar and the operator's liveness heuristic are
        the two readers, and neither exists locally. Skipped entirely when the
        interval is 0.
        """
        if Environment.RECORD.CHECKPOINT_INTERVAL <= 0 or not self._is_kubernetes_run():
            # Returning early only skips one iteration, and the background loop
            # sleeps for the interval it is given -- an interval of 0 means the
            # loop would spin tight on asyncio.sleep(0) for the whole run.
            # Neither condition can change after startup, so end the task.
            self.debug("Partial checkpoint task is disabled; stopping it")
            raise asyncio.CancelledError("partial checkpoint task disabled")

        snapshot = build_checkpoint_snapshot(self._records_tracker)
        if snapshot["total_records"] == self._last_checkpoint_records:
            return  # nothing moved; leave the file (and its mtime) alone
        self._last_checkpoint_records = snapshot["total_records"]

        path = (
            Path(self.run.cfg.artifacts.dir)
            / CHECKPOINTS_DIR_NAME
            / "profile_export_partial.json"
        )
        try:
            await asyncio.to_thread(
                write_json_file_atomic, path, orjson.dumps(snapshot)
            )
        except OSError as e:  # noqa: BLE001 - a checkpoint is advisory; never fail the run
            self.warning(f"Failed to write partial checkpoint: {e!r}")
            return
        self.debug(lambda: f"Wrote partial checkpoint to {path}")

    def _is_kubernetes_run(self) -> bool:
        """True when this process runs under the Kubernetes service manager."""
        return str(self.run.cfg.runtime.service_run_type).lower() == "kubernetes"

    def _realtime_metrics_publish_enabled(self) -> bool:
        """True when a live consumer justifies publishing ``RealtimeMetricsMessage``.

        ``--ui dashboard`` always publishes. Otherwise, a headless run still
        needs the stream when something else is serving the web dashboard
        over the same WebSocket: a local API server (``--api-port``) or a
        Kubernetes-managed run. ``AIPERF_UI_REALTIME_METRICS_ENABLED`` is the
        explicit escape hatch for any other case.
        """
        return (
            self.run.cfg.ui_type == UIType.DASHBOARD
            or self.run.cfg.runtime.api_port is not None
            or self._is_kubernetes_run()
            or Environment.UI.REALTIME_METRICS_ENABLED
        )

    @background_task(
        interval=lambda self: Environment.RECORD.COMPLETION_STALL_CHECK_INTERVAL,
        immediate=False,
    )
    async def _watch_for_record_stall(self) -> None:
        """Finalize a stalled run instead of waiting on records that never come.

        The completion barrier needs ``success + error >= final_requests_completed``
        and is driven purely by record arrivals, so a request that completes
        without ever producing a record leaves it permanently short with nothing
        left to re-trigger it. That is not hypothetical: a worker pod that came
        up without a dataset failed 1176 requests whose error records were never
        aggregated, and the run sat at 24/1200 records forever with no timeout.

        The worker-side lockstep guard and the dispatchability gate both exist to
        stop that happening. This is the backstop for the case where something
        breaks lockstep anyway: bound the wait on *no progress* (not elapsed
        time, so slow aggregation is never cut short) and finalize loudly.
        """
        timeout = Environment.RECORD.COMPLETION_STALL_TIMEOUT
        if (
            not self._is_kubernetes_run()
            or timeout <= 0
            or not self._credits_complete_received
        ):
            return
        if CreditPhase.PROFILING in self._all_records_received_phases:
            return

        total = self._records_tracker.total_records_for_phase(CreditPhase.PROFILING)
        now = time.time_ns()
        if total != self._stall_last_total_records:
            self._stall_last_total_records = total
            self._stall_last_progress_ns = now
            return
        if self._stall_last_progress_ns == 0:
            self._stall_last_progress_ns = now
            return

        stalled_sec = (now - self._stall_last_progress_ns) / NANOS_PER_SECOND
        if stalled_sec < timeout:
            return

        stats = self._records_tracker.create_aggregate_stats_for_phase(
            CreditPhase.PROFILING
        )
        expected = stats.final_requests_completed
        self.error(
            f"Record aggregation stalled at {total:,} of {expected:,} records for "
            f"{stalled_sec:.0f}s after all credits completed"
            if expected is not None
            else f"Record aggregation stalled at {total:,} records for {stalled_sec:.0f}s "
            "after all credits completed"
        )
        self.error(
            "Finalizing with the records received so far. Results are INCOMPLETE. "
            "This means requests completed without emitting a record -- check the "
            "worker pods for startup failures (a worker with no dataset fails every "
            "credit it is given)."
        )
        # The log stream is not an artifact: without this the exported results
        # are indistinguishable from a complete run at a fraction of the true
        # throughput. Stamp the degradation onto ProfileResults instead.
        self._incomplete_reason = (
            f"Record aggregation stalled at {total:,} of "
            f"{expected if expected is not None else 'unknown'} records for "
            f"{stalled_sec:.0f}s after all credits completed; finalized with the "
            "records received so far"
        )
        await self._handle_all_records_received_once(CreditPhase.PROFILING)

    def __init__(
        self,
        run: BenchmarkRun,
        service_id: str | None = None,
        **kwargs,
    ) -> None:
        # For dual-bind mode (Kubernetes), also bind to TCP for remote record processors.
        # Controller binds to IPC + TCP; workers connect via TCP.
        additional_bind_address: str | None = None
        comm_config = run.cfg.comm_config
        if (
            isinstance(comm_config, ZMQDualBindConfig)
            and not comm_config.controller_host
        ):
            additional_bind_address = comm_config.records_push_pull_tcp_bind_address

        super().__init__(
            run=run,
            service_id=service_id,
            pull_client_address=CommAddress.RECORDS,
            pull_client_bind=True,
            pull_client_max_concurrency=Environment.ZMQ.PULL_MAX_CONCURRENCY,
            pull_client_additional_bind_address=additional_bind_address,
            **kwargs,
        )

        # Advertise the result domains this manager produces so the controller's
        # ResultJoinCoordinator waits for them on shutdown. Accuracy is a separate
        # domain, joined only when accuracy mode is enabled for this run.
        self.extra_capabilities = (make_result_producer_capability("profile"),)
        if run.cfg.accuracy is not None and run.cfg.accuracy.enabled:
            self.extra_capabilities += (make_result_producer_capability("accuracy"),)

        self._records_tracker = RecordsTracker()
        self._last_checkpoint_records = -1
        self._error_tracker = ErrorTracker()

        # DatasetConfiguredNotification (SUB) and metric records (PULL) arrive on
        # independent channels with no ordering guarantee. Gate record processing on
        # this event so results processors are configured (e.g. accuracy task names)
        # before any record is accumulated.
        self._dataset_configured_event: asyncio.Event = asyncio.Event()
        self._dataset_source_sha256: str | None = None
        self._dataset_source_hf_commit: str | None = None
        self._dataset_config_catch_up = DatasetConfigCatchUp(
            request_client=self.comms.create_request_client(
                address=CommAddress.DATASET_MANAGER_PROXY_FRONTEND,
                bind=False,
            ),
            on_configured=self._on_dataset_configured,
            service_id=self.service_id,
        )

        self._previous_realtime_records: int | None = None
        # Server-metric snapshot from the prior realtime tick. The realtime block
        # must re-render when live server metrics (cache hit rate, KV usage,
        # queue depth) move even while the record count is momentarily static --
        # gating on record count alone froze the server row during lulls.
        self._previous_realtime_server_snapshot: dict[str, float] | None = None
        self._latest_realtime_server_snapshot: dict[str, float] = {}
        # (completed_records, elapsed_seconds) from the prior realtime tick, used
        # to render the instantaneous (delta) RPS in the realtime stats block.
        self._prev_realtime_snapshot: tuple[int, float] | None = None
        self._prev_realtime_phase_index: int | None = None

        # Aggregate of all profiling-phase BranchStats received so far. None
        # for non-DAG runs. The top-level profile summary spans every concrete
        # profiling phase, so its branch counters do too.
        self._latest_branch_stats: BranchStats | None = None

        # Per-concrete-phase BranchStats snapshots. The index is part of the
        # key because named phase lists may contain several profiling phases.
        self._phase_branch_stats: dict[tuple[CreditPhase, int | None], BranchStats] = {}
        self._complete_credit_phases: set[CreditPhase] = set()
        self._credits_complete_received = False
        self._all_records_received_phases: set[CreditPhase] = set()
        # Stall watchdog state: last observed profiling record count and when it
        # last advanced. Only consulted once credits are complete.
        self._stall_last_total_records: int = -1
        self._stall_last_progress_ns: int = 0
        self._profiling_started = False
        # Keyed by phase_index: under `seamless` a later profiling phase starts
        # while the previous one drains, and both keep publishing.
        self._progress_stall_last_total: dict[int | None, int] = {}
        self._progress_stall_since: dict[int | None, float] = {}
        # Latest profiling CreditPhaseStats per phase. The credit side is the
        # only source of sent/completed/cancelled counts; the records tracker's
        # PhaseRecordsStats carries record counts and has no notion of what is
        # still in flight.
        self._latest_profiling_credit_stats: dict[int | None, CreditPhaseStats] = {}
        # Latest streamed-chunk count per worker, from WORKER_HEALTH and
        # WORKER_GROUP_STATS. Keyed by worker id so a worker reported through
        # both sources counts once.
        self._worker_stream_chunks: dict[str, int] = {}
        self._progress_stall_last_stream_chunks: dict[str, int] = {}
        # Latch so a stalled run requests cancellation once, not every tick.
        self._progress_stall_triggered: bool = False
        # Set to a human-readable reason when the run is finalized without every
        # expected record. Propagated onto ProfileResults.incomplete_reason.
        self._incomplete_reason: str | None = None

        self._telemetry_state = ErrorTrackingState()
        self._telemetry_completion_expected = not self.run.cfg.gpu_telemetry_disabled
        self._telemetry_final_sequence: int | None = None
        self._telemetry_processed_high_water = 0
        self._telemetry_processed_out_of_order: set[int] = set()
        self._telemetry_completion_event = asyncio.Event()
        if not self._telemetry_completion_expected:
            self._telemetry_completion_event.set()
        self._skipped_context_overflow_counts_by_phase: dict[CreditPhase, int] = {
            CreditPhase.WARMUP: 0,
            CreditPhase.PROFILING: 0,
        }

        self._gpu_telemetry_accumulator: GPUTelemetryAccumulatorProtocol | None = None

        # In-process accumulator for RTT probe samples. Computes the run-level
        # mean RTT delivered to MetricsAccumulator before summarize(). None unless
        # network latency probing is active.
        self._network_latency_accumulator: NetworkLatencyAccumulator | None = (
            NetworkLatencyAccumulator(benchmark_id=self.run.benchmark_id)
            if self.run.cfg.network_latency.should_probe
            else None
        )
        self._network_latency_state = ErrorTrackingState()

        self._accumulators: dict[AccumulatorType, AccumulatorProtocol] = (
            load_accumulators(self, excluded_record_types={"server_metrics"})
        )
        self._stream_exporters: dict[StreamExporterType, StreamExporterProtocol] = (
            load_stream_exporters(self, excluded_record_types={"server_metrics"})
        )
        # Summarize-time cross-accumulator analyzers (e.g. energy efficiency),
        # each carrying its live-instance and summary dependencies.
        self._analyzers: list[LoadedAnalyzer] = load_analyzers(self)
        self._routing_table = self._build_routing_table()
        self._warned_unrouted_record_types: set[str] = set()
        self._warned_missing_cache_reporting: bool = False
        self._log_routing_table()

        # Single-flight guard for _process_results: the background finalize task
        # and PROFILE_CANCEL can both reach it and would otherwise double-publish
        # and double-finalize stream exporters.
        self._process_results_lock = asyncio.Lock()
        self._processed_results: dict[CreditPhase, ProcessRecordsResult] = {}

        self._metric_record_accumulators = [
            accumulator
            for accumulator in self._accumulators.values()
            if accumulator in self._routing_table.get("metric_records", [])
        ]
        self._gpu_telemetry_accumulator = self._accumulators.get(
            AccumulatorType.GPU_TELEMETRY
        )
        self._accuracy_accumulator = self._accumulators.get(AccumulatorType.ACCURACY)

        # Failed-request abort threshold (AGENTIC_REPLAY, A5 #7): abort the run
        # once a profiling phase's failure ratio exceeds its configured
        # threshold. Both the threshold and the concurrency-derived grace floor
        # are per-phase fields, so they are resolved per profiling phase.
        profiling_phases = self.run.cfg.get_profiling_phases()
        (
            self._failed_request_thresholds,
            self._failed_request_grace_floors,
        ) = build_failed_request_abort_config(profiling_phases)
        self._failed_request_threshold: float | None = (
            self._failed_request_thresholds.get(0)
        )
        self._failed_request_grace_floor = self._failed_request_grace_floors.get(0, 10)
        self._failed_request_abort_triggered = False
        self._cancel_finalize_task: asyncio.Task | None = None

    def _build_routing_table(self) -> dict[str, list[Any]]:
        """Build record_type string -> handler mapping from plugin metadata."""
        table: dict[str, list[Any]] = {}
        for entry in plugins.iter_entries(PluginType.ACCUMULATOR):
            handler = self._accumulators.get(AccumulatorType(entry.name))
            if handler is None:
                continue
            record_types = (
                entry.metadata.get("record_types", []) if entry.metadata else []
            )
            for record_type in record_types:
                table.setdefault(record_type, []).append(handler)

        for entry in plugins.iter_entries(PluginType.STREAM_EXPORTER):
            handler = self._stream_exporters.get(StreamExporterType(entry.name))
            if handler is None:
                continue
            record_types = (
                entry.metadata.get("record_types", []) if entry.metadata else []
            )
            for record_type in record_types:
                table.setdefault(record_type, []).append(handler)
        return table

    async def _dispatch_record(
        self, record: Any, *, warn_if_unrouted: bool = True
    ) -> list[BaseException]:
        """Dispatch one typed record to all handlers registered for its record_type.

        ``warn_if_unrouted`` gates the "no handlers" warning: leave it True for
        data-plane records (which would be silently lost), but set it False for
        control-plane records that are already consumed elsewhere and only
        OPTIONALLY streamed (e.g. ``credit_phase_stats``, whose stats are applied
        via ``update_phase_info`` before dispatch and only routed to the
        default-absent OTel streamer) -- otherwise every non-OTel run warns falsely.
        """
        record_type = getattr(record, "record_type", None)
        if record_type is None:
            error = TypeError(f"Record {type(record).__name__} has no record_type")
            self.error(str(error))
            return [error]

        handlers = self._routing_table.get(record_type, [])
        if not handlers:
            # Warn once per unrouted type: records silently vanish here while the
            # request still counts as a success, so this must not stay debug-only.
            if (
                warn_if_unrouted
                and record_type not in self._warned_unrouted_record_types
            ):
                self._warned_unrouted_record_types.add(record_type)
                self.warning(
                    f"No handlers registered for record type {record_type!r}; "
                    "records of this type are being dropped. Check that a producer's "
                    "record_type matches an accumulator/stream_exporter record_types "
                    "entry in plugins.yaml."
                )
            return []

        results = await asyncio.gather(
            *[handler.process_record(record) for handler in handlers],
            return_exceptions=True,
        )
        errors: list[BaseException] = []
        for handler, result in zip(handlers, results, strict=True):
            # A handler-level CancelledError (captured by return_exceptions) means
            # one handler's coroutine was cancelled, NOT this task -- genuine task
            # cancellation makes the gather itself raise and never reaches here. We
            # must count it like any other handler failure rather than re-raising,
            # or the caller skips the tracker update + (timeout-less) completion
            # barrier and the phase never converges.
            if isinstance(result, BaseException):
                self.error(
                    f"Handler {handler.__class__.__name__} failed for "
                    f"{record_type}: {result!r}"
                )
                # Best-effort handlers (streaming telemetry like OTel/MLflow) must
                # never pollute the benchmark's phase error count -- a downed
                # collector is not an inference failure. Log and drop, honoring the
                # handler's ``is_best_effort`` marker.
                if getattr(handler, "is_best_effort", False):
                    continue
                errors.append(result)
        return errors

    def _log_routing_table(self) -> None:
        """Log the metadata-derived record routing table."""
        self.debug(
            lambda: (
                f"Routing table: {len(self._accumulators)} accumulators, "
                f"{len(self._stream_exporters)} stream exporters, "
                f"{len(self._routing_table)} record types"
            )
        )
        for record_type, handlers in self._routing_table.items():
            handler_names = [handler.__class__.__name__ for handler in handlers]
            self.debug(lambda rt=record_type, hn=handler_names: f"  {rt} -> {hn}")

    def _resolve_failed_request_threshold(
        self, profiling_index: int | None
    ) -> float | None:
        """Resolve the abort threshold owned by one concrete profiling phase."""
        if profiling_index is None:
            return self._failed_request_threshold
        return self._failed_request_thresholds.get(
            profiling_index, self._failed_request_threshold
        )

    def _resolve_failed_request_grace_floor(self, profiling_index: int | None) -> int:
        """Resolve the grace floor owned by one concrete profiling phase."""
        if profiling_index is None:
            return self._failed_request_grace_floor
        return self._failed_request_grace_floors.get(
            profiling_index, self._failed_request_grace_floor
        )

    async def _maybe_trigger_failed_request_abort(
        self,
        phase: CreditPhase,
        phase_index: int | None = None,
        profiling_index: int | None = None,
    ) -> None:
        """Abort the run when a profiling phase's failure rate exceeds its threshold.

        The ratio, the threshold and the grace floor are all scoped to the one
        concrete phase instance the record belongs to: ``failed_request_threshold``
        and ``concurrency`` are per-phase config fields, so aggregating across
        every profiling phase would let a large healthy phase mask a later phase
        that is failing every request (and vice versa).

        No-op when ``--failed-request-threshold`` is unset for that phase, when
        this method already fired once for this run, or when the phase's record
        count has not yet crossed the grace floor (``max(concurrency, 10)``).
        Otherwise sends PROFILE_CANCEL to the controller, whose relay fans it
        out -- the existing cancel-path handlers in timing_manager,
        server_metrics manager, and gpu_telemetry manager stop their work; this
        manager's own _on_profile_cancel_command marks the phase cancelled and
        finalizes results with cancelled=True.
        """
        threshold = self._resolve_failed_request_threshold(profiling_index)
        if threshold is None:
            return
        if self._failed_request_abort_triggered:
            return
        if phase != CreditPhase.PROFILING:
            return

        grace_floor = self._resolve_failed_request_grace_floor(profiling_index)
        total = self._records_tracker.total_records_for_phase(phase, phase_index)
        if total < grace_floor:
            return

        error_records = self._records_tracker.error_records_for_phase(
            phase, phase_index
        )
        rate = error_records / total if total > 0 else 0.0
        if rate <= threshold:
            return

        self._failed_request_abort_triggered = True
        self.warning(
            f"--failed-request-threshold exceeded: "
            f"{error_records}/{total} = {rate:.3f} > "
            f"{threshold:.3f} "
            f"(grace floor {grace_floor}, phase_index {phase_index}). "
            "Requesting PROFILE_CANCEL to terminate the run."
        )
        if not await self._request_profile_cancel(
            ProfileCancelReason.FAILED_REQUEST_THRESHOLD,
            f"{error_records}/{total} profiling requests failed "
            f"({rate:.1%}), exceeding the --failed-request-threshold "
            f"limit of {threshold:.1%}. Check inference server logs.",
        ):
            self._failed_request_abort_triggered = False
            return

    async def _request_profile_cancel(
        self, reason: ProfileCancelReason, reason_detail: str
    ) -> bool:
        """End the run through the cancel path. True if the request went out.

        Publishing a terminal result alone is not enough to stop a benchmark:
        it fills only the ``profile`` result domain, and the controller keeps
        waiting on the others (``server_metrics`` is on by default whenever the
        endpoint exposes ``/metrics``, and its result only arrives once the
        profiling phase completes). Cancelling finalizes every domain.

        Both halves are required. The command tells the controller, and the
        local handler must be run directly because the controller's relay
        excludes the originator -- without it the phase is never marked
        cancelled and the run waits on the profile domain forever. Ctrl+C does
        not hit this, because that command originates elsewhere.
        """
        payload = orjson.dumps(
            {
                "origin_service_id": self.service_id,
                "reason": reason,
                "reason_detail": reason_detail,
            }
        )
        try:
            await self.send_command_to_controller(
                CommandType.PROFILE_CANCEL, payload=payload
            )
        except Exception as exc:
            self.warning(f"Failed to request PROFILE_CANCEL for {reason}: {exc!r}")
            return False

        self._cancel_finalize_task = self.execute_async(
            self._self_cancel_and_finalize(
                Command(
                    cid=uuid.uuid4().hex,
                    cmd=CommandType.PROFILE_CANCEL,
                    payload=payload,
                )
            )
        )
        return True

    async def _self_cancel_and_finalize(self, command: Command) -> None:
        """Run the local cancel handler with failure-safe result publishing.

        This dispatch is fire-and-forget and the controller's join barrier only
        closes on ``ProcessRecordsResultMessage``, so an exception escaping
        result processing would hang the run forever. Convert it into a
        published terminal failure exactly like the natural finalize path.
        """
        try:
            await self._on_profile_cancel_command(command)
        except Exception as e:
            self.exception(
                f"Failed-request abort finalization failed: {e!r}",
            )
            await self._publish_terminal_failure_result(
                CreditPhase.PROFILING, cancelled=True, error=e
            )

    def _maybe_hint_missing_cache_reporting(
        self, record_data: MetricRecordsData
    ) -> None:
        """Warn once, mid-run, when the server reports token usage but no prompt-cache
        reads — the signature of a cache-capable server that hasn't been told to
        report ``cached_tokens``. Fires on the first qualifying record so a long run
        can be aborted and re-launched with the flag set; the end-of-run console
        exporter emits the same hint for anyone who only reads the final summary.
        """
        if self._warned_missing_cache_reporting:
            return
        if usage_without_cache_in_record(record_data.metrics):
            self._warned_missing_cache_reporting = True
            self.warning(CACHE_REPORTING_HINT)

    @on_pull_message(MessageType.RECORDS)
    async def _on_records(self, message: RecordsMessage) -> None:
        """Handle a per-request records envelope generically.

        One ``RecordsMessage`` == one inference request. Each contained record
        self-identifies via its serialized ``record_type`` field and is dispatched
        to its registered handlers; the per-request lockstep keys off the message
        envelope (``message.metadata`` / ``message.error``), never off sniffing a
        record type.
        """
        if not await await_dataset_configured(
            self,
            self._dataset_configured_event,
            getattr(self, "_dataset_config_catch_up", None),
        ):
            return
        if self.is_trace_enabled:
            self.trace(f"Received records: {message}")

        phase = message.metadata.benchmark_phase

        # Context-overflow records in AGENTIC_REPLAY scenarios bypass normal
        # user-facing per-record processing but still advance the records-side
        # success counter so the completion barrier converges. Keep only a
        # narrow aggregate side-channel count for runtime submission validation.
        if getattr(message.metadata, "context_overflow_skip", False):
            await self._handle_context_overflow_skip(message, phase)
            return

        dispatch_errors: list[BaseException] = []
        for record in message.records:
            if isinstance(record, MetricRecordsData):
                self._maybe_hint_missing_cache_reporting(record)
            dispatch_errors.extend(await self._dispatch_record(record))

        self._records_tracker.update_from_request(message.metadata, message.error)
        if message.error:
            self._error_tracker.increment_error_count_for_phase(
                phase, message.error, phase_index=message.metadata.phase_index
            )
        # A metric accumulator/exporter that failed to ingest this record yields
        # incomplete metrics; surface it in the phase error summary rather than
        # marking the record cleanly processed and silently dropping the failure.
        for error in dispatch_errors:
            self._error_tracker.increment_error_count_for_phase(
                phase,
                ErrorDetails.from_exception(error),
                phase_index=message.metadata.phase_index,
            )

        await self._maybe_trigger_failed_request_abort(
            phase,
            phase_index=message.metadata.phase_index,
            profiling_index=message.metadata.profiling_index,
        )

        if (
            phase in self._complete_credit_phases
            and self._can_finalize_phase(phase)
            and self._check_all_records_received(phase)
        ):
            await self._handle_all_records_received_once(phase)

    async def _handle_context_overflow_skip(
        self, message: RecordsMessage, phase: CreditPhase
    ) -> None:
        """Advance the records-side success counter for a skipped-overflow record."""
        self._skipped_context_overflow_counts_by_phase[phase] = (
            self._skipped_context_overflow_counts_by_phase.get(phase, 0) + 1
        )
        # Intentional skip: count as success so --failed-request-threshold and
        # console error counts stay honest. message.error (if any) describes
        # the overflow classification, not a failed request.
        self._records_tracker.update_from_request(message.metadata, None)
        if (
            phase in self._complete_credit_phases
            and self._can_finalize_phase(phase)
            and self._check_all_records_received(phase)
        ):
            await self._handle_all_records_received_once(phase)

    @on_pull_message(MessageType.TELEMETRY_RECORDS)
    async def _on_telemetry_records(self, message: TelemetryRecordsMessage) -> None:
        """Handle telemetry records message from Telemetry Manager."""
        if message.collection_complete:
            self._telemetry_final_sequence = message.sequence
            self._update_telemetry_completion_event()
            return

        try:
            if message.valid:
                for record in message.records:
                    for error in await self._dispatch_record(record):
                        self._telemetry_state.error_counts[
                            ErrorDetails.from_exception(error)
                        ] += 1
            elif message.error:
                self._telemetry_state.error_counts[message.error] += 1
        finally:
            if message.sequence > 0:
                self._mark_telemetry_sequence_processed(message.sequence)

    def _mark_telemetry_sequence_processed(self, sequence: int) -> None:
        """Advance the contiguous processed sequence across concurrent handlers."""
        if sequence <= self._telemetry_processed_high_water:
            return
        self._telemetry_processed_out_of_order.add(sequence)
        next_sequence = self._telemetry_processed_high_water + 1
        while next_sequence in self._telemetry_processed_out_of_order:
            self._telemetry_processed_out_of_order.remove(next_sequence)
            self._telemetry_processed_high_water = next_sequence
            next_sequence += 1
        self._update_telemetry_completion_event()

    def _update_telemetry_completion_event(self) -> None:
        """Release the drain barrier only after its full sequence is processed."""
        if not self._telemetry_completion_expected:
            self._telemetry_completion_event.set()
            return
        final_sequence = self._telemetry_final_sequence
        if (
            final_sequence is not None
            and self._telemetry_processed_high_water >= final_sequence
        ):
            self._telemetry_completion_event.set()
        else:
            self._telemetry_completion_event.clear()

    async def _await_telemetry_ingest_complete(self) -> list[ErrorDetails]:
        """Wait for the telemetry PUSH/PULL path to reach its terminal marker."""
        if not self._telemetry_completion_expected:
            return []
        try:
            await asyncio.wait_for(
                self._telemetry_completion_event.wait(),
                timeout=Environment.SERVICE.COMMAND_RESPONSE_TIMEOUT,
            )
        except TimeoutError:
            error = ErrorDetails.from_exception(
                TimeoutError(
                    "GPU telemetry drain did not complete before result "
                    "finalization: producer ended at sequence "
                    f"{self._telemetry_final_sequence}, records manager processed "
                    f"through {self._telemetry_processed_high_water}"
                ),
                stage="gpu_telemetry_drain",
                # Telemetry is peripheral to the inference results: a dead GPU
                # telemetry container must be reported, but must never suppress
                # the export of an otherwise valid record set.
                **{ERROR_FATAL_DETAIL_KEY: False},
            )
            self.warning(f"Non-fatal: {error.message}")
            return [error]
        return []

    @on_pull_message(MessageType.NETWORK_LATENCY_RECORD)
    async def _on_network_latency_records(
        self, message: NetworkLatencyRecordMessage
    ) -> None:
        """Handle a network latency RTT probe sample from the NetworkLatencyManager."""
        if message.valid:
            if self._network_latency_accumulator is not None:
                self._network_latency_accumulator.add_sample(message.sample)
            for error in await self._dispatch_record(message.sample):
                self._network_latency_state.error_counts[
                    ErrorDetails.from_exception(error)
                ] += 1
        elif message.error:
            self._network_latency_state.error_counts[message.error] += 1

    async def _handle_all_records_received_once(self, phase: CreditPhase) -> None:
        """Publish terminal progress and finalize one phase kind once."""
        handled = getattr(self, "_all_records_received_phases", set())
        if phase in handled:
            return
        handled.add(phase)
        self._all_records_received_phases = handled

        overall_worker_stats = self._records_tracker.create_overall_worker_stats()
        for stats in self._records_tracker.create_progress_stats_for_phase(phase):
            await self._publish_processing_stats(stats, overall_worker_stats)
        await self._handle_all_records_received(phase)

    async def _handle_all_records_received(self, phase: CreditPhase) -> None:
        """Handle the case where all records have been received."""
        if phase != CreditPhase.PROFILING:
            self.debug(lambda: f"Skipping non-profiling phase: {phase}")
            return

        phase_stats = (
            self._records_tracker.create_aggregate_stats_for_phase(phase)
            if phase == CreditPhase.PROFILING
            else self._records_tracker.create_stats_for_phase(phase)
        )
        self.info(
            lambda: (
                f"Processed {phase_stats.success_records} valid requests and {phase_stats.error_records} errors ({phase_stats.total_records} total)."
            )
        )
        worker_errors = phase_stats.final_request_errors
        if worker_errors is not None:
            worker_errors -= self._skipped_context_overflow_counts_by_phase.get(
                phase, 0
            )
        if (
            worker_errors is not None
            and self._records_tracker.has_complete_worker_error_counts_for_phase(phase)
            and phase_stats.total_records == phase_stats.final_requests_completed
            and 0 <= worker_errors < phase_stats.error_records
        ):
            self.info(
                f"Error accounting: worker_errors={worker_errors:,}, "
                f"response_processing_errors={phase_stats.error_records - worker_errors:,}, "
                f"total_errors={phase_stats.error_records:,}."
            )

        self.info("Received all records, processing now...")
        self.execute_async(
            self._finalize_and_process_results(
                phase=phase,
                cancelled=self._records_tracker.was_phase_cancelled(phase),
            )
        )
        await yield_to_event_loop()

    async def _finalize_and_process_results(
        self, phase: CreditPhase, cancelled: bool
    ) -> None:
        """Finalize and process results, converting any failure into a result.

        This runs as a fire-and-forget task whose exception nobody retrieves,
        and the controller's join barrier only closes on
        ``ProcessRecordsResultMessage``. An escaping exception therefore hangs
        the run forever with no output at all, so every failure has to come back
        out as a published terminal failure result instead.
        """
        try:
            await self._finalize_and_process_results_impl(phase, cancelled)
        except Exception as e:
            self.exception(
                f"Result finalization failed for phase {phase} "
                f"(cancelled={cancelled}): {e!r}"
            )
            await self._publish_terminal_failure_result(phase, cancelled, e)

    async def _publish_terminal_failure_result(
        self,
        phase: CreditPhase,
        cancelled: bool,
        error: BaseException,
    ) -> ProcessRecordsResult:
        """Publish an explicitly-failed, empty result so the run can terminate.

        Fail-closed is preserved: no metric records are emitted, ``is_complete``
        is False and the error is flagged fatal, so nothing downstream can read
        this as a successful benchmark. The only thing that changes is that the
        failure is *reported* rather than swallowed by an unobserved task.
        """
        error_details = ErrorDetails.from_exception(
            error,
            stage="result_finalization",
            **{ERROR_FATAL_DETAIL_KEY: True},
        )
        now = time.time_ns()
        result = ProcessRecordsResult(
            results=ProfileResults(
                records=None,
                dataset_source_sha256=self._dataset_source_sha256,
                dataset_source_hf_commit=self._dataset_source_hf_commit,
                completed=0,
                start_ns=now,
                end_ns=now,
                was_cancelled=cancelled,
                is_complete=False,
                incomplete_reason=(
                    f"Result finalization failed: {error_details.message}"
                ),
            ),
            errors=[error_details],
        )
        async with self._process_results_lock:
            already_published = self._processed_results.get(phase)
            if already_published is not None:
                # A real result went out before the failure; do not overwrite it.
                return already_published
            self._processed_results[phase] = result

        await self.publish(
            ProcessRecordsResultMessage(
                service_id=self.service_id,
                results=result,
            )
        )
        return result

    async def _finalize_and_process_results_impl(
        self, phase: CreditPhase, cancelled: bool
    ) -> None:
        """Finalize server metrics collection and process results.

        This runs as a background task to avoid blocking the message pump.
        """
        phase_stats = (
            self._records_tracker.create_aggregate_stats_for_phase(phase)
            if phase == CreditPhase.PROFILING
            else self._records_tracker.create_stats_for_phase(phase)
        )

        # Send a message to the event bus to signal that we received all the records
        await self.publish(
            AllRecordsReceivedMessage(
                service_id=self.service_id,
                request_ns=time.time_ns(),
                final_processing_stats=phase_stats,
            )
        )

        # Trigger final server metrics scrape and wait for completion
        # This ensures final metrics are pushed before we export results
        profile_stats = self._records_tracker.create_aggregate_stats_for_phase(
            CreditPhase.PROFILING
        )
        warmup_stats = self._records_tracker.create_aggregate_stats_for_phase(
            CreditPhase.WARMUP
        )
        # The ROUTER is the only path between two non-controller services, so
        # the controller re-fans this at the telemetry / server-metrics /
        # network-latency / record-processor services on our behalf. A timeout
        # must NOT abort this method: skipping _process_results would skip the
        # ProcessRecordsResultMessage the controller needs to export results.
        try:
            response = await self.send_command_to_controller(
                CommandType.PROFILE_COMPLETE,
                payload=orjson.dumps(
                    {
                        "start_ns": profile_stats.start_ns,
                        "end_ns": profile_stats.requests_end_ns,
                        "warmup_start_ns": warmup_stats.start_ns,
                        "warmup_end_ns": warmup_stats.requests_end_ns,
                    }
                ),
                timeout=Environment.SERVER_METRICS.PROFILE_COMPLETE_RELAY_TIMEOUT,
            )
        except TimeoutError:
            self.warning(
                "Server metrics final scrape timed out after "
                f"{Environment.SERVER_METRICS.PROFILE_COMPLETE_RELAY_TIMEOUT}s; "
                "continuing with results processing"
            )
        else:
            if isinstance(response, CommandErr):
                self.warning(f"Server metrics final scrape failed: {response.error}")
            elif isinstance(response, CommandUnhandled):
                self.warning(
                    "Server metrics final scrape was unhandled: the controller "
                    f"has no {CommandType.PROFILE_COMPLETE} handler"
                )
            elif isinstance(response, CommandAck | CommandOk):
                self.debug("Server metrics final scrape completed")
            else:
                self.warning(
                    "Server metrics final scrape returned an unexpected "
                    f"response: {response!r}"
                )

        self.debug("Server metrics completion command returned, processing now...")
        await self._process_results(phase=phase, cancelled=cancelled)
        self.info("_finalize_and_process_results completed")

    async def _finalize_record_processor_artifacts(self) -> None:
        """Wait for the controller's exact record-processor durability barrier."""
        try:
            response = await self.send_command_to_controller(
                CommandType.FINALIZE_ARTIFACTS,
                payload=orjson.dumps({"request_ns": time.time_ns()}),
                timeout=(
                    Environment.WORKER.RAW_RECORD_UPLOAD_TIMEOUT
                    + Environment.SERVICE.COMMAND_RESPONSE_TIMEOUT
                ),
            )
        except TimeoutError as e:
            raise RuntimeError(
                f"Record-processor artifact finalization timed out: {e!r}"
            ) from e
        if (
            isinstance(response, CommandAck)
            and response.cmd == CommandType.FINALIZE_ARTIFACTS
        ):
            self.debug("Record-processor artifacts finalized")
            return
        if isinstance(response, CommandErr):
            raise RuntimeError(
                f"Record-processor artifact finalization failed: {response.error}"
            )
        raise RuntimeError(
            f"Unexpected record-processor artifact finalization response: {response!r}"
        )

    @on_message(MessageType.DATASET_CONFIGURED_NOTIFICATION)
    async def _on_dataset_configured(
        self, message: DatasetConfiguredNotification
    ) -> None:
        self._dataset_source_sha256 = message.metadata.source_sha256
        self._dataset_source_hf_commit = message.metadata.source_hf_commit
        for handler in (*self._accumulators.values(), *self._stream_exporters.values()):
            if hasattr(handler, "on_dataset_configured"):
                handler.on_dataset_configured(message.metadata)
        self._dataset_configured_event.set()

    @on_message(MessageType.CREDIT_PHASE_START)
    async def _on_credit_phase_start(
        self, phase_start_msg: CreditPhaseStartMessage
    ) -> None:
        """Handle a credit phase start message in order to track the total number of expected requests."""
        self._records_tracker.update_phase_info(phase_start_msg.stats)
        await self._dispatch_record(phase_start_msg.stats, warn_if_unrouted=False)
        if phase_start_msg.config.phase == CreditPhase.PROFILING:
            self._profiling_started = True
        self.info(f"Credit phase start: {phase_start_msg.config.phase}")

    @on_message(MessageType.CREDIT_PHASE_PROGRESS)
    async def _on_credit_phase_progress(
        self, message: CreditPhaseProgressMessage
    ) -> None:
        """Handle a credit phase progress message to track and stream live timing snapshots."""
        self._remember_profiling_credit_stats(message.stats)
        self._records_tracker.update_phase_info(message.stats)
        await self._dispatch_record(message.stats, warn_if_unrouted=False)

    @on_message(MessageType.WORKER_HEALTH)
    async def _on_worker_health_for_stall(self, message: WorkerHealthMessage) -> None:
        """Track the worker's streamed-chunk count for the progress-stall watchdog."""
        self._worker_stream_chunks[message.service_id] = (
            message.task_stats.stream_chunks_received
        )

    @on_message(MessageType.WORKER_GROUP_STATS)
    async def _on_worker_group_stats_for_stall(
        self, message: WorkerGroupStatsMessage
    ) -> None:
        """Track per-worker streamed-chunk counts relayed by a WorkerGroupManager."""
        for worker_id, task_stats in message.worker_task_stats.items():
            self._worker_stream_chunks[worker_id] = task_stats.stream_chunks_received

    @on_message(MessageType.CREDIT_PHASE_SENDING_COMPLETE)
    async def _on_credit_phase_sending_complete(
        self, message: CreditPhaseSendingCompleteMessage
    ) -> None:
        """Handle a credit phase sending complete message in order to track the final request count."""
        if message.stats.phase == CreditPhase.PROFILING:
            self.info(
                f"Sent {message.stats.final_requests_sent:,} requests. Waiting for all to complete..."
            )
        self._remember_profiling_credit_stats(message.stats)
        self._records_tracker.update_phase_info(message.stats)
        await self._dispatch_record(message.stats, warn_if_unrouted=False)

    @on_message(MessageType.CREDIT_PHASE_COMPLETE)
    async def _on_credit_phase_complete(
        self, message: CreditPhaseCompleteMessage
    ) -> None:
        """Handle a credit phase complete message in order to track the end time, and check if all records have been received."""
        self._remember_profiling_credit_stats(message.stats)
        self._records_tracker.update_phase_info(message.stats)
        await self._dispatch_record(message.stats, warn_if_unrouted=False)
        self._complete_credit_phases.add(message.stats.phase)
        # Capture per-phase BranchStats for any phase that publishes them.
        if message.branch_stats is not None:
            self._phase_branch_stats[
                (message.stats.phase, message.stats.phase_index)
            ] = message.branch_stats
        if message.stats.phase == CreditPhase.PROFILING:
            if message.branch_stats is not None:
                self._latest_branch_stats = self._aggregate_branch_stats(
                    CreditPhase.PROFILING
                )
            phase_stats = self._records_tracker.create_stats_for_phase(
                message.stats.phase, message.stats.phase_index
            )
            self.info(
                lambda: (
                    f"Received CREDIT_PHASE_COMPLETE message, Phase complete: {phase_stats!r}"
                )
            )
            if phase_stats.final_requests_completed is None:
                self.notice(
                    "Phase completion observed before final request count was available; "
                    f"waiting for final phase stats (currently {phase_stats.total_records:,} records processed)..."
                )
            else:
                self.notice(
                    "All requests have completed, please wait for the results to be processed "
                    f"(currently {phase_stats.total_records:,} of {phase_stats.final_requests_completed:,} records processed)..."
                )

        # This check is to prevent a race condition where the records manager processes
        # all records before the timing manager has sent the final completed count.
        if self._can_finalize_phase(
            message.stats.phase
        ) and self._check_all_records_received(message.stats.phase):
            await self._handle_all_records_received_once(message.stats.phase)

    def _snapshot_branch_stats(
        self, phase: CreditPhase, phase_index: int | None = None
    ) -> BranchStats | None:
        """Return BranchStats for one concrete phase instance.

        Returns ``None`` for non-DAG runs or for phases where the
        TimingManager never published sub-agent counters on
        ``CreditPhaseCompleteMessage``.
        """
        return getattr(self, "_phase_branch_stats", {}).get((phase, phase_index))

    def _aggregate_branch_stats(self, phase: CreditPhase) -> BranchStats | None:
        """Sum branch counters across all concrete instances of one phase kind."""
        snapshots = [
            stats
            for (stats_phase, _), stats in getattr(
                self, "_phase_branch_stats", {}
            ).items()
            if stats_phase == phase
        ]
        if not snapshots:
            return None
        if len(snapshots) == 1:
            return snapshots[0]
        totals = {
            key: sum(snapshot.stats_dict()[key] for snapshot in snapshots)
            for key in snapshots[0].stats_dict()
        }
        return BranchStats.model_validate(totals)

    @on_message(MessageType.CREDITS_COMPLETE)
    async def _on_credits_complete(self, message: CreditsCompleteMessage) -> None:
        """Handle a credits complete message in order to track the end time, and check if all records have been received."""
        self.info(
            "All credits complete, please wait for the results to be processed..."
        )
        self._credits_complete_received = True
        if (
            CreditPhase.PROFILING in self._complete_credit_phases
            and self._records_tracker.check_and_set_all_records_received_for_phase(
                CreditPhase.PROFILING
            )
        ):
            await self._handle_all_records_received_once(CreditPhase.PROFILING)

    @background_task(
        interval=Environment.RECORD.PROGRESS_REPORT_INTERVAL, immediate=False
    )
    async def _report_records_task(self) -> None:
        """Report the records processing stats."""
        phase_stats = self._records_tracker.create_progress_stats_for_phase(
            CreditPhase.PROFILING
        )
        reportable_stats = [stats for stats in phase_stats if stats.total_records > 0]
        if not reportable_stats:
            return  # TODO: What about worker stats?
        overall_worker_stats = self._records_tracker.create_overall_worker_stats()
        for stats in reportable_stats:
            await self._publish_processing_stats(stats, overall_worker_stats)

    async def _publish_processing_stats(
        self,
        phase_stats: PhaseRecordsStats,
        worker_stats: dict[str, WorkerProcessingStats],
    ) -> None:
        """Publish the profile processing stats."""
        message = RecordsProcessingStatsMessage(
            service_id=self.service_id,
            request_ns=time.time_ns(),
            processing_stats=phase_stats,
            worker_stats=worker_stats,
        )
        await self.publish(message)

    @on_command(CommandType.PROFILE_CANCEL)
    async def _on_profile_cancel_command(
        self, message: Command
    ) -> ProcessRecordsResult:
        """Handle the profile cancel command by processing current results.

        This marks the phase as cancelled in the records tracker and processes
        all currently received records. Called when user presses Ctrl+C.
        """
        self.warning(f"Received profile cancel command: {message}")

        # Mark the phase as cancelled in the tracker
        self._records_tracker.mark_phase_cancelled(CreditPhase.PROFILING)

        return await self._process_results(phase=CreditPhase.PROFILING, cancelled=True)

    @property
    def service_config(self) -> BenchmarkConfig:
        """The resolved benchmark config for this run.

        Compatibility accessor for the realtime-stats path: the renderer gate
        reads ``service_config.ui_type`` so headless runs emit the per-tick log
        block while ``--ui dashboard`` suppresses it (the dashboard renders the
        same metrics itself).
        """
        return self.run.cfg

    @background_task(interval=None, immediate=True)
    async def _report_realtime_inference_metrics_task(self) -> None:
        """Report inference metrics at regular intervals.

        The dashboard/realtime gate is checked inside the loop so the framework's
        ``interval=None`` semantics (run body once and break) don't permanently
        kill the task when the gate is currently False — see
        ``task_manager_mixin.py`` rule for ``interval=None``.

        ``--stats-interval 0`` disables only the per-tick log block. The
        ``RealtimeMetricsMessage`` keeps publishing for dashboards / k8s job-WS
        subscribers at the per-UI default cadence (the value
        ``realtime_metrics_interval`` returns when unset), so a
        ``--ui dashboard --stats-interval 0`` run still drives the live panel.

        The publish gate below also opens for ``--ui-type none`` runs that
        still have a live dashboard consumer: a local API server
        (``--api-port``) or a Kubernetes-managed run, both of which serve the
        web dashboard over the same WebSocket even though no terminal UI is
        attached. Otherwise a headless ``--api-port`` run would silently show
        "waiting for data" in the Real-Time Metrics panel forever.
        """
        configured_interval = self.run.cfg.runtime.realtime_metrics_interval(
            self.run.cfg.ui_type
        )
        log_block_enabled = configured_interval != 0
        # When the log block is disabled (interval 0), still tick the publish
        # loop at a sane per-UI default cadence instead of busy-spinning.
        interval = (
            configured_interval
            if log_block_enabled
            else self._default_realtime_interval()
        )
        while not self.stop_requested:
            await asyncio.sleep(interval)

            if not self._realtime_metrics_publish_enabled():
                continue

            phase_stats = self._records_tracker.create_stats_for_phase(
                CreditPhase.PROFILING
            )
            server_snapshot = self._collect_realtime_server_snapshot(
                start_ns=phase_stats.start_ns
            )
            if not self._has_realtime_update(
                phase_stats.total_records, server_snapshot
            ):
                continue
            self._previous_realtime_records = phase_stats.total_records
            self._previous_realtime_server_snapshot = dict(server_snapshot)
            await self._report_realtime_metrics(
                server_snapshot=server_snapshot,
                emit_log_block=log_block_enabled,
            )

    def _default_realtime_interval(self) -> float:
        """Resolve the per-UI default realtime cadence (interval-0 publish fallback).

        Mirrors ``realtime_metrics_interval`` when ``REALTIME_METRICS_INTERVAL``
        is unset: 5.0s under ``--ui dashboard``, 30.0s otherwise. Used so the
        dashboard keeps polling even when the log block is disabled with
        ``--stats-interval 0``.
        """
        return 5.0 if self.run.cfg.ui_type == UIType.DASHBOARD else 30.0

    def _has_realtime_update(
        self, total_records: int, server_snapshot: dict[str, float]
    ) -> bool:
        """Whether the realtime block needs rebuilding this tick.

        True when EITHER the record count OR the live server-metrics snapshot
        (cache hit rate, KV usage, queue depth) changed since the last emit.
        Gating on record count alone froze the server-metrics row whenever the
        count was momentarily static during a lull.
        """
        return (
            total_records != self._previous_realtime_records
            or server_snapshot != self._previous_realtime_server_snapshot
        )

    @on_command(CommandType.START_REALTIME_TELEMETRY)
    async def _on_start_realtime_telemetry_command(self, message: Command) -> None:
        """Handle command to start the realtime telemetry background task.

        This is called when the user dynamically enables the telemetry dashboard
        by pressing the telemetry option in the UI without having passed the 'dashboard' parameter
        at startup.
        """
        if self._gpu_telemetry_accumulator:
            self._gpu_telemetry_accumulator.start_realtime_telemetry()
        else:
            self.error(
                "GPU telemetry accumulator not found, cannot start realtime telemetry"
            )

    @on_command(CommandType.REALTIME_METRICS)
    async def _on_realtime_metrics_command(self, message: Command) -> None:
        """Handle a real-time metrics command."""
        await self._report_realtime_metrics()

    def _collect_realtime_server_snapshot(
        self, start_ns: int | None = None
    ) -> dict[str, float]:
        """Return the current live server metrics snapshot, if available."""
        return dict(getattr(self, "_latest_realtime_server_snapshot", {}))

    @on_message(MessageType.REALTIME_SERVER_METRICS)
    async def _on_realtime_server_metrics(
        self, message: RealtimeServerMetricsMessage
    ) -> None:
        """Cache the compact manager summary without accepting raw samples."""
        self._latest_realtime_server_snapshot = dict(message.snapshot)

    async def _report_realtime_metrics(
        self,
        server_snapshot: dict[str, float] | None = None,
        emit_log_block: bool = True,
    ) -> None:
        """Report inference metrics (used by command handler).

        Publishes a ``RealtimeMetricsMessage`` for the dashboard / k8s job-WS
        subscribers, then — for non-dashboard UIs — renders and emits the
        per-tick realtime stats log block (one log record per line so the rows
        don't interleave with other services' writes on the shared console
        stream). The dashboard renders the same metrics itself, so the log
        block is suppressed under ``--ui dashboard``. ``emit_log_block=False``
        (set when ``--stats-interval 0`` disables the log block) suppresses the
        log line while still publishing the message for dashboards.
        """
        phase_stats = self._records_tracker.create_stats_for_phase(
            CreditPhase.PROFILING
        )
        # Realtime metrics only need the metric_records accumulators —
        # GPU telemetry / server metrics live on separate fan-outs.
        raw_metrics = await generate_realtime_metrics(
            self._metric_record_accumulators,
            phase_index=phase_stats.phase_index,
        )
        if server_snapshot is None:
            server_snapshot = self._collect_realtime_server_snapshot(
                start_ns=phase_stats.start_ns
            )

        publish_metrics = [
            *raw_metrics,
            *_server_snapshot_to_metric_results(server_snapshot),
        ]
        display_metrics = records_manager_processing.filter_display_metrics(
            publish_metrics
        )
        if not display_metrics:
            return
        await self.publish(
            RealtimeMetricsMessage(
                service_id=self.service_id,
                metrics=display_metrics,
            )
        )

        # Realtime block uses the *raw* (unfiltered) metric set so per-user
        # throughput rows can show ``prefill_throughput_per_user`` etc. —
        # those have ``console_group=NONE`` (hidden from the dashboard table)
        # and ``filter_display_metrics`` strips them, leaving the row blank.
        prev_realtime_phase_index = getattr(self, "_prev_realtime_phase_index", None)
        prev_realtime_snapshot = (
            self._prev_realtime_snapshot
            if prev_realtime_phase_index == phase_stats.phase_index
            else None
        )
        rendered = _render_realtime_block(
            raw_metrics,
            phase_stats,
            prev_realtime_snapshot,
            server_snapshot=server_snapshot,
        )
        if rendered:
            self._prev_realtime_snapshot = (
                phase_stats.total_records,
                phase_stats.records_elapsed_time,
            )
            self._prev_realtime_phase_index = phase_stats.phase_index
            if emit_log_block and self.run.cfg.ui_type != UIType.DASHBOARD:
                # One record per line: multi-line records interleave with
                # other services' writes on the shared console stream.
                for line in rendered.splitlines():
                    self.info(line)

    async def _run_analyzers(self, ctx: SummaryContext) -> list[MetricResult]:
        """Run summarize-time analyzer plugins that join across accumulators.

        An analyzer is skipped unless every accumulator it needs a LIVE instance
        of (``required_accumulators``) is loaded AND every accumulator whose
        SUMMARY it reads (``required_summaries``) was produced — e.g. the
        energy-efficiency analyzer queries the live GPU accumulator and reads the
        metrics summary. One analyzer's failure is logged and does not abort the
        rest. Returns the flattened MetricResults to merge into the summary.
        """
        if not self._analyzers:
            return []
        loaded = {str(acc_type) for acc_type in self._accumulators}
        summarized = {str(acc_type) for acc_type in ctx.accumulator_outputs}
        results: list[MetricResult] = []
        for loaded_analyzer in self._analyzers:
            analyzer = loaded_analyzer.analyzer
            name = analyzer.__class__.__name__
            missing_acc = [
                r for r in loaded_analyzer.required_accumulators if r not in loaded
            ]
            missing_sum = [
                r for r in loaded_analyzer.required_summaries if r not in summarized
            ]
            if missing_acc or missing_sum:
                self.debug(
                    lambda n=name, a=missing_acc, s=missing_sum: (
                        f"Skipping analyzer {n}: missing accumulators {a}, summaries {s}"
                    )
                )
                continue
            try:
                results.extend(await analyzer.analyze(ctx))
            except Exception as e:  # noqa: BLE001 - one analyzer must not abort the summary
                self.error(f"Analyzer {name} failed: {e!r}")
        return results

    async def _summarize_one_accumulator(
        self,
        acc_type: AccumulatorType,
        accumulator: AccumulatorProtocol,
        ctx: ExportContext,
    ) -> tuple[AccumulatorType, object]:
        """Run summarize/export_results on a single accumulator with timeout.

        Returns the result (or exception object) so a single bad accumulator
        cannot abort the rest. Accumulators that support phase/window-scoped
        export (marked with ``supports_phase_scoped_export`` — MetricsAccumulator)
        get ``export_results(ctx)`` so warmup
        records are excluded from profiling summaries; otherwise prefers
        ``summarize()`` and falls back to ``export_results(ctx)``.
        """
        name = accumulator.__class__.__name__
        self.debug(f"Starting summarize for accumulator {acc_type}: {name}")
        try:
            # ``is True`` (not truthiness) so a MagicMock's auto-created attribute
            # does not spuriously route mock accumulators through export_results.
            if getattr(accumulator, "supports_phase_scoped_export", False) is True and (
                hasattr(accumulator, "export_results")
            ):
                res = await asyncio.wait_for(
                    accumulator.export_results(ctx),
                    timeout=Environment.RECORD.PROCESS_RECORDS_TIMEOUT,
                )
            elif hasattr(accumulator, "summarize"):
                res = await asyncio.wait_for(
                    accumulator.summarize(),
                    timeout=Environment.RECORD.PROCESS_RECORDS_TIMEOUT,
                )
            else:
                res = await asyncio.wait_for(
                    accumulator.export_results(ctx),
                    timeout=Environment.RECORD.PROCESS_RECORDS_TIMEOUT,
                )
            self.debug(f"Completed summarize for accumulator {acc_type}: {name}")
            return acc_type, res
        except Exception as e:  # noqa: BLE001 - one bad accumulator must not abort the rest
            self.error(f"Error in summarize for accumulator {acc_type} ({name}): {e!r}")
            return acc_type, e

    def _bucket_accumulator_summary(
        self,
        acc_type: AccumulatorType,
        summary: object,
        records_results: list[MetricResult],
        error_results: list[ErrorDetails],
    ) -> list[TimesliceResult]:
        """Route a single accumulator summary into the right ProfileResults bucket."""
        timeslices: list[TimesliceResult] = []
        if isinstance(summary, BaseException):
            error_results.append(ErrorDetails.from_exception(summary))
        elif isinstance(summary, AccumulatorMetricsSummary):
            records_results.extend(summary.results.values())
            if summary.timeslices is not None:
                timeslices = summary.timeslices
        elif isinstance(summary, list):
            records_results.extend(r for r in summary if isinstance(r, MetricResult))
        elif isinstance(summary, ErrorDetails):
            error_results.append(summary)
        else:
            self.debug(
                lambda s=summary, a=acc_type: (
                    f"Accumulator {a} returned unrecognized shape: {type(s).__name__}"
                )
            )
        return timeslices

    async def _summarize_metric_record_accumulators(
        self, phase: CreditPhase, cancelled: bool, *, include_timeslices: bool = True
    ) -> tuple[
        list[MetricResult], list[TimesliceResult], list[ErrorDetails], SummaryContext
    ]:
        """Summarize the metric_records accumulators (the byte-exact engine).

        Telemetry accumulators are summarized through ``_publish_telemetry_results``.
        The dedicated ServerMetricsManager owns server-metric accumulation and export,
        so neither domain is double-processed here.

        Also returns a populated ``SummaryContext`` — every loaded accumulator
        instance plus the metric_records summaries keyed by ``AccumulatorType`` —
        so summarize-time ``analyzer`` plugins can join across accumulators
        (e.g. energy efficiency joins GPU telemetry to inference tokens).
        """
        records_results: list[MetricResult] = []
        timeslices: list[TimesliceResult] = []
        error_results: list[ErrorDetails] = []

        phase_stats = RecordsManager._create_result_stats_for_phase(self, phase)
        summary_ctx = SummaryContext(
            accumulators=dict(self._accumulators),
            start_ns=phase_stats.start_ns or 0,
            end_ns=phase_stats.requests_end_ns or 0,
            phase=phase,
            cancelled=cancelled,
        )

        # Only the metric_records-typed accumulators feed the summary records.
        acc_items = [
            (acc_type, acc)
            for acc_type, acc in self._accumulators.items()
            if acc in self._metric_record_accumulators
        ]
        if not acc_items:
            return records_results, timeslices, error_results, summary_ctx

        ctx = ExportContext(
            start_ns=phase_stats.start_ns,
            end_ns=phase_stats.requests_end_ns,
            phase=phase,
            error_summary=self._error_tracker.get_error_summary_for_phase(phase),
            cancelled=cancelled,
            include_timeslices=include_timeslices,
        )
        summaries = await asyncio.gather(
            *[
                self._summarize_one_accumulator(acc_type, acc, ctx)
                for acc_type, acc in acc_items
            ],
            return_exceptions=False,
        )
        for acc_type, summary in summaries:
            # Expose each accumulator's summary for cross-accumulator analyzers.
            summary_ctx.accumulator_outputs[acc_type] = summary
            ts = self._bucket_accumulator_summary(
                acc_type, summary, records_results, error_results
            )
            if ts:
                timeslices = ts
        self._adjust_multi_phase_aggregate_rates(phase, records_results)
        return records_results, timeslices, error_results, summary_ctx

    def _adjust_multi_phase_aggregate_rates(
        self, phase: CreditPhase, records_results: list[MetricResult]
    ) -> None:
        if not self._has_multiple_phase_instances(phase):
            return
        duration_ns = self._phase_active_duration_ns(phase)
        if not duration_ns:
            return
        by_tag = {result.tag: result for result in records_results}
        duration_sec = duration_ns / NANOS_PER_SECOND
        self._set_metric_avg(by_tag, "benchmark_duration", duration_sec)
        self._set_rate_metric(
            by_tag, "request_throughput", "request_count", duration_sec
        )
        self._set_rate_metric(
            by_tag, "input_token_throughput", "total_isl", duration_sec
        )
        self._set_rate_metric(
            by_tag, "output_token_throughput", "total_osl", duration_sec
        )
        self._set_rate_metric(by_tag, "goodput", "good_request_count", duration_sec)

        total_isl = self._metric_avg(by_tag, "total_isl")
        total_osl = self._metric_avg(by_tag, "total_osl")
        if total_isl is not None and total_osl is not None:
            self._set_metric_avg(
                by_tag, "total_token_throughput", (total_isl + total_osl) / duration_sec
            )

    def _phase_active_duration_ns(self, phase: CreditPhase) -> int | None:
        total = 0
        for stats in self._iter_concrete_phase_stats(phase):
            if stats.start_ns is None or stats.requests_end_ns is None:
                continue
            duration = stats.requests_end_ns - stats.start_ns
            if duration > 0:
                total += duration
        return total or None

    @staticmethod
    def _metric_avg(
        by_tag: dict[MetricTagT, MetricResult], tag: MetricTagT
    ) -> float | None:
        result = by_tag.get(tag)
        value = getattr(result, "avg", None)
        return float(value) if value is not None else None

    @classmethod
    def _set_rate_metric(
        cls,
        by_tag: dict[MetricTagT, MetricResult],
        rate_tag: MetricTagT,
        numerator_tag: MetricTagT,
        duration_sec: float,
    ) -> None:
        numerator = cls._metric_avg(by_tag, numerator_tag)
        if numerator is None:
            return
        cls._set_metric_avg(by_tag, rate_tag, numerator / duration_sec)

    @staticmethod
    def _set_metric_avg(
        by_tag: dict[MetricTagT, MetricResult], tag: MetricTagT, value: float
    ) -> None:
        result = by_tag.get(tag)
        if result is not None:
            result.avg = value

    def _create_result_stats_for_phase(self, phase: CreditPhase) -> PhaseRecordsStats:
        if self._has_multiple_phase_instances(phase):
            return self._records_tracker.create_aggregate_stats_for_phase(phase)
        return self._records_tracker.create_stats_for_phase(phase)

    def _iter_concrete_phase_stats(
        self, phase: CreditPhase | None = None
    ) -> list[PhaseRecordsStats]:
        phase_trackers = getattr(self._records_tracker, "_phase_trackers", {})
        if not isinstance(phase_trackers, dict):
            return []
        stats = [
            tracker.create_stats()
            for (tracker_phase, phase_index), tracker in phase_trackers.items()
            if (phase is None or tracker_phase == phase) and phase_index is not None
        ]
        return sorted(
            stats,
            key=lambda item: (
                item.phase_index if item.phase_index is not None else 10**9
            ),
        )

    async def _build_phase_profile_results(
        self, phase: CreditPhase, cancelled: bool
    ) -> list[PhaseProfileResults] | None:
        concrete_phase_stats = self._iter_concrete_phase_stats()
        if len(concrete_phase_stats) <= 1:
            return None

        acc_items = [
            (acc_type, acc)
            for acc_type, acc in self._accumulators.items()
            if acc in self._metric_record_accumulators
        ]
        cfg = getattr(getattr(self, "run", None), "cfg", None)
        telemetry_errors = self._phase_error_counts(self._telemetry_state.error_counts)

        phase_results: list[PhaseProfileResults] = []
        for stats in concrete_phase_stats:
            if stats.phase_index is None:
                continue
            ctx = self._phase_metric_export_context(stats, cancelled)
            records_results, error_results = await self._phase_metric_results(
                acc_items, ctx
            )
            telemetry_results, telemetry_warnings = await self._phase_telemetry_results(
                stats,
                telemetry_errors,
                bool(getattr(cfg, "gpu_telemetry_disabled", False)),
            )
            phase_results.append(
                self._create_phase_profile_result(
                    stats=stats,
                    cancelled=cancelled,
                    records_results=records_results,
                    error_results=error_results,
                    telemetry_results=telemetry_results,
                    server_metrics_results=None,
                    telemetry_warnings=telemetry_warnings,
                    server_metrics_warnings=[],
                )
            )
        return phase_results or None

    @staticmethod
    def _phase_error_counts(
        error_counts: dict[ErrorDetails, int],
    ) -> list[ErrorDetailsCount]:
        return [
            ErrorDetailsCount(error_details=error_details, count=count)
            for error_details, count in error_counts.items()
        ]

    def _phase_metric_export_context(
        self, stats: PhaseRecordsStats, cancelled: bool
    ) -> ExportContext:
        return ExportContext(
            start_ns=stats.start_ns,
            end_ns=stats.requests_end_ns,
            phase=stats.phase,
            phase_index=stats.phase_index,
            phase_name=stats.phase_name,
            phase_kind=stats.phase_kind or stats.phase.value,
            is_phase_scoped=True,
            error_summary=self._error_tracker.get_error_summary_for_phase(
                stats.phase, phase_index=stats.phase_index
            ),
            cancelled=cancelled,
            include_timeslices=False,
        )

    @staticmethod
    def _phase_baseline_export_context(
        stats: PhaseRecordsStats, error_summary: list[ErrorDetailsCount]
    ) -> ExportContext:
        return ExportContext(
            start_ns=stats.baseline_start_ns or stats.start_ns,
            end_ns=stats.baseline_end_ns or stats.requests_end_ns,
            phase=stats.phase,
            phase_index=stats.phase_index,
            phase_name=stats.phase_name,
            phase_kind=stats.phase_kind or stats.phase.value,
            is_phase_scoped=True,
            error_summary=error_summary,
        )

    async def _phase_metric_results(
        self,
        acc_items: list[tuple[AccumulatorType, AccumulatorProtocol]],
        ctx: ExportContext,
    ) -> tuple[list[MetricResult], list[ErrorDetails]]:
        records_results: list[MetricResult] = []
        error_results: list[ErrorDetails] = []
        if not acc_items:
            return records_results, error_results

        summaries = await asyncio.gather(
            *[
                self._summarize_one_accumulator(acc_type, acc, ctx)
                for acc_type, acc in acc_items
            ],
            return_exceptions=False,
        )
        for acc_type, summary in summaries:
            self._bucket_accumulator_summary(
                acc_type, summary, records_results, error_results
            )
        return records_results, error_results

    def _validate_profile_metric_duration_coverage(
        self,
        phase: CreditPhase,
        cancelled: bool,
    ) -> tuple[list[ProfileMetricDurationCoverage], list[ErrorDetails]]:
        """Apply a scenario's post-run latency-signal coverage requirement."""
        if phase != CreditPhase.PROFILING or cancelled:
            return [], []

        scenario_name = self.run.cfg.scenario
        if scenario_name is None:
            return [], []
        # Scenario resolution validates the name before services start.
        scenario_spec = get_scenario(scenario_name)
        required_ratio = scenario_spec.minimum_profile_metric_coverage_ratio
        if required_ratio is None:
            return [], []

        accumulator = self._accumulators.get(AccumulatorType.METRIC_RESULTS)
        calculate = getattr(accumulator, "profile_metric_duration_coverage", None)
        if not callable(calculate):
            error = ErrorDetails(
                type=_PROFILE_METRIC_COVERAGE_VALIDATION_ERROR,
                message=(
                    "Profiling metric coverage could not be validated because the "
                    "metrics accumulator does not expose coverage timestamps."
                ),
            )
            return [], [error]

        phase_configs = self.run.cfg.get_profiling_phases()
        concrete_stats = self._iter_concrete_phase_stats(CreditPhase.PROFILING)
        aggregate_stats = RecordsManager._create_result_stats_for_phase(
            self, CreditPhase.PROFILING
        )
        coverage_results: list[ProfileMetricDurationCoverage] = []
        fatal_errors: list[ErrorDetails] = []

        for profiling_index, phase_config in enumerate(phase_configs):
            if phase_config.duration is None:
                continue
            if phase_config.duration < scenario_spec.min_benchmark_duration_seconds:
                self.info(
                    "Skipping profiling metric coverage validation for "
                    f"{phase_config.name!r}: configured duration "
                    f"{float(phase_config.duration):.1f}s is below scenario minimum "
                    f"{scenario_spec.min_benchmark_duration_seconds}s."
                )
                continue
            stats = next(
                (
                    item
                    for item in concrete_stats
                    if item.phase_name == phase_config.name
                    or item.profiling_index == profiling_index
                ),
                aggregate_stats if len(phase_configs) == 1 else None,
            )
            if stats is None or stats.start_ns is None:
                fatal_errors.append(
                    ErrorDetails(
                        type=_PROFILE_METRIC_COVERAGE_VALIDATION_ERROR,
                        message=(
                            "Profiling metric coverage could not be validated for "
                            f"phase {phase_config.name!r} because its start time is "
                            "unavailable."
                        ),
                    )
                )
                continue

            ctx = ExportContext(
                start_ns=stats.start_ns,
                end_ns=stats.requests_end_ns,
                phase=CreditPhase.PROFILING,
                phase_index=stats.phase_index,
                phase_name=phase_config.name,
                phase_kind="profiling",
                is_phase_scoped=True,
                cancelled=False,
            )
            coverage = calculate(
                ctx,
                phase_name=phase_config.name,
                expected_duration_seconds=float(phase_config.duration),
                required_ratio=required_ratio,
            )
            last_content_ns = stats.last_streaming_content_ns or stats.start_ns
            coverage.streaming_content_ratio = min(
                max(
                    (last_content_ns - stats.start_ns)
                    / (float(phase_config.duration) * NANOS_PER_SECOND),
                    0.0,
                ),
                1.0,
            )
            coverage_results.append(coverage)
            if coverage.passed:
                self.info(
                    "Profiling metric coverage passed for "
                    f"{phase_config.name!r}: TTFT={coverage.ttft_ratio:.1%}, "
                    "inter-token latency="
                    f"{coverage.inter_token_latency_ratio:.1%}, "
                    f"streaming content={coverage.streaming_content_ratio:.1%} "
                    f"(required={required_ratio:.1%})."
                )
                continue

            allowed_tail_seconds = float(phase_config.duration) * (1.0 - required_ratio)
            message = (
                f"Profiling metric coverage below the required {required_ratio:.1%} "
                f"for phase {phase_config.name!r}: TTFT={coverage.ttft_ratio:.1%}, "
                "inter-token latency="
                f"{coverage.inter_token_latency_ratio:.1%}, "
                f"streaming content={coverage.streaming_content_ratio:.1%} over the configured "
                f"{float(phase_config.duration):.1f}s duration. No latency or streaming "
                f"content signal extended into the final {allowed_tail_seconds:.1f}s before "
                "the nominal profiling end; check inference server logs for a stalled "
                "or unavailable server."
            )
            self.error(message)
            fatal_errors.append(
                ErrorDetails(
                    type=_PROFILE_METRIC_COVERAGE_ERROR,
                    message=message,
                    details=coverage.model_dump(mode="json"),
                )
            )

        return coverage_results, fatal_errors

    async def _phase_telemetry_results(
        self,
        stats: PhaseRecordsStats,
        telemetry_errors: list[ErrorDetailsCount],
        disabled: bool,
    ) -> tuple[Any | None, list[str]]:
        if self._gpu_telemetry_accumulator is None or disabled:
            return None, []
        try:
            results = await self._gpu_telemetry_accumulator.export_results(
                self._phase_baseline_export_context(stats, telemetry_errors)
            )
        except Exception as e:  # noqa: BLE001 - phase artifact remains best-effort
            return None, [f"GPU telemetry phase export failed: {type(e).__name__}: {e}"]
        if results is None or not getattr(results, "endpoints", None):
            return None, []
        return results, []

    def _truncation_early_end_counts(self, stats: PhaseRecordsStats) -> dict[str, int]:
        """Early-end counts for ProfileResults, omitted when the option is off."""
        if not end_conversation_on_truncation_enabled(
            self.run.cfg.get_default_dataset()
        ):
            return {}
        return {
            "conversations_ended_on_truncation": stats.sessions_ended_on_truncation,
            "turns_skipped_on_truncation": stats.turns_skipped_on_truncation,
        }

    def _create_phase_profile_result(
        self,
        *,
        stats: PhaseRecordsStats,
        cancelled: bool,
        records_results: list[MetricResult],
        error_results: list[ErrorDetails],
        telemetry_results: Any | None,
        server_metrics_results: Any | None,
        telemetry_warnings: list[str],
        server_metrics_warnings: list[str],
    ) -> PhaseProfileResults:
        return PhaseProfileResults(
            phase_index=stats.phase_index,
            profiling_index=stats.profiling_index,
            phase_name=stats.phase_name or f"{stats.phase.value}_{stats.phase_index}",
            phase_kind=stats.phase_kind or stats.phase.value,
            records=records_results,
            start_ns=stats.start_ns,
            end_ns=stats.requests_end_ns,
            baseline_start_ns=stats.baseline_start_ns,
            baseline_end_ns=stats.baseline_end_ns,
            was_cancelled=stats.was_cancelled or cancelled,
            successful_request_count=stats.success_records,
            error_request_count=stats.error_records,
            error_summary=self._error_tracker.get_error_summary_for_phase(
                stats.phase, phase_index=stats.phase_index
            ),
            telemetry_results=telemetry_results,
            server_metrics_results=server_metrics_results,
            telemetry_warnings=telemetry_warnings,
            server_metrics_warnings=server_metrics_warnings,
            branch_stats=self._snapshot_branch_stats(stats.phase, stats.phase_index),
        )

    def _has_records_for_phase(self, phase: CreditPhase) -> bool:
        phase_trackers = getattr(self._records_tracker, "_phase_trackers", {})
        if not isinstance(phase_trackers, dict):
            return False
        return any(
            tracker.total_records > 0
            for (tracker_phase, _), tracker in phase_trackers.items()
            if tracker_phase == phase
        )

    async def _summarize_warmup_metric_records(self) -> list[MetricResult] | None:
        """Return warmup-only inference metrics, or None when no warmup records exist."""
        if not self._has_records_for_phase(CreditPhase.WARMUP):
            return None

        (
            records_results,
            _,
            error_results,
            _summary_ctx,
        ) = await self._summarize_metric_record_accumulators(
            CreditPhase.WARMUP,
            self._records_tracker.was_phase_cancelled(CreditPhase.WARMUP),
            include_timeslices=False,
        )
        if error_results:
            for error in error_results:
                self.error(f"Warmup metric summary error: {error}")

        warmup_context_overflow_count = (
            self._skipped_context_overflow_counts_by_phase.get(CreditPhase.WARMUP, 0)
        )
        if warmup_context_overflow_count:
            records_results.append(
                MetricResult(
                    tag="context_overflow_count",
                    header="Context Overflow Count",
                    unit="requests",
                    avg=float(warmup_context_overflow_count),
                    count=1,
                )
            )

        return records_results or None

    async def _finalize_stream_exporters(self) -> list[ErrorDetails]:
        """Flush all stream exporters and return every finalization failure.

        Without this flush the publish below races partial files — the
        controller could write the readiness marker while the JSONL/CSV files
        were still mid-flush. Returning failures in ``ProcessRecordsResult``
        lets the controller make the artifact transaction fail closed.
        """
        if not self._stream_exporters:
            return []
        results = await asyncio.gather(
            *[exporter.finalize() for exporter in self._stream_exporters.values()],
            return_exceptions=True,
        )
        errors: list[ErrorDetails] = []
        for (exp_type, exporter), result in zip(
            self._stream_exporters.items(), results, strict=True
        ):
            if isinstance(result, BaseException):
                self.error(f"Stream exporter {exp_type} finalize failed: {result!r}")
                errors.append(
                    ErrorDetails.from_exception(
                        result,
                        stage="stream_export_finalize",
                        exporter=str(exp_type),
                        # A half-written stream artifact makes the whole export
                        # set untrustworthy, so this is fatal rather than the
                        # advisory diagnostics other stages emit. Best-effort
                        # exporters (streaming telemetry) are the exception: a
                        # dead collector must not withhold an otherwise complete
                        # artifact set, matching the dispatch-path policy.
                        **{
                            ERROR_FATAL_DETAIL_KEY: not getattr(
                                exporter, "is_best_effort", False
                            )
                        },
                    )
                )
        return errors

    async def _publish_all_results(
        self,
        result: ProcessRecordsResult,
    ) -> None:
        """Publish ProcessAllResultsMessage for the SystemController fan-in."""
        try:
            await self.publish(
                ProcessAllResultsMessage(
                    service_id=self.service_id,
                    results=result,
                )
            )
        except Exception as e:  # noqa: BLE001 - publish failure must not abort the per-record result path
            self.error(f"Failed to publish ProcessAllResultsMessage: {e!r}")

    def _deliver_network_rtt_to_accumulators(self) -> None:
        """Set the run-level mean network RTT (ns) on each metric-record accumulator.

        Two cases, resolved here just before MetricsAccumulator.summarize():

        1. Manual mean (``--network-latency-mean``): if ``network_latency.mean_ms``
           is set, the NetworkLatencyManager service is never spawned; convert the
           mean ms to ns and deliver it directly.
        2. Automatic (``--network-latency-automatic``): the accumulator computed a
           mean over successful probe samples. If zero successful samples were
           collected, log a warning and apply no adjustment.

        A resolved RTT of 0 (or no RTT) is a no-op: the adjustment would emit
        network_adjusted_* metrics identical to the raw ones, so it is skipped.
        Also a no-op when network latency calibration is disabled entirely.
        """
        network_cfg = self.run.cfg.network_latency
        if not network_cfg.enabled:
            return

        if network_cfg.mean_ms is not None:
            rtt_ns: float | None = network_cfg.mean_ms * 1e6
        else:
            rtt_ns = (
                self._network_latency_accumulator.mean_rtt_ns
                if self._network_latency_accumulator is not None
                else None
            )
            if rtt_ns is None:
                self.warning(
                    "Network latency calibration enabled but no successful RTT "
                    "probes were collected; skipping network_adjusted_* metrics."
                )

        # A resolved RTT of 0/None is a no-op (adjusted == raw): skip injection so we
        # don't emit duplicate network_adjusted_* metrics. The None case already warned.
        if not rtt_ns:
            return

        if network_cfg.mean_ms is not None:
            self.notice(
                f"Network latency calibration: subtracting a fixed mean RTT of "
                f"{rtt_ns / 1e6:.3f} ms from latency metrics (network_adjusted_* metrics)."
            )
        else:
            sample_count = self._network_latency_accumulator.successful_sample_count
            self.notice(
                f"Network latency calibration: subtracting measured mean RTT of "
                f"{rtt_ns / 1e6:.3f} ms (over {sample_count} TCP-handshake probes) "
                "from latency metrics (network_adjusted_* metrics)."
            )

        # Deliver to the primary MetricsAccumulator engine, which injects
        # network_adjusted_* in its own summarize() from the columnar latency arrays.
        for target in self._metric_record_accumulators:
            set_rtt = getattr(target, "set_network_rtt_ns", None)
            if callable(set_rtt):
                set_rtt(rtt_ns)

    async def _process_results(
        self, phase: CreditPhase, cancelled: bool
    ) -> ProcessRecordsResult:
        """Process the accumulated records into final benchmark results.

        Single-flight: the natural finalize task and the PROFILE_CANCEL command
        can race. The lock serializes them and the
        per-phase cache makes every call after the first return the same result
        instead of re-publishing and re-finalizing the stream exporters.
        """
        async with self._process_results_lock:
            cached = self._processed_results.get(phase)
            if cached is not None:
                self.debug(
                    lambda: (
                        f"Results for phase {phase} already processed; "
                        "returning cached result"
                    )
                )
                return cached
            result = await self._process_results_impl(phase, cancelled)
            self._processed_results[phase] = result
            return result

    async def _process_results_impl(
        self, phase: CreditPhase, cancelled: bool
    ) -> ProcessRecordsResult:
        """Process the accumulated records into final benchmark results."""
        self.debug(lambda: f"Processing records (cancelled: {cancelled})")
        self.info("Processing records results...")

        artifact_finalize_errors: list[ErrorDetails] = []
        try:
            await self._finalize_record_processor_artifacts()
        except Exception as e:
            if self._is_kubernetes_run():
                raise
            error = ErrorDetails.from_exception(
                e,
                stage="record_processor_artifact_finalize",
                **{ERROR_FATAL_DETAIL_KEY: False},
            )
            self.error(
                "Non-fatal record-processor artifact finalization failure: "
                f"{error.message}"
            )
            artifact_finalize_errors.append(error)
        telemetry_drain_errors = await self._await_telemetry_ingest_complete()

        # Deliver the run-level mean network RTT before summarize() so
        # network_adjusted_* metrics can be injected.
        self._deliver_network_rtt_to_accumulators()

        (
            records_results,
            timeslices,
            error_results,
            summary_ctx,
        ) = await self._summarize_metric_record_accumulators(phase, cancelled)
        error_results.extend(artifact_finalize_errors)
        error_results.extend(telemetry_drain_errors)

        warmup_records_results = await self._summarize_warmup_metric_records()

        error_results.extend(await self._finalize_stream_exporters())

        phase_stats = RecordsManager._create_result_stats_for_phase(self, phase)
        phase_records = await RecordsManager._build_phase_profile_results(
            self, phase, cancelled
        )
        metric_duration_coverage, fatal_errors = (
            self._validate_profile_metric_duration_coverage(phase, cancelled)
        )

        # Cross-accumulator analyzer plugins (e.g. energy efficiency) run after
        # all accumulators have summarized, reading peers via the SummaryContext.
        records_results.extend(await self._run_analyzers(summary_ctx))

        # Set by the stall watchdog when it forced finalization on a run that
        # never received all of its records.
        incomplete_reason = self._incomplete_reason
        if cancelled and incomplete_reason is None:
            incomplete_reason = "Run cancelled before all records were processed."

        result = ProcessRecordsResult(
            results=ProfileResults(
                records=records_results,
                dataset_source_sha256=self._dataset_source_sha256,
                dataset_source_hf_commit=self._dataset_source_hf_commit,
                warmup_records=warmup_records_results,
                timeslices=timeslices or None,
                completed=phase_stats.total_records,
                start_ns=phase_stats.start_ns or time.time_ns(),
                end_ns=phase_stats.requests_end_ns or time.time_ns(),
                error_summary=self._error_tracker.get_error_summary_for_phase(phase),
                was_cancelled=cancelled,
                is_complete=incomplete_reason is None,
                incomplete_reason=incomplete_reason,
                successful_request_count=phase_stats.success_records,
                error_request_count=phase_stats.error_records,
                branch_stats=self._latest_branch_stats
                if phase == CreditPhase.PROFILING
                else None,
                context_overflow_count=self._skipped_context_overflow_counts_by_phase.get(
                    phase, 0
                ),
                **self._truncation_early_end_counts(phase_stats),
                metric_duration_coverage=metric_duration_coverage,
                runtime_submission_invalid_reasons=_profile_metric_coverage_reasons(
                    fatal_errors
                ),
                phase_records=phase_records,
                pooled_spec_decode_acceptance_histogram=_pooled_spec_decode_histogram(
                    summary_ctx
                ),
            ),
            errors=error_results,
            fatal_errors=fatal_errors,
        )
        self.debug(lambda: f"Process records result: {result}")
        self.debug("Publishing ProcessRecordsResultMessage...")
        await self.publish(
            ProcessRecordsResultMessage(
                service_id=self.service_id,
                results=result,
            )
        )
        self.debug("ProcessRecordsResultMessage published")

        if self.run.cfg.gpu_telemetry_disabled:
            self.debug("GPU telemetry collection is disabled, skipping publish")
        else:
            try:
                self.debug("Starting _publish_telemetry_results...")
                await self._publish_telemetry_results(phase)
                self.debug("_publish_telemetry_results completed")
            except Exception as e:
                self.exception(f"Failed to publish telemetry results: {e!r}")

        accuracy_enabled = (
            self.run.cfg.accuracy is not None and self.run.cfg.accuracy.enabled
        )
        if accuracy_enabled and phase == CreditPhase.PROFILING:
            try:
                await self._publish_accuracy_results(phase)
            except Exception as e:
                self.exception(f"Failed to publish accuracy results: {e!r}")
        else:
            self.debug("Accuracy publish skipped (disabled or non-profiling phase)")

        # Publish the unified ProcessAllResultsMessage over the populated
        # accumulators. The per-stream result messages above remain the
        # shutdown trigger; this is supplementary.
        await self._publish_all_results(result)

        self.debug("_process_results completed, returning result")
        return result

    async def _process_telemetry_results(self) -> ProcessTelemetryResult:
        """Process telemetry results by exporting the accumulated telemetry data.

        Returns:
            ProcessTelemetryResult: Contains TelemetryExportData with pre-computed GPU telemetry stats and any errors encountered
        """
        self.debug("Processing telemetry results...")

        error_summary = [
            ErrorDetailsCount(error_details=error_details, count=count)
            for error_details, count in self._telemetry_state.error_counts.items()
        ]

        if not self._gpu_telemetry_accumulator:
            self.debug(
                "GPU telemetry accumulator not found, cannot process telemetry results"
            )
            return ProcessTelemetryResult(
                results=None,
            )

        # Get timing from profiling phase stats. Bound the aggregate window while
        # preserving the trailing scrape that often closes GPU counter deltas.
        # If start_ns/end_ns is None (no profiling phase), include all data.
        phase_stats = self._records_tracker.create_aggregate_stats_for_phase(
            CreditPhase.PROFILING
        )
        profiling_end_ns = (
            phase_stats.requests_end_ns + Environment.GPU.FINAL_SCRAPE_GRACE_NS
            if phase_stats.requests_end_ns is not None
            else None
        )
        telemetry_export_data = await self._gpu_telemetry_accumulator.export_results(
            ExportContext(
                start_ns=phase_stats.start_ns,
                end_ns=profiling_end_ns,
                phase=CreditPhase.PROFILING,
                error_summary=error_summary,
            )
        )

        return ProcessTelemetryResult(
            results=telemetry_export_data,
        )

    async def _publish_telemetry_results(self, phase: CreditPhase) -> None:
        """Publish telemetry results independently from inference results.

        Processes and publishes telemetry data via ProcessTelemetryResultMessage.
        Called at the end of _process_results to keep telemetry separate from
        inference metrics in the results pipeline.
        """
        telemetry_result = await self._process_telemetry_results()
        await self.publish(
            ProcessTelemetryResultMessage(
                service_id=self.service_id,
                telemetry_result=telemetry_result,
            )
        )

    async def _publish_accuracy_results(self, phase: CreditPhase) -> None:
        """Publish phase-scoped accuracy results on the dedicated accuracy channel.

        Mirrors ``_publish_telemetry_results``: exports the phase-scoped accuracy
        summary from the AccuracyAccumulator and publishes it independently from
        inference results.

        Exactly-once contract: this method only runs when accuracy is enabled and
        the phase is PROFILING. It attempts to publish exactly one
        ``ProcessAccuracyResultMessage``; the SystemController clears
        ``_should_wait_for_accuracy`` only on receipt of that message. A summary
        that fails to export still publishes a terminal ``results=None`` message so
        the gate is released. The publish itself is the only unrecoverable point:
        if the message bus raises here the gate cannot be released from this side.
        We log it at error level and return rather than re-raising -- propagating
        would skip the subsequent ``ProcessAllResultsMessage`` publish, and the
        caller already logs it. (Note: only the CANCEL path has a bounded wait on
        this gate; on normal completion an unreleased gate stalls shutdown, so this
        error log is the primary diagnostic for that case.)
        """
        summary: AccuracySummary | None = None
        if self._accuracy_accumulator is not None:
            try:
                summary = await self._accuracy_accumulator.export_results(
                    ExportContext(phase=phase)
                )
            except Exception as e:  # noqa: BLE001 - must still publish a terminal message
                self.exception(f"Accuracy summary export failed: {e!r}")
                summary = None
        try:
            await self.publish(
                ProcessAccuracyResultMessage(
                    service_id=self.service_id,
                    accuracy_result=ProcessAccuracyResult(results=summary),
                )
            )
        except Exception as e:  # noqa: BLE001
            self.error(
                "Failed to publish ProcessAccuracyResultMessage; the controller's "
                f"accuracy shutdown gate may not release: {e!r}"
            )


def main() -> None:
    """Main entry point for the records manager."""

    from aiperf.common.bootstrap import bootstrap_and_run_service
    from aiperf.plugin.enums import ServiceType

    bootstrap_and_run_service(ServiceType.RECORDS_MANAGER)


if __name__ == "__main__":
    main()
