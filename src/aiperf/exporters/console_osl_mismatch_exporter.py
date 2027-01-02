# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from rich.console import Console
from rich.panel import Panel

from aiperf.common.environment import Environment
from aiperf.common.mixins import AIPerfLoggerMixin
from aiperf.common.models import MetricResult
from aiperf.common.utils import is_truthy_flag
from aiperf.config.dataset.truncation import end_conversation_on_truncation_enabled
from aiperf.exporters.exporter_config import ExporterConfig
from aiperf.metrics.types.osl_mismatch_metrics import (
    OSLMismatchCountMetric,
    OSLMismatchDiffMetric,
    OSLMismatchFullLengthCountMetric,
)
from aiperf.metrics.types.request_count_metric import RequestCountMetric


class ConsoleOSLMismatchExporter(AIPerfLoggerMixin):
    """Display warning panel when actual output length differs significantly from requested OSL.

    This exporter checks if any requests have OSL mismatches exceeding the
    configured threshold and displays a prominent warning panel with:
    - Number and percentage of affected requests
    - Explanation of why this happens
    - Recommended actions to fix the issue
    """

    def __init__(self, exporter_config: ExporterConfig, **kwargs) -> None:
        super().__init__(**kwargs)
        self._results = exporter_config.results
        self._end_conversation_on_truncation = end_conversation_on_truncation_enabled(
            exporter_config.cfg.get_default_dataset()
        )
        self._ignore_eos = is_truthy_flag(
            exporter_config.cfg.endpoint.extra.get("ignore_eos")
        )
        self._pct_threshold = Environment.METRICS.OSL_MISMATCH_PCT_THRESHOLD
        self._max_token_threshold = Environment.METRICS.OSL_MISMATCH_MAX_TOKEN_THRESHOLD

    async def export(self, console: Console) -> None:
        """Export OSL mismatch warning to console if mismatches detected."""
        if self._results is None:
            self.debug("No results available, skipping output sequence length warning")
            return

        metric = self._get_mismatch_metric()
        if not metric or not metric.avg or metric.avg <= 0:
            self.debug(
                "No OSL mismatches detected, skipping output sequence length warning"
            )
            return

        mismatch_count = int(metric.avg)
        total_records = self._get_total_records()
        if not total_records:
            self.debug(
                "No valid records detected, skipping output sequence length warning"
            )
            return
        percentage = (mismatch_count / total_records) * 100
        avg_diff = self._get_avg_diff()

        panel = Panel(
            self._create_warning_text(
                mismatch_count,
                total_records,
                percentage,
                avg_diff,
                full_length_count=self._get_full_length_count(),
            ),
            title="Output Sequence Length Mismatch Warning",
            border_style="bold yellow",
            title_align="center",
            padding=(0, 2),
            expand=False,
        )

        console.print()
        console.print(panel)
        console.file.flush()

    def _get_mismatch_metric(self) -> MetricResult | None:
        """Extract the OSL mismatch count metric from results."""
        if self._results is None:
            return None
        return self._results.get(OSLMismatchCountMetric.tag)

    def _get_total_records(self) -> int:
        """Get the total number of valid records from results."""
        if self._results is None:
            return 0
        metric = self._results.get(RequestCountMetric.tag)
        return int(metric.avg) if metric and metric.avg else 0

    def _get_avg_diff(self) -> float | None:
        """Get the average OSL mismatch diff percentage from results."""
        if self._results is None:
            return None
        metric = self._results.get(OSLMismatchDiffMetric.tag)
        return metric.avg if metric else None

    def _get_full_length_count(self) -> int | None:
        """Get the number of mismatches where the server generated the full length.

        None means that no mismatched request reported usage to compare against.
        """
        if self._results is None:
            return None
        metric = self._results.get(OSLMismatchFullLengthCountMetric.tag)
        return int(metric.avg) if metric and metric.avg is not None else None

    def _create_why_text(
        self, mismatch_count: int, full_length_count: int | None
    ) -> str:
        stopped_early = "Server hit EOS token before reaching requested output length."
        if not full_length_count:
            return stopped_early

        # The count is only `usage.completion_tokens >= requested_osl`. That is
        # true both when the client count disagrees with the server and when a
        # longer reply's client and server counts agree, so the warning must
        # not claim a re-encoding discrepancy.
        reached = "Server usage reached or exceeded the requested output length."
        if full_length_count >= mismatch_count:
            return reached
        return (
            f"{stopped_early}\nFor {full_length_count:,} of these requests, "
            "server usage instead reached or exceeded the requested output length."
        )

    def _create_ignore_eos_option(
        self, mismatch_count: int, full_length_count: int | None
    ) -> str:
        if self._end_conversation_on_truncation:
            return (
                "  - [dim]--extra-inputs ignore_eos:true is not suggested: with "
                "--end-conversation-on-truncation on, it would end every conversation "
                "after its first turn[/dim]\n"
            )
        # Issue #1870 drops the tip only when every mismatch reached full
        # length and ignore_eos is already set. Early-stop and mixed runs keep
        # the existing fix list.
        every_mismatch_reached = (
            full_length_count is not None and full_length_count >= mismatch_count
        )
        if self._ignore_eos and every_mismatch_reached:
            return ""
        return (
            "  - [green]--extra-inputs ignore_eos:true[/green] - Generate until "
            "max_tokens (vLLM, TensorRT-LLM)\n"
        )

    def _create_warning_text(
        self,
        mismatch_count: int,
        total_records: int,
        percentage: float,
        avg_diff: float | None,
        *,
        full_length_count: int | None = None,
    ) -> str:
        """Create the formatted warning text with details and recommendations."""
        avg_diff_str = f"{avg_diff:.1f}%" if avg_diff is not None else "N/A"
        return f"""\
[bold]{mismatch_count:,} of {total_records:,} requests ({percentage:.1f}%) have output length differing from requested by more than the threshold.[/bold]
[bold]Threshold (tokens):[/bold] min(requested x {self._pct_threshold:g}%, {self._max_token_threshold})
[bold]Average mismatch:[/bold] {avg_diff_str}

[bold]Why:[/bold] {self._create_why_text(mismatch_count, full_length_count)}

[bold]Fix Options:[/bold]
{self._create_ignore_eos_option(mismatch_count, full_length_count)}\
  - [green]--extra-inputs min_tokens:<N>[/green] - Set minimum output length (vLLM, TensorRT-LLM, SGLang)
  - [green]--use-server-token-count[/green] - Use server-reported token counts if tokenizer mismatch suspected

[bold]Diagnostics:[/bold]
  - Review [cyan]profile_export.jsonl[/cyan] -> [cyan]osl_mismatch_diff_pct[/cyan] for per-request values
  - Adjust: [green]AIPERF_METRICS_OSL_MISMATCH_PCT_THRESHOLD={self._pct_threshold:g}[/green]
  - Adjust: [green]AIPERF_METRICS_OSL_MISMATCH_MAX_TOKEN_THRESHOLD={self._max_token_threshold}[/green]\
"""
