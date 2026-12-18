# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from aiperf.accuracy.models import (
    ACCURACY_METRIC_PREFIX,
    ACCURACY_OVERALL_TAG,
    ACCURACY_TASK_TAG_PREFIX,
    ACCURACY_UNPARSED_TAG,
    ACCURACY_UNPARSED_TASK_TAG_PREFIX,
)
from aiperf.common.exceptions import ConsoleExporterDisabled
from aiperf.common.mixins import AIPerfLoggerMixin
from aiperf.exporters.console_table_fit import build_tables_to_fit, min_table_width
from aiperf.exporters.exporter_config import ExporterConfig

if TYPE_CHECKING:
    from rich.console import Console


class AccuracyConsoleExporter(AIPerfLoggerMixin):
    """Console exporter for accuracy benchmarking results.

    Renders a Rich table with per-task accuracy breakdown and overall score.
    """

    def __init__(self, exporter_config: ExporterConfig, **kwargs: Any) -> None:
        accuracy_cfg = exporter_config.cfg.accuracy
        if accuracy_cfg is None or not accuracy_cfg.enabled:
            raise ConsoleExporterDisabled(
                "Accuracy console exporter is disabled: accuracy mode is not enabled"
            )

        super().__init__(**kwargs)
        self.exporter_config = exporter_config

    async def export(self, console: Console) -> None:
        """Render accuracy results as a Rich table to the given console.

        Prints a per-task breakdown (correct / total / accuracy%) followed by an
        OVERALL row. Does nothing if no ``accuracy.*`` metrics are present in
        ``exporter_config.results``.
        """
        from rich.table import Table

        results = self.exporter_config.results
        if results is None or results.records is None:
            return

        accuracy_metrics = [
            r for r in results.records if r.tag.startswith(ACCURACY_METRIC_PREFIX)
        ]
        if not accuracy_metrics:
            return

        overall = next(
            (m for m in accuracy_metrics if m.tag == ACCURACY_OVERALL_TAG), None
        )
        task_metrics = [
            m for m in accuracy_metrics if m.tag.startswith(ACCURACY_TASK_TAG_PREFIX)
        ]
        unparsed_overall = next(
            (m for m in accuracy_metrics if m.tag == ACCURACY_UNPARSED_TAG), None
        )
        unparsed_by_task: dict[str, int] = {
            m.tag.removeprefix(ACCURACY_UNPARSED_TASK_TAG_PREFIX): int(m.sum or 0)
            for m in accuracy_metrics
            if m.tag.startswith(ACCURACY_UNPARSED_TASK_TAG_PREFIX)
        }

        columns = {"Correct": "", "Total": "", "Unparsed": "yellow", "Accuracy": "bold"}

        def build_table(selected: Sequence[str]) -> Table:
            table = Table(title="Accuracy Benchmark Results", show_lines=True)
            table.add_column("Task", style="cyan", overflow="fold")
            for column in selected:
                table.add_column(
                    column, justify="right", style=columns[column], no_wrap=True
                )

            for metric in task_metrics:
                task = metric.tag.removeprefix(ACCURACY_TASK_TAG_PREFIX)
                values = {
                    "Correct": str(metric.sum or 0),
                    "Total": str(metric.count or 0),
                    "Unparsed": str(unparsed_by_task.get(task, 0)),
                    "Accuracy": f"{metric.current:.2%}"
                    if metric.current is not None
                    else "N/A",
                }
                table.add_row(task, *(values[key] for key in selected))

            if overall:
                accuracy = (
                    f"{overall.current:.2%}" if overall.current is not None else "N/A"
                )
                values = {
                    "Correct": str(overall.sum or 0),
                    "Total": str(overall.count or 0),
                    "Unparsed": str(
                        int(unparsed_overall.sum or 0) if unparsed_overall else 0
                    ),
                    "Accuracy": f"[bold green]{accuracy}[/bold green]",
                }
                table.add_row(
                    "[bold]OVERALL[/bold]",
                    *(values[key] for key in selected),
                    style="on dark_green",
                )
            return table

        console.print()
        for table in build_tables_to_fit(console, tuple(columns), build_table):
            # Restore the original Task spacing only when it leaves room for every value.
            task_column = table.columns[0]
            task_column.min_width = 30
            if min_table_width(console, table) > console.width:
                task_column.min_width = None
            console.print(table)

        self._maybe_warn_all_unparsed(console, overall, unparsed_overall)

    def _maybe_warn_all_unparsed(
        self,
        console: Console,
        overall: Any,
        unparsed_overall: Any,
    ) -> None:
        """Loud-but-actionable diagnostic for the "accuracy=0 because the server, not the model" case.

        Triggers when every task reports 100% unparsed responses — almost
        always a mock server or misconfigured endpoint, not an accuracy
        problem. Does not gate on overall_total so it fires on tiny smoke
        runs.
        """
        if not (
            overall
            and overall.count
            and unparsed_overall
            and unparsed_overall.sum is not None
            and unparsed_overall.count
            and int(unparsed_overall.sum) >= int(unparsed_overall.count)
        ):
            return
        # Console-only diagnostic: export() legitimately runs once per target
        # console (fixed-width recording pass + live terminal pass), so it
        # must not carry side effects beyond the passed console.
        console.print(
            "[bold yellow]Warning:[/bold yellow] every accuracy "
            "response was unparsed (accuracy=0). The grader could "
            "not extract an answer from any model output. Verify "
            "the inference server returns valid completions for "
            "this benchmark before trusting the accuracy CSV."
        )
