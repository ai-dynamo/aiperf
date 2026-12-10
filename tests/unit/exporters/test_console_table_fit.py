# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Stats tables on terminals narrower than the table.

Rich shrinks a table that does not fit and cuts cells with an ellipsis, so
`18,264.36` would print as `18,264…`. These tests pin that every number is
printed whole and no line is wider than the console.
"""

import io
from collections.abc import Sequence

import pytest
from rich.console import Group, RenderableType
from rich.table import Table

from aiperf.common.models import MetricResult, ProfileResults, TelemetryExportData
from aiperf.config.flags.cli_config import CLIConfig
from aiperf.exporters.console_metrics_exporter import ConsoleMetricsExporter
from aiperf.exporters.console_table_fit import build_tables_to_fit, min_table_width
from aiperf.exporters.gpu_telemetry_console_exporter import (
    GPUTelemetryConsoleExporter,
)
from aiperf.plugin.enums import EndpointType
from tests.harness import fixed_console
from tests.unit.exporters.conftest import make_exporter_config

STAT_KEYS = ("avg", "min", "max", "p99", "p90", "p50", "std")
WIDE_VALUES = {
    "avg": 12544.37,
    "min": 3311.80,
    "max": 18264.36,
    "p99": 18011.12,
    "p90": 15233.08,
    "p50": 12480.65,
    "std": 2112.93,
}


def _build(stat_keys: Sequence[str]) -> Table:
    table = Table(title="Title")
    table.add_column("Metric", justify="right")
    for key in stat_keys:
        table.add_column(key, justify="right", no_wrap=True)
    table.add_row(
        "Request Latency (ms)", *(f"{WIDE_VALUES[k]:,.2f}" for k in stat_keys)
    )
    return table


def _render(width: int, renderable: RenderableType) -> str:
    console = fixed_console(width, record=True, file=io.StringIO())
    console.print(renderable)
    return console.export_text()


def _assert_fits_and_complete(text: str, width: int) -> None:
    assert max(len(line) for line in text.splitlines()) <= width
    assert "…" not in text
    for key, value in WIDE_VALUES.items():
        assert key in text
        assert f"{value:,.2f}" in text


class TestBuildTablesToFit:
    def test_keeps_single_table_when_it_fits(self) -> None:
        console = fixed_console(140)
        tables = build_tables_to_fit(console, STAT_KEYS, _build)
        assert len(tables) == 1
        assert [c.header for c in tables[0].columns] == ["Metric", *STAT_KEYS]

    @pytest.mark.parametrize("width", [60, 80])
    def test_splits_stat_columns_instead_of_truncating(self, width: int) -> None:
        console = fixed_console(width)
        assert min_table_width(console, _build(STAT_KEYS)) > width

        tables = build_tables_to_fit(console, STAT_KEYS, _build)

        assert len(tables) > 1
        # Every stat column appears exactly once, in order, each next to the
        # label column; only the first table keeps the title.
        stat_headers = [c.header for t in tables for c in t.columns[1:]]
        assert stat_headers == list(STAT_KEYS)
        assert all(t.columns[0].header == "Metric" for t in tables)
        assert tables[0].title == "Title"
        assert all(t.title is None for t in tables[1:])
        _assert_fits_and_complete(_render(width, Group(*tables)), width)


class TestConsoleMetricsExporterNarrowConsole:
    @pytest.fixture
    def exporter(self) -> ConsoleMetricsExporter:
        record = MetricResult(
            tag="request_latency", header="Request Latency", unit="ms", **WIDE_VALUES
        )
        config = make_exporter_config(
            results=ProfileResults(records=[record], start_ns=0, end_ns=0, completed=0),
            cli_config=CLIConfig(
                endpoint_type=EndpointType.CHAT,
                streaming=True,
                model_names=["test-model"],
            ),
            telemetry_results=None,
        )
        return ConsoleMetricsExporter(config)

    @pytest.mark.parametrize("width", [60, 80])
    def test_narrow_console_prints_every_value_whole(
        self, exporter: ConsoleMetricsExporter, width: int
    ) -> None:
        console = fixed_console(width, record=True, file=io.StringIO())
        renderable = exporter.get_renderable(exporter._results.records, console)
        console.print(renderable)
        _assert_fits_and_complete(console.export_text(), width)

    @pytest.mark.parametrize("width", [60, 80, 96, 140])
    def test_mixed_width_rows_print_every_value_whole(self, width: int) -> None:
        # A table that fits by Rich's minimum width can still have a stat
        # column shrunk (`58,011.12` -> `58,011.…`) unless the stat columns are
        # no_wrap, which leaves only the Metric column to wrap.
        records = [
            MetricResult(
                tag="request_latency",
                header="Request Latency",
                unit="ms",
                avg=10000.0,
                min=1.0,
                max=1000000.0,
                p99=1000000.0,
                p90=58011.12,
                p50=12112.93,
                std=4.0,
            ),
            MetricResult(
                tag="output_sequence_length",
                header="Output Sequence Length",
                unit="tokens",
                avg=58011.12,
                min=12112.93,
                max=58011.12,
                p99=58011.12,
                p90=12112.93,
                p50=58011.12,
                std=12112.93,
            ),
        ]
        config = make_exporter_config(
            results=ProfileResults(records=records, start_ns=0, end_ns=0, completed=0),
            cli_config=CLIConfig(
                endpoint_type=EndpointType.CHAT,
                streaming=True,
                model_names=["test-model"],
            ),
            telemetry_results=None,
        )
        exporter = ConsoleMetricsExporter(config)
        console = fixed_console(width, record=True, file=io.StringIO())
        console.print(exporter.get_renderable(records, console))
        text = console.export_text()

        assert max(len(line) for line in text.splitlines()) <= width
        assert "…" not in text
        for value in ("1,000,000.00", "58,011.12", "12,112.93", "10,000.00"):
            assert value in text

    def test_wide_console_keeps_one_table(
        self, exporter: ConsoleMetricsExporter
    ) -> None:
        console = fixed_console(140)
        renderable = exporter.get_renderable(exporter._results.records, console)
        assert isinstance(renderable, Table)


class TestGPUTelemetryConsoleExporterNarrowConsole:
    @pytest.fixture
    def exporter(
        self, sample_telemetry_results: TelemetryExportData
    ) -> GPUTelemetryConsoleExporter:
        config = make_exporter_config(
            results=ProfileResults(records=[], start_ns=0, end_ns=0, completed=0),
            cli_config=CLIConfig(
                endpoint_type=EndpointType.CHAT,
                streaming=True,
                model_names=["test-model"],
                gpu_telemetry=["http://localhost:9400/metrics"],
            ),
            telemetry_results=sample_telemetry_results,
        )
        return GPUTelemetryConsoleExporter(config)

    @staticmethod
    def _stat_headers(text: str) -> list[list[str]]:
        """Stat column names of each rendered table header row, in order."""
        return [
            [cell.strip() for cell in line.strip("┃").split("┃")][1:]
            for line in text.splitlines()
            if line.startswith("┃")
        ]

    @pytest.mark.parametrize("width", [60, 80])
    async def test_narrow_console_splits_gpu_tables_without_truncating(
        self, exporter: GPUTelemetryConsoleExporter, width: int
    ) -> None:
        console = fixed_console(width, record=True, file=io.StringIO())
        await exporter.export(console)
        text = console.export_text()

        assert max(len(line) for line in text.splitlines()) <= width
        assert "…" not in text
        # The energy row carries the widest values of the fixture.
        for value in ("1,200.00", "1,100.00", "1,600.00", "1,580.00", "1,500.00"):
            assert value in text
        headers = self._stat_headers(text)
        assert len(headers) > 3  # three GPUs, each split into several tables
        keys = GPUTelemetryConsoleExporter.STAT_COLUMN_KEYS
        flat = [key for header in headers for key in header]
        assert flat == keys * (len(flat) // len(keys))

    async def test_wide_console_keeps_one_table_per_gpu(
        self, exporter: GPUTelemetryConsoleExporter
    ) -> None:
        console = fixed_console(140, record=True, file=io.StringIO())
        await exporter.export(console)
        headers = self._stat_headers(console.export_text())
        assert headers == [GPUTelemetryConsoleExporter.STAT_COLUMN_KEYS] * 3
