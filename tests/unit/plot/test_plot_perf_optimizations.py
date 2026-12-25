# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for lazy derived ICL stats and batched PNG export."""

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import plotly.graph_objects as go
import pytest
from kaleido.errors import BrowserFailedError, JavascriptError
from pytest import param

from aiperf.common.models.record_models import (
    MetricRecordInfo,
    MetricRecordMetadata,
    MetricValue,
)
from aiperf.plot.core.data_loader import DataLoader, RunData, RunMetadata
from aiperf.plot.core.plot_specs import DataSource, MetricSpec, PlotSpec, PlotType
from aiperf.plot.exporters.png.base import _PNG_EXPORT_BATCH_SIZE, BasePNGExporter
from aiperf.plot.exporters.png.multi_run import MultiRunPNGExporter
from aiperf.plot.exporters.png.single_run import SingleRunPNGExporter
from aiperf.plot.plot_controller import PlotController


class _DummyPNGExporter(BasePNGExporter):
    """Concrete BasePNGExporter subclass for unit testing."""

    def export(self, *args: object, **kwargs: object) -> list[Path]:
        return []


def _make_record() -> MetricRecordInfo:
    return MetricRecordInfo(
        metadata=MetricRecordMetadata(
            benchmark_phase="profiling",
            session_num=0,
            x_request_id="req-1",
            x_correlation_id="corr-1",
            request_start_ns=100,
            request_end_ns=200,
            worker_id="w-1",
            record_processor_id="rp-1",
        ),
        metrics={
            "time_to_first_token": MetricValue(value=12.5, unit="ms"),
            "inter_chunk_latency": MetricValue(value=[10.0, 20.0, 30.0], unit="ms"),
        },
    )


def _make_specs(names: list[str], source: DataSource) -> list[PlotSpec]:
    return [
        PlotSpec(
            name=name,
            filename=f"{name}.png",
            plot_type=PlotType.SCATTER,
            metrics=[
                MetricSpec(
                    name="time_to_first_token",
                    source=source,
                    axis="y",
                )
            ],
        )
        for name in names
    ]


def _make_single_run(tmp_path: Path) -> RunData:
    return RunData(
        metadata=RunMetadata(run_name="r1", run_path=tmp_path),
        requests=pd.DataFrame({"time_to_first_token": [1.0, 2.0]}),
        aggregated={"time_to_first_token": {"unit": "ms", "avg": 1.5}},
    )


def test_convert_to_flat_dict_skips_derived_icl_stats_when_disabled() -> None:
    """Disabling derived ICL stats omits inter_chunk_latency_* columns while keeping others."""
    loader = DataLoader()
    record = _make_record()

    with_stats = loader._convert_to_flat_dict(record, compute_derived_icl_stats=True)
    without_stats = loader._convert_to_flat_dict(
        record, compute_derived_icl_stats=False
    )

    assert "inter_chunk_latency_avg" in with_stats
    assert without_stats == {
        key: value
        for key, value in with_stats.items()
        if not key.startswith("inter_chunk_latency_")
    }


def test_load_run_forwards_compute_derived_icl_stats(tmp_path: Path) -> None:
    """End-to-end load_run forwards compute_derived_icl_stats to JSONL loading."""
    record = _make_record()
    (tmp_path / "profile_export.jsonl").write_text(
        record.model_dump_json() + "\n", encoding="utf-8"
    )
    (tmp_path / "profile_export_aiperf.json").write_text(
        '{"time_to_first_token": {"unit": "ms", "avg": 12.5}}', encoding="utf-8"
    )

    loader = DataLoader()
    run_with = loader.load_run(tmp_path, compute_derived_icl_stats=True)
    run_without = loader.load_run(tmp_path, compute_derived_icl_stats=False)

    assert run_with.requests is not None
    assert run_without.requests is not None
    assert "inter_chunk_latency_p95" in run_with.requests.columns
    derived = run_with.requests.filter(regex="^inter_chunk_latency_").columns
    pd.testing.assert_frame_equal(
        run_without.requests, run_with.requests.drop(columns=derived)
    )


@pytest.mark.parametrize(
    ("spec", "expected_flag"),
    [
        param(
            PlotSpec(
                name="ttft",
                plot_type=PlotType.SCATTER,
                metrics=[
                    MetricSpec(
                        name="time_to_first_token",
                        source=DataSource.REQUESTS,
                        axis="y",
                    )
                ],
            ),
            False,
            id="unrelated-metric",
        ),
        param(
            PlotSpec(
                name="icl-derived",
                plot_type=PlotType.SCATTER,
                metrics=[
                    MetricSpec(
                        name="inter_chunk_latency_p95",
                        source=DataSource.REQUESTS,
                        axis="y",
                    )
                ],
            ),
            True,
            id="derived-metric",
        ),
        param(
            PlotSpec(
                name="icl-base",
                plot_type=PlotType.SCATTER,
                metrics=[
                    MetricSpec(
                        name="inter_chunk_latency",
                        stat="p95",
                        source=DataSource.REQUESTS,
                        axis="y",
                    )
                ],
            ),
            True,
            id="base-metric-shortcut",
        ),
        param(
            PlotSpec(
                name="icl-supplementary",
                plot_type=PlotType.DUAL_AXIS,
                metrics=[
                    MetricSpec(
                        name="time_to_first_token",
                        source=DataSource.REQUESTS,
                        axis="y",
                    )
                ],
                supplementary_col="inter_chunk_latency_p95",
            ),
            True,
            id="supplementary-col",
        ),
        param(
            PlotSpec(
                name="icl-label-by",
                plot_type=PlotType.SCATTER,
                metrics=[
                    MetricSpec(
                        name="time_to_first_token",
                        source=DataSource.REQUESTS,
                        axis="y",
                    )
                ],
                label_by="inter_chunk_latency_avg",
            ),
            True,
            id="label-by",
        ),
        param(
            PlotSpec(
                name="icl-group-by",
                plot_type=PlotType.SCATTER,
                metrics=[
                    MetricSpec(
                        name="time_to_first_token",
                        source=DataSource.REQUESTS,
                        axis="y",
                    )
                ],
                group_by="inter_chunk_latency_std",
            ),
            True,
            id="group-by",
        ),
    ],
)  # fmt: skip
def test_plot_controller_requests_derived_icl_stats_only_when_needed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    spec: PlotSpec,
    expected_flag: bool,
) -> None:
    """PlotController passes compute_derived_icl_stats based on all spec column refs."""
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    plot_config = MagicMock()
    plot_config.get_single_run_plot_specs.return_value = [spec]
    controller = PlotController(
        paths=[tmp_path],
        output_dir=tmp_path / "out",
    )
    controller.plot_config = plot_config
    captured: dict[str, bool] = {}

    def fake_load_run(
        run_path: Path,
        load_per_request_data: bool = True,
        *,
        compute_derived_icl_stats: bool = True,
    ) -> MagicMock:
        captured["compute_derived_icl_stats"] = compute_derived_icl_stats
        return MagicMock()

    monkeypatch.setattr(controller.loader, "load_run", fake_load_run)
    monkeypatch.setattr(controller.loader, "get_available_metrics", lambda _: {})
    monkeypatch.setattr(
        "aiperf.plot.plot_controller.SingleRunPNGExporter.export",
        lambda self, *args, **kwargs: [],
    )

    controller._export_single_run_plots(tmp_path)
    assert captured["compute_derived_icl_stats"] is expected_flag


@pytest.mark.parametrize(
    "exporter_kind",
    [
        param("single", id="single-run"),
        param("multi", id="multi-run"),
    ],
)  # fmt: skip
def test_real_exporters_flush_incrementally_in_bounded_batches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exporter_kind: str,
) -> None:
    """Both real exporters flush the first batch of 8 before creating figure #9."""
    events: list[str] = []
    batch_sizes: list[int] = []
    total_specs = _PNG_EXPORT_BATCH_SIZE + 3

    def fake_create_plot(self: object, spec: PlotSpec, *args: object) -> go.Figure:
        events.append(f"create:{spec.name}")
        return go.Figure()

    def fake_write_images(
        figs: list[go.Figure], files: list[str], **kwargs: object
    ) -> None:
        batch_sizes.append(len(figs))
        events.append(f"write:{len(figs)}")
        for f in files:
            Path(f).write_bytes(b"png")

    monkeypatch.setattr("plotly.io.write_images", fake_write_images)
    run = _make_single_run(tmp_path)
    names = [f"p{i}" for i in range(total_specs)]

    if exporter_kind == "single":
        monkeypatch.setattr(
            SingleRunPNGExporter, "_create_plot_from_spec", fake_create_plot
        )
        specs = _make_specs(names, DataSource.REQUESTS)
        generated = SingleRunPNGExporter(tmp_path).export(run, {}, specs)
    else:
        monkeypatch.setattr(
            MultiRunPNGExporter, "_create_plot_from_spec", fake_create_plot
        )
        specs = _make_specs(names, DataSource.AGGREGATED)
        generated = MultiRunPNGExporter(tmp_path).export([run], {}, specs)

    assert len(generated) == total_specs
    assert batch_sizes == [_PNG_EXPORT_BATCH_SIZE, 3]
    first_write_idx = events.index(f"write:{_PNG_EXPORT_BATCH_SIZE}")
    ninth_create_idx = events.index(f"create:p{_PNG_EXPORT_BATCH_SIZE}")
    assert first_write_idx < ninth_create_idx
    assert (tmp_path / "summary.txt").exists()


def test_export_chunk_single_item_routes_directly_to_export_figure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A 1-item chunk uses _export_figure directly and never invokes write_images."""
    write_images_mock = MagicMock()
    monkeypatch.setattr("plotly.io.write_images", write_images_mock)

    exporter = _DummyPNGExporter(tmp_path)
    generated = exporter._export_chunk([("solo", go.Figure(), tmp_path / "solo.png")])

    assert generated == [tmp_path / "solo.png"]
    assert (tmp_path / "solo.png").exists()
    write_images_mock.assert_not_called()


@pytest.mark.parametrize(
    ("batch_exc", "single_exc"),
    [
        param(
            ValueError("transient batch failure"),
            ValueError("bad single figure"),
            id="value-error",
        ),
        param(
            asyncio.CancelledError(),
            asyncio.CancelledError(),
            id="kaleido-cancelled-error-both-batch-and-single",
        ),
    ],
)  # fmt: skip
def test_export_chunk_falls_back_per_plot_and_isolates_single_cancellations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    batch_exc: BaseException,
    single_exc: BaseException,
) -> None:
    """Both batch and per-plot CancelledError/Exception failures isolate the bad plot."""

    def failing_batch(*args: object, **kwargs: object) -> None:
        raise batch_exc

    monkeypatch.setattr("plotly.io.write_images", failing_batch)

    exporter = _DummyPNGExporter(tmp_path)
    bad_fig = go.Figure()
    good_fig = go.Figure()
    monkeypatch.setattr(bad_fig, "write_image", MagicMock(side_effect=single_exc))

    # Bad figure comes FIRST to verify subsequent valid sibling still exports.
    generated = exporter._export_chunk(
        [
            ("bad", bad_fig, tmp_path / "bad.png"),
            ("good", good_fig, tmp_path / "good.png"),
        ]
    )

    assert generated == [tmp_path / "good.png"]
    assert (tmp_path / "good.png").exists()
    assert not (tmp_path / "bad.png").exists()


def test_export_chunk_rejects_existing_directory_destination_in_multi_plot_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Existing directories are rejected before write_images while valid siblings batch."""
    dir_target = tmp_path / "exists.png"
    dir_target.mkdir()
    good1 = tmp_path / "good1.png"
    good2 = tmp_path / "good2.png"

    batch_files: list[list[str]] = []

    def spy_write_images(
        figs: list[go.Figure], files: list[str], **kwargs: object
    ) -> None:
        batch_files.append(list(files))
        for f in files:
            Path(f).write_bytes(b"png")

    monkeypatch.setattr("plotly.io.write_images", spy_write_images)

    exporter = _DummyPNGExporter(tmp_path)
    errors: list[str] = []
    monkeypatch.setattr(exporter, "error", errors.append)

    generated = exporter._export_chunk(
        [
            ("dir_plot", go.Figure(), dir_target),
            ("good1", go.Figure(), good1),
            ("good2", go.Figure(), good2),
        ]
    )

    assert generated == [good1, good2]
    assert len(batch_files) == 1
    assert len(batch_files[0]) == 2
    assert good1.exists()
    assert good2.exists()
    assert len(errors) == 1
    assert "dir_plot" in errors[0]
    assert list(dir_target.iterdir()) == []


@pytest.mark.parametrize(
    ("exporter_kind", "total_valid"),
    [
        param("single", 3, id="single-partial-batch"),
        param("single", _PNG_EXPORT_BATCH_SIZE + 2, id="single-multi-batch"),
        param("multi", 3, id="multi-partial-batch"),
        param("multi", _PNG_EXPORT_BATCH_SIZE + 2, id="multi-multi-batch"),
    ],
)  # fmt: skip
def test_invalid_oserror_destination_does_not_abort_sibling_exports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exporter_kind: str,
    total_valid: int,
) -> None:
    """An OSError-raising destination (e.g. ENAMETOOLONG) never aborts valid siblings."""
    bad_name = "x" * 260
    names = [bad_name, *(f"valid_{i}" for i in range(total_valid))]
    run = _make_single_run(tmp_path)

    if exporter_kind == "single":
        monkeypatch.setattr(
            SingleRunPNGExporter,
            "_create_plot_from_spec",
            lambda self, spec, *args: go.Figure(),
        )
        specs = _make_specs(names, DataSource.REQUESTS)
        generated = SingleRunPNGExporter(tmp_path).export(run, {}, specs)
    else:
        monkeypatch.setattr(
            MultiRunPNGExporter,
            "_create_plot_from_spec",
            lambda self, spec, *args: go.Figure(),
        )
        specs = _make_specs(names, DataSource.AGGREGATED)
        generated = MultiRunPNGExporter(tmp_path).export([run], {}, specs)

    assert len(generated) == total_valid
    assert all(p.exists() for p in generated)
    assert (tmp_path / "summary.txt").exists()


def test_export_chunk_windows_arm_logs_without_calling_write_images(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Windows-on-ARM aborts batch export before invoking write_images or fallback."""
    monkeypatch.setattr("aiperf.plot.exporters.png.base.IS_WINDOWS_ARM", True)
    write_images_mock = MagicMock()
    monkeypatch.setattr("plotly.io.write_images", write_images_mock)

    exporter = _DummyPNGExporter(tmp_path)
    errors: list[str] = []
    monkeypatch.setattr(exporter, "error", errors.append)

    generated = exporter._export_chunk(
        [
            ("p0", go.Figure(), tmp_path / "p0.png"),
            ("p1", go.Figure(), tmp_path / "p1.png"),
        ]
    )

    assert generated == []
    write_images_mock.assert_not_called()
    assert len(errors) == 2
    assert all("Windows-on-ARM" in msg for msg in errors)


@pytest.mark.parametrize(
    ("arm64", "not_found", "start_failure", "expected_phrase"),
    [
        param(True, True, False, "Chrome or Chromium", id="arm64-browser-not-found"),
        param(True, False, True, "could not start", id="arm64-browser-start-failure"),
        param(False, True, False, "kaleido boom", id="non-arm-browser-not-found"),
    ],
)  # fmt: skip
def test_export_chunk_fatal_browser_errors_skip_per_plot_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    arm64: bool,
    not_found: bool,
    start_failure: bool,
    expected_phrase: str,
) -> None:
    """Fatal missing-browser and Linux ARM64 browser errors skip per-plot retries."""
    monkeypatch.setattr("aiperf.plot.exporters.png.base.is_linux_arm64", lambda: arm64)
    monkeypatch.setattr(
        "aiperf.plot.exporters.png.base.is_browser_not_found", lambda _: not_found
    )
    monkeypatch.setattr(
        "aiperf.plot.exporters.png.base.is_browser_start_failure",
        lambda _: start_failure,
    )
    monkeypatch.setattr(
        "plotly.io.write_images", MagicMock(side_effect=RuntimeError("kaleido boom"))
    )

    exporter = _DummyPNGExporter(tmp_path)
    errors: list[str] = []
    monkeypatch.setattr(exporter, "error", errors.append)
    fig0, fig1 = go.Figure(), go.Figure()
    spy0, spy1 = MagicMock(), MagicMock()
    monkeypatch.setattr(fig0, "write_image", spy0)
    monkeypatch.setattr(fig1, "write_image", spy1)

    generated = exporter._export_chunk(
        [
            ("p0", fig0, tmp_path / "p0.png"),
            ("p1", fig1, tmp_path / "p1.png"),
        ]
    )

    assert generated == []
    spy0.assert_not_called()
    spy1.assert_not_called()
    assert len(errors) == 2
    assert all(expected_phrase in msg for msg in errors)


def test_export_chunk_transient_browser_start_failure_recovers_per_plot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A transient non-ARM browser start failure recovers via per-plot fallback."""
    monkeypatch.setattr("aiperf.plot.exporters.png.base.is_linux_arm64", lambda: False)
    monkeypatch.setattr(
        "aiperf.plot.exporters.png.base.is_browser_not_found", lambda _: False
    )
    monkeypatch.setattr(
        "aiperf.plot.exporters.png.base.is_browser_start_failure", lambda _: True
    )
    monkeypatch.setattr(
        "plotly.io.write_images",
        MagicMock(side_effect=RuntimeError("transient browser start")),
    )

    exporter = _DummyPNGExporter(tmp_path)
    generated = exporter._export_chunk(
        [
            ("p0", go.Figure(), tmp_path / "p0.png"),
            ("p1", go.Figure(), tmp_path / "p1.png"),
        ]
    )

    assert generated == [tmp_path / "p0.png", tmp_path / "p1.png"]
    assert all(p.exists() for p in generated)


def test_export_chunk_persistent_browser_start_failure_stops_early(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A persistent non-ARM browser start failure stops after the first retry."""
    monkeypatch.setattr("aiperf.plot.exporters.png.base.is_linux_arm64", lambda: False)
    monkeypatch.setattr(
        "aiperf.plot.exporters.png.base.is_browser_not_found", lambda _: False
    )
    monkeypatch.setattr(
        "aiperf.plot.exporters.png.base.is_browser_start_failure", lambda _: True
    )
    monkeypatch.setattr(
        "plotly.io.write_images",
        MagicMock(side_effect=RuntimeError("browser crashed on start")),
    )

    exporter = _DummyPNGExporter(tmp_path)
    errors: list[str] = []
    monkeypatch.setattr(exporter, "error", errors.append)
    fig0, fig1 = go.Figure(), go.Figure()
    spy0 = MagicMock(side_effect=RuntimeError("browser still cannot start"))
    spy1 = MagicMock()
    monkeypatch.setattr(fig0, "write_image", spy0)
    monkeypatch.setattr(fig1, "write_image", spy1)

    generated = exporter._export_chunk(
        [
            ("p0", fig0, tmp_path / "p0.png"),
            ("p1", fig1, tmp_path / "p1.png"),
        ]
    )

    assert generated == []
    spy0.assert_called_once()
    spy1.assert_not_called()
    assert len(errors) == 2
    assert "p0" in errors[0]
    assert "p1" in errors[1]


def test_export_chunk_unrelated_retry_error_not_misclassified_as_browser_start_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fallback runs outside except: so batch BrowserFailedError __context__ does not taint retries."""
    monkeypatch.setattr("aiperf.plot.exporters.png.base.is_linux_arm64", lambda: False)
    monkeypatch.setattr(
        "plotly.io.write_images",
        MagicMock(side_effect=BrowserFailedError("transient start error")),
    )

    exporter = _DummyPNGExporter(tmp_path)
    bad_fig = go.Figure()
    transient_fig = go.Figure()
    good_fig = go.Figure()
    monkeypatch.setattr(
        bad_fig,
        "write_image",
        MagicMock(side_effect=JavascriptError("bad figure spec")),
    )
    monkeypatch.setattr(
        transient_fig,
        "write_image",
        MagicMock(side_effect=BrowserFailedError("intermittent failure")),
    )

    generated = exporter._export_chunk(
        [
            ("bad", bad_fig, tmp_path / "bad.png"),
            ("transient", transient_fig, tmp_path / "transient.png"),
            ("good", good_fig, tmp_path / "good.png"),
        ]
    )

    assert generated == [tmp_path / "good.png"]
    assert (tmp_path / "good.png").exists()
    assert not (tmp_path / "bad.png").exists()


@pytest.mark.parametrize(
    "retry_succeeds",
    [
        param(False, id="retry-fails-ignores-stale"),
        param(True, id="retry-recovers-omitted-plot"),
    ],
)  # fmt: skip
def test_export_chunk_detects_missing_batch_output_and_retries_individually(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, retry_succeeds: bool
) -> None:
    """Silently omitted outputs from write_images are retried rather than accepting stale files."""
    p0 = tmp_path / "p0.png"
    p1 = tmp_path / "p1.png"
    p2 = tmp_path / "p2.png"
    p1.write_bytes(b"stale-png-from-earlier-run")

    def partial_write_images(
        figs: list[go.Figure], files: list[str], **kwargs: object
    ) -> None:
        # Simulate Kaleido returning normally after omitting index 1.
        Path(files[0]).write_bytes(b"fresh-0")
        Path(files[2]).write_bytes(b"fresh-2")

    monkeypatch.setattr("plotly.io.write_images", partial_write_images)

    exporter = _DummyPNGExporter(tmp_path)
    fig0, fig1, fig2 = go.Figure(), go.Figure(), go.Figure()
    if retry_succeeds:
        retry_spy = MagicMock(
            side_effect=lambda file, **kw: Path(file).write_bytes(b"recovered-1")
        )
    else:
        retry_spy = MagicMock(side_effect=RuntimeError("fig1 broken"))
    monkeypatch.setattr(fig1, "write_image", retry_spy)

    generated = exporter._export_chunk(
        [("p0", fig0, p0), ("p1", fig1, p1), ("p2", fig2, p2)]
    )

    retry_spy.assert_called_once()
    assert p0.read_bytes() == b"fresh-0"
    assert p2.read_bytes() == b"fresh-2"
    if retry_succeeds:
        assert generated == [p0, p1, p2]
        assert p1.read_bytes() == b"recovered-1"
    else:
        assert generated == [p0, p2]
        assert p1.read_bytes() == b"stale-png-from-earlier-run"
    assert not list(tmp_path.glob(".aiperf-plot-*.png"))


def test_export_chunk_rejects_embedded_nul_destination_without_aborting_siblings(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Destinations containing embedded NUL bytes are logged and skipped cleanly."""
    good1 = tmp_path / "good1.png"
    good2 = tmp_path / "good2.png"
    bad_nul = tmp_path / "bad\x00dir" / "plot.png"

    exporter = _DummyPNGExporter(tmp_path)
    errors: list[str] = []
    monkeypatch.setattr(exporter, "error", errors.append)

    generated = exporter._export_chunk(
        [
            ("bad_nul", go.Figure(), bad_nul),
            ("good1", go.Figure(), good1),
            ("good2", go.Figure(), good2),
        ]
    )

    assert generated == [good1, good2]
    assert good1.exists()
    assert good2.exists()
    assert len(errors) == 1
    assert "bad_nul" in errors[0]
    assert "NUL byte" in errors[0]


def test_export_chunk_intermittent_browser_start_failure_does_not_skip_later_plots(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A successful retry breaks the sequence of startup failures."""
    monkeypatch.setattr("aiperf.plot.exporters.png.base.is_linux_arm64", lambda: False)
    monkeypatch.setattr(
        "plotly.io.write_images",
        MagicMock(side_effect=BrowserFailedError("initial batch failure")),
    )

    exporter = _DummyPNGExporter(tmp_path)
    fig0, fig1, fig2 = go.Figure(), go.Figure(), go.Figure()
    monkeypatch.setattr(
        fig1,
        "write_image",
        MagicMock(side_effect=BrowserFailedError("intermittent failure")),
    )

    generated = exporter._export_chunk(
        [
            ("p0", fig0, tmp_path / "p0.png"),
            ("p1", fig1, tmp_path / "p1.png"),
            ("p2", fig2, tmp_path / "p2.png"),
        ]
    )

    assert generated == [tmp_path / "p0.png", tmp_path / "p2.png"]
    assert (tmp_path / "p0.png").exists()
    assert not (tmp_path / "p1.png").exists()
    assert (tmp_path / "p2.png").exists()
