# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Tests for dashboard single-run figure generation."""

import base64
import io
import json
import re
import zipfile
from pathlib import Path
from unittest.mock import Mock

import dash
import pandas as pd
import plotly.graph_objects as go
import pytest
from pytest import param

from aiperf.plot import browser
from aiperf.plot.constants import PlotTheme
from aiperf.plot.core.data_loader import RunData, RunMetadata
from aiperf.plot.core.mode_detector import VisualizationMode
from aiperf.plot.core.plot_specs import DataSource, MetricSpec, PlotSpec, PlotType
from aiperf.plot.dashboard import callbacks
from aiperf.plot.dashboard.callbacks import (
    _generate_singlerun_figure,
    _plot_type_name,
    register_context_menu_callbacks,
    register_version_check_callback,
)


def _non_streaming_run(tmp_path) -> RunData:
    """Run with a non-empty requests table that lacks streaming-only columns
    (no time_to_first_token / inter_token_latency), as in non-streaming mode."""
    return RunData(
        metadata=RunMetadata(
            run_name="r", run_path=tmp_path / "r", model="m", concurrency=1
        ),
        requests=pd.DataFrame(
            {
                "request_end_ns": pd.to_datetime(
                    [1_000_000_000_000 + i * 500_000_000 for i in range(5)],
                    unit="ns",
                    utc=True,
                ),
                "request_latency": [900.0 + i * 10 for i in range(5)],
            }
        ),
        aggregated={},
        timeslices=None,
    )


def _spec(name: str, y_metric: str) -> PlotSpec:
    return PlotSpec(
        name=name,
        plot_type=PlotType.SCATTER,
        metrics=[
            MetricSpec(name="request_number", source=DataSource.REQUESTS, axis="x"),
            MetricSpec(name=y_metric, source=DataSource.REQUESTS, axis="y"),
        ],
        title=name,
        filename=f"{name}.png",
    )


class TestGenerateSingleRunFigure:
    def test_missing_column_returns_none_at_debug(self, tmp_path, caplog):
        """A streaming-only plot on non-streaming data is skipped (None) and logged
        at DEBUG - not rendered as an error tile and not logged at ERROR."""
        run = _non_streaming_run(tmp_path)
        spec = _spec("ttft_over_time", "time_to_first_token")

        with caplog.at_level("DEBUG"):
            fig = _generate_singlerun_figure(
                "ttft_over_time", {"is_default": True}, run, [spec], PlotTheme.DARK
            )

        assert fig is None
        assert not [r for r in caplog.records if r.levelname == "ERROR"]
        assert [
            r
            for r in caplog.records
            if r.levelname == "DEBUG"
            and "Skipping" in r.message
            and "ttft_over_time" in r.message
        ]

    def test_present_column_returns_figure(self, tmp_path):
        """A plot whose column is present still renders normally."""
        run = _non_streaming_run(tmp_path)
        spec = _spec("latency_over_time", "request_latency")

        fig = _generate_singlerun_figure(
            "latency_over_time", {"is_default": True}, run, [spec], PlotTheme.DARK
        )

        assert fig is not None

    def test_unexpected_error_still_returns_error_figure(self, tmp_path, caplog):
        """Genuine, unexpected errors (not missing-data) keep ERROR logging and an
        error placeholder figure - they are not silently swallowed as a skip."""
        run = _non_streaming_run(tmp_path)
        # is_default=False with a config that the custom-plot path cannot build
        # raises a non-(DataUnavailableError/KeyError) error.
        with caplog.at_level("DEBUG"):
            fig = _generate_singlerun_figure(
                "broken", {"is_default": False}, run, [], PlotTheme.DARK
            )

        assert fig is not None  # error placeholder figure, not None
        assert [r for r in caplog.records if r.levelname == "ERROR"]


class TestExternalPlotDashboardState:
    def test_plot_type_name_accepts_builtins_and_external_names(self):
        assert _plot_type_name(PlotType.SCATTER, "fallback") == "scatter"
        assert (
            _plot_type_name("response_size_scatter", "fallback")
            == "response_size_scatter"
        )
        assert _plot_type_name(None, "fallback") == "fallback"

    def test_config_version_reset_preserves_external_plot_name(self):
        class CaptureApp:
            callback_fn = None

            def callback(self, *args, **kwargs):
                del args, kwargs

                def capture(fn):
                    self.callback_fn = fn
                    return fn

                return capture

        class ExternalPlotConfig:
            @staticmethod
            def get_multi_run_plot_specs():
                return [
                    PlotSpec(
                        name="response_size",
                        plot_type="response_size_scatter",
                        metrics=[
                            MetricSpec(
                                name="request_latency",
                                source=DataSource.AGGREGATED,
                                axis="x",
                            ),
                            MetricSpec(
                                name="request_throughput",
                                source=DataSource.AGGREGATED,
                                axis="y",
                            ),
                        ],
                    )
                ]

        app = CaptureApp()
        register_version_check_callback(
            app, ExternalPlotConfig(), VisualizationMode.MULTI_RUN
        )
        state = app.callback_fn("new", {"config_version": "old"})

        assert (
            state["plot_configs"]["response_size"]["plot_type"]
            == "response_size_scatter"
        )


# ``(node:1234) [DEP0040] DeprecationWarning: ...``, ``(node:1234)
# ExperimentalWarning: ...`` and the hint Node prints after the first one.
_NODE_PROCESS_WARNING = re.compile(
    r"^\(node:\d+\) (?:\[[A-Z0-9_]+\] )?(?:Deprecation|Experimental)?Warning: "
    r"|^\(Use `node --trace-[\w-]+ \.\.\.` to show where the warning was created\)$"
)


def _node_errors(stderr: str) -> list[str]:
    """Return the stderr lines that are not Node process warnings."""
    return [
        line
        for line in stderr.splitlines()
        if line.strip() and not _NODE_PROCESS_WARNING.match(line.strip())
    ]


def test_node_errors_drops_only_process_warnings() -> None:
    """The stderr filter keeps every line that is not a Node process warning."""
    stderr = "\n".join(
        [
            "(node:4242) [DEP0040] DeprecationWarning: The `punycode` module is deprecated.",
            "(Use `node --trace-deprecation ...` to show where the warning was created)",
            "(node:4242) ExperimentalWarning: Something is experimental",
            "(Use `node --trace-warnings ...` to show where the warning was created)",
            "file:///C:/tmp/harness.mjs:3",
            "Error: missing a context-menu callback",
            "    at file:///C:/tmp/harness.mjs:3:7",
            "console.error from a callback",
            "(node:4242) UnhandledPromiseRejectionWarning: Error: x",
        ]
    )
    assert _node_errors(stderr) == [
        "file:///C:/tmp/harness.mjs:3",
        "Error: missing a context-menu callback",
        "    at file:///C:/tmp/harness.mjs:3:7",
        "console.error from a callback",
        "(node:4242) UnhandledPromiseRejectionWarning: Error: x",
    ]
    assert _node_errors("") == []


class TestContextMenuSelectors:
    """The context-menu Hide/Edit actions must find the real DOM buttons.

    Dash writes dict ids into the page as sorted-key JSON (e.g.
    ``{"index":"ttft_over_time","type":"hide-plot-btn-direct"}``), so a
    selector built from a bare plot id can never match. These tests exercise
    the *actual registered clientside functions* against the real id shape by
    running them under Node.js with a minimal ``document``/``window`` mock.
    """

    @staticmethod
    def _clientside_sources() -> dict[str, str]:
        """Return the JS sources of the context-menu clientside callbacks."""
        from dash import Dash

        app = Dash(__name__)
        register_context_menu_callbacks(app)
        sources: dict[str, str] = {}
        for cb in app._callback_list:
            fn = cb.get("clientside_function")
            if not fn:
                continue
            name = fn["function_name"]
            for script in app._inline_scripts:
                if name in script:
                    sources[name] = script
        assert len(sources) == 3, (
            f"expected 3 context-menu callbacks, got {len(sources)}"
        )
        return sources

    @staticmethod
    def _run_flow(sources: dict[str, str]) -> tuple[int, str, str]:
        """Run the real right-click -> Hide -> Edit flow under Node.

        Returns ``(returncode, stdout, stderr)``. The harness records which
        button ids were clicked, so the caller can assert the hide and settings
        buttons fired.
        """
        import shutil
        import subprocess
        import tempfile
        from pathlib import Path

        node = shutil.which("node")
        if node is None:
            import pytest

            pytest.skip("node not found on PATH")

        # A DOM mock supporting the subset the context-menu callbacks use, and
        # recording clicks on matched buttons. querySelector implements the
        # `[id*='...']` substring semantics the real browser uses.
        dom_mock = r"""
const elements = [
  { id: '{"index":"ttft_over_time","type":"plot-container"}', cls: 'plot-container' },
  { id: '{"index":"ttft_over_time","type":"hide-plot-btn-direct"}', cls: 'plot-hide-btn' },
  { id: '{"index":"ttft_over_time","type":"settings-plot-btn"}', cls: 'plot-settings-btn' },
  { id: 'plot-context-menu', cls: 'plot-context-menu' },
];
const clicked = [];
function makeEl(e) {
  return {
    id: e.id,
    className: e.cls,
    style: {},
    contains() { return false; },
    click() { clicked.push(e.id); },
  };
}
const allEls = elements.map(makeEl);
global.window = { dash_clientside: { no_update: {} } };
function idFragments(sel) {
  const out = [];
  const re = /\[id\*='([^']*)'\]/g;
  let m;
  while ((m = re.exec(sel)) !== null) out.push(m[1]);
  return out;
}
global.document = {
  querySelectorAll(sel) {
    return allEls.filter(el => el.className === sel.replace('.', ''));
  },
  querySelector(sel) {
    const parts = idFragments(sel);
    return allEls.find(el => parts.every(p => el.id.includes(p))) || null;
  },
  getElementById(id) {
    return allEls.find(el => el.id === id) || null;
  },
  onclick: null,
};
"""
        driver = r"""
const ns = window.dash_clientside._dashprivate_clientside_funcs;
const names = Object.keys(ns);
const rightClick = ns[names.find(n => ns[n].toString().includes('oncontextmenu'))];
const hideFn = ns[names.find(n => ns[n].toString().includes('hide-plot-btn-direct'))];
const editFn = ns[names.find(n => ns[n].toString().includes('settings-plot-btn'))];
if (!rightClick || !hideFn || !editFn) { throw new Error('missing a context-menu callback'); }
rightClick(0);
const container = document.querySelectorAll('.plot-container')[0];
container.oncontextmenu({ preventDefault() {}, pageX: 5, pageY: 7 });
hideFn(1);
editFn(1);
const plotId = window.contextMenuPlotId;
console.log(JSON.stringify({ clicked, plotId }));
"""
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "harness.mjs"
            body = dom_mock + "\n".join(sources.values()) + "\n" + driver
            path.write_text(body, encoding="utf-8")
            result = subprocess.run(
                [node, str(path)],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=30,
            )
        return result.returncode, result.stdout.strip(), result.stderr.strip()

    def test_context_menu_hide_and_edit_click_the_real_buttons(self):
        """The right-click flow stores the bare plot id and clicks both buttons."""
        sources = self._clientside_sources()
        returncode, stdout, stderr = self._run_flow(sources)
        assert returncode == 0, stderr
        # Node's process warnings (deprecation/experimental notices a
        # runner's Node build or environment can emit independently of this
        # harness) are not harness errors; anything else on stderr is.
        assert not _node_errors(stderr), stderr

        result = json.loads(stdout)
        # JSON.parse(container.id).index recovered the bare plot id.
        assert result["plotId"] == "ttft_over_time", result
        # Both the hide (eye) and edit (settings) buttons were clicked, proving
        # the interpolated selectors matched the sorted-key JSON ids Dash renders.
        assert (
            '{"index":"ttft_over_time","type":"hide-plot-btn-direct"}'
            in result["clicked"]
        ), result
        assert (
            '{"index":"ttft_over_time","type":"settings-plot-btn"}' in result["clicked"]
        ), result


@pytest.mark.parametrize(
    "linux_arm64,expected,absent",
    [
        param(True, "BROWSER_PATH", "plotly_get_chrome", id="linux-arm64"),
        param(False, "plotly_get_chrome", "BROWSER_PATH", id="other-platform"),
    ],
)  # fmt: skip
def test_export_bundle_includes_fallback_readme(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    linux_arm64: bool,
    expected: str,
    absent: str,
) -> None:
    monkeypatch.setattr(browser, "IS_LINUX_ARM64", linux_arm64)
    monkeypatch.setattr(callbacks, "_drill_down_run_cache", {})
    fig = go.Figure()
    monkeypatch.setattr(
        go.Figure, "to_image", Mock(side_effect=RuntimeError("no browser"))
    )
    cache = Mock()
    cache.get.return_value = fig
    monkeypatch.setattr(callbacks, "get_plot_cache", lambda: cache)
    app = dash.Dash(__name__)
    config = Mock()
    config.get_single_run_plot_specs.return_value = []
    callbacks.register_export_png_callback(
        app,
        [_non_streaming_run(tmp_path)],
        VisualizationMode.SINGLE_RUN,
        PlotTheme.DARK,
        config,
    )
    export = app.callback_map["download-png-bundle.data"]["callback"].__wrapped__
    result = export(
        1,
        "png",
        "small",
        {
            "visible_plots": ["latency"],
            "plot_configs": {"latency": {"is_default": True}},
        },
        [],
        {},
    )
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(result["content"]))) as bundle:
        assert set(bundle.namelist()) == {"latency.html", "README.txt"}
        assert b"<html>" in bundle.read("latency.html")
        readme = bundle.read("README.txt").decode()
    assert expected in readme
    assert absent not in readme
