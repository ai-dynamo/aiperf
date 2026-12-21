# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Render/replay the native parent's plot receipt through its Python utility.

The native owner materializes this format in the workloads crate's `plot.rs` resolver.
Native required/optional failure policy remains covered by
the native e2e `test_exit_classification.rs` case, not a Python callback.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tomllib
from contextlib import suppress
from pathlib import Path

import psutil
import pytest


@pytest.fixture
def artifact_dir(tmp_path: Path) -> Path:
    source = Path(__file__).parent / "fixtures" / "qwen_concurrency1"
    destination = tmp_path / "run"
    shutil.copytree(source, destination)
    # Native materialize_plot_envelope writes the resolved visualization mapping;
    # the consumer must not depend on the Python authoring model.
    (destination / ".aiperf-plot-config.yaml").write_text(
        "visualization:\n"
        "  single_run_defaults: [ttft_over_time]\n"
        "  single_run_plots:\n"
        "    ttft_over_time:\n"
        "      type: scatter\n"
        "      x: request_number\n"
        "      y: time_to_first_token\n"
        "      title: TTFT Per Request\n",
        encoding="utf-8",
    )
    return destination


def _png_renderer_available() -> bool:
    """Whether a browser kaleido can drive for PNG output is on PATH.

    The plot utility renders through kaleido, which needs Google Chrome (or a
    compatible Chromium) and fails the whole run without one. Nothing in this
    repository installs it -- no workflow provisions a browser -- so the render
    is an optional external dependency like ffmpeg, and this test skips rather
    than failing where it is absent.
    """
    return any(
        shutil.which(name)
        for name in (
            "google-chrome",
            "google-chrome-stable",
            "chromium",
            "chromium-browser",
            "chrome",
        )
    )


@pytest.mark.skipif(
    not _png_renderer_available(),
    reason="kaleido PNG rendering requires Google Chrome, which is not installed",
)
@pytest.mark.parametrize("explicit_config", [True, False], ids=["delegation", "replay"])
@pytest.mark.parametrize("handler", ["builtin", "custom", "override"])
def test_plot_process_uses_native_receipt(
    artifact_dir: Path,
    tmp_path: Path,
    explicit_config: bool,
    handler: str,
    request: pytest.FixtureRequest,
) -> None:
    """Explicit native delegation and later manual replay select the same PNG."""
    receipt = artifact_dir / ".aiperf-plot-config.yaml"
    extension = None
    if handler != "builtin":
        extension = request.getfixturevalue("installed_plot_extension")
        if handler == "custom":
            receipt.write_text(
                receipt.read_text().replace("type: scatter", "type: MY_CUSTOM_PLOT")
            )
    receipt_bytes = receipt.read_bytes()
    home = tmp_path / "home"
    (home / ".aiperf").mkdir(parents=True)
    # A conflicting user default must not supersede the run's receipt.
    (home / ".aiperf" / "plot_config.yaml").write_text(
        "visualization:\n  single_run_defaults: []\n", encoding="utf-8"
    )
    root = Path(__file__).resolve().parents[3]
    # PYTHONPATH-only verification intentionally does not build/install the native
    # project. Supply its actual manifest entry point as wheel-like metadata so
    # the fresh interpreter exercises normal discovery rather than a mock loader.
    metadata_root = tmp_path / "metadata"
    distribution = metadata_root / "aiperf-0.0.0.dist-info"
    distribution.mkdir(parents=True)
    distribution.joinpath("METADATA").write_text(
        "Metadata-Version: 2.1\nName: aiperf\nVersion: 0.0.0\n", encoding="utf-8"
    )
    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))
    entry_point = project["project"]["entry-points"]["aiperf.plugins"]["aiperf"]
    distribution.joinpath("entry_points.txt").write_text(
        f"[aiperf.plugins]\naiperf = {entry_point}\n", encoding="utf-8"
    )
    # Kaleido otherwise fetches MathJax from a CDN even for this plain-text
    # plot. Use Plotly's supported local-asset setting to keep the test offline.
    mathjax = metadata_root / "mathjax.js"
    mathjax.write_text("// No math labels in this fixture.\n", encoding="utf-8")
    (metadata_root / "sitecustomize.py").write_text(
        f"import plotly.io as pio\npio.defaults.mathjax = {mathjax.as_uri()!r}\n",
        encoding="utf-8",
    )
    environment = dict(os.environ)
    environment["HOME"] = str(home)
    paths = [str(root / "src"), str(metadata_root)]
    if extension is not None:
        paths.append(str(extension))
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    trace = tmp_path / "handler-trace.txt"
    environment["DEMO_PLOT_TRACE"] = str(trace)
    command = [sys.executable, "-m", "aiperf.plot", "--paths", str(artifact_dir)]
    if explicit_config:
        command.extend(["--config", str(receipt)])
    with subprocess.Popen(
        command,
        env=environment,
        cwd=tmp_path,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=150)
        finally:
            if process.poll() is None:
                # A timed-out renderer can own Chrome grandchildren. Reap the
                # entire test-owned tree, not only the Python utility process.
                children = psutil.Process(process.pid).children(recursive=True)
                for child in reversed(children):
                    with suppress(psutil.NoSuchProcess):
                        child.kill()
                process.kill()
                process.communicate()
                psutil.wait_procs(children, timeout=5)
    assert process.returncode == 0, stdout + stderr
    plots = artifact_dir / "plots"
    pngs = sorted(path.name for path in plots.glob("*.png"))
    assert pngs == ["ttft_over_time.png"], stdout + stderr
    assert (plots / pngs[0]).read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
    assert receipt.read_bytes() == receipt_bytes
    if handler != "builtin":
        assert trace.read_text() == (
            "CustomHandler" if handler == "custom" else "OverrideHandler"
        )
