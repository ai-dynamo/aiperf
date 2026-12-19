# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
PNG-specific base exporter functionality.

Provides PNG export methods using kaleido for static image generation.
"""

import threading
from pathlib import Path

import plotly.graph_objects as go

from aiperf.common.constants import IS_WINDOWS_ARM
from aiperf.common.exceptions import ConfigurationError
from aiperf.plot.browser import (
    browser_installation_guidance,
    is_browser_not_found,
    is_browser_start_failure,
    is_linux_arm64,
)
from aiperf.plot.constants import (
    DEFAULT_PLOT_DPI,
    DEFAULT_PLOT_HEIGHT,
    DEFAULT_PLOT_WIDTH,
)
from aiperf.plot.exporters.base import BaseExporter

# Upper bound on one kaleido render. Healthy renders finish in seconds; the
# known-bad environment hangs forever in "Waiting on all navigates", so an
# unbounded wait turns one broken Chrome into a stuck plot run.
KALEIDO_RENDER_TIMEOUT_SECONDS = 120


class BasePNGExporter(BaseExporter):
    """
    Base class for PNG export functionality.

    Provides PNG-specific methods like figure export using kaleido
    and summary file generation.
    """

    def _export_figure(self, fig: go.Figure, path: Path) -> None:
        """
        Export a Plotly figure to PNG file using kaleido.

        Args:
            fig: Plotly Figure object
            path: Output file path

        Raises:
            ConfigurationError: on Windows-on-ARM, where kaleido's bundled
                browser engine has no working ARM64 build and hard-crashes
                (access violation) at render time; on Linux ARM64 when the
                browser is missing or cannot start; and when the kaleido render
                does not finish within KALEIDO_RENDER_TIMEOUT_SECONDS, which
                indicates a broken headless-Chrome environment rather than a
                slow plot.
        """
        if IS_WINDOWS_ARM:
            raise ConfigurationError(
                "PNG plot export requires kaleido, whose browser engine has no "
                "working Windows-on-ARM build (it crashes at render time). "
                "Export plots on Linux or WSL, or use the interactive dashboard "
                "('--dashboard')."
            )
        # kaleido's write_image is synchronous and has no timeout of its own;
        # run it on a daemon worker thread so the known "Waiting on all
        # navigates" hang surfaces as an actionable error instead of an
        # indefinite stall. The worker cannot be cancelled once blocked inside
        # kaleido, so on timeout it is abandoned: daemon threads are skipped by
        # the interpreter's exit-join (threading._shutdown only joins non-daemon
        # threads), so the process exits with the error even when the wedged
        # worker never returns. Pinned by a subprocess-level test that wedges
        # the render permanently and asserts the process still exits.
        render_error: list[BaseException] = []

        def render() -> None:
            try:
                fig.write_image(
                    str(path),
                    width=DEFAULT_PLOT_WIDTH,
                    height=DEFAULT_PLOT_HEIGHT,
                    scale=DEFAULT_PLOT_DPI / 100,
                )
            except BaseException as error:  # re-raised on the caller thread
                render_error.append(error)

        worker = threading.Thread(target=render, daemon=True)
        worker.start()
        worker.join(KALEIDO_RENDER_TIMEOUT_SECONDS)
        if worker.is_alive():
            raise ConfigurationError(
                f"PNG export of {path.name} did not finish within "
                f"{KALEIDO_RENDER_TIMEOUT_SECONDS}s: kaleido's headless Chrome "
                "is not responding (a known broken-environment hang, not a "
                "large plot). Re-run with a working Chrome/Chromium install "
                "or use the interactive dashboard ('--dashboard')."
            ) from None
        if render_error:
            error = render_error[0]
            if isinstance(error, RuntimeError) and is_linux_arm64():
                if is_browser_not_found(error):
                    raise ConfigurationError(
                        f"PNG export requires Chrome or Chromium. {browser_installation_guidance()}"
                    ) from None
                if is_browser_start_failure(error):
                    raise ConfigurationError(
                        f"Chrome or Chromium could not start. Check its dependencies. {browser_installation_guidance()}"
                    ) from error
            raise error

    def _create_summary_file(self, generated_files: list[Path]) -> None:
        """
        Create a summary text file listing all generated plots.

        Args:
            generated_files: List of generated file paths
        """
        summary_path = self.output_dir / "summary.txt"
        with open(summary_path, "w", encoding="utf-8") as f:
            f.write("AIPerf Plot Export Summary\n")
            f.write("=" * 50 + "\n\n")
            f.write(f"Generated {len(generated_files)} plots:\n\n")
            for path in generated_files:
                f.write(f"  - {path.name}\n")
            f.write(f"\nOutput directory: {self.output_dir}\n")
        self.debug(f"Summary saved to {summary_path}")
