# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
PNG-specific base exporter functionality.

Provides PNG export methods using kaleido for static image generation.
"""

import asyncio
import uuid
from contextlib import suppress
from pathlib import Path

import plotly.graph_objects as go
import plotly.io as pio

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

_PNG_EXPORT_BATCH_SIZE = 8


class BasePNGExporter(BaseExporter):
    """
    Base class for PNG export functionality.

    Provides PNG-specific methods like figure export using kaleido
    and summary file generation.
    """

    @staticmethod
    def _ensure_kaleido_supported() -> None:
        """Raise ConfigurationError on platforms where kaleido hard-crashes."""
        if IS_WINDOWS_ARM:
            raise ConfigurationError(
                "PNG plot export requires kaleido, whose browser engine has no "
                "working Windows-on-ARM build (it crashes at render time). "
                "Export plots on Linux or WSL, or use the interactive dashboard "
                "('--dashboard')."
            )

    @staticmethod
    def _translate_kaleido_runtime_error(exc: RuntimeError) -> None:
        """Convert Linux ARM64 browser errors into actionable ConfigurationError."""
        if not is_linux_arm64():
            return
        if is_browser_not_found(exc):
            raise ConfigurationError(
                f"PNG export requires Chrome or Chromium. {browser_installation_guidance()}"
            ) from None
        if is_browser_start_failure(exc):
            raise ConfigurationError(
                f"Chrome or Chromium could not start. Check its dependencies. {browser_installation_guidance()}"
            ) from exc

    def _export_figure(self, fig: go.Figure, path: Path) -> None:
        """
        Export a Plotly figure to PNG file using kaleido.

        Args:
            fig: Plotly Figure object
            path: Output file path

        Raises:
            ConfigurationError: on Windows-on-ARM, where kaleido's bundled
                browser engine has no working ARM64 build and hard-crashes
                (access violation) at render time. Guarding here converts that
                crash into an actionable error.
        """
        self._ensure_kaleido_supported()
        try:
            fig.write_image(
                str(path),
                width=DEFAULT_PLOT_WIDTH,
                height=DEFAULT_PLOT_HEIGHT,
                scale=DEFAULT_PLOT_DPI / 100,
            )
        except RuntimeError as exc:
            self._translate_kaleido_runtime_error(exc)
            raise

    def _export_single_logged(
        self, name: str, fig: go.Figure, path: Path
    ) -> Path | None:
        """Export one figure, logging errors identically to sequential export."""
        try:
            self._export_figure(fig, path)
        except (Exception, asyncio.CancelledError) as exc:
            detail = str(exc) or type(exc).__name__
            self.error(f"Failed to generate {name}: {detail}")
            return None
        self.debug(f"Generated {path.name}")
        return path

    def _filter_valid_destinations(
        self, chunk: list[tuple[str, go.Figure, Path]]
    ) -> list[tuple[str, go.Figure, Path]]:
        """Reject invalid or existing directory paths before invoking kaleido."""
        valid: list[tuple[str, go.Figure, Path]] = []
        for name, fig, path in chunk:
            if "\0" in str(path):
                self.error(
                    f"Failed to generate {name}: Output path contains NUL byte: {path!r}"
                )
                continue
            try:
                is_dir = path.is_dir()
            except (OSError, ValueError) as exc:
                self.error(f"Failed to generate {name}: {exc}")
                continue
            if is_dir:
                self.error(
                    f"Failed to generate {name}: Output path is a directory: {path}"
                )
                continue
            valid.append((name, fig, path))
        return valid

    def _resolve_fatal_batch_error(self, exc: BaseException) -> BaseException | None:
        """Return a non-retryable platform/missing-browser error for a batch failure."""
        if isinstance(exc, ConfigurationError):
            return exc
        if isinstance(exc, RuntimeError):
            try:
                self._translate_kaleido_runtime_error(exc)
            except ConfigurationError as cfg_exc:
                return cfg_exc
            if is_browser_not_found(exc):
                return exc
        return None

    def _fallback_per_plot(
        self,
        valid: list[tuple[str, go.Figure, Path]],
        *,
        batch_exc: BaseException,
    ) -> list[Path]:
        """Fall back to per-plot export, stopping early if browser start fails again."""
        stop_on_start_failure = isinstance(
            batch_exc, RuntimeError
        ) and is_browser_start_failure(batch_exc)
        generated: list[Path] = []
        for idx, (name, fig, path) in enumerate(valid):
            try:
                self._export_figure(fig, path)
            except (Exception, asyncio.CancelledError) as exc:
                detail = str(exc) or type(exc).__name__
                self.error(f"Failed to generate {name}: {detail}")
                if (
                    stop_on_start_failure
                    and isinstance(exc, RuntimeError)
                    and is_browser_start_failure(exc)
                ):
                    for rem_name, _, _ in valid[idx + 1 :]:
                        self.error(f"Failed to generate {rem_name}: {detail}")
                    break
                continue
            self.debug(f"Generated {path.name}")
            generated.append(path)
            # A successful render proves browser startup works, so only
            # consecutive startup failures should abort remaining plots.
            stop_on_start_failure = False
        return generated

    def _commit_batch_outputs(
        self,
        valid: list[tuple[str, go.Figure, Path]],
        tmp_paths: list[Path],
    ) -> list[Path]:
        """Atomically move produced temp PNGs into place and retry any missing outputs."""
        generated: list[Path] = []
        for (name, fig, path), tmp_path in zip(valid, tmp_paths, strict=True):
            try:
                produced = tmp_path.is_file() and tmp_path.stat().st_size > 0
            except OSError:
                produced = False
            if produced:
                try:
                    tmp_path.replace(path)
                except OSError as exc:
                    self.error(f"Failed to generate {name}: {exc}")
                    continue
                self.debug(f"Generated {path.name}")
                generated.append(path)
            else:
                self.warning(
                    f"Batch PNG export omitted '{name}'; retrying individually"
                )
                if out := self._export_single_logged(name, fig, path):
                    generated.append(out)
        return generated

    @staticmethod
    def _cleanup_temp_paths(tmp_paths: list[Path]) -> None:
        """Best-effort removal of unmoved temporary batch render files."""
        for tmp_path in tmp_paths:
            with suppress(OSError, ValueError):
                tmp_path.unlink(missing_ok=True)

    def _export_chunk(self, chunk: list[tuple[str, go.Figure, Path]]) -> list[Path]:
        """Export one bounded chunk, falling back per plot on non-fatal errors."""
        valid = self._filter_valid_destinations(chunk)
        if not valid:
            return []
        if len(valid) == 1 or any(
            path.suffix.lower() != ".png" for _, _, path in valid
        ):
            return [
                out
                for name, fig, path in valid
                if (out := self._export_single_logged(name, fig, path)) is not None
            ]

        token = uuid.uuid4().hex[:8]
        tmp_paths = [
            path.with_name(f".aiperf-plot-{token}-{idx}.png")
            for idx, (_, _, path) in enumerate(valid)
        ]
        fallback_exc: BaseException | None = None
        try:
            self._ensure_kaleido_supported()
            pio.write_images(
                [fig for _, fig, _ in valid],
                [str(tmp_path) for tmp_path in tmp_paths],
                width=DEFAULT_PLOT_WIDTH,
                height=DEFAULT_PLOT_HEIGHT,
                scale=DEFAULT_PLOT_DPI / 100,
            )
            return self._commit_batch_outputs(valid, tmp_paths)
        except (Exception, asyncio.CancelledError) as exc:
            # Kaleido 1.2+ cancels its private loop's main task on any per-figure
            # render/write failure, surfacing asyncio.CancelledError (a BaseException)
            # from the synchronous write_images call.
            if fatal := self._resolve_fatal_batch_error(exc):
                detail = str(fatal) or type(fatal).__name__
                for name, _, _ in valid:
                    self.error(f"Failed to generate {name}: {detail}")
                return []
            detail = str(exc) or type(exc).__name__
            self.warning(
                f"Batch PNG export failed ({detail}); falling back to per-plot export"
            )
            fallback_exc = exc
        finally:
            self._cleanup_temp_paths(tmp_paths)

        # Invoke per-plot fallback outside the except block so Python does not
        # attach the batch exception as __context__ on unrelated retry errors.
        assert fallback_exc is not None
        return self._fallback_per_plot(valid, batch_exc=fallback_exc)

    def _flush_pending(
        self,
        pending: list[tuple[str, go.Figure, Path]],
        generated_files: list[Path],
    ) -> None:
        """Detach and export queued figures so failures never poison later batches."""
        if not pending:
            return
        chunk = list(pending)
        pending.clear()
        generated_files.extend(self._export_chunk(chunk))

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
