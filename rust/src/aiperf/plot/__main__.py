# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLI command for generating visualizations from AIPerf profiling data."""

from typing import Literal

from cyclopts import App

app = App(name="plot")


@app.default
def plot(
    paths: list[str] | None = None,
    *,
    output: str | None = None,
    theme: Literal["light", "dark"] = "light",
    config: str | None = None,
    verbose: bool = False,
    dashboard: bool = False,
    host: str = "127.0.0.1",
    port: int = 8050,
    mlflow_upload: bool = False,
    mlflow_tracking_uri: str | None = None,
    mlflow_run_id: str | None = None,
) -> None:
    """Generate visualizations from AIPerf profiling data.

    On first run, automatically creates ~/.aiperf/plot_config.yaml which you can edit to
    customize plots, including experiment classification (baseline vs treatment runs).
    Use --config to specify a different config file.

    _**Note:** PNG export requires Chrome or Chromium for kaleido. On Linux ARM64, install system Chromium and set `BROWSER_PATH` if it is not on PATH. Correct or unset a stale `BROWSER_PATH`; remove any incompatible Chrome downloaded by Choreographer, which may take precedence._

    _**Note:** The plot command expects default export filenames (e.g., `profile_export.jsonl`). Runs created with `--profile-export-file` or custom `--profile-export-prefix` use different filenames and will not be detected by the plot command._

    Examples:
        # Generate plots (auto-creates ~/.aiperf/plot_config.yaml on first run)
        aiperf plot

        # Use custom config
        aiperf plot --config my_plots.yaml

        # Show detailed error tracebacks
        aiperf plot --verbose

        # Generate plots and upload them to the MLflow run from mlflow_export.json
        aiperf plot --paths artifacts/my-run --mlflow-upload

        # Generate plots and upload to an explicit MLflow run
        aiperf plot --paths artifacts/my-run --mlflow-upload --mlflow-tracking-uri http://127.0.0.1:5000 --mlflow-run-id <run_id>

    Args:
        paths: Paths to profiling run directories. Defaults to ./artifacts if not specified.
        output: Directory to save generated plots. Defaults to <first_path>/plots if not specified.
        theme: Plot theme to use: 'light' (white background) or 'dark' (dark background). Defaults to 'light'.
        config: Path to custom plot configuration YAML file. If not specified, auto-creates and uses ~/.aiperf/plot_config.yaml.
        verbose: Show detailed error tracebacks in console (errors are always logged to ~/.aiperf/plot.log).
        dashboard: Launch interactive dashboard server instead of generating static PNGs.
        host: Host for dashboard server (only used with --dashboard). Defaults to 127.0.0.1.
        port: Port for dashboard server (only used with --dashboard). Defaults to 8050.
        mlflow_upload: Upload generated PNG plot artifacts to an existing MLflow run. Mutually exclusive with --dashboard.
        mlflow_tracking_uri: Optional MLflow tracking URI override for plot upload.
        mlflow_run_id: Optional MLflow run id override for plot upload.
    """
    from aiperf.cli_utils import exit_on_error

    with exit_on_error(title="Error Running Plot Command", show_traceback=verbose):
        from aiperf.plot.cli_runner import run_plot_controller

        run_plot_controller(
            paths=paths,
            output=output,
            theme=theme,
            config=config,
            verbose=verbose,
            dashboard=dashboard,
            host=host,
            port=port,
            mlflow_upload=mlflow_upload,
            mlflow_tracking_uri=mlflow_tracking_uri,
            mlflow_run_id=mlflow_run_id,
        )


if __name__ == "__main__":
    raise SystemExit(app())
