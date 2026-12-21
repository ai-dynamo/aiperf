# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""
Shared fixtures for visualization tests.

This file contains fixtures that are automatically discovered by pytest
and made available to test functions in the same directory and subdirectories.
"""

import base64
import csv
import hashlib
import io
import logging
import shutil
import subprocess
import sys
import tomllib
import warnings
import zipfile
from pathlib import Path
from typing import Any

import matplotlib.figure
import pytest

from aiperf.plot.core.mode_detector import ModeDetector
from tests.harness.optional_deps import IS_WINDOWS_ARM

# The plotly/matplotlib/kaleido visualization stack hard-crashes the interpreter
# (Windows fatal exception: access violation) at test runtime on Windows-on-ARM
# (observed on CPython 3.12/3.13). PNG/figure rendering has no working ARM
# backend, so the plot test subtree is skipped there rather than crashing the
# whole xdist run.
collect_ignore_glob = ["test_*.py"] if IS_WINDOWS_ARM else []

logging.getLogger("choreographer").setLevel(logging.WARNING)
logging.getLogger("kaleido").setLevel(logging.WARNING)
warnings.filterwarnings(
    "ignore",
    message="There is no current event loop",
    category=DeprecationWarning,
    module="looptime\\._internal\\.plugin",
)


@pytest.fixture(autouse=True)
def cleanup_logging_handlers():
    """Clean up logging handlers after each test to prevent ResourceWarnings.

    This fixture runs after each test and closes all handlers on the root logger,
    ensuring file handles are properly released.
    """
    yield
    root_logger = logging.getLogger()
    for handler in root_logger.handlers[:]:
        handler.close()
        root_logger.removeHandler(handler)


@pytest.fixture
def installed_plot_extension(tmp_path: Path) -> Path:
    """Install only the source-defined tiny external fixture wheel into an overlay.

    This deliberately does not build/install AIPerf or claim native-wheel proof.
    The pure-Python fixture wheel has no build backend or network dependencies.
    """
    source = Path(__file__).parent / "fixtures/external_plugin"
    project = tomllib.loads((source / "pyproject.toml").read_text())["project"]
    name = project["name"].replace("-", "_")
    version = project["version"]
    dist_info = f"{name}-{version}.dist-info"
    author = project["authors"][0]
    files = {
        f"{dist_info}/METADATA": (
            f"Metadata-Version: 2.1\nName: {project['name']}\nVersion: {version}\n"
            f"Summary: {project['description']}\n"
            f"Author-email: {author['name']} <{author['email']}>\n"
        ).encode(),
        f"{dist_info}/WHEEL": b"Wheel-Version: 1.0\nGenerator: aiperf-plot-test-fixture\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
        f"{dist_info}/entry_points.txt": (
            "[aiperf.plugins]\n"
            + "".join(
                f"{key} = {value}\n"
                for key, value in project["entry-points"]["aiperf.plugins"].items()
            )
        ).encode(),
    }
    for path in sorted((source / "demo_plots").iterdir()):
        if path.is_file():
            files[f"demo_plots/{path.name}"] = path.read_bytes()
    record = io.StringIO(newline="")
    writer = csv.writer(record)
    for path, content in files.items():
        digest = (
            base64.urlsafe_b64encode(hashlib.sha256(content).digest())
            .rstrip(b"=")
            .decode()
        )
        writer.writerow([path, f"sha256={digest}", len(content)])
    writer.writerow([f"{dist_info}/RECORD", "", ""])
    files[f"{dist_info}/RECORD"] = record.getvalue().encode()
    wheel = tmp_path / f"{name}-{version}-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for path, content in files.items():
            archive.writestr(path, content)
    target = tmp_path / "installed-extension"
    uv = shutil.which("uv")
    assert uv is not None, "uv is required to install the external fixture wheel"
    result = subprocess.run(
        [
            uv,
            "pip",
            "install",
            "--python",
            sys.executable,
            "--target",
            str(target),
            "--no-deps",
            "--no-index",
            str(wheel),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    return target


# Path constants for static fixture data (shared across tests for speed)
FIXTURES_DIR = Path(__file__).parent / "fixtures"
QWEN_CONCURRENCY1_DIR = FIXTURES_DIR / "qwen_concurrency1"
QWEN_CONCURRENCY2_DIR = FIXTURES_DIR / "qwen_concurrency2"


@pytest.fixture
def single_run_dir() -> Path:
    """
    Return path to parent directory containing only a single run directory.

    Uses pre-existing fixture with real data.

    Returns:
        Path to parent directory containing one run.
    """
    return QWEN_CONCURRENCY1_DIR


@pytest.fixture
def multiple_run_dirs() -> list[Path]:
    """
    Return paths to real qwen fixture directories for multi-run testing.

    Uses pre-existing minimal fixture files for speed.
    All tests share these directories (read-only).

    Returns:
        List of 2 qwen run directory paths.
    """
    return [QWEN_CONCURRENCY1_DIR, QWEN_CONCURRENCY2_DIR]


@pytest.fixture
def parent_dir_with_runs(multiple_run_dirs: list[Path]) -> Path:
    """
    Get parent directory containing multiple run subdirectories.

    Args:
        multiple_run_dirs: List of run directories.

    Returns:
        Path to parent directory.
    """
    return multiple_run_dirs[0].parent


@pytest.fixture
def nested_run_dirs() -> Path:
    """
    Return path to nested run directories (run containing another run).

    Uses pre-existing fixture with real data.

    Returns:
        Path to parent directory containing nested runs.
    """
    return QWEN_CONCURRENCY2_DIR


@pytest.fixture
def mode_detector() -> ModeDetector:
    """
    Create a ModeDetector instance for testing.

    Returns:
        ModeDetector instance.
    """
    return ModeDetector()


@pytest.fixture
def sample_jsonl_data() -> list[dict[str, Any]]:
    """
    Generate sample JSONL data for testing.

    Returns:
        List of dictionaries representing JSONL records.
    """
    return [
        {
            "metadata": {
                "session_num": 0,
                "x_request_id": "req-1",
                "request_start_ns": 1000000000000,
                "request_ack_ns": 1000000100000,
                "request_end_ns": 1000001000000,
                "benchmark_phase": "profiling",
                "was_cancelled": False,
                "worker_id": "0",
                "record_processor_id": "0",
            },
            "metrics": {
                "time_to_first_token": {"value": 45.5, "unit": "ms"},
                "inter_token_latency": {"value": 18.2, "unit": "ms"},
                "request_latency": {"value": 900.0, "unit": "ms"},
                "output_sequence_length": {"value": 100, "unit": "tokens"},
                "input_sequence_length": {"value": 50, "unit": "tokens"},
            },
            "error": None,
        },
    ]


@pytest.fixture
def sample_aggregated_data() -> dict[str, Any]:
    """
    Generate sample aggregated JSON data for testing.

    Returns:
        Dictionary with aggregated data structure.
    """
    return {
        "input_config": {
            "endpoint": {
                "model_names": ["test-model"],
                "type": "chat",
                "streaming": True,
            },
            "loadgen": {
                "concurrency": 4,
                "request_count": 100,
            },
        },
        "was_cancelled": False,
        "error_summary": [],
    }


@pytest.fixture(autouse=True)
def mock_plot_image_writers(monkeypatch: pytest.MonkeyPatch) -> None:
    """Mock expensive plot image finalization in unit tests."""

    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 100

    def write_png(path_like: object) -> None:
        path = Path(path_like)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(png_bytes)

    def mock_write_image(self: object, *args: object, **kwargs: object) -> None:
        if args:
            write_png(args[0])
        else:
            write_png(kwargs.get("file", kwargs.get("path", "/tmp/mock.png")))

    def mock_to_image(self: object, *args: object, **kwargs: object) -> bytes:
        return png_bytes

    def mock_savefig(
        self: matplotlib.figure.Figure, fname: object, *args: object, **kwargs: object
    ) -> None:
        write_png(fname)

    def mock_tight_layout(
        self: matplotlib.figure.Figure, *args: object, **kwargs: object
    ) -> None:
        return None

    monkeypatch.setattr("plotly.graph_objects.Figure.write_image", mock_write_image)
    monkeypatch.setattr("plotly.graph_objects.Figure.to_image", mock_to_image)
    monkeypatch.setattr(matplotlib.figure.Figure, "savefig", mock_savefig)
    monkeypatch.setattr(matplotlib.figure.Figure, "tight_layout", mock_tight_layout)
