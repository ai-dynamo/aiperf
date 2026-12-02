# SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Fern documentation validation tests.

Runs fern CLI commands to validate the documentation configuration,
check for build errors, and verify the dev server starts without errors.

Requires the ``fern`` CLI to be installed globally.
Run with: ``make test-fern-docs`` or ``pytest -m fern``
"""

from __future__ import annotations

import contextlib
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import NamedTuple

import pytest

FERN_READY_PATTERN = re.compile(r"Docs preview server ready")
FERN_ERROR_PATTERN = re.compile(r"\[error\]")
# fern-api 5.149.0 prints these lines before and after it sets up the bundle.
FERN_SETUP_STARTED_PATTERN = re.compile(r"Setting up docs preview bundle")
FERN_SETUP_DONE_PATTERN = re.compile(r"Reloading docs")
# Per-attempt budget, sized for the ~365 MB bundle download on a cold cache.
FERN_DEV_TIMEOUT_S = 300


def _get_free_port() -> int:
    """Return an available ephemeral port by binding to port 0."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


_fern_installed = shutil.which("fern") is not None

pytestmark = [
    pytest.mark.fern,
    pytest.mark.skipif(not _fern_installed, reason="fern CLI not installed"),
]

_REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.fixture(scope="session")
def staged_fern_docs(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Stage and convert docs the way CI and ``make fern-preview`` do.

    Copies ``fern/`` and ``docs/`` into a temp tree, runs ``md_to_mdx.py`` to
    convert GitHub Markdown to Fern MDX, then returns the staged ``fern/``
    directory. Fern link validation must run against converted content: raw
    ``docs/`` contains HTML comments that Fern's MDX parser rejects, which
    breaks the link-check rules with a false error.
    """
    staged = tmp_path_factory.mktemp("fern-docs")
    shutil.copytree(
        _REPO_ROOT / "fern",
        staged / "fern",
        ignore=shutil.ignore_patterns(".local-preview", ".preview", ".definition"),
    )
    shutil.copytree(_REPO_ROOT / "docs", staged / "docs")
    subprocess.run(
        [
            sys.executable,
            str(staged / "fern" / "md_to_mdx.py"),
            "--dir",
            str(staged / "docs"),
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    )
    return staged / "fern"


def test_fern_check(staged_fern_docs: Path) -> None:
    """Validate the Fern definition (converted content) has no errors."""
    result = subprocess.run(
        ["fern", "check"],
        cwd=staged_fern_docs,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"fern check failed (exit {result.returncode}):\n"
        f"stdout: {result.stdout}\nstderr: {result.stderr}"
    )


class _FernDevResult(NamedTuple):
    """Outcome of one ``fern docs dev`` attempt."""

    failure: str | None
    """Failure message, or None when the preview server became ready."""
    timed_out: bool
    """The server did not become ready within the budget."""
    setup_unfinished: bool
    """The attempt started the bundle setup and stopped before it finished."""


def _run_fern_docs_dev(staged_fern_docs: Path, timeout_s: int) -> _FernDevResult:
    """Run ``fern docs dev`` until the preview server is ready, then stop it.

    Watches the output for the ready line or an ``[error]`` line. Returns only
    after the CLI and its children are gone.
    """
    port = _get_free_port()
    # A new session puts the CLI and its children (pnpm, esbuild, node) in one
    # process group, so the cleanup can stop all of them.
    proc = subprocess.Popen(
        ["fern", "docs", "dev", "--port", str(port)],
        cwd=staged_fern_docs,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )

    output_lines: list[str] = []
    ready = threading.Event()
    error = threading.Event()

    def _read_output() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            output_lines.append(line)
            if FERN_READY_PATTERN.search(line):
                ready.set()
                return
            if FERN_ERROR_PATTERN.search(line):
                error.set()
                return

    reader = threading.Thread(target=_read_output, daemon=True)
    reader.start()

    try:
        reader.join(timeout=timeout_s)
        exited_early = proc.poll() is not None
    finally:
        _stop_process_group(proc)
    reader.join(timeout=5)
    captured = "".join(output_lines)
    setup_unfinished = (
        FERN_SETUP_STARTED_PATTERN.search(captured) is not None
        and FERN_SETUP_DONE_PATTERN.search(captured) is None
    )

    if ready.is_set():
        return _FernDevResult(None, timed_out=False, setup_unfinished=False)
    if error.is_set():
        failure = f"fern docs dev reported errors:\n{captured}"
    elif exited_early:
        failure = (
            f"fern docs dev exited with code {proc.returncode} "
            f"before becoming ready:\n{captured}"
        )
    else:
        return _FernDevResult(
            f"fern docs dev did not become ready within {timeout_s}s:\n{captured}",
            timed_out=True,
            setup_unfinished=setup_unfinished,
        )
    return _FernDevResult(failure, timed_out=False, setup_unfinished=setup_unfinished)


def _stop_process_group(proc: subprocess.Popen[str]) -> None:
    """Stop the CLI and the other processes of its group, and wait for them."""
    proc.terminate()
    try:
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    killpg = getattr(os, "killpg", None)  # Not on Windows.
    if killpg is None:
        return
    with contextlib.suppress(ProcessLookupError, PermissionError):
        killpg(proc.pid, signal.SIGKILL)
    # killpg returns before the processes exit, and one of them can still be
    # writing into the bundle.
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            killpg(proc.pid, 0)
        except (ProcessLookupError, PermissionError):
            return
        time.sleep(0.1)


def _invalidate_interrupted_preview_bundle() -> None:
    """Remove ``~/.fern/app-preview`` after an attempt stopped during its setup.

    The CLI writes the bundle's etag before the setup finishes, so the next run
    would reuse the half-installed bundle.
    """
    app_preview = Path.home() / ".fern" / "app-preview"
    if app_preview.is_symlink():
        raise RuntimeError(
            f"refusing to invalidate symlinked fern preview bundle: {app_preview}"
        )
    for attempt in range(1, 6):
        try:
            shutil.rmtree(app_preview)
            return
        except OSError as exc:
            # Before Python 3.13, rmtree also raises FileNotFoundError when a
            # nested entry vanishes mid-delete and leaves the rest of the tree.
            if isinstance(exc, FileNotFoundError) and not os.path.lexists(app_preview):
                return
            if attempt == 5:
                raise RuntimeError(
                    f"could not invalidate interrupted fern preview bundle at "
                    f"{app_preview}: {exc}; retrying would risk reusing "
                    f"unfinished setup state, so the retry is aborted"
                ) from exc
        # A process outside the CLI's group, or a Windows file lock, can hold
        # the tree for a moment.
        time.sleep(1)


def test_fern_docs_dev_starts(staged_fern_docs: Path) -> None:
    """Verify fern docs dev builds and starts without errors.

    A timeout gets one retry, because the cold bundle download depends on the
    network. An attempt that stopped during the bundle setup removes the
    bundle first, so no run reuses a half-installed one.
    """
    for attempt in (1, 2):
        result = _run_fern_docs_dev(staged_fern_docs, FERN_DEV_TIMEOUT_S)
        if result.failure is None:
            return
        if result.setup_unfinished:
            _invalidate_interrupted_preview_bundle()
        if not result.timed_out or attempt == 2:
            pytest.fail(f"attempt {attempt}: {result.failure}")


def test_fern_check_strict(staged_fern_docs: Path) -> None:
    """Strict validation: broken or relative markdown links must fail.

    ``--strict-broken-links`` promotes broken/relative-link warnings to errors;
    ``--warnings`` just surfaces remaining non-link warnings (auth-skipped
    redirects, accent contrast) in the output without failing the check.
    """
    result = subprocess.run(
        ["fern", "check", "--warnings", "--strict-broken-links"],
        cwd=staged_fern_docs,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, (
        f"fern check --strict-broken-links failed (exit {result.returncode}):\n"
        f"stdout: {result.stdout}\nstderr: {result.stderr}"
    )


def test_fern_broken_links(staged_fern_docs: Path) -> None:
    """Verify Fern finds no broken links in the converted content."""
    result = subprocess.run(
        ["fern", "docs", "broken-links"],
        cwd=staged_fern_docs,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, (
        f"fern docs broken-links failed (exit {result.returncode}):\n"
        f"stdout: {result.stdout}\nstderr: {result.stderr}"
    )
