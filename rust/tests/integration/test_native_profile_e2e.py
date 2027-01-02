# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Installed public CLI coverage for the parent/engine protocol-v2 boundary."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import signal
import stat
from pathlib import Path

import aiohttp
import pytest


def _installed_binaries() -> tuple[str, str]:
    public_cli = shutil.which("aiperf")
    assert public_cli is not None, (
        "integration setup must install the public aiperf CLI"
    )
    # The CLI re-executes its own binary as the engine child.
    return public_cli, public_cli


def _install_engine_recorder(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    real_engine: str,
) -> Path:
    invocation_record = tmp_path / "engine-invocations.jsonl"
    recorder = tmp_path / "record-engine"
    recorder.write_text(
        "#!/bin/sh\n"
        'case "$1" in\n'
        "  --validate-v2|--execute-v2)\n"
        '    printf \'{\\"argv\\":[\\"%s\\"]}\\n\' "$1" >> "$AIPERF_NATIVE_INVOCATION_RECORD"\n'
        "    ;;\n"
        "esac\n"
        'exec "$AIPERF_REAL_ENGINE_BIN" "$@"\n',
        encoding="utf-8",
    )
    recorder.chmod(recorder.stat().st_mode | stat.S_IXUSR)
    monkeypatch.setenv("AIPERF_EXEC_BIN", str(recorder))
    monkeypatch.setenv("AIPERF_REAL_ENGINE_BIN", real_engine)
    monkeypatch.setenv("AIPERF_NATIVE_INVOCATION_RECORD", str(invocation_record))
    return invocation_record


async def _run_public_profile(
    public_cli: str,
    artifact_dir: Path,
    *,
    server_url: str,
    extra_args: tuple[str, ...] = (),
) -> tuple[int, bytes, bytes]:
    process = await asyncio.create_subprocess_exec(
        public_cli,
        "profile",
        "--model",
        "openai/gpt-oss-120b",
        "--url",
        server_url,
        "--endpoint-type",
        "chat",
        "--request-count",
        "1",
        "--concurrency",
        "1",
        "--workers-max",
        "1",
        "--ui",
        "simple",
        "--artifact-dir",
        str(artifact_dir),
        *extra_args,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env={**os.environ, "PYTHONUNBUFFERED": "1"},
    )
    stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=90)
    return process.returncode, stdout, stderr


def _recorded_modes(invocation_record: Path) -> list[list[str]]:
    if not invocation_record.exists():
        return []
    return [
        json.loads(line)["argv"] for line in invocation_record.read_text().splitlines()
    ]


async def _prometheus_metric_sum(text: str, metric_prefix: str) -> float:
    """Sum every sample value for a Prometheus metric name across all label sets."""
    total = 0.0
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith(metric_prefix):
            continue
        with contextlib.suppress(ValueError):
            total += float(line.rsplit(" ", 1)[-1])
    return total


async def _wait_until_mock_server_metric(
    server_metrics_url: str, metric_prefix: str, *, timeout: float = 30.0
) -> None:
    """Poll the mock server's own Prometheus endpoint until ``metric_prefix`` is positive.

    A fixed ``asyncio.sleep`` before sending SIGINT would be a race: engine
    startup (spawning the engine child, resolving the tokenizer,
    building the dataset) has no fixed duration, so a short sleep risks
    signalling before profiling starts (accidentally testing "cancel during
    startup" instead of "cancel mid-run"), and a long sleep wastes CI time or
    lets the whole run finish first. Polling the mock server's own metrics
    instead proves that HTTP traffic from the benchmark genuinely reached
    (and, for the completed-request counter, was served by) the server
    before this function returns -- the run's progress is provably observed,
    not guessed at.
    """
    deadline = asyncio.get_running_loop().time() + timeout
    async with aiohttp.ClientSession() as session:
        while asyncio.get_running_loop().time() < deadline:
            with contextlib.suppress(TimeoutError, aiohttp.ClientError):
                async with session.get(
                    server_metrics_url, timeout=aiohttp.ClientTimeout(total=1)
                ) as response:
                    if response.status == 200:
                        text = await response.text()
                        if await _prometheus_metric_sum(text, metric_prefix) > 0:
                            return
            await asyncio.sleep(0.05)
    raise TimeoutError(
        f"{metric_prefix!r} never went positive at {server_metrics_url} within {timeout}s"
    )


async def _reap(process: asyncio.subprocess.Process) -> None:
    """Ensure a subprocess is not left running, regardless of test outcome."""
    if process.returncode is None:
        with contextlib.suppress(ProcessLookupError):
            process.kill()
        with contextlib.suppress(Exception):
            await asyncio.wait_for(process.wait(), timeout=10)


@pytest.mark.integration
@pytest.mark.asyncio
async def test_installed_profile_executes_real_engine_in_one_execute_child(
    mock_server_factory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """The installed public CLI drives the real engine through one duplex --execute-v2 child.

    ``--execute-v2`` performs side-effect-free static validation itself, inside
    the one duplex session, after decoding its first frame and before
    preparation, so no separate ``--validate-v2`` child is spawned.
    """
    public_cli, real_engine = _installed_binaries()
    artifact_dir = tmp_path / "artifacts"
    invocation_record = _install_engine_recorder(monkeypatch, tmp_path, real_engine)

    async with mock_server_factory(fast=True, workers=1) as server:
        returncode, stdout, stderr = await _run_public_profile(
            public_cli, artifact_dir, server_url=server.url
        )

    assert returncode == 0, (
        f"public CLI failed:\nstdout={stdout.decode(errors='replace')}"
        f"\nstderr={stderr.decode(errors='replace')}"
    )
    assert _recorded_modes(invocation_record) == [["--execute-v2"]]
    native_report = artifact_dir / "aiperf-v2.json"
    assert native_report.is_file()
    report = json.loads(native_report.read_text(encoding="utf-8"))
    assert report["schema_version"] == "2.0"
    assert report["run"]["model"] == "openai/gpt-oss-120b"
    assert report["summary"]["was_cancelled"] is False


@pytest.mark.integration
@pytest.mark.asyncio
async def test_installed_profile_static_rejection_writes_no_report(
    mock_server_factory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """A real engine static rejection writes no artifact report.

    The single ``--execute-v2`` duplex session reports the rejection (the
    engine validates immediately after decoding its first frame, before
    preparation), so the recorded invocation is one ``--execute-v2`` call.
    """
    public_cli, real_engine = _installed_binaries()
    artifact_dir = tmp_path / "artifacts"
    invocation_record = _install_engine_recorder(monkeypatch, tmp_path, real_engine)

    async with mock_server_factory(fast=True, workers=1) as server:
        returncode, stdout, stderr = await _run_public_profile(
            public_cli,
            artifact_dir,
            server_url=server.url,
            extra_args=("--scenario", "not-a-scenario"),
        )

    assert returncode != 0, (
        f"public CLI unexpectedly accepted an unknown scenario:\n"
        f"stdout={stdout.decode(errors='replace')}\n"
        f"stderr={stderr.decode(errors='replace')}"
    )
    assert _recorded_modes(invocation_record) == [["--execute-v2"]]
    assert not (artifact_dir / "aiperf-v2.json").exists()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_installed_profile_preserves_existing_authoritative_report(
    mock_server_factory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """An existing authoritative report makes the real execution fail without overwrite."""
    public_cli, real_engine = _installed_binaries()
    artifact_dir = tmp_path / "artifacts"
    artifact_dir.mkdir()
    native_report = artifact_dir / "aiperf-v2.json"
    original_report = b'{"existing":"authoritative"}\n'
    native_report.write_bytes(original_report)
    invocation_record = _install_engine_recorder(monkeypatch, tmp_path, real_engine)

    async with mock_server_factory(fast=True, workers=1) as server:
        returncode, stdout, stderr = await _run_public_profile(
            public_cli, artifact_dir, server_url=server.url
        )

    assert returncode != 0, (
        f"public CLI unexpectedly overwrote its authoritative report:\n"
        f"stdout={stdout.decode(errors='replace')}\n"
        f"stderr={stderr.decode(errors='replace')}"
    )
    assert _recorded_modes(invocation_record) == [["--execute-v2"]]
    assert native_report.read_bytes() == original_report
    assert "already exists" in (stdout + stderr).decode(errors="replace").lower()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_live_cancel_produces_partial_artifacts_and_cancellation_report(
    mock_server_factory, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
):
    """Drive a real installed ``aiperf profile`` run, cancel it live with SIGINT
    mid-run, and verify the duplex protocol's cancellation contract holds
    end to end.

    The parent forwards SIGINT as one typed ``cancel`` ``ControlV2`` frame to its
    executing child, waits for the real terminal event and partial artifact
    write, and exits with the conventional interrupt status. The public CLI
    has no raw ``ControlV2`` entry point, so this test observes that chain
    indirectly through the process exit code and artifacts written before
    exit.

    In duplex mode stdout is reserved exclusively for the child engine's own
    protocol frames and is never surfaced to this outer process, so this test
    cannot wait on captured output. Instead it polls the mock server's own
    ``aiperf_mock_requests_total`` Prometheus counter
    (:func:`_wait_until_mock_server_metric`) until at least one real HTTP
    request has genuinely completed against it, before sending SIGINT --
    eliminating the sleep-and-hope race a fixed delay would introduce, and
    guaranteeing the partial-artifacts assertions below have something to
    observe.
    """
    public_cli, real_engine = _installed_binaries()
    artifact_dir = tmp_path / "artifacts"
    invocation_record = _install_engine_recorder(monkeypatch, tmp_path, real_engine)

    # Deliberately slow per-token timing plus a large request count: at
    # concurrency 4 with a ~50ms TTFT and a 10ms ITL over a 50-token
    # streamed response (~550ms/request), completing all 200 requests would
    # take on the order of 30 seconds. This test cancels the run as soon as
    # the first request *completes* (see the metric wait below), which is
    # provably still far from the natural completion of the other ~196
    # requests still in flight or unstarted.
    request_count = 200
    async with mock_server_factory(
        fast=False, workers=1, ttft=50.0, itl=10.0
    ) as server:
        process = await asyncio.create_subprocess_exec(
            public_cli,
            "profile",
            "--model",
            "openai/gpt-oss-120b",
            "--url",
            server.url,
            "--endpoint-type",
            "chat",
            "--streaming",
            "--osl",
            "50",
            "--request-count",
            str(request_count),
            "--concurrency",
            "4",
            "--workers-max",
            "1",
            "--ui",
            "simple",
            "--artifact-dir",
            str(artifact_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        try:
            # Wait for at least one request to genuinely *complete* against
            # the mock server (not merely start) before cancelling, so the
            # partial-records assertion below (0 < completed < request_count)
            # is guaranteed rather than a coin flip against streaming speed.
            await _wait_until_mock_server_metric(
                server.server_metrics_urls["aiperf"],
                "aiperf_mock_requests_total",
                timeout=30.0,
            )
            assert process.returncode is None, (
                "the public CLI exited before any request completed against "
                "the mock server -- this run cannot exercise a live mid-run cancel"
            )

            process.send_signal(signal.SIGINT)
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=60)
        finally:
            await _reap(process)

    returncode = process.returncode

    # The native CLI's conventional SIGINT status is concrete proof that
    # cancellation propagated through the duplex session rather than ending
    # in a crash or hang.
    assert returncode == 130, (
        f"expected the documented Ctrl+C exit code 130, got {returncode}:\n"
        f"stdout={stdout.decode(errors='replace')}\n"
        f"stderr={stderr.decode(errors='replace')}"
    )

    # Exactly one duplex `--execute-v2` session ran the whole request,
    # including its internal static validation -- cancellation must not
    # spawn any separate validate/cancel child process.
    assert _recorded_modes(invocation_record) == [["--execute-v2"]]

    # stdout is reserved exclusively for the child engine's own protocol
    # bytes in duplex mode, and those bytes live entirely inside the
    # parent<->engine pipe, never forwarded to this outer process's own
    # stdout. A non-empty stdout here would mean internal protocol frames or a
    # Rust panic leaked onto the one stream a caller might reasonably
    # pipe/parse.
    assert stdout == b"", (
        f"internal diagnostic content leaked onto the outer process's own "
        f"stdout: {stdout.decode(errors='replace')!r}"
    )
    lowered_stderr = stderr.decode(errors="replace").lower()
    for leaked_marker in (
        "panicked at",
        "traceback (most recent call last)",
        "runeventv2",
    ):
        assert leaked_marker not in lowered_stderr, (
            f"engine-internal diagnostic marker {leaked_marker!r} leaked into stderr:\n"
            f"{stderr.decode(errors='replace')}"
        )

    native_report = artifact_dir / "aiperf-v2.json"
    assert native_report.is_file(), (
        "the engine must write its terminal report before exiting on cancel"
    )
    report = json.loads(native_report.read_text(encoding="utf-8"))
    assert report["schema_version"] == "2.0"
    assert report["summary"]["was_cancelled"] is True, (
        "a live SIGINT mid-run must be reported as was_cancelled=True"
    )

    # Partial artifacts: some, but provably not all, of the configured
    # requests completed before cancellation landed.
    records_path = artifact_dir / "profile_export.jsonl"
    assert records_path.is_file(), "partial records must still be exported on cancel"
    completed_lines = [
        line
        for line in records_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert 0 < len(completed_lines) < request_count, (
        f"expected a genuinely partial result set (0 < n < {request_count}), "
        f"got {len(completed_lines)} completed records"
    )
    inputs_path = artifact_dir / "inputs.json"
    assert inputs_path.is_file(), (
        "the dataset inputs artifact must survive a live cancel"
    )
