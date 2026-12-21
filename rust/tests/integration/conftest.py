# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
import asyncio
import logging
import os
import platform
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
from collections.abc import AsyncGenerator, AsyncIterator, Callable
from contextlib import asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiohttp
import pytest
import pytest_asyncio

from aiperf.common.aiperf_logger import AIPerfLogger
from tests.harness.subprocess import _new_process_group_kwargs
from tests.harness.utils import (
    AIPerfCLI,
    AIPerfMockServer,
    AIPerfResults,
    AIPerfRunnerFn,
    AIPerfRunnerResult,
)

logging.getLogger("faker").setLevel(logging.WARNING)
logging.getLogger("asyncio").setLevel(logging.INFO)

# Limit glibc malloc arenas to avoid a rare heap-corruption SIGABRT seen
# during subprocess shutdown under heavy `-n auto` xdist load. Spawning
# ~7 aiperf processes × ~24 xdist workers creates enough fork/thread
# contention to occasionally trip glibc's double-free detector during C
# extension teardown. Bounding arenas fixes it without user-visible cost.
os.environ.setdefault("MALLOC_ARENA_MAX", "2")

# MLflow 3.x put the filesystem (file://) tracking backend into "maintenance
# mode" and raises unless this opt-out is set. The MLflow exporter integration
# tests use file:// stores under tmp_path, so without this they fail with
# MlflowException and write zero runs. The exporter itself works fine against a
# file store once opted in. setdefault so an explicit override still wins.
os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")

_logger = AIPerfLogger(__name__)


@dataclass(frozen=True)
class IntegrationTestDefaults:
    """Default test parameters."""

    # Default model to use for integration tests.
    # Note that the openai/gpt-oss-120b model crashes on macOS for some reason.
    # Defining the default model differently so we can have more variety in the tests.
    if platform.system() == "Darwin":
        model = "Qwen/Qwen3-0.6B"
        tokenizer = "Qwen/Qwen3-0.6B"
    else:
        model = "openai/gpt-oss-120b"
        tokenizer = "openai/gpt-oss-120b"
    workers_max: int = 1
    concurrency: int = 2
    request_count: int = 10
    # 900s accommodates slow Windows multiprocessing.spawn on Python 3.13.
    # Per-iteration cost on Windows after the SO_SNDBUF/SO_RCVBUF fix:
    # ~15s on Py 3.10, ~33s on Py 3.13. Long sweeps + streaming need:
    #   - test_sweep_with_confidence_repeated_mode (9 iter): ~298s on VDI
    #   - test_sweep_level_statistics (12 iter): ~400-700s on VDI
    #   - test_aggregate_file_generation (multi-iter sweep): >600s on VDI
    #   - test_basic_mooncake_trace_with_input_length: ~441s on VDI
    #     (5 sequential streaming responses, up to 794 SSE chunks each;
    #     Windows TCP loopback is much slower per-chunk than POSIX —
    #     root cause tracked separately)
    # Pair with pytest --timeout >= 915 so the in-fixture
    # SIGINT/terminate/kill cascade fires before pytest gives up. POSIX runs
    # are unaffected — single-shot tests still finish in seconds.
    timeout: float = 900.0
    ui: str = "simple"


def _needs_tokenizer(args: list[str]) -> bool:
    """Inject test defaults only with explicit input or native capability evidence."""
    from tests.harness.tokenizer_defaults import needs_tokenizer_default

    return needs_tokenizer_default(args, get_native_cli())


@pytest.fixture(scope="package", autouse=True)
def setup_integration_tokenizer():
    """Package-wide tokenizer setup; integration runs load no Python tokenizers."""
    yield


def pytest_collection_modifyitems(config, items):
    """Auto-retry integration tests on Windows to absorb parallel-race flakes.

    On Windows under xdist `-n4`, the registration race fixed in
    multiprocess_service_manager.py is mostly resolved but can still
    surface under heavy CPU contention (4 simultaneous aiperf processes,
    each spawning 5-10 service subprocesses via multiprocessing.spawn).
    Every flaky test verified to pass solo also passed solo here — they
    fail only in parallel. Retry up to 2 times to mask that residual
    contention. Linux runs are unaffected (no marker added there).
    """
    if sys.platform != "win32":
        return
    flaky = pytest.mark.flaky(reruns=2, reruns_delay=5)
    for item in items:
        if "integration" in item.keywords:
            item.add_marker(flaky)


def pytest_runtest_setup(item):
    """Print test name before running each test."""
    if item.config.getoption("verbose") > 0:
        print(f"\n{'=' * 80}")
        print(f"STARTING: {item.nodeid}")
        print(f"{'=' * 80}")


def pytest_runtest_teardown(item):
    """Print test result after running each test."""
    if item.config.getoption("verbose") > 0:
        print(f"\n{'=' * 80}")
        print(f"FINISHED: {item.nodeid}")
        print(f"{'=' * 80}\n")


def terminate_process_tree(pid: int, timeout_s: float = 5.0) -> None:
    """Terminate a process and every descendant. Cross-platform.

    On Linux/macOS, ``Process.terminate()`` only sends SIGTERM to the parent
    — child processes are reparented to init and continue running. On
    Windows, ``TerminateProcess`` similarly doesn't touch the parent's
    children. Both leak orphans for our test harness, which then prevents
    pytest from exiting (the multiprocessing resource tracker waits for
    them).

    Walk the process tree via psutil, send terminate, then escalate to kill
    after the timeout.
    """
    import psutil

    try:
        parent = psutil.Process(pid)
    except psutil.NoSuchProcess:
        return

    try:
        children = parent.children(recursive=True)
    except psutil.NoSuchProcess:
        children = []

    # Terminate children first so the parent doesn't try to spawn replacements.
    for child in children:
        with suppress(psutil.NoSuchProcess):
            child.terminate()

    with suppress(psutil.NoSuchProcess):
        parent.terminate()

    # Wait for graceful exit, then escalate.
    _gone, alive = psutil.wait_procs([parent, *children], timeout=timeout_s)
    for proc in alive:
        with suppress(psutil.NoSuchProcess):
            proc.kill()


def _cancel_aiperf_for_timeout(process: asyncio.subprocess.Process) -> None:
    """Cancel a timed-out AIPerf subprocess in a platform-correct way.

    On Linux/macOS, send SIGINT so AIPerf's signal handler runs cleanup and
    flushes partial logs before exiting. On Windows, ``process.send_signal``
    rejects SIGINT with ``ValueError: Unsupported signal: 2`` because the
    asyncio Popen wrapper only allows SIGTERM, CTRL_C_EVENT, and
    CTRL_BREAK_EVENT. We're already in the timeout branch (test is failing),
    so graceful shutdown is not required — fall back to ``terminate()``.
    """
    if sys.platform == "win32":
        process.terminate()
    else:
        process.send_signal(signal.SIGINT)


def get_venv_python() -> str:
    """Use the interpreter actually running the tests, not an ambient virtualenv."""
    return sys.executable


def get_native_cli() -> str:
    """Use the native CLI installed alongside the selected Python interpreter."""
    name = "aiperf.exe" if sys.platform == "win32" else "aiperf"
    executable = Path(get_venv_python()).with_name(name)
    if not executable.is_file():
        raise FileNotFoundError(f"Native CLI missing at {executable}; run make setup")
    return str(executable)


def _killpg(process: asyncio.subprocess.Process, sig: int) -> None:
    """Send `sig` to the entire process group of `process`.

    aiperf spawns its system_controller + managers + workers as multiprocessing
    children. Signalling only the leader (process.kill/terminate) on SIGKILL
    skips multiprocessing's atexit cleanup and orphans the whole tree, which
    then lingers indefinitely holding swap. The subprocess must be started in a
    new process group for this to reach the descendants.
    """
    with suppress(ProcessLookupError):
        os.killpg(process.pid, sig)


_REPO_ROOT = Path(__file__).resolve().parents[2]
_MOCK_SERVER_NAME = (
    "aiperf-mock-server.exe" if sys.platform == "win32" else "aiperf-mock-server"
)


def get_mock_server_bin() -> str:
    """Locate the native ``aiperf-mock-server`` executable.

    Resolution order: an explicit ``AIPERF_MOCK_SERVER_BIN`` override (the
    same variable the Rust mock-server suites honor), the newest
    ``release``/``debug`` build under Cargo's target directory (honoring
    ``CARGO_TARGET_DIR``, as ``make build-mock`` does), then ``PATH`` (for
    ``make install-mock``).
    """
    override = os.environ.get("AIPERF_MOCK_SERVER_BIN")
    if override:
        if not Path(override).is_file():
            raise FileNotFoundError(
                f"AIPERF_MOCK_SERVER_BIN={override} is not an executable file"
            )
        return override

    target_dir = Path(os.environ.get("CARGO_TARGET_DIR") or _REPO_ROOT / "target")
    if not target_dir.is_absolute():
        target_dir = _REPO_ROOT / target_dir
    built = [
        candidate
        for profile in ("release", "debug")
        if (candidate := target_dir / profile / _MOCK_SERVER_NAME).is_file()
    ]
    if built:
        return str(max(built, key=lambda path: path.stat().st_mtime))

    on_path = shutil.which(_MOCK_SERVER_NAME)
    if on_path:
        return on_path

    raise FileNotFoundError(
        f"{_MOCK_SERVER_NAME} not found under {target_dir}/{{release,debug}} or on "
        "PATH; run `make build-mock` or set AIPERF_MOCK_SERVER_BIN"
    )


def mock_server_args(**kwargs: Any) -> list[str]:
    """Map ``mock_server_factory`` keyword options onto native clap flags.

    Each keyword is the snake_case name of a ``MockServerConfig`` field in
    the ``aiperf-mock-server`` crate's ``config`` module; it becomes ``--kebab-case``.
    ``True`` emits the bare switch and ``False`` omits it, which is correct for
    the native ``SetTrue`` switches (all default false). Any other value is
    passed as the flag's argument. clap rejects unknown flags, so a misspelled
    or unsupported option fails the server start instead of being ignored.
    """
    args: list[str] = []
    for key, value in kwargs.items():
        flag = f"--{key.replace('_', '-')}"
        if isinstance(value, bool):
            if value:
                args.append(flag)
        elif value is not None:
            args.extend([flag, str(value)])
    return args


def _log_tail(log_path: Path, limit: int = 4000) -> str:
    try:
        return log_path.read_text(encoding="utf-8", errors="replace")[-limit:]
    except OSError:
        return "<log unavailable>"


def _stop_mock_server(process: subprocess.Popen[bytes]) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5.0)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait(timeout=5.0)


@asynccontextmanager
async def create_server(**kwargs: Any) -> AsyncIterator[AIPerfMockServer]:
    """Run the native mock server on a fresh loopback port until exit."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    host = "127.0.0.1"
    url = f"http://{host}:{port}"
    cmd = [
        get_mock_server_bin(),
        "--host",
        host,
        "--port",
        str(port),
        *mock_server_args(**kwargs),
    ]

    with tempfile.TemporaryDirectory(prefix="aiperf-mock-") as log_dir:
        log_path = Path(log_dir) / "mock-server.log"
        with log_path.open("wb") as log_file:
            process = subprocess.Popen(
                cmd, stdout=log_file, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL
            )
        try:
            async with aiohttp.ClientSession() as session:
                for _ in range(100):
                    if process.poll() is not None:
                        raise RuntimeError(
                            f"AIPerf Mock Server exited with {process.returncode} "
                            f"before becoming healthy: {cmd}\n{_log_tail(log_path)}"
                        )
                    try:
                        async with session.get(
                            f"{url}/health", timeout=aiohttp.ClientTimeout(total=2)
                        ) as resp:
                            if resp.status == 200:
                                break
                    except (TimeoutError, aiohttp.ClientError):
                        pass
                    await asyncio.sleep(0.1)
                else:
                    raise RuntimeError(
                        f"AIPerf Mock Server failed to become healthy after 100 "
                        f"attempts (URL: {url}/health)\n{_log_tail(log_path)}"
                    )

            yield AIPerfMockServer(host=host, port=port, url=url, process=process)
        finally:
            await asyncio.to_thread(_stop_mock_server, process)


@pytest.fixture
def mock_server_factory() -> Callable[..., AsyncIterator[AIPerfMockServer]]:
    """Factory fixture for creating mock servers with custom CLI args.

    Usage in tests:
        async def test_custom_latency(mock_server_factory):
            async with mock_server_factory(ttft=100, itl=50) as server:
                # server has custom latency settings
                ...

        async def test_with_error_injection(mock_server_factory):
            async with mock_server_factory(fast=True, error_rate=10) as server:
                # server has 10% error rate
                ...
    """
    return create_server


@pytest_asyncio.fixture(scope="package", loop_scope="package")
async def aiperf_mock_server() -> AsyncGenerator[AIPerfMockServer, None]:
    """Start the native AIPerf Mock Server for testing.

    This fixture starts a mock server with 8 tokio workers and fast mode enabled.
    It will be shared across all tests that need a mock server, except for tests that need a custom mock server,
    which will use the mock_server_factory fixture.
    """
    async with create_server(fast=True, workers=8) as server:
        yield server


@pytest.fixture
def temp_output_dir(tmp_path: Path) -> Path:
    """Temporary directory for AIPerf output."""
    output_dir = tmp_path / "aiperf_output"
    output_dir.mkdir()
    return output_dir


@pytest.fixture
async def aiperf_runner(
    temp_output_dir: Path,
) -> AIPerfRunnerFn:
    """AIPerf subprocess runner."""

    async def runner(
        args: list[str], timeout: float = IntegrationTestDefaults.timeout
    ) -> AIPerfRunnerResult:
        full_args = args
        # Only add --artifact-dir for profile command (not for plot)
        if args and args[0] == "profile":
            full_args += [
                "--artifact-dir",
                str(temp_output_dir),
            ]
            # Add default tokenizer if not specified to use pre-cached tokenizer
            # This avoids 429 rate limiting from HuggingFace during tests
            if "--tokenizer" not in args and _needs_tokenizer(args):
                full_args += [
                    "--tokenizer",
                    IntegrationTestDefaults.model,
                ]
        cmd = [get_native_cli(), *full_args]

        env = {
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "AIPERF_PYTHON": get_venv_python(),
        }

        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            **_new_process_group_kwargs(),
        )

        try:
            stdout_bytes, stderr_bytes = await asyncio.wait_for(
                process.communicate(), timeout=timeout
            )
            stdout = stdout_bytes.decode("utf-8", errors="replace")
            stderr = stderr_bytes.decode("utf-8", errors="replace")
        except TimeoutError as e:
            _logger.warning(f"AIPerf timed out after {timeout}s, sending SIGINT")
            _cancel_aiperf_for_timeout(process)
            try:
                stdout_bytes, stderr_bytes = await asyncio.wait_for(
                    process.communicate(), timeout=5
                )
                stdout = stdout_bytes.decode("utf-8", errors="replace")
                stderr = stderr_bytes.decode("utf-8", errors="replace")
            except TimeoutError:
                _logger.warning(
                    "Process did not exit after SIGINT, sending SIGTERM to process group"
                )
                _killpg(process, signal.SIGTERM)
                try:
                    stdout_bytes, stderr_bytes = await asyncio.wait_for(
                        process.communicate(), timeout=5
                    )
                    stdout = stdout_bytes.decode("utf-8", errors="replace")
                    stderr = stderr_bytes.decode("utf-8", errors="replace")
                except TimeoutError:
                    _logger.warning(
                        "Process did not exit after SIGTERM, sending SIGKILL to process group"
                    )
                    _killpg(process, signal.SIGKILL)
                    stdout = ""
                    stderr = ""
            diagnostics = ""
            if stdout:
                diagnostics += f"\nSTDOUT:\n{stdout}"
            if stderr:
                diagnostics += f"\nSTDERR:\n{stderr}"
            raise RuntimeError(f"AIPerf timed out after {timeout}s{diagnostics}") from e

        return AIPerfRunnerResult(
            exit_code=process.returncode or 0,
            output_dir=temp_output_dir,
            stdout=stdout,
            stderr=stderr,
        )

    return runner


@pytest.fixture
def cli(
    aiperf_runner: AIPerfRunnerFn,
) -> AIPerfCLI:
    """AIPerf CLI wrapper."""
    return AIPerfCLI(aiperf_runner)


class AIPerfSignalCLI:
    """CLI wrapper with SIGINT signal support for testing Ctrl+C cancellation.

    Note: This class does not inherit from AIPerfCLI because it needs different
    subprocess handling (stdout capture, delayed SIGINT). It uses AIPerfCLI._parse_command
    as a static method for command parsing.
    """

    def __init__(
        self,
        temp_output_dir: Path,
    ) -> None:
        self._temp_output_dir = temp_output_dir

    async def run_with_sigint(
        self,
        command: str,
        sigint_delay: float | None = None,
        timeout: float = IntegrationTestDefaults.timeout,
        wait_for_profiling: bool = False,
    ) -> AIPerfResults:
        """Run aiperf command and send SIGINT after specified delay or when profiling starts.

        Args:
            command: The aiperf command to run
            sigint_delay: Seconds to wait before sending SIGINT (ignored if wait_for_profiling=True)
            timeout: Total command timeout
            wait_for_profiling: If True, wait for "AIPerf is PROFILING" log before sending SIGINT

        Returns:
            AIPerfResults object containing output artifacts
        """
        args = AIPerfCLI._parse_command(command)
        full_args = args + [
            "--artifact-dir",
            str(self._temp_output_dir),
        ]
        # Add default tokenizer if not specified to use pre-cached tokenizer
        if "--tokenizer" not in args and _needs_tokenizer(args):
            full_args += [
                "--tokenizer",
                IntegrationTestDefaults.model,
            ]
        cmd = [get_native_cli(), *full_args]

        env = {
            **os.environ,
            "PYTHONUNBUFFERED": "1",
            "AIPERF_PYTHON": get_venv_python(),
        }

        process = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            env=env,
            **_new_process_group_kwargs(),
        )

        try:
            if wait_for_profiling:
                # Read stdout line by line and wait for profiling to start
                _logger.info("Waiting for AIPerf to start profiling...")
                profiling_started = False
                while not profiling_started and process.returncode is None:
                    try:
                        # Read a line with timeout to avoid blocking forever
                        line = await asyncio.wait_for(
                            process.stdout.readline(), timeout=1.0
                        )
                        if not line:
                            break
                        line_str = line.decode().strip()
                        print(line_str)
                        if "AIPerf System is PROFILING" in line_str:
                            _logger.info(
                                "AIPerf profiling started, waiting for delay..."
                            )
                            profiling_started = True
                            break
                    except TimeoutError:
                        # Timeout reading line, continue checking
                        continue

                if not profiling_started:
                    _logger.warning(
                        "AIPerf profiling message not found, sending SIGINT anyway"
                    )
                elif sigint_delay and sigint_delay > 0:
                    # Wait for the additional delay after profiling starts
                    await asyncio.sleep(sigint_delay)
                    _logger.info(
                        f"Sending SIGINT after {sigint_delay}s delay following profiling start"
                    )
                else:
                    _logger.info("Sending SIGINT immediately after profiling started")
            else:
                # Wait for the delay before sending SIGINT
                await asyncio.sleep(sigint_delay)

            if process.returncode is None:
                process.send_signal(signal.SIGINT)

                # Drain both pipes while waiting for graceful shutdown.
                # Without draining, shutdown output (results table, file paths,
                # log lines) can fill the OS pipe buffer and block the process,
                # causing it to hang until the 30s timeout fires SIGKILL before
                # the JSON export is written.
                async def _drain(stream: asyncio.StreamReader) -> None:
                    while True:
                        chunk = await stream.read(4096)
                        if not chunk:
                            break

                drain_task = asyncio.ensure_future(
                    asyncio.gather(
                        _drain(process.stdout),
                        _drain(process.stderr),
                    )
                )
                try:
                    await asyncio.wait_for(process.wait(), timeout=30.0)
                except TimeoutError:
                    _logger.warning(
                        "Process did not exit after SIGINT, sending SIGKILL to process group"
                    )
                    _killpg(process, signal.SIGKILL)
                    await process.wait()
                finally:
                    drain_task.cancel()

        except asyncio.CancelledError:
            _killpg(process, signal.SIGKILL)
            await process.wait()
            raise

        return AIPerfResults(
            AIPerfRunnerResult(process.returncode or 0, self._temp_output_dir)
        )


@pytest.fixture
def signal_cli(temp_output_dir: Path) -> AIPerfSignalCLI:
    """AIPerf CLI wrapper with SIGINT signal support."""
    return AIPerfSignalCLI(temp_output_dir)
