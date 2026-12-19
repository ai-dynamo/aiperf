# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Behavior tests for the isolated-port external CPU benchmark vLLM proof runner."""

from __future__ import annotations

import ctypes
import os
import platform
import re
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import tempfile
import textwrap
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import suppress
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import psutil
import pytest
from filelock import FileLock

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
RUNNER = REPOSITORY_ROOT / "tools/run-vllm-rust-grpc-cpu.sh"

ARCHIVE_SHA256 = "6bf08ff596b4999692bd9fbb0843d2c19dfc8c0c409f18ebacb4898e780ce066"
LOCK_SHA256 = "3c8dc729b91e69b2eec65f12205d4dea7966402d27de1922b4d58fb8605b256e"
PATCH_SHA256 = "7b27d6b60acc8aac700dca7befb33515b70b110ef5c125f0c40313dbdee531fd"


@pytest.fixture(autouse=True)
def exclusive_runner_ports(tmp_path_factory: pytest.TempPathFactory) -> Iterator[None]:
    """Keep fixed-port proofs exclusive through their cleanup assertions."""

    # Worksteal can distribute this module across workers. Their base temp
    # directories share a parent, so the lock covers all of this session's
    # workers, including tests that deliberately occupy launcher defaults.
    lock = tmp_path_factory.getbasetemp().parent / "vllm-rust-grpc-cpu-ports.lock"
    # Several Windows fixtures may queue behind their 120-second runner guard.
    with FileLock(str(lock), timeout=600):
        yield


def bash_executable() -> str:
    """Use Git's MSYS shell on Windows, never the System32 WSL launcher."""

    if sys.platform != "win32":
        return "bash"
    git = shutil.which("git")
    if git is not None:
        for parent in Path(git).parents:
            candidate = parent / "bin/bash.exe"
            if candidate.is_file():
                return str(candidate)
    raise AssertionError("Windows shell tests require Git for Windows bash.exe")


def bash_command(script: Path, *arguments: str) -> list[str]:
    """Pin the shell, Python interpreter and shell PATH in the same host runtime."""

    bash = bash_executable()
    if sys.platform != "win32":
        return [bash, str(script), *arguments]
    # Native Python is used deliberately; no Store python3 alias or WSL process.
    # Reconfigure newline translation before executing the runner's inline Python.
    # Git's bin/bash.exe is a redirector that prepends system tools to PATH.
    # After fixture setup, exec the running interpreter ($BASH), not that wrapper.
    bootstrap = (
        "import sys; sys.stdout.reconfigure(newline='\\n'); "
        "sys.stderr.reconfigure(newline='\\n'); sys.argv=sys.argv[1:]; "
        "exec(compile(sys.stdin.read(), '<runner-inline>', 'exec'))"
    )
    setup = (
        'export PATH="$(dirname "$BASH"):/usr/bin:$PATH"; '
        'if [[ -n "${AIPERF_TEST_BIN:-}" ]]; then '
        'export PATH="$(cygpath -u "$AIPERF_TEST_BIN"):$PATH"; fi; '
        f"python3() {{ {shlex.quote(Path(sys.executable).as_posix())} -c "
        f'{shlex.quote(bootstrap)} "$@"; }}; export -f python3; '
        'exec "$BASH" "$@"'
    )
    return [
        bash,
        "--noprofile",
        "--norc",
        "-c",
        setup,
        "runner",
        script.as_posix(),
        *arguments,
    ]


def native_shell_path(path: str) -> Path:
    """Translate Git Bash's reported MSYS paths before native Python reads them."""

    if sys.platform == "win32":
        path = subprocess.check_output(
            [
                bash_executable(),
                "--noprofile",
                "--norc",
                "-c",
                'exec /usr/bin/cygpath -w -- "$1"',
                "runner-path",
                path,
            ],
            text=True,
            timeout=5,
        ).rstrip("\r\n")
    return Path(path)


def write_executable(path: Path, contents: str) -> None:
    """Create an executable fixture program."""

    path.write_text(textwrap.dedent(contents), encoding="utf-8", newline="\n")
    path.chmod(0o755)


def runner_script(tmp_path: Path) -> Path:
    """Materialize shell text as LF even with a Windows autocrlf checkout."""

    if sys.platform != "win32":
        return RUNNER
    script = tmp_path / "runner-source.sh"
    write_executable(script, RUNNER.read_text(encoding="utf-8"))
    return script


def write_external_cpu_benchmark(tmp_path: Path) -> Path:
    """Create a provenance-valid miniature external CPU benchmark fixture."""

    benchmark = tmp_path / "external-cpu-benchmark"
    rust = benchmark / "sources/vllm/rust"
    rust.mkdir(parents=True)
    (rust / "Cargo.toml").write_text("[workspace]\n", encoding="utf-8", newline="\n")
    (rust / "Cargo.lock").write_text("fixture lock\n", encoding="utf-8", newline="\n")
    (rust / "marker").write_text("patched\n", encoding="utf-8", newline="\n")
    (benchmark / "tokenizer").mkdir()
    (benchmark / "tokenizer/tokenizer.json").write_text(
        "{}\n", encoding="utf-8", newline="\n"
    )
    (benchmark / "locks").mkdir()
    (benchmark / "locks/vllm-Cargo.lock").write_text(
        "fixture lock\n", encoding="utf-8", newline="\n"
    )
    (benchmark / "patches").mkdir()
    (benchmark / "patches/vllm-mock.patch").write_text(
        textwrap.dedent(
            """\
        diff --git a/rust/marker b/rust/marker
        --- a/rust/marker
        +++ b/rust/marker
        @@ -1 +1 @@
        -original
        +patched
        """
        ),
        encoding="utf-8",
        newline="\n",
    )
    (benchmark / "inputs.lock.json").write_text(
        """\
        {
          "sources": {"vllm": {
            "repository": "vllm-project/vllm",
            "revision": "e30bf70c5dfb90fd9b31a8f4692b49df9b223704",
            "archive_sha256": "6bf08ff596b4999692bd9fbb0843d2c19dfc8c0c409f18ebacb4898e780ce066"
          }},
          "patches_and_locks": {
            "locks/vllm-Cargo.lock": "3c8dc729b91e69b2eec65f12205d4dea7966402d27de1922b4d58fb8605b256e",
            "patches/vllm-mock.patch": "7b27d6b60acc8aac700dca7befb33515b70b110ef5c125f0c40313dbdee531fd"
          }
        }
        """,
        encoding="utf-8",
        newline="\n",
    )
    (benchmark / "downloads").mkdir()
    with tarfile.open(benchmark / "downloads/vllm.tar.gz", "w:gz") as archive:
        for source, arcname in [
            ((rust / "Cargo.toml"), "vllm/rust/Cargo.toml"),
            ((rust / "Cargo.lock"), "vllm/rust/Cargo.lock"),
            (tmp_path / "archive-marker", "vllm/rust/marker"),
        ]:
            if source.name == "archive-marker":
                source.write_text("original\n", encoding="utf-8", newline="\n")
            archive.add(source, arcname=arcname)
    (benchmark / "campaign").mkdir()
    write_executable(
        benchmark / "campaign/launch_vllm.sh",
        """\
        #!/usr/bin/env bash
        set -euo pipefail
        run_dir="$1"
        mkdir -p "$run_dir"
        "$BENCH_ROOT/bin/vllm-mock-engine" --port 30000 >"$run_dir/mock.log" 2>&1 &
        echo $! >"$run_dir/mock.pid"
        "$BENCH_ROOT/bin/vllm-rs" serve "$BENCH_ROOT/tokenizer" --grpc-port 50051 --handshake-port 29550 >"$run_dir/frontend.log" 2>&1 &
        echo $! >"$run_dir/frontend.pid"
        wait
        """,
    )
    return benchmark


def write_runner_dependencies(tmp_path: Path) -> tuple[Path, Path]:
    """Provide deterministic build/test stubs below the runner's process boundary."""

    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    cargo_log = tmp_path / "cargo-test-env"
    write_executable(
        bin_dir / "sha256sum",
        f"""\
        #!/usr/bin/env bash
        case "$1" in
          *.tar.gz) echo "{ARCHIVE_SHA256}  $1" ;;
          *vllm-mock.patch) echo "{PATCH_SHA256}  $1" ;;
          *Cargo.lock) echo "{LOCK_SHA256}  $1" ;;
          *) exit 1 ;;
        esac
        """,
    )
    write_executable(
        bin_dir / "file",
        """\
        #!/usr/bin/env bash
        echo "$1: ELF 64-bit LSB executable, x86-64"
        """,
    )
    write_executable(
        bin_dir / "seq",
        """\
        #!/usr/bin/env bash
        for ((value = 1; value <= 20; value++)); do
          echo "$value"
        done
        """,
    )
    write_executable(
        bin_dir / "cargo",
        """\
        #!/usr/bin/env bash
        set -euo pipefail
        if [[ "$*" == *"--release"* ]]; then
          mkdir -p "$CARGO_TARGET_DIR/release"
          cat >"$CARGO_TARGET_DIR/release/vllm-rs" <<'SH'
        #!/usr/bin/env bash
        exec "$AIPERF_TEST_PYTHON" "$AIPERF_TEST_FRONTEND" "$@"
        SH
          cat >"$CARGO_TARGET_DIR/release/vllm-mock-engine" <<'SH'
        #!/usr/bin/env bash
        exec "$AIPERF_TEST_PYTHON" "$AIPERF_TEST_MOCK" "$@"
        SH
          chmod 0755 "$CARGO_TARGET_DIR/release/vllm-rs" "$CARGO_TARGET_DIR/release/vllm-mock-engine"
        else
          env | grep '^AIPERF_VLLM_RUST_GRPC_CPU_' | sort >"$CARGO_TEST_ENV_FILE"
          pwd -P >"$CARGO_TEST_ENV_FILE.cwd"
        fi
        """,
    )
    # Keep workers alive past the runner guard so natural expiry cannot look
    # like successful ownership-based cleanup on a slow Windows host.
    worker_lifetime = 240 if sys.platform == "win32" else 30
    for role in ("frontend", "mock"):
        write_executable(
            tmp_path / f"{role}.py",
            f"""\
            import os
            import socket
            import sys
            import time
            from pathlib import Path

            role = {role!r}
            Path(os.environ[role.upper() + "_ARGUMENTS_FILE"]).write_text(
                "\\n".join(sys.argv[1:]), encoding="utf-8", newline="\\n"
            )
            Path(os.environ[role.upper() + "_NATIVE_PID_FILE"]).write_text(
                str(os.getpid()), encoding="utf-8"
            )
            if role == "frontend":
                port = int(sys.argv[sys.argv.index("--grpc-port") + 1])
                listener = socket.socket()
                listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                listener.bind(("127.0.0.1", port))
                listener.listen()
            time.sleep({worker_lifetime})
            """,
        )
    return bin_dir, cargo_log


def runner_functions() -> tuple[str, str, str]:
    """Separate definitions from execution without copying the runner's logic."""

    source = RUNNER.read_text(encoding="utf-8")
    functions, marker, body = source.partition("trap stop_launcher EXIT INT TERM")
    assert marker, "runner harness must include the EXIT trap"
    return functions, marker, body


def portable_host_dependencies(tmp_path: Path, *, shell_pids: bool = True) -> str:
    """Adapt only Linux host queries; retain real PID, executable and socket checks.

    The production proof and its Rust consumer require x86-64 Linux /proc. These
    unit tests already replace the build/native binaries. On other hosts, psutil
    supplies their process observations, not successful ownership answers. Linux
    x86-64 keeps exercising the original /proc implementation by default.
    """

    inspector = tmp_path / "inspect-process.py"
    inspector.write_text(
        textwrap.dedent(
            """\
            import os
            import sys
            import time
            import psutil

            sys.stdout.reconfigure(newline="\\n")
            sys.stderr.reconfigure(newline="\\n")
            operation, pid, *arguments = sys.argv[1:]

            def record(state):
                if os.environ.get("AIPERF_TEST_PROCESS_DIAGNOSTICS") == "1":
                    numeric_pid = int(pid) if len(pid) <= 10 and pid.isascii() and pid.isdigit() else 0
                    started = int(os.environ.get("AIPERF_TEST_STARTED_NS", time.monotonic_ns()))
                    elapsed_ms = max(0, (time.monotonic_ns() - started) // 1_000_000)
                    line = f"vllm fixture observer: op={operation} pid={numeric_pid} state={state} elapsed_ms={elapsed_ms}"
                    print(line, file=sys.stderr, flush=True)
                    observations = os.environ.get("AIPERF_TEST_OBSERVATIONS_FILE")
                    if observations:
                        with open(observations, "a", encoding="utf-8", newline="\\n") as stream:
                            stream.write(line + "\\n")

            record("begin")
            try:
                process = psutil.Process(int(pid))
                if process.status() == psutil.STATUS_ZOMBIE:
                    record("zombie")
                    raise SystemExit(1)
                if operation == "starttime":
                    print(process.create_time())
                elif operation == "executable":
                    print(process.exe())
                elif operation == "alive":
                    pass
                elif operation == "listener":
                    port = int(arguments[0])
                    owns_listener = any(
                        connection.status == psutil.CONN_LISTEN
                        and connection.laddr.port == port
                        for connection in process.net_connections(kind="tcp")
                    )
                    record("success" if owns_listener else "not-listening")
                    raise SystemExit(0 if owns_listener else 1)
                else:
                    raise SystemExit(2)
                record("success")
            except psutil.NoSuchProcess:
                record("missing")
                raise SystemExit(1)
            except psutil.AccessDenied:
                record("denied")
                raise SystemExit(1)
            except (psutil.Error, ValueError):
                record("error")
                raise SystemExit(1)
            """
        ),
        encoding="utf-8",
        newline="\n",
    )
    inspect_command = (
        f"{shlex.quote(Path(sys.executable).as_posix())} "
        f"{shlex.quote(inspector.as_posix())}"
    )
    pid = '"$1"'
    adapters = ""
    if sys.platform == "win32":
        if shell_pids:
            # Bash $! is an MSYS PID, psutil takes a Windows PID. Do not assume
            # their integer values happen to match or infer ownership from ps.
            adapters = 'native_pid() { cat "/proc/$1/winpid"; }\n'
            pid = '"$(native_pid "$1")"'
        else:
            # These harnesses receive native Python PIDs, not Bash $! values.
            # Only signal-zero probes are needed; never call Windows os.kill(0).
            adapters = (
                'kill() { [[ "$1" == -0 ]] || return 2; '
                f'{inspect_command} alive "$2"; }}\n'
            )
    return adapters + textwrap.dedent(
        f"""\
        # Test-only host adapter; no production trust or ownership overrides.
        uname() {{ [[ "$*" == '-m' ]] && printf '%s\\n' x86_64; }}
        process_starttime() {{ {inspect_command} starttime {pid}; }}
        process_executable() {{ {inspect_command} executable {pid}; }}
        frontend_owns_grpc_listener() {{ {inspect_command} listener {pid} "$GRPC_PORT"; }}
        """
    )


def observed_cleanup_functions(functions: str) -> str:
    """Trace the real cleanup boundaries without copying or replacing their logic."""

    for name in ("stop_owned_process", "stop_launcher"):
        signature = f"{name}() {{"
        assert functions.count(signature) == 1
        functions = functions.replace(signature, f"fixture_original_{signature}")
    return functions + textwrap.dedent(
        """\
        fixture_cleanup_stage() {
            local line
            printf -v line 'vllm fixture cleanup: stage=%s elapsed_s=%s' "$1" "$SECONDS"
            printf '%s\\n' "$line" >&2
            if [[ -n "${AIPERF_TEST_OBSERVATIONS_FILE:-}" ]]; then
                printf '%s\\n' "$line" >> "$AIPERF_TEST_OBSERVATIONS_FILE"
            fi
        }
        stop_owned_process() {
            local role=other status=0
            case "$1" in
                'native vLLM frontend') role=frontend ;;
                'native vLLM mock-engine') role=mock ;;
            esac
            fixture_cleanup_stage "${role}-stop-begin"
            fixture_original_stop_owned_process "$@" || status=$?
            fixture_cleanup_stage "${role}-stop-end"
            return "$status"
        }
        stop_launcher() {
            local status=0
            fixture_cleanup_stage launcher-stop-begin
            fixture_original_stop_launcher || status=$?
            fixture_cleanup_stage launcher-stop-end
            return "$status"
        }
        """
    )


def runner_timeout_diagnostics(
    tmp_path: Path,
    stderr: str | bytes | None,
    *,
    sample_boundary: str = "after_runner_reap",
) -> str:
    """Retain bounded facts, with the native-presence sampling boundary explicit."""
    assert sample_boundary in ("before_runner_kill", "after_runner_reap")

    if isinstance(stderr, bytes):
        stderr = stderr[-8192:].decode("utf-8", errors="replace")
    else:
        stderr = (stderr or "")[-8192:]
    observation = re.compile(
        r"vllm fixture observer: op=(?:starttime|executable|alive|listener) "
        r"pid=[0-9]{1,10} state=(?:begin|success|not-listening|zombie|missing|denied|error)"
        r"(?: elapsed_ms=[0-9]{1,12})?"
    )
    cleanup = re.compile(
        r"vllm fixture cleanup: stage=(?:launcher|frontend|mock|other)-stop-(?:begin|end) "
        r"elapsed_s=[0-9]{1,8}"
    )
    observations = [line for line in stderr.splitlines() if observation.fullmatch(line)]
    cleanup_stages = [line for line in stderr.splitlines() if cleanup.fullmatch(line)]
    facts = [
        f"{role}_started={(tmp_path / f'{role}-native.pid').is_file()}"
        for role in ("frontend", "mock")
    ]
    facts.append(f"cargo_proof_started={(tmp_path / 'cargo-test-env').is_file()}")
    for role in ("frontend", "mock"):
        try:
            with (tmp_path / f"{role}-native.pid").open(encoding="utf-8") as stream:
                value = stream.read(32)
            if not re.fullmatch(r"[1-9][0-9]{0,9}", value):
                state = "invalid"
            else:
                process = psutil.Process(int(value))
                state = (
                    "zombie" if process.status() == psutil.STATUS_ZOMBIE else "alive"
                )
        except (FileNotFoundError, psutil.NoSuchProcess):
            state = "missing"
        except psutil.AccessDenied:
            state = "denied"
        except UnicodeError:
            state = "invalid"
        except (OSError, psutil.Error):
            state = "error"
        # Presence is diagnostic only, never authority to signal this PID.
        facts.append(f"{role}_native_state_{sample_boundary}={state}")
    return (
        "vllm fixture timeout diagnostics: "
        + " ".join(facts)
        + "\n"
        + "\n".join([*observations[-8:], *cleanup_stages[-8:]])
    )


def persist_timeout_snapshot(tmp_path: Path, witness: str) -> None:
    """Persist only allowlisted pre-kill facts before pipe cleanup can block."""
    assert re.fullmatch(r"vllm fixture runner: process_exited=(?:True|False)", witness)
    try:
        with (tmp_path / "runner-observations.log").open("rb") as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 8192))
            observations = stream.read(8192)
    except FileNotFoundError:
        observations = b""
    snapshot = (
        witness
        + "\n"
        + runner_timeout_diagnostics(
            tmp_path, observations, sample_boundary="before_runner_kill"
        )
    )
    # GitHub uploads this dedicated directory, never raw role logs or pytest
    # output. Exclusive creation prevents another worker's evidence being lost.
    destination = (
        Path(os.environ.get("RUNNER_TEMP", str(tmp_path))) / "aiperf-vllm-timeouts"
    )
    destination.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        newline="\n",
        prefix="timeout-",
        suffix=".log",
        dir=destination,
        delete=False,
    ) as stream:
        stream.write(snapshot)


def run_observed_command(
    command: list[str],
    *,
    cwd: Path,
    env: dict[str, str],
    timeout: float,
    on_timeout: Callable[[str], None] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Retain subprocess.run's timeout behavior, plus exit-vs-pipe evidence.

    On Windows, communicate's reader threads wait for pipe EOF before wait().
    An inherited stdout handle can therefore time out even after the direct
    command exits. Poll BEFORE killing it so the diagnostic distinguishes that
    case from a runner still executing. Keep the same kill/reap behavior as
    subprocess.run, including Windows' final communicate after killing it.
    """
    with subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    ) as process:
        try:
            stdout, stderr = process.communicate(timeout=timeout)
        except subprocess.TimeoutExpired as error:
            witness = (
                f"vllm fixture runner: process_exited={process.poll() is not None}"
            )
            error.add_note(witness)
            if on_timeout is not None:
                try:
                    on_timeout(witness)
                except OSError:
                    # Diagnostics must not replace the original failure or skip
                    # the existing kill/reap path if evidence storage fails.
                    error.add_note("vllm fixture snapshot: saved=False")
            process.kill()
            if sys.platform == "win32":
                error.stdout, error.stderr = process.communicate()
            else:
                process.wait()
            raise
        except BaseException:
            process.kill()
            raise
        return subprocess.CompletedProcess(command, process.wait(), stdout, stderr)


def run_runner(
    tmp_path: Path,
    *,
    override_ports: bool,
    selected_ports: tuple[str, str, str] | None = None,
    mutate_launcher: Callable[[str], str] | None = None,
    portable_host: bool | None = None,
    cwd: Path = REPOSITORY_ROOT,
    extra_env: dict[str, str] | None = None,
    relative_runner: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run the real shell runner against the miniature launcher fixture."""

    benchmark = write_external_cpu_benchmark(tmp_path)
    if mutate_launcher is not None:
        launcher = benchmark / "campaign/launch_vllm.sh"
        launcher.write_text(
            mutate_launcher(launcher.read_text(encoding="utf-8")),
            encoding="utf-8",
            newline="\n",
        )
    bin_dir, cargo_log = write_runner_dependencies(tmp_path)
    native = tmp_path / "native-aiperf"
    write_executable(native, "#!/usr/bin/env bash\nexit 0\n")
    environment = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "AIPERF_TEST_BIN": bin_dir.as_posix(),
        "AIPERF_TEST_PROCESS_DIAGNOSTICS": "1",
        "AIPERF_TEST_OBSERVATIONS_FILE": (
            tmp_path / "runner-observations.log"
        ).as_posix(),
        # Windows venv python.exe is a redirector: its child, not its own PID,
        # owns the socket. These workers need only stdlib, so exec the actual
        # running interpreter. Keep sys.executable for the psutil observer.
        "AIPERF_TEST_PYTHON": Path(psutil.Process().exe()).as_posix(),
        "AIPERF_TEST_FRONTEND": (tmp_path / "frontend.py").as_posix(),
        "AIPERF_TEST_MOCK": (tmp_path / "mock.py").as_posix(),
        "TMPDIR": tmp_path.as_posix(),
        # The miniature archive/patch is byte-exact on every host. Do not let
        # developer or system Git newline settings rewrite the verified tree.
        "GIT_CONFIG_COUNT": "1",
        "GIT_CONFIG_KEY_0": "core.autocrlf",
        "GIT_CONFIG_VALUE_0": "false",
        "AIPERF_VLLM_RUST_GRPC_CPU_EXTERNAL_BENCHMARK_ROOT": benchmark.as_posix(),
        "AIPERF_NATIVE_BIN": native.as_posix(),
        "CARGO_TEST_ENV_FILE": cargo_log.as_posix(),
        "FRONTEND_ARGUMENTS_FILE": (tmp_path / "frontend-arguments").as_posix(),
        "MOCK_ARGUMENTS_FILE": (tmp_path / "mock-arguments").as_posix(),
        "FRONTEND_NATIVE_PID_FILE": (tmp_path / "frontend-native.pid").as_posix(),
        "MOCK_NATIVE_PID_FILE": (tmp_path / "mock-native.pid").as_posix(),
    }
    if override_ports:
        mock_port, grpc_port, distributed_port = selected_ports or (
            "41110",
            "41111",
            "41112",
        )
        environment.update(
            {
                "AIPERF_VLLM_RUST_GRPC_CPU_MOCK_PORT": mock_port,
                "AIPERF_VLLM_RUST_GRPC_CPU_GRPC_PORT": grpc_port,
                "AIPERF_VLLM_RUST_GRPC_CPU_DISTRIBUTED_PORT": distributed_port,
            }
        )
    environment.update(extra_env or {})
    if portable_host is None:
        portable_host = sys.platform != "linux" or platform.machine() != "x86_64"
    runner = RUNNER
    if portable_host:
        functions, marker, body = runner_functions()
        runner = tmp_path / "runner-harness.sh"
        runner.write_text(
            observed_cleanup_functions(functions)
            + portable_host_dependencies(tmp_path)
            + marker
            + body,
            encoding="utf-8",
            newline="\n",
        )
    if relative_runner:
        # Invoke by a path relative to ``cwd`` so a CDPATH lookup is exercised.
        runner = Path(os.path.relpath(runner, cwd))
    environment["AIPERF_TEST_STARTED_NS"] = str(time.monotonic_ns())
    try:
        completed = run_observed_command(
            bash_command(runner),
            cwd=cwd,
            env=environment,
            # Windows CI hit the 45s guard while the runner was executing.
            # Post-timeout diagnostics recorded proof startup and observations/
            # cleanup through 59-64s. Allow 120s on Windows; POSIX retains 15s.
            # These allowances are not performance guarantees.
            # This bounds the test fixture, not a benchmark or CI job.
            timeout=120 if sys.platform == "win32" else 15,
            on_timeout=lambda witness: persist_timeout_snapshot(tmp_path, witness),
        )
    except subprocess.TimeoutExpired as error:
        error.add_note(runner_timeout_diagnostics(tmp_path, error.stderr))
        raise
    completed.cargo_test_env = cargo_log  # type: ignore[attr-defined]
    completed.frontend_arguments = tmp_path / "frontend-arguments"  # type: ignore[attr-defined]
    completed.mock_arguments = tmp_path / "mock-arguments"  # type: ignore[attr-defined]
    return completed


def test_fixture_workers_use_the_running_interpreter_not_a_venv_redirector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A native venv launcher PID is not the interpreter PID that owns its socket."""

    executable = Path(psutil.Process().exe()).as_posix()
    redirector = tmp_path / "venv/Scripts/python.exe"
    monkeypatch.setattr(sys, "executable", str(redirector))

    def capture(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        assert kwargs["env"]["AIPERF_TEST_PYTHON"] == executable
        # The observer still needs the venv's installed psutil, unlike workers.
        harness = (tmp_path / "runner-harness.sh").read_text(encoding="utf-8")
        assert shlex.quote(redirector.as_posix()) in harness
        return subprocess.CompletedProcess(command, 0, "", "")

    monkeypatch.setattr(sys.modules[__name__], "run_observed_command", capture)
    run_runner(tmp_path, override_ports=True, portable_host=True)


def test_a_redirector_parent_cannot_stand_in_for_its_listener_child(
    tmp_path: Path,
) -> None:
    """Real sockets/processes reproduce the Windows venv launcher's PID split."""

    executable = psutil.Process().exe()
    metadata = tmp_path / "listener-identity"
    worker = tmp_path / "listener.py"
    write_executable(
        worker,
        """\
        import os
        import socket
        import sys
        import time
        from pathlib import Path

        listener = socket.socket()
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        metadata = Path(sys.argv[1])
        temporary = metadata.with_suffix(".tmp")
        temporary.write_text(f"{os.getpid()} {listener.getsockname()[1]}", encoding="utf-8")
        temporary.replace(metadata)
        time.sleep(30)
        """,
    )
    redirector = tmp_path / "redirector.py"
    write_executable(
        redirector,
        """\
        import subprocess
        import sys

        raise SystemExit(subprocess.call(sys.argv[1:]))
        """,
    )
    proxy = subprocess.Popen(
        [executable, str(redirector), executable, str(worker), str(metadata)]
    )
    try:
        deadline = time.monotonic() + 5
        while not metadata.exists():
            assert proxy.poll() is None, (
                "redirector exited before starting its listener"
            )
            assert time.monotonic() < deadline, "listener did not report its identity"
            time.sleep(0.01)
        with metadata.open("rb") as stream:
            child_pid, port = map(int, stream.read(128).split())
        assert psutil.Process(child_pid).ppid() == proxy.pid
        functions, _, _ = runner_functions()
        harness = tmp_path / "redirector-observations.sh"
        write_executable(
            harness,
            functions
            + portable_host_dependencies(tmp_path, shell_pids=False)
            + 'GRPC_PORT="$3"\n'
            + '! frontend_owns_grpc_listener "$1" || exit 1\n'
            + 'frontend_owns_grpc_listener "$2"\n',
        )
        completed = subprocess.run(
            bash_command(harness, str(proxy.pid), str(child_pid), str(port)),
            capture_output=True,
            text=True,
            check=False,
            timeout=10,
        )
        assert completed.returncode == 0, completed.stdout + completed.stderr
    finally:
        if proxy.poll() is None:
            for child in psutil.Process(proxy.pid).children(recursive=True):
                with suppress(psutil.NoSuchProcess):
                    child.kill()
            try:
                proxy.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proxy.kill()
                proxy.wait(timeout=5)


@pytest.mark.parametrize("as_bytes", [False, True])
def test_timeout_diagnostics_keep_only_bounded_process_facts(
    tmp_path: Path, as_bytes: bool
) -> None:
    """Timeout evidence excludes raw stderr, secret-like text and fake records."""

    (tmp_path / "frontend-native.pid").write_text("123", encoding="utf-8")
    records = [
        f"vllm fixture observer: op=listener pid={pid} state=not-listening"
        for pid in range(1, 21)
    ]
    stderr = "raw-secret=" + "sensitive" * 2000 + "\n" + "\n".join(records)
    stderr += "\nvllm fixture observer: op=listener pid=token-secret state=error\n"
    diagnostics = runner_timeout_diagnostics(
        tmp_path, stderr.encode("utf-8") if as_bytes else stderr
    )
    assert (
        "frontend_started=True mock_started=False cargo_proof_started=False"
        in diagnostics
    )
    assert diagnostics.splitlines()[1:] == records[-8:]
    assert "secret" not in diagnostics
    assert len(diagnostics) < 1024


def test_timeout_diagnostics_separate_native_liveness_and_cleanup_progress(
    tmp_path: Path,
) -> None:
    (tmp_path / "frontend-native.pid").write_text(str(os.getpid()), encoding="utf-8")
    (tmp_path / "mock-native.pid").write_text("private-token", encoding="utf-8")
    stages = [
        f"vllm fixture cleanup: stage=launcher-stop-end elapsed_s={value}"
        for value in range(20)
    ]
    timed_observation = (
        "vllm fixture observer: op=starttime pid=0 state=error elapsed_ms=14000"
    )
    stderr = "\n".join(
        [
            timed_observation,
            *stages,
            "vllm fixture cleanup: stage=private-token elapsed_s=1",
            "vllm fixture cleanup: stage=launcher-stop-end elapsed_s=private-token",
        ]
    )
    diagnostics = runner_timeout_diagnostics(tmp_path, stderr)
    assert (
        "frontend_native_state_after_runner_reap=alive "
        "mock_native_state_after_runner_reap=invalid"
    ) in diagnostics
    assert diagnostics.splitlines()[1:] == [timed_observation, *stages[-8:]]
    assert "private-token" not in diagnostics
    assert len(diagnostics) < 4096


@pytest.mark.parametrize(
    "host_platform,expected_timeout", [("linux", 15), ("darwin", 15), ("win32", 120)]
)
def test_runner_timeout_retains_deadline_and_exception_type(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    host_platform: str,
    expected_timeout: int,
) -> None:
    """Healthy Windows startup gets headroom; expiration remains a failure."""
    monkeypatch.setattr(sys, "platform", host_platform)
    monkeypatch.setattr(
        sys.modules[__name__], "bash_command", lambda *_: ["fixture-runner"]
    )

    def timeout(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        assert kwargs["timeout"] == expected_timeout
        raise subprocess.TimeoutExpired(
            command,
            expected_timeout,
            stderr=b"vllm fixture observer: op=listener pid=123 state=begin\n",
        )

    monkeypatch.setattr(sys.modules[__name__], "run_observed_command", timeout)
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        run_runner(tmp_path, override_ports=True, portable_host=True)
    assert caught.value.timeout == expected_timeout
    assert "op=listener pid=123 state=begin" in caught.value.__notes__[0]


@pytest.mark.parametrize("windows", [False, True])
@pytest.mark.parametrize("exited", [False, True])
@pytest.mark.parametrize("snapshot_storage_fails", [False, True])
def test_timeout_observation_polls_before_kill_and_keeps_platform_reaping(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    windows: bool,
    exited: bool,
    snapshot_storage_fails: bool,
) -> None:
    error = subprocess.TimeoutExpired(["fixture"], 15, stderr="observations")
    process = Mock()
    process.__enter__ = Mock(return_value=process)
    process.__exit__ = Mock(return_value=False)
    process.communicate.side_effect = [error, ("late stdout", "late stderr")]
    process.poll.return_value = 0 if exited else None
    create = Mock(return_value=process)
    monkeypatch.setattr(subprocess, "Popen", create)
    monkeypatch.setattr(sys, "platform", "win32" if windows else "linux")

    def snapshot(witness: str):
        process.snapshot(witness)
        if snapshot_storage_fails:
            raise PermissionError("private-path-must-not-escape")

    with pytest.raises(subprocess.TimeoutExpired) as caught:
        run_observed_command(
            ["fixture"],
            cwd=tmp_path,
            env={},
            timeout=15,
            on_timeout=snapshot,
        )
    assert caught.value is error
    assert error.timeout == 15
    assert error.__notes__[0] == f"vllm fixture runner: process_exited={exited}"
    assert error.__notes__[1:] == (
        ["vllm fixture snapshot: saved=False"] if snapshot_storage_fails else []
    )
    calls = [call[0] for call in process.mock_calls]
    assert calls.index("poll") < calls.index("snapshot") < calls.index("kill")
    assert process.communicate.call_args_list[0].kwargs == {"timeout": 15}
    if windows:
        assert process.communicate.call_count == 2
        assert error.stdout == "late stdout" and error.stderr == "late stderr"
        process.wait.assert_not_called()
    else:
        assert process.communicate.call_count == 1
        process.wait.assert_called_once_with()
        assert error.stderr == "observations"


@pytest.mark.parametrize("readiness_error", [None, PermissionError, FileNotFoundError])
def test_genuinely_stalled_runner_fails_closed_and_is_reaped(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    readiness_error: type[OSError] | None,
) -> None:
    """Budget scaling must not turn a never-finishing command into success."""
    ready = tmp_path / "ready.pid"
    script = (
        "import os,sys,threading; from pathlib import Path; "
        "ready=Path(sys.argv[1]); temporary=ready.with_suffix('.tmp'); "
        "temporary.write_text(str(os.getpid()),encoding='utf-8'); "
        "temporary.replace(ready); threading.Event().wait()"
    )
    real_popen = subprocess.Popen
    processes: list[subprocess.Popen[str]] = []
    real_read_text = Path.read_text
    readiness_error_pending = readiness_error is not None

    def read_ready(path: Path, *args: object, **kwargs: object) -> str:
        nonlocal readiness_error_pending
        if path == ready and readiness_error_pending:
            readiness_error_pending = False
            raise readiness_error("readiness publication in progress")
        return real_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_ready)

    def start_ready_process(*args: object, **kwargs: object):
        process = real_popen(*args, **kwargs)
        processes.append(process)
        try:
            deadline = time.monotonic() + 10
            while True:
                assert process.poll() is None
                assert time.monotonic() < deadline, "fault child did not become ready"
                try:
                    published_pid = int(ready.read_text(encoding="utf-8"))
                except (FileNotFoundError, PermissionError):
                    # Windows can expose a renamed path before it is readable.
                    pass
                else:
                    assert published_pid == process.pid
                    break
                time.sleep(0.01)
        except BaseException:
            process.kill()
            process.wait(timeout=5)
            raise
        return process

    monkeypatch.setattr(subprocess, "Popen", start_ready_process)
    witnesses: list[str] = []
    with pytest.raises(subprocess.TimeoutExpired) as caught:
        run_observed_command(
            [psutil.Process().exe(), "-c", script, str(ready)],
            cwd=tmp_path,
            env=dict(os.environ),
            timeout=0.1,
            on_timeout=witnesses.append,
        )
    assert caught.value.timeout == 0.1
    assert not readiness_error_pending
    assert witnesses == ["vllm fixture runner: process_exited=False"]
    assert len(processes) == 1 and processes[0].poll() is not None


def test_pre_kill_snapshot_is_bounded_redacted_and_never_overwrites(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("RUNNER_TEMP", str(tmp_path / "ci-temp"))
    (tmp_path / "frontend-native.pid").write_bytes(b"\xffprivate-token")
    stage = "vllm fixture cleanup: stage=frontend-stop-end elapsed_s=14"
    (tmp_path / "runner-observations.log").write_text(
        "private-token" * 2000 + "\n" + stage + "\n", encoding="utf-8"
    )
    witness = "vllm fixture runner: process_exited=True"
    persist_timeout_snapshot(tmp_path, witness)
    persist_timeout_snapshot(tmp_path, witness)
    files = list((tmp_path / "ci-temp/aiperf-vllm-timeouts").glob("*.log"))
    assert len(files) == 2
    snapshots = [path.read_text(encoding="utf-8") for path in files]
    assert snapshots[0] == snapshots[1]
    assert witness in snapshots[0] and stage in snapshots[0]
    assert "frontend_native_state_before_runner_kill=invalid" in snapshots[0]
    assert "private-token" not in snapshots[0]
    assert len(snapshots[0]) < 4096


def test_observed_command_distinguishes_exited_runner_from_inherited_stdout(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A real exited process can leave communicate blocked on its child's pipe."""
    metadata = tmp_path / "pipe-holder.pid"
    child_script = "import threading; threading.Event().wait()"
    parent_script = (
        "import subprocess,sys; from pathlib import Path; "
        "child=subprocess.Popen([sys.executable,'-c',sys.argv[2]]); "
        "Path(sys.argv[1]).write_text(str(child.pid),encoding='utf-8')"
    )
    real_popen = subprocess.Popen
    holder = None
    reaping_started = threading.Event()
    errors: list[BaseException] = []
    artifact_root = tmp_path / "ci-temp"
    monkeypatch.setenv("RUNNER_TEMP", str(artifact_root))

    def start_and_wait_for_direct_exit(*args: object, **kwargs: object):
        nonlocal holder
        process = real_popen(*args, **kwargs)
        try:
            assert process.wait(timeout=10) == 0
            holder = psutil.Process(int(metadata.read_text(encoding="utf-8")))
            assert holder.is_running()
            original_communicate = process.communicate

            def communicate(*args: object, **kwargs: object):
                if not args and not kwargs:
                    reaping_started.set()
                return original_communicate(*args, **kwargs)

            process.communicate = communicate
        except BaseException:
            process.kill()
            process.wait(timeout=5)
            raise
        return process

    monkeypatch.setattr(subprocess, "Popen", start_and_wait_for_direct_exit)
    # Exercise the Windows post-kill communicate branch on either host. The real
    # pipe holder stays alive until AFTER the snapshot is independently read.
    monkeypatch.setattr(sys, "platform", "win32")

    def run():
        try:
            run_observed_command(
                [sys.executable, "-c", parent_script, str(metadata), child_script],
                cwd=tmp_path,
                env=dict(os.environ),
                timeout=0.1,
                on_timeout=lambda witness: persist_timeout_snapshot(tmp_path, witness),
            )
        except BaseException as error:
            errors.append(error)

    thread = threading.Thread(target=run, daemon=True)
    thread.start()
    try:
        assert reaping_started.wait(timeout=15), errors
        assert thread.is_alive(), "inherited stdout must still block final communicate"
        assert holder is not None and holder.is_running()
        snapshots = list((artifact_root / "aiperf-vllm-timeouts").glob("*.log"))
        assert len(snapshots) == 1
        snapshot = snapshots[0].read_text(encoding="utf-8")
        assert "vllm fixture runner: process_exited=True" in snapshot
        assert "frontend_native_state_before_runner_kill=missing" in snapshot
        assert not errors, (
            "the TimeoutExpired must not have escaped before releasing EOF"
        )
    finally:
        if holder is not None:
            with suppress(psutil.NoSuchProcess):
                holder.kill()
                holder.wait(timeout=5)
        thread.join(timeout=10)
    assert not thread.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], subprocess.TimeoutExpired)
    assert errors[0].timeout == 0.1
    assert "vllm fixture runner: process_exited=True" in errors[0].__notes__


def test_cleanup_observation_keeps_real_function_results(tmp_path: Path) -> None:
    functions, _, _ = runner_functions()
    harness = tmp_path / "cleanup-observations.sh"
    # Override observations, not cleanup: the real saved-identity refusal must
    # still avoid signalling, and the wrapper must retain both failure statuses.
    write_executable(
        harness,
        observed_cleanup_functions(functions)
        + "\nprocess_identity_matches() { return 1; }\n"
        + "kill() { echo unexpected-signal >&2; return 99; }\n"
        + "stop_launcher\n"
        + "fixture_original_stop_owned_process() { return 7; }\n"
        + "status=0; stop_owned_process other 1 2 executable || status=$?\n"
        + '[[ "$status" == 7 ]]\n'
        + "fixture_original_stop_launcher() { return 9; }\n"
        + "status=0; stop_launcher || status=$?\n"
        + '[[ "$status" == 9 ]]\n',
    )
    completed = subprocess.run(
        bash_command(harness),
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert completed.returncode == 0, completed.stderr
    assert "unexpected-signal" not in completed.stderr
    assert "stage=launcher-stop-end" in completed.stderr
    assert "stage=frontend-stop-end" in completed.stderr
    assert "stage=mock-stop-end" in completed.stderr


def test_invalid_grpc_port_fails_before_accessing_external_cpu_benchmark(
    tmp_path: Path,
) -> None:
    """A malformed override must fail before the runner touches external inputs."""

    environment = {
        **os.environ,
        "AIPERF_VLLM_RUST_GRPC_CPU_EXTERNAL_BENCHMARK_ROOT": str(
            tmp_path / "missing-external-cpu-benchmark"
        ),
        "AIPERF_VLLM_RUST_GRPC_CPU_GRPC_PORT": "not-a-port",
    }

    completed = subprocess.run(
        bash_command(runner_script(tmp_path)),
        cwd=REPOSITORY_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 2
    assert "AIPERF_VLLM_RUST_GRPC_CPU_GRPC_PORT must be a TCP port" in completed.stderr


def test_windows_shell_does_not_dispatch_to_the_wsl_launcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An earlier PATH bash (System32/WSL) must not own Windows shell tests."""

    git_root = tmp_path / "Program Files/Git"
    git_bash = git_root / "bin/bash.exe"
    git_bash.parent.mkdir(parents=True)
    git_bash.touch()
    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(
        shutil,
        "which",
        lambda name: (
            str(git_root / "cmd/git.exe")
            if name == "git"
            else str(tmp_path / "System32/bash.exe")
        ),
    )

    def capture(
        command: list[str], **kwargs: object
    ) -> subprocess.CompletedProcess[str]:
        assert Path(command[0]) == git_bash
        assert "wsl" not in command[0].lower()
        return subprocess.CompletedProcess(
            command, 2, "", "AIPERF_VLLM_RUST_GRPC_CPU_GRPC_PORT must be a TCP port"
        )

    monkeypatch.setattr(subprocess, "run", capture)
    test_invalid_grpc_port_fails_before_accessing_external_cpu_benchmark(tmp_path)


def test_shell_fixture_programs_use_lf_bytes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Model Windows text translation even when this control runs on Linux."""

    original_write = Path.write_text

    def windows_write(path: Path, data: str, **kwargs: object) -> int:
        kwargs.setdefault("newline", "\r\n")
        return original_write(path, data, **kwargs)

    monkeypatch.setattr(Path, "write_text", windows_write)
    script = tmp_path / "fixture.sh"
    write_executable(script, "#!/usr/bin/env bash\nexit 0\n")
    assert script.read_bytes() == b"#!/usr/bin/env bash\nexit 0\n"


def test_windows_shell_fails_closed_without_git_bash(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Absence of Git Bash is a setup failure, not permission to try WSL."""

    monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.setattr(shutil, "which", lambda _: None)
    with pytest.raises(AssertionError, match="require Git for Windows"):
        bash_executable()


@pytest.mark.parametrize("windows_bootstrap", [False, True])
def test_bash_boundary_preserves_arguments_and_separate_streams(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, windows_bootstrap: bool
) -> None:
    """Exercise the Windows bootstrap with real Bash/Python on either host."""

    if windows_bootstrap:
        shell = bash_executable()
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(sys.modules[__name__], "bash_executable", lambda: shell)
        monkeypatch.delenv("AIPERF_TEST_BIN", raising=False)
    script = tmp_path / "program with spaces.sh"
    write_executable(
        script,
        """\
        python3 - "$@" <<'PY'
        import sys
        for argument in sys.argv[1:]:
            print(f"<{argument}>")
        sys.stderr.write("diagnostic\\n")
        raise SystemExit(7)
        PY
        """,
    )
    arguments = [
        "argument with spaces",
        "literal;$(exit 99)",
        "--handshake-port",
        "29550",
    ]
    completed = subprocess.run(
        bash_command(script, *arguments),
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    )
    assert completed.returncode == 7
    assert completed.stdout == "".join(f"<{argument}>\n" for argument in arguments)
    assert completed.stderr == "diagnostic\n"


@pytest.mark.parametrize("windows", [False, True], ids=["posix", "windows"])
def test_native_shell_path_uses_the_host_namespace(
    monkeypatch: pytest.MonkeyPatch, windows: bool
) -> None:
    """MSYS drive mounts require conversion; spaces/metacharacters stay in argv."""

    shell_path = "/d/runner admin/literal;$(exit 99)/run"
    native_path = "D:/runner admin/literal;$(exit 99)/run"
    monkeypatch.setattr(sys, "platform", "win32" if windows else "linux")
    monkeypatch.setattr(
        sys.modules[__name__], "bash_executable", lambda: "git-bash.exe"
    )
    convert = Mock(return_value=native_path + "\r\n")
    monkeypatch.setattr(subprocess, "check_output", convert)

    expected = native_path if windows else shell_path
    assert native_shell_path(shell_path) == Path(expected)
    if windows:
        convert.assert_called_once_with(
            [
                "git-bash.exe",
                "--noprofile",
                "--norc",
                "-c",
                'exec /usr/bin/cygpath -w -- "$1"',
                "runner-path",
                shell_path,
            ],
            text=True,
            timeout=5,
        )
    else:
        convert.assert_not_called()


def test_shell_reported_directory_is_readable_by_native_python(tmp_path: Path) -> None:
    """Round-trip a real shell path, including MSYS mounts on native Windows."""

    directory = tmp_path / "proof with spaces"
    directory.mkdir()
    (directory / "frontend.pid").write_text("123\n", encoding="utf-8")
    script = tmp_path / "report-directory.sh"
    write_executable(script, '#!/usr/bin/env bash\ncd -- "$1" || exit\npwd -P\n')
    completed = subprocess.run(
        bash_command(script, directory.as_posix()),
        capture_output=True,
        text=True,
        check=True,
        timeout=5,
    )

    reported = native_shell_path(completed.stdout.rstrip("\r\n"))
    assert reported.samefile(directory)
    assert (reported / "frontend.pid").read_text(encoding="utf-8") == "123\n"


@pytest.mark.parametrize("tool", ["sha256sum", "cargo", "file", "seq"])
def test_windows_bootstrap_keeps_fixture_tool_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, tool: str
) -> None:
    """Model Git's native redirector PATH reset; run the real redirector on Windows."""

    bin_dir, _ = write_runner_dependencies(tmp_path)
    environment = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "AIPERF_TEST_BIN": bin_dir.as_posix(),
    }
    if sys.platform != "win32":
        shell = shutil.which("bash")
        assert shell is not None
        system_bin = tmp_path / "git/usr/bin"
        system_bin.mkdir(parents=True)
        for command in ("sha256sum", "cargo", "file", "seq"):
            write_executable(system_bin / command, "#!/usr/bin/env bash\nexit 99\n")
        redirector = tmp_path / "git/bin/bash.exe"
        redirector.parent.mkdir()
        write_executable(
            redirector,
            f"""\
            #!/usr/bin/env bash
            export PATH={shlex.quote(str(system_bin))}:"$PATH"
            exec {shlex.quote(shell)} "$@"
            """,
        )
        # This host has no MSYS cygpath; the model's paths are already POSIX.
        # On Windows the real /usr/bin/cygpath performs the native conversion.
        write_executable(
            bin_dir / "cygpath", '#!/usr/bin/env bash\nprintf "%s\\n" "$2"\n'
        )
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(
            sys.modules[__name__], "bash_executable", lambda: str(redirector)
        )
    script = tmp_path / "tool-dispatch.sh"
    write_executable(
        script,
        """\
        selected="$(command -v "$1")"
        if [[ ! "$selected" -ef "$AIPERF_TEST_BIN/$1" ]]; then
            printf 'fixture dispatch lost: %s\\n' "$1" >&2
            exit 9
        fi
        printf 'fixture dispatch retained: %s\\n' "$1"
        """,
    )
    completed = subprocess.run(
        bash_command(script, tool),
        env=environment,
        capture_output=True,
        text=True,
        check=False,
        timeout=5,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert completed.stdout == f"fixture dispatch retained: {tool}\n"
    assert completed.stderr == ""


@pytest.mark.parametrize("reparse_point", [False, True])
def test_windows_launcher_open_checks_the_same_nofollow_handle(
    monkeypatch: pytest.MonkeyPatch, reparse_point: bool
) -> None:
    """Model the Win32 API boundary; this is not native-Windows execution proof."""

    kernel = SimpleNamespace(
        CreateFileW=Mock(return_value=123),
        GetFileInformationByHandleEx=Mock(),
        CloseHandle=Mock(),
    )

    def information(handle: int, kind: int, buffer: object, size: int) -> bool:
        assert handle == 123
        assert kind == 9  # FileAttributeTagInfo, from this exact open handle.
        buffer._obj.attributes = 0x400 if reparse_point else 0  # type: ignore[attr-defined]
        return True

    kernel.GetFileInformationByHandleEx.side_effect = information
    monkeypatch.setattr(ctypes, "WinDLL", lambda *args, **kwargs: kernel, raising=False)
    adopt = Mock(return_value=37)
    monkeypatch.setitem(sys.modules, "msvcrt", SimpleNamespace(open_osfhandle=adopt))
    source = RUNNER.read_text(encoding="utf-8")
    signature = "def open_source_nofollow(path):\n"
    _, separator, body = source.partition(signature)
    assert separator
    body, separator, _ = body.partition("\n\nsource, destination,")
    assert separator
    namespace = {"os": SimpleNamespace(name="nt", O_RDONLY=0, O_BINARY=0x8000)}
    exec(signature + body, namespace)
    opener = namespace["open_source_nofollow"]
    if reparse_point:
        with pytest.raises(SystemExit, match="reparse point"):
            opener("launcher.sh")
        kernel.CloseHandle.assert_called_once_with(123)
        adopt.assert_not_called()
    else:
        assert opener("launcher.sh") == 37
        adopt.assert_called_once_with(123, 0x8000)
        kernel.CloseHandle.assert_not_called()  # CRT now owns the handle.
    kernel.CreateFileW.assert_called_once_with(
        "launcher.sh", 0x80000000, 7, None, 3, 0x00200000, None
    )


def test_missing_external_benchmark_root_fails_closed(tmp_path: Path) -> None:
    """The external benchmark root must be explicit rather than deployment-specific."""

    environment = {
        **os.environ,
        "AIPERF_VLLM_RUST_GRPC_CPU_GRPC_PORT": "41111",
    }
    environment.pop("AIPERF_VLLM_RUST_GRPC_CPU_EXTERNAL_BENCHMARK_ROOT", None)

    completed = subprocess.run(
        bash_command(runner_script(tmp_path)),
        cwd=REPOSITORY_ROOT,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 2
    assert (
        "AIPERF_VLLM_RUST_GRPC_CPU_EXTERNAL_BENCHMARK_ROOT must name the external CPU benchmark root"
        in completed.stderr
    )


@pytest.mark.parametrize("portable_host", [None, True], ids=["host", "portable"])
def test_default_port_preflight_refuses_a_listener_before_building(
    tmp_path: Path,
    portable_host: bool | None,
) -> None:
    """The unchanged launcher defaults still protect every fixed benchmark port."""

    listener = socket.socket()
    listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    listener.bind(("127.0.0.1", 30000))
    listener.listen()
    try:
        completed = run_runner(
            tmp_path, override_ports=False, portable_host=portable_host
        )
    finally:
        listener.close()

    assert completed.returncode == 2
    assert "requires vacant localhost port 30000" in completed.stderr


@pytest.mark.parametrize("portable_host", [None, True], ids=["host", "portable"])
def test_override_runs_a_proof_local_launcher_on_the_selected_port_trio(
    tmp_path: Path,
    portable_host: bool | None,
) -> None:
    """Changing the trio must not leave the actual campaign launcher on its defaults."""

    completed = run_runner(tmp_path, override_ports=True, portable_host=portable_host)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "grpc://127.0.0.1:41111" in completed.cargo_test_env.read_text(
        encoding="utf-8"
    )
    assert "--grpc-port\n41111" in completed.frontend_arguments.read_text(
        encoding="utf-8"
    )
    assert "--handshake-port\n41112" in completed.frontend_arguments.read_text(
        encoding="utf-8"
    )
    assert "--port\n41110" in completed.mock_arguments.read_text(encoding="utf-8")


@pytest.mark.parametrize("portable_host", [None, True], ids=["host", "portable"])
def test_override_fails_closed_when_the_external_benchmark_launcher_port_literal_drifts(
    tmp_path: Path,
    portable_host: bool | None,
) -> None:
    """The runner may not guess how to rewrite a changed campaign launcher."""

    completed = run_runner(
        tmp_path,
        override_ports=True,
        portable_host=portable_host,
        mutate_launcher=lambda launcher: launcher.replace("29550", "2955"),
    )

    assert completed.returncode == 1
    assert (
        "must contain exactly one --handshake-port 29550 fragment; found 0"
        in completed.stderr
    )


@pytest.mark.parametrize("portable_host", [None, True], ids=["host", "portable"])
def test_override_fails_closed_when_the_external_benchmark_launcher_duplicates_a_port(
    tmp_path: Path,
    portable_host: bool | None,
) -> None:
    """An ambiguous rewrite cannot silently select only one changed port."""

    completed = run_runner(
        tmp_path,
        override_ports=True,
        portable_host=portable_host,
        mutate_launcher=lambda launcher: launcher.replace(
            "--handshake-port 29550",
            "--handshake-port 29550 --handshake-port 29550",
        ),
    )

    assert completed.returncode == 1
    assert (
        "must contain exactly one --handshake-port 29550 fragment; found 2"
        in completed.stderr
    )


@pytest.mark.parametrize("portable_host", [None, True], ids=["host", "portable"])
def test_override_rejects_a_port_literal_moved_to_a_launcher_comment(
    tmp_path: Path,
    portable_host: bool | None,
) -> None:
    """A comment with a number cannot stand in for the launcher option contract."""

    completed = run_runner(
        tmp_path,
        override_ports=True,
        portable_host=portable_host,
        mutate_launcher=lambda launcher: launcher.replace(
            "--handshake-port 29550", "# --handshake-port 29550"
        ),
    )

    assert completed.returncode == 1
    assert (
        "must contain exactly one --handshake-port 29550 fragment; found 0"
        in completed.stderr
    )


@pytest.mark.parametrize("portable_host", [None, True], ids=["host", "portable"])
def test_override_rewrites_cross_default_values_without_cascading(
    tmp_path: Path,
    portable_host: bool | None,
) -> None:
    """Each selected port must replace only its original launcher fragment."""

    completed = run_runner(
        tmp_path,
        override_ports=True,
        portable_host=portable_host,
        selected_ports=("50051", "29550", "30000"),
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "--grpc-port\n29550" in completed.frontend_arguments.read_text(
        encoding="utf-8"
    )
    assert "--handshake-port\n30000" in completed.frontend_arguments.read_text(
        encoding="utf-8"
    )
    assert "--port\n50051" in completed.mock_arguments.read_text(encoding="utf-8")


@pytest.mark.skipif(
    sys.platform != "linux" or platform.machine() != "x86_64",
    reason="runs the real runner in place, which needs the x86-64 Linux host path",
)
@pytest.mark.parametrize("override", [False, True], ids=["default", "override"])
@pytest.mark.parametrize(
    "invocation_dir",
    [REPOSITORY_ROOT.parent, REPOSITORY_ROOT, REPOSITORY_ROOT / "tools"],
    ids=["from-checkout-root", "from-workspace", "from-workspace-tools"],
)
def test_workspace_root_comes_from_the_script_location_even_with_cdpath(
    tmp_path: Path, override: bool, invocation_dir: Path
) -> None:
    """Relative invocation under CDPATH=. must still resolve one workspace root.

    REPOSITORY_ROOT here is the Cargo workspace (``rust/``); its parent is the
    git checkout root, the usual place to call the runner from. The default-root
    cases that invoke the script through a ``dir/`` prefix (from the checkout
    root and from the workspace) fail if the ``CDPATH=''`` guard in the runner
    is reverted, because ``cd`` then prints the path. The from-tools case runs
    ``./..`` and is not CDPATH-sensitive; it covers plain resolution only.
    """

    extra_env = {"CDPATH": "."}
    expected = REPOSITORY_ROOT
    if override:
        expected = tmp_path / "override-workspace"
        expected.mkdir()
        extra_env["AIPERF_VLLM_RUST_GRPC_CPU_REPOSITORY_ROOT"] = expected.as_posix()

    completed = run_runner(
        tmp_path,
        override_ports=True,
        portable_host=False,
        cwd=invocation_dir,
        extra_env=extra_env,
        relative_runner=True,
    )

    assert completed.returncode == 0, completed.stdout + completed.stderr
    cwd_file = completed.cargo_test_env.with_name(
        completed.cargo_test_env.name + ".cwd"
    )
    assert Path(cwd_file.read_text(encoding="utf-8").strip()) == expected.resolve()


@pytest.mark.parametrize("portable_host", [None, True], ids=["host", "portable"])
def test_successful_proof_cleans_up_launcher_owned_processes(
    tmp_path: Path, portable_host: bool | None
) -> None:
    """A successful runner must not leave its frontend or mock process alive."""

    completed = run_runner(tmp_path, override_ports=True, portable_host=portable_host)

    assert completed.returncode == 0, completed.stdout + completed.stderr
    logs_line = next(
        line
        for line in completed.stdout.splitlines()
        if line.startswith("native Rust vLLM CPU proof logs: ")
    )
    run_dir = native_shell_path(
        logs_line.removeprefix("native Rust vLLM CPU proof logs: ")
    )
    assert (run_dir / "frontend.pid").is_file()
    assert (run_dir / "mock.pid").is_file()
    for pid_file in [tmp_path / "frontend-native.pid", tmp_path / "mock-native.pid"]:
        # Fixture children report their own native identity. Bash pidfiles use a
        # different PID namespace on Windows; os.kill(pid, 0) can terminate there.
        pid = int(pid_file.read_text(encoding="utf-8"))
        for _ in range(20):
            if not psutil.pid_exists(pid):
                break
            time.sleep(0.05)
        else:
            raise AssertionError(f"runner left {pid_file.name} process {pid} alive")

    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 41111))


@pytest.mark.parametrize("portable_host", [None, True], ids=["host", "portable"])
def test_override_rejects_a_non_shell_token_port_suffix(
    tmp_path: Path, portable_host: bool | None
) -> None:
    """A launcher flag value cannot gain a suffix during port substitution."""

    completed = run_runner(
        tmp_path,
        override_ports=True,
        portable_host=portable_host,
        mutate_launcher=lambda launcher: launcher.replace("29550", "29550_legacy"),
    )

    assert completed.returncode == 1
    assert (
        "must contain exactly one --handshake-port 29550 fragment; found 0"
        in completed.stderr
    )


@pytest.mark.parametrize("portable_host", [None, True], ids=["host", "portable"])
def test_override_rejects_an_embedded_hash_after_a_port_value(
    tmp_path: Path, portable_host: bool | None
) -> None:
    """A hash joined to a value is not a shell comment delimiter."""

    completed = run_runner(
        tmp_path,
        override_ports=True,
        portable_host=portable_host,
        mutate_launcher=lambda launcher: launcher.replace(
            "29550", "29550#not-a-shell-comment"
        ),
    )

    assert completed.returncode == 1
    assert (
        "must contain exactly one --handshake-port 29550 fragment; found 0"
        in completed.stderr
    )


@pytest.mark.parametrize("portable_host", [False, True], ids=["host", "portable"])
def test_cleanup_never_signals_a_pid_when_its_saved_identity_mismatches(
    tmp_path: Path,
    portable_host: bool,
) -> None:
    """A cached proof PID reused by a foreign process must be left untouched."""

    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        functions, _, _ = runner_functions()
        harness = tmp_path / "cleanup-identity-harness.sh"
        dependencies = (
            portable_host_dependencies(tmp_path, shell_pids=False)
            if portable_host or sys.platform == "win32"
            else ""
        )
        harness.write_text(
            functions
            + dependencies
            + '\nstop_owned_process foreign "$1" 0 /definitely/not/the/saved/executable\n'
            + 'kill -0 "$1"\n',
            encoding="utf-8",
            newline="\n",
        )

        completed = subprocess.run(
            bash_command(harness, str(foreign.pid)),
            capture_output=True,
            text=True,
            check=False,
        )

        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert foreign.poll() is None
    finally:
        foreign.terminate()
        foreign.wait(timeout=5)


def test_portable_host_observations_require_the_actual_listener_and_process_identity(
    tmp_path: Path,
) -> None:
    """The non-Linux fixture must not turn PID liveness into ownership proof."""

    functions, _, _ = runner_functions()
    harness = tmp_path / "host-observations.sh"
    harness.write_text(
        functions
        + portable_host_dependencies(tmp_path, shell_pids=False)
        + textwrap.dedent(
            """\
            GRPC_PORT="$3"
            frontend_owns_grpc_listener "$1"
            ! frontend_owns_grpc_listener "$2" || exit 1
            starttime="$(process_starttime "$2")"
            executable="$(process_executable "$2")"
            process_identity_matches "$2" "$starttime" "$executable"
            ! process_identity_matches "$2" 0 "$executable" || exit 1
            ! process_identity_matches "$2" "$starttime" /not/the/saved/executable || exit 1
            stop_owned_process foreign "$2" 0 "$executable"
            stop_owned_process foreign "$2" "$starttime" /not/the/saved/executable
            kill -0 "$2"
            """
        ),
        encoding="utf-8",
        newline="\n",
    )
    foreign = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            listener.listen()
            completed = subprocess.run(
                bash_command(
                    harness,
                    str(os.getpid()),
                    str(foreign.pid),
                    str(listener.getsockname()[1]),
                ),
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
        assert completed.returncode == 0, completed.stdout + completed.stderr
        assert foreign.poll() is None
    finally:
        foreign.terminate()
        foreign.wait(timeout=5)
