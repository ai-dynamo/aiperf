# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Controls for the witness runner's evidence-safety guards.

The runner must never write into an existing tree, must refuse duplicate
fragment arguments that would revisit one case, and must bound and reap the
receiver so a client that fails before connecting cannot hang the sweep.

The witness binary is faked here: these controls exercise the runner's own
guards, not the live kernel path.
"""

from __future__ import annotations

import errno
import hashlib
import importlib.util
import json
import os
import signal
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import psutil
import pytest

from tests.unit.tools.shell_helpers import bash_executable

REPO_ROOT = Path(__file__).resolve().parents[3]
PROBE = (
    REPO_ROOT
    / "crates"
    / "core"
    / "examples"
    / "transport_http_wire"
    / "live_fallback_body_write_probe.sh"
)

FAKE_BIN = """#!/usr/bin/env bash
set -uo pipefail
serve=""
out=""
fragments=0
message_bytes=0
while [ $# -gt 0 ]; do
  case "$1" in
    --serve) serve=$2; shift 2 ;;
    --connect) shift 2 ;;
    --out) out=$2; shift 2 ;;
    --fragments) fragments=$2; shift 2 ;;
    --message-bytes) message_bytes=$2; shift 2 ;;
    --read-chunk|--read-delay-us) shift 2 ;;
    *) shift ;;
  esac
done
if [ -n "$serve" ]; then
  printf '%s\\n' "$$" >"$out/server.pid"
  trap 'printf stopped >"$out/server.stopped"; exit 0' TERM
  if [ "${FAKE_PARTIAL_LISTEN:-0}" = 1 ]; then
    printf 'LISTEN 127.0.0.1:1' >"$out/server.log"
  elif [ "${FAKE_CRLF_LISTEN:-0}" = 1 ]; then
    printf 'LISTEN 127.0.0.1:1\\r\\n' >"$out/server.log"
  else
    printf 'LISTEN 127.0.0.1:1\\n' >"$out/server.log"
  fi
  while [ ! -f "$out/client.done" ]; do sleep 0.01; done
  if [ "${FAKE_SERVER_HANG:-0}" = 1 ]; then
    while :; do sleep 1; done
  fi
  printf 'x' >"$out/received.bin"
  printf 'head=0\\ncontent_length=[]\\n' >>"$out/server.log"
  exit "${FAKE_SERVER_EXIT:-0}"
fi
if [ "${FAKE_CLIENT_HANG:-0}" = 1 ]; then
  while :; do sleep 1; done
fi
if [ "${FAKE_CLIENT_FAIL:-0}" = "1" ]; then
  echo "fake client failed before connecting" >&2
  exit 1
fi
printf 'fragments=%s max_slices=63 representation_before=wire transport_wire_variant=contiguous body_bytes=1\\n' "$fragments" >"$out/client.log"
printf 'x' >"$out/expected_body.bin"
printf done >"$out/client.done"
exit 0
"""


# This suite proves runner plumbing, not kernel tracing. A deterministic trace
# double keeps those controls executable on Windows without claiming strace data.
FAKE_STRACE = """#!/usr/bin/env bash
if [ "${1:-}" = "-V" ]; then
  printf 'strace test double (not kernel evidence)\\n'
  exit 0
fi
while [ $# -gt 0 ]; do
  case "$1" in
    -f|-qq|-y) shift ;;
    -s|-e) shift 2 ;;
    -o) out=$2; shift 2; break ;;
    *) exit 97 ;;
  esac
done
printf 'test double: no kernel write evidence\\n' >"$out"
exec "$@"
"""


@pytest.fixture
def probe_env(tmp_path: Path) -> tuple[Path, dict[str, str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    trace = bin_dir / "strace"
    trace.write_text(FAKE_STRACE, newline="\n")
    trace.chmod(0o755)
    bin_path = tmp_path / "fake-witness"
    bin_path.write_text(FAKE_BIN, newline="\n")
    bin_path.chmod(0o755)
    env = {
        **os.environ,
        "RUNS": "1",
        "CASE_TIMEOUT_MS": "20000",
        "BUILD_COMMIT": "test",
        "PYTHON": sys.executable,
        "PATH": os.environ["PATH"],
    }
    return bin_path, env


def _run_probe(
    bin_path: Path, out_dir: Path, fragments: list[str], env: dict[str, str]
) -> subprocess.CompletedProcess[str]:
    # Git's Windows checkout may use CRLF. Run the same shell source as LF,
    # just like the generated executable doubles, without changing its guards.
    probe = bin_path.parent / "probe.sh"
    probe.write_text(PROBE.read_text(encoding="utf-8"), encoding="utf-8", newline="\n")
    support = PROBE.with_name("live_fallback_probe_support.py")
    (probe.parent / support.name).write_text(support.read_text(), newline="\n")
    return subprocess.run(
        [
            bash_executable(),
            "--noprofile",
            "--norc",
            "-c",
            # Establish precedence after Git Bash startup, using a POSIX path
            # rather than a native Windows PATH fragment with a drive colon.
            'tool_dir=$(cd "$1" && pwd) || exit 2; shift; '
            'export PATH="$tool_dir:$PATH"; exec "$BASH" "$@"',
            "probe-control",
            (bin_path.parent / "bin").as_posix(),
            probe.as_posix(),
            bin_path.as_posix(),
            out_dir.as_posix(),
            *fragments,
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
        timeout=120,
    )


def _assert_receiver_reaped(out: Path) -> None:
    pid = int((out / "s64_capdefault" / "run1" / "server.pid").read_text())
    result = subprocess.run(
        [bash_executable(), "-c", 'kill -0 "$1" 2>/dev/null', "check-pid", str(pid)],
        check=False,
        timeout=10,
    )
    assert result.returncode != 0, f"receiver {pid} is still alive"


def test_existing_output_directory_is_refused(
    probe_env: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    """A sweep never writes into an existing evidence tree."""
    bin_path, env = probe_env
    out_dir = tmp_path / "run-existing"
    out_dir.mkdir()
    (out_dir / "provenance.txt").write_text("retained\n")

    result = _run_probe(bin_path, out_dir, ["64"], env)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "refusing to reuse existing output directory" in result.stderr
    assert (out_dir / "provenance.txt").read_text() == "retained\n"


def test_duplicate_fragments_are_refused(
    probe_env: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    """Two identical fragment arguments would revisit one case."""
    bin_path, env = probe_env
    out_dir = tmp_path / "run-duplicate"

    result = _run_probe(bin_path, out_dir, ["64", "64"], env)
    assert result.returncode == 2, result.stdout + result.stderr
    assert "duplicate fragment arguments" in result.stderr
    assert not out_dir.exists()


def test_pre_connect_client_failure_is_surfaced_and_receiver_reaped(
    probe_env: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    """A client that fails before connecting must not leave the probe waiting."""
    bin_path, env = probe_env
    env = {**env, "FAKE_CLIENT_FAIL": "1"}
    out_dir = tmp_path / "run-client-failure"

    result = _run_probe(bin_path, out_dir, ["64"], env)
    assert result.returncode == 3, result.stdout + result.stderr
    assert "client_exit=1" in result.stderr
    _assert_receiver_reaped(out_dir)


def test_pre_connect_failure_reaps_native_receiver_and_descendant(
    probe_env: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    """Exercise native job custody too: neither PID may survive cleanup."""
    bin_path, env = probe_env
    source = tmp_path / "native-witness.py"
    source.write_text(
        """import json, os, signal, subprocess, sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--out") + 1])
if "--serve" not in sys.argv:
    sys.exit(1)
child = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(120)"])
def stop(*_):
    child.terminate()
    child.wait(timeout=5)
    sys.exit(0)
signal.signal(signal.SIGTERM, stop)
(out / "native-pids.json").write_text(json.dumps([os.getpid(), child.pid]))
(out / "server.log").write_text("LISTEN 127.0.0.1:1\\n")
child.wait(timeout=120)
""",
        newline="\n",
    )
    bin_path.write_text(
        '#!/usr/bin/env bash\nexec "$PYTHON" -I "$NATIVE_WITNESS_SOURCE" "$@"\n',
        newline="\n",
    )
    out = tmp_path / "native-tree"
    pids_file = out / "s64_capdefault" / "run1" / "native-pids.json"
    try:
        result = _run_probe(
            bin_path, out, ["64"], {**env, "NATIVE_WITNESS_SOURCE": source.as_posix()}
        )
        assert result.returncode == 3, result.stdout + result.stderr
        assert "client_exit=1" in result.stderr
        pids = json.loads(pids_file.read_text())
        assert len(pids) == 2
        assert all(not psutil.pid_exists(pid) for pid in pids), pids
        assert (pids_file.parent / "server.cancel").exists()
    finally:
        # A regression must not leak this control's deliberately long-lived tree.
        if pids_file.exists():
            for pid in reversed(json.loads(pids_file.read_text())):
                if psutil.pid_exists(pid):
                    process = psutil.Process(pid)
                    process.kill()
                    process.wait(timeout=5)


def test_exited_native_receiver_cannot_abandon_descendant(
    probe_env: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    """Root exit is not tree exit; run the real job backend on Windows CI."""
    bin_path, env = probe_env
    source = tmp_path / "exiting-witness.py"
    source.write_text(
        """import json, os, subprocess, sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--out") + 1])
if "--serve" not in sys.argv:
    sys.exit(1)
child = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(120)"])
(out / "native-pids.json").write_text(json.dumps([os.getpid(), child.pid]))
(out / "server.log").write_text("LISTEN 127.0.0.1:1\\n")
# Exit without waiting for the live child. The supervisor owns cleanup now.
sys.exit(0)
""",
        newline="\n",
    )
    bin_path.write_text(
        '#!/usr/bin/env bash\nexec "$PYTHON" -I "$NATIVE_WITNESS_SOURCE" "$@"\n',
        newline="\n",
    )
    out = tmp_path / "exited-root-tree"
    pids_file = out / "s64_capdefault" / "run1" / "native-pids.json"
    try:
        result = _run_probe(
            bin_path, out, ["64"], {**env, "NATIVE_WITNESS_SOURCE": source.as_posix()}
        )
        assert result.returncode == 3, result.stdout + result.stderr
        assert "client_exit=1" in result.stderr
        root, child = json.loads(pids_file.read_text())
        assert not psutil.pid_exists(root), "receiver was not reaped"
        if psutil.pid_exists(child):
            # A POSIX orphan can remain a zombie until host init reaps it. It
            # must be terminated, never sleeping/running; Windows has no zombies.
            assert psutil.Process(child).status() == psutil.STATUS_ZOMBIE
    finally:
        if pids_file.exists():
            for pid in reversed(json.loads(pids_file.read_text())):
                if psutil.pid_exists(pid):
                    process = psutil.Process(pid)
                    if process.status() != psutil.STATUS_ZOMBIE:
                        process.kill()


def test_successful_case_writes_evidence(
    probe_env: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    """The runner's own plumbing produces one self-describing case directory."""
    bin_path, env = probe_env
    out_dir = tmp_path / "run-ok"

    result = _run_probe(bin_path, out_dir, ["64"], env)
    assert result.returncode == 0, result.stdout + result.stderr
    case = out_dir / "s64_capdefault" / "run1"
    for name in ("client.log", "client.strace", "received.bin", "expected_body.bin"):
        assert (case / name).exists(), name
    assert "max_slices=default" in (out_dir / "provenance.txt").read_text()
    assert "not kernel evidence" in (out_dir / "provenance.txt").read_text()
    assert (case / "client.strace").read_text() == (
        "test double: no kernel write evidence\n"
    )


@pytest.mark.parametrize("client_fails", [False, True])
def test_without_gnu_tools_or_procfs(
    probe_env: tuple[Path, dict[str, str]], tmp_path: Path, client_fails: bool
) -> None:
    """Absent Linux-only tools must not corrupt provenance or mask client status."""
    bin_path, env = probe_env
    for name in ("timeout", "sha256sum", "nproc", "cat"):
        tool = tmp_path / "bin" / name
        tool.write_text(
            "#!/usr/bin/env bash\necho 'unsupported Linux tool invoked' >&2\nexit 127\n",
            newline="\n",
        )
        tool.chmod(0o755)
    env = {**env, "FAKE_CLIENT_FAIL": str(int(client_fails))}
    out_dir = tmp_path / "portable"

    result = _run_probe(bin_path, out_dir, ["64"], env)

    assert result.returncode == (3 if client_fails else 0), result.stderr
    assert "unsupported Linux tool" not in result.stderr
    if client_fails:
        assert "client_exit=1" in result.stderr
    provenance = (out_dir / "provenance.txt").read_text()
    assert (
        f"binary_sha256={hashlib.sha256(bin_path.read_bytes()).hexdigest()}\n"
        in provenance
    )
    assert "nproc=\n" not in provenance
    assert "loadavg=\n" not in provenance


def test_crlf_listener_record_preserves_successful_evidence(
    probe_env: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    """Native Python text output uses CRLF on Windows, unlike Rust byte writes."""
    bin_path, env = probe_env
    out = tmp_path / "crlf-listener"
    result = _run_probe(bin_path, out, ["64"], {**env, "FAKE_CRLF_LISTEN": "1"})
    assert result.returncode == 0, result.stdout + result.stderr
    case = out / "s64_capdefault" / "run1"
    assert (case / "server.log").read_bytes().startswith(b"LISTEN 127.0.0.1:1\r\n")
    assert (case / "received.bin").read_bytes() == b"x"
    assert (case / "expected_body.bin").read_bytes() == b"x"


def test_tracer_selection_survives_nested_bash_path_changes(
    probe_env: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    """A native-Python/Bash hop must not switch to Git's incompatible strace."""
    bin_path, env = probe_env
    decoys = tmp_path / "decoy-bin"
    decoys.mkdir()
    decoy = decoys / "strace"
    decoy.write_text(
        '#!/usr/bin/env bash\nprintf invoked >"$DECOY_TOOL_HIT"\nexit 96\n',
        newline="\n",
    )
    decoy.chmod(0o755)
    hit = tmp_path / "wrong-tracer-hit"
    startup = tmp_path / "nested-bash-env"
    startup.write_text(
        """if [ "${BASH_EXECUTION_STRING:-}" = 'exec "$@"' ]; then
  export PATH="$(cd "$DECOY_TOOL_DIR" && pwd):$PATH"
fi
""",
        newline="\n",
    )
    out = tmp_path / "pinned-tracer"
    result = _run_probe(
        bin_path,
        out,
        ["64"],
        {
            **env,
            "BASH_ENV": startup.as_posix(),
            "DECOY_TOOL_DIR": decoys.as_posix(),
            "DECOY_TOOL_HIT": hit.as_posix(),
        },
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert not hit.exists(), "nested Bash re-resolved the tracer through PATH"
    assert (
        "strace test double (not kernel evidence)"
        in (out / "provenance.txt").read_text()
    )
    assert (out / "s64_capdefault" / "run1" / "client.strace").read_text() == (
        "test double: no kernel write evidence\n"
    )


def test_receiver_failure_is_not_hidden_by_successful_client(
    probe_env: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    bin_path, env = probe_env
    result = _run_probe(
        bin_path, tmp_path / "receiver-fails", ["64"], {**env, "FAKE_SERVER_EXIT": "17"}
    )
    assert result.returncode == 3, result.stdout + result.stderr
    assert "server_exit=17" in result.stderr


def test_unterminated_listener_record_is_not_used(
    probe_env: tuple[Path, dict[str, str]], tmp_path: Path
) -> None:
    bin_path, env = probe_env
    out = tmp_path / "partial-listen"
    result = _run_probe(bin_path, out, ["64"], {**env, "FAKE_PARTIAL_LISTEN": "1"})
    assert result.returncode == 3, result.stdout + result.stderr
    assert "server failed to listen" in result.stderr
    assert not (out / "s64_capdefault" / "run1" / "client.done").exists()
    _assert_receiver_reaped(out)


@pytest.mark.parametrize("role", ["CLIENT", "SERVER"])
def test_hung_command_reports_timeout(
    probe_env: tuple[Path, dict[str, str]], tmp_path: Path, role: str
) -> None:
    bin_path, env = probe_env
    result = _run_probe(
        bin_path,
        tmp_path / "hung",
        ["64"],
        {**env, f"FAKE_{role}_HANG": "1", "CASE_TIMEOUT_MS": "1"},
    )
    assert result.returncode == 3, result.stdout + result.stderr
    assert f"{role.lower()}_exit=124" in result.stderr
    assert "timed out" in result.stderr
    _assert_receiver_reaped(tmp_path / "hung")


@pytest.fixture
def support():
    path = PROBE.with_name("live_fallback_probe_support.py")
    spec = importlib.util.spec_from_file_location("probe_support", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def posix_model(support, monkeypatch: pytest.MonkeyPatch):
    """Model the whole POSIX boundary, independent of Windows' signal module."""
    groups = []
    handlers = {}
    monkeypatch.setattr(
        support,
        "os",
        SimpleNamespace(name="posix", killpg=lambda *args: groups.append(args)),
    )
    monkeypatch.setattr(
        support,
        "signal",
        SimpleNamespace(
            SIGTERM=15,
            SIGINT=2,
            SIGKILL=9,
            SIG_IGN=1,
            signal=lambda sig, handler: handlers.update({sig: handler}),
        ),
    )
    return SimpleNamespace(groups=groups, handlers=handlers)


def test_unavailable_load_average_is_labelled(
    support,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    def unavailable():
        raise OSError("no load average on this platform")

    monkeypatch.setattr(support.os, "getloadavg", unavailable, raising=False)
    binary = tmp_path / "binary"
    binary.write_bytes(b"witness")
    support.provenance(binary)
    assert "loadavg=unavailable\n" in capsys.readouterr().out


@pytest.mark.parametrize(
    "status", [0, 1, -15, "timeout", "kill-timeout", "interrupted-wait"]
)
def test_supervisor_status_and_reaping(
    support, posix_model, monkeypatch: pytest.MonkeyPatch, status: int | str
) -> None:
    calls = []
    handlers = posix_model.handlers

    class Process:
        pid = 12345

        def wait(self, *, timeout):
            calls.append(timeout)
            if len(calls) == 1:
                if status == "interrupted-wait":
                    handlers[support.signal.SIGTERM](support.signal.SIGTERM, None)
                    return 0
                if status in ("timeout", "kill-timeout"):
                    raise subprocess.TimeoutExpired("witness", timeout)
                return status
            if len(calls) == 2 and status == "kill-timeout":
                raise subprocess.TimeoutExpired("witness", timeout)
            return 0

    process = Process()
    monkeypatch.setattr(support.subprocess, "Popen", lambda *_, **__: process)
    clock = iter((0, 0, 0.25))
    monkeypatch.setattr(support, "time", SimpleNamespace(monotonic=lambda: next(clock)))

    assert (
        support.bounded(0.25, "bash", ["witness"])
        == {
            0: 0,
            1: 1,
            -15: 143,
            "timeout": 124,
            "kill-timeout": 137,
            "interrupted-wait": 143,
        }[status]
    )
    assert calls == [0.05, 5, 5]
    assert posix_model.groups == [(12345, 15), (12345, 9)]


@pytest.mark.parametrize("failed_signal", [15, 9], ids=["TERM", "KILL"])
@pytest.mark.parametrize(
    "child_status", [0, -15, None], ids=["ok", "terminated", "live"]
)
def test_macos_group_eperm_requires_confirmed_child_exit(
    support, posix_model, monkeypatch: pytest.MonkeyPatch, failed_signal, child_status
) -> None:
    events = []
    denied = PermissionError(errno.EPERM, "group permission denied")

    def killpg(pid, signum):
        events.append((pid, signum))
        if signum == failed_signal:
            raise denied

    def poll():
        events.append("poll-child")
        return child_status

    def wait(*, timeout):
        events.append(("wait", timeout))
        return 0

    monkeypatch.setattr(support.os, "killpg", killpg)
    monkeypatch.setattr(support, "sys", SimpleNamespace(platform="darwin"))
    process = SimpleNamespace(pid=12345, poll=poll, wait=wait)
    if child_status is None:
        with pytest.raises(PermissionError) as caught:
            support.stop(process)
        assert caught.value is denied
        assert events[-2:] == [(12345, failed_signal), "poll-child"]
    else:
        assert support.stop(process) is False
        assert events == (
            [(12345, 15), "poll-child", ("wait", 5), (12345, 9), ("wait", 5)]
            if failed_signal == 15
            else [(12345, 15), ("wait", 5), (12345, 9), "poll-child", ("wait", 5)]
        )


@pytest.mark.parametrize(
    ("platform", "error_number"),
    [("linux", errno.EPERM), ("darwin", errno.EACCES)],
)
def test_other_group_permission_failures_remain_fatal(
    support, posix_model, monkeypatch: pytest.MonkeyPatch, platform, error_number
) -> None:
    denied = PermissionError(error_number, "real permission failure")

    def killpg(*_):
        raise denied

    monkeypatch.setattr(support.os, "killpg", killpg)
    monkeypatch.setattr(support, "sys", SimpleNamespace(platform=platform))
    process = SimpleNamespace(
        pid=12345, poll=lambda: pytest.fail("not the macOS EPERM race")
    )
    with pytest.raises(PermissionError) as caught:
        support.stop(process)
    assert caught.value is denied


def test_macos_group_eperm_with_unknown_child_status_remains_fatal(
    support, posix_model, monkeypatch: pytest.MonkeyPatch
) -> None:
    def killpg(*_):
        raise PermissionError(errno.EPERM, "group permission denied")

    def poll():
        raise OSError("child status unavailable")

    monkeypatch.setattr(support.os, "killpg", killpg)
    monkeypatch.setattr(support, "sys", SimpleNamespace(platform="darwin"))
    with pytest.raises(OSError, match="child status unavailable"):
        support.stop(SimpleNamespace(pid=12345, poll=poll))


@pytest.mark.parametrize("escalated", [False, True], ids=["TERM-exit", "KILL-exit"])
def test_macos_group_eperm_preserves_timeout_status(
    support, posix_model, monkeypatch: pytest.MonkeyPatch, escalated, capsys
) -> None:
    waits = []
    polls = []

    def wait(*, timeout):
        waits.append(timeout)
        if len(waits) == 1 or (len(waits) == 2 and escalated):
            raise subprocess.TimeoutExpired("witness", timeout)
        return -9 if escalated else -15

    def killpg(pid, signum):
        posix_model.groups.append((pid, signum))
        if signum == 9:
            raise PermissionError(errno.EPERM, "group disappeared")

    def poll():
        polls.append("reaped-after-signal")
        return -9 if escalated else -15

    process = SimpleNamespace(pid=12345, wait=wait, poll=poll)
    monkeypatch.setattr(support.os, "killpg", killpg)
    monkeypatch.setattr(
        support, "sys", SimpleNamespace(platform="darwin", stderr=sys.stderr)
    )
    monkeypatch.setattr(support.subprocess, "Popen", lambda *_, **__: process)
    clock = iter((0, 0, 0.25))
    monkeypatch.setattr(support, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    expected = 137 if escalated else 124
    assert support.bounded(0.25, "bash", ["witness"]) == expected
    assert f"timed out (exit={expected})" in capsys.readouterr().err
    assert waits == [0.05, 5, 5]
    assert polls == ["reaped-after-signal"]
    assert posix_model.groups == [(12345, 15), (12345, 9)]


def test_missing_posix_group_still_reaps_child(
    support, posix_model, monkeypatch: pytest.MonkeyPatch
) -> None:
    waits = []

    def killpg(pid, signum):
        posix_model.groups.append((pid, signum))
        raise ProcessLookupError(errno.ESRCH, "group gone")

    monkeypatch.setattr(support.os, "killpg", killpg)
    process = SimpleNamespace(pid=12345, wait=lambda **kw: waits.append(kw) or 0)
    assert support.stop(process) is False
    assert waits == [{"timeout": 5}, {"timeout": 5}]
    assert posix_model.groups == [(12345, 15), (12345, 9)]


@pytest.mark.parametrize("signum", [signal.SIGTERM, signal.SIGINT])
def test_signal_between_spawn_and_handle_transfer_reaps_child(
    support, monkeypatch: pytest.MonkeyPatch, signum: int
) -> None:
    """Inject cancellation at Popen return, before bounded owns the real child."""
    handlers = {}
    created = []
    stopped = []
    real_popen = subprocess.Popen
    real_stop = support.stop

    def spawn_then_interrupt(*args, **kwargs):
        assert not created
        process = real_popen(
            [sys.executable, "-I", "-c", "import time; time.sleep(120)"],
            start_new_session=os.name == "posix",
            creationflags=kwargs.get("creationflags", 0),
        )
        created.append(process)
        handlers[signum](signum, None)
        return process

    def stop(process, job=None):
        stopped.append(process)
        return real_stop(process, job)

    monkeypatch.setattr(
        support.signal, "signal", lambda sig, handler: handlers.update({sig: handler})
    )
    monkeypatch.setattr(support.subprocess, "Popen", spawn_then_interrupt)
    monkeypatch.setattr(support, "stop", stop)
    try:
        assert support.bounded(10, bash_executable(), ["unused"]) == 128 + signum
        assert stopped == created
        assert len(created) == 1
        assert created[0].returncode is not None, "child was not reaped"
    finally:
        for process in created:
            if process.poll() is None:
                process.kill()
            process.wait(timeout=5)


@pytest.fixture
def windows_api(support, monkeypatch: pytest.MonkeyPatch):
    """Execute the real ctypes wrapper against a deterministic Win32 API double."""
    events = []
    state = SimpleNamespace(active=[1, 0], query_ok=True)

    class Function:
        def __init__(self, callback):
            self.callback = callback

        def __call__(self, *args):
            return self.callback(*args)

    def limits(handle, kind, pointer, size):
        assert handle == 11 and kind == 9 and size == 144
        assert pointer._obj.basic.flags == 0x2000  # No breakaway permissions.
        events.append("kill-on-close")
        return 1

    def thread(snapshot, pointer):
        pointer._obj.pid = 12345
        pointer._obj.tid = 6789
        return 1

    def query(handle, kind, pointer, size, _):
        assert handle == 11 and kind == 1 and size == 48
        pointer._obj.active = state.active.pop(0)
        events.append(("active", pointer._obj.active))
        return state.query_ok

    api = SimpleNamespace(
        CreateJobObjectW=Function(lambda *_: 11),
        SetInformationJobObject=Function(limits),
        AssignProcessToJobObject=Function(
            lambda *args: events.append(("assign", args)) or 1
        ),
        CreateToolhelp32Snapshot=Function(lambda *_: 22),
        Thread32First=Function(thread),
        Thread32Next=Function(lambda *_: 0),
        OpenThread=Function(lambda *args: events.append(("open-thread", args)) or 33),
        ResumeThread=Function(lambda *_: events.append("resume") or 1),
        TerminateJobObject=Function(
            lambda *args: events.append(("terminate", args)) or 1
        ),
        QueryInformationJobObject=Function(query),
        CloseHandle=Function(lambda handle: events.append(("close", handle)) or 1),
    )
    monkeypatch.setattr(support.ctypes, "WinDLL", lambda *_, **__: api, raising=False)
    monkeypatch.setattr(support.ctypes, "get_last_error", lambda: 5, raising=False)
    clock = iter((0, 0, 6))
    monkeypatch.setattr(
        support,
        "time",
        SimpleNamespace(
            monotonic=lambda: next(clock),
            sleep=lambda _: events.append("wait-for-empty-job"),
        ),
    )
    return state, events


def test_windows_job_api_assigns_before_resume_and_verifies_empty_job(
    support, windows_api
):
    _, events = windows_api
    job = support.WindowsJob()
    try:
        job.assign_and_resume(SimpleNamespace(pid=12345, _handle=44))
        assert job.assigned
        job.terminate()
    finally:
        job.close()
    assert events == [
        "kill-on-close",
        ("assign", (11, 44)),
        ("open-thread", (2, False, 6789)),
        "resume",
        ("close", 33),
        ("close", 22),
        ("terminate", (11, 137)),
        ("active", 1),
        "wait-for-empty-job",
        ("active", 0),
        ("close", 11),
    ]


@pytest.mark.parametrize("failure", ["query", "active-descendant"])
def test_windows_job_cannot_claim_cleanup_without_empty_job(
    support, windows_api, failure
):
    state, events = windows_api
    state.query_ok = failure != "query"
    state.active = [1, 1]
    job = support.WindowsJob()
    try:
        with pytest.raises(OSError if failure == "query" else TimeoutError):
            job.terminate()
    finally:
        job.close()
    assert events[-1] == ("close", 11)


@pytest.mark.parametrize("timeout", [False, True])
def test_windows_exited_parent_still_terminates_owned_descendant(
    support,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    timeout: bool,
) -> None:
    events = []
    descendants = {23456}

    class Process:
        pid = 12345
        returncode = 0
        waits = 0

        def poll(self):
            pytest.fail("parent liveness cannot establish tree cleanup")

        def wait(self, *, timeout):
            self.waits += 1
            events.append(("wait", timeout))
            if self.waits == 1 and timed_out:
                raise subprocess.TimeoutExpired("witness", timeout)
            return 0

    class Job:
        assigned = False

        def __init__(self):
            events.append("job-created")

        def assign_and_resume(self, process):
            events.append("assigned-before-resume")
            self.assigned = True

        def terminate(self):
            events.append("terminate-whole-job")
            assert descendants  # Parent is already gone; its child is not.
            descendants.clear()

        def close(self):
            events.append("close-job")

    timed_out = timeout
    process = Process()

    def spawn(*args, **kwargs):
        assert events == ["job-created"]
        assert kwargs["creationflags"] == 4
        events.append("spawn-suspended")
        return process

    monkeypatch.setattr(support, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(support, "WindowsJob", Job)
    monkeypatch.setattr(support.signal, "signal", lambda *_: None)
    monkeypatch.setattr(support.subprocess, "Popen", spawn)
    clock = iter((0, 0, 0.25))
    monkeypatch.setattr(support, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    assert support.bounded(0.25, "bash", ["witness"]) == (124 if timeout else 0)
    assert not descendants
    assert events == [
        "job-created",
        "spawn-suspended",
        "assigned-before-resume",
        ("wait", 0.05),
        "terminate-whole-job",
        ("wait", 5),
        "close-job",
    ]
    if timeout:
        assert "timed out (exit=124)" in capsys.readouterr().err


def test_windows_job_creation_failure_prevents_spawn(
    support, monkeypatch: pytest.MonkeyPatch
) -> None:
    def unavailable():
        raise OSError("job ownership unavailable")

    monkeypatch.setattr(support, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(support, "WindowsJob", unavailable)
    monkeypatch.setattr(support.signal, "signal", lambda *_: None)
    monkeypatch.setattr(
        support.subprocess, "Popen", lambda *_, **__: pytest.fail("must not spawn")
    )
    with pytest.raises(OSError, match="ownership unavailable"):
        support.bounded(1, "bash", ["witness"])


@pytest.mark.parametrize("failure", ["assign", "resume", "terminate"])
def test_windows_job_failures_are_fatal_and_close_custody(
    support, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    events = []

    class Job:
        assigned = False

        def assign_and_resume(self, process):
            if failure == "assign":
                raise OSError("assign failed")
            self.assigned = True
            if failure == "resume":
                raise OSError("resume failed")

        def terminate(self):
            events.append("terminate-job")
            if failure == "terminate":
                raise OSError("terminate failed")

        def close(self):
            events.append("close-kill-on-close-job")

    process = SimpleNamespace(
        pid=12345,
        kill=lambda: events.append("kill-suspended-child"),
        wait=lambda **_: events.append("reap") or 0,
    )
    monkeypatch.setattr(support, "os", SimpleNamespace(name="nt"))
    monkeypatch.setattr(support, "WindowsJob", Job)
    monkeypatch.setattr(support.signal, "signal", lambda *_: None)
    monkeypatch.setattr(support.subprocess, "Popen", lambda *_, **__: process)
    with pytest.raises(OSError, match=f"{failure} failed"):
        support.bounded(1, "bash", ["witness"])
    assert events[-1] == "close-kill-on-close-job"
    if failure == "assign":
        assert events == ["kill-suspended-child", "reap", "close-kill-on-close-job"]
    elif failure == "resume":
        assert events == ["terminate-job", "reap", "close-kill-on-close-job"]
    else:
        assert events == ["reap", "terminate-job", "close-kill-on-close-job"]


def test_posix_model_does_not_require_native_windows_sigkill(
    support, posix_model, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delattr(signal, "SIGKILL", raising=False)
    process = SimpleNamespace(pid=12345, wait=lambda **_: 0)
    assert support.stop(process) is False
    assert posix_model.groups == [(12345, 15), (12345, 9)]


def test_term_resistant_command_is_killed_and_reaped(support, posix_model) -> None:
    calls = []

    class Process:
        pid = 12345

        def wait(self, *, timeout):
            calls.append(timeout)
            if len(calls) == 1:
                raise subprocess.TimeoutExpired("witness", timeout)
            return -9

    support.stop(Process())
    assert calls == [5, 5]
    assert posix_model.groups == [(12345, 15), (12345, 9)]
