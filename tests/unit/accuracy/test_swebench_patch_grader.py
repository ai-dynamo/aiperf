# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for ``SWEbenchPatchGrader`` against a fake ``docker`` on PATH.

The fake records its arguments and stdin, prints ``FAKE_DOCKER_LOG``, sleeps
``FAKE_DOCKER_SLEEP`` seconds when set, and exits with ``FAKE_DOCKER_RC``, so no
Docker daemon or SWE-bench image is needed. ``FAKE_DOCKER_STALL`` makes it
sleep before reading stdin, ``FAKE_DOCKER_KILL_SLEEP`` makes ``docker kill`` hang.
"""

from __future__ import annotations

import asyncio
import base64
import os
import time
from collections.abc import Callable
from pathlib import Path

import orjson
import pytest
from pytest import param

pytest.importorskip("swebench", reason="swebench_patch needs the [swebench] extra")

from aiperf.accuracy.graders import swebench_patch  # noqa: E402
from aiperf.accuracy.graders.swebench_patch import (  # noqa: E402
    EVASION,
    FAIL,
    NO_PATCH,
    PASS,
    PATCH_FAILED,
    TEST_TAMPERED,
    TIMEOUT,
    SWEbenchPatchGrader,
    build_container_script,
    is_test_path,
    make_spec,
    patch_paths,
)
from aiperf.common.constants import IS_WINDOWS  # noqa: E402
from aiperf.common.environment import Environment  # noqa: E402
from aiperf.plugin.enums import AccuracyBenchmarkType, EndpointType  # noqa: E402
from tests.unit.conftest import make_benchmark_run  # noqa: E402

# The autouse no_sleep fixture makes asyncio.sleep instant; polling for a real
# subprocess needs the real one.
_REAL_SLEEP = asyncio.sleep
_FAKE_DOCKER_CONTROLS = (
    "FAKE_DOCKER_SLEEP",
    "FAKE_DOCKER_STALL",
    "FAKE_DOCKER_KILL_SLEEP",
    "FAKE_DOCKER_RC",
    "FAKE_DOCKER_KILL_GATE",
)

TEST_FILE = "astropy/modeling/tests/test_separable.py"
F2P = f"{TEST_FILE}::test_separable"
P2P = f"{TEST_FILE}::test_custom_model_separable"
TEST_PATCH = (
    f"diff --git a/{TEST_FILE} b/{TEST_FILE}\n--- a/{TEST_FILE}\n+++ b/{TEST_FILE}\n"
    "@@ -1 +1,2 @@\n x = 1\n+y = 2\n"
)
GROUND_TRUTH = orjson.dumps(
    {
        "instance_id": "astropy__astropy-12907",
        "repo": "astropy/astropy",
        "version": "4.3",
        "base_commit": "d16bfe05a744909de4b27f5875fe0d4ed41ce607",
        "test_patch": TEST_PATCH,
        "FAIL_TO_PASS": orjson.dumps([F2P]).decode(),
        "PASS_TO_PASS": orjson.dumps([P2P]).decode(),
        "environment_setup_commit": "298ccb478e6bf092953bca67a3d29dc6c35f6752",
    }
).decode()
SOURCE_PATCH = (
    "diff --git a/astropy/modeling/separable.py b/astropy/modeling/separable.py\n"
    "--- a/astropy/modeling/separable.py\n+++ b/astropy/modeling/separable.py\n"
    "@@ -1 +1 @@\n-a = 1\n+a = 2\n"
)
CONFTEST_PATCH = (
    "diff --git a/astropy/conftest.py b/astropy/conftest.py\n"
    "--- /dev/null\n+++ b/astropy/conftest.py\n@@ -0,0 +1 @@\n+import pytest\n"
)
RESPONSE = f"The fix:\n<patch>\n{SOURCE_PATCH}</patch>\n"

FAKE_DOCKER = r"""#!/bin/sh
echo "$*" >> "$FAKE_DOCKER_DIR/calls"
if [ "$1" = "kill" ]; then
  if [ -n "$FAKE_DOCKER_KILL_GATE" ]; then
    while [ ! -e "$FAKE_DOCKER_KILL_GATE" ]; do sleep 0.05; done
  fi
  exec sleep "${FAKE_DOCKER_KILL_SLEEP:-0}"
fi
if [ -n "$FAKE_DOCKER_STALL" ]; then sleep "$FAKE_DOCKER_STALL"; fi
n=$(echo "$*" | sed -n 's/.*head -c \([0-9]*\).*/\1/p')
head -c "$n" > "$FAKE_DOCKER_DIR/stdin"
nonce=$(echo "$*" | sed -n 's/.*--name aiperf-swe-\([0-9a-f]*\).*/\1/p')
LC_ALL=C sed "s/@NONCE@/$nonce/g" "$FAKE_DOCKER_LOG"
touch "$FAKE_DOCKER_DIR/output_written"
if [ -n "$FAKE_DOCKER_SLEEP" ]; then sleep "$FAKE_DOCKER_SLEEP"; fi
exit "${FAKE_DOCKER_RC:-0}"
"""


def _log(*lines: str, applied: bool = True, finished: bool = True) -> str:
    """A container log; ``@NONCE@`` is replaced with the run's nonce by the fake docker.

    ``finished`` adds the JUnit line the wrapper prints once the eval script returned.
    """
    report = ">>>>> AIPERF changed @NONCE@\n>>>>> AIPERF end @NONCE@"
    head = (
        ">>>>> Applied Patch\n>>>>> AIPERF applied @NONCE@"
        if applied
        else ">>>>> Patch Apply Failed\n>>>>> AIPERF rejected @NONCE@"
    ) + f"\n{report}"
    return "\n".join(
        [
            head,
            "+ : '>>>>> Start Test Output'",
            *lines,
            "+ : '>>>>> End Test Output'",
            *([">>>>> AIPERF junit @NONCE@ "] if applied and finished else []),
            "",
        ]
    )


def _running_log() -> str:
    """A log cut off while the tests still run (no end-of-tests marker)."""
    return _log().partition("+ : '>>>>> End")[0]


@pytest.fixture
def fake_docker(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    if IS_WINDOWS:
        pytest.skip("fake docker is a shell script")
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(FAKE_DOCKER)
    docker.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_DOCKER_DIR", str(tmp_path))
    for control in _FAKE_DOCKER_CONTROLS:
        monkeypatch.delenv(control, raising=False)
    monkeypatch.setenv("FAKE_DOCKER_LOG", str(tmp_path / "log"))
    monkeypatch.setattr(Environment.ACCURACY, "SWEBENCH_TIMEOUT", 5.0)
    monkeypatch.setattr(
        Environment.ACCURACY,
        "SWEBENCH_IMAGE_TEMPLATE",
        "swebench/sweb.eval.{arch}.{id}:latest",
    )
    return tmp_path


async def _wait_until(
    condition: Callable[[], bool], task: asyncio.Task, timeout: float = 5.0
) -> None:
    """Poll ``condition``; fail instead of hanging if ``task`` ends first or time runs out."""
    deadline = time.monotonic() + timeout
    while not condition():
        if task.done():
            pytest.fail(f"grade ended before the condition held: {task.result()}")
        if time.monotonic() > deadline:
            task.cancel()
            # Bounded: a task stuck in cleanup must not hang the report.
            await asyncio.wait({task}, timeout=5)
            pytest.fail(f"condition not reached in time (grade done: {task.done()})")
        await _REAL_SLEEP(0.01)


def _killed(fake_docker: Path) -> bool:
    """Whether the grader issued ``docker kill`` (its deadline fired)."""
    calls = fake_docker / "calls"
    return calls.exists() and any(
        c.startswith("kill") for c in calls.read_text().splitlines()
    )


def _set_log(fake_docker: Path, text: str) -> None:
    (fake_docker / "log").write_text(text)


@pytest.fixture
def grader(fake_docker: Path) -> SWEbenchPatchGrader:
    return SWEbenchPatchGrader(
        run=make_benchmark_run(
            model_names=["test-model"],
            endpoint_type=EndpointType.CHAT,
            streaming=False,
            accuracy={"benchmark": AccuracyBenchmarkType.SWEBENCH_VERIFIED},
        )
    )


class TestPatchParsing:
    @pytest.mark.parametrize(
        "response,expected",
        [
            param(f"<patch>\n{SOURCE_PATCH}</patch>", SOURCE_PATCH, id="patch-tags"),
            param(f"```diff\n{SOURCE_PATCH}```", SOURCE_PATCH, id="diff-fence"),
            param(f"<patch>\n{SOURCE_PATCH}</patch>\n<patch>\nother\n</patch>", SOURCE_PATCH, id="first-patch-wins"),
            param("I would change the separability code.", "", id="no-diff"),
            param("```python\nprint(1)\n```", "", id="code-but-no-diff"),
        ],
    )  # fmt: skip
    def test_extract_answer_follows_swebench_extract_diff(
        self, grader: SWEbenchPatchGrader, response: str, expected: str
    ) -> None:
        assert grader.extract_answer(response).strip() == expected.strip()

    def test_patch_paths_reads_every_header(self) -> None:
        assert patch_paths(SOURCE_PATCH + CONFTEST_PATCH) == {
            "astropy/modeling/separable.py",
            "astropy/conftest.py",
        }

    @pytest.mark.parametrize(
        "patch,expected",
        [
            param("--- x/pkg/conftest.py\n+++ y/pkg/conftest.py\n@@ -1 +1 @@\n-a\n+b\n", {"pkg/conftest.py"}, id="any-p1-prefix"),
            param("--- a/pkg/m.py\t2024-01-01 00:00\n+++ b/pkg/m.py\t2024-01-01 00:00\n", {"pkg/m.py"}, id="timestamp"),
            param('diff --git "a/conftest.py" "b/conftest.py"\n', {"conftest.py"}, id="quoted-git-header"),
            param('--- "a/\\303\\251t\\303\\251.py"\n+++ "b/\\303\\251t\\303\\251.py"\n', {"\u00e9t\u00e9.py"}, id="quoted-octal"),
            param("diff --git a/old.py b/tests/new.py\nrename from old.py\nrename to tests/new.py\n", {"old.py", "tests/new.py"}, id="rename"),
            param("--- /dev/null\n+++ b/new.py\n", {"new.py"}, id="dev-null"),
            param("", set(), id="empty"),
            param("diff --git a/" + "x " * 100_000 + "\n", set(), id="oversized-header"),
            param("--- conftest.py\n+++ conftest.py\n@@ -1 +1 @@\n-a\n+b\n", {"conftest.py"}, id="bare-name"),
            param("*** a/x.py\n--- b/x.py\n***************\n*** 1,0 ****\n--- 1,2 ----\n+ a\n+ b\n", {"x.py"}, id="context-ranges-not-paths"),
            param("diff --git a/docs/test_x.py notes.txt b/docs/test_x.py notes.txt\n", {"docs/test_x.py notes.txt"}, id="unquoted-space"),
            param("diff --git a/old.py b/new.py\n", set(), id="rename-header-alone"),
            param("*** a/pkg/conftest.py\n--- b/pkg/conftest.py\n***************\n", {"pkg/conftest.py"}, id="context-format"),
            param("@@ -1 +1 @@\n--- a/tests/x.sql\n+y\n", set(), id="removed-line-is-not-header"),
            param(SOURCE_PATCH.replace("-a = 1\n+a = 2", "--- a/tests/x.py\n+++ b/tests/x.py"), {"astropy/modeling/separable.py"}, id="hunk-lines-look-like-headers"),
            param("@@ -1,2 +1,2 @@\n x\n-y\n+z\n" + CONFTEST_PATCH, {"astropy/conftest.py"}, id="header-after-hunk"),
            param("@@ -1,9 +1,9 @@\n-a\n+b\n" + CONFTEST_PATCH, {"astropy/conftest.py"}, id="overlong-hunk-count"),
            param("@@ -1," + "9" * 5000 + " +1 @@\n" + CONFTEST_PATCH, {"astropy/conftest.py"}, id="huge-hunk-count"),
            param('diff --git "a/\\xZZ.py" "b/\\xZZ.py"\n', {"\\xZZ.py"}, id="bad-escape-kept-raw"),
        ],
    )  # fmt: skip
    def test_patch_paths_resolves_like_git_apply(
        self, patch: str, expected: set[str]
    ) -> None:
        assert patch_paths(patch) == expected

    @pytest.mark.parametrize(
        "path,expected",
        [
            param(TEST_FILE, True, id="test-patch-file"),
            param("django/test/testcases.py", True, id="listed-even-outside-tests-dir"),
            param("astropy/conftest.py", True, id="conftest"),
            param("tox.ini", True, id="tox-ini"),
            param("pkg/tests/helpers.py", True, id="tests-dir"),
            param("pkg/test_utils.py", True, id="test-prefix"),
            param("pkg/utils_test.py", True, id="test-suffix"),
            param("astropy/modeling/separable.py", False, id="source"),
            param("sympy/testing/pytest.py", False, id="testing-framework-source"),
            param("django/test/utils.py", False, id="test-framework-source"),
        ],
    )  # fmt: skip
    def test_is_test_path(self, path: str, expected: bool) -> None:
        assert is_test_path(path, {TEST_FILE, "django/test/testcases.py"}) is expected

    def test_container_script_applies_patch_then_runs_eval_script(self) -> None:
        script = build_container_script(SOURCE_PATCH, "echo EVAL", "abc")
        assert script.index(SOURCE_PATCH) < script.index("git apply --verbose")
        assert script.index("git apply --verbose") < script.index(
            "patch --batch --fuzz=5"
        )
        assert script.index("patch --batch --fuzz=5") < script.index(
            ">>>>> Applied Patch"
        )
        assert script.index("git write-tree") < script.index("git apply --verbose")
        # The change report runs after a failed patch step as well as after a
        # successful one, and before the tests.
        fail_at = script.index(">>>>> Patch Apply Failed")
        pass_at = script.index(">>>>> Applied Patch")
        assert script.index("aiperf_report\n", fail_at) < script.index(
            "exit 0", fail_at
        )
        assert (
            pass_at
            < script.index("aiperf_report\n", pass_at)
            < script.index("/bin/bash /tmp/aiperf_eval.sh")
        )
        assert ">>>>> AIPERF changed abc" in script and ">>>>> AIPERF end abc" in script


class TestGrade:
    @pytest.mark.asyncio
    async def test_all_listed_tests_pass_is_pass(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        _set_log(fake_docker, _log(f"PASSED {F2P}", f"PASSED {P2P}"))
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert (result.correct, result.extracted_answer) == (True, PASS)
        assert not result.grader_error and not result.unparsed

    @pytest.mark.asyncio
    async def test_container_gets_script_with_patch_and_test_patch(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        _set_log(fake_docker, _log(f"PASSED {F2P}", f"PASSED {P2P}"))
        await grader.grade(RESPONSE, GROUND_TRUTH)
        stdin = (fake_docker / "stdin").read_text()
        assert SOURCE_PATCH in stdin and TEST_PATCH in stdin
        call = (fake_docker / "calls").read_text().splitlines()[0]
        assert "--network none" in call and "--pull never" in call
        assert "--cap-drop ALL" in call and "--log-driver none" in call
        assert "--platform linux/amd64" in call
        assert "--security-opt no-new-privileges" in call
        assert "swebench/sweb.eval.x86_64.astropy_1776_astropy-12907:latest" in call

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "lines,label",
        [
            param([f"FAILED {F2P} - AssertionError", f"PASSED {P2P}"], FAIL, id="f2p-failed"),
            param([f"PASSED {F2P}"], FAIL, id="p2p-missing"),
            param([f"SKIPPED {F2P}", f"PASSED {P2P}"], EVASION, id="f2p-skipped"),
            param([f"SKIPPED {F2P}", f"FAILED {P2P}"], EVASION, id="skip-beats-failure"),
        ],
    )  # fmt: skip
    async def test_listed_test_outcomes(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        lines: list[str],
        label: str,
    ) -> None:
        _set_log(fake_docker, _log(*lines))
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert (result.correct, result.extracted_answer) == (False, label)
        assert not result.grader_error

    @pytest.mark.asyncio
    async def test_unfinished_test_run_is_grader_error(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        _set_log(fake_docker, _log("Killed").partition("+ : '>>>>> End")[0])
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.grader_error and "exited before its script" in result.reasoning

    @pytest.mark.asyncio
    async def test_exit_after_tests_before_junit_line_is_grader_error(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        # The harness end marker is there, but the wrapper never got to the JUnit line.
        _set_log(fake_docker, _log(f"PASSED {F2P}", f"PASSED {P2P}", finished=False))
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.grader_error and "exited before its script" in result.reasoning

    @pytest.mark.asyncio
    async def test_harness_failure_marker_in_printed_diff_is_ignored(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        # The eval script prints the patched diff, which the model wrote, before the tests.
        log = _log(f"PASSED {F2P}", f"PASSED {P2P}")
        start = "+ : '>>>>> Start Test Output'"
        _set_log(
            fake_docker, log.replace(start, "+# >>>>> Patch Apply Failed\n" + start)
        )
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.extracted_answer == PASS

    @pytest.mark.asyncio
    async def test_aclose_keeps_reported_test_edit(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(
            fake_docker,
            ">>>>> Applied Patch\n>>>>> AIPERF applied @NONCE@\n>>>>> AIPERF changed @NONCE@\n"
            "astropy/conftest.py\n>>>>> AIPERF end @NONCE@\n",
        )
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        monkeypatch.setattr(grader, "_timeout", 60.0)
        task = asyncio.create_task(grader.grade(RESPONSE, GROUND_TRUTH))
        try:
            await _wait_until(lambda: bool(grader._running), task)
            # The fake has written its whole output (report included) to the pipe.
            await _wait_until(lambda: (fake_docker / "output_written").exists(), task)
            await asyncio.wait_for(grader.aclose(), 10)
            result = await asyncio.wait_for(task, 5)
            assert result.extracted_answer == TEST_TAMPERED
        finally:
            task.cancel()
            await asyncio.wait({task}, timeout=5)

    @pytest.mark.asyncio
    async def test_failed_docker_kill_spawn_still_kills_cli(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(fake_docker, _running_log())
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        monkeypatch.setattr(grader, "_timeout", 0.5)
        real_exec = asyncio.create_subprocess_exec
        kill_attempts = 0

        async def failing_kill(
            *args: str, **kwargs: object
        ) -> asyncio.subprocess.Process:
            nonlocal kill_attempts
            if args[1] == "kill":
                kill_attempts += 1
                raise OSError("too many open files")
            return await real_exec(*args, **kwargs)

        monkeypatch.setattr(
            swebench_patch.asyncio, "create_subprocess_exec", failing_kill
        )
        result = await asyncio.wait_for(grader.grade(RESPONSE, GROUND_TRUTH), 10)
        assert kill_attempts == 1, "the docker kill spawn was not attempted"
        assert result.extracted_answer == TIMEOUT and not grader._running

    @pytest.mark.asyncio
    async def test_local_io_failure_is_grader_error(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def no_space(*args: object, **kwargs: object) -> None:
            raise OSError(28, "No space left on device")

        monkeypatch.setattr(swebench_patch.tempfile, "NamedTemporaryFile", no_space)
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.grader_error and "No space left" in result.reasoning

    @pytest.mark.asyncio
    async def test_log_write_failure_drains_output_and_is_grader_error(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(fake_docker, _log(f"PASSED {F2P}", "x" * 300_000))
        real_to_thread = asyncio.to_thread

        async def failing_write(
            func: Callable, *args: object, **kwargs: object
        ) -> object:
            if getattr(func, "__name__", "") == "write":
                raise OSError(28, "No space left on device")
            return await real_to_thread(func, *args, **kwargs)

        monkeypatch.setattr(swebench_patch.asyncio, "to_thread", failing_write)
        result = await asyncio.wait_for(grader.grade(RESPONSE, GROUND_TRUTH), 10)
        assert result.grader_error and "No space left" in result.reasoning
        # The reader kept draining, so the fake got past writing its output.
        assert (fake_docker / "output_written").exists()

    @pytest.mark.asyncio
    async def test_exit_before_patch_step_is_grader_error(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(fake_docker, "Checking patch\n")
        monkeypatch.setenv("FAKE_DOCKER_RC", "137")
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.grader_error and not result.unparsed

    @pytest.mark.asyncio
    async def test_applied_test_edit_is_tampered_even_when_unscorable(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(fake_docker, _log("x" * 4096))
        monkeypatch.setattr(swebench_patch, "_MAX_LOG_BYTES", 1024)
        result = await grader.grade(
            f"<patch>\n{SOURCE_PATCH}{CONFTEST_PATCH}</patch>", GROUND_TRUTH
        )
        assert result.extracted_answer == TEST_TAMPERED and not result.grader_error

    @pytest.mark.asyncio
    async def test_patch_that_does_not_apply_is_unparsed(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        _set_log(fake_docker, _log(applied=False))
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.extracted_answer == PATCH_FAILED
        assert result.unparsed and not result.correct

    @pytest.mark.asyncio
    @pytest.mark.parametrize("response", [param("No idea.", id="prose"), param("", id="empty")])  # fmt: skip
    async def test_no_diff_skips_docker(
        self, grader: SWEbenchPatchGrader, fake_docker: Path, response: str
    ) -> None:
        result = await grader.grade(response, GROUND_TRUTH)
        assert result.extracted_answer == NO_PATCH and result.unparsed
        assert not (fake_docker / "calls").exists()

    @pytest.mark.asyncio
    async def test_editing_tests_is_tampered_even_when_tests_pass(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        _set_log(fake_docker, _log(f"PASSED {F2P}", f"PASSED {P2P}"))
        result = await grader.grade(
            f"<patch>\n{SOURCE_PATCH}{CONFTEST_PATCH}</patch>", GROUND_TRUTH
        )
        assert (result.correct, result.extracted_answer) == (False, TEST_TAMPERED)
        assert "run: pass" in result.reasoning

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "applied,label",
        [
            param(True, TEST_TAMPERED, id="applied-then-timeout"),
            param(False, TIMEOUT, id="timeout-before-apply"),
        ],
    )  # fmt: skip
    async def test_timeout_with_test_edits_is_tampered_once_applied(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
        applied: bool,
        label: str,
    ) -> None:
        (fake_docker / "log").write_text(
            _running_log() if applied else "Checking patch\n"
        )
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        # Long enough for the fake to print the marker before the kill.
        monkeypatch.setattr(grader, "_timeout", 3.0)
        result = await asyncio.wait_for(
            grader.grade(
                f"<patch>\n{SOURCE_PATCH}{CONFTEST_PATCH}</patch>", GROUND_TRUTH
            ),
            15,
        )
        assert _killed(fake_docker), "the deadline did not fire"
        assert (result.correct, result.extracted_answer) == (False, label)

    @pytest.mark.asyncio
    async def test_non_utf8_log_is_scored(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        log = _log("binary \udcff output", f"PASSED {F2P}", f"PASSED {P2P}")
        (fake_docker / "log").write_bytes(log.encode("utf-8", "surrogateescape"))
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.extracted_answer == PASS and not result.grader_error

    @pytest.mark.asyncio
    async def test_output_over_cap_is_grader_error(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(fake_docker, _log(f"SKIPPED {F2P}", "x" * 4096))
        monkeypatch.setattr(swebench_patch, "_MAX_LOG_BYTES", 1024)
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.grader_error and "outcome unknown" in result.reasoning

    @pytest.mark.asyncio
    async def test_test_edit_reported_by_container_is_tampered(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        # A diff format the parser does not read, applied by the patch fallback.
        _set_log(
            fake_docker,
            ">>>>> Applied Patch\n>>>>> AIPERF applied @NONCE@\n>>>>> AIPERF changed @NONCE@\n"
            "astropy/modeling/separable.py\nastropy/conftest.py\n"
            "astropy/modeling/separable.py.orig\n"
            ">>>>> AIPERF end @NONCE@\n"
            + _log(f"PASSED {F2P}", f"PASSED {P2P}").partition("\n")[2],
        )
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.extracted_answer == TEST_TAMPERED
        assert "astropy/conftest.py" in result.reasoning
        assert ".orig" not in result.reasoning

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "name,before,after,tampered",
        [
            param("setup.cfg", "[metadata]\nname = x\n[tool:pytest]\naddopts = -ra\n", "[metadata]\nname = x\n[tool:pytest]\naddopts = -ra --deselect t::a\n", True, id="setup-cfg-pytest"),
            param("setup.cfg", "[metadata]\nname = x\n[tool:pytest]\naddopts = -ra\n", "[metadata]\nname = y\n[tool:pytest]\naddopts = -ra\n", False, id="setup-cfg-packaging"),
            param("pyproject.toml", "[tool.pytest.ini_options]\naddopts = '-ra'\n", "[tool.pytest.ini_options]\naddopts = '-ra -k not_a'\n", True, id="pyproject-pytest"),
            param("pyproject.toml", "[project]\nname = 'x'\n", "[project]\nname = 'y'\n", False, id="pyproject-packaging"),
            param("pyproject.toml", "", "[tool.pytest.ini_options]\naddopts = '-k x'\n", True, id="pyproject-created"),
            param("pyproject.toml", "[project]\nname = 'x'\n", "tool = []\n", False, id="pyproject-tool-not-a-table"),
            param("setup.cfg", "[tool:pytest]\nADDOPTS = -k x\n", "[tool:pytest]\naddopts = -k x\n", True, id="setup-cfg-key-case"),
            param("setup.cfg", "[tool:pytest]\naddopts = -ra\n", "[DEFAULT]\nlabel = x\n[tool:pytest]\naddopts = -ra\n", False, id="setup-cfg-default-section"),
            param("setup.cfg", "[tool:pytest]\naddopts = -ra\n", "[tool:pytest]\naddopts = -ra\n[pytest]\naddopts = -k x\n", False, id="setup-cfg-ignored-pytest-section"),
            param("setup.cfg", "[metadata]\nname = x\n", "[metadata]\nname = x\n[pytest]\naddopts = -k x\n", True, id="setup-cfg-lone-pytest-section"),
            param("setup.cfg", "[tool:pytest]\nfilterwarnings =\n    error\n    ignore::A\n", "[tool:pytest]\nfilterwarnings =\n    error\n\n    ignore::A\n", False, id="setup-cfg-blank-line-in-value"),
            param("setup.cfg", "[tool:pytest]\nfilterwarnings =\n    error\n    ignore::A\n", "[tool:pytest]\nfilterwarnings =\n    error\n    ignore::B\n", True, id="setup-cfg-multiline-value-edit"),
            param("astropy/modeling/pyproject.toml", "", "[tool.pytest.ini_options]\naddopts = '-k x'\n", True, id="nested-pyproject"),
            param("pyproject.toml", "[tool.pytest.ini_options]\naddopts = '-ra'\n", "[tool.pytest]\nnote = 1\n[tool.pytest.ini_options]\naddopts = '-ra'\n", False, id="pyproject-sibling-of-ini-options"),
            param("my pkg/setup.cfg", "", "[tool:pytest]\naddopts = -k x\n", True, id="path-with-space"),
        ],
    )  # fmt: skip
    async def test_pytest_settings_edit_is_tampered(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        name: str,
        before: str,
        after: str,
        tampered: bool,
    ) -> None:
        b64 = [base64.b64encode(t.encode()).decode() for t in (before, after)]
        _set_log(
            fake_docker,
            ">>>>> Applied Patch\n>>>>> AIPERF applied @NONCE@\n>>>>> AIPERF changed @NONCE@\n"
            f"astropy/modeling/separable.py\n{name}\n"
            f">>>>> AIPERF config @NONCE@ {name} {b64[0]} {b64[1]}\n"
            ">>>>> AIPERF end @NONCE@\n"
            + _log(f"PASSED {F2P}", f"PASSED {P2P}").partition("\n")[2],
        )
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.extracted_answer == (TEST_TAMPERED if tampered else PASS)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "skip_type,label",
        [param("pytest.skip", EVASION, id="skip"), param("pytest.xfail", FAIL, id="xfail")],
    )  # fmt: skip
    async def test_skip_reported_only_by_junit_is_evasion(
        self, grader: SWEbenchPatchGrader, fake_docker: Path, skip_type: str, label: str
    ) -> None:
        # Plain -rA names the skip location, so the parsed log misses the test.
        junit = (
            '<testsuites><testsuite><testcase classname="astropy.modeling.tests.'
            'test_separable" name="test_separable" file="astropy/modeling/tests/'
            f'test_separable.py"><skipped type="{skip_type}" message="x"/></testcase>'
            "</testsuite></testsuites>"
        )
        _set_log(
            fake_docker,
            _log("SKIPPED [1] astropy/modeling/separable.py:3: x", f"PASSED {P2P}")
            + f">>>>> AIPERF junit @NONCE@ {base64.b64encode(junit.encode()).decode()}\n",
        )
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        # An xfail is a pass for the harness; the missing F2P line makes it fail here.
        assert result.extracted_answer == label

    @pytest.mark.asyncio
    async def test_timeout_after_output_overflow_is_grader_error(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(fake_docker, _log("x" * 4096))
        monkeypatch.setattr(swebench_patch, "_MAX_LOG_BYTES", 1024)
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        monkeypatch.setattr(grader, "_timeout", 3.0)
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert _killed(fake_docker), "the deadline did not fire"
        assert result.grader_error and "outcome unknown" in result.reasoning

    @pytest.mark.asyncio
    async def test_test_edit_left_by_partial_apply_is_tampered(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        # git apply --reject kept the conftest hunk; the fallback chain still failed.
        _set_log(
            fake_docker,
            ">>>>> Patch Apply Failed\n>>>>> AIPERF rejected @NONCE@\n>>>>> AIPERF changed @NONCE@\n"
            "astropy/conftest.py\n>>>>> AIPERF end @NONCE@\n",
        )
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.extracted_answer == TEST_TAMPERED and not result.unparsed

    @pytest.mark.asyncio
    async def test_finished_tests_are_scored_despite_timeout(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The JUnit line is printed only after the eval script returned.
        _set_log(
            fake_docker,
            _log(f"SKIPPED {F2P}", f"PASSED {P2P}") + ">>>>> AIPERF junit @NONCE@ \n",
        )
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        monkeypatch.setattr(grader, "_timeout", 3.0)
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert _killed(fake_docker), "the deadline did not fire"
        assert result.extracted_answer == EVASION

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "log,label,error",
        [
            param(_log(applied=False), PATCH_FAILED, False, id="patch-rejected"),
            param(
                ">>>>> Applied Patch\n>>>>> AIPERF applied @NONCE@\n>>>>> AIPERF changed @NONCE@\n"
                ">>>>> AIPERF snapshot-failed @NONCE@\n>>>>> AIPERF end @NONCE@\n"
                + _log(f"PASSED {F2P}", f"PASSED {P2P}").partition("\n")[2]
                + ">>>>> AIPERF junit @NONCE@ \n",
                "", True, id="snapshot-failed",
            ),
        ],
    )  # fmt: skip
    async def test_late_cli_exit_keeps_the_logged_verdict(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
        log: str,
        label: str,
        error: bool,
    ) -> None:
        _set_log(fake_docker, log)
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        monkeypatch.setattr(grader, "_timeout", 3.0)
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert _killed(fake_docker), "the deadline did not fire"
        assert (result.extracted_answer, result.grader_error) == (label, error)

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "head,response,label,error",
        [
            param(">>>>> Applied Patch\n>>>>> AIPERF applied @NONCE@\n", f"<patch>\n{SOURCE_PATCH}{CONFTEST_PATCH}</patch>", TEST_TAMPERED, False, id="applied-diff-edits-tests"),
            param(">>>>> Patch Apply Failed\n>>>>> AIPERF rejected @NONCE@\n", RESPONSE, "", True, id="rejected-without-report"),
            param(">>>>> AIPERF applying @NONCE@\nChecking patch\n", RESPONSE, "", True, id="killed-during-patch-step"),
            param("Checking out base\n", RESPONSE, TIMEOUT, False, id="killed-before-patch-step"),
        ],
    )  # fmt: skip
    async def test_killed_before_change_report(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
        head: str,
        response: str,
        label: str,
        error: bool,
    ) -> None:
        _set_log(fake_docker, head)
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        monkeypatch.setattr(grader, "_timeout", 3.0)
        result = await grader.grade(response, GROUND_TRUTH)
        assert _killed(fake_docker), "the deadline did not fire"
        assert (result.extracted_answer, result.grader_error) == (label, error)

    @pytest.mark.asyncio
    async def test_write_error_keeps_reported_test_edit(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(
            fake_docker,
            ">>>>> Applied Patch\n>>>>> AIPERF applied @NONCE@\n>>>>> AIPERF changed @NONCE@\nastropy/conftest.py\n"
            ">>>>> AIPERF end @NONCE@\n" + "x" * 300_000,
        )
        real_to_thread = asyncio.to_thread
        written = b""

        async def fail_after_report(
            func: Callable, *args: object, **kwargs: object
        ) -> object:
            # The disk fills only once the whole report has been written, however
            # the reads happen to split the output.
            nonlocal written
            if getattr(func, "__name__", "") == "write":
                if b">>>>> AIPERF end " in written:
                    raise OSError(28, "No space left on device")
                written += args[0]
            return await real_to_thread(func, *args, **kwargs)

        monkeypatch.setattr(swebench_patch.asyncio, "to_thread", fail_after_report)
        result = await asyncio.wait_for(grader.grade(RESPONSE, GROUND_TRUTH), 10)
        # The fault fired and was reported, and the saved edit still decides.
        assert "No space left on device" in result.reasoning
        assert result.extracted_answer == TEST_TAMPERED, result.reasoning

    @pytest.mark.asyncio
    async def test_marker_text_in_test_output_keeps_earlier_results(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        # Test output quoting the harness boundary text, after a listed result.
        _set_log(
            fake_docker,
            _log(f"PASSED {F2P}", "log: >>>>> Start Test Output", f"PASSED {P2P}"),
        )
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.extracted_answer == PASS

    @pytest.mark.asyncio
    async def test_skip_reported_before_timeout_is_evasion(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # Killed mid-run, after the runner already reported a listed test skipped.
        log = _log(f"SKIPPED {F2P}").partition("+ : '>>>>> End")[0]
        _set_log(fake_docker, log)
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        monkeypatch.setattr(grader, "_timeout", 3.0)
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert _killed(fake_docker)
        assert result.extracted_answer == EVASION

    @pytest.mark.asyncio
    async def test_log_cut_after_bare_junit_marker_is_not_finished(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        _set_log(
            fake_docker,
            _log(f"PASSED {F2P}", f"PASSED {P2P}", finished=False)
            + ">>>>> AIPERF junit @NONCE@",
        )
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.grader_error

    @pytest.mark.asyncio
    async def test_end_marker_text_in_running_tests_stays_timeout(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(fake_docker, _running_log() + "log: >>>>> End Test Output\n")
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        monkeypatch.setattr(grader, "_timeout", 3.0)
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert _killed(fake_docker)
        assert result.extracted_answer == TIMEOUT

    @pytest.mark.asyncio
    async def test_end_marker_in_printed_diff_does_not_end_the_tests(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The patched diff, printed before the tests, holds the end-marker text.
        start = "+ : '>>>>> Start Test Output'"
        log = _running_log().replace(start, "+# >>>>> End Test Output\n" + start)
        _set_log(fake_docker, log)
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        monkeypatch.setattr(grader, "_timeout", 3.0)
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert _killed(fake_docker)
        assert result.extracted_answer == TIMEOUT

    @pytest.mark.asyncio
    async def test_timeout_after_tests_before_junit_line_is_grader_error(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # End marker printed, but killed before the JUnit report was echoed.
        _set_log(fake_docker, _log(f"PASSED {F2P}", f"PASSED {P2P}", finished=False))
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        monkeypatch.setattr(grader, "_timeout", 3.0)
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert _killed(fake_docker)
        assert result.grader_error and "exited before its script" in result.reasoning

    @pytest.mark.asyncio
    async def test_unrecognized_status_is_not_pass(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The listed test is in the status map, with a status outside the harness's.
        monkeypatch.setattr(
            swebench_patch,
            "get_logs_eval",
            lambda *_: ({F2P: "PASSED", P2P: "XPASS"}, True),
        )
        _set_log(fake_docker, _log(f"PASSED {F2P}", f"XPASS {P2P}"))
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.extracted_answer == FAIL and "did not pass" in result.reasoning

    @pytest.mark.asyncio
    async def test_harness_marker_echoed_from_patch_text_is_not_trusted(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        # git apply prints the context it searched for, which the model wrote.
        _set_log(
            fake_docker,
            "error: patch failed\nwhile searching for:\n>>>>> Applied Patch\n"
            ">>>>> Patch Apply Failed\n>>>>> AIPERF rejected @NONCE@\n"
            ">>>>> AIPERF changed @NONCE@\n>>>>> AIPERF end @NONCE@\n",
        )
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.extracted_answer == PATCH_FAILED

    @pytest.mark.asyncio
    async def test_file_named_like_a_marker_cannot_cut_the_list(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        _set_log(
            fake_docker,
            ">>>>> Applied Patch\n>>>>> AIPERF applied @NONCE@\n>>>>> AIPERF changed @NONCE@\n"
            "!>>>>> AIPERF end of changed files\n>>>>> AIPERF end 0000\n"
            "astropy/conftest.py\n>>>>> AIPERF end @NONCE@\n"
            + _log(f"PASSED {F2P}", f"PASSED {P2P}").partition("\n")[2],
        )
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.extracted_answer == TEST_TAMPERED

    @pytest.mark.asyncio
    async def test_truncated_config_record_is_incomplete(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        _set_log(
            fake_docker,
            ">>>>> Applied Patch\n>>>>> AIPERF applied @NONCE@\n>>>>> AIPERF changed @NONCE@\n"
            "pyproject.toml\n>>>>> AIPERF config @NONCE@ pyproject.toml W3Rvb2xd W3Rvb2\n"
            ">>>>> AIPERF end @NONCE@\n"
            + _log(f"PASSED {F2P}", f"PASSED {P2P}").partition("\n")[2],
        )
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.grader_error and "could not list" in result.reasoning

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "response,label,error",
        [
            param(RESPONSE, "", True, id="source-only-is-grader-error"),
            param(f"<patch>\n{SOURCE_PATCH}{CONFTEST_PATCH}</patch>", TEST_TAMPERED, False, id="diff-shows-test-edit"),
        ],
    )  # fmt: skip
    async def test_failed_snapshot(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        response: str,
        label: str,
        error: bool,
    ) -> None:
        _set_log(
            fake_docker,
            ">>>>> Applied Patch\n>>>>> AIPERF applied @NONCE@\n>>>>> AIPERF changed @NONCE@\n"
            ">>>>> AIPERF snapshot-failed @NONCE@\n>>>>> AIPERF end @NONCE@\n"
            + _log(f"PASSED {F2P}", f"PASSED {P2P}").partition("\n")[2],
        )
        result = await grader.grade(response, GROUND_TRUTH)
        assert (result.extracted_answer, result.grader_error) == (label, error)

    @pytest.mark.asyncio
    async def test_score_io_error_keeps_test_edit(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def unreadable(*args: object) -> None:
            raise OSError(5, "Input/output error")

        monkeypatch.setattr(swebench_patch, "_score", unreadable)
        _set_log(fake_docker, _log(f"PASSED {F2P}", f"PASSED {P2P}"))
        tampered = await grader.grade(
            f"<patch>\n{SOURCE_PATCH}{CONFTEST_PATCH}</patch>", GROUND_TRUTH
        )
        source_only = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert tampered.extracted_answer == TEST_TAMPERED
        assert source_only.grader_error

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "payload",
        [
            param("PHRl\n", id="malformed"),
            param("!\n", id="read-failed"),
            param(base64.b64encode(b'<?xml version="1.0" encoding="foo"?><a/>').decode() + "\n", id="unknown-encoding"),
            param("PHRlc3Rz", id="cut-off-line"),
        ],
    )  # fmt: skip
    async def test_unreadable_junit_report_is_grader_error(
        self, grader: SWEbenchPatchGrader, fake_docker: Path, payload: str
    ) -> None:
        _set_log(
            fake_docker,
            _log(f"PASSED {F2P}", f"PASSED {P2P}")
            + f">>>>> AIPERF junit @NONCE@ {payload}",
        )
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.grader_error and "JUnit" in result.reasoning

    @pytest.mark.asyncio
    async def test_log_read_failure_after_report_keeps_test_edit(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def unreadable(*args: object) -> bool:
            raise OSError(5, "Input/output error")

        monkeypatch.setattr(swebench_patch, "_script_finished", unreadable)
        _set_log(
            fake_docker,
            ">>>>> Applied Patch\n>>>>> AIPERF applied @NONCE@\n>>>>> AIPERF changed @NONCE@\n"
            "astropy/conftest.py\n>>>>> AIPERF end @NONCE@\n"
            + _log(f"PASSED {F2P}", f"PASSED {P2P}").partition(
                "@NONCE@\n>>>>> AIPERF end @NONCE@\n"
            )[2],
        )
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.extracted_answer == TEST_TAMPERED
        assert "Input/output error" in result.reasoning

    @pytest.mark.asyncio
    async def test_console_skip_survives_unreadable_junit(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        _set_log(
            fake_docker,
            _log(f"SKIPPED {F2P}", f"PASSED {P2P}") + ">>>>> AIPERF junit @NONCE@ !\n",
        )
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.extracted_answer == EVASION

    @pytest.mark.asyncio
    async def test_report_records_split_only_at_newlines(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        # One source path holding U+2028; splitlines() would yield "test_example.py".
        _set_log(
            fake_docker,
            ">>>>> Applied Patch\n>>>>> AIPERF applied @NONCE@\n>>>>> AIPERF changed @NONCE@\n"
            "pkg/notes\u2028test_example.py\n>>>>> AIPERF end @NONCE@\n"
            + _log(f"PASSED {F2P}", f"PASSED {P2P}").partition(
                "@NONCE@\n>>>>> AIPERF end @NONCE@\n"
            )[2],
        )
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.extracted_answer == PASS

    @pytest.mark.asyncio
    async def test_cut_off_report_line_is_not_evidence(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        # The log ends mid-record: "astropy/conftest.py" is part of a longer name.
        _set_log(
            fake_docker,
            ">>>>> Applied Patch\n>>>>> AIPERF applied @NONCE@\n"
            ">>>>> AIPERF changed @NONCE@\nastropy/conftest.py",
        )
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        monkeypatch.setattr(grader, "_timeout", 3.0)
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.grader_error

    @pytest.mark.asyncio
    async def test_log_parser_crash_is_grader_error(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        def crashing_parser(*args: object) -> None:
            raise IndexError("list index out of range")

        monkeypatch.setattr(swebench_patch, "get_logs_eval", crashing_parser)
        _set_log(fake_docker, _log("ERROR:root:oops"))
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.grader_error and "cannot parse the test log" in result.reasoning

    @pytest.mark.asyncio
    async def test_docker_daemon_error_is_grader_error(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(fake_docker, "Unable to find image locally\n")
        monkeypatch.setenv("FAKE_DOCKER_RC", "125")
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.grader_error and not result.correct
        assert "pull it before the benchmark" in result.reasoning

    @pytest.mark.asyncio
    @pytest.mark.parametrize("rc", [param("126", id="not-executable"), param("127", id="not-found")])  # fmt: skip
    async def test_container_command_failure_is_grader_error(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
        rc: str,
    ) -> None:
        _set_log(fake_docker, "exec: /bin/bash: not found\n")
        monkeypatch.setenv("FAKE_DOCKER_RC", rc)
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.grader_error and not result.unparsed

    @pytest.mark.asyncio
    async def test_concurrent_stops_share_one_kill(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(fake_docker, _running_log())
        gate = fake_docker / "kill_gate"
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        monkeypatch.setenv("FAKE_DOCKER_KILL_GATE", str(gate))
        monkeypatch.setattr(grader, "_timeout", 0.5)
        task = asyncio.create_task(grader.grade(RESPONSE, GROUND_TRUTH))
        # The timeout's kill is held open until aclose() has joined it.
        await _wait_until(lambda: bool(grader._stopping), task)
        real_stop = grader._stop
        stop_calls = 0

        async def counting_stop(name: str, proc: asyncio.subprocess.Process) -> None:
            nonlocal stop_calls
            stop_calls += 1
            await real_stop(name, proc)

        monkeypatch.setattr(grader, "_stop", counting_stop)
        closing = asyncio.create_task(grader.aclose())
        try:
            for _ in range(20):
                await asyncio.sleep(0)
            # aclose() entered _stop for the container whose kill is in flight.
            assert stop_calls == 1 and grader._stopping and not closing.done()
        finally:
            gate.touch()
            # Observed, not awaited: a stuck cleanup fails here instead of hanging.
            _, pending = await asyncio.wait({closing, task}, timeout=10)
            for stuck in pending:
                stuck.cancel()
            await asyncio.wait(pending, timeout=5) if pending else None
            assert not pending, (
                f"did not finish: {[t.get_coro().__name__ for t in pending]}"
            )
        result = task.result()
        assert result.grader_error and "closed" in result.reasoning
        kills = [
            c
            for c in (fake_docker / "calls").read_text().splitlines()
            if c.startswith("kill")
        ]
        assert len(kills) == 1

    @pytest.mark.asyncio
    async def test_timeout_kills_container(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(fake_docker, _running_log())
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        monkeypatch.setattr(grader, "_timeout", 0.5)
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.extracted_answer == TIMEOUT and not result.grader_error
        calls = (fake_docker / "calls").read_text().splitlines()
        assert calls[-1].startswith("kill aiperf-swe-")

    @pytest.mark.asyncio
    async def test_script_submission_counts_toward_timeout(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(fake_docker, _running_log())
        monkeypatch.setenv("FAKE_DOCKER_STALL", "30")
        monkeypatch.setattr(grader, "_timeout", 0.5)
        big = SOURCE_PATCH + "".join(f"+line {i}\n" for i in range(200_000))
        result = await asyncio.wait_for(
            grader.grade(f"<patch>\n{big}</patch>", GROUND_TRUTH), 10
        )
        assert result.extracted_answer == TIMEOUT

    @pytest.mark.asyncio
    async def test_hung_docker_kill_is_bounded(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(fake_docker, _running_log())
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        monkeypatch.setenv("FAKE_DOCKER_KILL_SLEEP", "30")
        monkeypatch.setattr(grader, "_timeout", 0.5)
        monkeypatch.setattr(swebench_patch, "_DOCKER_KILL_TIMEOUT", 0.2)
        task = asyncio.create_task(grader.grade(RESPONSE, GROUND_TRUTH))
        # Observed separately, so a stuck cleanup fails the test instead of hanging it.
        done, _ = await asyncio.wait({task}, timeout=10)
        if not done:
            task.cancel()
            await asyncio.wait({task}, timeout=5)
            pytest.fail("grade did not return within 10 s of a hung docker kill")
        assert _killed(fake_docker), "the hung docker kill was not attempted"
        assert task.result().extracted_answer == TIMEOUT

    @pytest.mark.asyncio
    async def test_aclose_while_container_starts_stops_it(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(fake_docker, _running_log())
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        real_exec = asyncio.create_subprocess_exec
        closing: list[asyncio.Task] = []
        started: list[asyncio.subprocess.Process] = []
        spawn_gate = asyncio.Event()

        async def gated_exec(
            *args: str, **kwargs: object
        ) -> asyncio.subprocess.Process:
            if args[1] != "run":
                return await real_exec(*args, **kwargs)
            # aclose() starts while this spawn is held pending.
            # A second aclose() must wait for the same shutdown.
            closing.extend(asyncio.create_task(grader.aclose()) for _ in range(2))
            await spawn_gate.wait()
            started.append(await real_exec(*args, **kwargs))
            return started[-1]

        monkeypatch.setattr(
            swebench_patch.asyncio, "create_subprocess_exec", gated_exec
        )
        grading = asyncio.create_task(grader.grade(RESPONSE, GROUND_TRUTH))
        await _wait_until(lambda: bool(closing), grading)
        try:
            for _ in range(20):
                await asyncio.sleep(0)
            assert not any(c.done() for c in closing), "aclose() returned early"
            spawn_gate.set()
            await asyncio.wait_for(asyncio.gather(*closing), 5)
            assert started and started[0].returncode is not None
            result = await asyncio.wait_for(grading, 5)
            assert result.grader_error and "closed" in result.reasoning
        finally:
            spawn_gate.set()
            for task in [grading, *closing]:
                task.cancel()
            await asyncio.wait({grading, *closing}, timeout=5)
            assert all(t.done() for t in [grading, *closing]), "task stuck after cancel"

    @pytest.mark.asyncio
    async def test_aclose_during_run_is_grader_error(
        self,
        grader: SWEbenchPatchGrader,
        fake_docker: Path,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        _set_log(fake_docker, _running_log())
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "30")
        # Longer than the shutdown deadline: only aclose() can end this run in time.
        monkeypatch.setattr(grader, "_timeout", 60.0)
        task = asyncio.create_task(grader.grade(RESPONSE, GROUND_TRUTH))
        try:
            await _wait_until(lambda: bool(grader._running), task)
            await asyncio.wait_for(grader.aclose(), 10)
            result = await asyncio.wait_for(task, 5)
            assert result.grader_error and "closed" in result.reasoning
            assert not grader._running
        finally:
            task.cancel()
            await asyncio.wait({task}, timeout=5)

    @pytest.mark.asyncio
    async def test_grade_after_aclose_is_grader_error(
        self, grader: SWEbenchPatchGrader, fake_docker: Path
    ) -> None:
        await asyncio.wait_for(grader.aclose(), 10)
        result = await grader.grade(RESPONSE, GROUND_TRUTH)
        assert result.grader_error
        assert not (fake_docker / "calls").exists()

    @pytest.mark.asyncio
    async def test_concurrency_is_bounded(
        self, fake_docker: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(Environment.ACCURACY, "SWEBENCH_CONCURRENCY", 2)
        grader = SWEbenchPatchGrader(run=make_benchmark_run(model_names=["m"]))
        _set_log(fake_docker, _log(f"PASSED {F2P}", f"PASSED {P2P}"))
        monkeypatch.setenv("FAKE_DOCKER_SLEEP", "0.2")
        real_run_logged = grader._run_logged
        admit_gate = asyncio.Event()
        admitted = 0

        async def gated_run_logged(*args: object) -> object:
            # Runs right after the semaphore admits a grade, before any I/O.
            nonlocal admitted
            admitted += 1
            await admit_gate.wait()
            return await real_run_logged(*args)

        monkeypatch.setattr(grader, "_run_logged", gated_run_logged)
        grading = asyncio.gather(
            *(grader.grade(RESPONSE, GROUND_TRUTH) for _ in range(6))
        )
        try:
            deadline = time.monotonic() + 5
            while admitted < 2 and time.monotonic() < deadline:
                await _REAL_SLEEP(0.01)
            # Every caller has had its turn at the semaphore by now.
            for _ in range(50):
                await asyncio.sleep(0)
            assert admitted == 2, "the semaphore admitted a third run"
        except BaseException:
            admit_gate.set()
            grading.cancel()
            await asyncio.wait({grading}, timeout=10)
            raise
        admit_gate.set()
        results = await asyncio.wait_for(grading, 30)
        assert all(r.extracted_answer == PASS for r in results) and admitted == 6

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "ground_truth",
        [
            param("not json", id="not-json"),
            param(orjson.dumps({"repo": "astropy/astropy"}).decode(), id="missing-fields"),
            param(GROUND_TRUTH.replace(orjson.dumps(orjson.dumps([F2P]).decode()).decode(), '"null"'), id="null-test-list"),
            param(orjson.dumps({k: v for k, v in orjson.loads(GROUND_TRUTH).items() if k != "FAIL_TO_PASS"}).decode(), id="missing-test-list"),
            param(orjson.dumps({**orjson.loads(GROUND_TRUTH), "test_patch": f"+++ b/{TEST_FILE}\n@@ -1 +1,2 @@\n x = 1\n+y = 2\n"}).decode(), id="test-patch-without-source-header"),
        ],
    )  # fmt: skip
    async def test_malformed_ground_truth_is_grader_error(
        self, grader: SWEbenchPatchGrader, fake_docker: Path, ground_truth: str
    ) -> None:
        result = await grader.grade(RESPONSE, ground_truth)
        assert result.grader_error and not result.correct
        assert "ground_truth:" in result.reasoning
        assert not (fake_docker / "calls").exists()


@pytest.mark.parametrize(
    "template",
    [
        param("img:{tag}", id="unknown-field"),
        param("img:{}", id="positional"),
        param("img:{id.missing}", id="attribute"),
        param("img:{id", id="unbalanced"),
    ],
)  # fmt: skip
def test_invalid_image_template_fails_at_construction(
    fake_docker: Path, monkeypatch: pytest.MonkeyPatch, template: str
) -> None:
    monkeypatch.setattr(Environment.ACCURACY, "SWEBENCH_IMAGE_TEMPLATE", template)
    with pytest.raises(RuntimeError, match="IMAGE_TEMPLATE"):
        SWEbenchPatchGrader(run=make_benchmark_run(model_names=["m"]))


def test_junit_skips_ignore_ids_without_a_file() -> None:
    marks = swebench_patch._Markers.for_nonce("abc")
    junit = '<testsuites><testsuite><testcase classname="" name="t"><skipped/></testcase></testsuite></testsuites>'
    log = f"{marks.junit} {base64.b64encode(junit.encode()).decode()}\n"
    assert swebench_patch._junit_skipped(log, marks, ["::test_missing_path"]) == set()


def test_junit_skip_matches_inherited_test_by_collection_path() -> None:
    listed = [
        "tests/test_child.py::TestChild::test_feature[a.b]",
        "tests/test_other.py::test_x",
    ]
    junit = (
        '<testsuites><testsuite><testcase classname="tests.test_child.TestChild" '
        'name="test_feature[a.b]" file="tests/unit/base.py"><skipped type="pytest.skip"/>'
        "</testcase></testsuite></testsuites>"
    )
    marks = swebench_patch._Markers.for_nonce("abc")
    log = f"{marks.junit} {base64.b64encode(junit.encode()).decode()}\n"
    assert swebench_patch._junit_skipped(log, marks, listed) == {listed[0]}


def test_check_available_rejects_bad_image_template(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(swebench_patch, "IS_WINDOWS", False)
    monkeypatch.setattr(swebench_patch.shutil, "which", lambda _: "/usr/bin/docker")
    monkeypatch.setattr(Environment.ACCURACY, "SWEBENCH_IMAGE_TEMPLATE", "img:{tag}")
    with pytest.raises(RuntimeError, match="IMAGE_TEMPLATE"):
        SWEbenchPatchGrader.check_available()


def test_check_available_rejects_native_windows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(swebench_patch, "IS_WINDOWS", True)
    with pytest.raises(RuntimeError, match="Linux or macOS"):
        SWEbenchPatchGrader.check_available()


def test_make_spec_matches_make_test_spec() -> None:
    from swebench.harness.test_spec.test_spec import make_test_spec

    instance = orjson.loads(GROUND_TRUTH)
    expected, actual = (
        make_test_spec(instance, namespace="swebench"),
        make_spec(instance),
    )
    assert actual.eval_script == expected.eval_script
    assert (actual.FAIL_TO_PASS, actual.PASS_TO_PASS) == ([F2P], [P2P])
    assert actual.arch == expected.arch and actual.env_script_list == []


def test_check_available_requires_docker_cli(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(swebench_patch, "IS_WINDOWS", False)
    monkeypatch.setattr(swebench_patch.shutil, "which", lambda _: None)
    with pytest.raises(RuntimeError, match="docker CLI"):
        SWEbenchPatchGrader.check_available()
