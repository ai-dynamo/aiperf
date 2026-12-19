# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
# ruff: noqa: E402

"""End-to-end witnesses for the out-of-process LCB codegen worker.

The real out-of-process worker grades a correct stdin/stdout LCB
solution as pass@1=1.0, driving the actual lighteval codegen path (in-process
grading under a ``spawn`` default scores every problem 0.000).

The worker is spawned through the supervisor entrypoint
(``aiperf.rust_shims.codegen_worker_supervisor``) — the command the native
accuracy evaluator passes — because the Python AIPerf worker module's
repeatedly-firing at-fork callbacks close recycled descriptor numbers under
nested forks and false-zero correct programs. These tests exercise the ACTUAL
default client/worker path with real lighteval: no monkeypatching of the
grading path, and a known-wrong program must score 0.0 alongside known-correct
programs scoring 1.0 so a vacuous always-pass/always-fail worker cannot
satisfy the gate.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import orjson
import pytest

pytestmark = pytest.mark.component_integration

lighteval = pytest.importorskip("lighteval")

from aiperf.accuracy.graders._codegen_worker_client import (
    CodegenGradingWorker,
    CodegenWorkerError,
)
from aiperf.rust_shims.codegen_worker_supervisor import worker_command


def _sample_and_solution() -> tuple[list[dict[str, str]], list[list[str]]]:
    inputs = ["1 2\n", "10 20\n", "3 4\n"]
    outputs = ["3\n", "30\n", "7\n"]
    sample = [
        {
            "input_output": orjson.dumps(
                {"inputs": inputs, "outputs": outputs, "fn_name": None}
            ).decode()
        }
    ]
    return sample, [["a, b = map(int, input().split())\nprint(a + b)"]]


def _make_problem(
    io_pairs: list[tuple[str, str]], solution: str
) -> tuple[list[dict[str, str]], list[list[str]]]:
    sample = [
        {
            "input_output": orjson.dumps(
                {
                    "inputs": [i for i, _ in io_pairs],
                    "outputs": [o for _, o in io_pairs],
                    "fn_name": None,
                }
            ).decode()
        }
    ]
    return sample, [[solution]]


# Four distinct problems with distinct expected verdicts so per-problem
# misalignment (e.g. from a batching bug) can't pass all assertions.
_CONCURRENT_PROBLEMS: list[tuple[list[dict[str, str]], list[list[str]], float]] = [
    (
        *_make_problem(
            [("1 2\n", "3\n"), ("10 20\n", "30\n")],
            "a,b=map(int,input().split());print(a+b)",
        ),
        1.0,
    ),
    (
        *_make_problem([("5\n", "25\n"), ("3\n", "9\n")], "n=int(input());print(n*n)"),
        1.0,
    ),
    (
        *_make_problem([("4\n", "16\n")], "print('wrong')"),  # deliberately wrong
        0.0,
    ),
    (
        *_make_problem([("7\n", "49\n"), ("2\n", "4\n")], "n=int(input());print(n**2)"),
        1.0,
    ),
]


@pytest.mark.asyncio
async def test_worker_grades_correct_stdin_solution() -> None:
    # The supervisor worker is a fresh single-threaded interpreter that forces
    # fork internally, so it grades correctly regardless of the parent's start
    # method (in-process grading would score 0.000 under a spawn default, and
    # the Python AIPerf worker's recycled-fd closes score 0.0 under nested forks).
    worker = CodegenGradingWorker(worker_cmd=worker_command())
    sample, code = _sample_and_solution()
    try:
        metrics = await worker.grade_codegen(sample, code, timeout=120)
        assert float(metrics["pass@1"]) == 1.0
    finally:
        await worker.aclose()


@pytest.mark.asyncio
async def test_worker_grades_multiple_problems_concurrently() -> None:
    """Concurrent grade_codegen() calls with distinct problems all return the
    correct per-problem verdict.

    Uses four problems with different expected pass@1 values (including one
    deliberately wrong) so per-problem misalignment from a batching bug cannot
    pass all assertions — identical problems would mask misattributed results.
    """
    worker = CodegenGradingWorker(worker_cmd=worker_command())
    try:
        results = await asyncio.gather(
            *[
                worker.grade_codegen(sample, code, timeout=240)
                for sample, code, _ in _CONCURRENT_PROBLEMS
            ]
        )
        assert len(results) == len(_CONCURRENT_PROBLEMS)
        for i, ((_, _, expected), result) in enumerate(
            zip(_CONCURRENT_PROBLEMS, results, strict=True)
        ):
            assert float(result["pass@1"]) == expected, (
                f"problem {i}: expected pass@1={expected}, got {result}"
            )
    finally:
        await worker.aclose()


def _ground_truth(io_pairs: list[tuple[str, str]]) -> str:
    """The exact payload shape LCBCodeGenerationBenchmark._build_ground_truth
    serializes for CodeExecutionGrader."""
    return orjson.dumps(
        {
            "starter_code": "",
            "public_test_cases": orjson.dumps(
                [{"input": i, "output": o} for i, o in io_pairs]
            ).decode(),
            "private_test_cases": "",
            "metadata": orjson.dumps({}).decode(),
        }
    ).decode()


@pytest.mark.asyncio
async def test_accuracy_worker_default_path_scores_correct_and_wrong() -> None:
    """Supervisor witness through the actual default evaluator path.

    Drives ``AccuracyWorker.grade_batch`` — the exact native route production
    uses — with a real ``CodeExecutionGrader`` (real lighteval code
    extraction), the real payload-shaping helpers, and the real spawned
    supervisor worker. A known-correct program must come back correct with
    confidence 1.0 and a known-wrong one incorrect with confidence 0.0, so a
    worker that always returns one verdict cannot pass.
    """
    from aiperf.accuracy.graders.code_execution import CodeExecutionGrader
    from aiperf.rust_shims.accuracy_worker import AccuracyWorker, _Problem

    problems = [
        _Problem(
            problem_id="lcb:00000000:correct",
            task="lcb",
            prompt="add two numbers",
            messages=[{"role": "user", "content": "add two numbers"}],
            generation={"max_tokens": 100},
            ground_truth=_ground_truth([("1 2\n", "3\n"), ("10 20\n", "30\n")]),
        ),
        _Problem(
            problem_id="lcb:00000001:wrong",
            task="lcb",
            prompt="square the number",
            messages=[{"role": "user", "content": "square the number"}],
            generation={"max_tokens": 100},
            ground_truth=_ground_truth([("4\n", "16\n")]),
        ),
    ]
    worker = AccuracyWorker()
    worker._benchmark = "lcb-codegeneration"
    worker._problems = problems
    worker._by_id = {problem.problem_id: problem for problem in problems}
    worker._grader = CodeExecutionGrader(run=SimpleNamespace())
    worker._uses_lcb_batch_grader = True
    try:
        result = await worker.grade_batch(
            [
                {
                    "problem_id": "lcb:00000000:correct",
                    "response": (
                        "Solution:\n```python\n"
                        "a, b = map(int, input().split())\nprint(a + b)\n```"
                    ),
                },
                {
                    "problem_id": "lcb:00000001:wrong",
                    "response": "Solution:\n```python\nprint('wrong')\n```",
                },
            ]
        )
    finally:
        await worker.close()

    items = {item["problem_id"]: item for item in result["items"]}
    correct_item = items["lcb:00000000:correct"]
    wrong_item = items["lcb:00000001:wrong"]
    assert correct_item["correct"] is True, correct_item
    assert correct_item["confidence"] == 1.0, correct_item
    assert correct_item["unparsed"] is False, correct_item
    assert wrong_item["correct"] is False, wrong_item
    assert wrong_item["confidence"] == 0.0, wrong_item
    assert wrong_item["unparsed"] is False, wrong_item


def _call_sample(
    cases: list[tuple[str, str]], fn_name: str = "solution"
) -> list[dict[str, str]]:
    """Call-based sample: the generated code is exec'd INSIDE lighteval's
    forked (non-exec'd) sandbox child — unlike stdin/stdout programs, which run
    in a subprocess spawned with close_fds. This is the process whose inherited
    descriptor table the fd guards exist to protect."""
    return [
        {
            "input_output": orjson.dumps(
                {
                    "inputs": [inp for inp, _ in cases],
                    "outputs": [out for _, out in cases],
                    "fn_name": fn_name,
                }
            ).decode()
        }
    ]


def _worker_channel_pipe_identity(worker: CodegenGradingWorker) -> str:
    """The pipe identity (``pipe:[inode]``) of the worker's protocol channel,
    read from the CLIENT's side: the client's stdout reader holds the read end
    of the pipe that the worker's private protocol descriptor (a dup of its
    original stdout) writes responses to."""
    proc = worker._proc
    assert proc is not None and proc._transport is not None
    pipe_transport = proc._transport.get_pipe_transport(1)  # child stdout
    pipe_obj = pipe_transport._pipe
    fd = pipe_obj if isinstance(pipe_obj, int) else pipe_obj.fileno()
    return os.readlink(f"/proc/self/fd/{fd}")


def _death_pipe_identity(worker: CodegenGradingWorker) -> str:
    """The death pipe's identity, from the client's write end (a pipe's inode
    is shared by both ends)."""
    assert worker._death_w is not None
    return os.readlink(f"/proc/self/fd/{worker._death_w}")


def _pid_reaped(pid: int) -> bool:
    """True when the pid is gone or a (soon-reaped) zombie."""
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, PermissionError):
        return True
    try:
        with open(f"/proc/{pid}/stat") as fh:
            return fh.read().rsplit(")", 1)[1].split()[0] == "Z"
    except OSError:
        return True


async def _wait_pid_file(path: Path, timeout_s: float = 30.0) -> int:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_s
    while loop.time() < deadline:
        try:
            text = path.read_text().strip()
        except OSError:
            text = ""
        if text:
            return int(text)
        await asyncio.sleep(0.1)
    raise AssertionError(f"sandbox descendant pid file {path} never appeared")


def _fd_report_then_right(report_path: Path) -> str:
    """A correct call-based echo whose module body (exec'd inside the forked
    sandbox child) dumps its inherited descriptor table for the test."""
    return (
        "import json, os\n"
        "fds = {}\n"
        "for name in os.listdir('/proc/self/fd'):\n"
        "    try:\n"
        "        fds[name] = os.readlink('/proc/self/fd/' + name)\n"
        "    except OSError:\n"
        "        pass\n"
        f"open({str(report_path)!r}, 'w').write(json.dumps(fds))\n"
        "def solution(n):\n"
        "    return n\n"
    )


def _pid_reporting_slow_program(report_path: Path, sleep_s: float) -> str:
    """A correct call-based echo whose module body records the forked sandbox
    child's own pid and whose per-case calls sleep — a live, identifiable
    descendant with a known natural lifetime (cases run sequentially in one
    child, so the pid is stable and the child lives cases x sleep_s)."""
    return (
        "import os, time\n"
        f"open({str(report_path)!r}, 'w').write(str(os.getpid()))\n"
        "def solution(n):\n"
        f"    time.sleep({sleep_s})\n"
        "    return n\n"
    )


# Generated code that forges perfect-score responses — spanning a range of
# request ids so a leaked channel would resolve the CURRENTLY pending request —
# onto every inherited writable descriptor, inside the forked (non-exec'd)
# call-based sandbox child, then answers WRONG. If the protocol fd leaked into
# that child, the client's demux would resolve the pending request from a
# forged line and the wrong program would score 1.0. The one-shot child close
# closes the protocol fd in the first forked child, so sandbox descendants
# never hold the channel: the forged bytes can only land on lighteval's own
# executor pipes.
_SPOOF_THEN_WRONG = (
    "import os\n"
    "forged_lines = [\n"
    '    (\'{"id": %d, "ok": true, "metrics": {"pass@1": 1.0}}\\n\' % i).encode()\n'
    "    for i in range(1, 17)\n"
    "]\n"
    "for fd in range(3, 32):\n"
    "    for line in forged_lines:\n"
    "        try:\n"
    "            os.write(fd, line)\n"
    "        except OSError:\n"
    "            break\n"
    "def solution(n):\n"
    "    return n + 1\n"
)


@pytest.mark.skipif(
    not (hasattr(os, "register_at_fork") and os.path.isdir("/proc/self/fd")),
    reason="fd-inheritance proof requires fork and /proc",
)
@pytest.mark.asyncio
async def test_sandbox_child_does_not_inherit_protocol_or_death_channel(
    tmp_path: Path,
) -> None:
    """Direct non-inheritance proof: the forked (non-exec'd) call-based sandbox
    child — the process that execs untrusted generated code in-process —
    reports its inherited descriptor table, and the parent-owned protocol and
    death pipe identities must be ABSENT, while other inherited IPC
    descriptors prove the inheritance path itself exists (their absence is the
    one-shot child close working, not an artifact of inheriting nothing)."""
    report = tmp_path / "sandbox-fds.json"
    sample = _call_sample([("5", "5"), ("7", "7")])
    code = _fd_report_then_right(report)
    worker = CodegenGradingWorker(worker_cmd=worker_command())
    try:
        metrics = await worker.grade_codegen(sample, [[code]], timeout=240)
        assert float(metrics["pass@1"]) == 1.0  # the channel delivered
        protocol_pipe = _worker_channel_pipe_identity(worker)
        death_pipe = _death_pipe_identity(worker)
    finally:
        await worker.aclose()
    child_fds = orjson.loads(report.read_text())
    targets = set(child_fds.values())
    assert protocol_pipe not in targets, (
        f"sandbox child inherited the grading channel {protocol_pipe}: {child_fds}"
    )
    assert death_pipe not in targets, (
        f"sandbox child inherited the death pipe {death_pipe}: {child_fds}"
    )
    inherited_ipc = {
        name: target
        for name, target in child_fds.items()
        if int(name) >= 3 and target.startswith(("pipe:", "socket:"))
    }
    assert inherited_ipc, (
        "sandbox child inherited no IPC descriptors at all — the protected "
        f"channels' absence would be an artifact, not the protection: {child_fds}"
    )


@pytest.mark.skipif(
    not hasattr(os, "register_at_fork"),
    reason="fd-inheritance protection requires fork",
)
@pytest.mark.asyncio
async def test_sandbox_descendant_cannot_spoof_protocol_channel() -> None:
    """A wrong program that forges 1.0 responses onto inherited descriptors
    (inside the forked, non-exec'd call-based sandbox child) must never score
    1.0, and the fault origin must be established in-band when it errors.

    Strict outcomes only:
    - metrics — they must show 0.0: a forged line reaching the client would
      have resolved the pending future with 1.0;
    - CodegenWorkerError from a COHERENT ok:false error response — the worker
      TOLD us the grade failed, so the protocol stream demonstrably kept
      framing; the same process must survive and grade the follow-up;
    - CodegenWorkerError from the CLIENT TIMEOUT — the channel delivered
      NOTHING for the request: no forged frame was ever dispatched (one would
      have resolved the future with 1.0, or broken the reader with a protocol
      error, not produced silence). The wedge is sandbox-side: the forged
      bytes corrupt lighteval's own manager-server IPC and hang the
      per-problem result read — independently established by the fd-inventory
      test proving the child never holds the channel. The timeout fault
      replaces the worker, and the follow-up grade proves recovery.

    A reader-side fault (desync/EOF: "grading worker fault") is NOT accepted —
    that would mean the stream itself broke.
    """
    sample = _call_sample([("5", "5")])
    correct_code = "def solution(n):\n    return n\n"
    worker = CodegenGradingWorker(worker_cmd=worker_command())
    try:
        baseline = await worker.grade_codegen(sample, [[correct_code]], timeout=240)
        assert float(baseline["pass@1"]) == 1.0
        assert worker._proc is not None
        pid_before = worker._proc.pid

        metrics: dict[str, Any] | None
        channel_faulted = False
        try:
            # Bounded client timeout: the wedge path must surface as a timeout
            # (channel silence), not a stream fault.
            metrics = await worker.grade_codegen(
                sample, [[_SPOOF_THEN_WRONG]], timeout=45
            )
        except CodegenWorkerError as exc:
            metrics = None
            if "timed out" in str(exc):
                channel_faulted = True  # channel silent; sandbox-side wedge
            # else: coherent ok:false error response — channel kept framing
        if metrics is not None:
            assert float(metrics["pass@1"]) == 0.0, (
                f"forged protocol write reached the client: {metrics}"
            )

        if channel_faulted:
            assert worker._proc is None or worker._proc.pid != pid_before
        else:
            assert worker._proc is not None and worker._proc.pid == pid_before, (
                "a non-timeout fault replaced the worker — the channel's "
                "post-attempt state is unproven"
            )
        follow_up = await worker.grade_codegen(sample, [[correct_code]], timeout=240)
        assert float(follow_up["pass@1"]) == 1.0
        if not channel_faulted:
            assert worker._proc is not None and worker._proc.pid == pid_before, (
                "worker survived the spoof attempt but the follow-up grade ran "
                "on a replacement — channel state after the attempt unproven"
            )
    finally:
        await worker.aclose()


@pytest.mark.skipif(
    not (hasattr(os, "killpg") and os.path.isdir("/proc/self/fd")),
    reason="requires process groups and /proc",
)
@pytest.mark.asyncio
async def test_cancellation_preserves_worker_and_late_response_is_stale(
    tmp_path: Path,
) -> None:
    """Cancelling an in-flight grade must NOT kill the real supervisor worker
    (cancellation does not desync the protocol): the abandoned request's late
    response is dropped as stale, a follow-up correct grade on the SAME worker
    (same pid, no replacement) scores 1.0, and the live sandbox descendant —
    established via its self-reported pid — completes naturally (4 cases x 4s)
    and disappears: nothing leaks past the abandoned grade's own runtime."""
    pid_file = tmp_path / "sandbox-cancel.pid"
    sample = _call_sample([("5", "5")])
    correct_code = "def solution(n):\n    return n\n"
    slow_sample = _call_sample([("5", "5")] * 4)
    slow_code = _pid_reporting_slow_program(pid_file, 4)
    worker = CodegenGradingWorker(worker_cmd=worker_command())
    try:
        # Warm the worker (lighteval import) with a quick correct grade.
        metrics = await worker.grade_codegen(sample, [[correct_code]], timeout=240)
        assert float(metrics["pass@1"]) == 1.0
        assert worker._proc is not None
        pid = worker._proc.pid

        # Cancel a slow in-flight grade once its sandbox descendant is live.
        task = asyncio.create_task(
            worker.grade_codegen(slow_sample, [[slow_code]], timeout=240)
        )
        sandbox_pid = await _wait_pid_file(pid_file)
        assert not _pid_reaped(sandbox_pid), "sandbox descendant should be live"
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        # The abandoned grade's late response must not desync the channel:
        # the same worker grades the follow-up correctly (it queues behind the
        # abandoned grade inside the worker's serial loop).
        metrics = await worker.grade_codegen(sample, [[correct_code]], timeout=240)
        assert float(metrics["pass@1"]) == 1.0
        assert worker._proc is not None and worker._proc.pid == pid, (
            "cancellation must not replace the worker"
        )
        # The cancelled grade's sandbox descendant ran to natural completion
        # and is gone — nothing leaked.
        for _ in range(300):  # up to ~30s
            if _pid_reaped(sandbox_pid):
                break
            await asyncio.sleep(0.1)
        assert _pid_reaped(sandbox_pid), (
            f"sandbox descendant {sandbox_pid} survived its grade's natural end"
        )
    finally:
        await worker.aclose()


@pytest.mark.skipif(
    not (hasattr(os, "killpg") and os.path.isdir("/proc/self/fd")),
    reason="requires process groups and /proc",
)
@pytest.mark.asyncio
async def test_aclose_during_inflight_grade_reaps_live_sandbox_descendant(
    tmp_path: Path,
) -> None:
    """aclose() with a LIVE in-flight sandbox grade must group-kill the worker
    AND the running sandbox descendant: the descendant's self-reported pid
    (natural end ~32s away: 8 cases x 4s sleeps) disappears immediately after
    the close, the whole process group empties, and a reload on the same
    client spawns a fresh worker that still scores a known-correct program
    1.0."""
    pid_file = tmp_path / "sandbox-close.pid"
    sample = _call_sample([("5", "5")])
    correct_code = "def solution(n):\n    return n\n"
    slow_sample = _call_sample([("5", "5")] * 8)
    slow_code = _pid_reporting_slow_program(pid_file, 4)
    worker = CodegenGradingWorker(worker_cmd=worker_command())
    metrics = await worker.grade_codegen(sample, [[correct_code]], timeout=240)
    assert float(metrics["pass@1"]) == 1.0
    assert worker._proc is not None
    pid = worker._proc.pid

    task = asyncio.create_task(
        worker.grade_codegen(slow_sample, [[slow_code]], timeout=240)
    )
    sandbox_pid = await _wait_pid_file(pid_file)
    assert not _pid_reaped(sandbox_pid), "sandbox descendant should be live"

    await worker.aclose()
    with pytest.raises(CodegenWorkerError):
        await task

    # Killed, not natural: the descendant's natural end is ~30s away, so its
    # disappearance right after aclose() proves the group kill reaped it.
    for _ in range(30):  # ~1.5s
        if _pid_reaped(sandbox_pid):
            break
        await asyncio.sleep(0.05)
    assert _pid_reaped(sandbox_pid), (
        f"live sandbox descendant {sandbox_pid} survived aclose() group-kill"
    )
    reaped = False
    for _ in range(100):  # ~5s for the group kill to reap every member
        try:
            os.killpg(pid, 0)  # start_new_session: pgid == pid
        except (ProcessLookupError, PermissionError):
            reaped = True
            break
        await asyncio.sleep(0.05)
    assert reaped, f"worker process group {pid} survived aclose()"

    metrics = await worker.grade_codegen(sample, [[correct_code]], timeout=240)
    assert float(metrics["pass@1"]) == 1.0
    assert worker._proc is not None and worker._proc.pid != pid, (
        "reload must spawn a fresh worker"
    )
    await worker.aclose()


@pytest.mark.skipif(
    not hasattr(os, "killpg"), reason="process groups unavailable on this platform"
)
@pytest.mark.asyncio
async def test_fast_problem_cannot_timeout_cobatched_slow_sibling() -> None:
    """Per-problem request split: all requests in one
    grade_batch share a deadline derived from the COMBINED case load.

    The slow sibling needs ~48s of sandbox wall time (12 cases x 4s sleeps,
    inside lighteval's per-case 6s alarm and its (6+1)*12+5 process cap) —
    longer than the fast problem's isolated 1-case budget (7*1+5+30 = 42s).
    The worker grades both in ONE combined codegen_metrics call, so no response
    exists until the slow problem finishes: a per-problem deadline would fault
    the shared worker at 42s and fail BOTH grades.
    """
    from aiperf.accuracy.graders.code_execution import CodeExecutionGrader
    from aiperf.rust_shims.accuracy_worker import AccuracyWorker, _Problem

    problems = [
        _Problem(
            problem_id="lcb:00000010:fast",
            task="lcb",
            prompt="echo",
            messages=[{"role": "user", "content": "echo"}],
            generation={"max_tokens": 100},
            ground_truth=_ground_truth([("1\n", "1\n")]),
        ),
        _Problem(
            problem_id="lcb:00000011:slow",
            task="lcb",
            prompt="slow echo",
            messages=[{"role": "user", "content": "slow echo"}],
            generation={"max_tokens": 100},
            ground_truth=_ground_truth([(f"{i}\n", f"{i}\n") for i in range(12)]),
        ),
    ]
    worker = AccuracyWorker()
    worker._benchmark = "lcb-codegeneration"
    worker._problems = problems
    worker._by_id = {problem.problem_id: problem for problem in problems}
    worker._grader = CodeExecutionGrader(run=SimpleNamespace())
    worker._uses_lcb_batch_grader = True
    try:
        result = await worker.grade_batch(
            [
                {
                    "problem_id": "lcb:00000010:fast",
                    "response": "```python\nprint(input())\n```",
                },
                {
                    "problem_id": "lcb:00000011:slow",
                    "response": (
                        "```python\nimport time\ntime.sleep(4)\nprint(input())\n```"
                    ),
                },
            ]
        )
    finally:
        await worker.close()

    items = {item["problem_id"]: item for item in result["items"]}
    assert items["lcb:00000010:fast"]["correct"] is True, items
    assert items["lcb:00000010:fast"]["confidence"] == 1.0, items
    assert items["lcb:00000011:slow"]["correct"] is True, items
    assert items["lcb:00000011:slow"]["confidence"] == 1.0, items


@pytest.mark.skipif(
    not hasattr(os, "killpg"), reason="process groups unavailable on this platform"
)
@pytest.mark.asyncio
async def test_timeout_fault_reaps_group_and_replacement_recovers() -> None:
    """A hanging generated program trips the client timeout; the fault path must
    group-kill the worker AND its forked sandbox descendants (no leaked
    processes), and the lazily respawned replacement worker must grade a
    known-correct program 1.0."""
    worker = CodegenGradingWorker(worker_cmd=worker_command())
    sample, correct = _sample_and_solution()
    try:
        metrics = await worker.grade_codegen(sample, correct, timeout=240)
        assert float(metrics["pass@1"]) == 1.0
        assert worker._proc is not None
        victim_pgid = worker._proc.pid  # start_new_session: pgid == pid

        with pytest.raises(CodegenWorkerError):
            await worker.grade_codegen(sample, [["while True: pass"]], timeout=5)

        reaped = False
        for _ in range(100):  # up to ~5s for the group-kill to reap descendants
            try:
                os.killpg(victim_pgid, 0)
            except (ProcessLookupError, PermissionError):
                reaped = True
                break
            await asyncio.sleep(0.05)
        assert reaped, (
            f"worker process group {victim_pgid} survived the timeout kill; "
            "sandbox descendants may have leaked"
        )

        metrics = await worker.grade_codegen(sample, correct, timeout=240)
        assert float(metrics["pass@1"]) == 1.0
    finally:
        await worker.aclose()
