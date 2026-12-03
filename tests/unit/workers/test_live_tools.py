# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Live-tool mode in the worker, with a fake sandbox executor."""

import asyncio
from dataclasses import dataclass, field
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest

from aiperf.common.enums import ConversationContextMode, CreditPhase
from aiperf.common.models import Conversation, RequestRecord, Turn
from aiperf.config.dataset.live_tools import LiveToolsConfig
from aiperf.credit.structs import Credit, CreditContext
from aiperf.workers.live_tools import (
    LiveToolRunner,
    carried_tool_calls,
    image_for,
    workdir_of,
)
from aiperf.workers.session_manager import UserSession
from aiperf.workers.worker import Worker

SYSTEM = {"role": "system", "content": "<env>\n  Working directory: /home/user/r\n"}
CONFIG = LiveToolsConfig(driver="fake", image="dir:/stage/{repo}")


@dataclass
class FakeTurn:
    records: list[dict[str, Any]]
    start_wait_s: float = 0.0
    suspend_wait_s: float = 0.25
    lost: bool = False


@dataclass
class FakeSession:
    session_id: str
    image: str
    workdir: str
    recorded_outputs: list[str] = field(default_factory=list)
    turns: list[tuple[int, list[dict[str, Any]]]] = field(default_factory=list)
    started: bool = False
    closed: bool = False
    fail_start: bool = False
    lose: bool = False

    async def start(self) -> str:
        if self.fail_start:
            raise RuntimeError("no runtime")
        self.started = True
        return "sandbox"

    async def run_turn(self, turn: int, calls: list[dict[str, Any]]) -> FakeTurn:
        self.turns.append((turn, calls))
        return FakeTurn(
            records=[
                {"tool": c["name"], "status": "exited", "exit_code": 0, "total_s": 0.5}
                | (
                    {
                        "queue_s": 0.01,
                        "resume_s": 0.3,
                        "run_s": 0.19,
                        "guest_run_s": 0.18,
                    }
                    if c["name"] == "bash"
                    else {}
                )
                for c in calls
            ],
            lost=self.lose,
        )

    async def close(self) -> None:
        self.closed = True


@dataclass
class FakeExecutor:
    sessions: list[FakeSession] = field(default_factory=list)
    fail_start: bool = False
    lose: bool = False
    started: bool = False
    closed: bool = False

    async def start(self) -> None:
        self.started = True

    def session(
        self, session_id: str, image: str, workdir: str, recorded_outputs: Any
    ) -> FakeSession:
        session = FakeSession(
            session_id,
            image,
            workdir,
            list(recorded_outputs),
            fail_start=self.fail_start,
            lose=self.lose,
        )
        self.sessions.append(session)
        return session

    async def close(self) -> None:
        self.closed = True


def _call(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _messages(*calls: dict[str, Any], results: bool = True) -> list[dict[str, Any]]:
    messages = [SYSTEM, {"role": "user", "content": "go"}]
    messages.append({"role": "assistant", "content": "", "tool_calls": list(calls)})
    if results:
        messages += [
            {"role": "tool", "tool_call_id": c["id"], "content": "12345"} for c in calls
        ]
    return messages


def _conversation(system: dict[str, Any] = SYSTEM) -> Conversation:
    first = Turn(
        raw_messages=[system, {"role": "user", "content": "go"}], recorded_delay_ms=0
    )
    second = Turn(
        raw_messages=_messages(
            _call("a", "bash", '{"command": "ls"}'), _call("b", "read", "{bad json")
        ),
        recorded_delay_ms=700,
    )
    return Conversation(
        session_id="conv",
        turns=[first, second],
        context_mode=ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES,
    )


def test_carried_tool_calls_are_those_whose_results_end_the_request() -> None:
    calls = carried_tool_calls(
        _messages(
            _call("a", "bash", '{"command": "ls"}'), _call("b", "read", "{bad json")
        )
    )

    assert calls == [
        {"id": "a", "name": "bash", "args": {"command": "ls"}, "recorded_bytes": 5},
        {
            "id": "b",
            "name": "read",
            "args": {"_unparsed": "{bad json"},
            "recorded_bytes": 5,
        },
    ]


def test_carried_tool_calls_empty_when_the_request_ends_with_user_text() -> None:
    messages = _messages(_call("a", "bash", "{}")) + [
        {"role": "user", "content": "more"}
    ]

    assert carried_tool_calls(messages) == []
    assert carried_tool_calls([SYSTEM, {"role": "user", "content": "go"}]) == []


def test_image_for_names_the_repository_of_the_working_directory() -> None:
    assert workdir_of([SYSTEM]) == "/home/user/r"
    assert image_for("dir:/stage/{repo}", "/home/user/r", "c") == "dir:/stage/r"
    assert image_for("dir:/stage/{repo}", "/testbed", "c") is None
    assert image_for("img:{id}", "/testbed", "c") == "img:c"


def test_image_for_takes_the_repository_from_the_map_when_the_workdir_names_none() -> (
    None
):
    repos = {"c": "swebench/psf__requests-1376"}
    assert (
        image_for("dir:/stage/{repo}", "/testbed", "c", repos)
        == "dir:/stage/swebench/psf__requests-1376"
    )
    assert image_for("dir:/stage/{repo}", "/home/user/r", "c", repos) == "dir:/stage/r"
    assert image_for("dir:/stage/{repo}", "/testbed", "other", repos) is None


async def test_run_before_runs_the_calls_and_reports_them_on_the_next_record() -> None:
    executor = FakeExecutor()
    runner = LiveToolRunner(CONFIG, executor)
    conversation = _conversation()

    runner.begin("x1", conversation)
    assert runner.take("x1") is None
    await runner.run_before("x1", conversation.turns[1], 1)
    record = runner.take("x1")

    (session,) = executor.sessions
    assert (session.image, session.workdir, session.started) == (
        "dir:/stage/r",
        "/home/user/r",
        True,
    )
    assert [(turn, [c["name"] for c in calls]) for turn, calls in session.turns] == [
        (1, ["bash", "read"])
    ]
    assert record is not None and record.error is None
    assert record.recorded_delay_ms == 700
    assert record.suspend_wait_ns == 250_000_000
    assert [(c.tool, c.exit_code, c.duration_ns) for c in record.calls] == [
        ("bash", 0, 500_000_000),
        ("read", 0, 500_000_000),
    ]
    # A command's time splits into its wait, the resume before it and its run;
    # file calls carry only the total.
    bash, read = record.calls
    assert (bash.queue_ns, bash.resume_ns, bash.run_ns, bash.guest_run_ns) == (
        10_000_000,
        300_000_000,
        190_000_000,
        180_000_000,
    )
    assert (read.queue_ns, read.resume_ns, read.run_ns) == (None, None, None)
    assert record.create_ns is not None and record.create_ns >= 0
    assert runner.take("x1") is None
    # The create time is reported on the session's first tool phase only.
    await runner.run_before("x1", conversation.turns[1], 2)
    later = runner.take("x1")
    assert later is not None and later.create_ns is None


async def test_a_session_without_an_image_waits_its_recorded_delay(monkeypatch) -> None:
    sleep = AsyncMock()
    monkeypatch.setattr("aiperf.workers.live_tools.asyncio.sleep", sleep)
    executor = FakeExecutor()
    runner = LiveToolRunner(CONFIG, executor)
    conversation = _conversation(
        system={"role": "system", "content": "Working directory: /testbed"}
    )

    runner.begin("x1", conversation)
    await runner.run_before("x1", conversation.turns[1], 1)

    record = runner.take("x1")
    assert executor.sessions == []
    assert record is not None and "no image" in (record.error or "")
    sleep.assert_awaited_once_with(0.7)


async def test_a_sandbox_that_fails_to_start_falls_back_to_the_recorded_delay(
    monkeypatch,
) -> None:
    monkeypatch.setattr("aiperf.workers.live_tools.asyncio.sleep", AsyncMock())
    runner = LiveToolRunner(CONFIG, FakeExecutor(fail_start=True))
    conversation = _conversation()

    runner.begin("x1", conversation)
    await runner.run_before("x1", conversation.turns[1], 1)

    record = runner.take("x1")
    assert record is not None and "sandbox not created" in (record.error or "")
    assert record.calls == []


async def test_a_lost_sandbox_is_not_used_again(monkeypatch) -> None:
    monkeypatch.setattr("aiperf.workers.live_tools.asyncio.sleep", AsyncMock())
    executor = FakeExecutor(lose=True)
    runner = LiveToolRunner(CONFIG, executor)
    conversation = _conversation()

    runner.begin("x1", conversation)
    await runner.run_before("x1", conversation.turns[1], 1)
    assert runner.take("x1").error == "sandbox lost"
    await runner.run_before("x1", conversation.turns[1], 1)

    assert len(executor.sessions[0].turns) == 1
    assert runner.take("x1").error == "sandbox lost"


async def test_subagents_share_their_agents_sandbox() -> None:
    executor = FakeExecutor()
    runner = LiveToolRunner(CONFIG, executor)
    conversation = _conversation()
    runner.begin("root", conversation)
    runner.begin("sub", conversation, "root")
    await runner.run_before("sub", conversation.turns[1], 1)
    await runner.run_before("root", conversation.turns[1], 1)

    (session,) = executor.sessions
    assert session.recorded_outputs == ["12345", "12345"]
    assert [turn for turn, _ in session.turns] == [1, 1]
    # Each session's tool phase goes on its own next record.
    assert runner.take("sub") is not None and runner.take("root") is not None
    # The sandbox lasts until the last session of the tree ends, in either order.
    runner.end("root")
    await asyncio.sleep(0)
    assert not session.closed
    runner.end("sub")
    await runner.close()
    assert session.closed


async def test_a_subagent_without_its_agent_here_waits_its_recorded_delay(
    monkeypatch,
) -> None:
    sleep = AsyncMock()
    monkeypatch.setattr("aiperf.workers.live_tools.asyncio.sleep", sleep)
    executor = FakeExecutor()
    runner = LiveToolRunner(CONFIG, executor)
    conversation = _conversation()
    runner.begin("sub", conversation, "root-elsewhere")
    await runner.run_before("sub", conversation.turns[1], 1)

    record = runner.take("sub")
    assert executor.sessions == []
    assert record is not None and "not on this worker" in (record.error or "")
    sleep.assert_awaited_once_with(0.7)


async def test_end_and_close_destroy_every_sandbox() -> None:
    executor = FakeExecutor()
    runner = LiveToolRunner(CONFIG, executor)
    runner.begin("x1", _conversation())
    runner.begin("x2", _conversation())

    runner.end("x1")
    await runner.close()

    assert [s.closed for s in executor.sessions] == [True, True]
    assert executor.closed


@pytest.fixture
async def live_worker(benchmark_run, fake_tokenizer, skip_service_registration):
    worker = Worker(run=benchmark_run, service_id="mock-service-id")
    await worker.initialize()
    await worker.start()
    worker._live_tools = LiveToolRunner(CONFIG, FakeExecutor())
    yield worker
    await worker.stop()


def _credit_context(turn_index: int, num_turns: int) -> CreditContext:
    return CreditContext(
        credit=Credit(
            id=turn_index + 1,
            phase=CreditPhase.PROFILING,
            phase_index=2,
            conversation_id="conv",
            x_correlation_id="x1",
            turn_index=turn_index,
            num_turns=num_turns,
            issued_at_ns=1_000_000,
        ),
        drop_perf_ns=2_000_000,
    )


async def test_worker_runs_the_next_turns_calls_and_stamps_the_next_record(
    live_worker: Worker, monkeypatch
) -> None:
    conversation = _conversation()
    session = UserSession(
        x_correlation_id="x1",
        num_turns=2,
        conversation=conversation,
        turn_list=[],
        context_mode=ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES,
    )
    monkeypatch.setattr(live_worker.session_manager, "get", Mock(return_value=session))
    monkeypatch.setattr(live_worker, "_create_request_info", Mock())
    monkeypatch.setattr(live_worker, "_finalize_session_response", Mock())
    execute = AsyncMock(
        return_value=RequestRecord(timestamp_ns=1, start_perf_ns=1, end_perf_ns=2)
    )
    monkeypatch.setattr(live_worker, "_execute_request", execute)

    await live_worker._process_credit_with_session(
        _credit_context(0, 2), "r0", "x1", None
    )
    await live_worker._process_credit_with_session(
        _credit_context(1, 2), "r1", "x1", None
    )

    first, second = (call.args[3] for call in execute.await_args_list)
    assert first is None
    assert second is not None and second.recorded_delay_ms == 700
    assert [c.tool for c in second.calls] == ["bash", "read"]
    (sandbox,) = live_worker._live_tools.executor.sessions
    assert [turn for turn, _ in sandbox.turns] == [1]


async def test_worker_terminal_eviction_destroys_the_sessions_sandbox(
    live_worker: Worker,
) -> None:
    live_worker._live_tools.begin("x1", _conversation())
    credit = _credit_context(1, 2).credit

    live_worker._release_and_evict_for_terminal(credit, "x1")
    await live_worker._live_tools.close()

    (sandbox,) = live_worker._live_tools.executor.sessions
    assert sandbox.closed
