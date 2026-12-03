# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The agentperf loader: AgentPerf trajectories, one request per row."""

from pathlib import Path
from typing import Any

import orjson
import pytest
from pytest import param

from aiperf.common.enums import ConversationContextMode
from aiperf.common.exceptions import DatasetLoaderError
from aiperf.config import BenchmarkConfig, BenchmarkRun
from aiperf.dataset.loader.agentperf import AgentPerfTrajectoryLoader
from aiperf.plugin.enums import PluginType
from aiperf.workers.tool_executor import RecordedDelayExecutor
from tests.harness import mock_plugin

SYSTEM = {"role": "system", "content": "Working directory: /home/user/r"}


@pytest.fixture(autouse=True)
def _dynamo_sandbox_executor():
    """The dynamo_sandbox tool executor comes from the dynamo-sandbox
    package; a stand-in registers the name here."""
    with mock_plugin(PluginType.TOOL_EXECUTOR, "dynamo_sandbox", RecordedDelayExecutor):
        yield


def _call(
    call_id: str, name: str = "bash", arguments: str = '{"command": "ls"}'
) -> dict:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": arguments},
    }


def _session(conversation_id: str, delays: list[int]) -> list[dict[str, Any]]:
    """Rows of one recorded session: each later row adds an assistant tool call and its result."""
    messages: list[dict[str, Any]] = [SYSTEM, {"role": "user", "content": "fix it"}]
    rows = []
    for index, delay in enumerate(delays):
        if index:
            call_id = f"{conversation_id}-{index}"
            messages = messages + [
                {"role": "assistant", "content": "", "tool_calls": [_call(call_id)]},
                {"role": "tool", "tool_call_id": call_id, "content": "out"},
            ]
        rows.append(
            {
                "conversation_id": conversation_id,
                "conversation_idx": index,
                "messages": messages,
                "tools": [{"type": "function", "function": {"name": "bash"}}],
                "tool_call_delay_ms": delay,
            }
        )
    return rows


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_bytes(b"".join(orjson.dumps(row) + b"\n" for row in rows))
    return path


def _run(path: Path, live_tools: dict[str, Any] | None = None) -> BenchmarkRun:
    dataset: dict[str, Any] = {
        "name": "default",
        "type": "file",
        "path": str(path),
        "format": "agentperf",
    }
    if live_tools is not None:
        dataset["live_tools"] = live_tools
    cfg = BenchmarkConfig.model_validate(
        {
            "models": ["test-model"],
            "endpoint": {
                "urls": ["http://localhost:8000/v1/chat/completions"],
                "wait_for_model_timeout": 0,
            },
            "datasets": [dataset],
            "phases": [
                {
                    "name": "profiling",
                    "type": "concurrency",
                    "requests": 10,
                    "concurrency": 1,
                }
            ],
            "runtime": {"ui": "simple"},
        }
    )
    return BenchmarkRun(
        benchmark_id="test-run", cfg=cfg, artifact_dir=cfg.artifacts.dir
    )


def _load(path: Path, live_tools: dict[str, Any] | None = None):
    loader = AgentPerfTrajectoryLoader(filename=path, run=_run(path, live_tools))
    return loader.convert_to_conversations(loader.load_dataset())


def test_load_dataset_groups_rows_into_ordered_sessions(tmp_path: Path) -> None:
    rows = _session("a", [0, 700, 900]) + _session("b", [0, 300])
    path = _write(tmp_path / "v2.jsonl", list(reversed(rows)))

    conversations = {c.session_id: c for c in _load(path)}

    assert sorted(conversations) == ["a", "b"]
    a = conversations["a"]
    assert [t.source_outer_idx for t in a.turns] == [0, 1, 2]
    assert [len(t.raw_messages or []) for t in a.turns] == [2, 4, 6]
    assert a.turns[2].raw_tools == rows[0]["tools"]
    assert a.context_mode == ConversationContextMode.MESSAGE_ARRAY_WITH_RESPONSES
    assert {t.source_trace_id for t in a.turns} == {"a"}


def test_convert_waits_recorded_delays_by_default(tmp_path: Path) -> None:
    path = _write(tmp_path / "v2.jsonl", _session("a", [0, 700, 900]))

    (conversation,) = _load(path)

    assert [t.delay for t in conversation.turns] == [0, 700, 900]
    assert [t.recorded_delay_ms for t in conversation.turns] == [0, 700, 900]


def test_convert_clears_delays_in_live_tool_mode(tmp_path: Path) -> None:
    path = _write(tmp_path / "v2.jsonl", _session("a", [0, 700, 900]))

    (conversation,) = _load(path, {"driver": "noop", "image": "dir:/stage/{repo}"})

    assert [t.delay for t in conversation.turns] == [None, None, None]
    assert [t.recorded_delay_ms for t in conversation.turns] == [0, 700, 900]


@pytest.mark.parametrize(
    "change, message",
    [
        param({"conversation_id": 7}, "conversation_id", id="conversation-id-not-string"),
        param({"conversation_idx": -1}, "conversation_idx", id="negative-index"),
        param({"messages": []}, "messages", id="no-messages"),
        param({"tool_call_delay_ms": -5}, "tool_call_delay_ms", id="negative-delay"),
        param({"system_prompt": "x"}, "system_prompt", id="separate-system-prompt"),
    ],
)  # fmt: skip
def test_load_dataset_bad_row_raises(
    tmp_path: Path, change: dict, message: str
) -> None:
    rows = _session("a", [0, 700])
    rows[1].update(change)
    path = _write(tmp_path / "v2.jsonl", rows)

    with pytest.raises(DatasetLoaderError, match=message):
        AgentPerfTrajectoryLoader(filename=path, run=_run(path)).load_dataset()


def test_load_dataset_duplicate_index_raises(tmp_path: Path) -> None:
    rows = _session("a", [0, 700])
    rows[1]["conversation_idx"] = 0
    path = _write(tmp_path / "v2.jsonl", rows)

    with pytest.raises(DatasetLoaderError, match="duplicate conversation_idx"):
        AgentPerfTrajectoryLoader(filename=path, run=_run(path)).load_dataset()


def test_can_load_never_claims_rows() -> None:
    assert not AgentPerfTrajectoryLoader.can_load(data=_session("a", [0])[0])


def test_convert_asks_for_the_recorded_response_length(tmp_path: Path) -> None:
    # Each recorded response is one tool call with arguments '{"command": "ls"}'.
    path = _write(tmp_path / "v2.jsonl", _session("a", [0, 700, 900]))

    (conversation,) = _load(path)

    assert [t.max_tokens for t in conversation.turns] == [4, 4, None]


def test_recorded_response_length_counts_content_and_reasoning(tmp_path: Path) -> None:
    first = [SYSTEM, {"role": "user", "content": "fix it"}]
    reply = {"role": "assistant", "content": "x" * 400, "reasoning_content": "y" * 400}
    rows = [
        {"conversation_id": "a", "conversation_idx": 0, "messages": first},
        {
            "conversation_id": "a",
            "conversation_idx": 1,
            "messages": [*first, reply, {"role": "user", "content": "go on"}],
        },
    ]
    path = _write(tmp_path / "v2.jsonl", rows)

    (conversation,) = _load(path)

    assert [t.max_tokens for t in conversation.turns] == [200, None]
