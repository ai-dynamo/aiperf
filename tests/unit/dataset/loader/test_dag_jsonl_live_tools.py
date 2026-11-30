# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dag_jsonl in live-tool mode: tool phases stand in for the recorded delays."""

import os
from pathlib import Path
from typing import Any

import orjson
import pytest

from aiperf.config import BenchmarkConfig, BenchmarkRun
from aiperf.dataset.loader.dag_jsonl import DagJsonlLoader
from aiperf.plugin.enums import PluginType
from aiperf.workers.tool_executor import RecordedDelayExecutor
from tests.harness import mock_plugin

TOOL_CALL = {
    "id": "c1",
    "type": "function",
    "function": {"name": "bash", "arguments": '{"command": "ls"}'},
}
ROW = {
    "session_id": "root",
    "context_mode": "deltas_with_responses",
    "turns": [
        {"messages": [{"role": "user", "content": "go"}]},
        {
            "messages": [
                {"role": "assistant", "content": "x" * 40, "tool_calls": [TOOL_CALL]},
                {"role": "tool", "tool_call_id": "c1", "content": "a b"},
            ],
            "delay": 250,
        },
    ],
}


@pytest.fixture(autouse=True)
def _dynamo_sandbox_executor():
    """The dynamo_sandbox tool executor comes from the dynamo-sandbox
    package; a stand-in registers the name here."""
    with mock_plugin(PluginType.TOOL_EXECUTOR, "dynamo_sandbox", RecordedDelayExecutor):
        yield


def _load(tmp_path: Path, live_tools: dict[str, Any] | None) -> list:
    path = tmp_path / "set.dag.jsonl"
    path.write_bytes(orjson.dumps(ROW) + b"\n")
    return _load_path(path, live_tools)


def _load_path(path: Path, live_tools: dict[str, Any] | None) -> list:
    dataset: dict[str, Any] = {
        "name": "default",
        "type": "file",
        "path": str(path),
        "format": "dag_jsonl",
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
                    "requests": 2,
                    "concurrency": 1,
                }
            ],
            "runtime": {"ui": "simple"},
        }
    )
    run = BenchmarkRun(benchmark_id="t", cfg=cfg, artifact_dir=cfg.artifacts.dir)
    loader = DagJsonlLoader(filename=path, run=run)
    return loader.convert_to_conversations(loader.load_dataset())


def test_dag_turns_wait_their_recorded_delays_by_default(tmp_path: Path) -> None:
    (conversation,) = _load(tmp_path, None)
    assert [t.delay for t in conversation.turns] == [0, 250]
    assert [t.max_tokens for t in conversation.turns] == [None, None]


def test_dag_turns_run_their_tool_calls_in_live_tool_mode(tmp_path: Path) -> None:
    (conversation,) = _load(tmp_path, {"driver": "noop", "image": "img"})
    first, second = conversation.turns
    assert (first.delay, second.delay) == (None, None)
    assert second.recorded_delay_ms == 250
    # Turn 0 asks for its recorded response: 40 characters of content plus the
    # call's arguments, at four characters a token.
    assert first.max_tokens == round((40 + len('{"command": "ls"}')) / 4)
    assert second.max_tokens is None


def test_dag_turns_keep_their_timeline_timestamps(tmp_path: Path) -> None:
    row = {
        **ROW,
        "turns": [
            {**ROW["turns"][0], "timestamp": 0.0},
            {**ROW["turns"][1], "timestamp": 1500.5},
        ],
    }
    path = tmp_path / "timed.dag.jsonl"
    path.write_bytes(orjson.dumps(row) + b"\n")
    (conversation,) = DagJsonlLoader(path).load()
    assert [t.timestamp for t in conversation.turns] == [0.0, 1500.5]


def test_dag_turns_reject_a_negative_timestamp(tmp_path: Path) -> None:
    row = {**ROW, "turns": [{**ROW["turns"][0], "timestamp": -1.0}]}
    path = tmp_path / "bad.dag.jsonl"
    path.write_bytes(orjson.dumps(row) + b"\n")
    with pytest.raises(Exception, match="timestamp"):
        DagJsonlLoader(path).load()


AGENTPERF_V2 = os.environ.get("AIPERF_AGENTPERF_V2_DAG_DIR")


@pytest.mark.skipif(
    not AGENTPERF_V2,
    reason="set AIPERF_AGENTPERF_V2_DAG_DIR to a copy of the AgentPerf v2 dataset (gated)",
)
@pytest.mark.parametrize("model", ["deepseek-v4.1-flash", "glm-5.3-flash", "kimi-k3"])
def test_the_published_agentperf_v2_dag_files_load(model: str) -> None:
    """Every published file loads with this loader, with and without live
    tools, as its manifest counts it."""
    root = Path(AGENTPERF_V2)
    path = root / model / "public.dag.jsonl"
    expected = orjson.loads((root / "manifest.json").read_bytes())["files"][
        f"{model}/public.dag.jsonl"
    ]
    conversations = DagJsonlLoader(path).load()
    trees = {c.session_id.partition("::")[0] for c in conversations}
    assert len(trees) == expected["trajectories"]
    assert sum(len(c.turns) for c in conversations) == expected["requests"]
    assert all(t.timestamp is not None for c in conversations for t in c.turns)
    live = _load_path(path, {"driver": "noop", "image": "img"})
    assert sum(t.delay is None for c in live for t in c.turns) == expected["requests"]
