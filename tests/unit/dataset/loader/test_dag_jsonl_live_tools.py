# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""dag_jsonl in live-tool mode: tool phases stand in for the recorded delays."""

from pathlib import Path
from typing import Any

import orjson

from aiperf.config import BenchmarkConfig, BenchmarkRun
from aiperf.dataset.loader.dag_jsonl import DagJsonlLoader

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


def _load(tmp_path: Path, live_tools: dict[str, Any] | None) -> list:
    path = tmp_path / "set.dag.jsonl"
    path.write_bytes(orjson.dumps(ROW) + b"\n")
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
