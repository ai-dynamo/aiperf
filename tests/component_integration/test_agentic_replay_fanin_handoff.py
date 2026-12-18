# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Agentic replay fan-in join across the accelerated-warmup handoff (#1843).

The weka trace has a parent that fans two subagents into one join turn:

    P0 t=0      plain turn (t* lands after it)
    P1 t=1000   spawns A   (A: 1001 -> 1005)
    P2 t=1003   spawns B   (B: 1004 -> 1006)
    P3 t=1007   SPAWN_JOIN on A and B  (A ends after P2 starts, so the loader
                                        joins A at P3, not P2)

With one lane, ``--warmup-requests-per-lane`` decides the handoff shape:

    1: P1 sent, A carried into profiling as a live child
    2: P1 and A sent, A done, P2 held -> P2 spawns B and builds the P3 join in
       profiling (the #1843 stall)
    3: P1, A, P2 sent, B carried as a live child
    4: P1, A, P2, B all done, P3 held as the next turn

Every root that resumes from the handoff must send P3, and the phase must end
without waiting out the grace period or leaking join state.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

import pytest
from pytest import param

from tests.component_integration.conftest import (
    ComponentIntegrationTestDefaults as defaults,
)
from tests.harness.utils import AIPerfCLI

pytestmark = pytest.mark.component_integration

_TRACE_IDS = [f"trace_fanin_{i}" for i in range(3)]
_OPUS = "claude-opus-4-5-20251101"
_HAIKU = "claude-haiku-4-5-20251001"
_BLOCK = 16
_JOIN_TURN = 3


def _parent(t: float, blocks: int, stop: str = "tool_use") -> dict:
    return {
        "t": t,
        "type": "n",
        "model": _OPUS,
        "in": blocks * _BLOCK + 8,
        "out": 8,
        "hash_ids": list(range(1, blocks + 1)),
        "input_types": ["text"],
        "output_types": ["text"],
        "stop": stop,
        "api_time": 0.5,
        "think_time": 0.0,
    }


def _subagent(agent_id: str, t: float, duration_s: float, first_hash: int) -> dict:
    return {
        "t": t,
        "type": "subagent",
        "agent_id": agent_id,
        "subagent_type": "Explore",
        "duration_ms": int(duration_s * 1000),
        "total_tokens": 40,
        "tool_use_count": 0,
        "status": "completed",
        "requests": [
            {
                "t": t,
                "type": "n",
                "model": _HAIKU,
                "in": 2 * _BLOCK - 8,
                "out": 8,
                "hash_ids": [first_hash, first_hash + 1],
                "input_types": ["text"],
                "output_types": ["text"],
                "stop": "end_turn",
                "api_time": 0.5,
                "think_time": 0.0,
            }
        ],
        "models": [_HAIKU],
        "tool_tokens": 0,
        "system_tokens": 0,
    }


def _write_fanin_traces(target: Path) -> Path:
    target.mkdir(parents=True, exist_ok=True)
    for trace_id in _TRACE_IDS:
        trace = {
            "id": trace_id,
            "models": [_OPUS, _HAIKU],
            "block_size": _BLOCK,
            "hash_id_scope": "local",
            "requests": [
                _parent(0.0, 1),
                _parent(1000.0, 2),
                _subagent("agent_A", 1001.0, 4.0, 101),
                _parent(1003.0, 3),
                _subagent("agent_B", 1004.0, 2.0, 201),
                _parent(1007.0, 4, stop="end_turn"),
            ],
        }
        (target / f"{trace_id}.json").write_text(json.dumps(trace))
    return target


@pytest.mark.parametrize(
    "warmup_requests",
    [
        param(1, id="A-live-at-handoff"),
        param(2, id="A-done-in-warmup-P2-held"),
        param(3, id="B-live-at-handoff"),
        param(4, id="A-and-B-done-in-warmup"),
    ],
)  # fmt: skip
def test_fanin_join_after_warmup_handoff_sends_join_turn_without_grace_timeout(
    cli: AIPerfCLI, tmp_path: Path, warmup_requests: int
) -> None:
    weka_dir = _write_fanin_traces(tmp_path / "weka_fanin")
    result = cli.run_sync(
        f"""
        aiperf profile
            --model {_HAIKU}
            --model {_OPUS}
            --endpoint-type chat
            --streaming
            --custom-dataset-type weka_trace
            --input-file {weka_dir}
            --no-fixed-schedule
            --benchmark-duration 10
            --benchmark-grace-period 10
            --concurrency 1
            --random-seed 42
            --trajectory-start-min-ratio 0.1
            --trajectory-start-max-ratio 0.5
            --warmup-requests-per-lane {warmup_requests}
            --tokenizer {defaults.tokenizer}
            --extra-inputs ignore_eos:true
            --workers-max {defaults.workers_max}
            --ui {defaults.ui}
            --scenario inferencex-agentx-mvp
            --unsafe-override
        """,
        timeout=defaults.timeout,
    )

    turns_by_root: dict[str, list[int]] = defaultdict(list)
    for record in result.jsonl or []:
        meta = record.metadata
        if (
            str(meta.benchmark_phase) == "profiling"
            and meta.conversation_id in _TRACE_IDS
            and meta.x_correlation_id is not None
            and meta.turn_index is not None
        ):
            turns_by_root[meta.x_correlation_id].append(meta.turn_index)
    resumed = {
        corr: sorted(turns) for corr, turns in turns_by_root.items() if min(turns) > 0
    }

    assert resumed, "no profiled root resumed from the warmup handoff"
    stuck = {corr: turns for corr, turns in resumed.items() if _JOIN_TURN not in turns}
    assert not stuck, f"handed-off root(s) never sent the join turn: {stuck}"
    log = result.log or ""
    assert "grace_period_timeout=True" not in log
    assert "leaked state at cleanup" not in log
