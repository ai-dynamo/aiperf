# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Cold-start finite child ownership survives dispatch and return races."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from pytest import param

from aiperf.common.enums import ConversationBranchMode, CreditPhase
from aiperf.common.models import ConversationBranchInfo, TurnMetadata
from aiperf.timing.branch_orchestrator import BranchOrchestrator
from tests.unit.timing._shared_helpers import _mk_conv, _mk_source


@pytest.mark.asyncio
async def test_equal_timestamp_child_is_spawned_once_across_transport_and_return() -> (
    None
):
    branch = ConversationBranchInfo(
        branch_id="root:child",
        child_conversation_ids=["child"],
        mode=ConversationBranchMode.SPAWN,
        start_timestamp_ms=0.0,
    )
    root = _mk_conv(
        "root",
        [
            TurnMetadata(
                timestamp_ms=0.0, api_time_ms=100.0, branch_ids=[branch.branch_id]
            )
        ],
        [branch],
    )
    root.replay_scope_id = "root"
    child = _mk_conv("child", [TurnMetadata(timestamp_ms=0.0)], [])
    source = _mk_source([root, child])
    child_session = MagicMock(
        x_correlation_id="child-correlation",
        metadata=child,
        effective_root_correlation_id="root-correlation",
    )
    source.start_branch_child.return_value = child_session
    issuer = MagicMock()
    issuer.dispatch_first_turn = AsyncMock(return_value=True)
    issuer.replay_gate.fail_finite = MagicMock()
    orchestrator = BranchOrchestrator(conversation_source=source, credit_issuer=issuer)
    credit = MagicMock(
        finite_replay=True,
        no_request=False,
        phase=CreditPhase.PROFILING,
        conversation_id="root",
        x_correlation_id="root-correlation",
        effective_root_correlation_id="root-correlation",
        turn_index=0,
        agent_depth=0,
        num_turns=1,
    )

    await orchestrator.on_transport_dispatched(credit)
    await orchestrator.intercept(credit)
    await asyncio.gather(*tuple(orchestrator._finite_dispatch_tasks))

    assert source.start_branch_child.call_count == 1
    assert issuer.dispatch_first_turn.await_count == 1
    assert orchestrator.stats.children_spawned == 1
    issuer.replay_gate.fail_finite.assert_not_called()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "transport_first",
    [
        param(True, id="transport-first"),
        param(False, id="return-first"),
    ],
)  # fmt: skip
async def test_subagent_overlap_child_is_spawned_once_in_either_order(
    transport_first: bool,
) -> None:
    """Overlap markers are keyed by (root, parent, branch). A sub-agent parent is
    not the root, so writing or reading the root in the parent slot misses the
    marker and spawns the child twice."""
    branch = ConversationBranchInfo(
        branch_id="sub:grandchild",
        child_conversation_ids=["grandchild"],
        mode=ConversationBranchMode.SPAWN,
        start_timestamp_ms=0.0,
    )
    sub = _mk_conv(
        "sub",
        [
            TurnMetadata(
                timestamp_ms=0.0, api_time_ms=100.0, branch_ids=[branch.branch_id]
            )
        ],
        [branch],
    )
    sub.replay_scope_id = "root"
    grandchild = _mk_conv("grandchild", [TurnMetadata(timestamp_ms=0.0)], [])
    source = _mk_source([sub, grandchild])
    source.start_branch_child.return_value = MagicMock(
        x_correlation_id="grandchild-correlation",
        metadata=grandchild,
        effective_root_correlation_id="root-correlation",
    )
    issuer = MagicMock()
    issuer.dispatch_first_turn = AsyncMock(return_value=True)
    issuer.replay_gate.fail_finite = MagicMock()
    orchestrator = BranchOrchestrator(conversation_source=source, credit_issuer=issuer)
    credit = MagicMock(
        finite_replay=True,
        no_request=False,
        phase=CreditPhase.PROFILING,
        conversation_id="sub",
        x_correlation_id="sub-correlation",
        effective_root_correlation_id="root-correlation",
        turn_index=0,
        agent_depth=1,
        num_turns=1,
    )

    if transport_first:
        await orchestrator.on_transport_dispatched(credit)
        await orchestrator.intercept(credit)
    else:
        await orchestrator.intercept(credit)
        await orchestrator.on_transport_dispatched(credit)
    await asyncio.gather(*tuple(orchestrator._finite_dispatch_tasks))

    assert source.start_branch_child.call_count == 1
    assert issuer.dispatch_first_turn.await_count == 1
    issuer.replay_gate.fail_finite.assert_not_called()
