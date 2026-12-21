# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Recorded dispatch offsets for SPAWN children in :class:`BranchOrchestrator`."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from aiperf.common.enums import ConversationBranchMode, CreditPhase, PrerequisiteKind
from aiperf.common.environment import Environment
from aiperf.common.loop_scheduler import LoopScheduler
from aiperf.common.models import (
    ConversationBranchInfo,
    ConversationMetadata,
    DatasetMetadata,
    TurnMetadata,
    TurnPrerequisite,
)
from aiperf.credit.dispatch import ChildDispatchResult
from aiperf.credit.structs import Credit
from aiperf.plugin.enums import DatasetSamplingStrategy, TimingMode
from aiperf.timing.branch_orchestrator import BranchOrchestrator
from aiperf.timing.config import CreditPhaseConfig
from aiperf.timing.strategies.fixed_schedule import FixedScheduleStrategy
from aiperf.timing.strategies.user_centric_rate import UserCentricStrategy
from tests.harness.time_traveler import TimeTraveler


async def _tick(n: int = 3) -> None:
    """Yield to the event loop so spawned dispatch tasks can progress."""
    for _ in range(n):
        await asyncio.sleep(0)


class _SleepGate:
    """Deterministic stand-in for BranchOrchestrator._sleep_offset_ms that records offsets and holds all sleepers until released."""

    def __init__(self) -> None:
        self.offsets: list[float] = []
        self._release = asyncio.Event()

    async def __call__(self, offset_ms: float) -> None:
        self.offsets.append(offset_ms)
        await self._release.wait()

    def release(self) -> None:
        self._release.set()


def _mk_conv(
    cid: str,
    turns: list[TurnMetadata],
    branches: list[ConversationBranchInfo] | None = None,
) -> ConversationMetadata:
    return ConversationMetadata(
        conversation_id=cid, turns=turns, branches=branches or []
    )


def _mk_harness(
    conversations: list[ConversationMetadata],
    *,
    dispatch_result: bool = True,
    scheduler: LoopScheduler | None = None,
):
    """(orchestrator, conversation_source, issuer) with real metadata models."""
    by_id = {c.conversation_id: c for c in conversations}
    cs = MagicMock()
    cs.finite_replay = False
    cs.dataset_metadata = DatasetMetadata(
        conversations=conversations,
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    cs.get_metadata.side_effect = lambda cid: by_id[cid]

    def _fake_child(*, child_conversation_id, **kwargs):
        return MagicMock(
            x_correlation_id=f"corr-{child_conversation_id}",
            metadata=by_id[child_conversation_id],
        )

    cs.start_branch_child = MagicMock(side_effect=_fake_child)

    issuer = MagicMock(finite_replay=False)
    issuer.dispatch_first_turn = AsyncMock(return_value=dispatch_result)
    issuer.dispatch_join_turn = AsyncMock(return_value=True)

    orch = BranchOrchestrator(
        conversation_source=cs,
        credit_issuer=issuer,
        scheduler=scheduler,
    )
    return orch, cs, issuer


@pytest.mark.asyncio
async def test_offset_child_uses_shared_scheduler_for_idle_cap(
    time_traveler_no_patch_sleep,
) -> None:
    """Production offsets are replay timers, not untracked asyncio sleeps."""
    parent = _parent_conv([_spawn_branch("b0", ["kid"], start_timestamp_ms=1_000.0)])
    scheduler_errors: list[BaseException] = []
    scheduler = LoopScheduler(
        exception_handler=lambda task: scheduler_errors.append(task.exception())
    )
    orch, _, issuer = _mk_harness(
        [parent, _child_conv("kid", 5_000.0)],
        scheduler=scheduler,
    )

    await orch.intercept(_mk_credit("parent", "P", 0))

    assert scheduler.pending_count == 1
    assert orch._delayed_dispatch_tasks == {}
    issuer.dispatch_first_turn.assert_not_awaited()
    assert scheduler.cap_pending_delay(0.01) == pytest.approx(3.99, abs=0.02)
    handle, _ = next(iter(scheduler._handles.values()))
    assert handle.when() - scheduler._loop.time() < 0.02

    await asyncio.sleep(0.10)

    assert scheduler_errors == []
    assert scheduler.pending_count == 0
    assert scheduler.running_count == 0
    issuer.dispatch_first_turn.assert_awaited_once()
    assert scheduler.pending_count == 0
    scheduler.cancel_all()


def _mk_credit(conv_id: str, corr_id: str, turn_index: int):
    return MagicMock(
        x_correlation_id=corr_id,
        conversation_id=conv_id,
        turn_index=turn_index,
        agent_depth=0,
        parent_correlation_id=None,
        phase=None,
        finite_replay=False,
        no_request=False,
    )


def _spawn_branch(
    branch_id: str,
    child_ids: list[str],
    *,
    start_timestamp_ms: float | None,
    is_background: bool = True,
) -> ConversationBranchInfo:
    return ConversationBranchInfo(
        branch_id=branch_id,
        child_conversation_ids=child_ids,
        mode=ConversationBranchMode.SPAWN,
        is_background=is_background,
        start_timestamp_ms=start_timestamp_ms,
    )


def _parent_conv(
    branches: list[ConversationBranchInfo],
    *,
    gated_turn: int | None = None,
    branch_id: str = "b0",
) -> ConversationMetadata:
    turns = [
        TurnMetadata(timestamp_ms=0.0, branch_ids=[b.branch_id for b in branches]),
        TurnMetadata(timestamp_ms=10_000.0),
        TurnMetadata(timestamp_ms=20_000.0),
    ]
    if gated_turn is not None:
        turns[gated_turn].prerequisites = [
            TurnPrerequisite(kind=PrerequisiteKind.SPAWN_JOIN, branch_id=branch_id)
        ]
    return _mk_conv("parent", turns, branches)


def _child_conv(
    cid: str, turn0_ts_ms: float | None, *, delay_ms: float | None = None
) -> ConversationMetadata:
    return _mk_conv(cid, [TurnMetadata(timestamp_ms=turn0_ts_ms, delay_ms=delay_ms)])


@pytest.mark.asyncio
async def test_authored_spawn_delays_run_concurrently_and_hold_join(
    time_traveler_no_patch_sleep: TimeTraveler,
) -> None:
    siblings = ["first", "second", "third", "fourth"]
    branch = _spawn_branch("b0", siblings, start_timestamp_ms=None, is_background=False)
    parent = _parent_conv([branch], gated_turn=1)
    parent.turns[1].timestamp_ms = None
    children = [_child_conv(cid, None, delay_ms=150.0) for cid in siblings]
    for child in children:
        child.turns.append(TurnMetadata())

    scheduler = LoopScheduler()
    orch, _, issuer = _mk_harness([parent, *children], scheduler=scheduler)
    loop = asyncio.get_running_loop()
    start = loop.time()
    dispatch_times: dict[str, float] = {}

    async def record_dispatch(child: MagicMock) -> bool:
        dispatch_times[child.x_correlation_id] = loop.time() - start
        return True

    issuer.dispatch_first_turn.side_effect = record_dispatch

    try:
        assert await orch.intercept(_mk_credit("parent", "P", 0))
        assert scheduler.pending_count == len(children)
        assert orch.stats.children_delayed == len(children)

        await asyncio.sleep(0.149)
        issuer.dispatch_first_turn.assert_not_awaited()
        issuer.dispatch_join_turn.assert_not_awaited()

        await asyncio.sleep(0.002)
        assert dispatch_times == pytest.approx(
            {f"corr-{cid}": 0.15 for cid in siblings}
        )
        issuer.dispatch_join_turn.assert_not_awaited()

        for cid in siblings:
            first_credit = _mk_credit(cid, f"corr-{cid}", 0)
            first_credit.agent_depth = 1
            first_credit.is_final_turn = False
            assert not await orch.intercept(first_credit)
        issuer.dispatch_join_turn.assert_not_awaited()

        for cid in siblings[:-1]:
            await orch.on_child_leaf_reached(f"corr-{cid}")
        issuer.dispatch_join_turn.assert_not_awaited()
        await orch.on_child_leaf_reached(f"corr-{siblings[-1]}")
        issuer.dispatch_join_turn.assert_awaited_once()
    finally:
        scheduler.cancel_all()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("turn0_ts_ms", "delay_ms", "expected_ms"),
    [
        (1_050.0, 150.0, 150.0),
        (1_200.0, 150.0, 200.0),
        (1_200.0, 0.0, 200.0),
        (900.0, 150.0, 150.0),
    ],
)
async def test_spawn_uses_later_of_timestamp_offset_and_delay(
    turn0_ts_ms: float, delay_ms: float, expected_ms: float
) -> None:
    parent = _parent_conv([_spawn_branch("b0", ["kid"], start_timestamp_ms=1_000.0)])
    child = _child_conv("kid", turn0_ts_ms, delay_ms=delay_ms)
    orch, _, issuer = _mk_harness([parent, child])
    gate = _SleepGate()
    orch._sleep_offset_ms = gate

    await orch.intercept(_mk_credit("parent", "P", 0))
    await _tick()
    issuer.dispatch_first_turn.assert_not_awaited()
    assert gate.offsets == [expected_ms]
    gate.release()
    await _tick()
    issuer.dispatch_first_turn.assert_awaited_once()


@pytest.mark.asyncio
async def test_fork_dispatches_immediately_with_authored_turn0_delay() -> None:
    branch = ConversationBranchInfo(
        branch_id="b0", child_conversation_ids=["kid"], mode=ConversationBranchMode.FORK
    )
    orch, _, issuer = _mk_harness(
        [_parent_conv([branch]), _child_conv("kid", None, delay_ms=150.0)]
    )

    await orch.intercept(_mk_credit("parent", "P", 0))

    issuer.dispatch_first_turn.assert_awaited_once()
    assert orch.stats.children_delayed == 0


@pytest.mark.asyncio
async def test_virtual_spawn_turn_applies_its_think_time_on_return() -> None:
    parent = _parent_conv([_spawn_branch("b0", ["kid"], start_timestamp_ms=None)])
    child = _child_conv("kid", None, delay_ms=150.0)
    child.turns[0].no_request = True
    orch, _, issuer = _mk_harness([parent, child])

    await orch.intercept(_mk_credit("parent", "P", 0))

    issuer.dispatch_first_turn.assert_awaited_once()
    assert orch.stats.children_delayed == 0


@pytest.mark.asyncio
async def test_fail_fast_cancels_pending_sibling_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(Environment.DAG, "FAIL_FAST", True)
    branch = _spawn_branch("b0", ["now", "later"], start_timestamp_ms=None)
    scheduler = LoopScheduler()
    orch, _, issuer = _mk_harness(
        [
            _parent_conv([branch]),
            _child_conv("now", None),
            _child_conv("later", None, delay_ms=150.0),
        ],
        scheduler=scheduler,
    )
    issuer.abort_session = AsyncMock()

    try:
        await orch.intercept(_mk_credit("parent", "P", 0))
        assert scheduler.pending_count == 1
        await orch.on_child_errored("corr-now")

        assert scheduler.pending_count == 0
        assert not orch.has_pending_branch_work()
        issuer.dispatch_first_turn.assert_awaited_once()
    finally:
        scheduler.cancel_all()


@pytest.mark.asyncio
async def test_offset_child_dispatches_after_sleep_not_during_intercept():
    """A child recorded 4s after the spawn sleeps 4000ms before dispatching."""
    parent = _parent_conv([_spawn_branch("b0", ["kid"], start_timestamp_ms=1_000.0)])
    orch, _, issuer = _mk_harness([parent, _child_conv("kid", 5_000.0)])
    gate = _SleepGate()
    orch._sleep_offset_ms = gate

    await orch.intercept(_mk_credit("parent", "P", 0))
    await _tick()

    issuer.dispatch_first_turn.assert_not_awaited()
    assert gate.offsets == [4_000.0]
    assert orch.stats.children_spawned == 1
    assert orch.stats.children_delayed == 1

    gate.release()
    await _tick()
    assert issuer.dispatch_first_turn.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("delay_ms", [None, 0.0])
async def test_missing_timestamps_keep_immediate_dispatch(
    delay_ms: float | None,
) -> None:
    parent = _parent_conv([_spawn_branch("b0", ["kid"], start_timestamp_ms=None)])
    orch, _, issuer = _mk_harness([parent, _child_conv("kid", None, delay_ms=delay_ms)])
    gate = _SleepGate()
    orch._sleep_offset_ms = gate

    await orch.intercept(_mk_credit("parent", "P", 0))

    assert issuer.dispatch_first_turn.await_count == 1
    assert gate.offsets == []
    assert orch.stats.children_delayed == 0


@pytest.mark.asyncio
async def test_branch_start_falls_back_to_min_child_turn0():
    """Without start_timestamp_ms the spawn boundary is the earliest child turn-0 timestamp, dispatching that child immediately and offsetting the later sibling by the difference."""
    parent = _parent_conv(
        [_spawn_branch("b0", ["early", "late"], start_timestamp_ms=None)]
    )
    orch, _, issuer = _mk_harness(
        [parent, _child_conv("early", 1_000.0), _child_conv("late", 5_000.0)]
    )
    gate = _SleepGate()
    orch._sleep_offset_ms = gate

    await orch.intercept(_mk_credit("parent", "P", 0))

    # "early" dispatched during intercept; "late" sleeping out 4000ms.
    assert issuer.dispatch_first_turn.await_count == 1
    assert gate.offsets == [4_000.0]

    gate.release()
    await _tick()
    assert issuer.dispatch_first_turn.await_count == 2


@pytest.mark.asyncio
async def test_spawn_join_gate_waits_for_sleeping_child():
    """A SPAWN_JOIN gate registered at spawn time holds while the child sleeps out its offset, satisfying only after the child dispatches and reaches its leaf."""
    branch = _spawn_branch("b0", ["kid"], start_timestamp_ms=0.0, is_background=False)
    parent = _parent_conv([branch], gated_turn=2)
    orch, _, issuer = _mk_harness([parent, _child_conv("kid", 7_000.0)])
    gate = _SleepGate()
    orch._sleep_offset_ms = gate

    await orch.intercept(_mk_credit("parent", "P", 0))
    await _tick()

    pending = orch._future_joins["P"][2]
    state = pending.outstanding["SPAWN_JOIN:b0"]
    assert state.expected == 1
    assert not pending.is_satisfied
    issuer.dispatch_first_turn.assert_not_awaited()

    gate.release()
    await _tick()
    assert issuer.dispatch_first_turn.await_count == 1

    await orch.on_child_leaf_reached("corr-kid")
    assert pending.is_satisfied


@pytest.mark.asyncio
async def test_cleanup_cancels_sleeping_dispatch():
    """cleanup() during the sleep cancels the task so the child never dispatches and the task set drains."""
    parent = _parent_conv([_spawn_branch("b0", ["kid"], start_timestamp_ms=0.0)])
    orch, _, issuer = _mk_harness([parent, _child_conv("kid", 60_000.0)])
    gate = _SleepGate()
    orch._sleep_offset_ms = gate

    await orch.intercept(_mk_credit("parent", "P", 0))
    assert len(orch._delayed_dispatch_tasks) == 1

    orch.cleanup()
    await _tick()

    issuer.dispatch_first_turn.assert_not_awaited()
    assert orch._delayed_dispatch_tasks == {}


@pytest.mark.asyncio
async def test_post_sleep_refusal_rolls_back_like_immediate_refusal():
    """An issuer refusal after the sleep rolls the child back: truncated stat, join tracking released, descendant count drained."""
    parent = _parent_conv([_spawn_branch("b0", ["kid"], start_timestamp_ms=0.0)])
    orch, _, issuer = _mk_harness(
        [parent, _child_conv("kid", 5_000.0)], dispatch_result=False
    )
    gate = _SleepGate()
    orch._sleep_offset_ms = gate

    await orch.intercept(_mk_credit("parent", "P", 0))
    await _tick()
    assert "corr-kid" in orch._child_to_join

    gate.release()
    await _tick()

    assert orch.stats.children_truncated == 1
    assert orch.stats.children_spawned == 0
    assert "corr-kid" not in orch._child_to_join
    assert "P" not in orch._descendant_counts


@pytest.mark.asyncio
async def test_mixed_branch_immediate_child_unaffected_by_delayed_sibling():
    """One child at the spawn boundary dispatches during intercept while a later-recorded sibling dispatches after its offset."""
    parent = _parent_conv(
        [_spawn_branch("b0", ["now", "later"], start_timestamp_ms=2_000.0)]
    )
    orch, _, issuer = _mk_harness(
        [parent, _child_conv("now", 2_000.0), _child_conv("later", 9_000.0)]
    )
    gate = _SleepGate()
    orch._sleep_offset_ms = gate

    await orch.intercept(_mk_credit("parent", "P", 0))

    assert issuer.dispatch_first_turn.await_count == 1
    dispatched = issuer.dispatch_first_turn.await_args.args[0]
    assert dispatched.x_correlation_id == "corr-now"
    assert gate.offsets == [7_000.0]
    assert orch.stats.children_delayed == 1

    gate.release()
    await _tick()
    assert issuer.dispatch_first_turn.await_count == 2


@pytest.mark.asyncio
async def test_delayed_spawn_rollback_after_parent_suspended_dispatches_active_gate():
    """Bug #4: a delayed SPAWN child whose dispatch is refused after the parent suspended still fires the now-satisfied active-join gate instead of deadlocking until drain-timeout."""
    parent = _parent_conv(
        [_spawn_branch("b0", ["kid"], start_timestamp_ms=0.0, is_background=False)],
        gated_turn=1,
    )
    orch, _, issuer = _mk_harness(
        [parent, _child_conv("kid", 5_000.0)], dispatch_result=False
    )
    gate = _SleepGate()
    orch._sleep_offset_ms = gate

    # Turn-0 return: child scheduled delayed, gate at turn 1 promoted to active.
    assert await orch.intercept(_mk_credit("parent", "P", 0)) is True
    await _tick()
    assert "P" in orch._active_joins
    assert orch._active_joins["P"].gated_turn_index == 1
    assert not orch._active_joins["P"].is_satisfied
    issuer.dispatch_join_turn.assert_not_awaited()

    # Sleep releases -> dispatch refused -> rollback empties the gate.
    gate.release()
    await _tick()

    # The satisfied active gate is dispatched; the parent is no longer stuck.
    issuer.dispatch_join_turn.assert_awaited_once()
    assert orch.stats.parents_resumed == 1
    assert "P" not in orch._active_joins
    assert orch.stats.children_truncated == 1


async def _stop_sending(orch: BranchOrchestrator, scheduler: LoopScheduler) -> None:
    scheduler.cancel_all_pending()
    await orch.expire_replay_deadlines()


@pytest.mark.asyncio
async def test_cutoff_rolls_back_background_child_delayed_past_cutoff() -> None:
    parent = _parent_conv([_spawn_branch("b0", ["kid"], start_timestamp_ms=0.0)])
    scheduler = LoopScheduler()
    orch, _, issuer = _mk_harness(
        [parent, _child_conv("kid", 4_000_000.0)], scheduler=scheduler
    )

    await orch.intercept(_mk_credit("parent", "P", 0))
    assert scheduler.pending_count == 1
    assert orch.has_pending_branch_work()

    await _stop_sending(orch, scheduler)

    assert not orch.has_pending_branch_work()
    assert "corr-kid" not in orch._child_to_join
    assert "P" not in orch._descendant_counts
    assert orch.stats.children_truncated == 1
    assert orch.stats.children_spawned == 0
    issuer.dispatch_first_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_cutoff_releases_join_gated_on_child_delayed_past_cutoff() -> None:
    parent = _parent_conv(
        [_spawn_branch("b0", ["kid"], start_timestamp_ms=0.0, is_background=False)],
        gated_turn=1,
    )
    scheduler = LoopScheduler()
    orch, _, issuer = _mk_harness(
        [parent, _child_conv("kid", 4_000_000.0)], scheduler=scheduler
    )

    assert await orch.intercept(_mk_credit("parent", "P", 0)) is True
    assert "P" in orch._active_joins

    await _stop_sending(orch, scheduler)

    issuer.dispatch_join_turn.assert_awaited_once()
    assert "P" not in orch._active_joins
    assert not orch.has_pending_branch_work()
    issuer.dispatch_first_turn.assert_not_awaited()


@pytest.mark.asyncio
async def test_cutoff_keeps_in_flight_sibling_of_abandoned_child_tracked() -> None:
    parent = _parent_conv(
        [_spawn_branch("b0", ["now", "later"], start_timestamp_ms=0.0)]
    )
    scheduler = LoopScheduler()
    orch, _, issuer = _mk_harness(
        [parent, _child_conv("now", 0.0), _child_conv("later", 4_000_000.0)],
        scheduler=scheduler,
    )

    await orch.intercept(_mk_credit("parent", "P", 0))
    assert issuer.dispatch_first_turn.await_count == 1

    await _stop_sending(orch, scheduler)

    assert orch.has_pending_branch_work()
    assert set(orch._child_to_join) == {"corr-now"}
    assert orch._descendant_counts["P"] == 1

    await orch.on_child_leaf_reached("corr-now")

    assert not orch.has_pending_branch_work()


@pytest.mark.asyncio
async def test_cutoff_cancels_fallback_sleep_dispatch() -> None:
    parent = _parent_conv([_spawn_branch("b0", ["kid"], start_timestamp_ms=0.0)])
    orch, _, issuer = _mk_harness([parent, _child_conv("kid", 60_000.0)])
    gate = _SleepGate()
    orch._sleep_offset_ms = gate

    await orch.intercept(_mk_credit("parent", "P", 0))
    await _tick()
    assert len(orch._delayed_dispatch_tasks) == 1

    await orch.expire_replay_deadlines()
    gate.release()
    await _tick()

    issuer.dispatch_first_turn.assert_not_awaited()
    assert orch._delayed_dispatch_tasks == {}
    assert not orch.has_pending_branch_work()
    assert orch.stats.children_truncated == 1


@pytest.mark.asyncio
async def test_cutoff_abandons_child_whose_timer_already_fired() -> None:
    parent = _parent_conv([_spawn_branch("b0", ["kid"], start_timestamp_ms=0.0)])
    scheduler = MagicMock()
    orch, _, issuer = _mk_harness(
        [parent, _child_conv("kid", 4_000_000.0)], scheduler=scheduler
    )

    await orch.intercept(_mk_credit("parent", "P", 0))
    # A timer that already fired is a running task, which cancel_all_pending()
    # does not close: it resumes after the cutoff has rolled the child back.
    fired = scheduler.schedule_later.call_args.args[1]
    await orch.expire_replay_deadlines()
    await fired

    issuer.dispatch_first_turn.assert_not_awaited()
    assert orch.stats.children_truncated == 1
    assert orch.stats.children_spawned == 0
    assert not orch.has_pending_branch_work()


@pytest.mark.asyncio
async def test_cutoff_leaves_fallback_task_already_dispatching() -> None:
    parent = _parent_conv(
        [_spawn_branch("b0", ["early", "late"], start_timestamp_ms=0.0)]
    )
    orch, _, issuer = _mk_harness(
        [parent, _child_conv("early", 1_000.0), _child_conv("late", 60_000.0)]
    )
    late_sleep = asyncio.Event()

    async def _sleep(offset_ms: float) -> None:
        if offset_ms > 1_000.0:
            await late_sleep.wait()

    orch._sleep_offset_ms = _sleep
    dispatch_started = asyncio.Event()
    finish_dispatch = asyncio.Event()

    async def _slow_refusal(_child):
        dispatch_started.set()
        await finish_dispatch.wait()
        return ChildDispatchResult.REJECTED

    issuer.dispatch_first_turn = AsyncMock(side_effect=_slow_refusal)

    await orch.intercept(_mk_credit("parent", "P", 0))
    await asyncio.wait_for(dispatch_started.wait(), timeout=1.0)
    assert set(orch._pending_delayed_children) == {"corr-late"}

    # The rollback of "late" waits on the parent lock held by "early"'s dispatch.
    cutoff = asyncio.create_task(orch.expire_replay_deadlines())
    await _tick()
    assert set(orch._delayed_dispatch_tasks) == {"corr-early"}

    finish_dispatch.set()
    await asyncio.wait_for(cutoff, timeout=1.0)
    await _tick()

    assert orch._delayed_dispatch_tasks == {}
    assert not orch.has_pending_branch_work()
    assert orch.stats.children_truncated == 2


@pytest.mark.asyncio
async def test_delayed_child_dispatching_before_cutoff_is_not_rolled_back() -> None:
    parent = _parent_conv([_spawn_branch("b0", ["kid"], start_timestamp_ms=0.0)])
    orch, _, issuer = _mk_harness([parent, _child_conv("kid", 5_000.0)])
    gate = _SleepGate()
    orch._sleep_offset_ms = gate

    await orch.intercept(_mk_credit("parent", "P", 0))
    gate.release()
    await _tick()
    issuer.dispatch_first_turn.assert_awaited_once()

    await orch.expire_replay_deadlines()

    assert orch.stats.children_truncated == 0
    assert "corr-kid" in orch._child_to_join
    assert orch.has_pending_branch_work()


@pytest.mark.asyncio
async def test_cutoff_stops_child_parked_between_turns() -> None:
    parent = _parent_conv([_spawn_branch("b0", ["kid"], start_timestamp_ms=0.0)])
    scheduler = LoopScheduler()
    orch, _, issuer = _mk_harness(
        [parent, _child_conv("kid", 0.0)], scheduler=scheduler
    )

    await orch.intercept(_mk_credit("parent", "P", 0))
    issuer.dispatch_first_turn.assert_awaited_once()
    orch.park_child_turn("corr-kid")

    await _stop_sending(orch, scheduler)

    assert not orch.has_pending_branch_work()
    assert "corr-kid" not in orch._child_to_join
    assert orch.stats.children_truncated == 1
    assert orch.try_claim_parked_child_turn("corr-kid") is False


@pytest.mark.asyncio
async def test_cutoff_releases_join_gated_on_child_parked_between_turns() -> None:
    parent = _parent_conv(
        [_spawn_branch("b0", ["kid"], start_timestamp_ms=0.0, is_background=False)],
        gated_turn=1,
    )
    scheduler = LoopScheduler()
    orch, _, issuer = _mk_harness(
        [parent, _child_conv("kid", 0.0)], scheduler=scheduler
    )

    assert await orch.intercept(_mk_credit("parent", "P", 0)) is True
    orch.park_child_turn("corr-kid")
    assert "P" in orch._active_joins

    await _stop_sending(orch, scheduler)

    issuer.dispatch_join_turn.assert_awaited_once()
    assert "P" not in orch._active_joins
    assert not orch.has_pending_branch_work()


@pytest.mark.asyncio
async def test_unparked_child_turn_is_not_stopped_at_cutoff() -> None:
    parent = _parent_conv([_spawn_branch("b0", ["kid"], start_timestamp_ms=0.0)])
    scheduler = LoopScheduler()
    orch, _, _ = _mk_harness([parent, _child_conv("kid", 0.0)], scheduler=scheduler)

    await orch.intercept(_mk_credit("parent", "P", 0))
    orch.park_child_turn("corr-kid")
    assert orch.try_claim_parked_child_turn("corr-kid") is True

    await _stop_sending(orch, scheduler)

    assert orch.stats.children_truncated == 0
    assert "corr-kid" in orch._child_to_join
    assert orch.has_pending_branch_work()


@pytest.mark.asyncio
@pytest.mark.parametrize("timestamp_ms,delay_ms", [(5000.0, None), (None, 5000.0)])
async def test_fixed_schedule_cutoff_retires_scheduled_child_continuation(
    timestamp_ms: float | None, delay_ms: float | None
) -> None:
    parent = _parent_conv([_spawn_branch("b0", ["kid"], start_timestamp_ms=0.0)])
    child = _mk_conv(
        "kid",
        [
            TurnMetadata(timestamp_ms=0.0),
            TurnMetadata(
                timestamp_ms=timestamp_ms,
                delay_ms=delay_ms,
            ),
        ],
    )
    scheduler = LoopScheduler()
    orch, source, issuer = _mk_harness([parent, child], scheduler=scheduler)
    source.get_next_turn_metadata.return_value = child.turns[1]
    issuer.issue_credit = AsyncMock(return_value=True)
    issuer.dispatch_child_turn = AsyncMock(return_value=ChildDispatchResult.ISSUED)
    lifecycle = MagicMock()
    lifecycle.started_at_perf_sec = scheduler._loop.time()
    strategy = FixedScheduleStrategy(
        config=CreditPhaseConfig(
            phase=CreditPhase.PROFILING,
            timing_mode=TimingMode.FIXED_SCHEDULE,
            total_expected_requests=3,
        ),
        conversation_source=source,
        scheduler=scheduler,
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=lifecycle,
        branch_orchestrator=orch,
    )
    await orch.intercept(_mk_credit("parent", "P", 0))
    child_credit = Credit(
        id=1,
        phase=CreditPhase.PROFILING,
        conversation_id="kid",
        x_correlation_id="corr-kid",
        turn_index=0,
        num_turns=2,
        issued_at_ns=0,
        agent_depth=1,
        parent_correlation_id="P",
    )

    await strategy.handle_credit_return(child_credit)
    assert orch.has_pending_branch_work()
    await _stop_sending(orch, scheduler)

    assert not orch.has_pending_branch_work()
    assert orch.stats.children_truncated == 1
    issuer.dispatch_child_turn.assert_not_awaited()
    issuer.issue_credit.assert_not_awaited()
    scheduler.cancel_all()


@pytest.mark.asyncio
@pytest.mark.parametrize("outcome", ["completed", "rejected", "cutoff"])
async def test_user_centric_background_child_continuation_drains(
    outcome: str,
) -> None:
    parent = _parent_conv([_spawn_branch("b0", ["kid"], start_timestamp_ms=0.0)])
    child = _mk_conv(
        "kid",
        [TurnMetadata(), TurnMetadata(delay_ms=60_000 if outcome == "cutoff" else 0)],
    )
    scheduler = LoopScheduler()
    orch, source, issuer = _mk_harness([parent, child], scheduler=scheduler)
    source.get_next_turn_metadata.return_value = child.turns[1]
    issuer.issue_credit = AsyncMock()
    issuer.dispatch_child_turn = AsyncMock(
        return_value=(
            ChildDispatchResult.REJECTED
            if outcome == "rejected"
            else ChildDispatchResult.ISSUED
        )
    )
    strategy = UserCentricStrategy(
        config=CreditPhaseConfig(
            phase=CreditPhase.PROFILING,
            timing_mode=TimingMode.USER_CENTRIC_RATE,
            total_expected_requests=4,
            request_rate=1,
            num_users=1,
        ),
        conversation_source=source,
        scheduler=scheduler,
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=MagicMock(),
        branch_orchestrator=orch,
    )
    await orch.intercept(_mk_credit("parent", "P", 0))
    assert orch.stats.children_spawned == 1
    child_credit = Credit(
        id=1,
        phase=CreditPhase.PROFILING,
        conversation_id="kid",
        x_correlation_id="corr-kid",
        turn_index=0,
        num_turns=2,
        issued_at_ns=0,
        agent_depth=1,
        parent_correlation_id="P",
    )

    await strategy.handle_credit_return(child_credit)
    assert orch.has_pending_branch_work()
    if outcome == "cutoff":
        await _stop_sending(orch, scheduler)
        issuer.dispatch_child_turn.assert_not_awaited()
    else:
        await _tick(5)
        issuer.dispatch_child_turn.assert_awaited_once()
        if outcome == "completed":
            assert orch.has_pending_branch_work()
            assert orch.stats.children_truncated == 0
            await orch.on_child_leaf_reached("corr-kid")

    assert not orch.has_pending_branch_work()
    assert orch.stats.children_truncated == int(outcome != "completed")
    assert orch.stats.children_completed == int(outcome == "completed")
    issuer.issue_credit.assert_not_awaited()
    scheduler.cancel_all()
