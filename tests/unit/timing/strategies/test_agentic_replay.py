# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for AgenticReplayStrategy phase-aware dispatch and recycle."""

from __future__ import annotations

import asyncio
import logging
import math
import re
import time
from collections import deque
from collections.abc import Awaitable, Callable
from unittest.mock import AsyncMock, MagicMock

import pytest
from pytest import param

from aiperf.common.enums import (
    CacheBustTarget,
    ConversationBranchMode,
    CreditPhase,
    PrerequisiteKind,
)
from aiperf.common.loop_scheduler import LoopScheduler
from aiperf.common.models import (
    ConversationBranchInfo,
    ConversationMetadata,
    DatasetMetadata,
    ReplayTurnReference,
    TurnMetadata,
    TurnPrerequisite,
)
from aiperf.common.scenario.base import TrajectoryWarmupFailedError
from aiperf.config import BenchmarkRun
from aiperf.credit.callback_handler import CreditCallbackHandler
from aiperf.credit.dispatch import ChildDispatchResult, TurnAdmission
from aiperf.credit.issuer import CreditIssuer
from aiperf.credit.messages import CreditReturn
from aiperf.credit.structs import Credit, TurnToSend
from aiperf.dataset.dataset_samplers import SequentialSampler
from aiperf.plugin.enums import DatasetSamplingStrategy, TimingMode
from aiperf.timing.branch_orchestrator import BranchOrchestrator
from aiperf.timing.config import CreditPhaseConfig
from aiperf.timing.phase.progress_tracker import PhaseProgressTracker
from aiperf.timing.replay_dependencies import (
    ReplayBarrierCoordinator,
    ReplayResumeBoundary,
)
from aiperf.timing.session_tree import SessionTreeRegistry
from aiperf.timing.strategies.agentic_replay import (
    _WARMUP_MAX_TOKENS,
    AgenticReplayStrategy,
)
from aiperf.timing.trajectory_source import (
    ConversationState,
    Trajectory,
    TrajectorySnapshot,
    TrajectorySource,
)
from tests.unit.timing.strategies._shared_helpers import _make_dataset

# Helpers


def _build_real_trajectory_source(
    num_traces: int,
    turns_per_trace: int,
    trajectories: list[Trajectory],
    dataset: DatasetMetadata | None = None,
) -> TrajectorySource:
    """Build a real TrajectorySource via __new__ + manual init to control the trajectories exactly and avoid test randomization."""
    ds = dataset if dataset is not None else _make_dataset(num_traces, turns_per_trace)

    src = TrajectorySource.__new__(TrajectorySource)
    src._dataset_metadata = ds
    # Recycle draws roots from this sampler; use a real SequentialSampler over
    # the root pool so recycle exercises the production round-robin path.
    root_ids = [
        c.conversation_id for c in ds.conversations if getattr(c, "is_root", True)
    ]
    src._dataset_sampler = SequentialSampler(root_ids) if root_ids else MagicMock()
    src._metadata_lookup = {c.conversation_id: c for c in ds.conversations}
    src._random_seed = 0
    src._target_size = len(trajectories)
    src._pool_size = len(root_ids)
    src.trajectories = list(trajectories)
    return src


def _issued_child(
    capture: Callable[[TurnToSend], Awaitable[object]],
) -> Callable[[TurnToSend], Awaitable[ChildDispatchResult]]:
    """Adapt an ``issue_credit`` capture to ``dispatch_child_turn``'s result contract."""

    async def dispatch(turn: TurnToSend) -> ChildDispatchResult:
        await capture(turn)
        return ChildDispatchResult.ISSUED

    return dispatch


def _make_strategy(
    *,
    phase: CreditPhase,
    trajectories: list[Trajectory],
    num_traces: int = 5,
    turns_per_trace: int = 4,
    issuer: AsyncMock | None = None,
    scheduler: LoopScheduler | MagicMock | None = None,
    run: object | None = None,
    dataset: DatasetMetadata | None = None,
    cache_warmup_duration: float | None = None,
    cache_warmup_requests_per_lane: int | None = None,
    progress: MagicMock | None = None,
) -> tuple[
    AgenticReplayStrategy, AsyncMock, LoopScheduler | MagicMock, TrajectorySource
]:
    src = _build_real_trajectory_source(
        num_traces, turns_per_trace, trajectories, dataset=dataset
    )
    cfg = MagicMock()
    cfg.phase = phase
    cfg.concurrency = len(trajectories)
    cfg.finite_replay = False
    cfg.agentic_cache_warmup_duration_sec = cache_warmup_duration
    cfg.warmup_requests_per_lane = cache_warmup_requests_per_lane
    issuer = issuer if issuer is not None else AsyncMock()
    issuer.cancel_paced_sends = MagicMock(return_value=0)
    issuer.replay_gate = MagicMock()
    issuer.replay_gate.completed_prefixes.return_value = ()
    issuer.replay_gate.pending_turns.return_value = ()
    issuer.replay_gate.pending_turns_by_root.return_value = {}
    scheduler = scheduler if scheduler is not None else MagicMock()
    strategy = AgenticReplayStrategy(
        config=cfg,
        conversation_source=src,
        scheduler=scheduler,
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=MagicMock(),
        run=run,
        progress=progress,
    )
    return strategy, issuer, scheduler, src


def _make_credit(
    *,
    conversation_id: str,
    x_correlation_id: str = "xcorr",
    turn_index: int,
    num_turns: int,
    phase: CreditPhase = CreditPhase.PROFILING,
    agent_depth: int = 0,
    parent_correlation_id: str | None = None,
    root_correlation_id: str | None = None,
    branch_mode: ConversationBranchMode = ConversationBranchMode.FORK,
) -> Credit:
    return Credit(
        id=0,
        phase=phase,
        conversation_id=conversation_id,
        x_correlation_id=x_correlation_id,
        turn_index=turn_index,
        num_turns=num_turns,
        issued_at_ns=0,
        agent_depth=agent_depth,
        parent_correlation_id=parent_correlation_id,
        root_correlation_id=root_correlation_id,
        branch_mode=branch_mode,
    )


# Constructor validation


def test_constructor_rejects_unknown_phase():
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    src = _build_real_trajectory_source(1, 2, trajectories)
    cfg = MagicMock()
    cfg.phase = "unknown"
    cfg.concurrency = 1
    cfg.finite_replay = False
    with pytest.raises(ValueError):
        AgenticReplayStrategy(
            config=cfg,
            conversation_source=src,
            scheduler=MagicMock(),
            stop_checker=MagicMock(),
            credit_issuer=AsyncMock(),
            lifecycle=MagicMock(),
        )


def test_constructor_rejects_non_trajectory_source():
    """ConversationSource that is not a TrajectorySource is rejected."""
    cfg = MagicMock()
    cfg.phase = CreditPhase.WARMUP
    cfg.concurrency = 1
    cfg.finite_replay = False
    plain_src = MagicMock()  # not a TrajectorySource instance
    with pytest.raises(TypeError):
        AgenticReplayStrategy(
            config=cfg,
            conversation_source=plain_src,
            scheduler=MagicMock(),
            stop_checker=MagicMock(),
            credit_issuer=AsyncMock(),
            lifecycle=MagicMock(),
        )


def test_system_idle_cap_shifts_pending_schedule_only_when_globally_idle():
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    scheduler = MagicMock()
    scheduler.running_count = 0
    scheduler.cap_pending_delay.return_value = 90.0
    progress = MagicMock()
    progress.in_flight = 0
    run = _make_run(target=CacheBustTarget.FIRST_TURN_PREFIX)
    run.cfg.get_profiling_phases()[0].system_idle_gap_cap_seconds = 10.0

    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        scheduler=scheduler,
        run=run,
        progress=progress,
    )

    strategy.enforce_system_idle_cap()

    scheduler.cap_pending_delay.assert_called_once_with(10.0)
    assert strategy._system_idle_jump_count == 1
    assert strategy._system_idle_seconds_skipped == 90.0

    scheduler.reset_mock()
    progress.in_flight = 1
    strategy.enforce_system_idle_cap()
    scheduler.cap_pending_delay.assert_not_called()

    progress.in_flight = 0
    scheduler.running_count = 1
    strategy.enforce_system_idle_cap()
    scheduler.cap_pending_delay.assert_not_called()

    scheduler.running_count = 0
    strategy._accelerated_warmup_started = True
    strategy.enforce_system_idle_cap()
    scheduler.cap_pending_delay.assert_not_called()


@pytest.mark.parametrize(
    ("trace_cap", "system_cap", "expects_warning"),
    [
        pytest.param(5.0, None, True, id="trace-only"),
        pytest.param(5.0, 10.0, False, id="both-caps"),
        pytest.param(None, None, False, id="neither-cap"),
    ],
)
def test_constructor_warns_only_for_trace_idle_cap_without_system_cap(
    caplog,
    trace_cap: float | None,
    system_cap: float | None,
    expects_warning: bool,
) -> None:
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    run = MagicMock()
    run.benchmark_id = "bench"
    run.cfg.get_cache_bust_target.return_value = CacheBustTarget.FIRST_TURN_PREFIX
    run.cfg.get_default_dataset.return_value.trace_idle_gap_cap_seconds = trace_cap
    profiling_phase = MagicMock()
    profiling_phase.burst_phase_starts = False
    profiling_phase.system_idle_gap_cap_seconds = system_cap
    run.cfg.get_profiling_phases.return_value = [profiling_phase]

    with caplog.at_level(logging.WARNING, logger="AgenticReplayTiming"):
        _make_strategy(
            phase=CreditPhase.PROFILING,
            trajectories=trajectories,
            run=run,
        )

    messages = [record.getMessage() for record in caplog.records]
    matching = [
        message
        for message in messages
        if "trace_idle_gap_cap_seconds" in message
        and "system_idle_gap_cap_seconds" in message
    ]
    assert bool(matching) is expects_warning


def test_constructor_accepts_warmup_and_profiling():
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    for phase in (CreditPhase.WARMUP, CreditPhase.PROFILING):
        strategy, *_ = _make_strategy(phase=phase, trajectories=trajectories)
        assert strategy.config.phase == phase


def test_warmup_only_overrides_max_tokens():
    trajectory = Trajectory(conversation_id="trace_0", start_turn_index=1)
    warmup, _, _, warmup_source = _make_strategy(
        phase=CreditPhase.WARMUP, trajectories=[trajectory]
    )
    profiling, _, _, profiling_source = _make_strategy(
        phase=CreditPhase.PROFILING, trajectories=[trajectory]
    )

    warmup_session = warmup_source.session_for(trajectory)
    profiling_session = profiling_source.session_for(trajectory)

    assert (
        warmup._build_turn_for_session(warmup_session, 0).max_tokens_override
        == _WARMUP_MAX_TOKENS
    )
    assert (
        profiling._build_turn_for_session(profiling_session, 1).max_tokens_override
        is None
    )


def test_warmup_max_tokens_is_ten():
    """The one place that states the value; other tests reference the constant."""
    assert _WARMUP_MAX_TOKENS == 10


# WARMUP phase


@pytest.mark.asyncio
async def test_warmup_dispatches_one_credit_per_trajectory():
    trajectories = [
        Trajectory(conversation_id=f"trace_{i}", start_turn_index=0) for i in range(3)
    ]
    strategy, issuer, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP, trajectories=trajectories
    )
    await strategy.setup_phase()
    await strategy.execute_phase()
    assert issuer.issue_credit.await_count == 3


@pytest.mark.asyncio
async def test_cache_warmup_starts_after_baseline_and_removes_idle_delay():
    trajectory = Trajectory(conversation_id="trace_0", start_turn_index=1)
    strategy, issuer, scheduler, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=[trajectory],
        cache_warmup_duration=600.0,
    )

    await strategy.execute_phase()
    baseline = issuer.issue_credit.await_args_list[0].args[0]
    assert baseline.turn_index == 1

    await strategy.handle_credit_return(
        _make_credit(
            conversation_id="trace_0",
            x_correlation_id=baseline.x_correlation_id,
            turn_index=1,
            num_turns=4,
            phase=CreditPhase.WARMUP,
        )
    )

    pressure = issuer.issue_credit.await_args_list[1].args[0]
    assert pressure.turn_index == 2
    assert pressure.max_tokens_override == _WARMUP_MAX_TOKENS
    assert pressure.is_session_start is False
    issuer.set_max_tokens_override.assert_called_once_with(_WARMUP_MAX_TOKENS)
    scheduler.schedule_later.assert_called_once()
    assert scheduler.schedule_later.call_args.args[0] == 600.0


@pytest.mark.asyncio
async def test_accelerated_warmup_handoff_keeps_nonterminal_baseline_return():
    trajectory = Trajectory(conversation_id="trace_0", start_turn_index=1)
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=[trajectory],
        cache_warmup_requests_per_lane=1,
    )
    baseline = _make_credit(
        conversation_id="trace_0",
        x_correlation_id=trajectory.x_correlation_id,
        turn_index=1,
        num_turns=4,
        phase=CreditPhase.WARMUP,
    )
    strategy._baseline_warmup_returns[baseline.x_correlation_id] = baseline
    strategy._dispatch_accelerated_trajectory = AsyncMock()

    await strategy._start_accelerated_warmup()

    assert strategy._handoff_credits == {baseline.x_correlation_id: baseline}


@pytest.mark.asyncio
async def test_accelerated_warmup_handoff_drops_terminal_baseline_return():
    trajectory = Trajectory(conversation_id="trace_0", start_turn_index=3)
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=[trajectory],
        cache_warmup_requests_per_lane=1,
    )
    baseline = _make_credit(
        conversation_id="trace_0",
        x_correlation_id=trajectory.x_correlation_id,
        turn_index=3,
        num_turns=4,
        phase=CreditPhase.WARMUP,
    )
    strategy._baseline_warmup_returns[baseline.x_correlation_id] = baseline
    strategy._dispatch_accelerated_trajectory = AsyncMock()

    await strategy._start_accelerated_warmup()

    assert strategy._handoff_credits == {}


@pytest.mark.asyncio
async def test_cache_warmup_request_budget_is_enforced_per_lane():
    trajectories = [
        Trajectory(conversation_id=f"trace_{i}", start_turn_index=0) for i in range(2)
    ]
    strategy, issuer, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=trajectories,
        cache_warmup_requests_per_lane=2,
    )
    issuer.set_turn_admission = MagicMock()

    await strategy.setup_phase()

    admission = issuer.set_turn_admission.call_args.args[0]
    lane_0 = TurnToSend(
        conversation_id="trace_0",
        x_correlation_id=trajectories[0].x_correlation_id,
        turn_index=0,
        num_turns=4,
    )
    lane_1 = TurnToSend(
        conversation_id="trace_1",
        x_correlation_id=trajectories[1].x_correlation_id,
        turn_index=0,
        num_turns=4,
    )
    strategy._correlation_to_lane[lane_0.x_correlation_id] = 0
    strategy._correlation_to_lane[lane_1.x_correlation_id] = 1
    strategy._baseline_warmup_admitted = (
        strategy.conversation_source.warmup_credit_count
    )

    assert admission(lane_0) is TurnAdmission.ADMIT
    assert admission(lane_0) is TurnAdmission.ADMIT
    assert admission(lane_0) is TurnAdmission.DEFER
    issuer.replay_gate.pause_releases.assert_not_called()
    assert admission(lane_1) is TurnAdmission.ADMIT
    assert admission(lane_1) is TurnAdmission.ADMIT
    assert admission(lane_1) is TurnAdmission.DEFER
    issuer.replay_gate.pause_releases.assert_called_once_with()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("agent_depth", "turn_index"),
    [
        pytest.param(0, 0, id="root-start"),
        pytest.param(0, 2, id="root-continuation"),
        pytest.param(1, 0, id="child-start"),
        pytest.param(1, 2, id="child-continuation"),
    ],
)
async def test_cache_warmup_handoff_preserves_every_quota_refused_turn_once(
    agent_depth: int,
    turn_index: int,
):
    trajectories = [
        Trajectory(conversation_id=f"trace_{i}", start_turn_index=0) for i in range(2)
    ]
    strategy, issuer, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=trajectories,
        cache_warmup_requests_per_lane=1,
    )
    issuer.set_turn_admission = MagicMock()

    await strategy.setup_phase()

    admission = issuer.set_turn_admission.call_args.args[0]
    quota_consumer = TurnToSend(
        conversation_id="quota-consumer",
        x_correlation_id="quota-consumer-root",
        turn_index=1,
        num_turns=4,
    )
    is_child = agent_depth > 0
    refused_turn = TurnToSend(
        conversation_id="trace_0::child" if is_child else "trace_0",
        x_correlation_id="lane-0-child" if is_child else "lane-0-root",
        turn_index=turn_index,
        num_turns=4,
        agent_depth=agent_depth,
        parent_correlation_id="lane-0-root" if is_child else None,
        root_correlation_id="lane-0-root" if is_child else None,
        branch_mode=ConversationBranchMode.SPAWN,
    )
    strategy._correlation_to_lane[quota_consumer.x_correlation_id] = 0
    strategy._correlation_to_lane[refused_turn.x_correlation_id] = 0
    strategy._root_to_lane[quota_consumer.effective_root_correlation_id] = 0
    strategy._root_to_lane[refused_turn.effective_root_correlation_id] = 0

    if turn_index > 0:
        strategy._handoff_credits[refused_turn.x_correlation_id] = _make_credit(
            conversation_id=refused_turn.conversation_id,
            x_correlation_id=refused_turn.x_correlation_id,
            turn_index=turn_index - 1,
            num_turns=refused_turn.num_turns,
            phase=CreditPhase.WARMUP,
            agent_depth=refused_turn.agent_depth,
            parent_correlation_id=refused_turn.parent_correlation_id,
            root_correlation_id=refused_turn.root_correlation_id,
            branch_mode=refused_turn.branch_mode,
        )

    assert admission(quota_consumer) is TurnAdmission.ADMIT
    assert admission(refused_turn) is TurnAdmission.DEFER
    assert admission(refused_turn) is TurnAdmission.DEFER
    issuer.replay_gate.pause_releases.assert_not_called()

    states = strategy._build_handoff_states()

    assert len(states[0]) == 1
    state = states[0][0]
    assert state.conversation_id == refused_turn.conversation_id
    assert state.x_correlation_id == refused_turn.x_correlation_id
    assert state.next_turn_index == refused_turn.turn_index
    assert state.agent_depth == refused_turn.agent_depth
    assert state.parent_correlation_id == refused_turn.parent_correlation_id
    assert state.root_correlation_id == refused_turn.root_correlation_id
    assert state.branch_mode == refused_turn.branch_mode


@pytest.mark.asyncio
async def test_cache_warmup_quota_is_additional_to_mandatory_lane_primers():
    trajectories = [
        Trajectory(
            conversation_id="trace_0",
            start_turn_index=0,
            snapshot=TrajectorySnapshot(
                t_star_ms=0.0,
                states=(
                    ConversationState(
                        conversation_id="trace_0",
                        x_correlation_id="lane-0-root",
                        next_turn_index=1,
                    ),
                    ConversationState(
                        conversation_id="trace_0",
                        x_correlation_id="lane-0-child",
                        next_turn_index=1,
                        agent_depth=1,
                        root_correlation_id="lane-0-root",
                    ),
                ),
            ),
        ),
        Trajectory(conversation_id="trace_1", start_turn_index=0),
    ]
    strategy, issuer, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=trajectories,
        cache_warmup_requests_per_lane=1,
    )
    issuer.set_turn_admission = MagicMock()

    await strategy.setup_phase()

    admission = issuer.set_turn_admission.call_args.args[0]
    lane_0_first = TurnToSend(
        conversation_id="trace_0",
        x_correlation_id="lane-0-root",
        turn_index=0,
        num_turns=4,
    )
    lane_0_second = TurnToSend(
        conversation_id="trace_0",
        x_correlation_id="lane-0-child",
        root_correlation_id="lane-0-root",
        turn_index=0,
        num_turns=4,
        agent_depth=1,
    )
    lane_1 = TurnToSend(
        conversation_id="trace_1",
        x_correlation_id=trajectories[1].x_correlation_id,
        turn_index=0,
        num_turns=4,
    )
    strategy._correlation_to_lane[lane_0_first.x_correlation_id] = 0
    strategy._correlation_to_lane[lane_0_second.x_correlation_id] = 0
    strategy._correlation_to_lane[lane_1.x_correlation_id] = 1
    strategy._root_to_lane[lane_0_first.effective_root_correlation_id] = 0
    strategy._root_to_lane[lane_1.effective_root_correlation_id] = 1
    strategy._baseline_correlations.update(
        {
            lane_0_first.x_correlation_id,
            lane_0_second.x_correlation_id,
            lane_1.x_correlation_id,
        }
    )
    strategy._baseline_warmup_turns.update(
        {
            (lane_0_first.x_correlation_id, lane_0_first.turn_index),
            (lane_0_second.x_correlation_id, lane_0_second.turn_index),
            (lane_1.x_correlation_id, lane_1.turn_index),
        }
    )

    assert admission(lane_0_first) is TurnAdmission.ADMIT
    assert admission(lane_0_second) is TurnAdmission.ADMIT
    issuer.replay_gate.pause_releases.assert_not_called()
    assert admission(lane_1) is TurnAdmission.ADMIT
    issuer.replay_gate.pause_releases.assert_not_called()
    assert (
        admission(
            TurnToSend(
                conversation_id="trace_0",
                x_correlation_id=lane_0_first.x_correlation_id,
                turn_index=1,
                num_turns=4,
            )
        )
        is TurnAdmission.ADMIT
    )
    issuer.replay_gate.pause_releases.assert_not_called()
    assert (
        admission(
            TurnToSend(
                conversation_id="trace_1",
                x_correlation_id=lane_1.x_correlation_id,
                turn_index=1,
                num_turns=4,
            )
        )
        is TurnAdmission.ADMIT
    )
    issuer.replay_gate.pause_releases.assert_called_once_with()
    assert (
        admission(
            TurnToSend(
                conversation_id="trace_0",
                x_correlation_id=lane_0_first.x_correlation_id,
                turn_index=2,
                num_turns=4,
            )
        )
        is TurnAdmission.DEFER
    )
    assert (
        admission(
            TurnToSend(
                conversation_id="trace_0",
                x_correlation_id=lane_0_second.x_correlation_id,
                root_correlation_id="lane-0-root",
                turn_index=1,
                num_turns=4,
                agent_depth=1,
            )
        )
        is TurnAdmission.DEFER
    )
    assert (
        admission(
            TurnToSend(
                conversation_id="trace_1",
                x_correlation_id=lane_1.x_correlation_id,
                turn_index=1,
                num_turns=4,
            )
        )
        is TurnAdmission.DEFER
    )


@pytest.mark.asyncio
async def test_count_cache_warmup_starts_without_duration_timer():
    trajectory = Trajectory(conversation_id="trace_0", start_turn_index=1)
    strategy, issuer, scheduler, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=[trajectory],
        cache_warmup_requests_per_lane=3,
    )
    issuer.set_turn_admission = MagicMock()

    await strategy.setup_phase()
    await strategy.execute_phase()
    baseline = issuer.issue_credit.await_args_list[0].args[0]
    await strategy.handle_credit_return(
        _make_credit(
            conversation_id="trace_0",
            x_correlation_id=baseline.x_correlation_id,
            turn_index=1,
            num_turns=4,
            phase=CreditPhase.WARMUP,
        )
    )

    pressure = issuer.issue_credit.await_args_list[1].args[0]
    assert pressure.turn_index == 2
    assert pressure.max_tokens_override == _WARMUP_MAX_TOKENS
    issuer.set_max_tokens_override.assert_called_once_with(_WARMUP_MAX_TOKENS)
    scheduler.schedule_later.assert_not_called()


@pytest.mark.asyncio
async def test_cache_warmup_cutoff_stops_issuer_and_persists_next_turn():
    trajectory = Trajectory(conversation_id="trace_0", start_turn_index=1)
    strategy, issuer, _, source = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=[trajectory],
        cache_warmup_duration=10.0,
    )
    cutoff_order: list[str] = []
    issuer.replay_gate.pause_releases.side_effect = lambda: cutoff_order.append(
        "pause_releases"
    )
    issuer.mark_sending_complete = MagicMock(
        side_effect=lambda: cutoff_order.append("mark_sending_complete")
    )

    await strategy.execute_phase()
    baseline = issuer.issue_credit.await_args_list[0].args[0]
    await strategy.handle_credit_return(
        _make_credit(
            conversation_id="trace_0",
            x_correlation_id=baseline.x_correlation_id,
            turn_index=1,
            num_turns=4,
            phase=CreditPhase.WARMUP,
        )
    )
    returned = _make_credit(
        conversation_id="trace_0",
        x_correlation_id=baseline.x_correlation_id,
        turn_index=2,
        num_turns=4,
        phase=CreditPhase.WARMUP,
    )
    strategy.observe_credit_return(returned)

    await strategy._finish_accelerated_warmup()
    await strategy.finalize_phase()

    issuer.mark_sending_complete.assert_called_once_with()
    issuer.replay_gate.pause_releases.assert_called_once_with()
    assert cutoff_order == ["pause_releases", "mark_sending_complete"]
    snapshot = source.trajectories[0].snapshot
    assert snapshot is not None
    assert len(snapshot.states) == 1
    assert snapshot.states[0].next_turn_index == 3
    assert snapshot.states[0].x_correlation_id == baseline.x_correlation_id
    assert snapshot.replay_resume_boundaries == (ReplayResumeBoundary("trace_0", 3),)


def test_cache_warmup_handoff_preserves_full_next_turn_delay() -> None:
    dataset = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(delay_ms=0.0),
                    TurnMetadata(delay_ms=0.0),
                    TurnMetadata(delay_ms=8_000.0),
                ],
            )
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=[Trajectory(conversation_id="trace_0", start_turn_index=0)],
        dataset=dataset,
        cache_warmup_duration=10.0,
    )
    credit = _make_credit(
        conversation_id="trace_0",
        x_correlation_id="root",
        turn_index=1,
        num_turns=3,
        phase=CreditPhase.WARMUP,
    )
    strategy._handoff_credits[credit.x_correlation_id] = credit
    strategy._root_to_lane[credit.effective_root_correlation_id] = 0

    states_by_lane = strategy._build_handoff_states()

    state = states_by_lane[0][0]
    assert state.next_turn_index == 2
    assert state.next_dispatch_offset_ms == pytest.approx(8_000.0)


def test_cache_warmup_handoff_uses_timestamp_fallback_without_per_stream_cap() -> None:
    dataset = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(timestamp_ms=0.0),
                    TurnMetadata(timestamp_ms=1_000.0, api_time_ms=500.0),
                    TurnMetadata(timestamp_ms=6_000.0),
                ],
            )
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=[Trajectory(conversation_id="trace_0", start_turn_index=0)],
        dataset=dataset,
        cache_warmup_duration=10.0,
    )
    credit = _make_credit(
        conversation_id="trace_0",
        x_correlation_id="root",
        turn_index=1,
        num_turns=3,
        phase=CreditPhase.WARMUP,
    )
    strategy._handoff_credits[credit.x_correlation_id] = credit
    strategy._root_to_lane[credit.effective_root_correlation_id] = 0

    states_by_lane = strategy._build_handoff_states()

    # Timestamp fallback gives 6000 - (1000 + 500) = 4500ms. Warmup barrier
    # time does not consume the profiling delay.
    assert states_by_lane[0][0].next_dispatch_offset_ms == pytest.approx(4_500.0)


def test_cache_warmup_handoff_preserves_raw_stream_offsets() -> None:
    """The runtime watchdog does not rewrite handoff offsets."""
    dataset = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[TurnMetadata(delay_ms=0.0), TurnMetadata(delay_ms=820_009.0)],
            ),
            ConversationMetadata(
                conversation_id="trace_0::fa:000",
                turns=[
                    TurnMetadata(delay_ms=0.0),
                    TurnMetadata(delay_ms=9_356_213.0),
                ],
                is_root=False,
                agent_depth=1,
                parent_conversation_id="trace_0",
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=[Trajectory(conversation_id="trace_0", start_turn_index=0)],
        dataset=dataset,
        cache_warmup_requests_per_lane=1,
    )
    root = _make_credit(
        conversation_id="trace_0",
        x_correlation_id="root",
        turn_index=0,
        num_turns=2,
        phase=CreditPhase.WARMUP,
    )
    child = _make_credit(
        conversation_id="trace_0::fa:000",
        x_correlation_id="child",
        turn_index=0,
        num_turns=2,
        phase=CreditPhase.WARMUP,
        agent_depth=1,
        parent_correlation_id="root",
        root_correlation_id="root",
        branch_mode=ConversationBranchMode.SPAWN,
    )
    strategy._handoff_credits = {"root": root, "child": child}
    strategy._root_to_lane["root"] = 0

    states = strategy._build_handoff_states()[0]
    offsets = {
        state.x_correlation_id: state.next_dispatch_offset_ms for state in states
    }

    assert offsets == {
        "root": pytest.approx(820_009.0),
        "child": pytest.approx(9_356_213.0),
    }


def test_cache_warmup_handoff_barrier_wait_does_not_exhaust_delay() -> None:
    dataset = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(delay_ms=0.0),
                    TurnMetadata(delay_ms=0.0),
                    TurnMetadata(delay_ms=2_000.0),
                ],
            )
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=[Trajectory(conversation_id="trace_0", start_turn_index=0)],
        dataset=dataset,
        cache_warmup_duration=10.0,
    )
    credit = _make_credit(
        conversation_id="trace_0",
        x_correlation_id="root",
        turn_index=1,
        num_turns=3,
        phase=CreditPhase.WARMUP,
    )
    strategy._handoff_credits[credit.x_correlation_id] = credit
    strategy._root_to_lane[credit.effective_root_correlation_id] = 0

    states_by_lane = strategy._build_handoff_states()

    assert states_by_lane[0][0].next_dispatch_offset_ms == pytest.approx(2_000.0)


def test_handoff_preserves_completed_streams_absent_from_live_state() -> None:
    strategy, issuer, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=[Trajectory(conversation_id="trace_0", start_turn_index=0)],
        cache_warmup_duration=10.0,
    )
    issuer.replay_gate.completed_prefixes.return_value = (
        ReplayResumeBoundary("trace_0::aux:0", 1),
    )
    live_state = ConversationState(
        conversation_id="trace_0",
        x_correlation_id="root",
        root_correlation_id="root",
        next_turn_index=3,
    )

    boundaries = strategy._build_handoff_replay_boundaries([live_state])

    assert boundaries == (
        ReplayResumeBoundary("trace_0", 3),
        ReplayResumeBoundary("trace_0::aux:0", 1),
    )
    issuer.replay_gate.completed_prefixes.assert_called_once_with("root")


def test_cache_warmup_handoff_preserves_pending_replay_barrier_turns() -> None:
    dataset = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[TurnMetadata(delay_ms=0.0)],
            ),
            ConversationMetadata(
                conversation_id="trace_0::fa:001",
                turns=[
                    TurnMetadata(delay_ms=0.0),
                    TurnMetadata(delay_ms=30_000.0),
                ],
                is_root=False,
                agent_depth=1,
                parent_conversation_id="trace_0",
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    strategy, issuer, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=[Trajectory(conversation_id="trace_0", start_turn_index=0)],
        dataset=dataset,
        cache_warmup_duration=10.0,
    )
    pending_turn = TurnToSend(
        conversation_id="trace_0::fa:001",
        x_correlation_id="child",
        turn_index=1,
        num_turns=2,
        agent_depth=1,
        parent_correlation_id="root",
        root_correlation_id="root",
    )
    issuer.replay_gate.pending_turns_by_root.return_value = {"root": (pending_turn,)}
    strategy._root_to_lane["root"] = 0

    states_by_lane = strategy._build_handoff_states()

    assert len(states_by_lane[0]) == 1
    state = states_by_lane[0][0]
    assert state.conversation_id == "trace_0::fa:001"
    assert state.x_correlation_id == "child"
    assert state.next_turn_index == 1
    assert state.next_dispatch_offset_ms == pytest.approx(30_000.0)
    assert state.agent_depth == 1
    assert state.parent_correlation_id == "root"
    assert state.root_correlation_id == "root"
    assert state.waiting_on_children is False
    issuer.replay_gate.pending_turns_by_root.assert_called_once_with()


def test_cache_warmup_handoff_restores_one_flattened_tree_timeline() -> None:
    """Pending starts and continuations keep their original cross-stream order."""
    dataset = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(timestamp_ms=0.0),
                    TurnMetadata(timestamp_ms=20_000.0),
                    TurnMetadata(timestamp_ms=220_000.0),
                ],
            ),
            ConversationMetadata(
                conversation_id="trace_0::fa:000",
                turns=[
                    TurnMetadata(timestamp_ms=110_000.0),
                    TurnMetadata(timestamp_ms=160_000.0),
                ],
                is_root=False,
                agent_depth=1,
                parent_conversation_id="trace_0",
            ),
            ConversationMetadata(
                conversation_id="trace_0::fa:001",
                turns=[TurnMetadata(timestamp_ms=140_000.0)],
                is_root=False,
                agent_depth=1,
                parent_conversation_id="trace_0",
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    trajectory = Trajectory(
        conversation_id="trace_0",
        start_turn_index=1,
        snapshot=TrajectorySnapshot(
            t_star_ms=10_000.0,
            states=(
                ConversationState(
                    conversation_id="trace_0",
                    x_correlation_id="root",
                    root_correlation_id="root",
                    next_turn_index=1,
                ),
            ),
        ),
    )
    strategy, issuer, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=[trajectory],
        dataset=dataset,
        cache_warmup_requests_per_lane=1,
    )
    strategy._root_to_lane["root"] = 0
    strategy._replay_origin_ms_by_root["root"] = 10_000.0
    strategy._handoff_credits = {
        "root": _make_credit(
            conversation_id="trace_0",
            x_correlation_id="root",
            turn_index=1,
            num_turns=3,
            phase=CreditPhase.WARMUP,
            root_correlation_id="root",
        ),
        "child-a": _make_credit(
            conversation_id="trace_0::fa:000",
            x_correlation_id="child-a",
            turn_index=0,
            num_turns=2,
            phase=CreditPhase.WARMUP,
            agent_depth=1,
            parent_correlation_id="root",
            root_correlation_id="root",
            branch_mode=ConversationBranchMode.SPAWN,
        ),
    }
    issuer.replay_gate.pending_turns_by_root.return_value = {
        "root": (
            TurnToSend(
                conversation_id="trace_0::fa:001",
                x_correlation_id="child-b",
                turn_index=0,
                num_turns=1,
                agent_depth=1,
                parent_correlation_id="root",
                root_correlation_id="root",
                branch_mode=ConversationBranchMode.SPAWN,
            ),
        )
    }

    states = strategy._build_handoff_states()[0]
    by_correlation = {state.x_correlation_id: state for state in states}

    # All offsets are measured from the same sampled t*=10s.  In particular,
    # child-b turn 0 is not reconstructed as a zero-delay request.
    assert {
        correlation_id: state.next_dispatch_offset_ms
        for correlation_id, state in by_correlation.items()
    } == {
        "child-b": pytest.approx(130_000.0),
        "child-a": pytest.approx(150_000.0),
        "root": pytest.approx(210_000.0),
    }
    assert [
        state.x_correlation_id
        for state in sorted(states, key=lambda item: item.next_dispatch_offset_ms)
    ] == ["child-b", "child-a", "root"]


@pytest.mark.asyncio
async def test_recycled_warmup_root_gets_a_fresh_flattened_timeline_origin() -> None:
    dataset = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(timestamp_ms=50_000.0),
                    TurnMetadata(timestamp_ms=95_000.0),
                ],
            )
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    strategy, issuer, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=[Trajectory(conversation_id="trace_0", start_turn_index=0)],
        dataset=dataset,
        cache_warmup_requests_per_lane=1,
    )
    strategy.stop_checker.can_start_new_session.return_value = True

    await strategy._dispatch_recycled_on_lane(0)

    turn = issuer.issue_credit.await_args.args[0]
    assert strategy._replay_origin_ms_by_root[
        turn.effective_root_correlation_id
    ] == pytest.approx(50_000.0)
    assert strategy._handoff_replay_offset_ms(
        turn.effective_root_correlation_id, "trace_0", 1
    ) == pytest.approx(45_000.0)


@pytest.mark.asyncio
async def test_warmup_dispatch_uses_start_turn_index():
    trajectories = [
        Trajectory(conversation_id="trace_0", start_turn_index=0),
        Trajectory(conversation_id="trace_1", start_turn_index=1),
        Trajectory(conversation_id="trace_2", start_turn_index=2),
    ]
    issued_turn_indices: list[int] = []

    async def capture(turn):
        issued_turn_indices.append(turn.turn_index)
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=trajectories,
        turns_per_trace=4,
        issuer=issuer,
    )
    await strategy.setup_phase()
    await strategy.execute_phase()
    assert sorted(issued_turn_indices) == [0, 1, 2]


@pytest.mark.asyncio
async def test_warmup_warms_every_active_session_including_gated_parent():
    """Every session mid-flight at t* is warmed at turn n-1 -- the mid-flight subagent (turn 0) and the gated parent (turn 1) -- both counting toward the warmup barrier."""
    parent_state = ConversationState(
        conversation_id="trace_0",
        x_correlation_id="parent",
        next_turn_index=2,
        agent_depth=0,
        waiting_on_children=True,
        join_target_turn_index=2,
    )
    child_state = ConversationState(
        conversation_id="trace_1",
        x_correlation_id="child",
        next_turn_index=1,  # mid-flight: turn 0 < t*, turn 1 >= t*
        agent_depth=1,
        parent_correlation_id="parent",
        branch_mode=ConversationBranchMode.SPAWN,
    )
    trajectories = [
        Trajectory(
            conversation_id="trace_0",
            start_turn_index=2,
            snapshot=TrajectorySnapshot(
                t_star_ms=0.0,
                states=(parent_state, child_state),
            ),
        )
    ]
    issued = []

    async def capture(turn):
        issued.append(turn)
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    strategy, _, _, src = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=trajectories,
        issuer=issuer,
    )

    await strategy.setup_phase()
    await strategy.execute_phase()

    # Gated parent warmed at turn 1 (n-1); mid-flight child at turn 0 (n-1).
    by_cid = {t.conversation_id: t for t in issued}
    assert set(by_cid) == {"trace_0", "trace_1"}
    assert by_cid["trace_0"].turn_index == 1  # gated parent's last-before-t*
    assert by_cid["trace_1"].turn_index == 0  # mid-flight child's last-before-t*
    assert by_cid["trace_1"].agent_depth == 1
    assert all(t.counts_toward_phase_target for t in issued)
    assert src.warmup_credit_count == 2


@pytest.mark.asyncio
async def test_warmup_spreads_globally_aligned_on_t_star_by_default():
    """By default (spread), warmup aligns globally so every trajectory's t* lands at the same instant: leads of 5s/15s/10s dispatch at offsets max_lead-lead, giving a 10s total spread."""

    # (conversation_id, x_corr, t*, warm_ts) -> lead = t* - warm_ts.
    lanes = [
        ("t_a", "r_a", 5_000.0, 0.0),  # lead 5s
        ("t_b", "r_b", 15_000.0, 0.0),  # lead 15s (furthest before t*)
        ("t_c", "r_c", 10_000.0, 0.0),  # lead 10s
    ]
    convs = [
        ConversationMetadata(
            conversation_id=cid,
            turns=[
                TurnMetadata(timestamp_ms=warm_ts),  # turn 0: warmup (before t*)
                TurnMetadata(timestamp_ms=t_star + 1_000.0),  # turn 1: profiled
            ],
        )
        for cid, _, t_star, warm_ts in lanes
    ]
    ds = DatasetMetadata(
        conversations=convs,
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    trajectories = [
        Trajectory(
            conversation_id=cid,
            start_turn_index=1,
            snapshot=TrajectorySnapshot(
                t_star_ms=t_star,
                states=(
                    ConversationState(
                        conversation_id=cid,
                        x_correlation_id=xc,
                        next_turn_index=1,  # mid-flight: warmup turn = 0
                    ),
                ),
            ),
        )
        for cid, xc, t_star, _ in lanes
    ]
    src = TrajectorySource.__new__(TrajectorySource)
    src._dataset_metadata = ds
    src._dataset_sampler = MagicMock()
    src._metadata_lookup = {c.conversation_id: c for c in ds.conversations}
    src.trajectories = trajectories

    issued: list[str] = []

    async def capture(turn):
        issued.append(turn.x_correlation_id)
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    scheduled: list[tuple[float, object]] = []
    scheduler = MagicMock()
    scheduler.schedule_later.side_effect = (
        lambda delay, coro, **_kwargs: scheduled.append((delay, coro))
    )
    lifecycle = MagicMock()
    lifecycle.is_sending_complete = False

    cfg = MagicMock()
    cfg.phase = CreditPhase.WARMUP
    cfg.concurrency = 3
    cfg.finite_replay = False
    strategy = AgenticReplayStrategy(
        config=cfg,
        conversation_source=src,
        scheduler=scheduler,
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=lifecycle,
    )

    await strategy.setup_phase()
    await strategy.execute_phase()

    # The furthest-before-t* request (r_b, lead 15s) fires immediately at t=0.
    assert issued == ["r_b"]
    # r_c (lead 10s) at 5s; r_a (lead 5s) at 10s. Total spread = 10s.
    delay_by_corr = {}
    for delay, coro in scheduled:
        await coro  # drains -> appends to issued
        delay_by_corr[issued[-1]] = delay
    assert delay_by_corr["r_c"] == pytest.approx(5.0)
    assert delay_by_corr["r_a"] == pytest.approx(10.0)
    assert set(issued) == {"r_a", "r_b", "r_c"}

    # Spread path must NOT mark sending complete early (would refuse the
    # scheduled dispatches); the count path drives completion.
    lifecycle.mark_sending_complete.assert_not_called()


@pytest.mark.asyncio
async def test_warmup_lead_clamped_to_idle_gap_cap():
    """A per-conversation idle exceeding the idle-gap cap is clamped so the warmup spread stays bounded by the cap: a 3h lead clamps to a 60s cap, giving 50s spread against a 10s lane, not ~3h."""
    lanes = [
        ("t_near", "near", 10_000.0, 0.0),  # lead 10s
        ("t_idle", "idle", 10_800_000.0, 0.0),  # lead 3h -> clamps to cap
    ]
    ds = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id=cid,
                turns=[
                    TurnMetadata(timestamp_ms=warm_ts),
                    TurnMetadata(timestamp_ms=t_star + 1_000.0),
                ],
            )
            for cid, _, t_star, warm_ts in lanes
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    trajectories = [
        Trajectory(
            conversation_id=cid,
            start_turn_index=1,
            snapshot=TrajectorySnapshot(
                t_star_ms=t_star,
                states=(
                    ConversationState(
                        conversation_id=cid, x_correlation_id=xc, next_turn_index=1
                    ),
                ),
            ),
        )
        for cid, xc, t_star, _ in lanes
    ]
    src = TrajectorySource.__new__(TrajectorySource)
    src._dataset_metadata = ds
    src._dataset_sampler = MagicMock()
    src._metadata_lookup = {c.conversation_id: c for c in ds.conversations}
    src.trajectories = trajectories

    issued: list[str] = []

    async def capture(turn):
        issued.append(turn.x_correlation_id)
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    scheduled: list[float] = []
    scheduler = MagicMock()
    scheduler.schedule_later.side_effect = lambda d, c, **_kwargs: scheduled.append(d)
    lifecycle = MagicMock()
    lifecycle.is_sending_complete = False

    cfg = MagicMock()
    cfg.phase = CreditPhase.WARMUP
    cfg.concurrency = 2
    cfg.finite_replay = False
    strategy = AgenticReplayStrategy(
        config=cfg,
        conversation_source=src,
        scheduler=scheduler,
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=lifecycle,
    )
    # Warmup priming honors the separate global system-idle guard.
    strategy._system_idle_gap_cap_seconds = 60.0

    await strategy.setup_phase()
    await strategy.execute_phase()

    # idle lane's lead clamped 10800s -> 60s, so it is furthest-before-t* and
    # fires at 0; near lane (lead 10s) fires (60 - 10) = 50s later.
    assert issued == ["idle"]
    assert scheduled == [pytest.approx(50.0)]


@pytest.mark.asyncio
async def test_warmup_skips_pending_start_child():
    """A child whose recorded first request is after t* is not warmed (the server had not seen the stream at the snapshot instant), and ``warmup_credit_count`` agrees with the dispatch loop."""
    root_state = ConversationState(
        conversation_id="trace_0",
        x_correlation_id="root",
        next_turn_index=1,
        agent_depth=0,
    )
    pending_child = ConversationState(
        conversation_id="trace_0::sa:a",
        x_correlation_id="kid",
        next_turn_index=0,
        next_dispatch_offset_ms=76_000.0,
        agent_depth=1,
        parent_correlation_id="root",
        branch_id="b0",
        branch_mode=ConversationBranchMode.SPAWN,
    )
    trajectories = [
        Trajectory(
            conversation_id="trace_0",
            start_turn_index=1,
            snapshot=TrajectorySnapshot(
                t_star_ms=10_000.0,
                states=(root_state, pending_child),
            ),
        )
    ]
    issued = []

    async def capture(turn):
        issued.append(turn)
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    strategy, _, _, src = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=trajectories,
        issuer=issuer,
    )

    await strategy.setup_phase()
    await strategy.execute_phase()

    assert [t.conversation_id for t in issued] == ["trace_0"]
    assert src.warmup_credit_count == 1


@pytest.mark.asyncio
async def test_warmup_handle_credit_return_is_noop():
    """In WARMUP, handle_credit_return must not dispatch follow-up turns."""
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    strategy, issuer, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP, trajectories=trajectories, turns_per_trace=4
    )
    await strategy.setup_phase()
    issuer.issue_credit.reset_mock()

    credit = _make_credit(
        conversation_id="trace_0",
        turn_index=0,
        num_turns=4,
        phase=CreditPhase.WARMUP,
    )
    await strategy.handle_credit_return(credit)

    assert issuer.issue_credit.await_count == 0


def test_report_warmup_failures_raises_when_failures_present():
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    strategy, *_ = _make_strategy(phase=CreditPhase.WARMUP, trajectories=trajectories)
    strategy.record_warmup_failure("trace_0")
    strategy.record_warmup_failure("trace_3")
    with pytest.raises(TrajectoryWarmupFailedError) as exc_info:
        strategy.report_warmup_failures()
    assert exc_info.value.failed_trace_ids == ["trace_0", "trace_3"]


def test_report_warmup_failures_silent_when_no_failures():
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    strategy, *_ = _make_strategy(phase=CreditPhase.WARMUP, trajectories=trajectories)
    strategy.report_warmup_failures()  # must not raise


# PROFILING phase: setup_phase + execute_phase


@pytest.mark.asyncio
async def test_profiling_recycle_cycles_full_root_pool_in_sampler_order():
    """PROFILING recycle draws roots from the dataset sampler, cycling the full root pool in dataset order then wrapping, so every root is reused equally."""
    trajectories = [
        Trajectory(conversation_id="trace_0", start_turn_index=0),
        Trajectory(conversation_id="trace_2", start_turn_index=1),
    ]
    issued: list[str] = []

    async def capture(turn):
        issued.append(turn.conversation_id)
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        num_traces=5,  # trace_0..trace_4
        issuer=issuer,
    )
    strategy.stop_checker.can_start_new_session.return_value = True
    await strategy.setup_phase()

    for _ in range(10):
        await strategy._dispatch_recycled_on_lane(0)

    # Two full round-robin passes over the 5 roots, in dataset order.
    assert issued == ["trace_0", "trace_1", "trace_2", "trace_3", "trace_4"] * 2


@pytest.mark.asyncio
async def test_profiling_phase_resumes_trajectory_at_k_plus_one():
    trajectories = [
        Trajectory(conversation_id="trace_0", start_turn_index=0),  # resume at 1
        Trajectory(conversation_id="trace_1", start_turn_index=2),  # resume at 3
    ]
    captured: list[tuple[str, int]] = []

    async def capture(turn):
        captured.append((turn.conversation_id, turn.turn_index))
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        turns_per_trace=5,
        issuer=issuer,
    )
    await strategy.setup_phase()
    await strategy.execute_phase()

    assert sorted(captured) == [("trace_0", 1), ("trace_1", 3)]


@pytest.mark.asyncio
async def test_profiling_snapshot_dispatches_inflight_child_and_seeds_join():
    ds = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(timestamp_ms=0.0),
                    TurnMetadata(timestamp_ms=12000.0),
                    TurnMetadata(timestamp_ms=20000.0),
                ],
            ),
            ConversationMetadata(
                conversation_id="trace_0::sa:0",
                turns=[
                    TurnMetadata(timestamp_ms=13000.0),
                    TurnMetadata(timestamp_ms=14000.0),
                    TurnMetadata(timestamp_ms=16000.0, delay_ms=2000.0),
                ],
                is_root=False,
                agent_depth=1,
                parent_conversation_id="trace_0",
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    parent_state = ConversationState(
        conversation_id="trace_0",
        x_correlation_id="parent",
        next_turn_index=2,
        next_dispatch_offset_ms=181_430.0,
        agent_depth=0,
        waiting_on_children=True,
        join_target_turn_index=2,
    )
    child_state = ConversationState(
        conversation_id="trace_0::sa:0",
        x_correlation_id="child",
        next_turn_index=1,
        next_dispatch_offset_ms=0.0,
        agent_depth=1,
        parent_correlation_id="parent",
        join_target_turn_index=2,
        branch_id="b0",
        branch_mode=ConversationBranchMode.SPAWN,
    )
    trajectory = Trajectory(
        conversation_id="trace_0",
        start_turn_index=2,
        snapshot=TrajectorySnapshot(
            t_star_ms=13500.0,
            states=(parent_state, child_state),
        ),
    )
    src = TrajectorySource.__new__(TrajectorySource)
    src._dataset_metadata = ds
    src._dataset_sampler = MagicMock()
    src._metadata_lookup = {c.conversation_id: c for c in ds.conversations}
    src.trajectories = [trajectory]

    issued: list[tuple[str, int, int, str, str | None]] = []

    async def capture(turn):
        issued.append(
            (
                turn.conversation_id,
                turn.turn_index,
                turn.agent_depth,
                turn.x_correlation_id,
                turn.parent_correlation_id,
            )
        )
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    issuer.dispatch_child_turn.side_effect = _issued_child(capture)
    scheduler = MagicMock()
    scheduler.schedule_later.side_effect = (
        lambda _delay, coro, **_kwargs: asyncio.create_task(coro)
    )
    branch_orchestrator = MagicMock()

    cfg = MagicMock()
    cfg.phase = CreditPhase.PROFILING
    cfg.concurrency = 1
    cfg.finite_replay = False
    strategy = AgenticReplayStrategy(
        config=cfg,
        conversation_source=src,
        scheduler=scheduler,
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=MagicMock(),
        branch_orchestrator=branch_orchestrator,
    )
    strategy._burst_phase_starts = True  # exercise the burst (T0-normalize) path

    await strategy.setup_phase()
    await strategy.execute_phase()

    branch_orchestrator.seed_snapshot.assert_called_once()
    # Child is the only dispatchable stream -> it anchors T0 and fires
    # immediately (no schedule), profiling its own next_turn_index = 1
    # (turn 0 was warmed during WARMUP).
    scheduler.schedule_later.assert_not_called()
    assert issued == [
        (
            "trace_0::sa:0",
            1,
            1,
            "child",
            branch_orchestrator.seed_snapshot.call_args.args[0][
                1
            ].parent_correlation_id,
        )
    ]
    seeded_states = branch_orchestrator.seed_snapshot.call_args.args[0]
    assert seeded_states[0].x_correlation_id == "parent"
    assert seeded_states[1].x_correlation_id == "child"
    assert seeded_states[0].waiting_on_children is True
    assert seeded_states[1].parent_correlation_id == seeded_states[0].x_correlation_id
    assert branch_orchestrator.seed_snapshot.call_args.kwargs[
        "join_release_delays_ms"
    ] == {"parent": pytest.approx(181_430.0)}


def _burst_two_child_snapshot_source() -> TrajectorySource:
    """Gated parent whose two SPAWN children are 20s and 95s past t*."""
    ds = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(timestamp_ms=0.0),
                    TurnMetadata(timestamp_ms=12_000.0),
                    TurnMetadata(timestamp_ms=200_000.0),
                ],
            ),
            ConversationMetadata(
                conversation_id="trace_0::sa:a:fa:000",
                turns=[TurnMetadata(timestamp_ms=33_000.0)],
                is_root=False,
                agent_depth=1,
                parent_conversation_id="trace_0",
            ),
            ConversationMetadata(
                conversation_id="trace_0::sa:a:fa:001",
                turns=[TurnMetadata(timestamp_ms=108_000.0)],
                is_root=False,
                agent_depth=1,
                parent_conversation_id="trace_0",
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    parent_state = ConversationState(
        conversation_id="trace_0",
        x_correlation_id="parent",
        next_turn_index=2,
        agent_depth=0,
        waiting_on_children=True,
        join_target_turn_index=2,
    )
    # t* = 13_000: child A first request 20s out, child B 95s out.
    child_a = ConversationState(
        conversation_id="trace_0::sa:a:fa:000",
        x_correlation_id="kid-a",
        next_turn_index=0,
        next_dispatch_offset_ms=20_000.0,
        agent_depth=1,
        parent_correlation_id="parent",
        join_target_turn_index=2,
        branch_id="b0",
        branch_mode=ConversationBranchMode.SPAWN,
    )
    child_b = ConversationState(
        conversation_id="trace_0::sa:a:fa:001",
        x_correlation_id="kid-b",
        next_turn_index=0,
        next_dispatch_offset_ms=95_000.0,
        agent_depth=1,
        parent_correlation_id="parent",
        join_target_turn_index=2,
        branch_id="b0",
        branch_mode=ConversationBranchMode.SPAWN,
    )
    trajectory = Trajectory(
        conversation_id="trace_0",
        start_turn_index=2,
        snapshot=TrajectorySnapshot(
            t_star_ms=13_000.0,
            states=(parent_state, child_a, child_b),
        ),
    )
    src = TrajectorySource.__new__(TrajectorySource)
    src._dataset_metadata = ds
    src._dataset_sampler = MagicMock()
    src._metadata_lookup = {c.conversation_id: c for c in ds.conversations}
    src.trajectories = [trajectory]
    return src


@pytest.mark.asyncio
async def test_profiling_burst_normalizes_offsets_first_request_fires_at_zero():
    """With --burst-phase-starts, profiling anchors the earliest post-t* request at time 0 and preserves relative offsets: children at 20s/95s fire immediately and 75s later, while the gated parent is not dispatched."""
    src = _burst_two_child_snapshot_source()

    issued: list[tuple[str, int]] = []

    async def capture(turn):
        issued.append((turn.conversation_id, turn.turn_index))
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    issuer.dispatch_child_turn.side_effect = _issued_child(capture)
    scheduled: list[tuple[float, object]] = []

    def fake_schedule_later(delay, coro, **_kwargs):
        scheduled.append((delay, coro))

    scheduler = MagicMock()
    scheduler.schedule_later.side_effect = fake_schedule_later
    branch_orchestrator = MagicMock()

    cfg = MagicMock()
    cfg.phase = CreditPhase.PROFILING
    cfg.concurrency = 1
    cfg.finite_replay = False
    strategy = AgenticReplayStrategy(
        config=cfg,
        conversation_source=src,
        scheduler=scheduler,
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=MagicMock(),
        branch_orchestrator=branch_orchestrator,
    )
    strategy._burst_phase_starts = True  # exercise the burst (T0-normalize) path

    await strategy.setup_phase()
    await strategy.execute_phase()

    # Earliest child (T0 anchor) fires immediately; parent gated (not sent).
    assert issued == [("trace_0::sa:a:fa:000", 0)]
    # Later child scheduled 75s in (95s - 20s recorded gap).
    assert [delay for delay, _ in scheduled] == [pytest.approx(75.0)]
    for _, coro in scheduled:
        await coro
    assert issued == [("trace_0::sa:a:fa:000", 0), ("trace_0::sa:a:fa:001", 0)]

    # All three states seeded; parent stays gated until both children drain.
    seeded_states = branch_orchestrator.seed_snapshot.call_args.args[0]
    assert [s.x_correlation_id for s in seeded_states] == ["parent", "kid-a", "kid-b"]
    assert seeded_states[0].waiting_on_children is True


@pytest.mark.asyncio
async def test_profiling_snapshot_child_refusal_drains_join():
    """A refused snapshot-seeded child, immediate or delayed, is reported stopped so the gated parent's join drains instead of waiting out the grace period."""
    issuer = AsyncMock()
    issuer.dispatch_child_turn.return_value = ChildDispatchResult.REJECTED
    scheduled: list[object] = []
    scheduler = MagicMock()
    scheduler.schedule_later.side_effect = (
        lambda _delay, coro, **_kwargs: scheduled.append(coro)
    )
    branch_orchestrator = MagicMock()
    branch_orchestrator.on_child_stopped = AsyncMock()
    branch_orchestrator.try_claim_parked_child_turn.return_value = True
    cfg = MagicMock()
    cfg.phase = CreditPhase.PROFILING
    cfg.concurrency = 1
    cfg.finite_replay = False
    strategy = AgenticReplayStrategy(
        config=cfg,
        conversation_source=_burst_two_child_snapshot_source(),
        scheduler=scheduler,
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=MagicMock(),
        branch_orchestrator=branch_orchestrator,
    )
    strategy._burst_phase_starts = True

    await strategy.setup_phase()
    await strategy.execute_phase()
    assert [
        c.args[0] for c in branch_orchestrator.on_child_stopped.await_args_list
    ] == ["kid-a"]

    for coro in scheduled:
        await coro

    issuer.issue_credit.assert_not_awaited()
    assert [
        c.args[0] for c in branch_orchestrator.on_child_stopped.await_args_list
    ] == [
        "kid-a",
        "kid-b",
    ]


@pytest.mark.asyncio
async def test_profiling_global_anchor_preserves_subagent_spacing():
    """One phase anchor shifts 100s/130s/220s to 0s/30s/120s."""
    ds = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(timestamp_ms=0.0),
                    TurnMetadata(timestamp_ms=12_000.0),
                    TurnMetadata(timestamp_ms=300_000.0),
                ],
            ),
            *(
                ConversationMetadata(
                    conversation_id=cid,
                    turns=[TurnMetadata(timestamp_ms=offset + 13_000.0)],
                    is_root=False,
                    agent_depth=1,
                    parent_conversation_id="trace_0",
                )
                for cid, offset in (
                    ("trace_0::sa:a:fa:000", 100_000.0),
                    ("trace_0::sa:a:fa:001", 130_000.0),
                    ("trace_0::sa:a:fa:002", 220_000.0),
                )
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    parent_state = ConversationState(
        conversation_id="trace_0",
        x_correlation_id="parent",
        next_turn_index=2,
        agent_depth=0,
        waiting_on_children=True,
        join_target_turn_index=2,
    )
    children = [
        ConversationState(
            conversation_id=cid,
            x_correlation_id=xc,
            next_turn_index=0,
            next_dispatch_offset_ms=offset,
            agent_depth=1,
            parent_correlation_id="parent",
            join_target_turn_index=2,
            branch_id="b0",
            branch_mode=ConversationBranchMode.SPAWN,
        )
        for xc, cid, offset in (
            ("kid-a", "trace_0::sa:a:fa:000", 100_000.0),
            ("kid-b", "trace_0::sa:a:fa:001", 130_000.0),
            ("kid-c", "trace_0::sa:a:fa:002", 220_000.0),
        )
    ]
    trajectory = Trajectory(
        conversation_id="trace_0",
        start_turn_index=2,
        snapshot=TrajectorySnapshot(
            t_star_ms=13_000.0,
            states=(parent_state, *children),
        ),
    )
    src = TrajectorySource.__new__(TrajectorySource)
    src._dataset_metadata = ds
    src._dataset_sampler = MagicMock()
    src._metadata_lookup = {c.conversation_id: c for c in ds.conversations}
    src.trajectories = [trajectory]

    issued: list[str] = []

    async def capture(turn):
        issued.append(turn.conversation_id)
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    issuer.dispatch_child_turn.side_effect = _issued_child(capture)
    scheduled: list[tuple[float, object]] = []
    scheduler = MagicMock()
    scheduler.schedule_later.side_effect = (
        lambda delay, coro, **_kwargs: scheduled.append((delay, coro))
    )

    cfg = MagicMock()
    cfg.phase = CreditPhase.PROFILING
    cfg.concurrency = 1
    cfg.finite_replay = False
    strategy = AgenticReplayStrategy(
        config=cfg,
        conversation_source=src,
        scheduler=scheduler,
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=MagicMock(),
        branch_orchestrator=MagicMock(),
    )
    await strategy.setup_phase()
    await strategy.execute_phase()

    assert issued == ["trace_0::sa:a:fa:000"]
    assert [delay for delay, _ in scheduled] == [
        pytest.approx(30.0),
        pytest.approx(120.0),
    ]
    for _, coro in scheduled:
        await coro
    assert issued == [
        "trace_0::sa:a:fa:000",
        "trace_0::sa:a:fa:001",
        "trace_0::sa:a:fa:002",
    ]


def test_profiling_spread_reports_first_request_per_trajectory_not_all_streams():
    """The logged PROFILING spread is the ramp-in window of each trajectory's FIRST request, not the full span of every stream, so a late subagent (root offsets 0/10s -> 10s spread) does not inflate it."""

    def _traj(cid: str, offsets: list[float]) -> Trajectory:
        states = tuple(
            ConversationState(
                conversation_id=f"{cid}:s{i}",
                x_correlation_id=f"{cid}-{i}",
                next_turn_index=0,
                next_dispatch_offset_ms=off,
                waiting_on_children=False,
            )
            for i, off in enumerate(offsets)
        )
        return Trajectory(
            conversation_id=cid,
            start_turn_index=0,
            snapshot=TrajectorySnapshot(t_star_ms=0.0, states=states),
        )

    src = TrajectorySource.__new__(TrajectorySource)
    src.trajectories = [
        _traj("t0", [0.0, 5_000_000.0]),
        _traj("t1", [10_000.0, 8_000_000.0]),
    ]
    strategy = AgenticReplayStrategy.__new__(AgenticReplayStrategy)
    strategy.conversation_source = src
    strategy._burst_phase_starts = False
    assert strategy._profiling_spread_seconds() == pytest.approx(10.0)

    # Runtime idle enforcement does not rewrite phase-start scheduling.
    src.trajectories.append(_traj("t2", [200_000.0, 9_000_000.0]))
    assert strategy._profiling_spread_seconds() == pytest.approx(200.0)


@pytest.mark.asyncio
async def test_profiling_globally_anchors_earliest_request_preserving_spacing():
    """Offsets 30s/60s become 0s/30s under one phase-wide anchor."""
    ds = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[TurnMetadata(timestamp_ms=30_000.0)],
            ),
            ConversationMetadata(
                conversation_id="trace_1",
                turns=[TurnMetadata(timestamp_ms=60_000.0)],
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    trajectories = [
        Trajectory(
            conversation_id=conversation_id,
            start_turn_index=0,
            snapshot=TrajectorySnapshot(
                t_star_ms=0.0,
                states=(
                    ConversationState(
                        conversation_id=conversation_id,
                        x_correlation_id=correlation_id,
                        next_turn_index=0,
                        next_dispatch_offset_ms=offset_ms,
                    ),
                ),
            ),
        )
        for conversation_id, correlation_id, offset_ms in (
            ("trace_0", "root-0", 30_000.0),
            ("trace_1", "root-1", 60_000.0),
        )
    ]
    src = TrajectorySource.__new__(TrajectorySource)
    src._dataset_metadata = ds
    src._dataset_sampler = MagicMock()
    src._metadata_lookup = {c.conversation_id: c for c in ds.conversations}
    src.trajectories = trajectories

    issued: list[tuple[str, int]] = []

    async def capture(turn):
        issued.append((turn.conversation_id, turn.turn_index))
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    scheduled: list[tuple[float, object]] = []
    scheduler = MagicMock()
    scheduler.schedule_later.side_effect = (
        lambda delay, coro, **_kwargs: scheduled.append((delay, coro))
    )

    cfg = MagicMock()
    cfg.phase = CreditPhase.PROFILING
    cfg.concurrency = 2
    cfg.finite_replay = False
    strategy = AgenticReplayStrategy(
        config=cfg,
        conversation_source=src,
        scheduler=scheduler,
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=MagicMock(),
    )

    await strategy.setup_phase()
    await strategy.execute_phase()

    assert issued == [("trace_0", 0)]
    assert [delay for delay, _ in scheduled] == [pytest.approx(30.0)]
    for _, coro in scheduled:
        await coro
    assert issued == [("trace_0", 0), ("trace_1", 0)]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("cap_seconds", "expected_delays"),
    [
        param(300.0, [100.0, 200.0], id="finite-cap-staggers"),
        param(math.inf, [30.0, 870.0], id="inf-cap-keeps-recorded-spacing"),
        param(1e308, [30.0, 870.0], id="cap-overflowing-ms-keeps-recorded-spacing"),
    ],
)  # fmt: skip
async def test_profiling_staggers_first_requests_evenly_across_the_idle_cap(
    cap_seconds: float, expected_delays: list[float]
):
    """With a 300s per-trace idle cap, first requests recorded 30s/60s/900s apart fire at 0s/100s/200s: evenly across the cap, in recorded order, instead of the 900s lane being released by the cap at 300s. An infinite cap never releases a lane, so lanes keep their recorded spacing (0s/30s/870s) and every lane still fires; so does a finite cap too large to convert to milliseconds, which would otherwise produce NaN anchors."""
    lanes = (("trace_0", 30_000.0), ("trace_1", 60_000.0), ("trace_2", 900_000.0))
    ds = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id=conversation_id,
                turns=[TurnMetadata(timestamp_ms=offset_ms)],
            )
            for conversation_id, offset_ms in lanes
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    src = TrajectorySource.__new__(TrajectorySource)
    src._dataset_metadata = ds
    src._dataset_sampler = MagicMock()
    src._metadata_lookup = {c.conversation_id: c for c in ds.conversations}
    src.trajectories = [
        Trajectory(
            conversation_id=conversation_id,
            start_turn_index=0,
            snapshot=TrajectorySnapshot(
                t_star_ms=0.0,
                states=(
                    ConversationState(
                        conversation_id=conversation_id,
                        x_correlation_id=f"root-{conversation_id}",
                        next_turn_index=0,
                        next_dispatch_offset_ms=offset_ms,
                    ),
                ),
            ),
        )
        for conversation_id, offset_ms in lanes
    ]

    issued: list[str] = []

    async def capture(turn):
        issued.append(turn.conversation_id)
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    scheduled: list[tuple[float, object]] = []
    scheduler = MagicMock()
    scheduler.schedule_later.side_effect = (
        lambda delay, coro, **_kwargs: scheduled.append((delay, coro))
    )
    cfg = MagicMock()
    cfg.phase = CreditPhase.PROFILING
    cfg.concurrency = len(lanes)
    cfg.finite_replay = False
    strategy = AgenticReplayStrategy(
        config=cfg,
        conversation_source=src,
        scheduler=scheduler,
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=MagicMock(),
    )
    strategy._trace_idle_gap_cap_seconds = cap_seconds

    await strategy.setup_phase()
    await strategy.execute_phase()

    assert issued == ["trace_0"]
    assert [delay for delay, _ in scheduled] == [
        pytest.approx(delay) for delay in expected_delays
    ]
    for _, coro in scheduled:
        await coro
    assert issued == ["trace_0", "trace_1", "trace_2"]


def _stagger_strategy(
    lanes: list[tuple[str, list[tuple[float, bool]] | None]],
    cap_seconds: float = 300.0,
    burst: bool = False,
) -> AgenticReplayStrategy:
    """Strategy whose lanes carry the given (offset_ms, waiting_on_children) snapshot states; None means no snapshot."""
    ds = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id=conversation_id,
                turns=[TurnMetadata(timestamp_ms=0.0)],
            )
            for conversation_id, _ in lanes
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    src = TrajectorySource.__new__(TrajectorySource)
    src._dataset_metadata = ds
    src._dataset_sampler = MagicMock()
    src._metadata_lookup = {c.conversation_id: c for c in ds.conversations}
    src.trajectories = [
        Trajectory(
            conversation_id=conversation_id,
            start_turn_index=0,
            snapshot=None
            if states is None
            else TrajectorySnapshot(
                t_star_ms=0.0,
                states=tuple(
                    ConversationState(
                        conversation_id=conversation_id,
                        x_correlation_id=f"root-{conversation_id}-{i}",
                        next_turn_index=0,
                        next_dispatch_offset_ms=offset_ms,
                        waiting_on_children=gated,
                    )
                    for i, (offset_ms, gated) in enumerate(states)
                ),
            ),
        )
        for conversation_id, states in lanes
    ]
    cfg = MagicMock()
    cfg.phase = CreditPhase.PROFILING
    cfg.concurrency = len(lanes)
    cfg.finite_replay = False
    strategy = AgenticReplayStrategy(
        config=cfg,
        conversation_source=src,
        scheduler=MagicMock(),
        stop_checker=MagicMock(),
        credit_issuer=AsyncMock(),
        lifecycle=MagicMock(),
    )
    strategy._trace_idle_gap_cap_seconds = cap_seconds
    strategy._burst_phase_starts = burst
    return strategy


@pytest.mark.parametrize(
    ("lanes", "burst", "expected"),
    [
        param(
            [("t0", [(900_000.0, False)]), ("t1", [(30_000.0, False)]), ("t2", [(60_000.0, False)])],
            False,
            {1: 30_000.0, 2: -40_000.0, 0: 700_000.0},
            id="ranks-by-recorded-offset-not-lane-index",
        ),
        param(
            [("t0", [(50_000.0, False), (500_000.0, False), (10_000.0, True)]), ("t1", [(80_000.0, False)])],
            False,
            {0: 50_000.0, 1: -70_000.0},
            id="lane-first-offset-is-earliest-dispatchable-stream",
        ),
        param(
            [("t0", [(30_000.0, False)]), ("t1", None), ("t2", [(60_000.0, False)])],
            False,
            {0: 30_000.0, 2: -90_000.0},
            id="step-counts-only-anchored-lanes",
        ),
        param(
            [("t0", None), ("t1", None)],
            False,
            {},
            id="no-snapshots-no-anchors",
        ),
        param(
            [("t0", [(900_000.0, False)]), ("t1", [(30_000.0, False)])],
            True,
            {},
            id="burst-phase-starts-no-anchors",
        ),
    ],
)  # fmt: skip
def test_staggered_lane_anchors(
    lanes: list[tuple[str, list[tuple[float, bool]] | None]],
    burst: bool,
    expected: dict[int, float],
):
    """Per-lane anchors under a 300s cap: lane k in recorded order fires k*cap/N after phase zero, where a lane's first offset is its earliest stream not gated on children, N counts only lanes with a dispatchable snapshot, and burst mode or no snapshot yields no anchors."""
    strategy = _stagger_strategy(lanes, burst=burst)
    assert strategy._staggered_lane_t0_offsets_ms() == pytest.approx(expected)


@pytest.mark.asyncio
async def test_profiling_gated_parent_not_dispatched_child_profiles():
    """A parent gated on a child join at t* is not dispatched in PROFILING: its join is seeded, the blocking child profiles its remaining turns, and the gate stays registered through the warmup barrier."""
    ds = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(timestamp_ms=0.0),
                    TurnMetadata(timestamp_ms=12_000.0),
                    TurnMetadata(timestamp_ms=20_000.0),
                ],
            ),
            ConversationMetadata(
                conversation_id="trace_0::sa:0",
                turns=[
                    TurnMetadata(timestamp_ms=13_000.0),
                    TurnMetadata(timestamp_ms=14_000.0),
                ],
                is_root=False,
                agent_depth=1,
                parent_conversation_id="trace_0",
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    parent_state = ConversationState(
        conversation_id="trace_0",
        x_correlation_id="parent",
        next_turn_index=2,
        waiting_on_children=True,
        join_target_turn_index=2,
    )
    child_state = ConversationState(
        conversation_id="trace_0::sa:0",
        x_correlation_id="child",
        next_turn_index=1,  # turn 0 < t*, turn 1 >= t*
        next_dispatch_offset_ms=500.0,
        agent_depth=1,
        parent_correlation_id="parent",
        join_target_turn_index=2,
        branch_id="b0",
        branch_mode=ConversationBranchMode.SPAWN,
    )
    trajectory = Trajectory(
        conversation_id="trace_0",
        start_turn_index=2,
        snapshot=TrajectorySnapshot(
            t_star_ms=13_500.0,
            states=(parent_state, child_state),
        ),
    )
    src = TrajectorySource.__new__(TrajectorySource)
    src._dataset_metadata = ds
    src._dataset_sampler = MagicMock()
    src._metadata_lookup = {c.conversation_id: c for c in ds.conversations}
    src.trajectories = [trajectory]

    issued: list[tuple[str, int]] = []

    async def capture(turn):
        issued.append((turn.conversation_id, turn.turn_index))
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    issuer.dispatch_child_turn.side_effect = _issued_child(capture)
    branch_orchestrator = MagicMock()

    cfg = MagicMock()
    cfg.phase = CreditPhase.PROFILING
    cfg.concurrency = 1
    cfg.finite_replay = False
    strategy = AgenticReplayStrategy(
        config=cfg,
        conversation_source=src,
        scheduler=MagicMock(),
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=MagicMock(),
        branch_orchestrator=branch_orchestrator,
    )
    strategy._burst_phase_starts = True  # exercise the burst (T0-normalize) path

    await strategy.setup_phase()
    await strategy.execute_phase()

    # Only the child dispatches (its own next_turn_index = 1); parent gated.
    assert issued == [("trace_0::sa:0", 1)]
    seeded_states = branch_orchestrator.seed_snapshot.call_args.args[0]
    by_corr = {s.x_correlation_id: s for s in seeded_states}
    assert by_corr["parent"].waiting_on_children is True
    assert by_corr["parent"].join_target_turn_index == 2
    assert by_corr["child"].next_turn_index == 1


@pytest.mark.asyncio
async def test_profiling_single_turn_root_profiles_its_own_turn_zero():
    """A single-turn root sampled at t* == its turn-0 timestamp (n == 0) has
    nothing to warm, so PROFILING measures its own turn 0 rather than
    warming-and-discarding it and recycling.

    The dispatched credit carries the snapshot's own x_correlation_id (the
    session continues from the snapshot, not a fresh recycle); recycling
    happens later on the turn's completion via handle_credit_return.
    """
    ds = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[TurnMetadata(timestamp_ms=0.0)],
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    trajectory = Trajectory(
        conversation_id="trace_0",
        start_turn_index=0,
        snapshot=TrajectorySnapshot(
            t_star_ms=0.0,
            states=(
                ConversationState(
                    conversation_id="trace_0",
                    x_correlation_id="snap-root",
                    next_turn_index=0,
                ),
            ),
        ),
    )
    src = TrajectorySource.__new__(TrajectorySource)
    src._dataset_metadata = ds
    src._dataset_sampler = MagicMock()
    src._metadata_lookup = {c.conversation_id: c for c in ds.conversations}
    src.trajectories = [trajectory]
    issued = []

    async def capture(turn):
        issued.append(turn)
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    cfg = MagicMock()
    cfg.phase = CreditPhase.PROFILING
    cfg.finite_replay = False
    strategy = AgenticReplayStrategy(
        config=cfg,
        conversation_source=src,
        scheduler=MagicMock(),
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=MagicMock(),
    )

    await strategy.setup_phase()
    await strategy.execute_phase()

    assert len(issued) == 1
    assert issued[0].conversation_id == "trace_0"
    assert issued[0].turn_index == 0
    assert issued[0].x_correlation_id == "snap-root"


@pytest.mark.asyncio
async def test_single_turn_root_snapshot_dispatches_are_concurrent_not_serial():
    """Profiling startup must burst at t=0, not serialize: the per-lane gather keeps all N first dispatches concurrent rather than blocking the Kth until the (K-1)th completes."""
    N = 3
    # N single-turn traces sampled at t* == turn-0 ts (n == 0): each profiles
    # its own turn 0 immediately (nothing to warm), so all N first dispatches
    # should reach the issuer concurrently via the per-lane gather.
    trajectories = [
        Trajectory(
            conversation_id=f"trace_{i}",
            start_turn_index=0,
            snapshot=TrajectorySnapshot(
                t_star_ms=0.0,
                states=(
                    ConversationState(
                        conversation_id=f"trace_{i}",
                        x_correlation_id=f"warmed-{i}",
                        next_turn_index=0,
                    ),
                ),
            ),
        )
        for i in range(N)
    ]

    # Gate that blocks each recycled credit until we release it. in_flight
    # counts issue_credit calls simultaneously blocked at the gate - if
    # serial only 1 is ever in-flight, if concurrent all N are.
    gate = asyncio.Event()
    in_flight = 0
    captured: list = []

    async def gated_issue_credit(turn):
        nonlocal in_flight
        in_flight += 1
        captured.append(turn)
        await gate.wait()
        in_flight -= 1
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = gated_issue_credit
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        num_traces=N,
        turns_per_trace=1,
        issuer=issuer,
    )

    await strategy.setup_phase()
    task = asyncio.create_task(strategy.execute_phase())

    # Pump the event loop enough times for all concurrent dispatches to reach
    # the gate. With the serial bug only 1 will be in-flight; with the fix
    # all N will be blocked at gate.wait() simultaneously.
    for _ in range(N + 4):
        await asyncio.sleep(0)

    concurrent_at_gate = in_flight
    gate.set()
    await asyncio.wait_for(task, timeout=5.0)

    assert concurrent_at_gate == N, (
        f"Expected {N} recycled credits in-flight simultaneously at profiling "
        f"startup, but only {concurrent_at_gate} were. Terminal-root recycles "
        "appear to be dispatched serially, blocking the startup loop."
    )
    # Exactly one recycled turn-0 session per lane, each a distinct session -
    # N-at-the-gate must not be satisfiable by the wrong N credits.
    assert issuer.issue_credit.await_count == N
    assert all(turn.turn_index == 0 for turn in captured)
    assert len({turn.x_correlation_id for turn in captured}) == N


@pytest.mark.asyncio
async def test_plain_trajectory_resumes_are_concurrent_not_serial():
    """The k_i+1 resume path (timestamp-less trajectories) must burst at t=0, guarding against a refactor that re-serializes only the snapshot-less resume dispatch."""
    N = 3
    trajectories = [
        Trajectory(conversation_id=f"trace_{i}", start_turn_index=0) for i in range(N)
    ]
    gate = asyncio.Event()
    in_flight = 0

    async def gated_issue_credit(turn):
        nonlocal in_flight
        in_flight += 1
        await gate.wait()
        in_flight -= 1
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = gated_issue_credit
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        num_traces=N,
        turns_per_trace=4,
        issuer=issuer,
    )
    await strategy.setup_phase()
    task = asyncio.create_task(strategy.execute_phase())
    for _ in range(N + 4):
        await asyncio.sleep(0)

    concurrent_at_gate = in_flight
    gate.set()
    await asyncio.wait_for(task, timeout=5.0)

    assert concurrent_at_gate == N, (
        f"Expected {N} resume credits in-flight simultaneously at profiling "
        f"startup, but only {concurrent_at_gate} were."
    )


@pytest.mark.asyncio
async def test_continuing_session_keeps_warmup_marker_across_phase_boundary():
    """A continued session's cache-bust marker (keyed by x_correlation_id) is reused verbatim from WARMUP into PROFILING while distinct sessions get distinct markers, so identity-based minting keeps the warmed KV prefix reachable."""
    ds = _make_dataset(num_traces=1, turns_per_trace=3)
    trajectories = [
        Trajectory(
            conversation_id="trace_0",
            start_turn_index=0,
            snapshot=TrajectorySnapshot(
                t_star_ms=0.0,
                states=(
                    ConversationState(
                        conversation_id="trace_0",
                        x_correlation_id="A-root",
                        next_turn_index=2,
                        waiting_on_children=True,
                        join_target_turn_index=2,
                    ),
                ),
            ),
        ),
        Trajectory(
            conversation_id="trace_0",
            start_turn_index=1,
            snapshot=TrajectorySnapshot(
                t_star_ms=0.0,
                states=(
                    ConversationState(
                        conversation_id="trace_0",
                        x_correlation_id="B-root",
                        # Mid-flight at t*: warmed at turn 0, profiles turn 1
                        # with the same marker (continuity across the boundary).
                        next_turn_index=1,
                    ),
                ),
            ),
        ),
    ]
    src = _build_real_trajectory_source(1, 3, trajectories, dataset=ds)
    run = _make_run(target=CacheBustTarget.FIRST_TURN_PREFIX, benchmark_id="bench")

    def _strategy_for(phase: CreditPhase, issuer: AsyncMock) -> AgenticReplayStrategy:
        cfg = MagicMock()
        cfg.phase = phase
        cfg.finite_replay = False
        return AgenticReplayStrategy(
            config=cfg,
            conversation_source=src,
            scheduler=MagicMock(),
            stop_checker=MagicMock(),
            credit_issuer=issuer,
            lifecycle=MagicMock(),
            run=run,
        )

    warmup_issuer = AsyncMock()
    warmup = _strategy_for(CreditPhase.WARMUP, warmup_issuer)
    await warmup.setup_phase()
    await warmup.execute_phase()
    warmup_turns = [c.args[0] for c in warmup_issuer.issue_credit.await_args_list]
    warmup_marker = warmup._session_marker["B-root"]
    assert warmup_marker is not None
    # Both lanes warmed (gated A-root at its turn n-1, ready B-root at turn 0),
    # each carrying its own marker keyed by x_correlation_id.
    by_corr = {t.x_correlation_id: t for t in warmup_turns}
    assert set(by_corr) == {"A-root", "B-root"}
    assert by_corr["B-root"].cache_bust_marker == warmup_marker
    assert by_corr["A-root"].cache_bust_marker != warmup_marker

    profiling_issuer = AsyncMock()
    profiling = _strategy_for(CreditPhase.PROFILING, profiling_issuer)
    await profiling.setup_phase()
    await profiling.execute_phase()
    profiling_turns = {
        t.conversation_id: t
        for c in profiling_issuer.issue_credit.await_args_list
        for t in [c.args[0]]
        if t.turn_index == 1
    }
    continuing = profiling_turns["trace_0"]
    assert continuing.cache_bust_marker == warmup_marker, (
        "Continuing session's marker rotated at the WARMUP->PROFILING "
        "boundary - the warmed KV prefix is unreachable for measured turns"
    )
    # The unblocked lane-0 parent is a distinct session and must NOT share
    # the continuing session's digest.
    assert profiling._session_marker["A-root"] != warmup_marker


@pytest.mark.asyncio
async def test_startup_dispatch_snapshot_root_and_resume():
    """PROFILING execute dispatches each lane's initial credit (a snapshot root at turn 0 and a plain trajectory resumed at k_i+1) with no recycle firing during execute_phase."""
    conversations = [
        ConversationMetadata(
            conversation_id="trace_0",
            turns=[TurnMetadata(), TurnMetadata()],
        ),
        ConversationMetadata(
            conversation_id="trace_1",
            turns=[TurnMetadata()],
        ),
    ]
    ds = DatasetMetadata(
        conversations=conversations,
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    trajectories = [
        Trajectory(
            conversation_id="trace_1",
            start_turn_index=0,
            snapshot=TrajectorySnapshot(
                t_star_ms=0.0,
                states=(
                    ConversationState(
                        conversation_id="trace_1",
                        x_correlation_id="warmed-1",
                        next_turn_index=0,
                    ),
                ),
            ),
        ),
        Trajectory(conversation_id="trace_0", start_turn_index=0),
    ]
    captured: list[tuple[str, int]] = []

    async def capture(turn):
        captured.append((turn.conversation_id, turn.turn_index))
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        issuer=issuer,
        dataset=ds,
    )
    await strategy.setup_phase()
    await strategy.execute_phase()

    # Lane 0 dispatches its snapshot root trace_1 at turn 0; lane 1 resumes
    # trace_0 at k_i+1. No recycle during execute_phase.
    assert sorted(captured) == [("trace_0", 1), ("trace_1", 0)]


@pytest.mark.asyncio
async def test_profiling_dispatch_error_waits_for_siblings_and_reraises():
    """One lane's dispatch failure must not detach the siblings: execute_phase keeps ownership of every sibling lane until it settles, then re-raises the failure."""
    N = 3
    trajectories = [
        Trajectory(conversation_id=f"trace_{i}", start_turn_index=0) for i in range(N)
    ]
    gate = asyncio.Event()
    completed: list[str] = []

    async def gated_issue_credit(turn):
        if turn.conversation_id == "trace_1":
            raise RuntimeError("lane boom")
        await gate.wait()
        completed.append(turn.conversation_id)
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = gated_issue_credit
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        num_traces=N,
        turns_per_trace=4,
        issuer=issuer,
    )
    await strategy.setup_phase()
    task = asyncio.create_task(strategy.execute_phase())
    for _ in range(N + 4):
        await asyncio.sleep(0)

    # Lane 1 has already raised, but lanes 0 and 2 are still blocked at the
    # gate: phase execution must still be in flight rather than finished
    # with an exception while its siblings run detached.
    assert not task.done(), (
        "execute_phase finished while sibling dispatches were still in "
        "flight - one lane's failure detached the remaining lanes"
    )

    gate.set()
    with pytest.raises(RuntimeError, match="lane boom"):
        await asyncio.wait_for(task, timeout=5.0)
    assert sorted(completed) == ["trace_0", "trace_2"]


@pytest.mark.asyncio
async def test_profiling_skips_trajectory_at_last_turn_and_recycles():
    """If k_i is already the last turn, k_i+1 is out of range. Recycle immediately."""
    trajectories = [
        Trajectory(
            conversation_id="trace_0", start_turn_index=3
        ),  # turns_per_trace=4 -> last index
    ]
    captured: list[tuple[str, int]] = []

    async def capture(turn):
        captured.append((turn.conversation_id, turn.turn_index))
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        num_traces=3,
        turns_per_trace=4,
        issuer=issuer,
    )
    await strategy.setup_phase()
    await strategy.execute_phase()

    # No resume issued for the trajectory; instead a recycle session at turn 0.
    assert all(idx == 0 for _, idx in captured)
    assert len(captured) == 1
    # With the full-pool recycle queue, the head is "trace_0" (iteration
    # order from dataset_metadata.conversations). The trajectory's session
    # is discarded from _active_traces inside _spawn_from_recycle_or_id
    # before the pop loop runs, so trace_0 is popped and dispatched at
    # turn 0 as the first recycled session.
    assert captured[0][0] == "trace_0"


# PROFILING handle_credit_return: continuation + recycle


@pytest.mark.asyncio
async def test_handle_credit_return_dispatches_next_turn_when_not_final():
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    issuer = AsyncMock()
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        turns_per_trace=4,
        issuer=issuer,
    )
    await strategy.setup_phase()
    issuer.issue_credit.reset_mock()

    credit = _make_credit(conversation_id="trace_0", turn_index=1, num_turns=4)
    await strategy.handle_credit_return(credit)

    assert issuer.issue_credit.await_count == 1
    issued_turn = issuer.issue_credit.await_args.args[0]
    assert issued_turn.turn_index == 2
    assert issued_turn.conversation_id == "trace_0"


@pytest.mark.asyncio
async def test_handle_credit_return_honors_delay_ms_via_scheduler():
    """When next turn has delay_ms, dispatch is scheduled, not immediate."""
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    issuer = AsyncMock()
    scheduler = MagicMock()

    # Build a dataset where turn_index=2 has a delay_ms.
    ds = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(timestamp_ms=None, delay_ms=None),
                    TurnMetadata(timestamp_ms=None, delay_ms=None),
                    TurnMetadata(timestamp_ms=None, delay_ms=500),
                    TurnMetadata(timestamp_ms=None, delay_ms=None),
                ],
            )
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    src = TrajectorySource.__new__(TrajectorySource)
    src._dataset_metadata = ds
    src._dataset_sampler = MagicMock()
    src._metadata_lookup = {c.conversation_id: c for c in ds.conversations}
    src._random_seed = 0
    src._target_size = 1
    src.trajectories = list(trajectories)

    cfg = MagicMock()
    cfg.phase = CreditPhase.PROFILING
    cfg.concurrency = 1
    cfg.finite_replay = False
    strategy = AgenticReplayStrategy(
        config=cfg,
        conversation_source=src,
        scheduler=scheduler,
        stop_checker=MagicMock(),
        credit_issuer=issuer,
        lifecycle=MagicMock(),
    )
    await strategy.setup_phase()
    issuer.issue_credit.reset_mock()
    scheduler.schedule_later.reset_mock()

    credit = _make_credit(conversation_id="trace_0", turn_index=1, num_turns=4)
    await strategy.handle_credit_return(credit)

    # No direct issue; one scheduled dispatch with delay 0.5s.
    assert issuer.issue_credit.await_count == 0
    assert scheduler.schedule_later.call_count == 1
    delay_arg = scheduler.schedule_later.call_args.args[0]
    assert delay_arg == pytest.approx(0.5)


@pytest.mark.asyncio
async def test_global_idle_cap_shifts_real_delayed_continuation_to_ten_seconds(
    time_traveler_no_patch_sleep,
):
    """Exercise the production scheduler and strategy together.

    The virtual loop clock (looptime) is required, not cosmetic: the cap's
    contract is that enforcement retargets the pending timer to
    ``enforcement_time + cap``, so the skipped amount is
    ``delay - (t_cap - t_arm) - cap``. ``t_cap - t_arm`` is the loop-time
    elapsed between the continuation timer's arming (inside
    ``handle_credit_return``) and the enforcement's ``loop.time()`` sample --
    real, unbounded wall time under host preemption (CI observed 100us-16ms),
    which broke ``approx(90.0)`` (+-90us) and ``approx(10.0, abs=0.01)`` on the
    real clock. The arm-to-cap-to-assert path never yields to the event loop,
    so under looptime that elapsed time is exactly zero and both quantities are
    deterministic.
    """
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    dataset = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(timestamp_ms=0, delay_ms=None),
                    TurnMetadata(timestamp_ms=100_000, delay_ms=100_000),
                ],
            )
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    issuer = AsyncMock()
    scheduler = LoopScheduler()
    run = _make_run(target=CacheBustTarget.FIRST_TURN_PREFIX)
    run.cfg.get_profiling_phases()[0].system_idle_gap_cap_seconds = 10.0
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        num_traces=1,
        turns_per_trace=2,
        issuer=issuer,
        scheduler=scheduler,
        run=run,
        dataset=dataset,
    )
    await strategy.setup_phase()
    issuer.issue_credit.reset_mock()

    await strategy.handle_credit_return(
        _make_credit(conversation_id="trace_0", turn_index=0, num_turns=2)
    )
    assert scheduler.pending_count == 1

    strategy.enforce_system_idle_cap(in_flight_requests=0)
    assert strategy._system_idle_jump_count == 1
    assert strategy._system_idle_seconds_skipped == pytest.approx(90.0)

    handle, _ = next(iter(scheduler._handles.values()))
    assert handle.when() - asyncio.get_running_loop().time() == pytest.approx(
        10.0, abs=0.01
    )
    issuer.issue_credit.assert_not_awaited()
    scheduler.cancel_all_pending()


@pytest.mark.asyncio
async def test_global_idle_watchdog_bounds_persistent_control_plane_work(
    time_traveler_no_patch_sleep,
):
    """A scheduler coroutine cannot mask an otherwise idle server past the cap."""
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    scheduler = LoopScheduler()
    progress = MagicMock()
    progress.in_flight = 0
    run = _make_run(target=CacheBustTarget.FIRST_TURN_PREFIX)
    run.cfg.get_profiling_phases()[0].system_idle_gap_cap_seconds = 0.05
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        scheduler=scheduler,
        run=run,
        progress=progress,
    )
    await strategy.setup_phase()

    control_release = asyncio.Event()
    replay_fired = asyncio.Event()

    async def persistent_control_work() -> None:
        await control_release.wait()

    async def replay_dispatch() -> None:
        replay_fired.set()

    scheduler.execute_async(persistent_control_work())
    scheduler.schedule_later(1.0, replay_dispatch())
    started_at = time.monotonic()

    strategy.enforce_system_idle_cap(in_flight_requests=0)
    await asyncio.wait_for(replay_fired.wait(), timeout=0.2)

    assert time.monotonic() - started_at == pytest.approx(0.05, abs=0.005)
    assert strategy._system_idle_jump_count == 1
    assert strategy._system_idle_seconds_skipped == pytest.approx(0.95, abs=0.005)

    control_release.set()
    await asyncio.sleep(0)
    await strategy.finalize_phase()
    scheduler.cancel_all()


@pytest.mark.asyncio
async def test_active_phase_owns_global_idle_drain_observer() -> None:
    """Warmup teardown cannot clear a preconstructed profiling observer."""
    scheduler = LoopScheduler()
    run = _make_run(target=CacheBustTarget.FIRST_TURN_PREFIX)
    run.cfg.get_profiling_phases()[0].system_idle_gap_cap_seconds = 0.05
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    warmup, _, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=trajectories,
        scheduler=scheduler,
        run=run,
    )
    profiling, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        scheduler=scheduler,
        run=run,
    )

    # Construct both phases first, matching TimingManager lifecycle.  Observer
    # ownership follows setup/finalize of the active phase, not construction.
    assert scheduler._drain_observer is None
    await warmup.setup_phase()
    assert getattr(scheduler._drain_observer, "__self__", None) is warmup
    await warmup.finalize_phase()
    assert scheduler._drain_observer is None

    await profiling.setup_phase()
    assert getattr(scheduler._drain_observer, "__self__", None) is profiling
    await profiling.finalize_phase()
    assert scheduler._drain_observer is None


@pytest.mark.asyncio
async def test_global_idle_cap_rechecks_after_barrier_defers_near_timer(
    time_traveler_no_patch_sleep,
):
    """Reproduce the exact cross-stream dependency that idled C1 for 29 minutes."""
    trace_id = "02bc0afb13f7a2d9efa86c28511261d85c0e"
    fa3 = f"{trace_id}::fa:003"
    fa4 = f"{trace_id}::fa:004"
    trajectories = [Trajectory(conversation_id=trace_id, start_turn_index=0)]
    dataset = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id=fa3,
                turns=[
                    TurnMetadata(timestamp_ms=0),
                    TurnMetadata(timestamp_ms=0),
                    TurnMetadata(
                        timestamp_ms=11_235_836,
                        delay_ms=2_171_528,
                        replay_predecessors=[
                            ReplayTurnReference(
                                conversation_id=fa4,
                                turn_index=42,
                            )
                        ],
                    ),
                ],
                agent_depth=1,
                is_root=False,
            ),
            ConversationMetadata(
                conversation_id=fa4,
                turns=[TurnMetadata(timestamp_ms=0) for _ in range(43)]
                + [
                    TurnMetadata(
                        timestamp_ms=11_238_880,
                        delay_ms=5_602,
                        replay_predecessors=[
                            ReplayTurnReference(
                                conversation_id=fa3,
                                turn_index=2,
                            )
                        ],
                    )
                ],
                agent_depth=1,
                is_root=False,
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    scheduler = LoopScheduler()
    progress = MagicMock()
    progress.in_flight = 0
    run = _make_run(target=CacheBustTarget.FIRST_TURN_PREFIX)
    run.cfg.get_profiling_phases()[0].system_idle_gap_cap_seconds = 0.05
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        issuer=AsyncMock(),
        scheduler=scheduler,
        run=run,
        progress=progress,
        dataset=dataset,
    )
    barrier = ReplayBarrierCoordinator(dataset)
    barrier.activate()
    root_id = "f59e6655-5dc3-47ce-a8c7-8d6ee31ff1b0"
    issued: list[tuple[str, int]] = []
    issued_at: dict[tuple[str, int], float] = {}

    def turn(conversation_id: str, turn_index: int) -> TurnToSend:
        return TurnToSend(
            conversation_id=conversation_id,
            turn_index=turn_index,
            num_turns=44 if conversation_id == fa4 else 3,
            x_correlation_id=f"{conversation_id}:runtime",
            root_correlation_id=root_id,
            agent_depth=1,
        )

    async def issue(conversation_id: str, turn_index: int) -> bool:
        key = (conversation_id, turn_index)
        issued.append(key)
        issued_at[key] = time.monotonic()
        return True

    async def submit_fa4_turn43() -> None:
        await barrier.submit(
            turn(fa4, 43),
            lambda: issue(fa4, 43),
        )

    async def submit_fa3_turn2() -> None:
        await barrier.submit(
            turn(fa3, 2),
            lambda: issue(fa3, 2),
        )

    completed_credit = _make_credit(
        conversation_id=fa4,
        turn_index=42,
        num_turns=44,
        x_correlation_id=f"{fa4}:runtime",
        root_correlation_id=root_id,
        agent_depth=1,
    )
    barrier.observe_issued(completed_credit)
    barrier.complete(completed_credit)
    scheduler.schedule_later(0.02, submit_fa4_turn43())
    scheduler.schedule_later(2_171.528, submit_fa3_turn2())

    idle_started_at = time.monotonic()
    strategy.enforce_system_idle_cap(in_flight_requests=0)
    assert strategy._system_idle_jump_count == 0

    await asyncio.sleep(0.09)

    assert issued == [(fa3, 2)]
    assert issued_at[(fa3, 2)] - idle_started_at == pytest.approx(0.05, abs=0.005)
    # Depending on event-loop timer granularity, the watchdog may make one
    # additional sub-millisecond adjustment at the exact deadline. The
    # invariant is the total schedule shift and dispatch time, not the number
    # of internal timer rewrites.
    assert strategy._system_idle_jump_count >= 1
    assert strategy._system_idle_seconds_skipped == pytest.approx(2_171.478, abs=0.03)
    barrier.complete(
        _make_credit(
            conversation_id=fa3,
            turn_index=2,
            num_turns=3,
            x_correlation_id=f"{fa3}:runtime",
            root_correlation_id=root_id,
            agent_depth=1,
        )
    )
    await asyncio.sleep(0)
    assert issued == [(fa3, 2), (fa4, 43)]
    await barrier.cancel_pending(notify_refused=False)


@pytest.mark.asyncio
async def test_handle_credit_return_recycles_on_final_turn():
    """The last turn of a session recycles the lane into the next sampler root (sequential over trace_0..trace_2, so trace_0 first) at turn 0."""
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    issued_sessions: list[tuple[str, int]] = []

    async def capture(turn):
        issued_sessions.append((turn.conversation_id, turn.turn_index))
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        num_traces=3,
        turns_per_trace=4,
        issuer=issuer,
    )
    strategy.stop_checker.can_start_new_session.return_value = True
    await strategy.setup_phase()

    # Register the in-flight session's lane bookkeeping (normally done by
    # _execute_profiling); the recycle path requires finished_correlation_id
    # to be in _correlation_to_lane.
    strategy._correlation_to_lane["xcorr"] = 0

    issuer.issue_credit.reset_mock()
    issued_sessions.clear()

    # trace_0 finishes its last turn (index 3 of 4) -> recycle into the next
    # sampler root at turn 0.
    final_credit = _make_credit(conversation_id="trace_0", turn_index=3, num_turns=4)
    await strategy.handle_credit_return(final_credit)

    assert issued_sessions == [("trace_0", 0)]


@pytest.mark.asyncio
async def test_handle_credit_return_does_not_recycle_final_child_turn():
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    issuer = AsyncMock()
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        num_traces=2,
        turns_per_trace=3,
        issuer=issuer,
    )
    await strategy.setup_phase()
    strategy._correlation_to_lane["child-corr"] = 0
    strategy._session_marker["child-corr"] = None
    issuer.issue_credit.reset_mock()

    final_child_credit = _make_credit(
        conversation_id="trace_0::sa:0",
        x_correlation_id="child-corr",
        turn_index=1,
        num_turns=2,
        agent_depth=1,
        parent_correlation_id="parent-corr",
        branch_mode=ConversationBranchMode.SPAWN,
    )
    await strategy.handle_credit_return(final_child_credit)

    assert issuer.issue_credit.await_count == 0
    assert "child-corr" not in strategy._correlation_to_lane
    assert "child-corr" not in strategy._session_marker


@pytest.mark.asyncio
async def test_handle_credit_return_reuses_sole_root_when_pool_is_one():
    """Single-root dataset: the sampler only ever yields trace_0, so recycle reuses it at turn 0."""
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    issued_sessions: list[tuple[str, int]] = []

    async def capture(turn):
        issued_sessions.append((turn.conversation_id, turn.turn_index))
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        num_traces=1,  # single-trace dataset
        turns_per_trace=3,
        issuer=issuer,
    )
    strategy.stop_checker.can_start_new_session.return_value = True
    await strategy.setup_phase()

    # Register the in-flight session's lane (normally done by _execute_profiling).
    strategy._correlation_to_lane["xcorr"] = 0

    issuer.issue_credit.reset_mock()
    issued_sessions.clear()

    final_credit = _make_credit(conversation_id="trace_0", turn_index=2, num_turns=3)
    await strategy.handle_credit_return(final_credit)

    assert issued_sessions == [("trace_0", 0)]


@pytest.mark.asyncio
async def test_spawn_from_recycle_prunes_marker_dicts_on_stop_checker_reject():
    """Early-return paths in _spawn_from_recycle_or_id still prune the marker/lane dicts, so a finished session hitting any early return does not leak its bookkeeping entries."""
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    issuer = AsyncMock()
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        num_traces=2,
        turns_per_trace=3,
        issuer=issuer,
    )
    await strategy.setup_phase()

    # Simulate an in-flight session for trace_0: lane assigned, marker minted.
    finished_corr_id = "xcorr-finished"
    strategy._correlation_to_lane[finished_corr_id] = 0
    strategy._session_marker[finished_corr_id] = None

    # Force the stop_checker early-return path - cooldown reached, no new sessions.
    strategy.stop_checker.can_start_new_session = MagicMock(return_value=False)

    issuer.issue_credit.reset_mock()
    await strategy._spawn_from_recycle_or_id(
        "trace_0", finished_correlation_id=finished_corr_id
    )

    # Early return must still have pruned both bookkeeping dicts.
    assert finished_corr_id not in strategy._session_marker
    assert finished_corr_id not in strategy._correlation_to_lane
    # No new credit issued because of the early-return.
    assert issuer.issue_credit.await_count == 0


@pytest.mark.asyncio
async def test_handle_credit_return_warmup_phase_is_noop_for_final_turn():
    """In WARMUP, even a final-turn credit return must not trigger recycle."""
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    issuer = AsyncMock()
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=trajectories,
        turns_per_trace=2,
        issuer=issuer,
    )
    await strategy.setup_phase()

    issuer.issue_credit.reset_mock()
    final_credit = _make_credit(
        conversation_id="trace_0",
        turn_index=1,
        num_turns=2,
        phase=CreditPhase.WARMUP,
    )
    await strategy.handle_credit_return(final_credit)
    assert issuer.issue_credit.await_count == 0


# Warmup signals sending-complete after dispatch
#
# Belt-and-suspenders alongside total_expected_requests=loadgen.concurrency:
# _execute_warmup must call lifecycle.mark_sending_complete() AFTER the
# cohort dispatch loop. Without it, when pool_size < concurrency the count
# target is never reached and the cohort barrier holds forever. Must be
# called exactly once, after all credits are issued.


@pytest.mark.asyncio
async def test_warmup_marks_sending_complete():
    """``_execute_warmup`` signals sending-complete once after dispatching all trajectory credits, forcing the ``is_sending_complete`` guard False so the fallback call still applies."""
    trajectories = [
        Trajectory(conversation_id=f"trace_{i}", start_turn_index=0) for i in range(3)
    ]
    strategy, issuer, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP, trajectories=trajectories
    )
    # The strategy's belt-and-suspenders mark only fires in burst mode; in the
    # default spread mode the count path / runner finalize sending instead.
    strategy._burst_phase_starts = True
    strategy.lifecycle.is_sending_complete = False
    await strategy.setup_phase()
    await strategy.execute_phase()

    assert strategy.lifecycle.mark_sending_complete.call_count == 1
    # Sanity: dispatch happened for each trajectory.
    assert issuer.issue_credit.await_count == 3


@pytest.mark.asyncio
async def test_warmup_marks_sending_complete_after_dispatch():
    """``mark_sending_complete`` is called after all credits are issued, not before, otherwise ``SendingCompleteStopCondition`` can fire mid-dispatch."""
    call_order: list[str] = []

    async def record_issue(_turn) -> bool:
        call_order.append("issue_credit")
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = record_issue

    trajectories = [
        Trajectory(conversation_id=f"trace_{i}", start_turn_index=0) for i in range(3)
    ]
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP, trajectories=trajectories, issuer=issuer
    )
    # Belt-and-suspenders mark only fires in burst mode (see sibling test).
    strategy._burst_phase_starts = True
    strategy.lifecycle.is_sending_complete = False

    def record_mark() -> None:
        call_order.append("mark_sending_complete")

    strategy.lifecycle.mark_sending_complete.side_effect = record_mark

    await strategy.setup_phase()
    await strategy.execute_phase()

    assert call_order == [
        "issue_credit",
        "issue_credit",
        "issue_credit",
        "mark_sending_complete",
    ]


@pytest.mark.asyncio
async def test_warmup_skips_mark_sending_complete_when_already_complete():
    """When the count-based path already advanced the lifecycle into SENDING_COMPLETE, the strategy must NOT re-call ``mark_sending_complete`` and double-transition the state machine."""
    trajectories = [
        Trajectory(conversation_id=f"trace_{i}", start_turn_index=0) for i in range(3)
    ]
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP, trajectories=trajectories
    )
    # Burst mode is where the strategy would otherwise call mark; the guard
    # must still suppress it when the count path already completed sending.
    strategy._burst_phase_starts = True
    # Simulate the count-based path having already won the race.
    strategy.lifecycle.is_sending_complete = True

    await strategy.setup_phase()
    await strategy.execute_phase()

    strategy.lifecycle.mark_sending_complete.assert_not_called()


# Cache-bust marker minting (Task 5)
#
# Per spec §4.5, AgenticReplayStrategy mints one marker per session keyed by
# x_correlation_id, reuses it across the warmup k_i / profile k_i+1 boundary,
# and rotates it on recycle (recycle_pass increments). Lane (trajectory_index)
# is stable per slot so marker digests change only across recycle passes.

_RID_RE = re.compile(r"\[rid:[0-9a-f]{12}\]")


def _make_run(
    *, target: CacheBustTarget, benchmark_id: str = "bench-fixed"
) -> BenchmarkRun:
    """Build a v2 ``BenchmarkRun`` exposing the cache-bust target (on the synthetic dataset's ``prompts.cache_bust.target``) and ``benchmark_id`` the strategy reads."""
    from aiperf.config import BenchmarkConfig, BenchmarkRun

    cfg = BenchmarkConfig.model_validate(
        {
            "models": ["test-model"],
            "endpoint": {
                "type": "chat",
                "urls": ["http://localhost:8000/v1/chat/completions"],
                "streaming": False,
            },
            "datasets": [
                {
                    "name": "default",
                    "type": "synthetic",
                    "prompts": {"cache_bust": {"target": target}},
                }
            ],
            "phases": [
                {
                    "name": "profiling",
                    "type": "concurrency",
                    "concurrency": 1,
                    "requests": 1,
                }
            ],
        }
    )
    return BenchmarkRun(
        benchmark_id=benchmark_id,
        cfg=cfg,
        artifact_dir=cfg.artifacts.dir,
        random_seed=None,
        variables={},
    )


def _extract_rid(marker: str | None) -> str | None:
    if marker is None:
        return None
    m = _RID_RE.search(marker)
    return m.group(0) if m else None


@pytest.mark.asyncio
async def test_warmup_session_marker_reused_in_profile_resume():
    """A trajectory's warmup turn k_i and profile turn k_i+1 share the same marker because the digest tuple (benchmark_id, recycle_pass, lane, trace_id) is phase-agnostic."""
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=2)]
    run = _make_run(target=CacheBustTarget.SYSTEM_PREFIX)

    # WARMUP phase mints first.
    issuer = AsyncMock()
    warmup_turns: list = []

    async def capture_warmup(turn):
        warmup_turns.append(turn)
        return True

    issuer.issue_credit.side_effect = capture_warmup

    strategy_w, _, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=trajectories,
        turns_per_trace=5,
        issuer=issuer,
        run=run,
    )
    await strategy_w.setup_phase()
    await strategy_w.execute_phase()

    # PROFILING phase (constructed fresh like PhaseRunner does).
    issuer2 = AsyncMock()
    profile_turns: list = []

    async def capture_profile(turn):
        profile_turns.append(turn)
        return True

    issuer2.issue_credit.side_effect = capture_profile

    strategy_p, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        turns_per_trace=5,
        issuer=issuer2,
        run=run,
    )
    await strategy_p.setup_phase()
    await strategy_p.execute_phase()

    assert len(warmup_turns) == 1
    assert len(profile_turns) == 1
    warmup_rid = _extract_rid(warmup_turns[0].cache_bust_marker)
    profile_rid = _extract_rid(profile_turns[0].cache_bust_marker)
    assert warmup_rid is not None
    assert warmup_rid == profile_rid, (
        "Spec requires warmup-coherence: the digest tuple "
        "(benchmark_id, recycle_pass, trajectory_index, trace_id) is "
        "phase-agnostic, so WARMUP turn k_i and PROFILING turn k_i+1 must "
        "render the same marker so warmup KV-cache work transfers to profile."
    )
    assert warmup_turns[0].cache_bust_target == CacheBustTarget.SYSTEM_PREFIX
    assert profile_turns[0].cache_bust_target == CacheBustTarget.SYSTEM_PREFIX


@pytest.mark.asyncio
async def test_recycle_increments_pass_and_rotates_marker():
    """Spawning, finishing, and recycling traceA rotates the marker because recycle_pass increments (single-trace dataset reuses the trace_id immediately)."""
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    run = _make_run(target=CacheBustTarget.SYSTEM_PREFIX)
    issued_turns: list = []

    async def capture(turn):
        issued_turns.append(turn)
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture

    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        num_traces=1,  # forces queue empty -> reuse on recycle
        turns_per_trace=2,
        issuer=issuer,
        run=run,
    )
    await strategy.setup_phase()
    await strategy.execute_phase()
    assert len(issued_turns) == 1
    initial_marker = issued_turns[0].cache_bust_marker
    initial_rid = _extract_rid(initial_marker)
    initial_xcorr = issued_turns[0].x_correlation_id

    # Final-turn credit return triggers recycle of trace_0.
    final_credit = _make_credit(
        conversation_id="trace_0",
        x_correlation_id=initial_xcorr,
        turn_index=1,
        num_turns=2,
    )
    await strategy.handle_credit_return(final_credit)

    assert len(issued_turns) == 2
    recycled_rid = _extract_rid(issued_turns[1].cache_bust_marker)
    assert recycled_rid is not None
    assert recycled_rid != initial_rid


@pytest.mark.asyncio
async def test_two_trajectories_same_starting_trace_get_distinct_markers():
    """Two trajectories at lane 0 and lane 1 mint different markers because trajectory_index differs, even at the same benchmark_id and recycle_pass=0."""
    trajectories = [
        Trajectory(conversation_id="trace_0", start_turn_index=0),
        Trajectory(conversation_id="trace_1", start_turn_index=0),
    ]
    run = _make_run(target=CacheBustTarget.SYSTEM_PREFIX)
    issued_turns: list = []

    async def capture(turn):
        issued_turns.append(turn)
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture

    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=trajectories,
        turns_per_trace=3,
        issuer=issuer,
        run=run,
    )
    await strategy.setup_phase()
    await strategy.execute_phase()

    assert len(issued_turns) == 2
    rid0 = _extract_rid(issued_turns[0].cache_bust_marker)
    rid1 = _extract_rid(issued_turns[1].cache_bust_marker)
    assert rid0 is not None
    assert rid1 is not None
    # Different lane (trajectory_index) -> different digest, even with same
    # benchmark_id and same recycle_pass=0.
    assert rid0 != rid1


@pytest.mark.asyncio
async def test_target_none_emits_no_marker():
    """With target=NONE (or no run plumbed), every issued turn has cache_bust_marker None and cache_bust_target NONE."""
    trajectories = [
        Trajectory(conversation_id=f"trace_{i}", start_turn_index=0) for i in range(2)
    ]
    run = _make_run(target=CacheBustTarget.NONE)
    issued_turns: list = []

    async def capture(turn):
        issued_turns.append(turn)
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture

    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=trajectories,
        turns_per_trace=3,
        issuer=issuer,
        run=run,
    )
    await strategy.setup_phase()
    await strategy.execute_phase()

    assert len(issued_turns) == 2
    for turn in issued_turns:
        assert turn.cache_bust_marker is None
        assert turn.cache_bust_target == CacheBustTarget.NONE


@pytest.mark.asyncio
async def test_two_traces_at_same_pass_and_lane_get_distinct_markers():
    """Two different trace_ids on the same (recycle_pass=0, lane=0) tuple mint distinct markers because the digest tuple includes ``trace_id``, eliminating cross-trace collisions by construction."""
    trajectories = [Trajectory(conversation_id="trace_A", start_turn_index=0)]
    run = _make_run(target=CacheBustTarget.SYSTEM_PREFIX)

    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        num_traces=2,
        turns_per_trace=2,
        run=run,
    )
    # Mint markers for two distinct trace_ids both at lane 0, both at
    # recycle_pass=0 (their first incarnation).
    marker_a = strategy._mint_marker_for_session(
        root_correlation_id="xcorr_a", conversation_id="trace_A", trajectory_index=0
    )
    marker_b = strategy._mint_marker_for_session(
        root_correlation_id="xcorr_b", conversation_id="trace_B", trajectory_index=0
    )
    rid_a = _extract_rid(marker_a)
    rid_b = _extract_rid(marker_b)
    assert rid_a is not None
    assert rid_b is not None
    assert rid_a != rid_b, (
        "Two distinct traces at the same (recycle_pass=0, lane=0) must "
        "produce distinct markers — collision-free uniqueness depends on "
        "trace_id being part of the digest tuple."
    )


# Signature lock: _spawn_from_recycle_or_id requires finished_correlation_id


def test_spawn_from_recycle_or_id_requires_finished_correlation_id() -> None:
    """``finished_correlation_id`` is a required keyword-only parameter so the lane bookkeeping pop has a valid key on every code path."""
    import inspect

    sig = inspect.signature(AgenticReplayStrategy._spawn_from_recycle_or_id)
    param = sig.parameters["finished_correlation_id"]
    assert param.default is inspect.Parameter.empty
    assert param.kind is inspect.Parameter.KEYWORD_ONLY


@pytest.mark.asyncio
async def test_spawn_from_recycle_or_id_pops_lane_and_marker_for_correlation() -> None:
    """The finished session's lane and marker entries are popped from the bookkeeping dicts so memory stays bounded by live concurrency."""
    trajectories = [Trajectory(conversation_id="trace_0", start_turn_index=0)]
    run = _make_run(target=CacheBustTarget.SYSTEM_PREFIX)
    strategy, *_ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=trajectories,
        num_traces=2,
        run=run,
    )

    correlation_id = "xcorr-finished"
    strategy._correlation_to_lane[correlation_id] = 7
    strategy._session_marker[correlation_id] = "[rid:abc123]"

    # Force early-return after the unconditional cleanup pop, isolating the
    # bookkeeping behavior from the spawn path.
    strategy.stop_checker.can_start_new_session = MagicMock(return_value=False)
    strategy._recycle_queue = asyncio.Queue()

    await strategy._spawn_from_recycle_or_id(
        "trace_0", finished_correlation_id=correlation_id
    )

    assert correlation_id not in strategy._correlation_to_lane
    assert correlation_id not in strategy._session_marker


# PROFILING phase: rootless lanes (root finished before t*) hold a lane credit


def _children_dataset() -> DatasetMetadata:
    """Dataset with one root trace and two background subagent conversations."""
    return DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(timestamp_ms=0.0),
                    TurnMetadata(timestamp_ms=1000.0),
                ],
                is_root=True,
            ),
            ConversationMetadata(
                conversation_id="trace_0::fa:0",
                turns=[TurnMetadata(timestamp_ms=2000.0)],
                is_root=False,
                agent_depth=1,
            ),
            ConversationMetadata(
                conversation_id="trace_0::aux:0",
                turns=[TurnMetadata(timestamp_ms=2000.0)],
                is_root=False,
                agent_depth=1,
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )


def _rootless_trajectory() -> Trajectory:
    """A snapshot whose root finished before t*: no root state, only the still-active background ::fa:/::aux: children remain (the rootless case)."""
    child_a = ConversationState(
        conversation_id="trace_0::fa:0",
        x_correlation_id="kid_a",
        next_turn_index=0,
        next_dispatch_offset_ms=0.0,
        agent_depth=1,
        parent_correlation_id="root_corr",
        branch_mode=ConversationBranchMode.SPAWN,
    )
    child_b = ConversationState(
        conversation_id="trace_0::aux:0",
        x_correlation_id="kid_b",
        next_turn_index=0,
        next_dispatch_offset_ms=0.0,
        agent_depth=1,
        parent_correlation_id="root_corr",
        branch_mode=ConversationBranchMode.SPAWN,
    )
    return Trajectory(
        conversation_id="trace_0",
        start_turn_index=0,  # sentinel default; no root state in the snapshot
        snapshot=TrajectorySnapshot(t_star_ms=5000.0, states=(child_a, child_b)),
    )


@pytest.mark.asyncio
async def test_rootless_snapshot_acquires_exactly_one_lane_credit():
    """A rootless lane acquires exactly one session slot (counting toward --concurrency) though it dispatches only background children, which acquire none of their own."""
    dispatched: list = []

    async def capture(turn):
        dispatched.append(turn)
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    issuer.dispatch_child_turn.side_effect = _issued_child(capture)
    issuer.acquire_lane_credit = AsyncMock(return_value=True)

    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=[_rootless_trajectory()],
        issuer=issuer,
        dataset=_children_dataset(),
    )
    await strategy.setup_phase()
    await strategy.execute_phase()

    assert issuer.acquire_lane_credit.await_count == 1
    # Both background children were dispatched, none acquiring its own slot.
    assert {t.conversation_id for t in dispatched} == {
        "trace_0::fa:0",
        "trace_0::aux:0",
    }
    assert all(t.agent_depth == 1 for t in dispatched)


@pytest.mark.asyncio
async def test_rooted_snapshot_acquires_no_lane_credit():
    """A normal rooted lane gets its slot via the root credit, not a lane credit."""
    root_state = ConversationState(
        conversation_id="trace_0",
        x_correlation_id="root_corr",
        next_turn_index=1,
        next_dispatch_offset_ms=0.0,
        agent_depth=0,
    )
    trajectory = Trajectory(
        conversation_id="trace_0",
        start_turn_index=1,
        snapshot=TrajectorySnapshot(t_star_ms=5000.0, states=(root_state,)),
    )

    issuer = AsyncMock()
    issuer.issue_credit.return_value = True
    issuer.acquire_lane_credit = AsyncMock(return_value=True)

    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=[trajectory],
        issuer=issuer,
        dataset=_children_dataset(),
    )
    await strategy.setup_phase()
    await strategy.execute_phase()

    assert issuer.acquire_lane_credit.await_count == 0
    dispatched = issuer.issue_credit.await_args.args[0]
    assert dispatched.turn_index == 1
    assert dispatched.is_session_start is True


@pytest.mark.asyncio
async def test_rootless_lane_recycles_into_fresh_root_when_children_drain():
    """When a rootless lane's last background child finishes, the credit is released exactly once and one fresh depth-0 root recycles onto the same lane, so it keeps contributing load."""
    issued: list = []

    async def capture(turn):
        issued.append(turn)
        return True

    issuer = AsyncMock()
    issuer.issue_credit.side_effect = capture
    issuer.acquire_lane_credit = AsyncMock(return_value=True)
    issuer.release_lane_credit = MagicMock()

    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=[_rootless_trajectory()],
        issuer=issuer,
        dataset=_children_dataset(),
    )
    strategy.stop_checker.can_start_new_session.return_value = True
    await strategy.setup_phase()
    await strategy.execute_phase()
    n_after_dispatch = len(issued)
    assert issuer.acquire_lane_credit.await_count == 1

    # First of two background children finishes: lane credit still held.
    await strategy.handle_credit_return(
        _make_credit(
            conversation_id="trace_0::fa:0",
            x_correlation_id="kid_a",
            turn_index=0,
            num_turns=1,
            agent_depth=1,
            parent_correlation_id="root_corr",
        )
    )
    assert issuer.release_lane_credit.call_count == 0
    assert len(issued) == n_after_dispatch  # no recycle dispatch yet

    # Last child finishes: release the lane credit and spawn a fresh root.
    await strategy.handle_credit_return(
        _make_credit(
            conversation_id="trace_0::aux:0",
            x_correlation_id="kid_b",
            turn_index=0,
            num_turns=1,
            agent_depth=1,
            parent_correlation_id="root_corr",
        )
    )
    assert issuer.release_lane_credit.call_count == 1
    new = issued[n_after_dispatch:]
    assert len(new) == 1, f"expected one fresh root dispatch, got {new}"
    assert new[0].turn_index == 0
    assert new[0].agent_depth == 0
    assert new[0].conversation_id == "trace_0"


@pytest.mark.asyncio
async def test_gated_parent_lane_acquires_a_lane_credit():
    """A snapshot-resumed gated parent holds a lane credit (dispatching no root at PROFILING start) but is NOT tracked as rootless, so a child draining must not release or recycle its lane."""
    root_state = ConversationState(
        conversation_id="trace_0",
        x_correlation_id="root_corr",
        next_turn_index=2,
        agent_depth=0,
        waiting_on_children=True,
        join_target_turn_index=2,
    )
    child = ConversationState(
        conversation_id="trace_0::sa:a",
        x_correlation_id="kid",
        next_turn_index=0,
        next_dispatch_offset_ms=0.0,
        agent_depth=1,
        parent_correlation_id="root_corr",
        branch_mode=ConversationBranchMode.SPAWN,
    )
    trajectory = Trajectory(
        conversation_id="trace_0",
        start_turn_index=2,
        snapshot=TrajectorySnapshot(t_star_ms=5000.0, states=(root_state, child)),
    )
    dataset = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(timestamp_ms=0.0),
                    TurnMetadata(timestamp_ms=1000.0),
                    TurnMetadata(timestamp_ms=2000.0),
                ],
                is_root=True,
            ),
            ConversationMetadata(
                conversation_id="trace_0::sa:a",
                turns=[TurnMetadata(timestamp_ms=2000.0)],
                is_root=False,
                agent_depth=1,
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )

    issuer = AsyncMock()
    issuer.issue_credit.return_value = True
    issuer.acquire_lane_credit = AsyncMock(return_value=True)

    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=[trajectory],
        issuer=issuer,
        dataset=dataset,
    )
    await strategy.setup_phase()
    await strategy.execute_phase()

    assert issuer.acquire_lane_credit.await_count == 1
    assert 0 not in strategy._rootless_lane_outstanding


@pytest.mark.asyncio
async def test_profiling_setup_logs_rootless_lane_count(caplog):
    """PROFILING setup logs how many sampled lanes are rootless (root finished before t*) so an under-target run is diagnosable from the log."""
    rooted_state = ConversationState(
        conversation_id="trace_1",
        x_correlation_id="r1",
        next_turn_index=1,
        agent_depth=0,
    )
    rooted = Trajectory(
        conversation_id="trace_1",
        start_turn_index=1,
        snapshot=TrajectorySnapshot(t_star_ms=5000.0, states=(rooted_state,)),
    )
    dataset = DatasetMetadata(
        conversations=[
            *_children_dataset().conversations,
            ConversationMetadata(
                conversation_id="trace_1",
                turns=[
                    TurnMetadata(timestamp_ms=0.0),
                    TurnMetadata(timestamp_ms=1000.0),
                ],
                is_root=True,
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=[_rootless_trajectory(), rooted],
        dataset=dataset,
    )

    with caplog.at_level(logging.INFO, logger="AgenticReplayTiming"):
        await strategy.setup_phase()

    msgs = [r.getMessage() for r in caplog.records]
    assert any("rootless" in m and "1" in m for m in msgs), msgs


def _burst_lane_trajectory() -> Trajectory:
    """Lane 0: live root + one live child (primed at t*) + two children the trace
    had not started by t* (next_turn_index=0)."""
    return Trajectory(
        conversation_id="trace_0",
        start_turn_index=0,
        snapshot=TrajectorySnapshot(
            t_star_ms=0.0,
            states=(
                ConversationState(
                    conversation_id="trace_0",
                    x_correlation_id="lane-0-root",
                    next_turn_index=1,
                ),
                ConversationState(
                    conversation_id="trace_0",
                    x_correlation_id="lane-0-child-live",
                    next_turn_index=1,
                    agent_depth=1,
                    root_correlation_id="lane-0-root",
                ),
                ConversationState(
                    conversation_id="trace_0",
                    x_correlation_id="lane-0-child-new-a",
                    next_turn_index=0,
                    agent_depth=1,
                    root_correlation_id="lane-0-root",
                ),
                ConversationState(
                    conversation_id="trace_0",
                    x_correlation_id="lane-0-child-new-b",
                    next_turn_index=0,
                    agent_depth=1,
                    root_correlation_id="lane-0-root",
                ),
            ),
        ),
    )


async def _burst_strategy(
    *, requests_per_lane: int | None, duration: float | None = None
) -> tuple[AgenticReplayStrategy, AsyncMock, list[tuple[str, int]]]:
    """Strategy in the pressure stage whose mocked issuer runs admission and the
    send pacer exactly where the real issuer does."""
    strategy, issuer, _, _ = _make_strategy(
        phase=CreditPhase.WARMUP,
        trajectories=[_burst_lane_trajectory()],
        cache_warmup_duration=duration,
        cache_warmup_requests_per_lane=requests_per_lane,
    )
    issuer.set_turn_admission = MagicMock()
    issuer.set_send_pacer = MagicMock()
    await strategy.setup_phase()
    strategy._baseline_correlations.update({"lane-0-root", "lane-0-child-live"})
    strategy._baseline_warmup_turns.update(
        {("lane-0-root", 0), ("lane-0-child-live", 0)}
    )
    issued: list[tuple[str, int]] = []

    sends: set[asyncio.Task] = set()

    async def paced_send(turn: TurnToSend) -> None:
        await strategy._pace_burst_send(turn)
        issued.append((turn.x_correlation_id, turn.turn_index))

    async def issue(turn: TurnToSend) -> bool:
        # Mirrors the real issuer: admission inline, the send in a task that
        # waits for the lane slot so the caller never blocks.
        if strategy._admit_cache_warmup_turn(turn) is TurnAdmission.ADMIT:
            task = asyncio.ensure_future(paced_send(turn))
            sends.add(task)
            task.add_done_callback(sends.discard)
        return True

    strategy._test_sends = sends

    issuer.issue_credit = AsyncMock(side_effect=issue)
    issuer.dispatch_child_turn = AsyncMock(side_effect=issue)
    strategy._accelerated_warmup_started = True
    return strategy, issuer, issued


def _warmup_return(x_correlation_id: str, turn_index: int, *, depth: int = 0) -> Credit:
    return _make_credit(
        conversation_id="trace_0",
        x_correlation_id=x_correlation_id,
        turn_index=turn_index,
        num_turns=4,
        phase=CreditPhase.WARMUP,
        agent_depth=depth,
        root_correlation_id=None if depth == 0 else "lane-0-root",
    )


def _lane_slots_held(strategy: AgenticReplayStrategy, lane: int) -> int:
    """Lane slots held by sent, unreturned pressure turns."""
    return sum(1 for held in strategy._burst_slot_lane.values() if held == lane)


def _assert_lane_slots_full(
    strategy: AgenticReplayStrategy, lane: int, cap: int
) -> None:
    """Every one of the lane's ``cap`` slots is held and none is free."""
    assert _lane_slots_held(strategy, lane) == cap
    assert strategy._burst_sem_by_lane[lane].locked()


async def _return_credit(strategy: AgenticReplayStrategy, credit: Credit) -> None:
    """Deliver a warmup return the way the callback handler does."""
    strategy.observe_credit_return(credit)
    await strategy._handle_accelerated_warmup_return(credit)


@pytest.mark.asyncio
async def test_cache_pressure_admits_every_state_at_once_and_paces_sends():
    strategy, _, issued = await _burst_strategy(requests_per_lane=10)
    trajectory = strategy.conversation_source.trajectories[0]

    await strategy._dispatch_accelerated_trajectory(trajectory, 0)
    for _ in range(3):
        await asyncio.sleep(0)
    # All four first turns are admitted (quota 4 of 10) but only the two
    # streams the trace had live at t* are sent; the other two wait for a slot.
    assert strategy._cache_warmup_requests_by_lane[0] == 4
    _assert_lane_slots_full(strategy, 0, cap=2)
    assert issued == [("lane-0-root", 1), ("lane-0-child-live", 1)]
    assert len(strategy._test_sends) == 2

    await _return_credit(strategy, _warmup_return("lane-0-root", 1))
    for _ in range(3):
        await asyncio.sleep(0)
    # The freed slot goes to the next waiting first turn; the root's follow-up
    # was admitted at return time (quota 5) and now waits for a slot itself.
    assert issued[2:] == [("lane-0-child-new-a", 0)]
    assert strategy._cache_warmup_requests_by_lane[0] == 5
    _assert_lane_slots_full(strategy, 0, cap=2)

    await _return_credit(strategy, _warmup_return("lane-0-child-live", 1, depth=1))
    for _ in range(3):
        await asyncio.sleep(0)
    assert issued[3:] == [("lane-0-child-new-b", 0)]
    await _return_credit(strategy, _warmup_return("lane-0-child-new-a", 0, depth=1))
    for _ in range(3):
        await asyncio.sleep(0)
    assert issued[4:] == [("lane-0-root", 2)]
    for task in list(strategy._test_sends):
        task.cancel()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "requests_per_lane, duration",
    [
        pytest.param(10, None, id="count_mode"),
        pytest.param(None, 5.0, id="duration_mode"),
    ],
)  # fmt: skip
async def test_cache_pressure_installs_admission_and_pacer_in_both_modes(
    requests_per_lane: int | None, duration: float | None
):
    strategy, issuer, _ = await _burst_strategy(
        requests_per_lane=requests_per_lane, duration=duration
    )

    issuer.set_turn_admission.assert_called_once_with(strategy._admit_cache_warmup_turn)
    issuer.set_send_pacer.assert_called_once_with(
        strategy._pace_burst_send, on_unsent=strategy._on_pressure_turn_unsent
    )


@pytest.mark.asyncio
async def test_cache_pressure_duration_mode_paces_sends_without_a_quota():
    strategy, _, issued = await _burst_strategy(requests_per_lane=None, duration=5.0)
    trajectory = strategy.conversation_source.trajectories[0]

    await strategy._dispatch_accelerated_trajectory(trajectory, 0)
    for _ in range(3):
        await asyncio.sleep(0)

    # All four first turns are admitted, and only the lane's two slots send.
    assert issued == [("lane-0-root", 1), ("lane-0-child-live", 1)]
    assert len(strategy._test_sends) == 2
    for task in list(strategy._test_sends):
        task.cancel()


@pytest.mark.asyncio
async def test_cache_pressure_unsent_turn_frees_its_lane_slot():
    strategy, issuer, issued = await _burst_strategy(requests_per_lane=10)
    trajectory = strategy.conversation_source.trajectories[0]
    on_unsent = issuer.set_send_pacer.call_args.kwargs["on_unsent"]

    await strategy._dispatch_accelerated_trajectory(trajectory, 0)
    for _ in range(3):
        await asyncio.sleep(0)
    assert issued == [("lane-0-root", 1), ("lane-0-child-live", 1)]

    # The issuer reports a turn that took a lane slot but was never sent.
    unsent = TurnToSend(
        conversation_id="trace_0",
        x_correlation_id="lane-0-root",
        turn_index=1,
        num_turns=4,
    )
    on_unsent(unsent)
    on_unsent(unsent)
    for _ in range(3):
        await asyncio.sleep(0)

    # Exactly one slot came back: one waiting turn is sent, not two.
    assert issued[2:] == [("lane-0-child-new-a", 0)]
    _assert_lane_slots_full(strategy, 0, cap=2)
    for task in list(strategy._test_sends):
        task.cancel()


@pytest.mark.asyncio
async def test_cache_pressure_unsent_first_turns_reach_the_profiling_handoff():
    strategy, issuer, issued = await _burst_strategy(
        requests_per_lane=None, duration=5.0
    )
    trajectory = strategy.conversation_source.trajectories[0]
    on_unsent = issuer.set_send_pacer.call_args.kwargs["on_unsent"]

    await strategy._dispatch_accelerated_trajectory(trajectory, 0)
    for _ in range(3):
        await asyncio.sleep(0)
    assert issued == [("lane-0-root", 1), ("lane-0-child-live", 1)]

    # The duration ends with two first turns still queued behind the lane's
    # slots; the issuer drops them and reports each one.
    admitted = [
        call.args[0]
        for call in (
            *issuer.issue_credit.call_args_list,
            *issuer.dispatch_child_turn.call_args_list,
        )
    ]
    queued = [turn for turn in admitted if turn.turn_index == 0]
    assert len(queued) == 2
    for task in list(strategy._test_sends):
        task.cancel()
    for turn in queued:
        on_unsent(turn)

    # Streams with no returned credit would otherwise be missing from profiling.
    handoff = {
        (state.x_correlation_id, state.next_turn_index)
        for state in strategy._build_handoff_states()[0]
    }
    assert {("lane-0-child-new-a", 0), ("lane-0-child-new-b", 0)} <= handoff


@pytest.mark.asyncio
async def test_finalize_phase_cancels_paced_sends():
    strategy, issuer, _ = await _burst_strategy(requests_per_lane=10)
    issuer.cancel_paced_sends.return_value = 2

    await strategy.finalize_phase()

    issuer.cancel_paced_sends.assert_called_once_with()


@pytest.mark.asyncio
async def test_cache_pressure_quota_is_consumed_in_dispatch_order():
    strategy, _, issued = await _burst_strategy(requests_per_lane=2)
    trajectory = strategy.conversation_source.trajectories[0]
    await strategy._dispatch_accelerated_trajectory(trajectory, 0)
    for _ in range(3):
        await asyncio.sleep(0)
    # The first two states take the quota and are sent; the rest defer into
    # the profiling handoff exactly as an all-at-once dispatch would.
    assert issued == [("lane-0-root", 1), ("lane-0-child-live", 1)]
    assert set(strategy._quota_handoff_turns) == {
        ("trace_0", "lane-0-child-new-a", 0),
        ("trace_0", "lane-0-child-new-b", 0),
    }


@pytest.mark.asyncio
async def test_cache_pressure_slot_is_released_on_every_return():
    strategy, _, issued = await _burst_strategy(requests_per_lane=10)
    trajectory = strategy.conversation_source.trajectories[0]
    await strategy._dispatch_accelerated_trajectory(trajectory, 0)
    for _ in range(3):
        await asyncio.sleep(0)
    _assert_lane_slots_full(strategy, 0, cap=2)
    # A return the orchestrator intercepts only reaches observe_credit_return.
    strategy.observe_credit_return(_warmup_return("lane-0-child-live", 1, depth=1))
    for _ in range(3):
        await asyncio.sleep(0)
    _assert_lane_slots_full(strategy, 0, cap=2)  # slot moved to child-new-a
    assert issued[2:] == [("lane-0-child-new-a", 0)]
    assert ("lane-0-child-live", 1) not in strategy._burst_slot_lane
    for task in list(strategy._test_sends):
        task.cancel()


@pytest.mark.asyncio
async def test_on_tree_drained_finite_dispatch_failure_propagates_to_replay_gate():
    """In finite replay, when a drained tree triggers root dispatch that fails
    (e.g. unspawnable trace), the error is caught and routed to replay_gate.fail_finite.
    """
    scheduler = MagicMock()
    executed_tasks = []
    scheduler.execute_async.side_effect = lambda coro: executed_tasks.append(coro)

    strategy, issuer, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=[Trajectory(conversation_id="trace_0", start_turn_index=0)],
        scheduler=scheduler,
    )
    strategy.config.finite_replay = True
    strategy._finite_roots = deque(["unknown_trace"])
    strategy._correlation_to_lane["tree_corr"] = 0
    strategy._root_to_lane["tree_corr"] = 0
    strategy._session_marker["tree_corr"] = "marker"
    strategy._finite_active_lanes = {0}

    strategy._on_tree_drained("tree_corr", CreditPhase.PROFILING)

    assert len(executed_tasks) == 1
    await executed_tasks[0]

    issuer.replay_gate.fail_finite.assert_called_once()
    err = issuer.replay_gate.fail_finite.call_args.args[0]
    assert isinstance(err, RuntimeError)
    assert "not spawnable" in str(err)


@pytest.mark.asyncio
async def test_on_tree_drained_finite_root_refused_propagates_to_replay_gate():
    """In finite replay, when a drained tree recycles into a root whose credit
    issuance is refused, RuntimeError is caught and routed to replay_gate.fail_finite.
    """
    scheduler = MagicMock()
    executed_tasks = []
    scheduler.execute_async.side_effect = lambda coro: executed_tasks.append(coro)

    issuer = AsyncMock()
    issuer.issue_credit.return_value = False
    issuer.replay_gate = MagicMock()

    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=[Trajectory(conversation_id="trace_0", start_turn_index=0)],
        issuer=issuer,
        scheduler=scheduler,
    )
    strategy.config.finite_replay = True
    strategy._finite_roots = deque(["trace_0"])
    strategy._correlation_to_lane["tree_corr"] = 0
    strategy._root_to_lane["tree_corr"] = 0
    strategy._finite_active_lanes = {0}

    strategy._on_tree_drained("tree_corr", CreditPhase.PROFILING)

    assert len(executed_tasks) == 1
    await executed_tasks[0]

    issuer.replay_gate.fail_finite.assert_called_once()
    err = issuer.replay_gate.fail_finite.call_args.args[0]
    assert isinstance(err, RuntimeError)
    assert "was refused" in str(err)


@pytest.mark.asyncio
async def test_finite_replay_final_background_child_error_tree_drain_does_not_dispatch_next_root():
    """In finite replay with concurrency 1, when an active root's background child fails,
    its terminal return records a fatal phase error before child cleanup.
    When the SessionTreeRegistry drain callback fires, the fatal admission
    guard in _on_tree_drained prevents the next queued root from being popped and issued.
    """
    scheduler = MagicMock()
    executed_tasks = []
    scheduler.execute_async.side_effect = lambda coro: executed_tasks.append(coro)

    issuer = AsyncMock()
    issuer.issue_credit = AsyncMock(return_value=True)
    issuer.replay_gate = MagicMock()

    cm = MagicMock()
    registry = SessionTreeRegistry(cm)

    progress = PhaseProgressTracker(
        CreditPhaseConfig(
            phase=CreditPhase.PROFILING,
            timing_mode=TimingMode.AGENTIC_REPLAY,
        )
    )

    strategy, _, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=[Trajectory(conversation_id="root_1", start_turn_index=0)],
        issuer=issuer,
        scheduler=scheduler,
    )
    strategy._progress = progress
    strategy.config.finite_replay = True
    strategy._finite_roots = deque(["root_2"])
    strategy._correlation_to_lane["root_1_corr"] = 0
    strategy._root_to_lane["root_1_corr"] = 0
    strategy._session_marker["root_1_corr"] = "marker"
    strategy._finite_active_lanes = {0}
    strategy._session_tree_registry = registry

    # Wire drain callback to strategy
    registry.set_drain_callback(strategy._on_tree_drained)

    # Open root_1 in registry with 1 descendant
    registry.open_tree("root_1_corr", CreditPhase.PROFILING, root_pending=True)
    registry.register_descendants("root_1_corr", 1)

    # Root turn finishes first, leaving tree held by 1 descendant
    registry.on_root_terminal("root_1_corr")
    assert registry.open_count() == 1

    handler = CreditCallbackHandler(cm, session_tree_registry=registry)
    handler.register_phase(
        phase=CreditPhase.PROFILING,
        progress=progress,
        lifecycle=MagicMock(is_complete=False),
        stop_checker=MagicMock(),
        strategy=strategy,
    )

    orchestrator = MagicMock()

    async def fake_on_child_errored(child_corr: str) -> None:
        # Descendant cleanup notifies registry that child is done, draining the active tree
        registry.on_descendant_done("root_1_corr")

    orchestrator.on_child_errored = AsyncMock(side_effect=fake_on_child_errored)
    handler.set_branch_orchestrator(orchestrator, phase=CreditPhase.PROFILING)

    strategy.observe_credit_return = MagicMock(
        side_effect=RuntimeError(
            "Finite replay terminal request failed for 'root_1::sa:0'"
        )
    )

    child_credit = Credit(
        id=1,
        phase=CreditPhase.PROFILING,
        conversation_id="root_1::sa:0",
        x_correlation_id="child_corr",
        turn_index=0,
        num_turns=1,
        issued_at_ns=0,
        agent_depth=1,
        parent_correlation_id="root_1_corr",
        root_correlation_id="root_1_corr",
        finite_replay=True,
    )
    child_return = CreditReturn(
        credit=child_credit,
        cancelled=False,
        first_token_sent=False,
        error="HTTP 500 Internal Server Error",
    )

    await handler.on_credit_return("worker-1", child_return)

    # Fatal error recorded on progress before child cleanup
    assert isinstance(progress.fatal_error, RuntimeError)
    assert "Finite replay terminal request failed" in str(progress.fatal_error)
    assert progress.all_credits_sent_event.is_set()

    # Child cleanup ran and tree was drained in the registry
    orchestrator.on_child_errored.assert_awaited_once_with("child_corr")
    assert registry.open_count() == 0

    # Next root (root_2) was not popped or dispatched
    assert len(strategy._finite_roots) == 1
    assert strategy._finite_roots[0] == "root_2"
    assert len(executed_tasks) == 0
    issuer.issue_credit.assert_not_called()


@pytest.mark.asyncio
async def test_dispatch_finite_root_on_lane_admits_no_root_when_fatal():
    """Fatal admission guard prevents popping _finite_roots or issuing credit."""
    strategy, issuer, _, _ = _make_strategy(
        phase=CreditPhase.PROFILING,
        trajectories=[Trajectory(conversation_id="root_1", start_turn_index=0)],
    )
    progress = PhaseProgressTracker(
        CreditPhaseConfig(
            phase=CreditPhase.PROFILING,
            timing_mode=TimingMode.AGENTIC_REPLAY,
        )
    )
    progress.record_fatal_error(RuntimeError("phase failed"))
    strategy._progress = progress
    strategy.config.finite_replay = True
    strategy._finite_roots = deque(["root_2"])
    strategy._finite_active_lanes = {0}

    await strategy._dispatch_finite_root_on_lane(0)

    assert len(strategy._finite_roots) == 1
    assert strategy._finite_roots[0] == "root_2"
    assert 0 not in strategy._finite_active_lanes
    issuer.issue_credit.assert_not_called()


class _WiredPhase:
    """One phase wired like ``PhaseRunner``: real issuer, branch orchestrator,
    strategy and callback handler over a recording router."""

    def __init__(
        self,
        phase: CreditPhase,
        src: TrajectorySource,
        *,
        requests_per_lane: int | None = None,
        cache_warmup_duration_sec: float | None = None,
        total_expected_requests: int | None = None,
    ) -> None:
        self.sent: list[Credit] = []
        self.delays: list[float] = []
        self._tasks: list[asyncio.Task[object]] = []
        self._pending_scheduled: list[Awaitable[object]] = []
        router = MagicMock()
        router.send_credit = AsyncMock(side_effect=self._record)
        concurrency = MagicMock()
        concurrency.acquire_session_slot = AsyncMock(return_value=True)
        concurrency.acquire_request_slot = AsyncMock(return_value=True)
        concurrency.acquire_prefill_slot = AsyncMock(return_value=True)
        cancellation = MagicMock()
        cancellation.next_cancellation_delay_ns.return_value = None
        phase_cfg = CreditPhaseConfig(
            phase=phase,
            timing_mode=TimingMode.AGENTIC_REPLAY,
            total_expected_requests=total_expected_requests,
            concurrency=len(src.trajectories),
            warmup_requests_per_lane=requests_per_lane,
        )
        progress = PhaseProgressTracker(phase_cfg)
        if total_expected_requests is not None:
            from aiperf.common.monotonic_clock import MonotonicClock
            from aiperf.timing.phase.lifecycle import PhaseLifecycle
            from aiperf.timing.phase.stop_conditions import StopConditionChecker

            lifecycle = PhaseLifecycle(phase_cfg, MonotonicClock())
            lifecycle.start()
            stop_checker = StopConditionChecker(phase_cfg, lifecycle, progress._counter)
        else:
            lifecycle = MagicMock(is_complete=False, was_cancelled=False)
            lifecycle.now_ns.return_value = 0
            stop_checker = MagicMock()
        self.progress = progress
        self.concurrency = concurrency
        self.router = router
        issuer = CreditIssuer(
            phase=phase,
            stop_checker=stop_checker,
            progress=progress,
            concurrency_manager=concurrency,
            credit_router=router,
            cancellation_policy=cancellation,
            lifecycle=lifecycle,
        )
        self.orchestrator = BranchOrchestrator(
            conversation_source=src,
            credit_issuer=issuer,
            allow_accelerated_warmup=phase == CreditPhase.WARMUP,
        )
        scheduler = MagicMock()
        scheduler.schedule_later.side_effect = (
            self._defer_duration_cutoff
            if cache_warmup_duration_sec is not None
            else self._run_now
        )
        self.scheduler = scheduler
        cfg = MagicMock()
        cfg.phase = phase
        cfg.concurrency = len(src.trajectories)
        cfg.finite_replay = False
        cfg.agentic_cache_warmup_duration_sec = cache_warmup_duration_sec
        cfg.warmup_requests_per_lane = requests_per_lane
        self.stop_checker = stop_checker
        self.lifecycle = lifecycle
        self.strategy = AgenticReplayStrategy(
            config=cfg,
            conversation_source=src,
            scheduler=scheduler,
            stop_checker=stop_checker,
            credit_issuer=issuer,
            lifecycle=lifecycle,
            branch_orchestrator=self.orchestrator,
        )
        self._handler = CreditCallbackHandler(concurrency)
        self._handler.register_phase(
            phase=phase,
            progress=progress,
            lifecycle=lifecycle,
            stop_checker=stop_checker,
            strategy=self.strategy,
        )
        self._handler.set_branch_orchestrator(self.orchestrator, phase=phase)

    async def _record(self, credit: Credit) -> None:
        self.sent.append(credit)

    def _run_now(
        self, delay: float, coro: Awaitable[object], **_kwargs: object
    ) -> None:
        self.delays.append(delay)
        self._tasks.append(asyncio.create_task(coro))

    def _defer_duration_cutoff(
        self, delay: float, coro: Awaitable[object], **_kwargs: object
    ) -> None:
        if getattr(coro, "__qualname__", "").endswith("_finish_accelerated_warmup"):
            self.delays.append(delay)
            self._pending_scheduled.append(coro)
            return
        self._run_now(delay, coro, **_kwargs)

    async def fire_scheduled(self) -> None:
        pending, self._pending_scheduled = self._pending_scheduled, []
        for coro in pending:
            await coro

    async def start(self) -> None:
        await self.strategy.setup_phase()
        await self.strategy.execute_phase()
        await self.settle()

    async def settle(self) -> None:
        for _ in range(5):
            await asyncio.sleep(0)

    def sent_turns(self, x_correlation_id: str) -> list[int]:
        return [
            c.turn_index for c in self.sent if c.x_correlation_id == x_correlation_id
        ]

    async def complete(self, conversation_id: str, turn_index: int) -> None:
        """Return the sent credit for one turn through the callback handler."""
        credit = next(
            c
            for c in self.sent
            if (c.conversation_id, c.turn_index) == (conversation_id, turn_index)
        )
        await self._handler.on_credit_return("worker", CreditReturn(credit=credit))
        await self.settle()


def _two_gate_dataset() -> DatasetMetadata:
    """trace_0 spawns one subagent on turn 1 (joined by turn 2) and another on
    turn 2 (joined by turn 3); trace_1 is a plain four-turn root."""

    def join(branch_id: str) -> list[TurnPrerequisite]:
        return [TurnPrerequisite(kind=PrerequisiteKind.SPAWN_JOIN, branch_id=branch_id)]

    def branch(branch_id: str, child_id: str) -> ConversationBranchInfo:
        return ConversationBranchInfo(
            branch_id=branch_id,
            child_conversation_ids=[child_id],
            mode=ConversationBranchMode.SPAWN,
        )

    def subagent(conversation_id: str, timestamp_ms: float) -> ConversationMetadata:
        return ConversationMetadata(
            conversation_id=conversation_id,
            turns=[TurnMetadata(timestamp_ms=timestamp_ms)],
            is_root=False,
            agent_depth=1,
            parent_conversation_id="trace_0",
        )

    return DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(timestamp_ms=0.0),
                    TurnMetadata(timestamp_ms=1000.0, branch_ids=["b0"]),
                    TurnMetadata(
                        timestamp_ms=5000.0,
                        prerequisites=join("b0"),
                        branch_ids=["b1"],
                    ),
                    TurnMetadata(timestamp_ms=9000.0, prerequisites=join("b1")),
                ],
                branches=[
                    branch("b0", "trace_0::sa:0"),
                    branch("b1", "trace_0::sa:1"),
                ],
            ),
            subagent("trace_0::sa:0", 2000.0),
            subagent("trace_0::sa:1", 6000.0),
            ConversationMetadata(
                conversation_id="trace_1",
                turns=[TurnMetadata(timestamp_ms=1000.0 * i) for i in range(4)],
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )


@pytest.mark.asyncio
async def test_quota_deferred_join_resumes_in_profiling():
    """A join released after its lane spent the warmup quota is handed to
    profiling as a dispatchable parent, so the lane keeps sending."""
    src = _build_real_trajectory_source(
        0,
        0,
        [
            Trajectory(
                conversation_id=trace_id,
                start_turn_index=0,
                x_correlation_id=root,
                snapshot=TrajectorySnapshot(
                    t_star_ms=500.0,
                    states=(
                        ConversationState(
                            conversation_id=trace_id,
                            x_correlation_id=root,
                            next_turn_index=1,
                        ),
                    ),
                ),
            )
            for trace_id, root in (("trace_0", "root-0"), ("trace_1", "root-1"))
        ],
        dataset=_two_gate_dataset(),
    )

    warmup = _WiredPhase(CreditPhase.WARMUP, src, requests_per_lane=2)
    await warmup.start()
    await warmup.complete("trace_0", 0)
    await warmup.complete("trace_1", 0)
    # Lane 0 spends its quota on root turn 1 and the subagent it spawns, while
    # lane 1 is still under quota, so releases are not paused yet.
    await warmup.complete("trace_0", 1)
    await warmup.complete("trace_0::sa:0", 0)
    assert ("trace_0", "root-0", 2) in warmup.strategy._quota_handoff_turns
    assert warmup.orchestrator.stats.parents_suspended == 1
    assert warmup.orchestrator.stats.parents_resumed == 0
    await warmup.complete("trace_1", 1)
    await warmup.complete("trace_1", 2)
    await warmup.strategy.finalize_phase()

    profiling = _WiredPhase(CreditPhase.PROFILING, src)
    await profiling.start()

    # The parent's gated turn fires once, at its recorded offset after lane 1.
    assert profiling.sent_turns("root-0") == [2]
    assert profiling.delays == [pytest.approx(2.0)]
    assert profiling.orchestrator.stats.parents_resumed == 1

    # The next gate of the same parent still suspends and resumes it.
    await profiling.complete("trace_0", 2)
    await profiling.complete("trace_0::sa:1", 0)
    assert profiling.sent_turns("root-0") == [2, 3]
    assert profiling.orchestrator.stats.parents_suspended == 1
    assert profiling.orchestrator.stats.parents_resumed == 2


def _nested_subagent_dataset() -> DatasetMetadata:
    """trace_0 spawns depth-1 sub-agent sa:0 on turn 0; sa:0 has turn 0 primed
    before t*, spawns depth-2 grandchild gc:0 on turn 1, and joins it on turn 2."""

    def branch(branch_id: str, child_id: str) -> ConversationBranchInfo:
        return ConversationBranchInfo(
            branch_id=branch_id,
            child_conversation_ids=[child_id],
            mode=ConversationBranchMode.SPAWN,
        )

    def join(branch_id: str) -> list[TurnPrerequisite]:
        return [TurnPrerequisite(kind=PrerequisiteKind.SPAWN_JOIN, branch_id=branch_id)]

    return DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace_0",
                turns=[
                    TurnMetadata(timestamp_ms=0.0, branch_ids=["b0"]),
                    TurnMetadata(timestamp_ms=5000.0),
                ],
                branches=[branch("b0", "trace_0::sa:0")],
            ),
            ConversationMetadata(
                conversation_id="trace_0::sa:0",
                turns=[
                    TurnMetadata(timestamp_ms=1000.0),
                    TurnMetadata(timestamp_ms=2000.0, branch_ids=["b1"]),
                    TurnMetadata(timestamp_ms=4000.0, prerequisites=join("b1")),
                ],
                branches=[branch("b1", "trace_0::sa:0::gc:0")],
                is_root=False,
                agent_depth=1,
                parent_conversation_id="trace_0",
            ),
            ConversationMetadata(
                conversation_id="trace_0::sa:0::gc:0",
                turns=[TurnMetadata(timestamp_ms=3000.0)],
                is_root=False,
                agent_depth=2,
                parent_conversation_id="trace_0::sa:0",
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )


def _nested_subagent_source() -> TrajectorySource:
    return _build_real_trajectory_source(
        0,
        0,
        [
            Trajectory(
                conversation_id="trace_0",
                start_turn_index=0,
                x_correlation_id="root-0",
                snapshot=TrajectorySnapshot(
                    t_star_ms=1500.0,
                    states=(
                        ConversationState(
                            conversation_id="trace_0",
                            x_correlation_id="root-0",
                            next_turn_index=1,
                            root_correlation_id="root-0",
                        ),
                        ConversationState(
                            conversation_id="trace_0::sa:0",
                            x_correlation_id="sa-0",
                            next_turn_index=1,
                            agent_depth=1,
                            parent_correlation_id="root-0",
                            root_correlation_id="root-0",
                        ),
                    ),
                ),
            )
        ],
        dataset=_nested_subagent_dataset(),
    )


@pytest.mark.asyncio
async def test_duration_warmup_cutoff_defers_subagent_child_into_profiling() -> None:
    """A depth-1 sub-agent returning after _finish_accelerated_warmup() stops
    issuing must defer its newly spawned grandchild into profiling instead of
    rolling it back as REJECTED."""
    src = _nested_subagent_source()
    warmup = _WiredPhase(CreditPhase.WARMUP, src, cache_warmup_duration_sec=1.0)
    warmup.stop_checker.can_send_any_turn.return_value = True
    warmup.stop_checker.can_send_child_turn.return_value = True
    await warmup.start()
    # Both baseline primers (trace_0 turn 0 and sa-0 turn 0) return -> starts
    # accelerated warmup, which dispatches trace_0 turn 1 and sa-0 turn 1.
    await warmup.complete("trace_0", 0)
    await warmup.complete("trace_0::sa:0", 0)
    assert any(
        (c.conversation_id, c.turn_index) == ("trace_0::sa:0", 1) for c in warmup.sent
    )

    # Duration cutoff stops issuing while sa-0 turn 1 is still in flight.
    await warmup.fire_scheduled()
    assert warmup.strategy.credit_issuer._issuing_stopped is True

    # sa-0 turn 1 returns after stop_issuing() and spawns gc-0.
    await warmup.complete("trace_0::sa:0", 1)

    assert warmup.orchestrator.stats.children_truncated == 0
    assert warmup.orchestrator.stats.parents_suspended == 1
    assert any(
        turn.conversation_id == "trace_0::sa:0::gc:0"
        and turn.turn_index == 0
        and turn.agent_depth == 2
        for turn in warmup.strategy._quota_handoff_turns.values()
    )
    assert not any(c.conversation_id == "trace_0::sa:0::gc:0" for c in warmup.sent)

    await warmup.strategy.finalize_phase()
    handoff_states = {
        (state.conversation_id, state.next_turn_index): state
        for state in src.trajectories[0].snapshot.states
    }
    assert handoff_states[("trace_0::sa:0", 2)].waiting_on_children is True
    assert handoff_states[("trace_0::sa:0::gc:0", 0)].waiting_on_children is False

    # Profiling runs the deferred grandchild and resumes sa-0 at its join turn.
    profiling = _WiredPhase(CreditPhase.PROFILING, src)
    profiling.stop_checker.can_send_any_turn.return_value = True
    profiling.stop_checker.can_send_child_turn.return_value = True
    await profiling.start()
    assert [
        c.turn_index
        for c in profiling.sent
        if c.conversation_id == "trace_0::sa:0::gc:0"
    ] == [0]
    assert profiling.sent_turns("sa-0") == []

    await profiling.complete("trace_0::sa:0::gc:0", 0)
    assert profiling.sent_turns("sa-0") == [2]


@pytest.mark.asyncio
async def test_duration_warmup_cutoff_after_cancel_rejects_subagent_child() -> None:
    """If the phase is cancelled after _finish_accelerated_warmup(), a ready
    child spawned by an in-flight sub-agent is still rejected and rolled back."""
    src = _nested_subagent_source()
    warmup = _WiredPhase(CreditPhase.WARMUP, src, cache_warmup_duration_sec=1.0)
    warmup.stop_checker.can_send_any_turn.return_value = True
    warmup.stop_checker.can_send_child_turn.return_value = True
    await warmup.start()
    await warmup.complete("trace_0", 0)
    await warmup.complete("trace_0::sa:0", 0)

    await warmup.fire_scheduled()
    warmup.lifecycle.was_cancelled = True
    warmup.stop_checker.can_send_child_turn.return_value = False
    warmup.stop_checker.can_send_any_turn.return_value = False

    await warmup.complete("trace_0::sa:0", 1)

    assert warmup.orchestrator.stats.children_truncated == 1
    assert not any(
        turn.conversation_id == "trace_0::sa:0::gc:0"
        for turn in warmup.strategy._quota_handoff_turns.values()
    )
    assert not any(c.conversation_id == "trace_0::sa:0::gc:0" for c in warmup.sent)
    assert list(warmup.orchestrator._child_to_join) == ["sa-0"]


@pytest.mark.asyncio
async def test_request_count_warmup_cap_defers_subagent_child_into_profiling() -> None:
    """Under warmup_requests_per_lane, hitting the global request cap (without
    mark_sending_complete) defers a spawned child into profiling instead of
    dropping it, and profiling dispatches it and resumes its parent join once."""
    src = _nested_subagent_source()
    # 2 baseline primers (trace_0 t0, sa-0 t0) + 2 pressure requests (trace_0 t1, sa-0 t1)
    # -> total_expected_requests = 4 hits right when sa-0 t1 is issued.
    warmup = _WiredPhase(
        CreditPhase.WARMUP,
        src,
        requests_per_lane=2,
        total_expected_requests=4,
    )

    await warmup.start()
    await warmup.complete("trace_0", 0)
    await warmup.complete("trace_0::sa:0", 0)
    assert warmup.progress._counter.requests_sent == 4
    assert warmup.stop_checker.can_send_child_turn() is False
    assert warmup.strategy.credit_issuer._issuing_stopped is False

    # sa-0 turn 1 returns after the request cap is hit and spawns gc-0.
    await warmup.complete("trace_0::sa:0", 1)

    assert warmup.orchestrator.stats.children_truncated == 0
    assert warmup.orchestrator.stats.parents_suspended == 1
    assert any(
        turn.conversation_id == "trace_0::sa:0::gc:0"
        and turn.turn_index == 0
        and turn.agent_depth == 2
        for turn in warmup.strategy._quota_handoff_turns.values()
    )

    await warmup.strategy.finalize_phase()
    profiling = _WiredPhase(CreditPhase.PROFILING, src)
    profiling.stop_checker.can_send_any_turn.return_value = True
    profiling.stop_checker.can_send_child_turn.return_value = True
    await profiling.start()
    assert [
        c.turn_index
        for c in profiling.sent
        if c.conversation_id == "trace_0::sa:0::gc:0"
    ] == [0]
    await profiling.complete("trace_0::sa:0::gc:0", 0)
    assert profiling.sent_turns("sa-0") == [2]


@pytest.mark.asyncio
async def test_request_count_warmup_cap_during_slot_wait_defers_child() -> None:
    """A child already past replay_gate and waiting for a prefill slot when
    total_expected_requests is reached defers instead of rejecting."""
    src = _nested_subagent_source()
    warmup = _WiredPhase(
        CreditPhase.WARMUP,
        src,
        requests_per_lane=1,
        total_expected_requests=1,
    )

    waiting = asyncio.Event()
    release = asyncio.Event()

    async def wait_for_prefill(
        _phase: CreditPhase, can_proceed: Callable[[], bool]
    ) -> bool:
        waiting.set()
        await release.wait()
        return can_proceed()

    warmup.concurrency.acquire_prefill_slot.side_effect = wait_for_prefill
    child = TurnToSend(
        conversation_id="trace_0::sa:0::gc:0",
        x_correlation_id="gc-0",
        turn_index=0,
        num_turns=1,
        agent_depth=2,
        parent_correlation_id="sa-0",
        root_correlation_id="root-0",
    )
    warmup.strategy.credit_issuer.set_handoff_deferred_callback(
        warmup.strategy._record_quota_handoff_turn
    )
    task = asyncio.create_task(warmup.strategy.credit_issuer.dispatch_child_turn(child))
    await waiting.wait()
    # Reach total_expected_requests while child waits for a prefill slot.
    warmup.progress._counter.increment_sent(child)
    assert warmup.stop_checker.can_send_child_turn() is False
    release.set()

    result = await task
    assert result is ChildDispatchResult.DEFERRED
    assert (
        "trace_0::sa:0::gc:0",
        "gc-0",
        0,
    ) in warmup.strategy._quota_handoff_turns


@pytest.mark.asyncio
async def test_request_count_warmup_cancel_rejects_subagent_child() -> None:
    """Cancellation during warmup_requests_per_lane still rejects a ready child."""
    src = _nested_subagent_source()
    warmup = _WiredPhase(
        CreditPhase.WARMUP,
        src,
        requests_per_lane=10,
        total_expected_requests=10,
    )

    await warmup.start()
    await warmup.complete("trace_0", 0)
    await warmup.complete("trace_0::sa:0", 0)

    warmup.lifecycle.cancel()
    await warmup.complete("trace_0::sa:0", 1)

    assert warmup.orchestrator.stats.children_truncated == 1
    assert not any(
        turn.conversation_id == "trace_0::sa:0::gc:0"
        for turn in warmup.strategy._quota_handoff_turns.values()
    )


@pytest.mark.asyncio
async def test_request_count_warmup_cap_defers_join_turn_exactly_once_in_profiling() -> (
    None
):
    """Under warmup_requests_per_lane, a join released after the request cap hits
    defers without incrementing joins_suppressed and dispatches once in profiling."""
    src = _build_real_trajectory_source(
        0,
        0,
        [
            Trajectory(
                conversation_id="trace_0",
                start_turn_index=0,
                x_correlation_id="root-0",
                snapshot=TrajectorySnapshot(
                    t_star_ms=500.0,
                    states=(
                        ConversationState(
                            conversation_id="trace_0",
                            x_correlation_id="root-0",
                            next_turn_index=1,
                        ),
                    ),
                ),
            )
        ],
        dataset=_two_gate_dataset(),
    )

    # 1 primer (t0) + 2 pressure requests (t1, sa:0 t0) hits cap of 3.
    warmup = _WiredPhase(
        CreditPhase.WARMUP,
        src,
        requests_per_lane=2,
        total_expected_requests=3,
    )
    await warmup.start()
    await warmup.complete("trace_0", 0)
    await warmup.complete("trace_0", 1)
    assert warmup.progress._counter.requests_sent == 3
    assert warmup.orchestrator.stats.parents_suspended == 1

    await warmup.complete("trace_0::sa:0", 0)
    assert warmup.orchestrator.stats.joins_suppressed == 0
    assert warmup.orchestrator.stats.parents_resumed == 0
    assert ("trace_0", "root-0", 2) in warmup.strategy._quota_handoff_turns

    await warmup.strategy.finalize_phase()
    profiling = _WiredPhase(CreditPhase.PROFILING, src)
    profiling.stop_checker.can_send_any_turn.return_value = True
    profiling.stop_checker.can_send_child_turn.return_value = True
    await profiling.start()

    assert profiling.sent_turns("root-0") == [2]
    assert profiling.orchestrator.stats.parents_resumed == 1


@pytest.mark.asyncio
async def test_duration_warmup_cutoff_defers_join_turn_exactly_once_in_profiling() -> (
    None
):
    """A join released after mark_sending_complete() defers cleanly without
    incrementing joins_suppressed and dispatches exactly once in profiling."""
    src = _build_real_trajectory_source(
        0,
        0,
        [
            Trajectory(
                conversation_id="trace_0",
                start_turn_index=0,
                x_correlation_id="root-0",
                snapshot=TrajectorySnapshot(
                    t_star_ms=500.0,
                    states=(
                        ConversationState(
                            conversation_id="trace_0",
                            x_correlation_id="root-0",
                            next_turn_index=1,
                        ),
                    ),
                ),
            )
        ],
        dataset=_two_gate_dataset(),
    )

    warmup = _WiredPhase(CreditPhase.WARMUP, src, cache_warmup_duration_sec=1.0)
    warmup.stop_checker.can_send_any_turn.return_value = True
    warmup.stop_checker.can_send_child_turn.return_value = True
    await warmup.start()
    await warmup.complete("trace_0", 0)
    # Turn 1 spawns trace_0::sa:0 and suspends root-0 waiting on turn 2.
    await warmup.complete("trace_0", 1)
    assert warmup.orchestrator.stats.parents_suspended == 1

    # Duration cutoff fires while trace_0::sa:0 is still in flight.
    await warmup.fire_scheduled()
    assert warmup.strategy.credit_issuer._issuing_stopped is True

    # Child finishes after cutoff -> join turn defers cleanly.
    await warmup.complete("trace_0::sa:0", 0)
    assert warmup.orchestrator.stats.joins_suppressed == 0
    assert warmup.orchestrator.stats.parents_resumed == 0
    assert ("trace_0", "root-0", 2) in warmup.strategy._quota_handoff_turns

    await warmup.strategy.finalize_phase()
    profiling = _WiredPhase(CreditPhase.PROFILING, src)
    profiling.stop_checker.can_send_any_turn.return_value = True
    profiling.stop_checker.can_send_child_turn.return_value = True
    await profiling.start()

    assert profiling.sent_turns("root-0") == [2]
    assert profiling.orchestrator.stats.parents_resumed == 1
