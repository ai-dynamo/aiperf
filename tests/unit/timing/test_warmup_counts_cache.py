# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Warmup credit counts follow the ``trajectories`` list they were computed from."""

import gc
import weakref

from aiperf.timing.trajectory_source import (
    ConversationState,
    Trajectory,
    TrajectorySnapshot,
    TrajectorySource,
)


class _TrackedList(list):
    """A list that can be weakly referenced, to observe when it is freed."""


def _trajectory(lane: int, warmable: int) -> Trajectory:
    states = tuple(
        ConversationState(
            conversation_id=f"c{lane}",
            x_correlation_id=f"x{lane}-{k}",
            next_turn_index=3 if k < warmable else 0,
        )
        for k in range(3)
    )
    return Trajectory(
        conversation_id=f"c{lane}",
        start_turn_index=0,
        snapshot=TrajectorySnapshot(t_star_ms=0.0, states=states),
    )


def _source(trajectories: list[Trajectory]) -> TrajectorySource:
    source = TrajectorySource.__new__(TrajectorySource)
    source.trajectories = trajectories
    return source


def test_counts_follow_trajectory_replacement() -> None:
    source = _source([_trajectory(0, 1), _trajectory(1, 3)])
    assert source.warmup_credit_counts_by_lane == (1, 3)
    assert source.warmup_credit_count == 4

    # The warmup handoff replaces the list wholesale.
    source.trajectories = [_trajectory(0, 2)]

    assert source.warmup_credit_counts_by_lane == (2,)
    assert source.warmup_credit_count == 2


def test_replaced_trajectory_list_is_released() -> None:
    old = _TrackedList([_trajectory(0, 1), _trajectory(1, 2)])
    source = _source(old)
    assert source.warmup_credit_count == 3
    old_ref = weakref.ref(old)
    del old

    source.trajectories = [_trajectory(0, 1)]
    gc.collect()

    assert old_ref() is None
