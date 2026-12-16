# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``trajectory_start_weighting``: which traces the lanes a run starts with are drawn from."""

from collections import Counter
from unittest.mock import MagicMock

import pytest
from pydantic import ValidationError
from pytest import param

from aiperf.common.enums import (
    AgenticReplayLifecycle,
    ConversationBranchMode,
    PrerequisiteKind,
    TrajectoryStartWeighting,
)
from aiperf.common.models import (
    ConversationBranchInfo,
    ConversationMetadata,
    DatasetMetadata,
    Turn,
    TurnMetadata,
    TurnPrerequisite,
)
from aiperf.common.scenario.base import EmptyTracePoolError
from aiperf.config.phases import ConcurrencyPhase
from aiperf.plugin.enums import DatasetSamplingStrategy, PhaseType
from aiperf.timing.trajectory_source import TrajectorySource

LANES = 4000
WEIGHTED = (
    param(TrajectoryStartWeighting.OUTPUT_TOKENS, id="output-tokens"),
    param(TrajectoryStartWeighting.REQUEST_COUNT, id="request-count"),
)


def _legacy_dataset(turns_by_id: dict[str, int | list[int]]) -> DatasetMetadata:
    """Timestamp-less traces: a turn count (every turn records 100 output tokens) or each turn's output tokens."""
    outputs_by_id = {
        cid: [100] * turns if isinstance(turns, int) else turns
        for cid, turns in turns_by_id.items()
    }
    return DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id=cid,
                turns=[
                    TurnMetadata(delay_ms=1.0, max_tokens=tokens) for tokens in outputs
                ],
            )
            for cid, outputs in outputs_by_id.items()
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )


def _timestamped_dataset(
    requests_by_id: dict[str, list[float] | list[tuple[float, int]]],
) -> DatasetMetadata:
    """Timestamped traces: each request's timestamp, or its (timestamp, output tokens)."""
    return DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id=cid,
                turns=[
                    TurnMetadata(timestamp_ms=r[0], max_tokens=r[1])
                    if isinstance(r, tuple)
                    else TurnMetadata(timestamp_ms=r, max_tokens=100)
                    for r in requests
                ],
            )
            for cid, requests in requests_by_id.items()
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )


def _round_robin_sampler(md: DatasetMetadata) -> MagicMock:
    sampler = MagicMock()
    ids = [c.conversation_id for c in md.conversations]
    sampler.next_conversation_id.side_effect = (ids[i % len(ids)] for i in range(10**6))
    return sampler


def _source(
    md: DatasetMetadata,
    weighting: TrajectoryStartWeighting = TrajectoryStartWeighting.OUTPUT_TOKENS,
    concurrency: int = LANES,
    seed: int = 7,
    sampler: MagicMock | None = None,
    start_min_ratio: float = 0.0,
    start_max_ratio: float = 1.0,
) -> TrajectorySource:
    return TrajectorySource(
        dataset_metadata=md,
        dataset_sampler=sampler or _round_robin_sampler(md),
        concurrency=concurrency,
        random_seed=seed,
        start_min_ratio=start_min_ratio,
        start_max_ratio=start_max_ratio,
        start_weighting=weighting,
        cache_bust_enabled=True,
    )


def _picks(src: TrajectorySource) -> list[tuple[str, int]]:
    return [(t.conversation_id, t.start_turn_index) for t in src.trajectories]


def _share(src: TrajectorySource, cid: str) -> float:
    counts = Counter(t.conversation_id for t in src.trajectories)
    return counts[cid] / len(src.trajectories)


def test_no_weighting_takes_the_starting_traces_from_the_sampler_in_order():
    md = _legacy_dataset({"short": 4, "long": 31})
    src = _source(md, TrajectoryStartWeighting.NONE, concurrency=4)
    assert [t.conversation_id for t in src.trajectories] == [
        "short",
        "long",
        "short",
        "long",
    ]


def test_no_weighting_is_the_default_and_keeps_the_start_selection():
    md = _legacy_dataset({f"t{i}": 3 + 4 * i for i in range(8)})
    default = TrajectorySource(
        dataset_metadata=md,
        dataset_sampler=_round_robin_sampler(md),
        concurrency=24,
        random_seed=11,
        start_min_ratio=0.0,
        start_max_ratio=1.0,
    )
    explicit = _source(md, TrajectoryStartWeighting.NONE, concurrency=24, seed=11)
    assert _picks(default) == _picks(explicit)


@pytest.mark.parametrize("weighting", WEIGHTED)
def test_equal_output_per_turn_draws_traces_in_proportion_to_their_eligible_start_turns(
    weighting: TrajectoryStartWeighting,
):
    md = _legacy_dataset({"short": 4, "long": 31})
    src = _source(md, weighting)
    assert _share(src, "long") == pytest.approx(30 / 33, abs=0.02)
    starts = Counter(
        t.start_turn_index for t in src.trajectories if t.conversation_id == "long"
    )
    assert set(starts) == set(range(30))
    assert max(starts.values()) / min(starts.values()) < 1.6


@pytest.mark.parametrize("weighting", WEIGHTED)
def test_equal_output_per_turn_makes_every_eligible_start_turn_equally_likely(
    weighting: TrajectoryStartWeighting,
):
    md = _legacy_dataset({"a": 3, "b": 6, "c": 11})
    src = _source(md, weighting, concurrency=30_000)
    counts = Counter(_picks(src))
    eligible = {
        (cid, k) for cid, n in (("a", 3), ("b", 6), ("c", 11)) for k in range(n - 1)
    }
    assert set(counts) == eligible
    expected = len(src.trajectories) / len(eligible)
    assert max(abs(count - expected) for count in counts.values()) < 0.12 * expected


@pytest.mark.parametrize(
    ("turns", "start_min_ratio", "start_max_ratio", "expected_weight"),
    [
        param(1, 0.0, 1.0, 0, id="single-turn-has-no-start"),
        param(2, 0.0, 1.0, 100, id="two-turns-start-at-0"),
        param(4, 0.0, 1.0, 300, id="full-range-0-to-n-2"),
        param(10, 0.5, 1.0, 400, id="narrowed-range-5-to-8"),
        param(10, 0.25, 0.75, 600, id="default-range-2-to-7"),
    ],
)  # fmt: skip
def test_weight_covers_the_eligible_start_turns_of_the_start_range(
    turns: int, start_min_ratio: float, start_max_ratio: float, expected_weight: int
):
    md = _legacy_dataset({"trace": turns, "other": 5})
    src = _source(
        md,
        concurrency=2,
        start_min_ratio=start_min_ratio,
        start_max_ratio=start_max_ratio,
    )
    assert src._start_weight("trace") == expected_weight


def test_output_tokens_draws_traces_in_proportion_to_their_recorded_output():
    md = _legacy_dataset({"brief": [100] * 11, "wordy": [900] * 11})
    src = _source(md)
    assert _share(src, "wordy") == pytest.approx(0.9, abs=0.02)


def test_output_tokens_weight_sums_the_output_of_the_turns_a_lane_can_profile_first():
    md = _legacy_dataset({"trace": [5000, 10, 20, 30], "other": [100] * 5})
    src = _source(md, concurrency=2)
    assert src._start_weight("trace") == 60
    narrowed = _source(
        md,
        concurrency=2,
        start_min_ratio=0.5,
        start_max_ratio=1.0,
    )
    assert narrowed._start_weight("trace") == 30


def test_output_tokens_keeps_the_start_turn_uniform_inside_the_trace():
    outputs = [100] * 12
    outputs[6] = 50_000
    md = _legacy_dataset({"trace": outputs})
    src = _source(md, concurrency=11_000)
    starts = Counter(t.start_turn_index for t in src.trajectories)
    assert set(starts) == set(range(11))
    assert max(starts.values()) / min(starts.values()) < 1.25


@pytest.mark.parametrize(
    "turns",
    [
        param(
            [TurnMetadata(delay_ms=1.0, max_tokens=100), TurnMetadata(delay_ms=1.0)],
            id="turn-a-lane-can-profile-first",
        ),
        param(
            [
                TurnMetadata(delay_ms=1.0),
                TurnMetadata(delay_ms=1.0, max_tokens=100),
                TurnMetadata(delay_ms=1.0, max_tokens=100),
            ],
            id="turn-outside-the-weight",
        ),
        param(
            [
                TurnMetadata(timestamp_ms=0.0, max_tokens=100),
                TurnMetadata(),
                TurnMetadata(timestamp_ms=500.0, max_tokens=100),
                TurnMetadata(timestamp_ms=1_000.0, max_tokens=100),
            ],
            id="turn-without-a-timestamp",
        ),
    ],
)
def test_only_output_tokens_needs_a_recorded_output_length_on_every_turn(
    turns: list[TurnMetadata],
):
    md = DatasetMetadata(
        conversations=[ConversationMetadata(conversation_id="trace", turns=turns)],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    with pytest.raises(ValueError, match="recorded output length"):
        _source(md, concurrency=2)
    for weighting in (
        TrajectoryStartWeighting.NONE,
        TrajectoryStartWeighting.REQUEST_COUNT,
    ):
        assert len(_source(md, weighting, concurrency=2).trajectories) == 2


def test_request_count_draws_traces_in_proportion_to_their_eligible_start_turns_whatever_their_output():
    md = _legacy_dataset({"brief": [100] * 11, "wordy": [900] * 11, "long": [100] * 31})
    src = _source(md, TrajectoryStartWeighting.REQUEST_COUNT)
    assert _share(src, "wordy") == pytest.approx(10 / 50, abs=0.02)
    assert _share(src, "long") == pytest.approx(30 / 50, abs=0.02)


def test_request_count_weight_counts_the_requests_a_lane_can_profile_first():
    legacy = _legacy_dataset({"trace": [5000, 10, 20, 30], "other": [100] * 5})
    src = _source(legacy, TrajectoryStartWeighting.REQUEST_COUNT, concurrency=2)
    assert src._start_weight("trace") == 3
    timestamped = _timestamped_dataset(
        {
            "trace": [
                (0.0, 5_000),
                (1_000.0, 5_000),
                (2_000.0, 100),
                (3_000.0, 200),
                (4_000.0, 300),
            ],
            "other": [0.0, 1_000.0],
        }
    )
    src = _source(
        timestamped,
        TrajectoryStartWeighting.REQUEST_COUNT,
        concurrency=2,
        start_min_ratio=0.5,
        start_max_ratio=1.0,
    )
    assert src._start_weight("trace") == 3


def test_turn_metadata_carries_the_recorded_output_length():
    assert Turn(max_tokens=321).metadata().max_tokens == 321
    assert Turn().metadata().max_tokens is None


@pytest.mark.parametrize("weighting", WEIGHTED)
def test_weighted_start_never_draws_a_trace_without_an_eligible_start_turn(
    weighting: TrajectoryStartWeighting,
):
    md = _legacy_dataset({"single": 1, "multi": 6})
    src = _source(md, weighting, concurrency=200)
    assert {t.conversation_id for t in src.trajectories} == {"multi"}


def test_weight_skips_start_turns_that_cannot_open_a_session():
    turns = [
        TurnMetadata(delay_ms=1.0, raw_messages_count=1, max_tokens=100)
        for _ in range(6)
    ]
    turns[2] = TurnMetadata(delay_ms=1.0, raw_messages_count=0, max_tokens=100)
    md = DatasetMetadata(
        conversations=[ConversationMetadata(conversation_id="trace", turns=turns)],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    src = _source(md, concurrency=400)
    assert src._start_weight("trace") == 300
    assert {t.start_turn_index for t in src.trajectories} == {0, 3, 4}


@pytest.mark.parametrize("weighting", WEIGHTED)
def test_weighted_start_fails_when_no_trace_has_an_eligible_start_turn(
    weighting: TrajectoryStartWeighting,
):
    md = _legacy_dataset({"a": 1, "b": 1})
    with pytest.raises(EmptyTracePoolError, match="no trace has an eligible start"):
        _source(md, weighting, concurrency=2)


@pytest.mark.parametrize("weighting", WEIGHTED)
def test_timestamped_traces_start_at_a_recorded_request(
    weighting: TrajectoryStartWeighting,
):
    md = _timestamped_dataset(
        {
            "few": [0.0, 1_000.0, 2_000.0],
            "many": [float(t) for t in range(0, 9_000, 1_000)],
        }
    )
    src = _source(md, weighting)
    assert _share(src, "many") == pytest.approx(9 / 12, abs=0.02)
    recorded = {0.0, 1_000.0, 2_000.0, *(float(t) for t in range(0, 9_000, 1_000))}
    assert {t.snapshot.t_star_ms for t in src.trajectories} <= recorded


def test_weighted_start_at_a_spawning_turn_leaves_its_branch_to_the_root():
    branch_id = "trace:spawn:agent_0"
    child_id = "trace::sa:agent_0"
    md = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace",
                turns=[
                    TurnMetadata(timestamp_ms=0.0, max_tokens=100),
                    TurnMetadata(
                        timestamp_ms=12_000.0, max_tokens=100, branch_ids=[branch_id]
                    ),
                    TurnMetadata(
                        timestamp_ms=20_000.0,
                        max_tokens=100,
                        prerequisites=[
                            TurnPrerequisite(
                                kind=PrerequisiteKind.SPAWN_JOIN, branch_id=branch_id
                            )
                        ],
                    ),
                ],
                branches=[
                    ConversationBranchInfo(
                        branch_id=branch_id,
                        child_conversation_ids=[child_id],
                        mode=ConversationBranchMode.SPAWN,
                        start_timestamp_ms=12_000.0,
                    )
                ],
            ),
            ConversationMetadata(
                conversation_id=child_id,
                turns=[
                    TurnMetadata(timestamp_ms=12_000.0, max_tokens=100),
                    TurnMetadata(timestamp_ms=14_000.0, max_tokens=100),
                ],
                is_root=False,
                agent_depth=1,
                parent_conversation_id="trace",
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    src = _source(md, concurrency=200)
    at_the_spawning_turn = [
        t.snapshot for t in src.trajectories if t.snapshot.t_star_ms == 12_000.0
    ]
    assert at_the_spawning_turn
    for snapshot in at_the_spawning_turn:
        assert [(s.conversation_id, s.next_turn_index) for s in snapshot.states] == [
            ("trace", 1)
        ]


def test_no_weighting_leaves_a_branch_that_starts_before_its_spawning_turn_to_the_root():
    branch_id = "trace:spawn:agent_0"
    child_id = "trace::sa:agent_0"
    md = DatasetMetadata(
        conversations=[
            ConversationMetadata(
                conversation_id="trace",
                turns=[
                    TurnMetadata(timestamp_ms=5_000.0, branch_ids=[branch_id]),
                    TurnMetadata(timestamp_ms=20_000.0),
                ],
                branches=[
                    ConversationBranchInfo(
                        branch_id=branch_id,
                        child_conversation_ids=[child_id],
                        mode=ConversationBranchMode.SPAWN,
                        is_background=True,
                        start_timestamp_ms=0.0,
                    )
                ],
            ),
            ConversationMetadata(
                conversation_id=child_id,
                turns=[
                    TurnMetadata(timestamp_ms=0.0),
                    TurnMetadata(timestamp_ms=6_000.0),
                ],
                is_root=False,
                agent_depth=1,
                parent_conversation_id="trace",
            ),
        ],
        sampling_strategy=DatasetSamplingStrategy.SEQUENTIAL,
    )
    sampler = MagicMock()
    sampler.next_conversation_id.return_value = "trace"
    src = _source(md, TrajectoryStartWeighting.NONE, concurrency=200, sampler=sampler)
    seeded = {True: set(), False: set()}
    for trajectory in src.trajectories:
        snapshot = trajectory.snapshot
        seeded[snapshot.t_star_ms <= 5_000.0].add(
            tuple((s.conversation_id, s.next_turn_index) for s in snapshot.states)
        )
    assert seeded[True] == {(("trace", 0),)}
    assert (("trace", 1), (child_id, 1)) in seeded[False]


def test_output_tokens_of_timestamped_traces_sums_the_output_of_the_requests_in_the_window():
    md = _timestamped_dataset(
        {
            "brief": [(0.0, 100), (1_000.0, 100), (2_000.0, 100)],
            "wordy": [(0.0, 300), (1_000.0, 300), (2_000.0, 300)],
        }
    )
    src = _source(md)
    assert _share(src, "wordy") == pytest.approx(0.75, abs=0.02)
    assert {t.snapshot.t_star_ms for t in src.trajectories} <= {0.0, 1_000.0, 2_000.0}
    starts = Counter(
        t.snapshot.t_star_ms for t in src.trajectories if t.conversation_id == "wordy"
    )
    assert max(starts.values()) / min(starts.values()) < 1.2


def test_weight_of_a_timestamped_trace_covers_the_start_window_only():
    md = _timestamped_dataset(
        {
            "trace": [
                (0.0, 5_000),
                (1_000.0, 5_000),
                (2_000.0, 100),
                (3_000.0, 200),
                (4_000.0, 300),
            ],
            "other": [0.0, 1_000.0],
        }
    )
    src = _source(md, concurrency=2, start_min_ratio=0.5, start_max_ratio=1.0)
    assert src._start_weight("trace") == 600


@pytest.mark.parametrize("weighting", WEIGHTED)
def test_weighted_start_leaves_the_sampler_to_the_recycled_lanes(
    weighting: TrajectoryStartWeighting,
):
    md = _legacy_dataset({"a": 5, "b": 5, "c": 5})
    sampler = MagicMock()
    sampler.next_conversation_id.side_effect = ["a", "b", "c"]
    src = _source(md, weighting, concurrency=8, sampler=sampler)
    assert len(src.trajectories) == 8
    sampler.next_conversation_id.assert_not_called()
    assert src.next_recycle_conversation_id() == "a"


@pytest.mark.parametrize("weighting", WEIGHTED)
def test_weighted_start_is_deterministic_in_the_seed(
    weighting: TrajectoryStartWeighting,
):
    md = _legacy_dataset({f"t{i}": 5 + i for i in range(6)})

    def picks(seed: int) -> list[tuple[str, int]]:
        return _picks(_source(md, weighting, concurrency=50, seed=seed))

    def traces(seed: int) -> list[str]:
        return [cid for cid, _ in picks(seed)]

    assert picks(3) == picks(3)
    assert traces(3) != traces(4)


@pytest.mark.parametrize("weighting", WEIGHTED)
def test_weighted_start_needs_cache_bust_or_dataset_wrap(
    weighting: TrajectoryStartWeighting,
):
    md = _legacy_dataset({"a": 5, "b": 5})
    with pytest.raises(ValueError, match="cache-bust target"):
        TrajectorySource(
            dataset_metadata=md,
            dataset_sampler=MagicMock(),
            concurrency=2,
            random_seed=1,
            start_weighting=weighting,
        )
    src = TrajectorySource(
        dataset_metadata=md,
        dataset_sampler=MagicMock(),
        concurrency=2,
        random_seed=1,
        start_weighting=weighting,
        allow_dataset_wrap=True,
    )
    assert len(src.trajectories) == 2


@pytest.mark.parametrize("weighting", WEIGHTED)
def test_weighted_start_does_not_apply_to_finite_replay(
    weighting: TrajectoryStartWeighting,
):
    md = _timestamped_dataset({"a": [0.0, 1_000.0], "b": [0.0, 2_000.0]})
    with pytest.raises(ValueError, match="does not apply to finite replay"):
        TrajectorySource(
            dataset_metadata=md,
            dataset_sampler=_round_robin_sampler(md),
            concurrency=2,
            random_seed=1,
            start_weighting=weighting,
            cache_bust_enabled=True,
            finite_replay=True,
        )


@pytest.mark.parametrize("weighting", WEIGHTED)
def test_finite_lifecycle_rejects_trajectory_start_weighting(
    weighting: TrajectoryStartWeighting,
):
    with pytest.raises(
        ValidationError, match="conflicts with trajectory_start_weighting"
    ):
        ConcurrencyPhase(
            name="profiling",
            kind="profiling",
            type=PhaseType.CONCURRENCY,
            concurrency=2,
            agentic_replay_lifecycle=AgenticReplayLifecycle.FINITE,
            trajectory_start_weighting=weighting,
        )
