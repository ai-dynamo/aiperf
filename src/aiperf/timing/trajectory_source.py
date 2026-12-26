# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Trajectory conversation source for the AgenticReplay timing strategy.

Builds a fixed set of trajectories at construction time so trajectory state
survives the WARMUP -> PROFILING boundary. Timestamped traces are sampled as
wall-clock snapshots: choose a ``t*`` inside the configured percent range,
then reconstruct the conversations that are alive at that instant (root and
subagents). Legacy timestamp-less datasets fall back to the original
``(trace_id, start_turn_index)`` split.

"Trajectory" matches the aa-agent-perf vocabulary and standard agentic-AI / RL
terminology for one rollout-style sequence of turns. Avoids conflating with
aiperf's existing ``User`` class in ``user_centric_rate.py``.
"""

from __future__ import annotations

import hashlib
import math
import uuid
from dataclasses import dataclass, field

import numpy as np

from aiperf.common.aiperf_logger import AIPerfLogger
from aiperf.common.enums import (
    ConversationBranchMode,
    ConversationContextMode,
    PrerequisiteKind,
    TrajectoryStartWeighting,
)
from aiperf.common.models import ConversationMetadata, DatasetMetadata, TurnMetadata
from aiperf.common.scenario.base import EmptyTracePoolError
from aiperf.dataset.protocols import DatasetSamplingStrategyProtocol
from aiperf.plugin.enums import DatasetSamplingStrategy
from aiperf.timing.conversation_source import ConversationSource, SampledSession
from aiperf.timing.replay_dependencies import ReplayResumeBoundary

_logger = AIPerfLogger(__name__)


@dataclass(slots=True, frozen=True)
class ConversationState:
    """One live conversation in a wall-clock trajectory snapshot."""

    conversation_id: str
    """Template conversation ID for this live stream."""
    x_correlation_id: str
    """Unique per-session correlation ID (sticky-routing key)."""
    next_turn_index: int
    """Index of the next turn this stream will dispatch."""
    next_dispatch_offset_ms: float = 0.0
    """Normalized wall-clock offset (ms) at which the next turn dispatches."""
    agent_depth: int = 0
    """Static DAG nesting level (0 = root)."""
    parent_correlation_id: str | None = None
    """Parent session's correlation ID for a DAG child; None for roots."""
    root_correlation_id: str | None = None
    """Correlation ID of the depth-0 tree root; None when this is the root."""
    waiting_on_children: bool = False
    """True while this stream is blocked awaiting spawned child completion."""
    join_target_turn_index: int | None = None
    """Turn index resumed once gated children join; None when ungated."""
    branch_id: str | None = None
    """Identifier of the branch gate this child feeds; None when ungated."""
    join_gate_memberships: tuple[tuple[str, int], ...] = ()
    """Every ``(branch_id, gated_turn_index)`` this child feeds (multi-consumer
    fan-in). When non-empty, ``seed_snapshot`` registers all gates; ``branch_id``
    / ``join_target_turn_index`` remain the first membership for single-gate
    callers."""
    branch_mode: ConversationBranchMode = ConversationBranchMode.FORK
    """How a child relates to its parent (FORK inherits history; SPAWN fresh).
    Ignored when ``parent_correlation_id`` is None."""

    @property
    def warmup_turn_index(self) -> int | None:
        """Turn index to warm for this stream, or None if there is nothing.

        Warmup dispatches the stream's last request before t* -- turn
        ``next_turn_index - 1`` -- as a session start. The chat prefix is
        rebuilt worker-side by ``UserSession.advance_turn`` (the worker calls
        it with the credit's ``turn_index`` after ``create_and_store``): under
        ``DELTAS_WITH_RESPONSES`` (the weka mode) it back-seeds turns
        ``0..next_turn_index - 2`` so the request carries the full prefix and
        primes the server cache to the stream's t* state. Under
        ``DELTAS_WITHOUT_RESPONSES`` prior turns are not seeded -- only that
        turn's delta is sent and the t* prefix is not reproduced (see
        ``_warn_if_live_delta_snapshot_needs_prior_responses``).
        A stream whose first request is at/after t* (``next_turn_index == 0``;
        e.g. a subagent whose chain was spawned after t*) had not issued
        anything at t*, so there is nothing to warm: it dispatches turn 0
        during PROFILING at its normalized offset instead.
        """
        return self.next_turn_index - 1 if self.next_turn_index >= 1 else None


@dataclass(slots=True, frozen=True)
class TrajectorySnapshot:
    """Wall-clock state for one sampled root trace."""

    t_star_ms: float
    """Wall-clock instant (ms) the trajectory is anchored to (the replay t*)."""
    states: tuple[ConversationState, ...]
    """Per-stream live state for every conversation in this trajectory."""
    replay_resume_boundaries: tuple[ReplayResumeBoundary, ...] = ()
    """Completed-prefix boundaries carried across the WARMUP -> PROFILING split."""


@dataclass(slots=True, frozen=True)
class Trajectory:
    """One sampled replay lane.

    ``snapshot`` is set for timestamped traces. ``start_turn_index`` remains
    available for compatibility with timestamp-less datasets and older tests.
    ``x_correlation_id`` is the persistent session identity used by legacy
    timestamp-less trajectories across the WARMUP -> PROFILING boundary.
    Timestamped snapshots store the equivalent realized identity graph on each
    ``ConversationState``.
    """

    conversation_id: str
    """Template conversation ID of the sampled root trace."""
    start_turn_index: int
    """Turn index the lane begins at (timestamp-less datasets and older tests)."""
    snapshot: TrajectorySnapshot | None = None
    """Wall-clock snapshot for timestamped traces; None for timestamp-less ones."""
    x_correlation_id: str = field(
        default_factory=lambda: str(uuid.uuid4()), compare=False
    )
    """Persistent session identity across the WARMUP -> PROFILING boundary."""


@dataclass(slots=True)
class CacheBustLedger:
    """Cross-phase cache-bust marker state.

    Lives on the shared ``TrajectorySource`` (constructed once at
    TimingManager level) so the WARMUP and PROFILING strategy instances see
    one ledger. A session that continues across the phase boundary keeps the
    exact marker minted for it during WARMUP, and new sessions draw pass
    numbers from a counter that never restarts - so a recycled session's
    digest can never collide with a warmed one.
    """

    recycle_pass: dict[str, int] = field(default_factory=dict)
    """Next-pass counter per trace_id; incremented on every fresh mint."""
    session_marker: dict[str, str | None] = field(default_factory=dict)
    """Minted marker per live x_correlation_id (None when cache-bust is off)."""


@dataclass(slots=True, frozen=True)
class _BranchRuntime:
    branch_id: str
    child_conversation_ids: tuple[str, ...]
    mode: ConversationBranchMode
    is_background: bool
    start_timestamp_ms: float | None
    join_turn_index: int | None
    spawning_turn_index: int | None


def _seed_for_trace(base_seed: int, trace_id: str) -> int:
    """Derive a per-trace RNG seed by hashing trace_id with the base seed.

    Per-trajectory k_i values must be deterministic given base_seed but
    uncorrelated across traces. Salting with trace_id via SHA-256 avoids
    linear correlation.
    """
    h = hashlib.sha256(f"{base_seed}:{trace_id}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def _seed_for_trace_lane(base_seed: int, trace_id: str, lane_index: int) -> int:
    """Derive a per-(trace, lane) RNG seed by hashing ``trace_id`` and lane index.

    Wrap-fill lanes share a ``conversation_id`` but must produce different
    ``start_turn_index`` values; salting the digest with ``lane_index``
    decorrelates them while keeping the choice deterministic in ``base_seed``.
    """
    h = hashlib.sha256(f"{base_seed}:{trace_id}:{lane_index}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def validate_dataset_wrap_policy(
    *,
    distinct: int,
    concurrency: int,
    allow_dataset_wrap: bool,
    expected_num_sessions: int | None,
    total_expected_requests: int | None,
    expected_duration_sec: float | None,
    cache_bust_enabled: bool = False,
) -> None:
    """Fail loud when concurrency over-subscribes a non-wrapping corpus.

    Wrapping is opt-in, but an active cache-bust target satisfies the opt-in: the
    hazard wrapping guards against is repeated traces replaying byte-identical
    prompts and inflating KV-cache hit rates, and a per-conversation cache-bust
    marker already keeps that traffic distinct. One-pass runs (no
    sessions/requests/duration bound) and session budgets that fit the distinct
    pool are allowed even when concurrency exceeds the corpus.
    """
    if allow_dataset_wrap or cache_bust_enabled:
        return
    one_pass = (
        expected_num_sessions is None
        and total_expected_requests is None
        and expected_duration_sec is None
    )
    if one_pass or (
        expected_num_sessions is not None and expected_num_sessions <= distinct
    ):
        return
    if concurrency > distinct:
        raise ValueError(
            f"concurrency {concurrency} exceeds the {distinct} distinct loaded "
            "traces while dataset wrapping is disabled; reduce concurrency to "
            f"at most {distinct}, bound sessions within the loaded corpus, "
            "enable a cache-bust target, or set "
            "dataset.synthesis.allow_dataset_wrap=true / --allow-dataset-wrap"
        )


class TrajectorySource(ConversationSource):
    """ConversationSource that samples a fixed set of trajectories with a randomized
    per-trajectory start position drawn from [start_min_ratio, start_max_ratio] of
    each trace's total turn count.

    Constructed once at TimingManager level (not per-phase) so trajectory
    state survives the WARMUP -> PROFILING boundary.
    """

    _warmup_counts: tuple[tuple[int, ...], int] | None = None
    """``(warmup_credit_counts_by_lane, warmup_credit_count)`` for the current
    ``trajectories`` list; reset whenever the list is assigned."""

    @property
    def trajectories(self) -> list[Trajectory]:
        return self._trajectories

    @trajectories.setter
    def trajectories(self, trajectories: list[Trajectory]) -> None:
        # The list is only ever replaced wholesale (construction, the warmup
        # handoff), so assignment is the one invalidation point. Resetting
        # here also drops the reference to the previous list.
        self._trajectories = trajectories
        self._warmup_counts = None

    def __init__(
        self,
        *,
        dataset_metadata: DatasetMetadata,
        dataset_sampler: DatasetSamplingStrategyProtocol,
        concurrency: int,
        random_seed: int,
        start_min_ratio: float = 0.25,
        start_max_ratio: float = 0.75,
        start_weighting: TrajectoryStartWeighting = TrajectoryStartWeighting.NONE,
        allow_dataset_wrap: bool = False,
        expected_num_sessions: int | None = None,
        total_expected_requests: int | None = None,
        expected_duration_sec: float | None = None,
        cache_bust_enabled: bool = False,
        finite_replay: bool = False,
    ) -> None:
        super().__init__(
            dataset_metadata=dataset_metadata, dataset_sampler=dataset_sampler
        )

        if not dataset_metadata.conversations:
            raise EmptyTracePoolError(
                "Loader produced 0 traces; trajectories cannot be built."
            )

        if start_min_ratio > start_max_ratio:
            raise ValueError(
                f"start_min_ratio ({start_min_ratio}) must be <= "
                f"start_max_ratio ({start_max_ratio})."
            )

        self._random_seed = random_seed
        self._start_min_ratio = start_min_ratio
        self._start_max_ratio = start_max_ratio
        self._start_weighting = TrajectoryStartWeighting(start_weighting)
        if finite_replay and self._start_weighting != TrajectoryStartWeighting.NONE:
            raise ValueError(
                f"trajectory_start_weighting={self._start_weighting} does not apply "
                "to finite replay, which starts every trace at its first turn"
            )
        if self._start_weighting != TrajectoryStartWeighting.NONE and not (
            allow_dataset_wrap or cache_bust_enabled
        ):
            raise ValueError(
                f"trajectory_start_weighting={self._start_weighting} draws the "
                "starting traces with replacement, so one trace can start on "
                "several lanes; enable a cache-bust target or "
                "dataset.synthesis.allow_dataset_wrap=true / --allow-dataset-wrap"
            )
        pool_size = sum(
            1
            for conv in dataset_metadata.conversations
            if getattr(conv, "is_root", True) is not False
        )
        if not finite_replay:
            validate_dataset_wrap_policy(
                distinct=pool_size,
                concurrency=concurrency,
                allow_dataset_wrap=allow_dataset_wrap,
                expected_num_sessions=expected_num_sessions,
                total_expected_requests=total_expected_requests,
                expected_duration_sec=expected_duration_sec,
                cache_bust_enabled=cache_bust_enabled,
            )
        self._concurrency = concurrency
        self._pool_size = pool_size
        self._allow_dataset_wrap = allow_dataset_wrap
        self.finite_root_ids: tuple[str, ...] = ()
        self._children_by_parent: dict[str, set[str]] = self._build_child_index()
        self._root_ids: list[str] = [
            conv.conversation_id
            for conv in dataset_metadata.conversations
            if getattr(conv, "is_root", True) is not False
        ]
        self._warned_live_delta_snapshot = False

        if finite_replay:
            self._initialize_finite_replay(
                dataset_metadata=dataset_metadata,
                concurrency=concurrency,
                allow_dataset_wrap=allow_dataset_wrap,
            )
            return

        # One trajectory per concurrency lane, sampled straight from the dataset
        # sampler (which wraps -- sequential round-robin / shuffle / random --
        # and so alone decides trace selection AND repetition when concurrency
        # exceeds the pool). Trace SELECTION and the snapshot/t* fast-forward are
        # decoupled: each lane snapshots its sampled trace independently, seeded
        # by the absolute lane index, so repeated traces resume at different t*.
        # Wrapping requires ``allow_dataset_wrap``, an active cache-bust target,
        # or a one-pass / in-corpus session budget; see
        # ``validate_dataset_wrap_policy``.
        self._target_size = concurrency
        self.trajectories = self._build_trajectories()

        if not self.trajectories:
            raise EmptyTracePoolError(
                "Trajectories empty after skipping invalid traces; pool exhausted."
            )

        distinct = len({t.conversation_id for t in self.trajectories})
        if distinct < len(self.trajectories):
            _logger.info(
                "Sampled %d trajectory lanes from %d distinct traces "
                "(avg %.1f lanes per trace). Each lane snapshots at its own t*; "
                "cache-bust marker keeps repeated-trace traffic distinct when "
                "cache_bust.target != NONE.",
                len(self.trajectories),
                distinct,
                len(self.trajectories) / distinct,
            )
        if len(self.trajectories) < concurrency:
            _logger.warning(
                "Built %d trajectories for concurrency=%d: the sampler could not "
                "supply enough spawnable traces (pool too small / too many "
                "unspawnable traces). Effective load is capped at %d lanes.",
                len(self.trajectories),
                concurrency,
                len(self.trajectories),
            )

        self._log_trajectory_summary()

    def _initialize_finite_replay(
        self,
        *,
        dataset_metadata: DatasetMetadata,
        concurrency: int,
        allow_dataset_wrap: bool,
    ) -> None:
        if allow_dataset_wrap:
            raise ValueError("Finite replay does not support dataset wrapping")

        eligible_roots = tuple(
            conversation.conversation_id
            for conversation in dataset_metadata.conversations
            if conversation.is_root and conversation.turns
        )
        if not eligible_roots:
            raise EmptyTracePoolError("Finite replay has no eligible root traces")
        if len(set(eligible_roots)) != len(eligible_roots):
            raise ValueError("Finite replay root conversation IDs must be unique")

        if dataset_metadata.sampling_strategy == DatasetSamplingStrategy.RANDOM:
            # Random sampling normally replaces roots; finite replay needs a
            # random order without replacement to execute each root once.
            ordered_roots = list(eligible_roots)
            np.random.default_rng(self._random_seed).shuffle(ordered_roots)
        else:
            remaining = set(eligible_roots)
            ordered_roots = []
            for _ in range(len(dataset_metadata.conversations)):
                try:
                    root_id = self._dataset_sampler.next_conversation_id()
                except StopIteration:
                    break
                if root_id in remaining:
                    ordered_roots.append(root_id)
                    remaining.remove(root_id)
                if not remaining:
                    break
            if remaining:
                raise ValueError(
                    "Finite replay dataset sampler did not yield every eligible "
                    f"root: {sorted(remaining)}"
                )

        self.finite_root_ids = tuple(ordered_roots)

        self.trajectories: list[Trajectory] = []
        self._target_size = min(concurrency, len(self.finite_root_ids))

    @property
    def cache_bust_ledger(self) -> CacheBustLedger:
        """Marker ledger shared by the WARMUP and PROFILING strategy instances.

        Created lazily so sources built through ``__new__`` in tests get a
        ledger on first access without extra setup.
        """
        ledger = getattr(self, "_cache_bust_ledger", None)
        if ledger is None:
            ledger = CacheBustLedger()
            self._cache_bust_ledger = ledger
        return ledger

    def _log_trajectory_summary(self) -> None:
        """Log a table of every trajectory's start position, one record per line.

        Format::

            TrajectorySource: built 14 trajectories from 949 traces
              range cfg=[0.25, 0.75]  observed pct: min=27% median=51% max=72%
                lane=00  start_turn= 6/24 (25%)  trace_id=abc123
                lane=01  start_turn=15/22 (68%)  trace_id=def456
                ...

        Emitted once at construction. Lets you sanity-check the configured
        start-range produced sensible per-trajectory positions before any
        request fires, without needing to wait for warmup-completion lines
        or correlate per-credit return logs.

        Each line is its own log record: a single record carrying the whole
        table as embedded newlines exceeds the atomic pipe-write size at high
        concurrency and tears mid-line when other services write to the same
        console stream.
        """
        rows: list[str] = []
        pcts: list[float] = []
        has_snapshots = False
        # Sort by lane (insertion order = lane assignment in dispatch loops)
        # so the table reads in the same order it'll be dispatched.
        for lane, trajectory in enumerate(self.trajectories):
            meta = self._metadata_lookup.get(trajectory.conversation_id)
            n_turns = len(meta.turns) if meta is not None else 0
            k_i = trajectory.start_turn_index
            turn_pct = (k_i / n_turns * 100.0) if n_turns > 0 else 0.0
            if trajectory.snapshot is not None:
                has_snapshots = True
                pct = self._trajectory_snapshot_pct(trajectory)
                ready = sum(
                    1
                    for state in trajectory.snapshot.states
                    if not state.waiting_on_children
                )
                rows.append(
                    f"    lane={lane:02d}  sample_time={pct:>3.0f}%  "
                    f"root_next={k_i:>3d}/{n_turns:<3d} "
                    f"({turn_pct:>3.0f}% turns)  "
                    f"live={len(trajectory.snapshot.states)} ready={ready}  "
                    f"trace_id={trajectory.conversation_id}"
                )
                pcts.append(pct)
                continue

            pct = turn_pct
            pcts.append(pct)
            rows.append(
                f"    lane={lane:02d}  start_turn={k_i:>3d}/{n_turns:<3d} "
                f"({pct:>3.0f}%)  trace_id={trajectory.conversation_id}"
            )

        if pcts:
            pcts_sorted = sorted(pcts)
            mid = len(pcts_sorted) // 2
            if len(pcts_sorted) % 2 == 0:
                median = (pcts_sorted[mid - 1] + pcts_sorted[mid]) / 2
            else:
                median = pcts_sorted[mid]
            obs_line = (
                f"  range cfg=[{self._start_min_ratio:.2f}, "
                f"{self._start_max_ratio:.2f}]  observed "
                f"{'sample' if has_snapshots else 'turn'} pct: "
                f"min={min(pcts):>3.0f}% median={median:>3.0f}% "
                f"max={max(pcts):>3.0f}%"
            )
        else:
            obs_line = (
                f"  range cfg=[{self._start_min_ratio:.2f}, "
                f"{self._start_max_ratio:.2f}]  (no trajectories built)"
            )

        _logger.info(
            "TrajectorySource: built %d trajectories from %d traces (start weighting: %s)",
            len(self.trajectories),
            self._pool_size,
            self._start_weighting,
        )
        _logger.info(obs_line)
        for row in rows:
            _logger.info(row)

    @property
    def warmup_credit_counts_by_lane(self) -> tuple[int, ...]:
        """Number of mandatory snapshot primers dispatched on each lane.

        One per session active (mid-flight) at t*: any stream with a turn
        before t* (``warmup_turn_index`` is not None), INCLUDING a parent
        gated on a child join (it sent turn n-1 before t* and is waiting to
        send the join turn n, so n-1 is still its warmup turn). Streams whose
        first request is at/after t* contribute nothing to warm.
        """
        return self._warmup_counts_for_list()[0]

    @property
    def warmup_credit_count(self) -> int:
        """Total mandatory snapshot primers across all trajectory lanes."""
        return self._warmup_counts_for_list()[1]

    def _warmup_counts_for_list(self) -> tuple[tuple[int, ...], int]:
        # Trajectories and their snapshots are frozen, so the counts are a
        # pure function of the current list. Every warmup credit return reads
        # the total, so cache it with the per-lane counts.
        if self._warmup_counts is not None:
            return self._warmup_counts
        counts: list[int] = []
        for trajectory in self.trajectories:
            if trajectory.snapshot is None:
                counts.append(1)
            else:
                counts.append(
                    sum(
                        1
                        for state in trajectory.snapshot.states
                        if state.warmup_turn_index is not None
                    )
                )
        by_lane = tuple(counts)
        self._warmup_counts = (by_lane, sum(by_lane))
        return self._warmup_counts

    def _build_trajectories(self) -> list[Trajectory]:
        """Sample one trajectory per concurrency lane straight from the sampler.

        The dataset sampler alone decides trace selection and repetition (it
        wraps: sequential round-robin, shuffle, or random-with-replacement), so
        when concurrency exceeds the pool the same trace recurs across lanes --
        no separate wrap-fill step. Each lane snapshots its trace independently
        (per-lane t*), so repeated traces resume at different points.

        Unspawnable samples (missing metadata / too few turns / no valid
        warmup-profile split) are skipped and the sampler is asked again. The
        attempt budget bounds the skip loop so an all-unspawnable pool can't
        spin; it yields fewer than ``concurrency`` lanes only when the pool has
        too few spawnable traces.
        """
        if self._start_weighting != TrajectoryStartWeighting.NONE:
            return self._build_weighted_trajectories()
        trajectories: list[Trajectory] = []
        attempts = 0
        max_attempts = self._target_size + 2 * max(self._pool_size, 1)
        while len(trajectories) < self._target_size and attempts < max_attempts:
            attempts += 1
            try:
                cid = self._dataset_sampler.next_conversation_id()
            except StopIteration:
                break
            trajectory = self._build_trajectory_for_lane(cid, len(trajectories))
            if trajectory is not None:
                trajectories.append(trajectory)
        return trajectories

    def _build_trajectory_for_lane(self, cid: str, lane: int) -> Trajectory | None:
        """Build one lane's trajectory for trace ``cid``, or None if unspawnable.

        Timestamped traces snapshot at a wall-clock t* seeded by the absolute
        lane index (so repeated traces differ); legacy timestamp-less traces
        fall back to a per-lane ``start_turn_index`` warmup/profile split.
        """
        meta = self._metadata_lookup.get(cid)
        if meta is None or not meta.turns:
            _logger.warning(
                "Skipping trace %r at trajectory selection: %d turns.",
                cid,
                0 if meta is None else len(meta.turns),
            )
            return None

        timestamped = self._build_timestamped_trajectory(cid, lane_index=lane)
        if timestamped is not None:
            return timestamped

        # Legacy timestamp-less split. Require at least one PROFILING turn after
        # WARMUP. For n<=1 there is no profile turn at all, so reject. For n==2
        # only k_i=0 leaves a profile turn (turn 1). For n>=3 sample uniformly
        # from [int(start_min_ratio * n), int(start_max_ratio * n)] but cap at
        # n-2 so k_i+1 < n always holds (avoids the immediate-recycle pathology
        # where PROFILING resume index == num_turns and the trajectory dies on
        # its first credit). The lower bound is also clamped to n-2.
        n = len(meta.turns)
        if n <= 1:
            _logger.warning(
                "Skipping trace %r at trajectory selection: %d turns "
                "(need >= 2 for warmup+profile split).",
                cid,
                n,
            )
            return None
        rng = np.random.default_rng(_seed_for_trace_lane(self._random_seed, cid, lane))
        candidates = self._legacy_start_candidates(meta)
        if not candidates:
            _logger.warning(
                "Skipping trace %r at trajectory selection: no valid "
                "warmup/profile start pair in configured range.",
                cid,
            )
            return None
        k_i = int(rng.choice(candidates))
        return Trajectory(conversation_id=cid, start_turn_index=k_i)

    def _legacy_start_candidates(self, meta: ConversationMetadata) -> list[int]:
        """Warmup turns ``k`` a timestamp-less trace can start a lane at (profiling resumes at ``k + 1``)."""
        n = len(meta.turns)
        if n <= 1:
            return []
        if n == 2:
            candidates = [0]
        else:
            k_min = min(int(self._start_min_ratio * n), n - 2)
            k_max = min(int(self._start_max_ratio * n), n - 2)
            if k_min > k_max:
                k_min = k_max
            candidates = list(range(k_min, k_max + 1))
        return [
            k
            for k in candidates
            if self._trajectory_start_is_sendable(meta, k)
            and self._trajectory_start_is_sendable(meta, k + 1)
        ]

    def _build_weighted_trajectories(self) -> list[Trajectory]:
        """Draw each lane's trace in proportion to its start weight, with replacement.

        A long run sends every request of the dataset equally often, and a lane sends the requests of a slow trace
        more slowly, so a trace holds lanes in proportion to its replay time. The start weight estimates that time
        (``_start_weight``); the start turn inside the drawn trace stays uniform, so the requests each lane then
        sends are an unbiased sample of its trace. The draws do not touch the dataset sampler, so lanes recycled
        later still take its traces in order, from their first turn, as without weighting.
        """
        weights = np.array(
            [self._start_weight(cid) for cid in self._root_ids], dtype=float
        )
        if not np.isfinite(weights).all() or weights.sum() <= 0:
            raise EmptyTracePoolError(
                f"trajectory_start_weighting={self._start_weighting}: no trace has an "
                "eligible start turn in the configured start range."
            )
        rng = np.random.default_rng(
            _seed_for_trace(
                self._random_seed, f"start-weighting:{self._start_weighting}"
            )
        )
        max_attempts = self._target_size + 2 * max(self._pool_size, 1)
        draws = rng.choice(
            len(self._root_ids), size=max_attempts, p=weights / weights.sum()
        )
        trajectories: list[Trajectory] = []
        for draw in draws:
            if len(trajectories) == self._target_size:
                break
            trajectory = self._build_trajectory_for_lane(
                self._root_ids[draw], len(trajectories)
            )
            if trajectory is not None:
                trajectories.append(trajectory)
        return trajectories

    def _start_weight(self, root_id: str) -> float:
        """Estimate of the time lanes spend on a trace, over the requests a starting lane can profile first.

        Those requests are the recorded ones inside the start window of a timestamped trace, and turn ``k + 1`` for
        every eligible start turn ``k`` of a timestamp-less one. ``request-count`` counts them (every request takes
        as long). ``output-tokens`` sums their recorded output lengths: output length stands for the time a request
        holds its lane. Every turn of every stream of the trace must then record one, including the turns outside
        that sum.
        """
        meta = self._metadata_lookup.get(root_id)
        if meta is None or not meta.turns:
            return 0.0
        bounds = self._trace_time_bounds(root_id)
        if bounds is not None:
            start_ms, end_ms = bounds
            lo = start_ms + self._start_min_ratio * (end_ms - start_ms)
            hi = start_ms + self._start_max_ratio * (end_ms - start_ms)
            turns = [
                turn for turn, t_ms in self._trace_requests(root_id) if lo <= t_ms <= hi
            ]
        else:
            turns = [meta.turns[k + 1] for k in self._legacy_start_candidates(meta)]
        if self._start_weighting == TrajectoryStartWeighting.REQUEST_COUNT:
            return float(len(turns))
        every_turn = [
            turn
            for cid in self._collect_trace_conversation_ids(root_id)
            if (stream := self._metadata_lookup.get(cid)) is not None
            for turn in stream.turns
        ]
        for turn in every_turn:
            self._recorded_output_tokens(root_id, turn)
        return float(sum(self._recorded_output_tokens(root_id, turn) for turn in turns))

    def _recorded_output_tokens(self, root_id: str, turn: TurnMetadata) -> int:
        tokens = getattr(turn, "max_tokens", None)
        if tokens is None:
            raise ValueError(
                f"trajectory_start_weighting={self._start_weighting} needs a recorded "
                f"output length (max_tokens) on every turn; trace {root_id!r} has a "
                "turn without one"
            )
        return tokens

    def _trajectory_snapshot_pct(self, trajectory: Trajectory) -> float:
        if trajectory.snapshot is None:
            meta = self._metadata_lookup.get(trajectory.conversation_id)
            n_turns = len(meta.turns) if meta is not None else 0
            return trajectory.start_turn_index / n_turns * 100.0 if n_turns > 0 else 0.0
        bounds = self._trace_time_bounds(trajectory.conversation_id)
        if bounds is None:
            return 0.0
        start_ms, end_ms = bounds
        duration_ms = end_ms - start_ms
        if duration_ms <= 0:
            return 0.0
        return (trajectory.snapshot.t_star_ms - start_ms) / duration_ms * 100.0

    @staticmethod
    def _trajectory_start_is_sendable(meta, turn_index: int) -> bool:
        """Return whether ``turn_index`` can be the first request of a session.

        Agentic replay starts a fresh session at ``k_i`` during WARMUP and at
        ``k_i + 1`` during PROFILING. A degenerate zero-new-token turn (a
        fully block-aligned pull-back/compaction) can have
        ``raw_messages=[]``. Such a turn is valid mid-session, but invalid as
        the first request of a fresh OpenAI chat session: vLLM/Kimi rejects an
        empty ``messages`` array in the chat template. Metadata stores only
        ``raw_messages_count`` instead of duplicating full OpenAI payloads.
        """
        if turn_index < 0 or turn_index >= len(meta.turns):
            return False
        turn = meta.turns[turn_index]

        raw_messages_count = getattr(turn, "raw_messages_count", None)
        if isinstance(raw_messages_count, int):
            if raw_messages_count > 0:
                return True
            return bool(meta.system_message or meta.user_context_message)

        # Backwards compatibility for old metadata and lightweight tests.
        raw_messages = getattr(turn, "raw_messages", None)
        if raw_messages is None:
            return True
        if raw_messages:
            return True
        return bool(meta.system_message or meta.user_context_message)

    def _build_child_index(self) -> dict[str, set[str]]:
        children_by_parent: dict[str, set[str]] = {}
        for meta in self._metadata_lookup.values():
            for branch in getattr(meta, "branches", []) or []:
                if branch.child_conversation_ids:
                    children_by_parent.setdefault(meta.conversation_id, set()).update(
                        branch.child_conversation_ids
                    )
        return children_by_parent

    def _collect_trace_conversation_ids(self, root_id: str) -> set[str]:
        """Return root + recursively reachable child conversation ids."""
        seen: set[str] = set()
        stack = [root_id]
        while stack:
            cid = stack.pop()
            if cid in seen:
                continue
            seen.add(cid)
            stack.extend(self._children_by_parent.get(cid, ()))
        return seen

    def _build_timestamped_trajectory(
        self, root_id: str, lane_index: int | None = None
    ) -> Trajectory | None:
        bounds = self._trace_time_bounds(root_id)
        if bounds is None:
            return None

        start_ms, end_ms = bounds
        duration_ms = end_ms - start_ms
        seed = (
            _seed_for_trace(self._random_seed, root_id)
            if lane_index is None
            else _seed_for_trace_lane(self._random_seed, root_id, lane_index)
        )
        rng = np.random.default_rng(seed)
        lo = start_ms + self._start_min_ratio * duration_ms
        hi = start_ms + self._start_max_ratio * duration_ms
        if hi < lo:
            hi = lo
        starts = (
            sorted(t for t in self._trace_timestamps(root_id) if lo <= t <= hi)
            if self._start_weighting != TrajectoryStartWeighting.NONE
            else []
        )
        if starts:
            # Start at a uniformly drawn request of the window: it is the first one profiled.
            t_star_ms = float(rng.choice(starts))
        else:
            t_star_ms = float(lo if hi == lo else rng.uniform(lo, hi))

        snapshot = self._snapshot_for(root_id, t_star_ms)
        if snapshot is None:
            return None
        self._warn_if_live_delta_snapshot_needs_prior_responses(root_id, snapshot)

        root_state = next(
            (state for state in snapshot.states if state.conversation_id == root_id),
            None,
        )
        start_turn_index = root_state.next_turn_index if root_state is not None else 0
        return Trajectory(
            conversation_id=root_id,
            start_turn_index=start_turn_index,
            snapshot=snapshot,
        )

    def _trace_time_bounds(self, root_id: str) -> tuple[float, float] | None:
        timestamps = self._trace_timestamps(root_id)
        if not timestamps:
            return None
        return min(timestamps), max(timestamps)

    def _trace_timestamps(self, root_id: str) -> list[float]:
        """Recorded request timestamps of every stream of a trace (root and subagents)."""
        return [t_ms for _, t_ms in self._trace_requests(root_id)]

    def _trace_requests(self, root_id: str) -> list[tuple[TurnMetadata, float]]:
        """Timestamped turns of every stream of a trace (root and subagents), each with its timestamp."""
        requests: list[tuple[TurnMetadata, float]] = []
        for cid in self._collect_trace_conversation_ids(root_id):
            meta = self._metadata_lookup.get(cid)
            if meta is None:
                continue
            for turn in meta.turns:
                t_ms = _as_timestamp_ms(getattr(turn, "timestamp_ms", None))
                if t_ms is not None:
                    requests.append((turn, t_ms))
        return requests

    def _replay_resume_boundaries(
        self, root_id: str, t_star_ms: float
    ) -> tuple[ReplayResumeBoundary, ...]:
        """Return exact completed stream prefixes at the sampled instant."""
        boundaries: list[ReplayResumeBoundary] = []
        for conversation_id in sorted(self._collect_trace_conversation_ids(root_id)):
            metadata = self._metadata_lookup.get(conversation_id)
            if metadata is None:
                continue
            next_turn_index = _next_turn_index_at_or_after(metadata, t_star_ms)
            completed_turns = (
                len(metadata.turns) if next_turn_index is None else next_turn_index
            )
            if completed_turns > 0:
                boundaries.append(
                    ReplayResumeBoundary(conversation_id, completed_turns)
                )
        return tuple(boundaries)

    def _warn_if_live_delta_snapshot_needs_prior_responses(
        self, root_id: str, snapshot: TrajectorySnapshot
    ) -> None:
        if self._warned_live_delta_snapshot:
            return
        if (
            self.dataset_metadata.default_context_mode
            != ConversationContextMode.DELTAS_WITHOUT_RESPONSES
        ):
            return
        if not any(state.next_turn_index > 0 for state in snapshot.states):
            return
        self._warned_live_delta_snapshot = True
        _logger.warning(
            "Agentic replay snapshot for trace %r starts at one or more "
            "non-zero turn indices while the dataset uses "
            "DELTAS_WITHOUT_RESPONSES. Earlier live assistant responses are "
            "not available to bootstrap skipped turns; replay can start "
            "in-flight subagents, but prompt fidelity for those skipped-prefix "
            "sessions remains limited unless the dataset provides responses.",
            root_id,
        )

    def _snapshot_for(
        self, root_id: str, t_star_ms: float
    ) -> TrajectorySnapshot | None:
        root_meta = self._metadata_lookup[root_id]
        parent_corr = str(uuid.uuid4())
        root_next_idx = _next_turn_index_at_or_after(root_meta, t_star_ms)

        states: list[ConversationState] = []
        child_states: list[ConversationState] = []
        pending_join_targets: set[int] = set()
        branch_runtimes = self._branch_runtimes(root_meta, root_next_idx)

        for runtime in branch_runtimes:
            start_ts = runtime.start_timestamp_ms
            # A root that still has to send the spawning turn starts the branch
            # itself; seeding the children too would run them twice. This also
            # covers a snapshot taken at the timestamp the spawning turn and the
            # branch start share.
            if (
                runtime.spawning_turn_index is not None
                and root_next_idx is not None
                and root_next_idx <= runtime.spawning_turn_index
            ):
                continue
            if start_ts is not None and t_star_ms < start_ts:
                spawn_ts = (
                    _turn_timestamp_ms(root_meta, runtime.spawning_turn_index)
                    if runtime.spawning_turn_index is not None
                    else None
                )
                spawn_turn_not_completed = (
                    runtime.spawning_turn_index is None
                    or spawn_ts is None
                    or t_star_ms < spawn_ts
                )
                if spawn_turn_not_completed:
                    continue

            branch_child_states: list[ConversationState] = []
            for child_cid in runtime.child_conversation_ids:
                child_meta = self._metadata_lookup.get(child_cid)
                if child_meta is None:
                    continue
                child_next_idx = _next_turn_index_at_or_after(child_meta, t_star_ms)
                if child_next_idx is None:
                    continue
                child_ts = _turn_timestamp_ms(child_meta, child_next_idx)
                # If the branch lacks an explicit start timestamp, use the
                # child's first request as a conservative spawn boundary.
                if start_ts is None:
                    first_ts = _turn_timestamp_ms(child_meta, 0)
                    if first_ts is not None and t_star_ms < first_ts:
                        continue
                branch_child_states.append(
                    ConversationState(
                        conversation_id=child_cid,
                        x_correlation_id=str(uuid.uuid4()),
                        next_turn_index=child_next_idx,
                        next_dispatch_offset_ms=_offset_ms(child_ts, t_star_ms),
                        agent_depth=getattr(child_meta, "agent_depth", 1) or 1,
                        parent_correlation_id=parent_corr,
                        # All streams of one snapshot lane share the synthetic
                        # parent_corr as their tree root id (it IS the root
                        # state's x_correlation_id). For a rootless lane (no root
                        # state) this still groups every background subagent into
                        # one tree so they share a single session slot.
                        root_correlation_id=parent_corr,
                        waiting_on_children=False,
                        join_target_turn_index=runtime.join_turn_index,
                        branch_id=runtime.branch_id,
                        join_gate_memberships=(
                            ((runtime.branch_id, runtime.join_turn_index),)
                            if (
                                runtime.branch_id is not None
                                and runtime.join_turn_index is not None
                            )
                            else ()
                        ),
                        branch_mode=runtime.mode,
                    )
                )

            child_states.extend(branch_child_states)
            if branch_child_states and runtime.join_turn_index is not None:
                pending_join_targets.add(runtime.join_turn_index)

        root_state: ConversationState | None = None
        if root_next_idx is not None:
            root_ts = _turn_timestamp_ms(root_meta, root_next_idx)
            waiting = root_next_idx in pending_join_targets
            root_state = ConversationState(
                conversation_id=root_id,
                x_correlation_id=parent_corr,
                next_turn_index=root_next_idx,
                next_dispatch_offset_ms=_offset_ms(root_ts, t_star_ms),
                agent_depth=getattr(root_meta, "agent_depth", 0),
                parent_correlation_id=None,
                root_correlation_id=parent_corr,
                waiting_on_children=waiting,
                join_target_turn_index=root_next_idx if waiting else None,
                branch_id=None,
                branch_mode=ConversationBranchMode.FORK,
            )
            states.append(root_state)

        # If children are active but the root's next timestamp is absent, keep
        # the children. This can happen for terminal background subagents.
        states.extend(child_states)
        if not states:
            return None
        if not any(not state.waiting_on_children for state in states):
            return None
        return TrajectorySnapshot(
            t_star_ms=t_star_ms,
            states=tuple(states),
            replay_resume_boundaries=self._replay_resume_boundaries(root_id, t_star_ms),
        )

    def _branch_runtimes(
        self, parent_meta: ConversationMetadata, next_turn_index: int | None
    ) -> list[_BranchRuntime]:
        join_by_branch: dict[str, int] = {}
        spawn_by_branch: dict[str, int] = {}
        for turn_idx, turn in enumerate(parent_meta.turns):
            for branch_id in getattr(turn, "branch_ids", []) or []:
                spawn_by_branch.setdefault(branch_id, turn_idx)
            # A live child must gate the first join its parent can still reach.
            # A join in the skipped prefix cannot consume its completion.
            if next_turn_index is None or turn_idx < next_turn_index:
                continue
            for prereq in getattr(turn, "prerequisites", []) or []:
                if (
                    prereq.kind == PrerequisiteKind.SPAWN_JOIN
                    and prereq.branch_id is not None
                    and prereq.branch_id not in join_by_branch
                ):
                    join_by_branch[prereq.branch_id] = turn_idx

        runtimes: list[_BranchRuntime] = []
        for branch in getattr(parent_meta, "branches", []) or []:
            start_ts = _as_timestamp_ms(getattr(branch, "start_timestamp_ms", None))
            if start_ts is None:
                child_starts = [
                    ts
                    for child_id in branch.child_conversation_ids
                    if (child_meta := self._metadata_lookup.get(child_id)) is not None
                    if (ts := _turn_timestamp_ms(child_meta, 0)) is not None
                ]
                if child_starts:
                    start_ts = min(child_starts)
            runtimes.append(
                _BranchRuntime(
                    branch_id=branch.branch_id,
                    child_conversation_ids=tuple(branch.child_conversation_ids),
                    mode=branch.mode,
                    is_background=branch.is_background,
                    start_timestamp_ms=start_ts,
                    join_turn_index=None
                    if branch.is_background
                    else join_by_branch.get(branch.branch_id),
                    spawning_turn_index=spawn_by_branch.get(branch.branch_id),
                )
            )
        return runtimes

    def session_for(
        self,
        trajectory: Trajectory,
        x_correlation_id: str | None = None,
    ) -> SampledSession:
        """Build a SampledSession for a trajectory with start_turn_index pre-set."""
        meta = self._metadata_lookup[trajectory.conversation_id]
        # A timestamp-less legacy trajectory is a depth-0 root: it is its own
        # tree root (root_correlation_id defaults to its x_correlation_id).
        return SampledSession(
            conversation_id=trajectory.conversation_id,
            metadata=meta,
            x_correlation_id=x_correlation_id or trajectory.x_correlation_id,
            start_turn_index=trajectory.start_turn_index,
        )

    def session_for_state(self, state: ConversationState) -> SampledSession:
        """Build a SampledSession for one live snapshot conversation state."""
        meta = self._metadata_lookup[state.conversation_id]
        return SampledSession(
            conversation_id=state.conversation_id,
            metadata=meta,
            x_correlation_id=state.x_correlation_id,
            agent_depth=state.agent_depth,
            parent_correlation_id=state.parent_correlation_id,
            root_correlation_id=state.root_correlation_id,
            branch_mode=state.branch_mode,
            start_turn_index=state.next_turn_index,
        )

    def next_recycle_conversation_id(self) -> str | None:
        """Return the next root conversation to recycle, drawn from the dataset
        sampler.

        Recycle reuses the SAME sampler that built the initial trajectories
        (constructed roots-only at orchestrator level), so it honours the
        dataset's ``sampling_strategy``: sequential -> round-robin over every
        root then wrap, shuffle -> shuffled passes, random -> with replacement.
        Every root is therefore reused about equally instead of favouring
        whichever traces a strategy-side queue happened to accumulate. Skips
        ids whose conversation has no spawnable session (missing metadata /
        zero turns), bounded to one full pass over the root pool so an
        all-unspawnable pool returns ``None`` rather than spinning.
        """
        for _ in range(max(1, self._pool_size)):
            cid = self._dataset_sampler.next_conversation_id()
            meta = self._metadata_lookup.get(cid)
            if meta is not None and meta.turns:
                return cid
        return None


def _as_timestamp_ms(value: object) -> float | None:
    if isinstance(value, int | float):
        v = float(value)
        # Reject non-finite timestamps (NaN / +-inf). A malformed loader value
        # would otherwise poison min()/max() in _trace_time_bounds and make
        # rng.uniform(lo, hi) raise OverflowError out of __init__. Treating it
        # as absent lets the trace use its remaining finite timestamps (or
        # fall back to the timestamp-less split).
        return v if math.isfinite(v) else None
    return None


def _turn_timestamp_ms(meta, turn_index: int) -> float | None:
    if turn_index < 0 or turn_index >= len(meta.turns):
        return None
    return _as_timestamp_ms(getattr(meta.turns[turn_index], "timestamp_ms", None))


def _next_turn_index_at_or_after(meta, t_star_ms: float) -> int | None:
    for idx, turn in enumerate(meta.turns):
        t_ms = _as_timestamp_ms(getattr(turn, "timestamp_ms", None))
        if t_ms is not None and t_ms >= t_star_ms:
            return idx
    return None


def _offset_ms(timestamp_ms: float | None, t_star_ms: float) -> float:
    if timestamp_ms is None:
        return 0.0
    return max(0.0, timestamp_ms - t_star_ms)
