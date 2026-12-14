# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""DAG branch orchestrator.

Intercepts parent-turn completion, dispatches child sessions (FORK or SPAWN
mode), tracks join completion, and releases per-parent state when the DAG
drains. See ``docs/benchmark-modes/dag.md`` for user-facing semantics.

Delayed joins (K>1)
-------------------
A parent may spawn children on turn T whose join fires on turn T+K for any
K>=1. The parent progresses turns T+1..T+K-1 normally while children execute
in parallel, and only suspends on the turn that immediately precedes the
gated turn. This matches the conflux author model and is validated at load
time by ``validate_for_orchestrator_v1``.

Dispatch offsets (SPAWN mode)
-----------------------------
A SPAWN child whose recorded first request starts after the branch spawn
(child turn-0 ``timestamp_ms`` past the branch ``start_timestamp_ms``)
dispatches through the shared replay scheduler at that offset instead of
firing immediately, reproducing the recorded in-subagent timing (e.g. a
weka overflow stream whose first request landed minutes after the subagent
spawned). A child can also specify an authored first-turn delay and waits
for the longer of that delay and the recorded offset. Join gates and
descendant counts are registered before scheduling, so gated parents wait
for delayed children.

Sticky-routing locality (FORK mode)
-----------------------------------
FORK-mode children are routed to the parent's worker via the sticky router
(keyed by ``parent_correlation_id``). Because the parent's ``UserSession``
lives in the same worker's local memory, the child's
``UserSessionManager.create_and_store`` can clone ``turn_list`` directly
from the parent session with no cross-process plumbing. The orchestrator
bumps the parent's sticky refcount via
``StickyCreditRouter.register_child_routing`` before dispatching FORK-mode
children and releases it via ``release_child_routing`` when each child
terminates. SPAWN-mode children bump no parent refcount: their first turn
lands on the parent's worker when its sticky entry is live, then the router
pins them under their own correlation id until their final turn.

Credit return flow
------------------
``CreditCallbackHandler.on_credit_return`` processing order::

    1. Atomic counting (progress.increment_returned)
    2. Track prefill release if TTFT never arrived
    3. Release concurrency slots (skipped for children: agent_depth > 0)
    4. DAG child-completion hook (on_child_leaf_reached / on_child_errored
       for final-turn child credits only)
    5. Signal all_credits_returned_event (deferred if DAG has pending work)
    6. intercept(credit): spawn branches declared on the completed turn and
       return True IFF the parent's NEXT turn is a gated turn with
       unsatisfied prereqs.
    7. Strategy dispatch if not intercepted (child bypass uses
       ``agent_depth > 0``)

Stop-condition interaction
--------------------------
Three coordinated guards achieve zero-overshoot, zero-deadlock around DAG
work that outlives the phase's root-sampling completion::

1. **Callback-handler child bypass** (step 7): credit returns carrying
   ``agent_depth > 0`` always reach ``handle_credit_return`` even after
   ``can_send_any_turn`` flips False. Without this, child final returns
   would be silently dropped, leaving parents stuck in ``_active_joins``.

2. **Completion-event deferral** (step 5): when a root's final return is
   about to trigger child dispatch or when the orchestrator still has
   ``has_pending_branch_work()`` (both folded into ``_dag_work_pending``),
   the all-credits-returned event is held until the DAG drains.

3. **Session-slot bypass for children** (``CreditIssuer.issue_credit``):
   children with ``agent_depth > 0`` never acquire a session slot, so the
   callback handler's matching release is gated on ``agent_depth == 0``.
   The two sides are symmetric — see ``credit/issuer.py`` and
   ``credit/callback_handler.py``.

Cleanup
-------
``PhaseRunner`` calls ``cleanup()`` at every phase-exit path. Late credit
returns after cleanup find ``_cleaning_up=True`` and short-circuit without
dispatching new work. ``cleanup()`` logs final ``BranchStats`` and warns
about any leaked per-parent state — normally empty, non-empty indicates a
DAG that failed to drain (worker crash, protocol mismatch, bug).
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections import defaultdict
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from aiperf.common import random_generator as _rng
from aiperf.common.enums import (
    CacheBustTarget,
    ConversationBranchMode,
    CreditPhase,
    PrerequisiteKind,
)
from aiperf.common.environment import Environment
from aiperf.common.models.branch_stats import BranchStats
from aiperf.credit.dispatch import ChildDispatchResult

if TYPE_CHECKING:
    from aiperf.common.loop_scheduler import LoopScheduler

__all__ = [
    "BranchOrchestrator",
    "BranchStats",
    "ChildJoinEntry",
    "PendingBranchJoin",
    "PrereqState",
]

logger = logging.getLogger(__name__)


def _as_timestamp_ms(value) -> float | None:
    """Coerce a metadata timestamp to float ms; anything non-numeric is None."""
    if isinstance(value, int | float) and math.isfinite(value):
        return float(value)
    return None


def _turn0_timestamp_ms(meta) -> float | None:
    """First-turn timestamp of a conversation metadata, or None."""
    turns = getattr(meta, "turns", None)
    if not isinstance(turns, list | tuple) or not turns:
        return None
    return _as_timestamp_ms(getattr(turns[0], "timestamp_ms", None))


@dataclass
class PrereqState:
    """Per-prereq gate state (Phase 3).

    Tracks the number of expected child completions (``expected``) and the
    set of child correlation ids that have already reported (``completed``).
    The set form gives idempotent double-delivery protection; the counter
    form lets multiple spawn points contribute to the same ``prereq_key``
    (fan-in) without requiring the orchestrator to know every child
    correlation id at registration time.

    ``registered`` is False until the spawning turn actually fires and
    ``expected`` has been incremented for at least one child. Fan-in
    requires the gate to be seeded with every declared prereq_key at
    pending-join-creation time so a prereq that fires-and-completes before
    the sibling prereq registers doesn't prematurely satisfy the gate.
    """

    expected: int = 0
    completed: set[str] = field(default_factory=set)
    registered: bool = False

    @property
    def is_done(self) -> bool:
        """True once the prereq has been registered and every expected
        completion has landed. Unregistered prereqs are never done — even
        with expected==0 — because some future spawning turn will increment
        ``expected``.
        """
        return self.registered and len(self.completed) >= self.expected


@dataclass
class PendingBranchJoin:
    """Join state for a parent session awaiting outstanding children.

    Holds everything the credit issuer needs to build the parent's gated
    TurnToSend without re-entering the conversation source, so the orchestrator
    stays the single source of truth for join bookkeeping.

    Phase 3 uses ``outstanding: dict[prereq_key, PrereqState]`` where each
    ``PrereqState`` carries an ``expected`` counter and a ``completed`` set.
    A single gated turn may have multiple prereq keys (fan-in); all must be
    done for ``is_satisfied`` to be True.
    """

    parent_x_correlation_id: str
    parent_conversation_id: str
    parent_num_turns: int
    parent_agent_depth: int = 0
    parent_parent_correlation_id: str | None = None
    parent_root_correlation_id: str | None = None
    gated_turn_index: int | None = None
    outstanding: dict[str, PrereqState] = field(default_factory=dict)
    parent_branch_mode: ConversationBranchMode = ConversationBranchMode.FORK
    parent_has_forks_on_gated_turn: bool = False
    is_blocked: bool = False
    created_at_ns: int = field(default_factory=time.monotonic_ns)
    # Cache-bust state captured from the credit that suspends the parent so
    # the gated turn dispatched after children join carries the same marker
    # as turns 0..k-1 (otherwise the join turn would silently disable
    # cache-bust for that one turn).
    parent_cache_bust_marker: str | None = None
    parent_cache_bust_target: CacheBustTarget = CacheBustTarget.NONE
    # True iff the gated (join) turn is itself request-free -- carried so
    # ``dispatch_join_turn`` builds a ``no_request`` ``TurnToSend`` (a
    # request-free orchestrator spine's join turns issue no HTTP request).
    parent_no_request_on_gated_turn: bool = False
    # Per-round think-time (ms) applied before the gated turn is dispatched --
    # the coordinator's wait after a round's branches drain, before the next
    # round fires. Median for the sampled-distribution draw in _resolve_think_ms.
    parent_delay_ms_on_gated_turn: float = 0.0
    replay_deadline_elapsed: bool = True
    """Whether the gated turn's recorded replay deadline has elapsed.

    A blocked join releases at the later of this deadline and its last child
    completion. Untimed joins keep the default ``True``.
    """
    replay_deadline_armed: bool = False
    """Whether a replay-deadline timer has already been registered."""

    @property
    def is_satisfied(self) -> bool:
        """True when every prereq's expected completions have all arrived."""
        return all(s.is_done for s in self.outstanding.values())

    @property
    def can_release(self) -> bool:
        """True when both child prerequisites and replay timing are ready."""
        return self.is_satisfied and self.replay_deadline_elapsed

    @property
    def total_outstanding(self) -> int:
        """Total outstanding children across all prereqs (for diagnostics)."""
        return sum(
            max(0, s.expected - len(s.completed)) for s in self.outstanding.values()
        )


@dataclass(slots=True, frozen=True)
class ChildJoinEntry:
    """Tracks which parent pending-join a blocking child belongs to.

    ``prereq_key`` is ``None`` for background children (no gate); they still
    appear in ``_child_to_join`` so ``has_pending_branch_work`` and cleanup
    see them, but satisfying the entry skips gate bookkeeping.
    """

    parent_correlation_id: str
    gated_turn_index: int | None
    prereq_key: str | None


class BranchOrchestrator:
    """Handles DAG branch dispatch (FORK and SPAWN modes).

    See the module docstring for the credit-return flow, stop-condition
    guards, and cleanup semantics.
    """

    def __init__(
        self,
        conversation_source,
        credit_issuer,
        sticky_router=None,
        *,
        benchmark_id: str = "unknown",
        cache_bust_target: CacheBustTarget = CacheBustTarget.NONE,
        session_tree_registry=None,
        cache_bust_ledger=None,
        allow_accelerated_warmup: bool = False,
        scheduler: LoopScheduler | None = None,
    ) -> None:
        self._cs = conversation_source
        self._issuer = credit_issuer
        self._sticky_router = sticky_router
        self._benchmark_id = benchmark_id
        self._cache_bust_target = cache_bust_target
        # Shared CacheBustLedger (root_correlation_id -> marker). Descendants
        # resolve their tree-root's marker through it so the whole tree shares one
        # prefix-cache domain; None when no ledger is wired (e.g. unit tests with
        # cache-bust disabled).
        self._marker_ledger = cache_bust_ledger
        # Set by PhaseRunner only for fixed schedule; see
        # set_schedule_target_resolver.
        self._schedule_target_perf_sec: Callable[[float], float] | None = None
        # Per-tree session-slot ledger (agentic replay only; None otherwise).
        # Every descendant this orchestrator spawns or snapshot-seeds is
        # registered against its tree's root_correlation_id so the tree's
        # session slot is held until the last descendant drains. Acquisition of
        # the slot happens in the credit issuer; the orchestrator only adjusts
        # the per-tree outstanding count.
        self._session_tree_registry = session_tree_registry
        self._allow_accelerated_warmup = allow_accelerated_warmup
        self._scheduler = scheduler
        self._accelerated_warmup_started = False
        self._handoff_snapshot_taken = False
        # child x_correlation_id -> its tree's root_correlation_id, so the
        # terminal-completion / rollback paths can decrement the right tree.
        self._child_root: dict[str, str] = {}
        self._child_modes: dict[str, ConversationBranchMode] = {}
        # Two-level pending-join state: a "future" join is registered at
        # spawn time and promoted to "active" once the parent reaches the
        # turn immediately preceding the gated turn. Satisfying a join that
        # is still future-only pops it silently (no dispatch); satisfying
        # an active join dispatches the gated turn.
        self._future_joins: dict[str, dict[int, PendingBranchJoin]] = {}
        self._active_joins: dict[str, PendingBranchJoin] = {}
        self._child_to_join: dict[str, list[ChildJoinEntry]] = ChildJoinIndex()
        self._parent_locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)
        self._descendant_counts: dict[str, int] = {}
        # Phase 2b: records (conv_id, branch_id) for branches that were
        # pre-dispatched via dispatch_pre_session_branches. The per-turn
        # spawn path in intercept skips branches that appear here so the
        # children are not dispatched a second time when the parent's
        # turn 0 credit returns.
        self._pre_dispatched_branches: set[tuple[str, str]] = set()
        self._overlap_dispatched_branches: set[tuple[str, str, str]] = set()
        # Same membership indexed by root. close_replay_root runs every time a
        # session tree drains; rebuilding a set sized by every live tree is
        # O(live lanes) per drain, which is O(50k) at the 50k target.
        self._overlap_by_root: dict[str, set[tuple[str, str, str]]] = {}
        self._fail_fast = Environment.DAG.FAIL_FAST
        self._cleaning_up: bool = False
        # Pulsed (set, then replaced) by cleanup() and at the sending cutoff
        # (expire_replay_deadlines) to wake think-time sleepers. A woken sleeper
        # returns early only if its gated turn would now be refused; otherwise it
        # keeps its authored pacing (e.g. a nested spine still running its rounds
        # after --num-conversations stops root sending).
        self._think_time_wake: asyncio.Event = asyncio.Event()
        # Latched once the run stops wanting a recorded-timestamp hold: at the
        # sending cutoff (expire_replay_deadlines) or at teardown (cleanup).
        # A latch rather than a pulse because, unlike think-time, the hold it
        # guards can never become legal again -- the issuer refuses the turn
        # past that boundary, so waiting on would only stretch the measured
        # window.
        self._schedule_stopped: asyncio.Event = asyncio.Event()
        # SPAWN children whose recorded first request starts after the branch
        # spawn dispatch through the shared replay scheduler (see
        # _start_delayed_first_turn), so the system-idle cap can advance those
        # timers uniformly with every other replay timer. The task map is a
        # compatibility fallback for isolated callers that provide no scheduler,
        # keyed by child x_correlation_id so the sending cutoff cancels only
        # tasks still waiting out their offset, never one already dispatching.
        self._delayed_dispatch_tasks: dict[str, asyncio.Task] = {}
        self._finite_dispatch_tasks: set[asyncio.Task] = set()
        # Delayed children whose turn-0 has not dispatched yet:
        # child x_correlation_id -> (child session, parent x_correlation_id).
        # Their bookkeeping is registered at spawn time, so when the phase
        # stops sending (and cancels their timers) they must be rolled back
        # explicitly; see _abandon_cancelled_child_dispatches.
        self._pending_delayed_children: dict[str, tuple[Any, str]] = {}
        # Children whose next turn waits on a strategy-owned scheduler timer
        # (think-time continuations, snapshot-seeded turns). Stopped
        # explicitly when the phase stops sending; see park_child_turn.
        self._parked_child_turns: set[str] = set()
        # A timer's handle can change when replay idle time is compressed.
        self._child_dispatch_timers: dict[str, Coroutine] = {}
        # Drain observer: sync callback fired after state mutations that may
        # drain has_pending_branch_work() to False. Wired by
        # CreditCallbackHandler.set_branch_orchestrator to re-evaluate the
        # deferred all-credits-returned signal when the last drain step
        # lands between concurrent on_credit_return callbacks (no further
        # return arrives to re-trigger the check). Without this hook the
        # phase runner's pre-wait short-circuit and drain-timeout backstop
        # are the only safety nets — both work, but the short-circuit only
        # catches the race when the runner is late, and the backstop costs
        # a drain timeout's worth of wall clock per occurrence. Closing the
        # race at the source eliminates both costs.
        self._drain_observer = None
        self.stats = BranchStats()
        # Pre-built index: (conv_id, spawning_turn_idx) -> list of
        # (branch_id, gated_turn_idx, prereq_key). Built once at init from
        # each turn's SPAWN_JOIN prerequisites; the mapping resolves a
        # declared branch back to the turn on which it was authored so
        # spawn-time code can register the future join directly.
        self._prereq_index: dict[tuple[str, int], list[tuple[str, int, str]]] = {}
        # Phase 3 fan-in seed: (conv_id, gated_turn_idx) -> set of all
        # prereq_keys that the gated turn needs. When a pending join is
        # created we pre-seed ``outstanding`` with an unregistered
        # PrereqState for every expected prereq so fan-in doesn't fire
        # early when one branch completes before another branch's spawning
        # turn has been reached.
        self._gated_turn_prereq_keys: dict[tuple[str, int], set[str]] = {}
        # (conv_id, gated_turn_idx, prereq_key) -> spawning turn index.
        # Snapshot seeding consults this to tell prereqs whose spawning turn
        # already fired before t* (their children either appear live in the
        # snapshot or completed entirely pre-t*) apart from prereqs whose
        # spawning turn will fire during replay.
        self._prereq_spawning_turn: dict[tuple[str, int, str], int] = {}
        # Defense-in-depth duplicate detection against future loaders that
        # bypass ``validate_for_orchestrator_v1``. A given
        # ``(branch_id, gated_turn_idx)`` tuple must not appear twice — that
        # would mean two identical prereq entries were authored.
        self._build_prereq_index()

    def start_accelerated_warmup(self) -> None:
        """Enable normal DAG interception during accelerated warmup replay."""
        if self._allow_accelerated_warmup:
            self._accelerated_warmup_started = True

    def close_replay_root(self, root_correlation_id: str) -> None:
        """Discard per-instance overlap markers after a tree drains."""
        self._overlap_dispatched_branches.difference_update(
            self._overlap_by_root.pop(root_correlation_id, ())
        )

    def _mark_overlap_dispatched(self, credit, branch_ids: list[str]) -> None:
        root_corr = credit.effective_root_correlation_id
        markers = {
            (root_corr, credit.x_correlation_id, branch_id) for branch_id in branch_ids
        }
        if markers:
            self._overlap_dispatched_branches.update(markers)
            self._overlap_by_root.setdefault(root_corr, set()).update(markers)

    def snapshot_annotations(
        self,
    ) -> tuple[dict[str, int], dict[str, list[tuple[str | None, int | None]]]]:
        """Return blocked-parent and child-join metadata for phase handoff.

        Child annotations preserve *every* gated membership for multi-consumer
        fan-in (one branch feeding multiple parent gates). Ungated tracked
        children serialize as ``[(None, None)]``.
        """
        self._handoff_snapshot_taken = True
        blocked = {
            correlation_id: pending.gated_turn_index
            for correlation_id, pending in self._active_joins.items()
            if pending.gated_turn_index is not None and not pending.is_satisfied
        }
        children: dict[str, list[tuple[str | None, int | None]]] = {}
        for correlation_id, entries in self._child_to_join.items():
            gated = [
                (item.prereq_key.split(":", 1)[1], item.gated_turn_index)
                for item in entries
                if item.prereq_key
            ]
            children[correlation_id] = gated if gated else [(None, None)]
        return blocked, children

    def _build_prereq_index(self) -> None:
        dataset_meta = getattr(self._cs, "dataset_metadata", None)
        conversations = getattr(dataset_meta, "conversations", None) or []
        for conv in conversations:
            # Resolve each SPAWN_JOIN prereq to the spawning turn that
            # declared the referenced branch_id.
            branch_declaration_turn: dict[str, int] = {}
            for turn_idx, turn in enumerate(conv.turns):
                for b_id in turn.branch_ids or []:
                    branch_declaration_turn.setdefault(b_id, turn_idx)
            for gated_idx, turn in enumerate(conv.turns):
                for prereq in turn.prerequisites:
                    if prereq.kind != PrerequisiteKind.SPAWN_JOIN:
                        continue
                    if prereq.branch_id is None:
                        continue
                    spawning_idx = branch_declaration_turn.get(prereq.branch_id)
                    if spawning_idx is None:
                        continue
                    prereq_key = f"SPAWN_JOIN:{prereq.branch_id}"
                    key = (conv.conversation_id, spawning_idx)
                    bucket = self._prereq_index.setdefault(key, [])
                    entry = (prereq.branch_id, gated_idx, prereq_key)
                    bucket.append(entry)
                    # Phase 3 fan-in seed: track every prereq_key feeding
                    # this (conv_id, gated_idx) so gate creation knows the
                    # full set of prereqs to wait for.
                    self._gated_turn_prereq_keys.setdefault(
                        (conv.conversation_id, gated_idx), set()
                    ).add(prereq_key)
                    self._prereq_spawning_turn[
                        (conv.conversation_id, gated_idx, prereq_key)
                    ] = spawning_idx
        # Per-round think-time distributions, keyed by orchestrator conversation
        # id. Present only for spines authored with a sampled think-time; the
        # median is each gated turn's stamped delay_ms.
        self._think_time_by_conv = {
            c.conversation_id: c.think_time
            for c in conversations
            if getattr(c, "think_time", None) is not None
        }

    def get_branch_ids(self, credit) -> list[str]:
        """Look up the completed turn's ``branch_ids`` from metadata.

        Public so the credit-callback handler can probe whether a returning
        credit will trigger DAG dispatch (used to defer phase-completion
        signalling).
        """
        meta = self._cs.get_metadata(credit.conversation_id)
        if credit.turn_index >= len(meta.turns):
            return []
        return list(meta.turns[credit.turn_index].branch_ids)

    async def on_credit_issued(self, credit) -> None:
        """Start branches that overlapped their spawning request in the capture."""
        if credit.finite_replay:
            return
        if self._cleaning_up or credit.agent_depth > 0:
            return
        if credit.phase == CreditPhase.WARMUP and not self._accelerated_warmup_started:
            return
        overlapping = self._overlapping_spawn_branch_ids(credit)
        if not overlapping:
            return
        parent_corr = credit.x_correlation_id
        parent_meta = self._cs.get_metadata(credit.conversation_id)
        parent_start_ms = _as_timestamp_ms(
            parent_meta.turns[credit.turn_index].timestamp_ms
        )
        async with self._parent_locks[parent_corr]:
            await self._spawn_children_and_register_gates(
                credit,
                overlapping,
                dispatch_origin_ms=parent_start_ms,
            )
            self._mark_overlap_dispatched(credit, overlapping)

    async def on_transport_dispatched(self, credit) -> None:
        if self._cleaning_up or not credit.finite_replay:
            return
        overlapping = self._overlapping_spawn_branch_ids(credit)
        if not overlapping:
            return
        parent_meta = self._cs.get_metadata(credit.conversation_id)
        parent_start_ms = _as_timestamp_ms(
            parent_meta.turns[credit.turn_index].timestamp_ms
        )
        assert parent_start_ms is not None
        parent_corr = credit.x_correlation_id
        async with self._parent_locks[parent_corr]:
            overlapping = [
                branch_id
                for branch_id in overlapping
                if (
                    credit.effective_root_correlation_id,
                    parent_corr,
                    branch_id,
                )
                not in self._overlap_dispatched_branches
            ]
            if not overlapping:
                return
            await self._spawn_children_and_register_gates(
                credit,
                overlapping,
                dispatch_origin_ms=parent_start_ms,
            )
            self._mark_overlap_dispatched(credit, overlapping)

    def _overlapping_spawn_branch_ids(self, credit) -> list[str]:
        parent_meta = self._cs.get_metadata(credit.conversation_id)
        if getattr(
            parent_meta, "replay_scope_id", None
        ) is None or credit.turn_index >= len(parent_meta.turns):
            return []
        turn_meta = parent_meta.turns[credit.turn_index]
        parent_start_ms = _as_timestamp_ms(turn_meta.timestamp_ms)
        parent_api_ms = _as_timestamp_ms(turn_meta.api_time_ms)
        if parent_start_ms is None or parent_api_ms is None or parent_api_ms <= 0:
            return []
        parent_end_ms = parent_start_ms + parent_api_ms
        branches_by_id = {branch.branch_id: branch for branch in parent_meta.branches}
        return [
            branch_id
            for branch_id in turn_meta.branch_ids
            if (branch := branches_by_id.get(branch_id)) is not None
            and branch.mode == ConversationBranchMode.SPAWN
            and (branch_start := self._branch_start_timestamp_ms(branch)) is not None
            and branch_start < parent_end_ms
        ]

    def _marker_for_root(self, root_correlation_id: str | None) -> str | None:
        """Resolve the tree-root cache-bust marker for a spawned descendant.

        The marker is a property of the trajectory TREE (``root_correlation_id``):
        every descendant — subagents and flat agents at any depth — reuses the
        root's marker instead of minting its own, so the whole tree is one
        prefix-cache domain (a per-child marker would force the server to
        re-prefill any prefix the agents share). The root's marker was minted at
        trajectory setup (``AgenticReplayTiming._mint_marker_for_session``) and
        lives in the shared ledger keyed by ``root_correlation_id``. Returns None
        when cache-bust is disabled, the root has no marker, or no ledger is wired.
        """
        if self._cache_bust_target == CacheBustTarget.NONE or not root_correlation_id:
            return None
        if self._marker_ledger is None:
            return None
        return self._marker_ledger.session_marker.get(root_correlation_id)

    def _mint_child_marker(self, child_conversation_id: str) -> str | None:
        """Mint a marker for a DAG-authored pre-session (turn-0 background) child.

        Used only by ``dispatch_pre_session_branches``, where the spawning root
        session does not exist yet (``parent_correlation_id=None``), so the
        root's marker cannot be resolved from the ledger. Per-turn spawned
        descendants instead use ``_marker_for_root`` to share the tree marker.
        Returns None when cache-bust is disabled (target=NONE).
        """
        from aiperf.timing.strategies.cache_bust import build_cache_bust_marker

        if self._cache_bust_target == CacheBustTarget.NONE:
            return None
        return build_cache_bust_marker(
            self._benchmark_id,
            0,
            0,
            child_conversation_id,
            target=self._cache_bust_target,
        )

    async def dispatch_pre_session_branches(self) -> None:
        """Pre-dispatch background SPAWN children marked dispatch_timing='pre'.

        Called once by ``PhaseRunner.run`` before the strategy starts issuing
        root turn-0 credits. Fires each qualifying child with ``agent_depth=1``
        and ``parent_correlation_id=None`` — no real parent session exists
        yet. The per-turn spawn path (``_spawn_children_and_register_gates``)
        consults ``self._pre_dispatched_branches`` to skip these branches on
        the parent's turn-0 credit return so children are not dispatched
        twice.

        Validator (orchestrator_v1) guarantees the branches reaching this
        path are SPAWN mode, ``is_background=True``, attached to turn 0 of
        a root conversation.
        """
        if self._cleaning_up:
            return
        dataset_meta = getattr(self._cs, "dataset_metadata", None)
        if dataset_meta is None:
            return
        conversations = getattr(dataset_meta, "conversations", None) or []
        for conv in conversations:
            # Filter primarily on ``is_root`` so SPAWN-mode children
            # (``is_root=False`` but ``agent_depth=0`` by sampler semantics)
            # are skipped. ``agent_depth > 0`` stays as a defensive belt for
            # programmatic bypass that would otherwise dispatch a nested
            # child's pre branch as if it were a root.
            is_root = getattr(conv, "is_root", True)
            if not is_root or getattr(conv, "agent_depth", 0) > 0 or not conv.turns:
                continue
            turn0_branch_ids = set(conv.turns[0].branch_ids or [])
            for branch in conv.branches:
                if getattr(branch, "dispatch_timing", "post") != "pre":
                    continue
                # Validator enforces this, but guard defensively so buggy
                # loaders can't silently skip the turn-0 attachment.
                if branch.branch_id not in turn0_branch_ids:
                    continue
                for child_cid in branch.child_conversation_ids:
                    try:
                        child_session = self._cs.start_pre_session_child(
                            child_cid,
                            cache_bust_marker=self._mint_child_marker(child_cid),
                            cache_bust_target=self._cache_bust_target,
                        )
                    except Exception:
                        logger.exception(
                            "start_pre_session_child failed for %s", child_cid
                        )
                        self.stats.children_errored += 1
                        continue
                    result = ChildDispatchResult.normalize(
                        await self._issuer.dispatch_first_turn(child_session)
                    )
                    if result.preserves_tracking:
                        self.stats.children_spawned += 1
                    else:
                        # Terminal refusal before the child reaches the wire.
                        # Exceptions are caught above; tally this as truncated.
                        self.stats.children_truncated += 1
                self._pre_dispatched_branches.add(
                    (conv.conversation_id, branch.branch_id)
                )

    def _register_tree_descendants(self, root_corr: str | None, n: int) -> None:
        """Add ``n`` descendants to their session tree's outstanding count.

        Mirrors the per-parent ``_descendant_counts`` bump but keyed on the
        tree's root so the tree's session slot is held until the WHOLE tree
        (root + every descendant at any depth) drains. No-op when tree
        accounting is not engaged."""
        if self._session_tree_registry is not None and root_corr is not None and n > 0:
            self._session_tree_registry.register_descendants(root_corr, n)

    def _tree_descendant_done(self, child_corr: str) -> None:
        """Account one descendant terminally finishing against its tree.

        Pops the child's recorded tree root and decrements that tree's
        outstanding count; the registry releases the tree's session slot (and
        recycles the freed lane) once the tree drains. Idempotent: a child with
        no recorded root (already accounted, or never tracked) is a no-op."""
        root_corr = self._child_root.pop(child_corr, None)
        if self._session_tree_registry is not None and root_corr is not None:
            self._session_tree_registry.on_descendant_done(root_corr)

    def _register_fork_routing(
        self,
        parent_corr: str,
        mode: ConversationBranchMode,
        child_corr: str | None = None,
    ) -> None:
        """Bump the parent's sticky routing refcount for a FORK child.

        FORK children sticky-route to the parent's worker; the refcount is
        balanced by ``_handle_child_done``'s ``release_child_routing`` on leaf.
        SPAWN children register no refcount; the router pins them under their
        own id instead.
        """
        if mode == ConversationBranchMode.FORK and self._sticky_router is not None:
            # Pass the child's own id so its descendants resolve to the same
            # entry: only the session root owns one, so a depth-2 grandchild
            # looking up its depth-1 parent used to miss entirely.
            self._sticky_router.register_child_routing(parent_corr, child_corr)

    def _seeded_join_entries(
        self,
        *,
        parent_corr: str,
        parent_state: Any,
        parent_meta: Any,
        child_state: Any,
        cache_bust_markers: dict[str, str | None] | None,
    ) -> list[ChildJoinEntry]:
        memberships = list(child_state.join_gate_memberships)
        if (
            not memberships
            and child_state.join_target_turn_index is not None
            and child_state.branch_id is not None
        ):
            memberships = [(child_state.branch_id, child_state.join_target_turn_index)]
        if parent_state is None or parent_meta is None or not memberships:
            return [
                ChildJoinEntry(
                    parent_correlation_id=parent_corr,
                    gated_turn_index=None,
                    prereq_key=None,
                )
            ]

        cache_bust_marker = (cache_bust_markers or {}).get(
            parent_state.root_correlation_id or parent_state.x_correlation_id
        )
        entries: list[ChildJoinEntry] = []
        for branch_id, gated_idx in memberships:
            prereq_key = f"SPAWN_JOIN:{branch_id}"
            pending = self._ensure_seeded_join(
                parent_state=parent_state,
                parent_meta=parent_meta,
                gated_idx=gated_idx,
                cache_bust_marker=cache_bust_marker,
            )
            prereq_state = pending.outstanding.setdefault(prereq_key, PrereqState())
            prereq_state.expected += 1
            prereq_state.registered = True
            entries.append(
                ChildJoinEntry(
                    parent_correlation_id=parent_corr,
                    gated_turn_index=gated_idx,
                    prereq_key=prereq_key,
                )
            )
        return entries

    def seed_snapshot(
        self,
        states,
        *,
        cache_bust_markers: dict[str, str | None] | None = None,
        join_release_delays_ms: dict[str, float] | None = None,
    ) -> None:
        """Seed join bookkeeping from an agentic replay wall-clock snapshot.

        Normal DAG state is discovered by observing a parent turn return and
        spawning children from that event. Snapshot replay starts after that
        event has already happened, so the strategy provides already-live
        child states and any gated parent state here.
        """
        if self._cleaning_up:
            return

        states_by_corr = {state.x_correlation_id: state for state in states}
        join_release_delays_ms = join_release_delays_ms or {}
        children_by_parent: dict[str, list] = defaultdict(list)
        for state in states:
            if state.agent_depth > 0 and state.parent_correlation_id is not None:
                children_by_parent[state.parent_correlation_id].append(state)

        for parent_corr, child_states in children_by_parent.items():
            self._seed_snapshot_parent(
                parent_corr=parent_corr,
                child_states=child_states,
                parent_state=states_by_corr.get(parent_corr),
                cache_bust_markers=cache_bust_markers,
                join_release_delay_ms=join_release_delays_ms.get(parent_corr, 0.0),
            )

    def _seed_snapshot_parent(
        self,
        *,
        parent_corr: str,
        child_states: list,
        parent_state,
        cache_bust_markers: dict[str, str | None] | None,
        join_release_delay_ms: float,
    ) -> None:
        """Restore one snapshot parent's children, joins, and tree accounting."""
        parent_meta = (
            self._cs.get_metadata(parent_state.conversation_id)
            if parent_state is not None
            else None
        )
        for child_state in child_states:
            self._child_modes[child_state.x_correlation_id] = child_state.branch_mode
            self._register_fork_routing(
                parent_corr,
                child_state.branch_mode,
                child_state.x_correlation_id,
            )
            self._child_to_join[child_state.x_correlation_id] = (
                self._seeded_join_entries(
                    parent_corr=parent_corr,
                    parent_state=parent_state,
                    parent_meta=parent_meta,
                    child_state=child_state,
                    cache_bust_markers=cache_bust_markers,
                )
            )
            self._child_root[child_state.x_correlation_id] = (
                child_state.root_correlation_id or parent_corr
            )

        if parent_state is not None and parent_state.waiting_on_children:
            pending = self._active_joins.get(parent_corr)
            if pending is not None:
                self._arm_join_replay_deadline(pending, join_release_delay_ms)

        tracked_children = len(child_states)
        if not tracked_children:
            return
        # Per-parent drain accounting stays keyed on the direct parent
        # (``has_pending_branch_work`` / intercept drain). Session-tree
        # accounting keys on the depth-0 root — same as live spawn.
        self._descendant_counts[parent_corr] = (
            self._descendant_counts.get(parent_corr, 0) + tracked_children
        )
        roots: dict[str, int] = defaultdict(int)
        for child_state in child_states:
            roots[self._child_root[child_state.x_correlation_id]] += 1
        for tree_root, count in roots.items():
            self._register_tree_descendants(tree_root, count)
        self.stats.children_spawned += tracked_children

    def _ensure_seeded_join(
        self,
        *,
        parent_state,
        parent_meta,
        gated_idx: int,
        cache_bust_marker: str | None,
    ) -> PendingBranchJoin:
        parent_corr = parent_state.x_correlation_id
        active = self._active_joins.get(parent_corr)
        if active is not None and active.gated_turn_index == gated_idx:
            return active
        future = self._future_joins.get(parent_corr, {}).get(gated_idx)
        if future is not None:
            return future

        has_forks = False
        no_request = False
        delay_ms = 0.0
        if 0 <= gated_idx < len(parent_meta.turns):
            gated_turn = parent_meta.turns[gated_idx]
            has_forks = bool(getattr(gated_turn, "has_forks", False))
            # Parity with _ensure_future_join: a request-free spine's gated
            # turn must stay no_request and keep its per-round think-time even
            # when the join is reconstructed on the t*-warmup seeding path,
            # otherwise a seeded spine silently sends a real join request with
            # no inter-round wait.
            no_request = bool(getattr(gated_turn, "no_request", False))
            delay_ms = float(getattr(gated_turn, "delay_ms", 0.0) or 0.0)

        pending = PendingBranchJoin(
            parent_x_correlation_id=parent_corr,
            parent_conversation_id=parent_state.conversation_id,
            parent_num_turns=len(parent_meta.turns),
            parent_agent_depth=parent_state.agent_depth,
            parent_parent_correlation_id=parent_state.parent_correlation_id,
            parent_root_correlation_id=(
                parent_state.root_correlation_id or parent_state.x_correlation_id
            ),
            gated_turn_index=gated_idx,
            parent_branch_mode=parent_state.branch_mode,
            parent_has_forks_on_gated_turn=has_forks,
            parent_cache_bust_marker=cache_bust_marker,
            parent_cache_bust_target=self._cache_bust_target,
            parent_no_request_on_gated_turn=no_request,
            parent_delay_ms_on_gated_turn=delay_ms,
        )
        for prereq_key in self._gated_turn_prereq_keys.get(
            (parent_state.conversation_id, gated_idx), set()
        ):
            state = PrereqState()
            spawning_idx = self._prereq_spawning_turn.get(
                (parent_state.conversation_id, gated_idx, prereq_key)
            )
            if spawning_idx is not None and spawning_idx < parent_state.next_turn_index:
                # The spawning turn fired before t* and will never replay.
                # Children still alive at t* re-register with expected
                # counts during this same seeding pass; a branch with no
                # live children completed entirely pre-t* and must seed as
                # satisfied, or the gate is permanently unsatisfiable and
                # the parent lane silently wedges for the whole phase.
                state.registered = True
            pending.outstanding[prereq_key] = state

        if (
            parent_state.waiting_on_children
            and parent_state.join_target_turn_index == gated_idx
        ):
            pending.is_blocked = True
            self._active_joins[parent_corr] = pending
            self.stats.parents_suspended += 1
        else:
            self._future_joins.setdefault(parent_corr, {})[gated_idx] = pending
        return pending

    async def intercept(self, credit) -> bool:
        """Intercept the credit-return path.

        Spawn any branches declared on the completed turn. Independently,
        check whether the parent's NEXT turn is a gated turn with
        unsatisfied prereqs; return True only in that case. Returning True
        suppresses the strategy's default next-turn dispatch.

        FORK-mode children are routed to the parent's worker via sticky routing
        (``parent_correlation_id`` keying); the worker seeds each child's
        ``UserSession.turn_list`` from the parent's local session.
        SPAWN-mode children start on the parent's worker when its entry is
        live, then stay pinned under their own correlation id.
        """
        if self._cleaning_up:
            return False

        # Warmup is one-shot per trajectory; strategy refuses to advance
        # child continuation turns. Spawning here leaks _descendant_counts
        # (children never reach is_final_turn) and wedges
        # all_credits_returned_event. DAG dispatch runs in PROFILING.
        if credit.phase == CreditPhase.WARMUP and not self._accelerated_warmup_started:
            return False

        # Nested DAGs allow a FORK/SPAWN child at depth > 0 to declare branches
        # on its own turns. Those grandchildren are spawned here on the child's
        # credit return. Agentic-replay descendants that declare no branches
        # simply find ``branch_ids`` empty and fall through to
        # ``_maybe_suspend_parent`` (which returns False for them), so the
        # agentic tree-descendant path is unaffected.

        # Root0 pre-delay: applied before round 0's branches fire, outside the
        # per-parent lock (mirrors the between-round wait in _release_blocked_join,
        # which sleeps before dispatching the gated turn -- not under the lock).
        await self._maybe_apply_root0_think_ms(credit)

        # Graph-admission event: turn 0 of a request-free orchestrator instance.
        if getattr(credit, "no_request", False) and credit.turn_index == 0:
            self.stats.graphs_admitted += 1

        parent_corr = credit.x_correlation_id
        branch_ids = self.get_branch_ids(credit)
        if not branch_ids and getattr(credit, "no_request", False):
            self.stats.graphs_completed_to_end += 1
            self._cs.forget_ordinal(credit.x_correlation_id)

        if self._schedule_stopped.is_set() and (
            not self._issuer.can_dispatch_child_turn()
            or (
                not credit.is_final_turn
                and not self._issuer.can_dispatch_join(credit.agent_depth)
            )
        ):
            self._discard_undispatchable_future_joins(parent_corr)
            self._notify_drain()
            return False

        async with self._parent_locks[parent_corr]:
            if branch_ids:
                await self._spawn_children_and_register_gates(credit, branch_ids)
                if credit.finite_replay:
                    self._mark_overlap_dispatched(
                        credit, self._overlapping_spawn_branch_ids(credit)
                    )

            # Breeze-through: the parent's next turn is a gate whose children
            # already drained before the parent arrived. Rather than let the
            # strategy dispatch the gated turn immediately (dropping the
            # between-round think-time), apply the same wait + dispatch as the
            # blocked path and suppress the strategy's default dispatch.
            breezed = self._take_satisfied_future(credit)
            if breezed is not None:
                await self._release_blocked_join(breezed)
                return True
            return self._maybe_suspend_parent(credit)

    async def _spawn_children_and_register_gates(
        self,
        credit,
        branch_ids: list[str],
        *,
        dispatch_origin_ms: float | None = None,
    ) -> None:
        """Resolve branches, start children, and register future joins.

        Layout mirrors conflux's two-phase dispatch (register gates before
        dispatching) but retains weka's sticky-router and per-child
        rollback semantics for FORK-mode children.
        """
        parent_corr = credit.x_correlation_id
        parent_depth = credit.agent_depth
        parent_meta = self._cs.get_metadata(credit.conversation_id)
        branches_by_id = {b.branch_id: b for b in parent_meta.branches}

        # Index entries for (conversation_id, spawning_turn_idx). List is
        # empty if this turn's branches are all background / ungated. Phase
        # 3 multi-consumer: a branch may appear under multiple gate entries
        # — each (gated_idx, prereq_key) forms its own independent gate.
        prereq_entries = self._prereq_index.get(
            (credit.conversation_id, credit.turn_index), []
        )
        gate_for_branch: dict[str, list[tuple[int, str]]] = {}
        for branch_id, gated_idx, prereq_key in prereq_entries:
            gate_for_branch.setdefault(branch_id, []).append((gated_idx, prereq_key))

        all_children: list = []
        per_child_gates: dict[str, list[tuple[int, str]]] = {}
        per_child_branch_mode: dict[str, ConversationBranchMode] = {}
        dispatch_offset_by_corr: dict[str, float] = {}
        # Track gates we intended to create for a branch even when every
        # start_branch_child fails under that branch. We still must surface
        # a zero-outstanding gate so the parent doesn't hang.
        expected_gates: set[tuple[int, str]] = set()

        for b_id in branch_ids:
            branch = branches_by_id.get(b_id)
            if branch is None:
                continue
            # Phase 2b: branches already fired via dispatch_pre_session_branches
            # are recorded in _pre_dispatched_branches; skip them on the
            # parent's turn-0 return to avoid double-dispatch.
            if (credit.conversation_id, b_id) in self._pre_dispatched_branches:
                continue
            # Overlap dispatch (on_credit_issued) already started this branch
            # for this parent instance; the parent's turn-return spawn path
            # (dispatch_origin_ms is None) must not dispatch it a second time.
            if (
                dispatch_origin_ms is None
                and (
                    credit.effective_root_correlation_id,
                    parent_corr,
                    b_id,
                )
                in self._overlap_dispatched_branches
            ):
                continue
            branch_gates = gate_for_branch.get(branch.branch_id, [])
            # Background branches never gate the parent even if the dataset
            # authored a spawning turn for them (the validator would have
            # rejected this, but defensive).
            if branch.is_background:
                branch_gates = []

            for gate in branch_gates:
                expected_gates.add(gate)

            branch_start_ms = (
                self._branch_start_timestamp_ms(branch)
                if branch.mode == ConversationBranchMode.SPAWN
                else None
            )

            for child_conv_id in branch.child_conversation_ids:
                try:
                    credit_marker = getattr(credit, "cache_bust_marker", None)
                    marker = (
                        credit_marker
                        if isinstance(credit_marker, str)
                        else self._marker_for_root(credit.effective_root_correlation_id)
                    )
                    credit_target = getattr(credit, "cache_bust_target", None)
                    child = self._cs.start_branch_child(
                        parent_correlation_id=parent_corr,
                        child_conversation_id=child_conv_id,
                        agent_depth=parent_depth + 1,
                        root_correlation_id=credit.effective_root_correlation_id,
                        branch_mode=branch.mode,
                        cache_bust_marker=marker,
                        cache_bust_target=(
                            credit_target
                            if isinstance(credit_target, CacheBustTarget)
                            else self._cache_bust_target
                        ),
                    )
                except Exception:
                    logger.exception("start_branch_child failed for %s", child_conv_id)
                    self.stats.children_errored += 1
                    continue

                child_corr = child.x_correlation_id
                self._child_root[child_corr] = credit.effective_root_correlation_id
                self._child_modes[child_corr] = branch.mode
                per_child_branch_mode[child_corr] = branch.mode
                per_child_gates[child_corr] = list(branch_gates)
                if branch.mode == ConversationBranchMode.SPAWN:
                    dispatch_offset_by_corr[child_corr] = (
                        self._child_dispatch_offset_ms(
                            dispatch_origin_ms
                            if dispatch_origin_ms is not None
                            else branch_start_ms,
                            child,
                        )
                    )
                all_children.append(child)

                # Only FORK-mode children sticky-route to the parent's worker.
                self._register_fork_routing(parent_corr, branch.mode, child_corr)
                self.stats.children_spawned += 1

                # Register in _child_to_join (one entry per gate this child
                # contributes to) and bump each gate's expected counter.
                entries: list[ChildJoinEntry] = []
                if branch_gates:
                    for gated_idx, prereq_key in branch_gates:
                        pending = self._ensure_future_join(
                            credit, parent_meta, parent_corr, gated_idx
                        )
                        state = pending.outstanding.setdefault(
                            prereq_key, PrereqState()
                        )
                        state.expected += 1
                        state.registered = True
                        entries.append(
                            ChildJoinEntry(
                                parent_correlation_id=parent_corr,
                                gated_turn_index=gated_idx,
                                prereq_key=prereq_key,
                            )
                        )
                else:
                    # Background / no gate: still track for descendant
                    # accounting so the parent's root-slot release waits.
                    entries.append(
                        ChildJoinEntry(
                            parent_correlation_id=parent_corr,
                            gated_turn_index=None,
                            prereq_key=None,
                        )
                    )
                self._child_to_join[child_corr] = entries

        # Descendant-count accounting: track every successfully-started
        # child. The parent's own terminal-turn return is NOT reserved here
        # because ``_child_to_join`` already keeps ``has_pending_branch_work``
        # True until each child reports done; reserving an extra +1 with no
        # decrement path would leak ``_descendant_counts[parent] == 1``
        # forever (see test_background_spawn_child_outlives_parent).
        if all_children:
            self._descendant_counts.setdefault(parent_corr, 0)
            self._descendant_counts[parent_corr] += len(all_children)
            # Hold the tree's session slot until every one of these descendants
            # drains. The spawning parent in this path is the depth-0 root, so
            # the tree root is its effective_root_correlation_id.
            self._register_tree_descendants(
                credit.effective_root_correlation_id, len(all_children)
            )

        # If any expected gate had zero children actually register, still
        # create a future-join entry with an empty outstanding dict keyed
        # by the prereq so the drain-logic below sees it and fires.
        for gated_idx, prereq_key in expected_gates:
            pending = self._ensure_future_join(
                credit, parent_meta, parent_corr, gated_idx
            )
            state = pending.outstanding.setdefault(prereq_key, PrereqState())
            # The branch was declared even if zero children landed; mark
            # registered so the gate considers this prereq satisfied (0
            # expected, 0 completed, registered=True -> is_done).
            state.registered = True

        if credit.finite_replay:
            for child in all_children:
                self._start_finite_first_turn(child, parent_corr)
            if not all_children:
                await self._finalize_failed_dispatches(
                    parent_corr, next_turn_index=credit.turn_index + 1
                )
            return

        # Terminal refusals roll back per-child bookkeeping. Deferred children
        # retain it so their joins survive phase handoff.
        immediate_children: list = []
        for child in all_children:
            offset_ms = dispatch_offset_by_corr.get(child.x_correlation_id, 0.0)
            if self._accelerated_warmup_started:
                offset_ms = 0.0
            if offset_ms > 0.0:
                self._start_delayed_first_turn(child, offset_ms, parent_corr)
            else:
                immediate_children.append(child)

        results = await asyncio.gather(
            *(self._dispatch_first_turn(child) for child in immediate_children),
            return_exceptions=True,
        )
        for child, result in zip(immediate_children, results, strict=True):
            if isinstance(result, BaseException) or (
                ChildDispatchResult.normalize(result) is ChildDispatchResult.REJECTED
            ):
                self._rollback_failed_first_turn(child, result, parent_corr)
        # The parent's NEXT turn (about to be re-evaluated by
        # _maybe_suspend_parent on return) is the only gate that may need
        # immediate dispatch here; a vacuously-satisfied gate further out is
        # popped silently so the normal continuation dispatches it once.
        await self._finalize_failed_dispatches(
            parent_corr, next_turn_index=credit.turn_index + 1
        )

    def _rollback_failed_first_turn(self, child, result, parent_corr: str) -> None:
        """Undo per-child bookkeeping for a turn-0 dispatch that didn't land.

        Shared by the immediate gather path and the delayed-dispatch tasks.
        """
        child_corr = child.x_correlation_id
        child_mode = self._child_modes.pop(child_corr, None)
        entries = self._child_to_join.pop(child_corr, [])
        for entry in entries:
            if entry.prereq_key is None:
                continue
            pending = self._get_join(
                parent_corr,
                entry.gated_turn_index,  # type: ignore[arg-type]
            )
            if pending is None:
                continue
            state = pending.outstanding.get(entry.prereq_key)
            if state is not None and state.expected > 0:
                # Rollback decrements ``expected`` without touching
                # ``completed``. The child never landed so it cannot
                # have reported, and discard-on-completed would be a
                # no-op. Clamp at >= len(completed) so an already-
                # delivered completion (unlikely but possible under
                # aggressive reordering) doesn't revert is_done.
                state.expected = max(len(state.completed), state.expected - 1)
        if (
            child_mode == ConversationBranchMode.FORK
            and self._sticky_router is not None
        ):
            self._sticky_router.release_child_routing(parent_corr)
        if parent_corr in self._descendant_counts:
            self._descendant_counts[parent_corr] -= 1
        # The child was counted into its tree at spawn time (register_descendants
        # over len(all_children)); a turn-0 dispatch that never landed must
        # decrement it too, or the tree's slot would never drain.
        self._tree_descendant_done(child_corr)
        # Classification of terminal dispatch results:
        #   * BaseException -> genuine error (mirror commit 05d02720b
        #     which fixed the analogous bug in
        #     ``dispatch_pre_session_branches``).
        #   * REJECTED (including legacy False/None) -> stop-condition
        #     refusal; not an error.
        # Both call sites gate on `isinstance(result, BaseException) or
        # ChildDispatchResult.normalize(result) is ChildDispatchResult.REJECTED`
        # before calling this method, so `result` is always one of the two.
        if isinstance(result, BaseException):
            logger.error(
                "dispatch_first_turn failed for child %s",
                child_corr,
                exc_info=result,
            )
            self.stats.children_errored += 1
        else:
            self.stats.children_truncated += 1
        self.stats.children_spawned -= 1

    async def _finalize_failed_dispatches(
        self, parent_corr: str, next_turn_index: int | None = None
    ) -> None:
        """Drain end-game after one or more turn-0 dispatch rollbacks.

        Pops vestigial (vacuously-satisfied) gates, dispatches a drained gate's
        join turn ONLY when the parent genuinely stays suspended (so it cannot
        advance via its normal continuation), releases a fully-drained parent,
        and notifies the drain observer (no credit return follows a rollback to
        do it). A popped immediate-next gate is left to the normal continuation
        to avoid double-dispatch. Runs after the immediate gather settles and
        after each delayed dispatch settles; a no-op when nothing rolled back.

        ``next_turn_index`` is the parent's immediate next turn (``turn_index +
        1`` of the credit currently being intercepted), or None when invoked
        from a delayed-dispatch task that carries no fresh credit.
        """
        # If no children at all landed (all failed), pop gates that are now
        # zero-outstanding so the parent is not left suspended on a join
        # that can never fire via the child-leaf decrement path.
        gates_for_parent = self._future_joins.get(parent_corr, {})
        popped_satisfied: list[PendingBranchJoin] = []
        for gated_idx, pending in list(gates_for_parent.items()):
            # A gate may be vestigial (created this call and immediately
            # satisfied) if every child under every prereq rolled back.
            if pending.is_satisfied:
                self._pop_future_join(parent_corr, gated_idx)
                popped_satisfied.append(pending)

        # Decide, per drained gate, whether to dispatch its join turn here or to
        # pop it silently. The parent advances a popped gate's turn via its own
        # normal continuation (handle_credit_return -> _dispatch_next_turn)
        # whenever it is NOT suspended. ``_maybe_suspend_parent`` (which runs
        # right after this, in ``intercept``) suspends ONLY when an UNSATISFIED
        # gate survives at ``next_turn_index``. A gate we just popped is
        # satisfied, so it never causes suspension -- a popped immediate-next
        # gate is therefore ALWAYS dispatched by the normal continuation, and
        # dispatching it here too double-dispatches the same turn_index (the
        # agentx _finalize_failed_dispatches double-dispatch fix; the prior port
        # ``gated_turn_index == next_turn_index`` arm was exactly that bug).
        parent_will_suspend = any(
            g.gated_turn_index == next_turn_index and not g.is_satisfied
            for g in self._future_joins.get(parent_corr, {}).values()
        )
        active = self._active_joins.get(parent_corr)
        if (
            active is not None
            and active.gated_turn_index == next_turn_index
            and not active.can_release
        ):
            parent_will_suspend = True

        drained_gates: list[PendingBranchJoin] = []
        for pending in popped_satisfied:
            # Dispatch the join turn here ONLY when the parent genuinely stays
            # suspended (normal continuation suppressed): the gate already
            # blocked the parent from a prior intercept (is_blocked), or an
            # UNSATISFIED gate survives at next_turn_index (parent_will_suspend).
            # A popped immediate-next gate does NOT keep the parent suspended, so
            # it must be left to the normal continuation -- dispatching it here
            # would double-dispatch.
            if pending.is_blocked or parent_will_suspend:
                drained_gates.append(pending)
        # A gate already promoted into _active_joins (the parent suspended on
        # it in a prior intercept) is never in _future_joins, so the scan above
        # cannot see it. A rollback that empties such a gate (a delayed SPAWN
        # child refused after the parent suspended) leaves the satisfied active
        # gate with no child-leaf decrement to fire it -> the suspended parent
        # deadlocks until drain-timeout. Pop and dispatch it here on the same
        # machinery so the parent resumes.
        if active is not None and active.can_release:
            self._active_joins.pop(parent_corr, None)
            drained_gates.append(active)
        # If no successful children AND no gated turns, release the
        # reserved parent state so the parent can drain.
        #
        # Sticky-router note: per-child rollback already calls
        # ``release_child_routing`` once per FORK child that registered.
        # When every child fails *before* ``register_child_routing``
        # (``start_branch_child`` raises), the parent's sticky entry was
        # retained by ``has_forks`` with ``ref_count`` already at 0 and
        # nothing left to release it — force-evict that orphan here.
        # Safe no-op when children hold refs or parent final was not seen
        # (does not race / double-decrement registered children).
        if self._sticky_router is not None:
            self._sticky_router.evict_unclaimed_sticky(parent_corr)
        if not any_child_tracked_for_parent(self._child_to_join, parent_corr):
            self._release_parent_slot_if_drained(parent_corr)
        # Dispatch each drained gate's gated turn immediately. The gate was
        # satisfied with zero outstanding children (every child rolled back),
        # so no child-leaf decrement will ever fire it; without this the
        # parent's gated turn is orphaned -> a hang for FORK/SPAWN-with-gate
        # when children fail to spawn. ``intercept`` already returned False
        # for this credit (the gate did not survive ``_maybe_suspend_parent``
        # observing it), so dispatching the join here is the only path that
        # advances the parent.
        for pending in drained_gates:
            await self._release_blocked_join(pending)
        self._notify_drain()  # all-children-rolled-back path: no credit return follows

    def _branch_start_timestamp_ms(self, branch) -> float | None:
        """Branch spawn time in ms; falls back to min child turn-0 timestamp.

        Mirrors ``trajectory_source._branch_runtimes`` so snapshot seeding
        and live replay agree on when a branch enters the timeline. Returns
        None when the branch and its children have no recorded timestamps.
        """
        start = _as_timestamp_ms(getattr(branch, "start_timestamp_ms", None))
        if start is not None:
            return start
        child_starts: list[float] = []
        for child_id in branch.child_conversation_ids:
            try:
                meta = self._cs.get_metadata(child_id)
            except Exception:  # noqa: S112 - missing metadata = no timing evidence
                continue
            ts = _turn0_timestamp_ms(meta)
            if ts is not None:
                child_starts.append(ts)
        if child_starts:
            return min(child_starts)
        return None

    @staticmethod
    def _child_dispatch_offset_ms(branch_start_ms: float | None, child) -> float:
        """Wait for both the authored delay and the recorded spawn offset.

        A virtual orchestrator turn applies its own think time on credit return.
        """
        turns = getattr(getattr(child, "metadata", None), "turns", None)
        if not isinstance(turns, list | tuple) or not turns:
            return 0.0
        first_turn = turns[0]
        delay_ms = (
            0.0
            if getattr(first_turn, "no_request", False)
            else _as_timestamp_ms(getattr(first_turn, "delay_ms", None)) or 0.0
        )
        child_ts = _as_timestamp_ms(getattr(first_turn, "timestamp_ms", None))
        if branch_start_ms is None or child_ts is None:
            return delay_ms
        return max(delay_ms, child_ts - branch_start_ms)

    def _start_delayed_first_turn(
        self, child, offset_ms: float, parent_corr: str
    ) -> None:
        """Schedule a SPAWN child's turn-0 dispatch after the computed wait.

        Join gates, descendant counts, and ``_child_to_join`` were registered
        at spawn time, so a gated parent keeps waiting while the timer is
        pending and ``has_pending_branch_work()`` stays True. Production uses
        the shared replay scheduler, making this authored offset subject to the
        same uniform system-idle advancement as turn and join timers. Isolated
        callers without a scheduler retain the legacy task/sleep fallback.
        """
        self._pending_delayed_children[child.x_correlation_id] = (child, parent_corr)
        if self._scheduler is not None:
            timer = self._dispatch_first_turn_after_offset(child, 0.0, parent_corr)
            self._child_dispatch_timers[child.x_correlation_id] = timer
            self._scheduler.schedule_later(
                offset_ms / 1000.0,
                timer,
                group_id=child.effective_root_correlation_id,
            )
            self.stats.children_delayed += 1
            return
        child_corr = child.x_correlation_id
        task = asyncio.create_task(
            self._dispatch_first_turn_after_offset(child, offset_ms, parent_corr)
        )
        self._delayed_dispatch_tasks[child_corr] = task
        task.add_done_callback(
            lambda done: self._forget_delayed_dispatch_task(child_corr, done)
        )
        self.stats.children_delayed += 1

    def _start_finite_first_turn(self, child, parent_corr: str) -> None:
        task = asyncio.create_task(self._dispatch_finite_first_turn(child, parent_corr))
        self._finite_dispatch_tasks.add(task)
        task.add_done_callback(self._finite_dispatch_tasks.discard)

    async def _dispatch_finite_first_turn(self, child, parent_corr: str) -> None:
        async def rollback() -> None:
            async with self._parent_locks[parent_corr]:
                self._rollback_failed_first_turn(child, False, parent_corr)
                await self._finalize_failed_dispatches(parent_corr)

        try:
            async with self._parent_locks[parent_corr]:
                await self._issuer.dispatch_first_turn(child, on_refused=rollback)
        except Exception as exc:
            self._issuer.replay_gate.fail_finite(exc)
            async with self._parent_locks[parent_corr]:
                self._rollback_failed_first_turn(child, exc, parent_corr)
                await self._finalize_failed_dispatches(parent_corr)

    def _forget_delayed_dispatch_task(
        self, child_corr: str, task: asyncio.Task
    ) -> None:
        if self._delayed_dispatch_tasks.get(child_corr) is task:
            del self._delayed_dispatch_tasks[child_corr]

    async def _sleep_offset_ms(self, offset_ms: float) -> None:
        """Sleep out a dispatch offset. Separate method so tests can gate it."""
        await asyncio.sleep(offset_ms / 1000.0)

    async def _dispatch_first_turn_after_offset(
        self, child, offset_ms: float, parent_corr: str
    ) -> None:
        """Delayed-dispatch task body: sleep, then dispatch + settle.

        A post-sleep terminal refusal rolls back exactly like an immediate
        refusal. Dispatch and settlement run under the parent lock, matching
        the intercept path's locking.
        """
        await self._sleep_offset_ms(offset_ms)
        if (
            self._cleaning_up
            or child.x_correlation_id not in self._pending_delayed_children
        ):
            return
        async with self._parent_locks[parent_corr]:
            if self._pending_delayed_children.pop(child.x_correlation_id, None) is None:
                return
            self._child_dispatch_timers.pop(child.x_correlation_id, None)
            try:
                result = await self._dispatch_first_turn(child)
            except Exception as exc:
                result = exc
            if isinstance(result, BaseException) or (
                ChildDispatchResult.normalize(result) is ChildDispatchResult.REJECTED
            ):
                self._rollback_failed_first_turn(child, result, parent_corr)
                await self._finalize_failed_dispatches(parent_corr)

    def _ensure_future_join(
        self,
        credit,
        parent_meta,
        parent_corr: str,
        gated_idx: int,
    ) -> PendingBranchJoin:
        """Return (creating if needed) the future join for this gated turn."""
        gates_for_parent = self._future_joins.setdefault(parent_corr, {})
        pending = gates_for_parent.get(gated_idx)
        if pending is None:
            has_forks = False
            no_request = False
            delay_ms = 0.0
            if 0 <= gated_idx < len(parent_meta.turns):
                gated_turn = parent_meta.turns[gated_idx]
                has_forks = bool(getattr(gated_turn, "has_forks", False))
                no_request = bool(getattr(gated_turn, "no_request", False))
                delay_ms = float(getattr(gated_turn, "delay_ms", 0.0) or 0.0)
            pending = PendingBranchJoin(
                parent_x_correlation_id=parent_corr,
                parent_conversation_id=credit.conversation_id,
                parent_num_turns=len(parent_meta.turns),
                parent_agent_depth=credit.agent_depth,
                parent_parent_correlation_id=credit.parent_correlation_id,
                parent_root_correlation_id=credit.effective_root_correlation_id,
                gated_turn_index=gated_idx,
                parent_branch_mode=getattr(
                    credit, "branch_mode", ConversationBranchMode.FORK
                ),
                parent_has_forks_on_gated_turn=has_forks,
                # Capture parent's cache-bust state from the suspending
                # credit so the join turn (k+1) inherits the same marker
                # as turns 0..k. The credit always has these fields
                # populated (defaults to None / CacheBustTarget.NONE when
                # the feature is disabled).
                parent_cache_bust_marker=getattr(credit, "cache_bust_marker", None),
                parent_cache_bust_target=getattr(
                    credit, "cache_bust_target", CacheBustTarget.NONE
                ),
                parent_no_request_on_gated_turn=no_request,
                parent_delay_ms_on_gated_turn=delay_ms,
            )
            # Phase 3 fan-in seed: pre-populate every prereq_key declared
            # by the gated turn with an unregistered PrereqState so the
            # gate cannot be is_satisfied until every contributing branch
            # has actually fired (registered=True) and reported all its
            # children.
            expected_keys = self._gated_turn_prereq_keys.get(
                (credit.conversation_id, gated_idx), set()
            )
            for prereq_key in expected_keys:
                pending.outstanding[prereq_key] = PrereqState()
            gates_for_parent[gated_idx] = pending
        return pending

    def _get_join(
        self, parent_corr: str, gated_idx: int | None
    ) -> PendingBranchJoin | None:
        """Look up the active or future join for a parent at a given gated turn."""
        if gated_idx is None:
            return None
        active = self._active_joins.get(parent_corr)
        if active is not None and active.gated_turn_index == gated_idx:
            return active
        return self._future_joins.get(parent_corr, {}).get(gated_idx)

    def _pop_future_join(
        self, parent_corr: str, gated_idx: int
    ) -> PendingBranchJoin | None:
        gates = self._future_joins.get(parent_corr)
        if gates is None:
            return None
        pending = gates.pop(gated_idx, None)
        if not gates:
            self._future_joins.pop(parent_corr, None)
        return pending

    def _iter_pending_joins(self) -> list[tuple[str, PendingBranchJoin]]:
        """Flatten active + future joins for cleanup/diagnostics."""
        out: list[tuple[str, PendingBranchJoin]] = list(self._active_joins.items())
        for parent_corr, gates in self._future_joins.items():
            for pending in gates.values():
                out.append((parent_corr, pending))
        return out

    def _take_satisfied_future(self, credit) -> PendingBranchJoin | None:
        """Pop and return the parent's next-turn gate iff it is a request-free
        SPINE gate that children already satisfied before the parent arrived.

        Only spine gates carry between-round think-time, so only they need this
        path: routing the pending through ``_release_blocked_join`` honors the
        think-time even when the parent never had to block. A normal DAG gate has
        no think-time -- it is left for ``_maybe_suspend_parent`` to breeze
        through the strategy path unchanged (preserving normal-DAG dispatch
        timing). Returns None when the next turn is not a satisfied spine gate.
        """
        parent_corr = credit.x_correlation_id
        next_idx = credit.turn_index + 1
        future = self._future_joins.get(parent_corr, {}).get(next_idx)
        if future is None or not future.is_satisfied:
            return None
        if not future.parent_no_request_on_gated_turn:
            return None
        self._pop_future_join(parent_corr, next_idx)
        return future

    def _maybe_suspend_parent(self, credit) -> bool:
        """Suspend the parent iff its NEXT turn is a gated turn.

        Returns True when the parent should NOT dispatch its next turn
        (strategy dispatch is suppressed). Children finishing before the
        parent arrives pop a "satisfied" future gate and return False.
        """
        parent_corr = credit.x_correlation_id
        next_idx = credit.turn_index + 1

        # Already blocked at this gate — treat as "still suspended".
        active = self._active_joins.get(parent_corr)
        if (
            active is not None
            and active.gated_turn_index == next_idx
            and not active.can_release
        ):
            return True

        future = self._future_joins.get(parent_corr, {}).get(next_idx)
        if future is None:
            return False
        if future.is_satisfied:
            # Children already completed — no need to block.
            self._pop_future_join(parent_corr, next_idx)
            return False
        # Promote to active.
        future.is_blocked = True
        self._active_joins[parent_corr] = future
        # Remove from future layer; active and future for the same gate
        # would otherwise double-count in cleanup diagnostics.
        self._pop_future_join(parent_corr, next_idx)
        self.stats.parents_suspended += 1
        self._arm_join_replay_deadline(
            future,
            self._gated_turn_delay_ms(credit.conversation_id, next_idx),
        )
        return True

    def _gated_turn_delay_ms(self, conversation_id: str, gated_idx: int) -> float:
        """Return the gated turn's end-to-start delay from dataset metadata."""
        try:
            metadata = self._cs.get_metadata(conversation_id)
        except (AttributeError, KeyError):
            return 0.0
        if gated_idx <= 0 or gated_idx >= len(metadata.turns):
            return 0.0

        gated = metadata.turns[gated_idx]
        delay_ms = _as_timestamp_ms(getattr(gated, "delay_ms", None))
        if delay_ms is not None:
            return max(0.0, delay_ms)

        previous = metadata.turns[gated_idx - 1]
        previous_ts_ms = _as_timestamp_ms(getattr(previous, "timestamp_ms", None))
        gated_ts_ms = _as_timestamp_ms(getattr(gated, "timestamp_ms", None))
        if previous_ts_ms is None or gated_ts_ms is None:
            return 0.0
        previous_api_ms = _as_timestamp_ms(getattr(previous, "api_time_ms", None))
        return max(0.0, gated_ts_ms - previous_ts_ms - (previous_api_ms or 0.0))

    def _arm_join_replay_deadline(
        self, pending: PendingBranchJoin, delay_ms: float
    ) -> None:
        """Arm the independent replay-time side of a blocked parent join."""
        if pending.replay_deadline_armed:
            return
        # Accelerated warmup deliberately removes recorded replay delays for
        # every request while retaining dependency ordering. A join has the
        # same two independent readiness conditions as profiling -- replay
        # time and child completion -- but its replay-time condition is
        # immediately ready in zero-idle warmup. Child completion is still
        # mandatory, so this cannot release a parent ahead of its subagents.
        if self._accelerated_warmup_started:
            delay_ms = 0.0

        # Under fixed schedule the deadline is an instant on the recorded
        # timeline, not a stopwatch started here. ``delay_ms`` is an
        # end-to-start delta, so arming relative to now inherits however late
        # the previous turn's response landed, and the error tracks server
        # latency -- the replay stretches the very trace it exists to
        # reproduce. The lower-bound wait in ``_await_recorded_join_target``
        # cannot pull that back; it only ever delays further. Child completion
        # remains the other prerequisite, so this still cannot release a parent
        # ahead of its subagents.
        target = self._recorded_join_target_perf_sec(pending)
        on_recorded_timeline = (
            target is not None and not self._accelerated_warmup_started
        )
        delay_sec = (
            max(0.0, target - time.perf_counter())
            if on_recorded_timeline
            else delay_ms / 1000.0
        )

        if delay_sec <= 0.0 or self._scheduler is None:
            pending.replay_deadline_elapsed = True
            return
        pending.replay_deadline_armed = True
        pending.replay_deadline_elapsed = False
        deadline = self._on_join_replay_deadline(
            pending.parent_x_correlation_id,
            pending.gated_turn_index,
        )
        group_id = pending.parent_root_correlation_id or pending.parent_x_correlation_id
        # The recorded instant is handed over as-is: re-deriving a relative
        # delay here would resample ``perf_counter`` a second time and give
        # back the drift the absolute target exists to remove.
        if on_recorded_timeline:
            self._scheduler.schedule_at_perf_sec(target, deadline, group_id=group_id)
        else:
            self._scheduler.schedule_later(delay_sec, deadline, group_id=group_id)

    async def _on_join_replay_deadline(
        self, parent_corr: str, gated_idx: int | None
    ) -> None:
        """Release a blocked parent if its children finished before its timer."""
        if self._cleaning_up or gated_idx is None:
            return
        pending = self._active_joins.get(parent_corr)
        if pending is None or pending.gated_turn_index != gated_idx:
            return
        pending.replay_deadline_elapsed = True
        if not pending.is_satisfied:
            return
        self._active_joins.pop(parent_corr, None)
        self._release_parent_slot_if_drained(parent_corr)
        await self._release_blocked_join(pending)
        self._notify_drain()

    def pending_child_dispatches(self) -> set[Coroutine]:
        """Return timers that can still send children after root sampling ends."""
        return set(self._child_dispatch_timers.values())

    def park_child_turn(
        self, child_x_correlation_id: str, timer: Coroutine | None = None
    ) -> None:
        """Record that a child's next turn is waiting on a scheduler timer.

        ``PhaseRunner`` cancels the shared scheduler when the phase stops
        sending, which closes such a timer without running it. The child then
        never returns another credit or reaches ``on_child_stopped``, and its
        bookkeeping keeps ``has_pending_branch_work()`` True until the grace
        period expires. ``expire_replay_deadlines`` stops parked children
        when the sending cutoff applies to them.
        """
        self._parked_child_turns.add(child_x_correlation_id)
        if timer is not None:
            self._child_dispatch_timers[child_x_correlation_id] = timer

    def try_claim_parked_child_turn(self, child_x_correlation_id: str) -> bool:
        """Claim a parked child turn as its timer fires.

        Returns False when the child was already stopped at the sending
        cutoff, in which case the turn must not be dispatched.
        """
        if child_x_correlation_id not in self._parked_child_turns:
            return False
        self._parked_child_turns.discard(child_x_correlation_id)
        self._child_dispatch_timers.pop(child_x_correlation_id, None)
        return True

    async def _abandon_cancelled_child_dispatches(self) -> None:
        """Release children whose next dispatch was cancelled with the scheduler.

        Called once the phase stops sending. ``PhaseRunner`` cancels the
        shared scheduler at that boundary, which closes each pending timer
        without running it, so neither the rollback inside
        ``_dispatch_first_turn_after_offset`` nor a strategy's refusal path
        executes, and the child's bookkeeping would keep
        ``has_pending_branch_work()`` True until the grace period expires.
        Delayed turn-0 children get the rollback a post-cutoff dispatch
        refusal would have produced; children parked between turns are
        stopped as if their continuation had been refused.
        """
        parked = list(self._parked_child_turns)
        self._parked_child_turns.clear()
        self._child_dispatch_timers.clear()
        for child_corr in parked:
            await self.on_child_stopped(child_corr)
        if not self._pending_delayed_children:
            return
        by_parent: dict[str, list[Any]] = defaultdict(list)
        for child_corr, (child, parent_corr) in self._pending_delayed_children.items():
            by_parent[parent_corr].append(child)
            task = self._delayed_dispatch_tasks.pop(child_corr, None)
            if task is not None:
                task.cancel()
        self._pending_delayed_children.clear()
        for parent_corr, children in by_parent.items():
            async with self._parent_locks[parent_corr]:
                for child in children:
                    self._rollback_failed_first_turn(
                        child, ChildDispatchResult.REJECTED, parent_corr
                    )
                await self._finalize_failed_dispatches(parent_corr)

    async def expire_replay_deadlines(
        self, *, preserve_child_dispatches: bool = False
    ) -> None:
        """Drain active joins after phase scheduling has stopped.

        ``PhaseRunner`` cancels the shared scheduler when the phase stops
        sending. Any join timer still pending at that boundary can no longer
        become a legal replay dispatch, so mark its timing condition complete
        and let the issuer's normal stop condition suppress it once its child
        condition is also complete. This preserves the two-condition join
        state machine without leaving cancelled timers as phantom DAG work.
        When the child stop gate closes, cancelled child dispatches are rolled
        back first so the joins they gated can drain. A root session quota
        preserves child dispatch timers and their join dependencies.
        Think-time sleepers are
        woken before any join is released here; each returns at once if its
        gated turn would now be refused and otherwise keeps its think-time.
        """
        self._schedule_stopped.set()
        self._wake_think_time_sleepers()
        if not preserve_child_dispatches:
            await self._abandon_cancelled_child_dispatches()
        releasable: list[PendingBranchJoin] = []
        for parent_corr, pending in list(self._active_joins.items()):
            pending.replay_deadline_elapsed = True
            if pending.can_release:
                self._active_joins.pop(parent_corr, None)
                self._release_parent_slot_if_drained(parent_corr)
                releasable.append(pending)
        for pending in releasable:
            await self._release_blocked_join(pending)
        for parent_corr in list(self._future_joins):
            self._discard_undispatchable_future_joins(parent_corr)
        self._notify_drain()

    def _discard_undispatchable_future_joins(self, parent_corr: str) -> None:
        for gated_idx, pending in list(self._future_joins.get(parent_corr, {}).items()):
            if pending.total_outstanding == 0 and not self._issuer.can_dispatch_join(
                pending.parent_agent_depth
            ):
                self._pop_future_join(parent_corr, gated_idx)
        self._release_parent_slot_if_drained(parent_corr)

    async def _satisfy_prerequisite(
        self,
        parent_corr: str,
        gated_idx: int | None,
        prereq_key: str | None,
        child_corr: str,
    ) -> PendingBranchJoin | None:
        """Mark one child as complete against a pending join's prereq.

        Returns the pending join iff it is fully satisfied AND the parent
        is already blocked on it (caller dispatches). If the gate becomes
        satisfied before the parent arrives, the future entry is popped
        and None is returned.
        """
        if gated_idx is None or prereq_key is None:
            return None
        pending = self._get_join(parent_corr, gated_idx)
        if pending is None:
            logger.warning(
                "satisfy_prerequisite: no join found for parent=%s gated_idx=%s",
                parent_corr,
                gated_idx,
            )
            return None
        outstanding = pending.outstanding.get(prereq_key)
        if outstanding is None:
            logger.warning(
                "satisfy_prerequisite: prereq_key=%s not registered on join for parent=%s",
                prereq_key,
                parent_corr,
            )
            return None
        # Idempotent double-delivery protection: re-delivery of the same
        # child_corr against the same prereq is a no-op.
        if child_corr in outstanding.completed:
            return None
        outstanding.completed.add(child_corr)
        if pending.is_blocked and pending.can_release:
            return self._active_joins.pop(parent_corr, None)
        if pending.is_blocked:
            return None
        if pending.total_outstanding == 0 and not self._issuer.can_dispatch_join(
            pending.parent_agent_depth
        ):
            self._pop_future_join(parent_corr, gated_idx)
            return None
        if not pending.is_satisfied:
            return None
        # Satisfied before the parent arrived. A request-free SPINE gate carries
        # between-round think-time, so leave it in place (marked satisfied) for
        # ``_take_satisfied_future`` to pick up and apply the wait before
        # dispatching. A normal DAG gate has no think-time, so pop it now and let
        # the parent breeze through the strategy path unchanged.
        if not pending.parent_no_request_on_gated_turn:
            self._pop_future_join(parent_corr, gated_idx)
        return None

    def _resolve_think_ms(self, pending: PendingBranchJoin) -> float:
        """Resolve this round's think-time (milliseconds) before the gated turn.

        The base value is the gated turn's stamped ``delay_ms`` (the median). If
        the orchestrator conversation declared a sampled distribution, draw a
        lognormal value around that median with an independent, reproducible
        stream seeded per (conversation instance, round) -- so no value is shared
        across instances or rounds and runs are stable under ``--random-seed``.
        The draw plugs into a mean-pinned lognormal/weibull sampler (e.g. PR
        #1188's ``common/distributions.py``) without changing this seam.
        """
        # Per-round think-time applies ONLY to request-free orchestrator spine
        # gates. A normal DAG join turn may carry an authored ``delay_ms`` (trace
        # timing); agentx fires such joins immediately (``dispatch_join_turn``
        # applies no delay), so we must NOT turn that delay into a pre-join sleep
        # here. Spine gates are ``no_request``; normal DAG gates are not.
        if not pending.parent_no_request_on_gated_turn:
            return 0.0
        return self._sample_think_ms(
            pending.parent_conversation_id,
            pending.parent_x_correlation_id,
            pending.gated_turn_index,
            pending.parent_delay_ms_on_gated_turn,
        )

    def _sample_think_ms(
        self,
        conversation_id: str,
        x_correlation_id: str,
        round_index: int,
        median_ms: float,
    ) -> float:
        """Resolve one round's think-time (ms) around ``median_ms``.

        Fixed when the conversation declared no distribution; otherwise a
        lognormal draw seeded on a STABLE per-(instance, round) key so runs
        reproduce under ``--random-seed``. The orchestrator root's deterministic
        sampling ordinal replaces its random-UUID ``x_correlation_id`` (which
        varies per run); fall back to the id only if the ordinal is unavailable.
        """
        spec = self._think_time_by_conv.get(conversation_id)
        if spec is None or median_ms <= 0.0:
            return median_ms
        ordinal = self._cs.sample_ordinal(x_correlation_id)
        instance_key = str(ordinal) if ordinal is not None else x_correlation_id
        stream = _rng.derive(f"dag_think:{instance_key}:{round_index}")
        # Lognormal with median == median_ms: median * exp(N(0, sigma)). Cap the
        # exponent below math.exp's overflow threshold (~709) so no draw can raise
        # OverflowError even if inputs are pathological.
        draw = median_ms * math.exp(min(stream.normal(0.0, spec.sigma), 700.0))
        # Even with the exponent capped, ``median * exp(700)`` can overflow to
        # inf for a large median (Cristian's spec uses 31 s medians). Reject a
        # non-finite draw so it never reaches asyncio.sleep -- fall back to the
        # (load-clamped, finite) median.
        if not math.isfinite(draw):
            draw = median_ms
        if spec.min_ms is not None:
            draw = max(draw, spec.min_ms)
        if spec.max_ms is not None:
            draw = min(draw, spec.max_ms)
        return draw

    async def _maybe_apply_root0_think_ms(self, credit) -> None:
        """Apply the orchestrator root's turn-0 think-time before round 0 fires.

        Between-round waits ride the gated join (``_release_blocked_join``), but
        round 0 has no join -- so root0's authored delay (the pre-delay before
        the graph's first branches) would otherwise be dropped. Applied here on
        the turn-0 return, before its branches spawn, mirroring the later rounds.
        Only orchestrator spine turn-0 credits qualify (``no_request`` +
        ``turn_index == 0``); normal roots are paced by the strategy.
        """
        if credit.turn_index != 0 or not getattr(credit, "no_request", False):
            return
        meta = self._cs.get_metadata(credit.conversation_id)
        if not meta.turns:
            return
        median_ms = float(meta.turns[0].delay_ms or 0.0)
        if median_ms <= 0.0:
            return
        think_ms = self._sample_think_ms(
            credit.conversation_id, credit.x_correlation_id, 0, median_ms
        )
        if think_ms > 0.0 and math.isfinite(think_ms):
            # Round 0's branches are child dispatches, so they share the child gate.
            await self._sleep_think_ms(
                think_ms / 1000.0, self._issuer.can_dispatch_child_turn
            )

    def _wake_think_time_sleepers(self) -> None:
        """Wake every in-flight think-time sleep so it re-checks its turn.

        Replaces the event so a sleeper that keeps waiting can be woken again.
        """
        wake, self._think_time_wake = self._think_time_wake, asyncio.Event()
        wake.set()

    async def _sleep_think_ms(
        self, seconds: float, still_sendable: Callable[[], bool]
    ) -> None:
        """Sleep for ``seconds`` unless the turn it precedes would be refused.

        Returns at once when ``still_sendable()`` is False (before sleeping, or
        when woken by the sending cutoff) or ``cleanup()`` has run, so a
        duration / request-count / cancel cutoff does not wait out a refused
        turn's (possibly large, sampled) think-time. A turn that is still
        sendable when woken -- a nested spine's join after --num-conversations
        stops root sending -- keeps the rest of its think-time.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + seconds
        while not self._cleaning_up and still_sendable():
            try:
                await asyncio.wait_for(
                    self._think_time_wake.wait(), timeout=deadline - loop.time()
                )
            except TimeoutError:
                return

    def set_schedule_target_resolver(
        self, resolver: Callable[[float], float] | None
    ) -> None:
        """Teach the orchestrator when a gated turn is *scheduled* to fire.

        Only fixed schedule supplies one. Every other timing mode leaves it
        None and joins stay purely reactive, which is their documented
        behaviour.
        """
        self._schedule_target_perf_sec = resolver

    async def _await_recorded_join_target(self, pending: PendingBranchJoin) -> None:
        """Hold a fixed-schedule join until its recorded timestamp as well.

        A gated parent has two independent constraints: its children must
        finish, and -- under fixed schedule -- its own recorded timestamp must
        arrive. Releasing on the children alone makes the turn fire early, so
        every turn after a subagent lands sooner than it was recorded and the
        replay silently compresses the trace it exists to reproduce.

        Waits for whichever is later. A target already in the past (children
        overran their recorded window) dispatches immediately: the recorded
        time cannot be honoured any more, and delaying further would only
        compound the drift.
        """
        target = self._recorded_join_target_perf_sec(pending)
        if target is None or self._schedule_stopped.is_set():
            return

        remaining = target - time.perf_counter()
        if remaining > 0:
            await self._interruptible_sleep(
                remaining,
                lambda: self._issuer.can_dispatch_join(pending.parent_agent_depth),
            )

    def _recorded_join_target_perf_sec(
        self, pending: PendingBranchJoin
    ) -> float | None:
        """When the gated turn was recorded to fire, as a perf-counter instant.

        ``None`` outside fixed schedule, or when the turn carries no recorded
        timestamp -- those joins stay purely reactive, which is their
        documented behaviour.
        """
        resolver = self._schedule_target_perf_sec
        if resolver is None or pending.gated_turn_index is None:
            return None
        try:
            meta = self._cs.get_metadata(pending.parent_conversation_id)
        except (AttributeError, KeyError):
            return None
        turns = getattr(meta, "turns", None) or []
        if pending.gated_turn_index >= len(turns):
            return None
        timestamp_ms = getattr(turns[pending.gated_turn_index], "timestamp_ms", None)
        if timestamp_ms is None:
            return None
        return resolver(timestamp_ms)

    async def _interruptible_sleep(
        self, seconds: float, still_sendable: Callable[[], bool]
    ) -> None:
        """Hold for ``seconds``, or until the run stops wanting the hold.

        Returns early once the phase stops scheduling, cleanup fires, or the
        held turn would now be refused. Past any of those boundaries the
        issuer refuses the turn anyway, so continuing to wait cannot produce a
        legal replay -- it only keeps the run alive, and the stalled span is
        the window throughput gets divided by. A parent recorded at t=20s
        under ``--benchmark-duration 4`` would otherwise hold to t=20s and
        report its requests over that window.

        Unlike ``_sleep_think_ms``, a sleeper here does *not* keep waiting
        just because its turn is still sendable: the instant it holds for is a
        point on the recorded timeline, which stops meaning anything once the
        phase stops replaying it. Both cutoff setters pulse
        ``_think_time_wake``, which is what wakes this loop to re-check.
        """
        loop = asyncio.get_running_loop()
        deadline = loop.time() + seconds
        while (
            not self._cleaning_up
            and not self._schedule_stopped.is_set()
            and still_sendable()
        ):
            try:
                await asyncio.wait_for(
                    self._think_time_wake.wait(), timeout=deadline - loop.time()
                )
            except TimeoutError:
                return

    async def _release_blocked_join(self, pending: PendingBranchJoin) -> None:
        """Dispatch the parent's gated turn and update stats."""
        assert pending.gated_turn_index is not None, (
            "_release_blocked_join called without a gated_turn_index"
        )
        # Per-round think-time: wait after this round's branches have all drained
        # and before the gated turn fires (which releases the next round).
        think_ms = self._resolve_think_ms(pending)
        if think_ms > 0.0 and math.isfinite(think_ms):
            await self._sleep_think_ms(
                think_ms / 1000.0,
                lambda: self._issuer.can_dispatch_join(pending.parent_agent_depth),
            )
        await self._await_recorded_join_target(pending)
        result = ChildDispatchResult.normalize(
            await self._issuer.dispatch_join_turn(pending)
        )
        if result is ChildDispatchResult.ISSUED:
            self.stats.parents_resumed += 1
        elif result is ChildDispatchResult.DEFERRED:
            self._active_joins[pending.parent_x_correlation_id] = pending
        else:
            self.stats.joins_suppressed += 1

    async def _dispatch_first_turn(self, child_sampled_session) -> ChildDispatchResult:
        """Dispatch a child's turn-0 via the credit issuer.

        Legacy Boolean issuer results are normalized at this boundary so the
        orchestrator handles every child through one explicit lifecycle type.
        """
        result = await self._issuer.dispatch_first_turn(child_sampled_session)
        return ChildDispatchResult.normalize(result)

    async def on_child_leaf_reached(self, child_x_correlation_id: str) -> None:
        """Called when a child session reaches its final turn (or terminates early)."""
        if self._cleaning_up:
            return
        entries = self._child_to_join.get(child_x_correlation_id)
        if not entries:
            return
        self.stats.children_completed += 1
        await self._handle_child_done(child_x_correlation_id, entries)

    async def on_child_stopped(self, child_x_correlation_id: str) -> None:
        """Called when a child's continuation is blocked by a stop condition.

        The ``CreditCallbackHandler`` invokes this when a non-final child
        return arrives but ``can_send_child_turn`` is False — typically the
        ``--request-count`` cap has been reached. The child has already
        completed at least one turn (we're on its return path), but its
        remaining turns will not be issued. To prevent the parent's join
        from deadlocking, we treat the child as effectively done here:
        same cleanup as ``on_child_leaf_reached`` but tallied under
        ``children_truncated`` instead of ``children_completed`` so the
        observability stays accurate. Idempotent and safe under late or
        duplicate calls (children that have already drained are silently
        ignored).
        """
        if self._cleaning_up:
            return
        self._discard_undispatchable_future_joins(child_x_correlation_id)
        entries = self._child_to_join.get(child_x_correlation_id)
        if not entries:
            self._notify_drain()
            return
        self.stats.children_truncated += 1
        await self._handle_child_done(child_x_correlation_id, entries)

    async def _handle_child_done(
        self, child_corr: str, entries: list[ChildJoinEntry]
    ) -> None:
        """Shared bookkeeping: gate satisfaction + sticky release + descendant count.

        Phase 3: a single child may contribute to multiple gates when one
        branch is consumed by multiple gated turns. Every entry in
        ``entries`` advances its own gate; each fully-satisfied gate gets
        dispatched. Sticky release and descendant-count decrement fire
        exactly once per child regardless of gate count.
        """
        self._child_to_join.pop(child_corr, None)
        # Every entry shares the same parent_correlation_id by construction.
        parent = entries[0].parent_correlation_id
        child_mode = self._child_modes.pop(child_corr, None)
        if (
            child_mode == ConversationBranchMode.FORK
            and self._sticky_router is not None
        ):
            self._sticky_router.release_child_routing(parent)

        for entry in entries:
            pending = await self._satisfy_prerequisite(
                parent, entry.gated_turn_index, entry.prereq_key, child_corr
            )
            if pending is not None:
                await self._release_blocked_join(pending)

        # Descendant accounting — one decrement per child regardless of the
        # number of gates satisfied.
        if parent in self._descendant_counts:
            self._descendant_counts[parent] -= 1
            self._release_parent_slot_if_drained(parent)
        # Decrement the child's TREE outstanding count; the registry releases the
        # tree's session slot (and recycles its lane) once root + all descendants
        # have drained. Keyed on the tree root, not the direct parent, so a
        # subchild correctly holds the top root's slot.
        self._tree_descendant_done(child_corr)
        self._notify_drain()  # cap-suppressed joins finalize w/o credit return

    def _release_parent_slot_if_drained(self, parent_corr: str) -> None:
        """Release branch state once no descendants or gated turns remain."""
        if (
            self._descendant_counts.get(parent_corr, 1) <= 0
            and parent_corr not in self._active_joins
            and parent_corr not in self._future_joins
        ):
            self._release_slot(parent_corr)
            del self._descendant_counts[parent_corr]

    async def on_child_errored(self, child_x_correlation_id: str) -> None:
        """Called when a child session errors mid-branch.

        Under ``AIPERF_DAG_FAIL_FAST=true`` abort the parent and every
        orphan sibling; release sticky refcounts where FORK. Otherwise
        treat the error as leaf-reached for join accounting.
        """
        if self._cleaning_up:
            return
        entries = self._child_to_join.get(child_x_correlation_id)
        if not entries:
            return
        self.stats.children_errored += 1
        if self._fail_fast:
            await self._handle_child_errored_fail_fast(child_x_correlation_id, entries)
        else:
            await self._handle_child_done(child_x_correlation_id, entries)

    async def _handle_child_errored_fail_fast(
        self, child_corr: str, entries: list[ChildJoinEntry]
    ) -> None:
        parent = entries[0].parent_correlation_id
        errored_mode = self._child_modes.pop(child_corr, None)
        self._child_to_join.pop(child_corr, None)
        self._tree_descendant_done(child_corr)

        # Collect all tracked children for this parent as potential orphans.
        orphans = [
            cid
            for cid, ents in list(self._child_to_join.items())
            if ents and ents[0].parent_correlation_id == parent and cid != child_corr
        ]
        timers = set()
        for orphan in orphans:
            self._pending_delayed_children.pop(orphan, None)
            self._parked_child_turns.discard(orphan)
            if (task := self._delayed_dispatch_tasks.pop(orphan, None)) is not None:
                task.cancel()
            if (timer := self._child_dispatch_timers.pop(orphan, None)) is not None:
                timers.add(timer)
        if timers and self._scheduler is not None:
            self._scheduler.cancel_pending_coroutines(timers)

        # Drop the parent's active/future joins — parent is going down.
        self._active_joins.pop(parent, None)
        self._future_joins.pop(parent, None)

        if (
            errored_mode == ConversationBranchMode.FORK
            and self._sticky_router is not None
        ):
            self._sticky_router.release_child_routing(parent)
        if hasattr(self._issuer, "abort_session"):
            await self._issuer.abort_session(parent)
        self.stats.parents_failed_due_to_child_error += 1

        for orphan in orphans:
            self._child_to_join.pop(orphan, None)
            self._tree_descendant_done(orphan)
            orphan_mode = self._child_modes.pop(orphan, None)
            if (
                orphan_mode == ConversationBranchMode.FORK
                and self._sticky_router is not None
            ):
                self._sticky_router.release_child_routing(parent)
            if hasattr(self._issuer, "abort_session"):
                await self._issuer.abort_session(orphan)

        self._descendant_counts.pop(parent, None)
        self._parent_locks.pop(parent, None)
        self._notify_drain()

    def _release_slot(self, parent_x_correlation_id: str) -> None:
        """Release per-parent orchestration state once the DAG has drained.

        Evicts the parent's lock so long-running benchmarks don't accumulate
        defaultdict entries for every completed root session. Strategy/credit-
        layer slot accounting is handled elsewhere.
        """
        self._parent_locks.pop(parent_x_correlation_id, None)

    def set_drain_observer(self, observer) -> None:
        """Register/detach the sync drain-observer callback. See ``__init__``."""
        self._drain_observer = observer

    def _notify_drain(self) -> None:
        """Fire the registered drain observer (no-op if unset)."""
        observer = self._drain_observer
        if observer is None:
            return
        try:
            observer()
        except Exception as exc:
            logger.warning("drain observer raised: %s", exc)

    def has_pending_branch_work(self) -> bool:
        """Return True if any DAG-dispatched children are still outstanding."""
        if self._active_joins:
            return True
        if any(gates for gates in self._future_joins.values()):
            return True
        if self._child_to_join:
            return True
        if self._descendant_counts:
            return any(count > 0 for count in self._descendant_counts.values())
        return False

    def snapshot_branch_stats(self) -> BranchStats:
        """Return a deep copy of the current branch stats.

        ``PhaseRunner._snapshot_branch_stats`` calls this to capture stats at
        phase-complete without aliasing the live counters.
        """
        return self.stats.model_copy(deep=True)

    def cleanup(self) -> None:
        """Log final stats and any leaked state, then clear tracking. Idempotent."""
        if self._cleaning_up:
            return
        self._cleaning_up = True
        self._wake_think_time_sleepers()
        self._drain_observer = None
        for task in self._delayed_dispatch_tasks.values():
            task.cancel()
        self._delayed_dispatch_tasks.clear()
        for task in self._finite_dispatch_tasks:
            task.cancel()
        self._finite_dispatch_tasks.clear()
        self._pending_delayed_children.clear()
        self._parked_child_turns.clear()
        self._child_dispatch_timers.clear()
        s = self.stats
        logger.info(
            "BranchOrchestrator stats: spawned=%d completed=%d errored=%d "
            "suspended=%d resumed=%d parents_failed_due_to_child_error=%d "
            "joins_suppressed=%d delayed=%d",
            s.children_spawned,
            s.children_completed,
            s.children_errored,
            s.parents_suspended,
            s.parents_resumed,
            s.parents_failed_due_to_child_error,
            s.joins_suppressed,
            s.children_delayed,
        )
        leaked = self._iter_pending_joins()
        if not self._handoff_snapshot_taken and (
            leaked or self._child_to_join or self._descendant_counts
        ):
            logger.warning(
                "BranchOrchestrator leaked state at cleanup: "
                "%d active_joins, %d future_joins, %d tracked children, "
                "%d parents with descendants",
                len(self._active_joins),
                sum(len(g) for g in self._future_joins.values()),
                len(self._child_to_join),
                len(self._descendant_counts),
            )
            now_ns = time.monotonic_ns()
            for parent_corr, pending in leaked:
                age_ms = (now_ns - pending.created_at_ns) / 1_000_000
                logger.warning(
                    "Abandoned pending join for parent %s "
                    "(outstanding=%d, gated_turn_index=%s, age_ms=%.0f)",
                    parent_corr,
                    pending.total_outstanding,
                    pending.gated_turn_index,
                    age_ms,
                )
        self._active_joins.clear()
        self._future_joins.clear()
        self._child_to_join.clear()
        self._child_root.clear()
        self._child_modes.clear()
        self._descendant_counts.clear()
        self._parent_locks.clear()
        self._pre_dispatched_branches.clear()
        self._overlap_dispatched_branches.clear()
        self._overlap_by_root.clear()


class ChildJoinIndex(dict[str, list[ChildJoinEntry]]):
    """``child_corr -> join entries`` that also counts tracked children per parent.

    ``any_child_tracked_for_parent`` runs after every immediate child gather,
    and scanning every tracked child there grew with the number of in-flight
    subagents. The count is maintained on every write, so the answer is one
    lookup. A child counts for each parent named by its entries, exactly the
    set the full scan would find.
    """

    def __init__(self) -> None:
        super().__init__()
        self.tracked_per_parent: dict[str, int] = {}

    def _parents(self, entries: list[ChildJoinEntry]) -> set[str]:
        return {e.parent_correlation_id for e in entries}

    def _untrack(self, child_corr: str) -> None:
        for parent in self._parents(super().get(child_corr, [])):
            remaining = self.tracked_per_parent[parent] - 1
            if remaining:
                self.tracked_per_parent[parent] = remaining
            else:
                del self.tracked_per_parent[parent]

    def __setitem__(self, child_corr: str, entries: list[ChildJoinEntry]) -> None:
        self._untrack(child_corr)
        super().__setitem__(child_corr, entries)
        for parent in self._parents(entries):
            self.tracked_per_parent[parent] = self.tracked_per_parent.get(parent, 0) + 1

    def __delitem__(self, child_corr: str) -> None:
        self._untrack(child_corr)
        super().__delitem__(child_corr)

    def pop(self, child_corr: str, *default: Any) -> Any:
        self._untrack(child_corr)
        return super().pop(child_corr, *default)

    def clear(self) -> None:
        super().clear()
        self.tracked_per_parent.clear()

    def _unsupported(self, *args: Any, **kwargs: Any) -> Any:
        raise TypeError("this mutator would bypass the per-parent count")

    setdefault = update = popitem = __ior__ = _unsupported


def any_child_tracked_for_parent(
    child_to_join: dict[str, list[ChildJoinEntry]], parent_corr: str
) -> bool:
    """Return True if any child in ``child_to_join`` belongs to ``parent_corr``.

    Module-level helper (rather than method) because it is called from inside
    _spawn_children_and_register_gates to decide whether all children rolled
    back and no per-parent state should remain reserved.
    """
    if isinstance(child_to_join, ChildJoinIndex):
        return parent_corr in child_to_join.tracked_per_parent
    return any(
        any(e.parent_correlation_id == parent_corr for e in ents)
        for ents in child_to_join.values()
    )
