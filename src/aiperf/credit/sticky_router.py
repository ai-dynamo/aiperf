# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sticky credit router with fair load balancing.

Routes credits to workers: sticky routing for multi-turn sessions,
least-loaded selection for first turns. Lock-free via asyncio serialization.

Terminology:
    session: A unique execution of a conversation template, identified by
        x_correlation_id (UUID). All turns in a session route to the same worker.
    conversation_id: Template ID from the dataset (can be reused across sessions).

Includes:
- WorkerLoad: Worker load tracking for fair load balancing
- StickyCreditRouter: Main router class
"""

import asyncio
import time
from collections import defaultdict
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from aiperf.common.constants import NANOS_PER_SECOND
from aiperf.common.enums import CommAddress, ConversationBranchMode, CreditPhase
from aiperf.common.environment import Environment
from aiperf.common.hooks import background_task
from aiperf.common.mixins import CommunicationMixin
from aiperf.common.monotonic_clock import MonotonicClock
from aiperf.common.protocols import (
    StreamingPullClientProtocol,
    StreamingRouterClientProtocol,
)
from aiperf.config.comm import BaseZMQCommunicationConfig, ZMQDualBindConfig
from aiperf.credit.messages import (
    CancelCredits,
    CreditReturn,
    FirstToken,
    StreamingContent,
    TimePing,
    TimePong,
    TransportDispatched,
    WorkerConnected,
    WorkerDispatchable,
    WorkerShutdown,
    WorkerToRouterMessage,
    is_terminal_context_overflow,
)
from aiperf.credit.structs import Credit

if TYPE_CHECKING:
    from aiperf.config.resolution.plan import BenchmarkRun

# =============================================================================
# Data Models
# =============================================================================


@dataclass(slots=True)
class _StickyEntry:
    """Sticky-routing state for a root or SPAWN-child correlation id.

    Tracks which worker owns the session and a refcount so FORK children that
    pin themselves to the parent's worker can keep the entry alive past the
    parent's own final turn. ``parent_final_seen`` records whether the owning
    session has finished its final turn; the entry is popped only once both
    ``ref_count`` hits zero and that flag is set.
    """

    worker_id: str
    ref_count: int = 1
    parent_final_seen: bool = False
    root_key: str = ""
    """The correlation id this entry is filed under in ``_sticky_sessions``.

    Eviction is driven by whichever key the caller happened to hold, and for a
    DAG descendant that key is an *alias*. Popping by it alone left the root
    key pointing at a dead entry and left the root id in the owning worker's
    ``active_session_ids``, so ``active_sessions`` and that set drifted apart
    for the rest of the run. Recording the root at creation lets eviction
    remove the entry by its real key no matter which alias found it.
    """
    aliases: set[str] = field(default_factory=set)
    """Extra keys resolving to this entry (descendant correlation ids).

    A DAG credit looks its entry up by ``parent_correlation_id``, but only the
    session root ever owns an entry: a depth-1 child shares the root's. So a
    depth-2 grandchild, whose parent id is that depth-1 child, found nothing
    and fell through to least-loaded routing -- losing exactly the
    prefix-cache locality the refcount machinery exists to preserve. Aliasing
    each registered child's own id onto its ancestor's entry makes the lookup
    resolve at any depth; the aliases are dropped with the entry.
    """


@dataclass(slots=True)
class WorkerLoad:
    """Worker load tracking for fair load balancing.

    Note on virtual_sent_credits vs total_sent_credits:
        - total_sent_credits: Actual count of credits sent (for metrics/debugging)
        - virtual_sent_credits: Used for fairness tie-breaking, initialized to
          average when worker joins mid-benchmark to prevent "thundering herd"
          where a new worker with 0 credits gets all requests.

    Note on active_sessions:
        - active_sessions and active_session_ids only represent the number of sticky sessions assigned
          to the worker. An entry is held from the session's first non-final turn (or a final turn that
          forks) until it is released: when SENDING the final turn, or, for a forking final turn, when its
          FORK children release it.
        - Roots and SPAWN children each count as a session; FORK children share their parent's.
    """

    worker_id: str
    total_sent_credits: int = 0
    virtual_sent_credits: int = (
        0  # For fairness comparison (initialized to avg on join)
    )
    total_completed_credits: int = 0
    total_cancelled_credits: int = 0
    total_errors_reported: int = 0
    in_flight_credits: int = 0
    last_heartbeat_ns: int = 0
    """Wall-clock of the last service heartbeat observed for this worker.

    Seeded to registration time by ``_register_worker`` so the staleness clock
    starts running immediately: heartbeats are published on a timer that fires
    seconds after the worker announces itself dispatchable, and a 0 here reads
    as "never seen" and disables eviction for that worker entirely. Published
    on its own timer by the worker service independently of request work, so it
    is the only signal here that separates a dead worker from a slow one.
    Drives ``evict_stale_workers``."""
    # Composite key: (phase, phase_index, credit_id) to avoid collisions during
    # seamless phase overlap where next phase starts while prior drains and both
    # phases can have the same bare credit.id values.
    active_credit_ids: set[tuple[str, int | None, int]] = field(default_factory=set)
    active_sessions: int = 0  # Sticky sessions assigned to this worker
    active_session_ids: set[str] = field(default_factory=set)
    last_sent_at_ns: int = (
        0  # For tie-breaking (guaranteed unique in single-threaded asyncio)
    )


# ==============================================================================
# Credit Router Protocol
# ==============================================================================


@runtime_checkable
class CreditRouterProtocol(Protocol):
    """Protocol for routing credits to workers.

    Decouples credit issuing strategies from routing implementation.
    Enables mocking for tests and alternative routing strategies.
    """

    async def send_credit(self, credit: Credit) -> None:
        """Send credit to worker via routing strategy.

        Args:
            credit: Credit to send to worker
        """
        ...

    async def wait_for_workers(self, timeout: float) -> None:
        """Wait for the router to observe at least one registered worker.

        Best-effort startup gate, not an absolute guarantee: a worker can
        unregister again after this returns. Raises on timeout.

        Args:
            timeout: Seconds to wait for the first worker before giving up.
        """
        ...

    async def cancel_all_credits(self) -> None:
        """Cancel all in-flight credits.

        Used during phase timeout or system shutdown.
        """
        ...

    def begin_phase(self, phase: CreditPhase, phase_index: int | None = None) -> None:
        """Reset cancellation state before this phase starts issuing."""
        ...

    def end_phase(self, phase: CreditPhase, phase_index: int | None = None) -> None:
        """Release any per-phase router state once this phase fully drains."""
        ...

    def mark_credits_complete(self) -> None:
        """Mark that all credits have been issued and returned.

        Called by orchestrator when benchmark completes normally.
        Suppresses warnings about orphaned sessions during shutdown.
        """
        ...

    def set_return_callback(
        self,
        callback: Callable[[str, CreditReturn], Awaitable[None]],
    ) -> None:
        """Register callback for credit returns.

        Args:
            callback: Async function called when credit returns.
                     Signature: (worker_id: str, message: CreditReturn) -> None
        """
        ...

    def set_first_token_callback(
        self,
        callback: Callable[[FirstToken], Awaitable[None]],
    ) -> None:
        """Register callback for first token events (prefill concurrency release).

        Args:
            callback: Async function called when first token is received.
                     Signature: (message: FirstToken) -> None
        """
        ...

    def set_streaming_content_callback(
        self, callback: Callable[[StreamingContent], Awaitable[None]]
    ) -> None:
        """Register the phase-coverage observer for in-flight content."""
        ...

    @property
    def clock(self) -> MonotonicClock:
        """Controller monotonic wall-clock source."""
        ...


# =============================================================================
# Sticky Credit Router
# =============================================================================


class StickyCreditRouter(CommunicationMixin):
    """Routes credits to workers with sticky sessions and fair load balancing.

    All messages between the Worker and TimingManager service flow through the CreditRouter.

    IMPORTANT:
        - This class has been highly optimized for performance, as it is a hot path.
        - Please be careful when making changes to ensure performance is not degraded.
        - All operations are atomic because there are no await calls between reads and writes.
        - Methods are intentionally large/inlined to avoid function call overhead in the hot path.
        - The class is designed for single-threaded asyncio use only.

    Credit Routing:
        - First turn → least-loaded worker (creates sticky session).
        - Subsequent turns → same worker via sticky session lookup.
        - Final turn → cleanup sticky session.
        - FORK children → parent's worker via the parent's refcounted entry.
        - SPAWN children → parent's worker if its entry is live (else least-loaded),
          then pinned under their own id until their final turn.

    Load Balancing:
        - Least-loaded worker selection for new sessions using fair load balancing
            - Determined by the worker(s) with the fewest in-flight credits.
        - Tie-breaking for multiple workers in this order:
            - `active_sessions`: Prefer workers with fewer committed multi-turn sessions
            - `virtual_sent_credits`: Prefer workers with fewer historical credits (virtual to handle
                late-joining workers fairly - they start at average, not zero)
            - `last_sent_at_ns`: Prefer workers with oldest send time (LRU-like fairness)

    Credit Returns:
        - All CreditReturns and FirstTokens flow through the CreditRouter and
          are forwarded via callbacks that are directly awaited for responsiveness.

    Lock-free:
        - Ensure there are no await calls in critical paths.

    Hot path complexity:
        - sticky session lookup is O(1)
        - min load tracking/lookup is O(1)
        - load balancing for new sessions is O(k) where k = workers tied at min load
        - credit sent/returned tracking is O(1)

    Cold path complexity:
        - worker register/unregister is O(n) where n = number of workers
        - credit cancellation is O(n × k) where n = number of workers, k = average in-flight credits per worker
    """

    def _init_credit_channels(
        self, comm_config: BaseZMQCommunicationConfig | None
    ) -> None:
        """Bind the credit dispatch ROUTER and the dedicated credit-return PULL.

        Dispatch (Credit/CancelCredits) goes router->worker over CREDIT_ROUTER;
        CreditReturn/FirstToken fan in worker->router over a separate PUSH/PULL
        channel (CREDIT_RETURN), so neither socket is bidirectional. In dual-bind
        (k8s controller) mode each also binds its TCP address so remote worker
        pods can connect; controller-side services otherwise use IPC.
        """
        dual_bind = (
            isinstance(comm_config, ZMQDualBindConfig)
            and not comm_config.controller_host
        )

        dispatch_bind = (
            comm_config.credit_router_tcp_bind_address if dual_bind else None
        )
        if dispatch_bind:
            self.info(
                f"Dual-bind mode: credit router will also bind to {dispatch_bind}"
            )
        self._router_client: StreamingRouterClientProtocol = (
            self.comms.create_streaming_router_client(
                address=CommAddress.CREDIT_ROUTER,
                bind=True,
                additional_bind_address=dispatch_bind,
            )
        )
        self._router_client.register_receiver(self._handle_router_message)

        return_bind = (
            comm_config.credit_return_push_pull_tcp_bind_address if dual_bind else None
        )
        if return_bind:
            self.info(
                f"Dual-bind mode: credit return PULL will also bind to {return_bind}"
            )
        self._return_pull_client: StreamingPullClientProtocol = (
            self.comms.create_streaming_pull_client(
                CommAddress.CREDIT_RETURN,
                bind=True,
                additional_bind_address=return_bind,
            )
        )
        self._return_pull_client.register_receiver(self._handle_return_pull_message)

    def __init__(
        self,
        run: "BenchmarkRun",
        service_id: str,
        clock: MonotonicClock | None = None,
        **kwargs,
    ) -> None:
        super().__init__(run=run, service_id=service_id, **kwargs)

        self._init_credit_channels(run.cfg.comm_config)

        self._on_return_callback: (
            Callable[[str, CreditReturn], Awaitable[None]] | None
        ) = None
        self._on_first_token_callback: (
            Callable[[FirstToken], Awaitable[None]] | None
        ) = None
        self._on_streaming_content_callback: (
            Callable[[StreamingContent], Awaitable[None]] | None
        ) = None
        self._on_transport_dispatched_callback: (
            Callable[[TransportDispatched], Awaitable[None]] | None
        ) = None
        self._on_fatal_error: Callable[[BaseException], None] | None = None
        self._on_worker_count_changed: Callable[[int], None] | None = None
        self._on_worker_lost: Callable[[str], None] | None = None
        self._clock = clock if clock is not None else MonotonicClock()

        # Sticky sessions: owner correlation id (or alias) -> _StickyEntry
        # Routes all turns of a session (and FORK children pinned to it) to the
        # same worker, because workers cache UserSession state by
        # x_correlation_id. Entries are keyed by the owning root's or SPAWN
        # child's own id; FORK children route via their parent's key and are
        # aliased onto that entry by ``register_child_routing``.
        self._sticky_sessions: dict[str, _StickyEntry] = {}
        self._terminally_lost_workers: set[str] = set()
        self._gracefully_shutdown_workers: set[str] = set()

        # Two-strike bookkeeping for evict_stale_workers()'s periodic sweep:
        # a worker must be observed past the cutoff on two consecutive sweeps
        # (spaced STALE_TIME apart) before it is actually evicted. Mirrors the
        # two-strike verification in BaseServiceManager._judge_stale_service,
        # which additionally has process ground truth to clear a strike
        # outright. This router has no such ground truth (it runs in a
        # different process than the service watchdog), so persistence across
        # two independent sweeps is the closest in-process approximation:
        # a worker whose event loop stalls and then recovers gets a second
        # chance instead of being evicted on the same sweep the watchdog
        # would have protected it on.
        self._stale_worker_strikes: dict[str, int] = {}

        # Wall-clock of the previous stale sweep, or None when no sweep has run
        # since the last suppression. Lets the sweep notice that its own tick
        # was delayed -- if the router's event loop stalls, every worker looks
        # stale at once purely because nothing consumed their heartbeats.
        self._last_stale_sweep_ns: int | None = None

        # Monotonic deadline through which cancellation-related warnings stay
        # suppressed; see the _cancellation_pending property.
        self._cancellation_pending_until_ns: int = 0
        self._credits_complete: bool = False

        # Snapshot list for iteration - avoids dict.values() overhead in hot path.
        # Rebuilt on worker add/remove (rare) to keep routing fast (common).
        self._workers_cache: list[WorkerLoad] = []
        self._workers: dict[str, WorkerLoad] = {}
        self._peak_worker_count: int = 0

        # Workers whose return path is up but which are not necessarily
        # dispatchable yet. Strict superset of ``_workers``: a worker appears
        # here on WorkerConnected and only enters ``_workers`` (the routing
        # pool) on WorkerDispatchable. Tracked so "connected but not
        # dispatchable" is observable rather than looking like an absent pod.
        self._connected_workers: set[str] = set()

        # Map load level -> set of worker_ids at that load (O(1) add/remove)
        self._workers_by_load: dict[int, set[str]] = defaultdict(set)
        # Keep track of the minimum load to avoid recalculating it on every credit sent O(1) vs O(n)
        self._min_load: int = 0

        # Set while >=1 worker is registered; lets wait_for_workers() gate a
        # phase on worker readiness (see that method for the race it closes).
        self._worker_available_event: asyncio.Event = asyncio.Event()

    # =============================================================================
    # Public Methods
    # =============================================================================

    @property
    def clock(self) -> MonotonicClock:
        """Controller monotonic wall-clock source."""
        return self._clock

    def set_return_callback(
        self, callback: Callable[[str, CreditReturn], Awaitable[None]]
    ) -> None:
        """Set callback for credit returns (enables concurrency control)."""
        self._on_return_callback = callback

    def set_fatal_error_callback(
        self, callback: Callable[[BaseException], None]
    ) -> None:
        """Register a sink for fatal request-free control-node failures.

        Called (synchronously) when a detached virtual-return callback raises,
        so the failure can be recorded on the phase and surfaced instead of
        being logged and swallowed.
        """
        self._on_fatal_error = callback

    def set_worker_count_changed_callback(
        self, callback: Callable[[int], None]
    ) -> None:
        """Register a cold-path observer for dispatchable-worker membership."""
        self._on_worker_count_changed = callback

    def set_worker_lost_callback(self, callback: Callable[[str], None]) -> None:
        """Register the terminal sink for losing a registered worker.

        A worker that disappears mid-run takes its cached per-session state with
        it, so the sessions it owned cannot be continued anywhere else. Rather
        than quietly truncating them, the router reports the loss once and lets
        the run fail fast with a reason a user can act on.
        """
        self._on_worker_lost = callback

    def set_first_token_callback(
        self, callback: Callable[[FirstToken], Awaitable[None]]
    ) -> None:
        """Set callback for first token events (enables prefill concurrency release)."""
        self._on_first_token_callback = callback

    def set_streaming_content_callback(
        self, callback: Callable[[StreamingContent], Awaitable[None]]
    ) -> None:
        """Set the coverage observer without changing request or prefill counts."""
        self._on_streaming_content_callback = callback

    def set_transport_dispatched_callback(
        self, callback: Callable[[TransportDispatched], Awaitable[None]]
    ) -> None:
        self._on_transport_dispatched_callback = callback

    async def wait_for_workers(self, timeout: float) -> None:
        """Close the startup race where a phase issues its first credit before
        any worker has sent ``WorkerDispatchable`` (which makes ``send_credit``
        raise on empty workers). Called once per phase before the first credit.

        Best-effort startup gate, not an absolute postcondition: the last worker
        can unregister between this returning and the first ``send_credit``, so
        callers must not treat a non-empty pool as guaranteed afterwards.

        Args:
            timeout: Seconds to wait for the first worker before giving up.

        Raises:
            RuntimeError: If no worker registers within ``timeout`` seconds.
        """
        if self._workers:
            return
        try:
            await asyncio.wait_for(self._worker_available_event.wait(), timeout)
        except TimeoutError as exc:
            raise RuntimeError(
                f"No workers registered with the credit router within {timeout}s "
                "(tunable via AIPERF_SERVICE_START_TIMEOUT); cannot start credit issuance"
            ) from exc

    async def _fire_virtual_return(self, credit_return: CreditReturn) -> None:
        """Deliver a synthesized CreditReturn to the return consumer.

        Runs as a detached task (scheduled via ``execute_async``). On failure the
        error is logged AND forwarded to the fatal-error sink so it surfaces to
        the phase (which re-raises it) instead of only reaching asyncio's default
        "Task exception was never retrieved" handler -- otherwise a failure on the
        spawn-dispatch path (``intercept``) would become an opaque phase-timeout
        hang with the graph silently stuck.
        """
        try:
            await self._on_return_callback("", credit_return)
        except Exception as e:
            self.exception(
                lambda: f"synthetic return callback failed for credit "
                f"{credit_return.credit.id} (x_correlation_id="
                f"{credit_return.credit.x_correlation_id})"
            )
            if self._on_fatal_error is not None:
                self._on_fatal_error(e)

    async def send_credit(self, credit: Credit) -> None:
        """Determine the worker based on sticky sessions or least-loaded and send the credit to the worker.

        This method:
        - Determines the worker based on sticky sessions or least-loaded
        - Updates the worker load and sticky sessions
        - Sends the credit to the worker
        """
        if not credit.x_correlation_id:
            raise RuntimeError("x_correlation_id must be set in Credit")

        if credit.no_request:
            credit_return = CreditReturn(
                credit=credit, cancelled=False, error=None, first_token_sent=False
            )
            # Virtual orchestrator credit: never goes to a worker. Synthesize the
            # return in-process and hand it to the same return consumer a worker
            # return would hit, so slot release + BranchOrchestrator.intercept
            # (spawn firing) run identically. No _track_credit_sent/_returned here:
            # this credit never touches per-worker load, so tracking it would
            # desync in_flight_credits and trip the return-underflow error.
            #
            # Schedule DECOUPLED (not awaited inline): if this send_credit is
            # reached from inside BranchOrchestrator.intercept (which holds
            # _parent_locks[corr]), awaiting the callback here would re-enter
            # on_credit_return -> intercept and can deadlock the non-reentrant
            # asyncio.Lock when correlations collide, and risks unbounded
            # synchronous recursion. Deferring to a later event-loop turn matches
            # the exact semantics of the ZMQ worker round-trip we are replacing.
            if self._on_return_callback is None:
                raise RuntimeError(
                    "return callback not set; cannot short-circuit no_request credit"
                )
            self.execute_async(self._fire_virtual_return(credit_return))
            return

        # A SPAWN child pins under its own id from its first turn, so it keeps
        # one worker even when the parent has no entry (parent finished, or
        # gated or rootless at replay start). FORK children route via the
        # parent's entry; roots pin to self.
        is_final = credit.is_final_turn
        is_dag_child = credit.parent_correlation_id is not None
        # Identity check: CaseInsensitiveStrEnum.__eq__ is costly on this hot
        # path, and every Credit is built with enum members.
        is_spawn_child = (
            is_dag_child and credit.branch_mode is ConversationBranchMode.SPAWN
        )
        own_key = credit.x_correlation_id
        own_entry = self._sticky_sessions.get(own_key) if is_spawn_child else None
        if own_entry is not None:
            routing_key = own_key
            sticky_entry = own_entry
        else:
            routing_key = credit.parent_correlation_id or own_key
            sticky_entry = self._sticky_sessions.get(routing_key)
        sticky_worker_id = sticky_entry.worker_id if sticky_entry is not None else None

        if not self._workers:
            raise RuntimeError("No workers available for routing")

        # Use existing sticky session if worker still valid
        if sticky_worker_id and sticky_worker_id in self._workers:
            worker_id = sticky_worker_id
        else:
            # Least-loaded selection with O(k) tie-breaking where k = workers at min load.
            # Min load lookup is O(1) due to caching.
            least_loaded_workers = self._workers_by_load[self._min_load]
            if len(least_loaded_workers) == 1:
                # Pop the single worker directly. _track_credit_sent will add it to the new load level.
                worker_id = least_loaded_workers.pop()
            else:
                # Multiple workers at min load - find best via single-pass scan.
                # O(k) where k = workers at min load.
                #
                # Tie-breaking priority (lower wins):
                #   1. active_sessions: Fewer committed multi-turn sessions
                #   2. virtual_sent_credits: Fewer historical credits
                #   3. last_sent_at_ns: Oldest send time (LRU-like fairness)
                #
                # Both virtual_sent_credits and last_sent_at_ns are initialized to
                # non-zero values on worker registration to prevent thundering herd.
                # Manual loop is benchmarked faster than min() with lambdas.
                best_worker_id = None
                best_load_key = None
                for _worker_id in least_loaded_workers:
                    load = self._workers[_worker_id]
                    load_key = (
                        load.active_sessions,
                        load.virtual_sent_credits,
                        load.last_sent_at_ns,
                    )
                    if best_load_key is None or load_key < best_load_key:
                        best_load_key = load_key
                        best_worker_id = _worker_id

                worker_id = best_worker_id

            # Create or rebind the sticky entry for non-final turns; also create
            # it when the final turn declares FORK children so the orchestrator's
            # register_child_routing can find it.
            #
            # DAG children never mint an entry keyed by the parent's id: nothing
            # would release it (final-turn eviction is keyed by the owner's own
            # id; release_child_routing only decrements an existing entry), so
            # it would leak active_sessions and bias load balancing. SPAWN
            # children get their own entry below instead.
            if not is_final or credit.has_forks:
                if sticky_entry is None and not is_dag_child:
                    sticky_entry = _StickyEntry(
                        worker_id=worker_id,
                        root_key=routing_key,
                    )
                    self._sticky_sessions[routing_key] = sticky_entry
                    load = self._workers[worker_id]
                    load.active_sessions += 1
                    load.active_session_ids.add(routing_key)
                elif (
                    sticky_entry is not None
                    and sticky_entry.worker_id not in self._workers
                ):
                    sticky_entry.worker_id = worker_id
                    load = self._workers[worker_id]
                    load.active_sessions += 1
                    # Re-file under the root: routing_key is an alias when a
                    # DAG descendant is what triggered the rebind, and the
                    # eviction paths only ever discard the root.
                    load.active_session_ids.add(sticky_entry.root_key or routing_key)

        if is_spawn_child and own_entry is None and (not is_final or credit.has_forks):
            own_entry = self._sticky_sessions[own_key] = _StickyEntry(
                worker_id=worker_id,
                root_key=own_key,
            )
            load = self._workers[worker_id]
            load.active_sessions += 1
            load.active_session_ids.add(own_key)

        # Owning session's final turn (a root or SPAWN child, keyed by its own
        # id): mark parent_final_seen and decrement the reservation. FORK
        # children never touch the parent entry (managed via
        # release_child_routing). If this turn forks, leave the entry in place
        # so register_child_routing lands on the same _StickyEntry.
        if is_final and (not is_dag_child or is_spawn_child):
            entry = own_entry if is_spawn_child else sticky_entry
            if entry is not None:
                entry.parent_final_seen = True
                entry.ref_count -= 1
                if entry.ref_count <= 0 and not credit.has_forks:
                    self._pop_entry(own_key, entry)
                    # Give the session back to the worker it was counted
                    # against, not to whoever this turn happened to route to.
                    # When the pinned worker died the two differ, and
                    # decrementing the new worker drives it to -1 -- and
                    # active_sessions leads the tie-break key, so that worker
                    # then wins every tie for the rest of the run.
                    load = self._workers.get(entry.worker_id)
                    if load is not None:
                        load.active_sessions -= 1
                        load.active_session_ids.discard(entry.root_key or own_key)

        self._track_credit_sent(worker_id, credit)

        await self._router_client.send_to(worker_id, credit)

    @property
    def _cancellation_pending(self) -> bool:
        """Whether a cancellation drain is still expected to be in progress.

        Suppression is time-bounded rather than latched. Cancellation is
        global (``cancel_all_credits`` cancels every in-flight credit
        regardless of phase) while ``begin_phase`` is per-phase, so under
        seamless overlap a warmup drain that cancels *after* profiling has
        already begun would latch the flag for the entire remaining run --
        silently disabling reconciliation sends, orphan detection,
        missed-cycle escalation and in-flight warnings just when they matter
        most. The window covers exactly the drain the runner waits out.
        """
        return time.monotonic_ns() < self._cancellation_pending_until_ns

    @_cancellation_pending.setter
    def _cancellation_pending(self, value: bool) -> None:
        """Open a fresh drain window, or close it immediately."""
        if value:
            self._begin_cancellation_window()
        else:
            self._cancellation_pending_until_ns = 0

    def _begin_cancellation_window(self) -> None:
        """Open (or extend) the drain window during which warnings are suppressed."""
        self._cancellation_pending_until_ns = time.monotonic_ns() + int(
            Environment.TIMING.CANCEL_DRAIN_TIMEOUT * NANOS_PER_SECOND
        )

    async def cancel_all_credits(self) -> None:
        """Send cancellation requests to all workers with in-flight credits."""
        # Mark cancellation first, so we suppress warnings for workers that unregister with in-flight credits.
        self._begin_cancellation_window()

        # Build up the map of worker_id to credit_ids snapshot to cancel in an atomic way
        # This works because there are no await calls in this loop, they are all done afterwards.
        # Snapshot the COMPOSITE (phase, phase_index, credit_id) keys, not bare
        # ids: credit ids restart at 0 in every phase (CreditCounter._dispatch_seq
        # is per-PhaseRunner), so under seamless overlap the same int is live in
        # two phases at once and projecting the prefix off here would silently
        # merge them -- shrinking the cancel set and under-reporting the count.
        to_cancel: dict[str, set[tuple[str, int | None, int]]] = {}
        for worker_load in self._workers_cache:
            if worker_load.in_flight_credits > 0:
                if self.is_debug_enabled:
                    self.debug(
                        f"Worker {worker_load.worker_id} has {worker_load.in_flight_credits} in-flight credits to cancel: {worker_load.active_credit_ids}"
                    )
                # Make sure to use copy of the set to avoid race conditions.
                to_cancel[worker_load.worker_id] = worker_load.active_credit_ids.copy()

        total_cancelled_credits = 0
        for worker_id, credit_keys in to_cancel.items():
            if self.is_debug_enabled:
                self.debug(
                    f"Sending CancelCredits to worker {worker_id} for {len(credit_keys)} credits"
                )

            # CancelCredits.credit_ids is set[int] on the wire, so the phase
            # prefix is projected off HERE and only here. The worker cancels
            # every phase holding a matching id, which is correct because
            # cancellation is global. Do not hoist this projection back up into
            # the snapshot above -- the set and the count must stay composite.
            await self._router_client.send_to(
                worker_id,
                CancelCredits(credit_ids={cid for _, _, cid in credit_keys}),
            )
            total_cancelled_credits += len(credit_keys)

        if total_cancelled_credits > 0:
            self.info(
                f"Sent cancellation requests for {total_cancelled_credits} in-flight credits across {len(to_cancel)} workers"
            )
        else:
            self.debug("No in-flight credits to cancel")

    def mark_credits_complete(self) -> None:
        """Mark credits complete - suppresses orphan warnings during shutdown."""
        self._credits_complete = True

    def begin_phase(self, phase: CreditPhase, phase_index: int | None = None) -> None:
        """Reset cancellation state without disturbing another draining phase.

        Seamless phases overlap: the next phase starts issuing while the prior
        phase may still dispatch DAG descendants, so this must touch nothing
        the still-draining phase is using. Closing the cancellation window is
        the one exception, and a safe one: suppression is time-bounded rather
        than per-phase state, so clearing it only re-enables warnings that the
        draining phase would have earned anyway.
        """
        self._cancellation_pending_until_ns = 0

    def end_phase(self, phase: CreditPhase, phase_index: int | None = None) -> None:
        """Phase-drain hook: the router holds no per-phase state to release.

        Kept because the runner sequences it against the return-drain wait, and
        the ordering guarantee is what any future per-phase state would need.
        """

    def register_child_routing(
        self, parent_correlation_id: str, child_correlation_id: str | None = None
    ) -> None:
        """Increment the sticky-routing refcount for a parent's entry.

        Called by ``BranchOrchestrator`` before dispatching each FORK child so
        the parent's sticky entry survives past its own final turn until every
        FORK child has terminated. If the parent has no active
        sticky entry we log a warning and continue without raising - the
        child will route via least-loaded selection rather than co-locating
        with the parent's worker, losing prefix-cache locality but not
        breaking correctness.
        """
        entry = self._sticky_sessions.get(parent_correlation_id)
        if entry is not None:
            entry.ref_count += 1
            if child_correlation_id and child_correlation_id not in (
                self._sticky_sessions
            ):
                # Alias so this child's own descendants resolve to the same
                # entry instead of missing at depth >= 2.
                entry.aliases.add(child_correlation_id)
                self._sticky_sessions[child_correlation_id] = entry
        else:
            self.warning(
                lambda: f"register_child_routing: parent "
                f"{parent_correlation_id!r} has no sticky entry; "
                f"child will not co-locate with parent's worker"
            )

    def release_child_routing(self, parent_correlation_id: str) -> None:
        """Decrement the sticky-routing refcount when a FORK child terminates.

        Called by ``BranchOrchestrator`` when a child session reaches a leaf
        or errors out. If the refcount reaches zero and the parent's own final
        turn has already been observed, the sticky entry is evicted.
        """
        entry = self._sticky_sessions.get(parent_correlation_id)
        if entry is None:
            return
        entry.ref_count -= 1
        if entry.ref_count <= 0 and entry.parent_final_seen:
            worker_id = entry.worker_id
            root_key = entry.root_key or parent_correlation_id
            self._pop_entry(parent_correlation_id, entry)
            load = self._workers.get(worker_id)
            if load is not None:
                load.active_sessions -= 1
                load.active_session_ids.discard(root_key)

    def evict_unclaimed_sticky(self, parent_correlation_id: str) -> None:
        """Force-pop a sticky entry retained for FORK children that never registered.

        Parent final turns with ``has_forks=True`` keep the sticky entry alive
        (``parent_final_seen=True``, ``ref_count`` already decremented) so
        ``register_child_routing`` can find it. When every child fails before
        that register (e.g. ``start_branch_child`` raises), nothing else
        decrements ``active_sessions``. Called from
        ``BranchOrchestrator._finalize_failed_dispatches``; safe no-op when
        children hold refs or the parent final has not been seen.
        """
        entry = self._sticky_sessions.get(parent_correlation_id)
        if entry is None or not entry.parent_final_seen or entry.ref_count > 0:
            return
        worker_id = entry.worker_id
        root_key = entry.root_key or parent_correlation_id
        self._pop_entry(parent_correlation_id, entry)
        load = self._workers.get(worker_id)
        if load is not None:
            load.active_sessions -= 1
            load.active_session_ids.discard(root_key)

    def _release_sticky_for_early_end(self, credit: Credit) -> None:
        """Release a root's or SPAWN child's sticky entry when it ends early.

        A conversation ended after a truncated turn or a context-overflow
        rejection never sends the final turn whose dispatch normally drops the
        entry, so without this the owning worker keeps counting the session in
        ``active_sessions`` for the rest of the run and loses load-balancing
        ties it should win. Mirrors the final-turn arm of ``send_credit`` for a
        session that declares no forks: an early-ended turn never forks, since
        truncation ending is rejected for DAG datasets and an overflowed turn
        skips the fork intercept.
        """
        key = credit.x_correlation_id
        entry = self._sticky_sessions.get(key)
        if entry is None:
            return
        entry.parent_final_seen = True
        entry.ref_count -= 1
        if entry.ref_count > 0:
            return
        self._pop_entry(key, entry)
        load = self._workers.get(entry.worker_id)
        if load is not None:
            load.active_sessions -= 1
            load.active_session_ids.discard(entry.root_key or key)

    def _pop_entry(self, key: str, entry: _StickyEntry) -> None:
        """Drop an entry along with its root key and every alias pointing at it.

        Popping only the key the caller held would leave the other names for
        this entry behind, routing later credits to a worker that no longer
        owns the session and growing the dict for the life of the run. ``key``
        is often an alias: DAG eviction paths are handed a descendant's
        correlation id.
        """
        self._sticky_sessions.pop(key, None)
        for alias in (entry.root_key, *entry.aliases):
            if alias and self._sticky_sessions.get(alias) is entry:
                self._sticky_sessions.pop(alias, None)
        entry.aliases.clear()

    # =============================================================================
    # Private Methods
    # =============================================================================

    async def _handle_return_pull_message(self, message: WorkerToRouterMessage) -> None:
        """Adapt the identity-less PULL fan-in to the shared handler.

        The PUSH/PULL return channel has no ZMQ envelope identity, so the worker
        id rides inside CreditReturn (FirstToken does not need it). Unpack it and
        delegate to the common handler.

        Ordering note: CreditReturn/FirstToken/StreamingContent arrive on this PULL channel while
        WorkerDispatchable/WorkerShutdown stay on the DEALER, so a worker's returns and its
        lifecycle messages are no longer mutually ordered (on the single bidirectional
        DEALER they were). That is safe because a worker only emits WorkerShutdown
        after all its returns have been sent, and the timing manager's phase /
        cancellation barrier drains outstanding returns before workers are torn down;
        a return therefore cannot legitimately land after its worker's unregister
        outside the teardown window, where ``_cancellation_pending`` /
        ``_credits_complete`` already suppress the ``_warn_missing_worker`` path.
        """
        worker_id = getattr(message, "worker_id", None) or ""
        await self._handle_router_message(worker_id, message)

    async def _handle_transport_dispatched(
        self, worker_id: str, message: TransportDispatched
    ) -> None:
        key = (message.phase, message.phase_index, message.credit_id)
        worker_load = self._workers.get(worker_id)
        if worker_load is None or key not in worker_load.active_credit_ids:
            self._warn_missing_worker(worker_id, "transport dispatch")
            return

        if self._on_transport_dispatched_callback is None:
            return

        try:
            await self._on_transport_dispatched_callback(message)
        except Exception as exc:
            if self._on_fatal_error is not None:
                self._on_fatal_error(exc)
            else:
                raise

    async def _handle_credit_return(
        self, worker_id: str, message: CreditReturn
    ) -> None:
        """Release credit and early-ended session state before notifying the phase."""
        self._track_credit_returned(
            worker_id,
            message.credit,
            message.cancelled,
            message.error is not None,
        )
        credit = message.credit
        # A FORK child's id aliases its parent's entry, which the orchestrator
        # releases through release_child_routing; roots and SPAWN children own
        # the entry keyed by their id.
        owns_entry = (
            credit.parent_correlation_id is None
            or credit.branch_mode is ConversationBranchMode.SPAWN
        )
        if (message.ended_on_truncation and not message.cancelled) or (
            owns_entry
            and is_terminal_context_overflow(
                credit, cancelled=message.cancelled, error=message.error
            )
        ):
            self._release_sticky_for_early_end(credit)
        if self._on_return_callback:
            # Credit returns release concurrency slots, so callback delays
            # directly impact throughput.
            await self._on_return_callback(worker_id, message)

    async def _handle_router_message(
        self, worker_id: str, message: WorkerToRouterMessage
    ) -> None:
        """Dispatch worker return, streaming activity, and lifecycle messages."""
        match message:
            case CreditReturn():
                await self._handle_credit_return(worker_id, message)
            case FirstToken():
                await self._handle_first_token(message)
            case StreamingContent():
                await self._handle_streaming_content(message)
            case TransportDispatched():
                await self._handle_transport_dispatched(worker_id, message)
            case TimePing():
                await self._handle_time_ping(worker_id, message)
            case WorkerConnected():
                # Connectivity is NOT dispatchability. The worker's return path
                # is up, but in Kubernetes its pod-local dataset may not exist
                # yet; registering here would route credits to a worker that
                # fails every one of them. Wait for WorkerDispatchable.
                self._connected_workers.add(worker_id)
            case WorkerDispatchable():
                self._connected_workers.add(worker_id)
                self._register_worker(worker_id)
                self._note_peak_workers()
            case WorkerShutdown():
                self._connected_workers.discard(worker_id)
                # WorkerShutdown is sent only after the worker has emitted all
                # returns, but the return PULL and lifecycle DEALER channels are
                # unordered. Keep draining single-turn returns that were already
                # sent; active sticky sessions remain an immediate terminal loss.
                self._gracefully_shutdown_workers.add(worker_id)
                self._unregister_worker(
                    worker_id,
                    reason="worker shut down",
                    in_flight_credits_are_lost=False,
                )
            case _:
                self.warning(f"Unknown message type: {type(message).__name__}")

    async def _handle_first_token(self, message: FirstToken) -> None:
        """Forward TTFT to the orchestrator so it can release the prefill slot."""
        if self._on_first_token_callback:
            await self._on_first_token_callback(message)

    async def _handle_streaming_content(self, message: StreamingContent) -> None:
        """Forward in-flight content evidence to the phase coverage observer."""
        if self._on_streaming_content_callback:
            await self._on_streaming_content_callback(message)

    async def _handle_time_ping(self, worker_id: str, message: TimePing) -> None:
        """Echo a TimePing back as a TimePong on the credit channel.

        The probe fields are echoed so the worker computes RTT against its own
        clock. The router wall timestamp is an extra sample used only by finite
        replay's existing clock-offset tracker. The reply rides the same ROUTER
        socket credits use, so measured latency reflects the queuing real credits
        will see.

        Does not register the worker: a probing worker is not yet dispatchable,
        and adding it to the load table here would route credits to a worker
        still in startup.
        """
        await self._router_client.send_to(
            worker_id,
            TimePong(
                sequence=message.sequence,
                sent_at_ns=message.sent_at_ns,
                router_sent_wall_ns=self._clock.now_ns(),
            ),
        )

    def _register_worker(self, worker_id: str) -> None:
        """Register worker for routing, create WorkerLoad entry.

        Late-joining workers initialize:
        - virtual_sent_credits to average (prevents thundering herd on credits)
        - last_sent_at_ns to current time (prevents winning all timestamp tie-breaks)
        - last_heartbeat_ns to current time, so the staleness clock starts at
          registration. A worker is dispatchable and accepting credits from the
          moment it announces itself, but its first heartbeat only lands one
          heartbeat interval later; leaving the field at 0 made
          ``evict_stale_workers`` read "never heartbeated" as "immortal", so a
          worker that died inside that window was never evicted and the run hung
          waiting for returns that could not arrive.
        """
        if worker_id in self._terminally_lost_workers:
            self.warning(
                f"Ignoring dispatchable announcement from terminally lost worker {worker_id}"
            )
            return
        if worker_id not in self._workers:
            self._gracefully_shutdown_workers.discard(worker_id)
            # Initialize to averages to prevent thundering herd
            avg_virtual = 0
            if self._workers_cache:
                avg_virtual = sum(
                    w.virtual_sent_credits for w in self._workers_cache
                ) // len(self._workers_cache)

            self._workers[worker_id] = WorkerLoad(
                worker_id=worker_id,
                virtual_sent_credits=avg_virtual,
                last_sent_at_ns=time.perf_counter_ns(),
                last_heartbeat_ns=time.monotonic_ns(),
            )
            if self.is_trace_enabled:
                self.trace(
                    f"Worker registered: {worker_id} (total={len(self._workers)}, "
                    f"virtual_credits={avg_virtual})"
                )
            self._workers_cache = list(self._workers.values())
            # We know that new workers are load 0, and load 0 is the absolute minimum load,
            # so we can cheat and just set minimum load to 0 without recalculating.
            self._min_load = 0
            self._workers_by_load[0].add(worker_id)
            self._worker_available_event.set()
            self._notify_worker_count_changed()

    @background_task(
        interval=lambda self: Environment.WORKER.STALE_TIME,
        immediate=False,
    )
    async def _evict_stale_workers_task(self) -> None:
        """Periodically drop workers whose heartbeats have stopped.

        Sweeps every ``STALE_TIME`` but evicts only workers silent for
        ``STALE_TIME * ROUTER_STALE_EVICTION_MULTIPLIER`` on two consecutive sweeps, so a dead worker leaves
        routing within roughly four to five sweeps. The margin keeps a worker
        that misses one or two heartbeats under load in the pool. Suppressed
        once credits are complete or a cancellation is in flight: workers
        legitimately stop talking then, and evicting during teardown would
        log noise about a normal shutdown.

        Two-strike gate: a worker past the cutoff on its first sweep is only
        "suspected" (see ``_stale_worker_strikes``) and is evicted only if it
        is still past the cutoff on the following sweep. A worker whose
        heartbeat resumes before that second sweep loses its strike and stays
        in the pool. This does not require process ground truth (the router
        has none -- see the class docstring), but it does mean a single
        transient stall can no longer be evicted on the same sweep where a
        process-aware watchdog would have protected it.

        Delayed-sweep guard: staleness here is silence measured by *this* event
        loop, so a stall in the router's own loop makes every worker look stale
        simultaneously even though all of them are alive and heartbeating. When
        the gap since the previous sweep exceeds ``STALE_TIME *
        ROUTER_STALE_SWEEP_DELAY_FACTOR``, the sweep forgives the round
        entirely and drops accumulated strikes, mirroring the catch-up
        detection in ``BaseServiceManager._monitor_heartbeats_tick``.
        """
        if self._credits_complete or self._cancellation_pending:
            # Sweeps stop during teardown; a resumed sweep must not read that
            # suppressed span as a stalled event loop.
            self._last_stale_sweep_ns = None
            return

        now_ns = time.monotonic_ns()
        last_sweep_ns = self._last_stale_sweep_ns
        self._last_stale_sweep_ns = now_ns
        if last_sweep_ns is not None:
            gap_s = (now_ns - last_sweep_ns) / NANOS_PER_SECOND
            max_gap_s = (
                Environment.WORKER.STALE_TIME
                * Environment.WORKER.ROUTER_STALE_SWEEP_DELAY_FACTOR
            )
            if gap_s > max_gap_s:
                self.warning(
                    f"Stale-worker sweep delayed {gap_s:.1f}s "
                    f"(expected ~{Environment.WORKER.STALE_TIME:.1f}s); skipping "
                    "stale checks this sweep"
                )
                self._stale_worker_strikes.clear()
                return

        stale_after_s = (
            Environment.WORKER.STALE_TIME
            * Environment.WORKER.ROUTER_STALE_EVICTION_MULTIPLIER
        )
        candidates = set(self._stale_worker_candidates(stale_after_s))

        # Workers that heartbeated since the last sweep are no longer
        # suspected; drop their strike so a later stall starts fresh.
        for worker_id in list(self._stale_worker_strikes):
            if worker_id not in candidates:
                del self._stale_worker_strikes[worker_id]

        confirmed: list[str] = []
        for worker_id in candidates:
            strikes = self._stale_worker_strikes.get(worker_id, 0) + 1
            if strikes < 2:
                self._stale_worker_strikes[worker_id] = strikes
                continue
            self._stale_worker_strikes.pop(worker_id, None)
            confirmed.append(worker_id)

        if confirmed:
            self._evict_worker_ids(confirmed, stale_after_s)

    def _note_peak_workers(self) -> None:
        """Track the high-water mark of registered workers.

        The floor is measured against the peak rather than the configured
        count because workers register over time; comparing against the
        request would trip during a normal ramp-up.
        """
        self._peak_worker_count = max(self._peak_worker_count, len(self._workers))

    def check_worker_floor(self, min_fraction: float) -> str | None:
        """Return a reason string when too few workers remain, else None."""
        if min_fraction <= 0:
            return None
        peak = self._peak_worker_count
        if peak <= 0:
            return None
        alive = len(self._workers)
        floor = peak * min_fraction
        if alive >= floor:
            return None
        return (
            f"only {alive} of {peak} worker(s) remain dispatchable "
            f"({alive / peak:.0%} < {min_fraction:.0%} floor)"
        )

    def note_worker_heartbeat(self, worker_id: str) -> None:
        """Record a service heartbeat from a dispatchable worker.

        Once a stale worker is removed, its sticky aliases have been discarded
        and its loss has been reported as terminal. A late heartbeat cannot
        safely restore the worker to routing.
        """
        if load := self._workers.get(worker_id):
            load.last_heartbeat_ns = time.monotonic_ns()

    def evict_stale_workers(self, stale_after_s: float) -> list[str]:
        """Drop workers whose heartbeats have stopped, and stop routing to them.

        A dead worker cannot announce its own death, so nothing else can do
        this. Until it is dropped it keeps winning selections and every credit
        sent to it is never returned, which starves the concurrency limiter --
        throughput degrades with nothing naming the cause.

        Staleness is measured against ``last_heartbeat_ns``, NOT credit-channel
        traffic. Workers emit nothing on the credit channel while a request is
        in flight, so keying off that evicted healthy workers running long
        requests: a reasoning model with a one-second TTFT and a minute of
        decode looks exactly as silent as a crashed pod, and with concurrency
        spread across the pool every busy worker was evicted in turn until
        routing had none left and the run hard-failed. Heartbeats are published
        on the worker's own timer regardless of request duration, so a slow
        worker keeps its clock fresh.

        Removing a worker that owns an in-flight credit or sticky session is
        terminal: the worker-local state cannot be restored by a late heartbeat.
        Idle-worker removal remains non-terminal because no active work is lost.

        Returns the evicted worker ids. ``stale_after_s <= 0`` disables the
        check. ``last_heartbeat_ns`` is seeded at registration, so a worker that
        dies before its first heartbeat still ages out; a 0 here means the load
        entry was built outside ``_register_worker`` and is skipped, so a
        missing liveness feed degrades to no eviction rather than to evicting
        everybody.
        """
        stale = self._stale_worker_candidates(stale_after_s)
        if stale:
            self._evict_worker_ids(stale, stale_after_s)
        return stale

    def _stale_worker_candidates(self, stale_after_s: float) -> list[str]:
        """Return worker ids whose heartbeat is older than ``stale_after_s``.

        Read-only: does not evict anything. Split out of
        ``evict_stale_workers`` so the periodic sweep task can peek at who
        would be evicted and apply its own two-strike confirmation before
        actually removing anyone -- see ``_evict_stale_workers_task``.

        ``stale_after_s <= 0`` disables the check.
        """
        if stale_after_s <= 0:
            return []
        cutoff_ns = time.monotonic_ns() - int(stale_after_s * NANOS_PER_SECOND)
        return [
            wid
            for wid, load in self._workers.items()
            if load.last_heartbeat_ns and load.last_heartbeat_ns < cutoff_ns
        ]

    def _evict_worker_ids(self, worker_ids: list[str], stale_after_s: float) -> None:
        """Unregister the given worker ids as stale and report any real loss.

        Shared tail of ``evict_stale_workers`` (immediate, single-sweep
        eviction) and ``_evict_stale_workers_task`` (two-strike confirmed
        eviction). ``stale_after_s`` is used only for the log message.
        """
        lost_active_work = False
        for worker_id in worker_ids:
            load = self._workers[worker_id]
            in_flight = load.in_flight_credits
            self.warning(
                f"Worker {worker_id} has not heartbeat for over {stale_after_s:.0f}s "
                f"with {in_flight} credit(s) in flight; dropping it from routing"
            )
            self._connected_workers.discard(worker_id)
            lost_active_work = (
                self._unregister_worker(
                    worker_id,
                    reason="worker stopped responding",
                    notify_loss=False,
                )
                or lost_active_work
            )
        if lost_active_work:
            self._notify_worker_lost("worker_unavailable: worker stopped responding")

    def _unregister_worker(
        self,
        worker_id: str,
        *,
        reason: str = "",
        notify_loss: bool = True,
        in_flight_credits_are_lost: bool = True,
    ) -> bool:
        """Remove a worker from routing and report a real loss exactly once.

        ``reason`` names why the worker went away; it is reported through the
        worker-lost callback (unless ``notify_loss`` is False, leaving the
        caller to batch the report) only when a registered worker that still
        owned active work is removed while the run is still live. Losing an
        idle worker costs nothing, and teardown removals (cancellation in
        flight, or all credits already returned) are expected, so both stay
        silent. ``in_flight_credits_are_lost=False`` narrows "active work" to
        sticky sessions, for a graceful shutdown whose already-sent returns are
        still draining. Returns whether a real loss occurred.
        """
        worker_load = self._workers.pop(worker_id, None)
        if worker_load:
            if worker_load.in_flight_credits > 0 and not self._cancellation_pending:
                self.warning(
                    f"Worker {worker_id} unregistered with {worker_load.in_flight_credits} in-flight credits"
                )
            if self.is_trace_enabled:
                self.trace(
                    f"Worker unregistered: {worker_id} (remaining={len(self._workers)})"
                )
            self._workers_by_load[worker_load.in_flight_credits].discard(worker_id)
            if not self._workers:
                self._worker_available_event.clear()

            self._drop_orphaned_sessions(worker_id, worker_load.active_session_ids)
        else:
            # Warn but continue - may happen if shutdown message arrives before ready message.
            self.warning(
                f"Worker {worker_id} not found when unregistering. This should not happen."
            )

        self._workers_cache = list(self._workers.values())

        if not worker_load or (
            worker_load.in_flight_credits == self._min_load
            and len(self._workers_by_load[self._min_load]) == 0
        ):
            # Recalculate min_load if the removed worker was the last at the current minimum.
            if len(self._workers_cache) > 0:
                self._min_load = min(w.in_flight_credits for w in self._workers_cache)
            else:
                self._min_load = 0
        self._notify_worker_count_changed()

        lost_active_work = (
            worker_load is not None
            and (
                (in_flight_credits_are_lost and worker_load.in_flight_credits > 0)
                or bool(worker_load.active_session_ids)
            )
            and not self._cancellation_pending
            and not self._credits_complete
        )
        if lost_active_work:
            self._terminally_lost_workers.add(worker_id)
            if notify_loss:
                self._notify_worker_lost(f"worker_unavailable: {reason}")
        return lost_active_work

    def _notify_worker_lost(self, reason: str) -> None:
        """Report a terminal loss without interrupting router cleanup."""
        callback = self._on_worker_lost
        if callback is None:
            return
        try:
            callback(reason)
        except Exception:
            self.error(lambda: f"Worker-loss callback failed: {reason}")

    def _drop_orphaned_sessions(
        self, worker_id: str, orphaned_session_ids: set[str]
    ) -> None:
        """Forget every sticky session a departing worker owned.

        The per-session state those credits route to lived in that worker's
        memory, so no other worker can continue them; leaving the entries
        behind would route later turns at a worker that is already gone.
        """
        if orphaned_session_ids and not (
            self._cancellation_pending or self._credits_complete
        ):
            self.warning(
                f"Worker {worker_id} unregistered with "
                f"{len(orphaned_session_ids)} active sessions"
            )
        for x_correlation_id in orphaned_session_ids:
            orphaned = self._sticky_sessions.get(x_correlation_id)
            if orphaned is not None:
                self._pop_entry(x_correlation_id, orphaned)

    def _notify_worker_count_changed(self) -> None:
        """Tell TimingManager that the dispatchable-worker count changed."""
        if callback := getattr(self, "_on_worker_count_changed", None):
            callback(len(self._workers))

    def _track_credit_sent(self, worker_id: str, credit: Credit) -> None:
        """Update worker load: increment in_flight_credits. Lock-free."""
        if worker_load := self._workers.get(worker_id):
            old_load = worker_load.in_flight_credits

            worker_load.total_sent_credits += 1
            worker_load.virtual_sent_credits += 1
            worker_load.in_flight_credits += 1
            # Composite key: (phase, phase_index, credit_id) to avoid collisions
            # during seamless phase overlap
            composite_key = (credit.phase, credit.phase_index, credit.id)
            worker_load.active_credit_ids.add(composite_key)
            worker_load.last_sent_at_ns = time.perf_counter_ns()

            new_load = worker_load.in_flight_credits
            # Keep the workers by load updated for faster load balancing.
            self._workers_by_load[old_load].discard(worker_id)
            self._workers_by_load[new_load].add(worker_id)

            if old_load == self._min_load and len(self._workers_by_load[old_load]) == 0:
                # We only send credits one at a time, so if this worker was the last at the minimum load,
                # it is safe to assume that the new minimum load is this worker's new load. Saving a recalculation.
                self._min_load = new_load

        else:
            self._warn_missing_worker(worker_id, "sent")

    def _track_credit_returned(
        self, worker_id: str, credit: Credit, cancelled: bool, error_reported: bool
    ) -> None:
        """Update worker load: decrement in_flight_credits. Lock-free."""
        if worker_load := self._workers.get(worker_id):
            composite_key = (credit.phase, credit.phase_index, credit.id)
            worker_load.active_credit_ids.discard(composite_key)

            if cancelled:
                worker_load.total_cancelled_credits += 1
            else:
                worker_load.total_completed_credits += 1
            if error_reported:
                worker_load.total_errors_reported += 1

            old_load = worker_load.in_flight_credits
            if worker_load.in_flight_credits > 0:
                worker_load.in_flight_credits -= 1
                new_load = worker_load.in_flight_credits

                self._workers_by_load[old_load].discard(worker_id)
                self._workers_by_load[new_load].add(worker_id)
                if new_load < self._min_load:
                    self._min_load = new_load
            else:
                self.error(
                    f"Worker {worker_id} in_flight_credits already 0 when tracking returned credit {credit.id}"
                )
        else:
            self._warn_missing_worker(worker_id, "returned")

    def _warn_missing_worker(self, worker_id: str, credit_action: str) -> None:
        """Warn if worker is missing when tracking credit sent or returned."""
        if self._cancellation_pending:
            # Even during cancellation, the workers should still be registered, but if they are not it won't cause any issues.
            self.warning(
                f"Worker {worker_id} not found when tracking credit {credit_action} during cancellation."
            )
        elif worker_id in self._gracefully_shutdown_workers:
            self.debug(
                f"Worker {worker_id} {credit_action} credit after graceful shutdown"
            )
        else:
            self.error(
                f"Worker {worker_id} not found when tracking credit {credit_action}. This should not happen."
            )
