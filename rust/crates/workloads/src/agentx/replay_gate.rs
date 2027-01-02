// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Byte-exact Python replay interval-barrier coordinator
//! (`ReplayBarrierCoordinator`).
//!
//! A turn is released (issued) only after all of its recorded
//! [`crate::agentx::replay_dependencies::ReplayTurnKey`] predecessors have reached a terminal outcome. Per runtime
//! root, the coordinator holds a completion frontier plus the dispatches waiting
//! on it; when a completion makes retained turns ready it releases every newly
//! ready turn in `sorted(key)` order.
//!
//! The Python coordinator is async and dispatches releases through detached
//! `asyncio` tasks. This single-central-driver ("centralized") implementation
//! carries no async or I/O and models a "release" as synchronously pushing the
//! turn's key onto an ordered [`crate::agentx::replay_gate::ReplayGate::released`] output list. Ordered
//! iteration uses [`std::collections::BTreeMap`]/[`std::collections::BTreeSet`] so releases and snapshots are
//! deterministic and match the Python `sorted(...)` semantics exactly.
//!
//! Transport-facing CreditIssuer adaptation is separate from barrier logic.

use std::collections::{BTreeMap, BTreeSet};

use super::replay_dependencies::{ReplayResumeBoundary, ReplayTurnKey};

/// A turn queued through the barrier gate. The gate reads only the runtime root
/// id and the turn's dataset identity (`conversation_id`, `turn_index`), which is
/// exactly what the Python coordinator reads off `TurnToSend`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ReplayTurn {
    /// Effective root correlation id of this turn's session tree
    /// (`TurnToSend.effective_root_correlation_id`).
    pub root_id: String,
    /// Dataset identity (conversation + turn) of this request.
    pub key: ReplayTurnKey,
}

impl ReplayTurn {
    /// Construct a turn for `root_id` addressing `(conversation_id, turn_index)`.
    pub fn new(
        root_id: impl Into<String>,
        conversation_id: impl Into<String>,
        turn_index: i64,
    ) -> Self {
        Self {
            root_id: root_id.into(),
            key: ReplayTurnKey {
                conversation_id: conversation_id.into(),
                turn_index,
            },
        }
    }
}

/// Errors raised by the coordinator, mirroring the Python `RuntimeError`/
/// `ValueError` conditions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ReplayGateError {
    /// A second deferred dispatch was submitted for a key already retained
    /// (Python `RuntimeError: Duplicate deferred replay dispatch`).
    DuplicatePending {
        /// Runtime root the duplicate was submitted under.
        root_id: String,
        /// The already-retained key.
        key: ReplayTurnKey,
    },
    /// `seed_completed_prefixes` was called after a turn had already been
    /// retained for the root (Python `RuntimeError: Cannot seed ... after dispatch`).
    SeedAfterDispatch {
        /// Runtime root that already had pending dispatches.
        root_id: String,
    },
    /// A resume boundary carried a negative `next_turn_index`
    /// (Python `ValueError`).
    NegativeBoundaryIndex {
        /// The offending conversation id.
        conversation_id: String,
    },
    /// The recorded completion history for a conversation is not a contiguous
    /// prefix (Python `RuntimeError: ... not a contiguous stream prefix`).
    NonContiguousPrefix {
        /// Runtime root whose history had a hole.
        root_id: String,
        /// The conversation with the non-contiguous prefix.
        conversation_id: String,
    },
}

/// Per-tree completion frontier and the dispatches waiting on it
/// (Python `_RootBarrierState`).
#[derive(Debug, Default)]
struct RootBarrierState {
    /// Contiguous recorded history inherited at a phase boundary.
    completed_prefixes: BTreeMap<String, i64>,
    /// Completions observed after the inherited frontier, including holes.
    completed: BTreeSet<ReplayTurnKey>,
    /// Dispatches keyed by request, waiting on their predecessors to complete.
    pending: BTreeMap<ReplayTurnKey, ReplayTurn>,
    /// Requests from this runtime tree currently on the wire (Python
    /// `_RootBarrierState.in_flight`). Zero means the tree is fully idle.
    in_flight: usize,
    /// Whether this idle interval has already consumed its full cap budget
    /// (Python `_RootBarrierState.idle_cap_expired`). Cleared on
    /// [`ReplayGate::observe_issued`], set once [`ReplayGate::root_idle_cap_expired`]
    /// enforcement fires.
    idle_cap_expired: bool,
    /// Whether a live idle watchdog timer is currently outstanding for this
    /// tree (the state half of Python's `_RootBarrierState.idle_watchdog:
    /// TimerHandle | None`, which this port cannot hold directly since it
    /// carries no timer substrate of its own). Cleared on
    /// [`ReplayGate::observe_issued`] and once the current timer fires through
    /// [`ReplayGate::fire_idle_watchdog`]; set by
    /// [`ReplayGate::mark_idle_watchdog_armed`].
    watchdog_armed: bool,
    /// Monotonically increasing identity of the currently armed watchdog.
    /// A scheduler without per-task cancellation uses this to reject a timer
    /// left behind by a prior idle interval.
    watchdog_generation: u64,
}

impl RootBarrierState {
    fn contains_completed(&self, key: &ReplayTurnKey) -> bool {
        (key.turn_index >= 0
            && self
                .completed_prefixes
                .get(&key.conversation_id)
                .is_some_and(|&next| key.turn_index < next))
            || self.completed.contains(key)
    }
}

/// Release requests only after their recorded frontier has completed
/// (Python `ReplayBarrierCoordinator`, single-central-driver port).
///
/// # Per-tree idle watchdog
///
/// Python's `ReplayBarrierCoordinator` also arms a per-tree idle watchdog
/// (`observe_issued` / `observe_idle_root` / `_arm_root_idle_watchdog` /
/// `_enforce_root_idle_cap`): while a
/// runtime tree is fully idle (`in_flight == 0`) for `root_idle_gap_cap_seconds`,
/// it advances that tree's next SCHEDULED (not barrier-retained) dispatch early
/// instead of waiting out its full recorded gap — driven by an `asyncio` timer
/// (`LoopScheduler.call_later`) that calls the injected `scheduler`'s
/// `cap_pending_delay_for_group(root_id, 0.0)`, which caps the delay of an
/// already-armed per-conversation pacing timer for that root. This is a
/// separate concern from barrier release: it fires when a tree's next turn is
/// merely waiting out a long recorded think-time/idle gap, not blocked on a
/// cross-tree predecessor.
///
/// This port carries the state half of that mechanism — `RootBarrierState::in_flight`
/// tracking via [`observe_issued`](Self::observe_issued) and the `complete`
/// in-flight decrement, `RootBarrierState::idle_cap_expired`,
/// [`root_idle_gap_cap_seconds`](Self::root_idle_gap_cap_seconds), and the
/// outstanding-watchdog dedup flag consulted through
/// [`needs_idle_watchdog_arm`](Self::needs_idle_watchdog_arm) — but *not* a
/// live timer itself, since this crate has no scheduler/clock dependency.
///
/// The live timer-driven enforcement (`_arm_root_idle_watchdog` /
/// `_enforce_root_idle_cap`) is owned by the runtime's canonical replay driver
/// and its `arm_idle_watchdog` helper: each turn is
/// scheduled via `LocalTaskScheduler::schedule_grouped_at_ns` tagged with its
/// tree's root id (rather than plain `schedule_at_ns`) so a watchdog task —
/// itself armed from `observe_issued`/`complete` going idle or from
/// `observe_idle_root` at initial dispatch, mirroring `_arm_root_idle_watchdog`
/// — can later pull that turn's already-armed timer forward via
/// `crate::timing::scheduler::LocalTaskScheduler::cap_pending_delay_for_group`.
/// The gate owns only logical watchdog state. The driver owns the physical
/// observer handle and cancels it on admitted issue, root close, or driver drop.
/// Generation and [`root_in_flight`](Self::root_in_flight) checks remain the
/// stale-callback backstop; [`needs_idle_watchdog_arm`](Self::needs_idle_watchdog_arm)
/// prevents arming a second timer for the same idle interval.
#[derive(Debug)]
pub struct ReplayGate {
    /// Fixed per-key predecessor map derived from the recorded dataset.
    predecessors: BTreeMap<ReplayTurnKey, Vec<ReplayTurnKey>>,
    /// Per-runtime-root barrier state.
    roots: BTreeMap<String, RootBarrierState>,
    /// Barriers apply only once active; before activation submits issue eagerly.
    active: bool,
    /// When set, newly ready dispatches are retained rather than released.
    releases_paused: bool,
    /// Ordered log of released (issued) keys, one push per issue.
    released: Vec<ReplayTurnKey>,
    /// Per-tree idle-gap cap in seconds (Python `root_idle_gap_cap_seconds`,
    /// sourced from the `trace_idle_gap_cap_seconds` dataset config). `None` or
    /// negative disables the watchdog (mirrors Python's `cap is None or cap < 0`
    /// guard in `_arm_root_idle_watchdog`).
    root_idle_gap_cap_seconds: Option<f64>,
}

impl ReplayGate {
    /// Build a coordinator over a fixed predecessor map, with no per-tree idle
    /// cap. Keys absent from the map are treated as having no predecessors
    /// (Python `_predecessors.get(key, ())`).
    pub fn new(predecessors: BTreeMap<ReplayTurnKey, Vec<ReplayTurnKey>>) -> Self {
        Self {
            predecessors,
            roots: BTreeMap::new(),
            active: false,
            releases_paused: false,
            released: Vec::new(),
            root_idle_gap_cap_seconds: None,
        }
    }

    /// Build a coordinator with a per-tree idle-gap cap (Python
    /// `ReplayBarrierCoordinator(..., root_idle_gap_cap_seconds=...)`). See the
    /// struct doc for what this state enables and what it does not.
    pub fn with_idle_cap(
        predecessors: BTreeMap<ReplayTurnKey, Vec<ReplayTurnKey>>,
        root_idle_gap_cap_seconds: Option<f64>,
    ) -> Self {
        Self {
            root_idle_gap_cap_seconds,
            ..Self::new(predecessors)
        }
    }

    /// The configured per-tree idle-gap cap in seconds, if any.
    pub fn root_idle_gap_cap_seconds(&self) -> Option<f64> {
        self.root_idle_gap_cap_seconds
    }

    /// Test-only predicate for whether tree `root_id` is fully idle (no
    /// requests in flight). An unknown root counts as idle, matching Python's
    /// `state.in_flight == 0` default of a freshly-constructed
    /// `_RootBarrierState`. Production reads `root_in_flight` directly.
    #[cfg(test)]
    pub fn root_is_idle(&self, root_id: &str) -> bool {
        self.roots.get(root_id).is_none_or(|s| s.in_flight == 0)
    }

    /// Whether tree `root_id` has already consumed this idle interval's full
    /// cap budget (Python `_RootBarrierState.idle_cap_expired`).
    pub fn root_idle_cap_expired(&self, root_id: &str) -> bool {
        self.roots.get(root_id).is_some_and(|s| s.idle_cap_expired)
    }

    /// Number of requests currently on the wire for a registered root.
    pub fn root_in_flight(&self, root_id: &str) -> Option<usize> {
        self.roots.get(root_id).map(|state| state.in_flight)
    }

    /// Whether a live idle watchdog is outstanding for a registered root.
    pub fn idle_watchdog_is_armed(&self, root_id: &str) -> bool {
        self.roots
            .get(root_id)
            .is_some_and(|state| state.watchdog_armed)
    }

    /// Whether tree `root_id` is idle with an already-expired cap budget — the
    /// condition Python's `submit()` checks to immediately re-arm the idle
    /// watchdog for a cap-expired timer that landed on a not-yet-ready
    /// predecessor, instead of waiting out another full cap interval (Python
    /// `submit`, lines 271-272). A live dispatcher re-arms its idle timer
    /// for `root_id` immediately whenever this returns `true` after a `submit`.
    pub fn needs_idle_rearm(&self, root_id: &str) -> bool {
        self.roots
            .get(root_id)
            .is_some_and(|s| s.in_flight == 0 && s.idle_cap_expired)
    }

    /// Track one request reaching the wire and clear this tree's idle-cap-expired
    /// flag (Python `observe_issued`, lines 196-205). The live timer cancellation
    /// half of Python's `observe_issued` has no analogue here (no timer is armed
    /// on this side of the port); this only updates the state a live watchdog
    /// would consult.
    pub fn observe_issued(&mut self, root_id: &str) {
        if !self.active {
            return;
        }
        let state = self.roots.entry(root_id.to_string()).or_default();
        state.in_flight += 1;
        state.idle_cap_expired = false;
        state.watchdog_armed = false;
        state.watchdog_generation = state.watchdog_generation.wrapping_add(1);
    }

    /// Register `root_id` as a known-idle tree with pending scheduled work, so
    /// a completion-driven watchdog can cover the initial idle interval before
    /// any request from this tree has reached the wire (Python
    /// `observe_idle_root`). Python's
    /// version also arms the watchdog directly; this port only records the
    /// state (creating the root's entry, matching the callback registration
    /// half) — the caller consults [`Self::needs_idle_watchdog_arm`]
    /// immediately afterward to actually schedule a live timer, since this
    /// crate carries no timer substrate (see the struct doc). No-op before
    /// activation.
    pub fn observe_idle_root(&mut self, root_id: &str) {
        if !self.active {
            return;
        }
        self.roots.entry(root_id.to_string()).or_default();
    }

    /// Whether tree `root_id` needs a new idle watchdog armed right now: it is
    /// currently idle and no watchdog is already outstanding for it (mirrors
    /// Python's `state.idle_watchdog is not None` re-entrancy guard in
    /// `_arm_root_idle_watchdog`). A
    /// caller with real timer access re-arms by scheduling a live task and
    /// then calling [`Self::mark_idle_watchdog_armed`].
    pub fn needs_idle_watchdog_arm(&self, root_id: &str) -> bool {
        self.roots
            .get(root_id)
            .is_some_and(|s| s.in_flight == 0 && !s.watchdog_armed)
    }

    /// Whether a completed grouped timer must directly re-enforce the cap.
    /// The root must still exist and be idle, its cap must already be expired,
    /// and no physical watchdog may be outstanding.
    pub fn needs_idle_cap_enforcement(&self, root_id: &str) -> bool {
        self.active
            && self.roots.get(root_id).is_some_and(|state| {
                state.in_flight == 0 && state.idle_cap_expired && !state.watchdog_armed
            })
    }

    /// Record that a live idle watchdog timer is now outstanding for
    /// `root_id` (Python `state.idle_watchdog = loop.call_later(...)`).
    /// No-op for an unregistered root.
    pub fn mark_idle_watchdog_armed(&mut self, root_id: &str) -> u64 {
        let Some(state) = self.roots.get_mut(root_id) else {
            return 0;
        };
        state.watchdog_generation = state.watchdog_generation.wrapping_add(1);
        state.watchdog_armed = true;
        state.watchdog_generation
    }

    /// Consume an idle watchdog only when `generation` still identifies the
    /// timer armed for the current idle interval. Returns whether the caller
    /// may enforce the cap.
    pub fn fire_idle_watchdog(&mut self, root_id: &str, generation: u64) -> bool {
        let Some(state) = self.roots.get_mut(root_id) else {
            return false;
        };
        if !state.watchdog_armed || state.watchdog_generation != generation {
            return false;
        }
        state.watchdog_armed = false;
        true
    }

    /// Mark tree `root_id`'s current idle interval as having consumed its cap
    /// budget (the state transition Python's `_enforce_root_idle_cap` performs
    /// once its `call_later` timer actually fires). Exposed for a live
    /// watchdog integration and for testing the pure state transitions this
    /// port carries; nothing in this crate calls it because there is no
    /// timer substrate here to detect a real cap expiry (see the struct doc).
    pub fn mark_idle_cap_expired(&mut self, root_id: &str) {
        if let Some(state) = self.roots.get_mut(root_id) {
            state.idle_cap_expired = true;
        }
    }

    /// Enable barriers after baseline cache priming completes. Idempotent.
    pub fn activate(&mut self) {
        self.active = true;
    }

    /// Retain newly ready dispatches for an explicit phase handoff.
    pub fn pause_releases(&mut self) {
        self.releases_paused = true;
    }

    /// Whether completion currently returns before release and watchdog
    /// decisions, matching the oracle's paused-release early return.
    pub fn releases_paused(&self) -> bool {
        self.releases_paused
    }

    /// Issue now when ready, otherwise retain one deferred dispatch.
    ///
    /// Before activation, or when the turn's predecessors are already complete
    /// and releases are not paused, the turn is issued immediately (pushed to the
    /// release log). Otherwise it is retained; retaining a key twice is an error.
    pub fn submit(&mut self, turn: ReplayTurn) -> Result<(), ReplayGateError> {
        if !self.active {
            self.released.push(turn.key.clone());
            return Ok(());
        }
        let root_id = turn.root_id.clone();
        let ready = self.ready(&root_id, &turn.key);
        let state = self.roots.entry(root_id.clone()).or_default();
        if ready && !self.releases_paused {
            self.released.push(turn.key.clone());
            return Ok(());
        }
        if state.pending.contains_key(&turn.key) {
            return Err(ReplayGateError::DuplicatePending {
                root_id,
                key: turn.key,
            });
        }
        state.pending.insert(turn.key.clone(), turn);
        Ok(())
    }

    /// Record any terminal request outcome and release newly ready work.
    ///
    /// No-op before activation. Adds the key to the root's completed set,
    /// decrements the tree's `RootBarrierState::in_flight` count
    /// (Python `complete`, lines 275-293), then (unless paused) releases every
    /// retained turn that is now ready in `sorted(key)` order.
    pub fn complete(&mut self, root_id: &str, key: ReplayTurnKey) {
        if !self.active {
            return;
        }
        let state = self.roots.entry(root_id.to_string()).or_default();
        if !state.contains_completed(&key) {
            state.completed.insert(key);
        }
        state.in_flight = state.in_flight.saturating_sub(1);
        if self.releases_paused {
            return;
        }
        // Collect newly ready keys (BTreeMap iterates in sorted key order).
        let ready_keys: Vec<ReplayTurnKey> = {
            let predecessors = &self.predecessors;
            let barrier: &RootBarrierState = state;
            barrier
                .pending
                .keys()
                .filter(|k| {
                    predecessors
                        .get(*k)
                        .map(|preds| preds.iter().all(|p| barrier.contains_completed(p)))
                        .unwrap_or(true)
                })
                .cloned()
                .collect()
        };
        for k in ready_keys {
            state.pending.remove(&k);
            self.released.push(k);
        }
        // Going fully idle starts a fresh idle interval (Python lines 291-293):
        // reset the expired flag so a later `root_idle_cap_expired` check does
        // not report a stale cap consumption from before this completion. The
        // matching `_arm_root_idle_watchdog` timer call has no analogue here
        // (see the struct doc).
        if state.in_flight == 0 {
            state.idle_cap_expired = false;
        }
    }

    /// Discard completed runtime state when a recycled tree drains.
    pub fn close_root(&mut self, root_id: &str) {
        self.roots.remove(root_id);
    }

    /// Seed exact pre-resume history before any turn can be submitted.
    ///
    /// Errors if the root already has retained dispatches, or if a boundary
    /// carries a negative `next_turn_index`.
    pub fn seed_completed_prefixes(
        &mut self,
        root_id: &str,
        boundaries: &[ReplayResumeBoundary],
    ) -> Result<(), ReplayGateError> {
        let state = self.roots.entry(root_id.to_string()).or_default();
        if !state.pending.is_empty() {
            return Err(ReplayGateError::SeedAfterDispatch {
                root_id: root_id.to_string(),
            });
        }
        for boundary in boundaries {
            if boundary.next_turn_index < 0 {
                return Err(ReplayGateError::NegativeBoundaryIndex {
                    conversation_id: boundary.conversation_id.clone(),
                });
            }
            if boundary.next_turn_index > 0 {
                let next = state
                    .completed_prefixes
                    .entry(boundary.conversation_id.clone())
                    .or_insert(0);
                *next = (*next).max(boundary.next_turn_index);
            }
        }
        Ok(())
    }

    /// Return the contiguous completed prefix of every replay stream, sorted by
    /// conversation id. Errors if any conversation's history has a hole.
    pub fn completed_prefixes(
        &self,
        root_id: &str,
    ) -> Result<Vec<ReplayResumeBoundary>, ReplayGateError> {
        let state = match self.roots.get(root_id) {
            Some(state) => state,
            None => return Ok(Vec::new()),
        };
        // Sparse completions are ordered by stream and turn. Extend each
        // inherited frontier without enumerating its historical requests.
        let mut next_turn = state.completed_prefixes.clone();
        for key in &state.completed {
            let next = next_turn.entry(key.conversation_id.clone()).or_insert(0);
            if key.turn_index > *next {
                return Err(ReplayGateError::NonContiguousPrefix {
                    root_id: root_id.to_string(),
                    conversation_id: key.conversation_id.clone(),
                });
            }
            *next = (*next).max(key.turn_index + 1);
        }
        Ok(next_turn
            .into_iter()
            .map(|(conversation_id, next_turn_index)| ReplayResumeBoundary {
                conversation_id,
                next_turn_index,
            })
            .collect())
    }

    /// Return barrier-retained turns for one root, sorted by [`crate::agentx::replay_dependencies::ReplayTurnKey`].
    pub fn pending_turns(&self, root_id: &str) -> Vec<ReplayTurn> {
        match self.roots.get(root_id) {
            Some(state) => state.pending.values().cloned().collect(),
            None => Vec::new(),
        }
    }

    /// Return all barrier-retained turns grouped by runtime root id. Roots with
    /// no retained turns are omitted (mirrors the Python dict comprehension guard).
    pub fn pending_turns_by_root(&self) -> BTreeMap<String, Vec<ReplayTurn>> {
        self.roots
            .iter()
            .filter(|(_, state)| !state.pending.is_empty())
            .map(|(root_id, state)| (root_id.clone(), state.pending.values().cloned().collect()))
            .collect()
    }

    /// The ordered log of released (issued) keys.
    pub fn released(&self) -> &[ReplayTurnKey] {
        &self.released
    }

    /// A turn is ready iff all recorded predecessors are in the root's completed
    /// set (Python `_ready`). Absent predecessor entry => no predecessors.
    fn ready(&self, root_id: &str, key: &ReplayTurnKey) -> bool {
        let preds = match self.predecessors.get(key) {
            Some(preds) => preds,
            None => return true,
        };
        match self.roots.get(root_id) {
            Some(state) => preds.iter().all(|p| state.contains_completed(p)),
            None => preds.is_empty(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(conv: &str, ti: i64) -> ReplayTurnKey {
        ReplayTurnKey {
            conversation_id: conv.into(),
            turn_index: ti,
        }
    }

    /// Predecessor map used across the unit tests: B0<-A0, C0<-{A1,B0}.
    fn preds() -> BTreeMap<ReplayTurnKey, Vec<ReplayTurnKey>> {
        let mut m = BTreeMap::new();
        m.insert(key("A", 0), vec![]);
        m.insert(key("A", 1), vec![]);
        m.insert(key("B", 0), vec![key("A", 0)]);
        m.insert(key("C", 0), vec![key("A", 1), key("B", 0)]);
        m
    }

    #[test]
    fn observe_issued_and_complete_track_in_flight() {
        let mut gate = ReplayGate::with_idle_cap(preds(), Some(30.0));
        gate.activate();
        assert_eq!(gate.root_idle_gap_cap_seconds(), Some(30.0));

        // A fresh, never-observed root counts as idle (Python's default
        // in_flight == 0 on a freshly-constructed _RootBarrierState).
        assert!(gate.root_is_idle("R"));

        gate.observe_issued("R");
        gate.observe_issued("R");
        assert!(
            !gate.root_is_idle("R"),
            "two in-flight requests -> not idle"
        );

        gate.complete("R", key("A", 0));
        assert!(!gate.root_is_idle("R"), "one still in flight");

        gate.complete("R", key("A", 1));
        assert!(gate.root_is_idle("R"), "both requests completed -> idle");
    }

    #[test]
    fn idle_cap_expired_clears_on_issue_and_on_going_idle() {
        let mut gate = ReplayGate::with_idle_cap(preds(), Some(10.0));
        gate.activate();
        gate.observe_issued("R");
        gate.complete("R", key("A", 0));
        assert!(gate.root_is_idle("R"));

        // Simulate a live watchdog's timer firing while idle.
        gate.mark_idle_cap_expired("R");
        assert!(gate.root_idle_cap_expired("R"));
        assert!(gate.needs_idle_rearm("R"));

        // A new request reaching the wire clears the expired flag.
        gate.observe_issued("R");
        assert!(!gate.root_idle_cap_expired("R"));
        assert!(!gate.needs_idle_rearm("R"), "in flight -> no rearm needed");

        // Completing back to idle starts a fresh interval (flag reset).
        gate.mark_idle_cap_expired("R");
        gate.complete("R", key("A", 1));
        assert!(!gate.root_idle_cap_expired("R"));
    }

    #[test]
    fn needs_idle_watchdog_arm_false_for_unregistered_root() {
        let gate = ReplayGate::with_idle_cap(preds(), Some(10.0));
        // Unlike `root_is_idle`'s `is_none_or`-true default, an unknown root
        // cannot need a watchdog arm: `is_some_and` reports `false` when no
        // entry exists at all, so a caller never arms a watchdog for a tree
        // it has not yet observed.
        assert!(!gate.needs_idle_watchdog_arm("unknown"));
    }

    #[test]
    fn observe_idle_root_registers_idle_root_needing_arm() {
        let mut gate = ReplayGate::with_idle_cap(preds(), Some(10.0));
        gate.activate();
        gate.observe_idle_root("R");
        assert!(gate.root_is_idle("R"));
        assert!(gate.needs_idle_watchdog_arm("R"));
    }

    #[test]
    fn mark_idle_watchdog_armed_dedups_further_arm_requests() {
        let mut gate = ReplayGate::with_idle_cap(preds(), Some(10.0));
        gate.activate();
        gate.observe_idle_root("R");
        gate.mark_idle_watchdog_armed("R");
        assert!(
            !gate.needs_idle_watchdog_arm("R"),
            "already-outstanding watchdog must not be re-armed"
        );
    }

    #[test]
    fn grouped_completion_reenforces_only_an_expired_idle_unwatched_root() {
        let mut gate = ReplayGate::with_idle_cap(preds(), Some(10.0));
        gate.activate();
        gate.observe_idle_root("R");
        assert!(!gate.needs_idle_cap_enforcement("R"));
        gate.mark_idle_cap_expired("R");
        assert!(gate.needs_idle_cap_enforcement("R"));
        assert_eq!(gate.root_in_flight("R"), Some(0));

        let generation = gate.mark_idle_watchdog_armed("R");
        assert!(gate.idle_watchdog_is_armed("R"));
        assert!(!gate.needs_idle_cap_enforcement("R"));
        assert!(gate.fire_idle_watchdog("R", generation));
        assert!(gate.needs_idle_cap_enforcement("R"));

        gate.observe_issued("R");
        assert_eq!(gate.root_in_flight("R"), Some(1));
        assert!(!gate.needs_idle_cap_enforcement("R"));
        gate.close_root("R");
        assert_eq!(gate.root_in_flight("R"), None);
        assert!(!gate.needs_idle_cap_enforcement("R"));
    }

    #[test]
    fn stale_watchdog_generation_cannot_clear_a_rearmed_watchdog() {
        let mut gate = ReplayGate::with_idle_cap(preds(), Some(10.0));
        gate.activate();
        gate.observe_idle_root("R");
        let old_generation = gate.mark_idle_watchdog_armed("R");

        // Issuing cancels the old watchdog; completion begins a new idle interval.
        gate.observe_issued("R");
        gate.complete("R", key("A", 0));
        let current_generation = gate.mark_idle_watchdog_armed("R");
        assert_ne!(old_generation, current_generation);

        assert!(
            !gate.fire_idle_watchdog("R", old_generation),
            "an obsolete timer must not affect the new idle interval"
        );
        assert!(
            !gate.needs_idle_watchdog_arm("R"),
            "the current watchdog remains armed after an obsolete timer fires"
        );
        assert!(!gate.root_idle_cap_expired("R"));
        assert!(gate.fire_idle_watchdog("R", current_generation));
        gate.mark_idle_cap_expired("R");
        assert!(gate.root_idle_cap_expired("R"));
    }

    #[test]
    fn observe_issued_resets_watchdog_armed() {
        let mut gate = ReplayGate::with_idle_cap(preds(), Some(10.0));
        gate.activate();
        gate.observe_idle_root("R");
        gate.mark_idle_watchdog_armed("R");
        assert!(!gate.needs_idle_watchdog_arm("R"));

        // A request reaching the wire lets the watchdog re-arm on the next
        // idle transition, mirroring Python's `observe_issued` clearing
        // `state.idle_watchdog`.
        gate.observe_issued("R");
        assert!(!gate.root_is_idle("R"), "in-flight request -> not idle");
        gate.complete("R", key("A", 0));
        assert!(gate.root_is_idle("R"));
        assert!(
            gate.needs_idle_watchdog_arm("R"),
            "watchdog_armed reset by observe_issued -> re-arm allowed once idle again"
        );
    }

    #[test]
    fn watchdog_arm_methods_are_noops_for_unregistered_root() {
        let mut gate = ReplayGate::with_idle_cap(preds(), Some(10.0));
        gate.activate();
        // Neither call should panic, nor should it create a spurious entry
        // that then reports as idle-and-needing-arm.
        assert_eq!(gate.mark_idle_watchdog_armed("unknown"), 0);
        assert!(!gate.fire_idle_watchdog("unknown", 0));
        // Both methods use `get_mut`, never `entry(..).or_default()`, so a
        // no-op call must not fabricate a root entry; if it had, this would
        // flip to `true` (fresh entry == idle, unarmed).
        assert!(!gate.needs_idle_watchdog_arm("unknown"));
    }

    #[test]
    fn no_idle_cap_configured_leaves_gap_cap_absent() {
        let gate = ReplayGate::new(preds());
        assert_eq!(gate.root_idle_gap_cap_seconds(), None);
    }

    #[test]
    fn barrier_releases_in_sorted_order_when_frontier_completes() {
        let mut gate = ReplayGate::new(preds());
        gate.activate();
        gate.submit(ReplayTurn::new("R", "A", 0)).unwrap(); // ready -> issue
        gate.submit(ReplayTurn::new("R", "B", 0)).unwrap(); // retained
        gate.submit(ReplayTurn::new("R", "C", 0)).unwrap(); // retained
        gate.submit(ReplayTurn::new("R", "A", 1)).unwrap(); // ready -> issue
        assert_eq!(gate.released(), &[key("A", 0), key("A", 1)]);

        gate.complete("R", key("A", 0)); // releases B0
        gate.complete("R", key("A", 1)); // C0 still needs B0 completion
        gate.complete("R", key("B", 0)); // releases C0
        assert_eq!(
            gate.released(),
            &[key("A", 0), key("A", 1), key("B", 0), key("C", 0)]
        );
        assert!(gate.pending_turns("R").is_empty());
    }

    #[test]
    fn inherited_history_storage_is_bounded_by_stream_count() {
        let mut gate = ReplayGate::new(BTreeMap::new());
        gate.seed_completed_prefixes(
            "R",
            &[
                ReplayResumeBoundary {
                    conversation_id: "A".into(),
                    next_turn_index: 1_000_000_000,
                },
                ReplayResumeBoundary {
                    conversation_id: "A".into(),
                    next_turn_index: 2,
                },
                ReplayResumeBoundary {
                    conversation_id: "empty".into(),
                    next_turn_index: 0,
                },
            ],
        )
        .unwrap();
        let state = &gate.roots["R"];
        assert_eq!(state.completed_prefixes.len(), 1);
        assert!(state.completed.is_empty());
        assert!(state.contains_completed(&key("A", 999_999_999)));
        assert!(!state.contains_completed(&key("A", 1_000_000_000)));
        assert!(!state.contains_completed(&key("A", -1)));
        assert_eq!(
            gate.completed_prefixes("R").unwrap()[0].next_turn_index,
            1_000_000_000
        );
    }

    #[test]
    fn compact_prefixes_match_expanded_history_with_sparse_completions() {
        fn expanded_prefixes(
            completed: &BTreeSet<ReplayTurnKey>,
        ) -> Result<Vec<ReplayResumeBoundary>, ReplayGateError> {
            let mut next_turn = BTreeMap::<String, i64>::new();
            for item in completed {
                let next = next_turn.entry(item.conversation_id.clone()).or_insert(0);
                *next = (*next).max(item.turn_index + 1);
            }
            for (conversation_id, &next) in &next_turn {
                if (0..next).any(|index| !completed.contains(&key(conversation_id, index))) {
                    return Err(ReplayGateError::NonContiguousPrefix {
                        root_id: "R".into(),
                        conversation_id: conversation_id.clone(),
                    });
                }
            }
            Ok(next_turn
                .into_iter()
                .map(|(conversation_id, next_turn_index)| ReplayResumeBoundary {
                    conversation_id,
                    next_turn_index,
                })
                .collect())
        }

        for a_prefix in 0..5 {
            for b_prefix in 0..4 {
                for paused in [false, true] {
                    let mut compact = ReplayGate::new(preds());
                    let mut expanded = ReplayGate::new(preds());
                    let boundaries = [
                        ReplayResumeBoundary {
                            conversation_id: "A".into(),
                            next_turn_index: a_prefix,
                        },
                        ReplayResumeBoundary {
                            conversation_id: "B".into(),
                            next_turn_index: b_prefix,
                        },
                    ];
                    compact.seed_completed_prefixes("R", &boundaries).unwrap();
                    let state = expanded.roots.entry("R".into()).or_default();
                    for boundary in &boundaries {
                        for index in 0..boundary.next_turn_index {
                            state
                                .completed
                                .insert(key(&boundary.conversation_id, index));
                        }
                    }
                    compact.activate();
                    expanded.activate();
                    if paused {
                        compact.pause_releases();
                        expanded.pause_releases();
                    }
                    for (conversation, index) in [("B", 0), ("C", 0), ("A", 1)] {
                        assert_eq!(
                            compact.submit(ReplayTurn::new("R", conversation, index)),
                            expanded.submit(ReplayTurn::new("R", conversation, index))
                        );
                    }
                    for item in [
                        key("C", -1),
                        key("A", 3),
                        key("A", 0),
                        key("B", 2),
                        key("A", 1),
                        key("B", 0),
                        key("B", 1),
                        key("A", 2),
                        key("C", 0),
                    ] {
                        compact.complete("R", item.clone());
                        expanded.complete("R", item);
                        assert_eq!(compact.released(), expanded.released());
                        assert_eq!(compact.pending_turns("R"), expanded.pending_turns("R"));
                        assert_eq!(
                            compact.completed_prefixes("R"),
                            expanded_prefixes(&expanded.roots["R"].completed)
                        );
                        assert_eq!(compact.root_is_idle("R"), expanded.root_is_idle("R"));
                    }
                }
            }
        }
    }

    #[test]
    fn pause_retains_newly_ready_and_seed_marks_prefix() {
        let mut gate = ReplayGate::new(preds());
        gate.activate();

        // Seeding a resume prefix marks the 0..next range completed.
        gate.seed_completed_prefixes(
            "R2",
            &[ReplayResumeBoundary {
                conversation_id: "D".into(),
                next_turn_index: 2,
            }],
        )
        .unwrap();
        assert_eq!(
            gate.completed_prefixes("R2").unwrap(),
            vec![ReplayResumeBoundary {
                conversation_id: "D".into(),
                next_turn_index: 2,
            }]
        );

        // Under pause, a ready turn is retained and completion releases nothing.
        gate.pause_releases();
        gate.submit(ReplayTurn::new("R", "A", 0)).unwrap(); // ready but paused
        gate.submit(ReplayTurn::new("R", "B", 0)).unwrap();
        gate.complete("R", key("A", 0));
        assert!(gate.released().is_empty());
        assert_eq!(
            gate.pending_turns_by_root().get("R").unwrap(),
            &vec![ReplayTurn::new("R", "A", 0), ReplayTurn::new("R", "B", 0)]
        );
    }

    #[test]
    fn duplicate_pending_and_negative_boundary_error() {
        let mut gate = ReplayGate::new(preds());
        gate.activate();
        gate.submit(ReplayTurn::new("R", "B", 0)).unwrap();
        assert!(matches!(
            gate.submit(ReplayTurn::new("R", "B", 0)),
            Err(ReplayGateError::DuplicatePending { .. })
        ));

        assert!(matches!(
            gate.seed_completed_prefixes(
                "R3",
                &[ReplayResumeBoundary {
                    conversation_id: "X".into(),
                    next_turn_index: -1,
                }],
            ),
            Err(ReplayGateError::NegativeBoundaryIndex { .. })
        ));
    }

    #[test]
    fn seed_after_dispatch_errors_and_before_active_issues_eagerly() {
        let mut gate = ReplayGate::new(preds());
        // Before activation, submit issues immediately regardless of predecessors.
        gate.submit(ReplayTurn::new("R", "C", 0)).unwrap();
        assert_eq!(gate.released(), &[key("C", 0)]);

        gate.activate();
        gate.submit(ReplayTurn::new("R", "B", 0)).unwrap(); // retained
        assert!(matches!(
            gate.seed_completed_prefixes("R", &[]),
            Err(ReplayGateError::SeedAfterDispatch { .. })
        ));
    }
}
