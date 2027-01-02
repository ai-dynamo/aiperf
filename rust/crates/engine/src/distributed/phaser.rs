// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Monotonic phaser control plane.
//!
//! A phaser is a monotonic generation counter the controller increments as the
//! benchmark progresses and broadcasts to all worker groups with replay on attach. It
//! carries synchronized start, dataset availability, phase transitions, and
//! completion.
//!
//! Monotonic + replay-on-attach ⇒ a late-joining worker group reads "current generation = G"
//! atomically, then follows live events without missing a transition. Consumers
//! gate on `generation >= threshold`, never equality, so cyclic progressions
//! cannot suffer ABA.

use std::collections::{BTreeMap, VecDeque};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;
use std::time::Duration;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use super::broadcast::{Broadcast, BroadcastEvent, Subscription};

/// Meaning carried by one monotonic generation step.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum PhaseTransition {
    /// Begin the benchmark after readiness gates (or explicit barrier-free START).
    Started,
    /// Dataset shards `[0, k)` are available to pull.
    ShardsAvailable(u64),
    /// A benchmark phase boundary (e.g. `"warmup"` → `"profiling"` → `"drain"`).
    PhaseAdvance(String),
    /// One controller-owned lifecycle quorum completed, not terminal stream closure.
    GateCompleted(GateId),
    /// Terminal: the run is complete; no further generations follow.
    Done,
}

impl PhaseTransition {
    /// The named phase when this transition is a [`Self::PhaseAdvance`].
    pub fn phase_name(&self) -> Option<&str> {
        match self {
            Self::PhaseAdvance(name) => Some(name.as_str()),
            _ => None,
        }
    }
}

/// One phaser step: a monotonic `generation` and what it signals.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PhaseEvent {
    /// Monotonic generation (starts at 0 = "not started"; the first `advance` is 1).
    pub generation: u64,
    /// What this generation means.
    pub transition: PhaseTransition,
}

/// Stable identity of one controller-opened planned-membership gate. The
/// controller keys gates by planned phase ordinal/stage, so a gate's identity
/// means the same thing to every worker group. Gates are opened by the
/// controller only: worker-group arrivals reference an already-opened gate and
/// cannot mint one, so the gate set is bounded by the run's planned phases.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct GateId(pub u64);

/// Reserved lifecycle identity; ordinary phase ordinals must remain below it.
pub(crate) const PROCESS_FINALIZED_GATE_ID: GateId = GateId(u64::MAX);

/// Why a planned member was excused from this run's open gates after START.
/// Mirrors the controller's existing liveness/cancel-termination exclusion
/// causes; excusal before START is rejected (every planned member is required).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MemberExcusal {
    /// The credit issuer's liveness sweep evicted the member for silence.
    Liveness,
    /// The member failed to acknowledge cancellation and was terminated.
    CancelTermination,
    /// The completion-stall watchdog excused the member after all credits
    /// completed: its folded-record count stopped advancing and it never
    /// shipped its end-of-run deliveries. This is a degraded finalize, not a
    /// liveness loss.
    CompletionStall,
}

/// The committed outcome of one gate arrival. Duplicate arrivals re-ack the
/// committed state and never count twice.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GateArrival {
    /// Whether this call newly recorded the member (`false` = idempotent re-ack
    /// of an already-committed arrival).
    pub newly_counted: bool,
    /// `true` only when THIS call first covered the gate's membership — the
    /// controller's cue to run any pre-publication hooks and then
    /// [`Phaser::complete_gate`]. Duplicate and later arrivals report `false`,
    /// so a hook guarded on `ready` runs at most once per gate.
    pub ready: bool,
    /// The gate's cached completion generation, once published.
    pub completed_generation: Option<u64>,
}

/// Why a gate arrival was rejected. Rejections are acknowledged to the caller
/// (they are not retryable transport failures) and never count toward any gate.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error, Serialize, Deserialize)]
pub enum GateArrivalRejection {
    /// The phaser has no planned membership, so no gate can accept arrivals.
    #[error("phaser has no planned membership")]
    NoPlannedMembership,
    /// The member is outside the frozen planned membership `0..planned`.
    #[error("arrival from unplanned member {member} (planned membership is 0..{planned})")]
    UnplannedMember {
        /// The member that tried to arrive.
        member: u32,
        /// The frozen planned member count.
        planned: u32,
    },
    /// Gates are controller-opened; the referenced gate was never opened.
    #[error("arrival at unknown gate {}", gate.0)]
    UnknownGate {
        /// The gate the arrival referenced.
        gate: GateId,
    },
    /// Excusal is absorbing: a member excused after START owes open gates
    /// nothing, and a later arrival from it is refused, not merged.
    #[error("arrival from member {member} already excused from this run's gates")]
    MemberExcused {
        /// The excused member.
        member: u32,
    },
    /// The phaser finalized (run aborted/completed) with the gate still open; a
    /// new arrival can never complete it.
    #[error("phaser finalized with gate {} still open", gate.0)]
    PhaserFinalized {
        /// The still-open gate.
        gate: GateId,
    },
    /// The deferred gate is controller-owned. Wire arrivals cannot bypass
    /// phase hooks or committed process-terminal writer evidence.
    #[error("gate {} is controller-owned; wire arrivals cannot consume its readiness", gate.0)]
    HookedGate {
        /// The controller-owned gate.
        gate: GateId,
    },
}

/// Why a gate could not be opened.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GateOpenError {
    /// Gate opening requires the frozen planned membership.
    #[error("phaser has no planned membership")]
    NoPlannedMembership,
    /// The gate id is already open with a different completion transition or
    /// publication mode.
    #[error("gate {} is already open with a different completion transition or mode", gate.0)]
    ConflictingTransition {
        /// The conflicting gate.
        gate: GateId,
    },
}

/// Why a member excusal was refused.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum GateExcusalError {
    /// Excusal requires the frozen planned membership.
    #[error("phaser has no planned membership")]
    NoPlannedMembership,
    /// The member is outside the frozen planned membership.
    #[error("cannot excuse unplanned member {member}")]
    UnplannedMember {
        /// The member that could not be excused.
        member: u32,
    },
    /// Before START every planned member is required; no eviction excusal
    /// applies. A missing planned member must fail the run, not be excused.
    #[error("member excusal requires START; pre-START gates require every planned member")]
    ExcusalRequiresStart,
}

/// Point-in-time gate state for diagnostics and tests.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateStatus {
    /// Planned members whose arrivals the gate has recorded.
    pub arrived: u32,
    /// Whether the gate's membership is covered (deferred gates may be ready
    /// but not yet published).
    pub ready: bool,
    /// The cached completion generation, once published.
    pub completed: Option<u64>,
}

/// The outcome of excusing one member after START.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GateExcusalOutcome {
    /// Whether this call newly excused the member (`false` = already excused;
    /// first cause stands).
    pub newly_excused: bool,
    /// Deferred gates this excusal newly made ready, with their registered
    /// completion transitions, in gate-id order. The controller runs each
    /// gate's pre-publication hook, then [`Phaser::complete_gate`]s it. Auto
    /// gates publish inline and are not listed.
    pub ready_gates: Vec<(GateId, PhaseTransition)>,
}

/// One controller-opened gate: the planned members arrived so far, the
/// transition published on completion, and the cached completion generation.
struct GateState {
    on_complete: PhaseTransition,
    /// Deferred gates hold at `ready` on coverage until the controller runs its
    /// pre-publication hooks and calls [`Phaser::complete_gate`]; auto gates
    /// publish on coverage.
    deferred: bool,
    /// Set once the non-excused planned membership is fully covered.
    ready: bool,
    arrived: std::collections::BTreeSet<u32>,
    completed: Option<u64>,
}

/// Producer-side phaser with shared broadcast and generation state.
#[derive(Clone)]
pub struct Phaser {
    broadcast: Broadcast<PhaseEvent>,
    state: Arc<Mutex<PhaserState>>,
}

#[derive(Default)]
struct PhaserState {
    generation: u64,
    finalized: bool,
    /// Set once the `Started` transition publishes; member excusal requires it.
    started: bool,
    /// The frozen planned membership `0..N` that gates count arrivals against —
    /// the planned members, never the smaller, racy joined set.
    planned_members: Option<u32>,
    /// Controller-opened gates by stable identity.
    gates: BTreeMap<GateId, GateState>,
    /// Members excused after START by the controller's liveness/cancel-termination
    /// exclusion. First cause stands.
    excused: BTreeMap<u32, MemberExcusal>,
}

impl Default for Phaser {
    fn default() -> Self {
        Self::new()
    }
}

impl Phaser {
    /// A fresh phaser at generation 0 (not started), without a planned membership:
    /// gate operations fail closed until one is set.
    pub fn new() -> Self {
        Self {
            broadcast: Broadcast::new(),
            state: Arc::new(Mutex::new(PhaserState::default())),
        }
    }

    /// A fresh phaser with the frozen planned membership `0..planned` its gates
    /// count arrivals against.
    pub fn with_planned_membership(planned: u32) -> Self {
        let phaser = Self::new();
        phaser.state.lock().planned_members = Some(planned);
        phaser
    }

    /// The frozen planned member count, when set.
    pub fn planned_membership(&self) -> Option<u32> {
        self.state.lock().planned_members
    }

    /// Whether the `Started` transition has been published.
    pub fn is_started(&self) -> bool {
        self.state.lock().started
    }

    /// Increment the generation and publish in the same producer order. Returns the
    /// published generation, or the terminal generation if already finalized.
    pub fn advance(&self, transition: PhaseTransition) -> u64 {
        let mut state = self.state.lock();
        if !state.finalized {
            self.publish(&mut state, transition);
        }
        state.generation
    }

    fn publish(&self, state: &mut PhaserState, transition: PhaseTransition) {
        // The producer lock covers allocation and append: an atomic counter alone lets
        // another producer publish generation N+1 before N enters the broadcast.
        state.generation += 1;
        state.started |= matches!(transition, PhaseTransition::Started);
        self.broadcast.add(PhaseEvent {
            generation: state.generation,
            transition,
        });
    }

    /// Publish `Done` and seal once. Concurrent finalization or later advances cannot
    /// move the terminal generation or publish an event after it.
    pub fn finalize(&self) {
        let mut state = self.state.lock();
        if !state.finalized {
            self.publish(&mut state, PhaseTransition::Done);
            state.finalized = true;
            self.broadcast.finalize();
        }
    }

    /// The latest published generation (diagnostics; subscribers use replay).
    pub fn current_generation(&self) -> u64 {
        self.state.lock().generation
    }

    /// Read replay and terminal state without attaching another live consumer.
    #[cfg(any(test, feature = "test-util"))]
    pub fn snapshot(&self) -> Vec<BroadcastEvent<PhaseEvent>> {
        self.broadcast.snapshot()
    }

    /// Subscribe a consumer. It receives replay-on-attach: every generation so far
    /// (so it learns the current generation atomically) then the live tail.
    pub fn subscribe(&self) -> PhaserSubscription {
        PhaserSubscription::from_subscription(self.broadcast.attach())
    }

    /// The raw broadcast subscription (replay snapshot + live receiver, split at the
    /// atomic attach seam) — for the velo distribution layer, which ships the replay in
    /// the subscribe response and pushes the live tail to the worker group. In-process callers
    /// use [`Self::subscribe`].
    pub fn attach_raw(&self) -> Subscription<PhaseEvent> {
        self.broadcast.attach()
    }

    /// Open a planned-membership gate that publishes `on_complete` through the
    /// serialized producer path as soon as every non-excused planned member has
    /// arrived. Use for hook-free completions (e.g. dataset readiness).
    pub fn open_gate(
        &self,
        gate: GateId,
        on_complete: PhaseTransition,
    ) -> Result<(), GateOpenError> {
        self.open_gate_with_mode(gate, on_complete, false)
    }

    /// Open a planned-membership gate that holds at *ready* on coverage instead
    /// of publishing: the controller runs its pre-publication hooks (e.g. the
    /// endpoint-control acquire behind a phase `Ready` barrier) and then calls
    /// [`Self::complete_gate`], so the phaser can never publish ahead of those
    /// hooks. The completion transition is registered here, at open.
    pub fn open_gate_deferred(
        &self,
        gate: GateId,
        on_complete: PhaseTransition,
    ) -> Result<(), GateOpenError> {
        self.open_gate_with_mode(gate, on_complete, true)
    }

    /// Open the gate with its publication mode. Opening the same gate with the
    /// same transition and mode is idempotent; any mismatch fails. If the
    /// non-excused planned membership is already fully accounted for at open
    /// (e.g. every member was excused after START), the gate is ready at open —
    /// for a deferred gate the opener should call [`Self::complete_gate`] (a
    /// no-op until ready) after its hooks.
    fn open_gate_with_mode(
        &self,
        gate: GateId,
        on_complete: PhaseTransition,
        deferred: bool,
    ) -> Result<(), GateOpenError> {
        let mut state = self.state.lock();
        let planned = state
            .planned_members
            .ok_or(GateOpenError::NoPlannedMembership)?;
        if let Some(existing) = state.gates.get(&gate) {
            if existing.on_complete == on_complete && existing.deferred == deferred {
                return Ok(());
            }
            return Err(GateOpenError::ConflictingTransition { gate });
        }
        state.gates.insert(
            gate,
            GateState {
                on_complete,
                deferred,
                ready: false,
                arrived: std::collections::BTreeSet::new(),
                completed: None,
            },
        );
        self.cover_gate(&mut state, gate, planned);
        Ok(())
    }

    /// Record one planned member's arrival at one open gate. Idempotent: a
    /// duplicate arrival re-acknowledges the committed state (including the cached
    /// completion generation) without counting twice. Unplanned members, unknown
    /// gates, excused members, and new arrivals after finalization are rejected
    /// without counting.
    pub fn arrive(&self, gate: GateId, member: u32) -> Result<GateArrival, GateArrivalRejection> {
        let mut state = self.state.lock();
        let planned = state
            .planned_members
            .ok_or(GateArrivalRejection::NoPlannedMembership)?;
        if member >= planned {
            return Err(GateArrivalRejection::UnplannedMember { member, planned });
        }
        if state.excused.contains_key(&member) {
            return Err(GateArrivalRejection::MemberExcused { member });
        }
        let finalized = state.finalized;
        let Some(gate_state) = state.gates.get_mut(&gate) else {
            return Err(GateArrivalRejection::UnknownGate { gate });
        };
        if let Some(generation) = gate_state.completed {
            // Cached completion: a duplicate re-ack, or a late arrival that no
            // longer changes anything. The set still records it for observability.
            // `ready` stays false: the controller's hook guard must not fire twice.
            let newly_counted = gate_state.arrived.insert(member);
            return Ok(GateArrival {
                newly_counted,
                ready: false,
                completed_generation: Some(generation),
            });
        }
        if finalized {
            // A committed arrival re-acks, but the gate can never complete now.
            if gate_state.arrived.contains(&member) {
                return Ok(GateArrival {
                    newly_counted: false,
                    ready: false,
                    completed_generation: None,
                });
            }
            return Err(GateArrivalRejection::PhaserFinalized { gate });
        }
        let newly_counted = gate_state.arrived.insert(member);
        let (ready, completed_generation) = self.cover_gate(&mut state, gate, planned);
        Ok(GateArrival {
            newly_counted,
            ready,
            completed_generation,
        })
    }

    /// Publish a covered deferred gate, returning the cached completion
    /// generation. The only publication path for a deferred gate — the phaser
    /// itself never publishes one — so controller pre-publication hooks always
    /// run first. Idempotent: `None` while the gate is not ready (or the phaser
    /// is finalized), the cached generation once published.
    pub fn complete_gate(&self, gate: GateId) -> Option<u64> {
        let mut state = self.state.lock();
        let finalized = state.finalized;
        let gate_state = state.gates.get_mut(&gate)?;
        if let Some(generation) = gate_state.completed {
            return Some(generation);
        }
        if !gate_state.ready || finalized {
            return None;
        }
        let transition = gate_state.on_complete.clone();
        self.publish(&mut state, transition);
        let generation = state.generation;
        state.gates.get_mut(&gate)?.completed = Some(generation);
        Some(generation)
    }

    /// Excuse a planned member from this run's open gates after START — the
    /// controller's liveness eviction or cancel-termination exclusion. Open auto
    /// gates the member was holding complete inline; deferred gates become ready
    /// and are returned for the controller's hook-then-complete ordering, so no
    /// open gate deadlocks on the excused member. The excusal is observable
    /// through [`Self::excused_members`]. Before START every planned member is
    /// required and excusal is rejected. First cause stands; a repeated excusal
    /// reports `newly_excused: false`.
    pub fn exclude_member(
        &self,
        member: u32,
        cause: MemberExcusal,
    ) -> Result<GateExcusalOutcome, GateExcusalError> {
        let mut state = self.state.lock();
        let planned = state
            .planned_members
            .ok_or(GateExcusalError::NoPlannedMembership)?;
        if member >= planned {
            return Err(GateExcusalError::UnplannedMember { member });
        }
        if !state.started {
            return Err(GateExcusalError::ExcusalRequiresStart);
        }
        let newly_excused = match state.excused.entry(member) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(cause);
                true
            }
            std::collections::btree_map::Entry::Occupied(_) => false,
        };
        let mut ready_gates = Vec::new();
        if newly_excused && !state.finalized {
            // Deterministic completion order for the gates this excusal releases.
            let open: Vec<GateId> = state
                .gates
                .iter()
                .filter(|(_, gate)| gate.completed.is_none() && !gate.ready)
                .map(|(id, _)| *id)
                .collect();
            for gate in open {
                let (newly_ready, _) = self.cover_gate(&mut state, gate, planned);
                if newly_ready
                    && let Some(gate_state) = state.gates.get(&gate)
                    && gate_state.deferred
                {
                    ready_gates.push((gate, gate_state.on_complete.clone()));
                }
            }
        }
        Ok(GateExcusalOutcome {
            newly_excused,
            ready_gates,
        })
    }

    /// Mark `gate` ready when its arrived members plus excused members cover the
    /// whole planned membership. Auto gates additionally publish their transition
    /// through the serialized producer path and cache the generation. Returns
    /// `(newly_covered, completed_generation)` — `newly_covered` is `true` only on
    /// the call that first covers the gate, so hook guards fire at most once.
    fn cover_gate(
        &self,
        state: &mut PhaserState,
        gate: GateId,
        planned: u32,
    ) -> (bool, Option<u64>) {
        // Read scalar state before the guard's DerefMut borrows the whole guard
        // for the field destructure.
        let finalized = state.finalized;
        let transition = {
            let PhaserState { gates, excused, .. } = &mut *state;
            let Some(gate_state) = gates.get_mut(&gate) else {
                return (false, None);
            };
            if let Some(generation) = gate_state.completed {
                return (false, Some(generation));
            }
            if gate_state.ready {
                return (false, None);
            }
            let covered = (0..planned).all(|member| {
                gate_state.arrived.contains(&member) || excused.contains_key(&member)
            });
            if !covered || finalized {
                return (false, None);
            }
            if gate_state.deferred {
                gate_state.ready = true;
                return (true, None);
            }
            gate_state.on_complete.clone()
        };
        // Auto gate: publish within the same serialized producer lock.
        self.publish(state, transition);
        let generation = state.generation;
        if let Some(gate_state) = state.gates.get_mut(&gate) {
            gate_state.ready = true;
            gate_state.completed = Some(generation);
        }
        (true, Some(generation))
    }

    /// Whether the gate is deferred (hook-owned by the controller's in-process
    /// phase wiring): its readiness may be consumed only by that in-process
    /// arrival path, never by the wire. `None` when the gate is unknown.
    pub fn gate_is_deferred(&self, gate: GateId) -> Option<bool> {
        self.state.lock().gates.get(&gate).map(|gate| gate.deferred)
    }

    /// The point-in-time status of one gate, when it is open (or completed).
    pub fn gate_status(&self, gate: GateId) -> Option<GateStatus> {
        let state = self.state.lock();
        state.gates.get(&gate).map(|gate| GateStatus {
            arrived: gate.arrived.len() as u32,
            ready: gate.ready,
            completed: gate.completed,
        })
    }

    /// The members excused after START so far, with their first-recorded cause.
    pub fn excused_members(&self) -> BTreeMap<u32, MemberExcusal> {
        self.state.lock().excused.clone()
    }

    /// The number of controller-opened gates (bounded by the run's planned
    /// gates; worker groups cannot mint them).
    pub fn gate_count(&self) -> usize {
        self.state.lock().gates.len()
    }

    /// The bounded snapshot suffix the velo recovery pull serves: events with
    /// generation past `after_generation`, at most `max_events`, with the terminal
    /// marker only when the whole suffix fit — a truncated snapshot never claims
    /// finality early. Registers no live consumer.
    pub fn snapshot_events_after(
        &self,
        after_generation: u64,
        max_events: usize,
    ) -> Vec<BroadcastEvent<PhaseEvent>> {
        self.broadcast
            .snapshot_where(|event| event.generation > after_generation, max_events)
    }
}

/// How much of its bounded retry-until-ack budget one recovery pull may burn.
/// The caller picks from what the worker itself has verified — never from
/// unattested wire text: error replies (including admission refusals) are
/// human-diagnostic only and no caller parses, branches on, or derives retry
/// policy from them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RecoveryPullBudget {
    /// Gap recovery, waiter-tick recovery, or an UNATTESTED terminal inference
    /// (a closed live channel): the stream may still be open, so the pull
    /// retries until its bounded deadline — transient loss rides out, and a
    /// dead control plane fails the pull only when that deadline exhausts.
    Full,
    /// A DELIVERED terminal hint is pending verification: the hint arrived
    /// through the admitted push channel (MAC-verified against the committed
    /// controller session), so the producer already sealed this stream by an
    /// attested act and the pull is a single bounded trial. A fenced-out
    /// caller is refused on that trial and its wait fails within the waiter
    /// tick instead of burning the full dead-controller budget; an unanswered
    /// trial is re-driven by the next tick, up to the consecutive-failure
    /// budget. Single-trial here cannot suppress a legitimate retry: the
    /// attested seal means none exists.
    TerminalVerification,
}

/// One bounded snapshot pull from the producer side of a distributed phaser:
/// given the highest generation the consumer has observed, return the events
/// past it (a [`BroadcastEvent::Finalized`] marker included only when the
/// producer's stream is sealed and fully covered). The puller owns transport
/// retry-until-ack under its own bounded, non-resetting deadline, bounded
/// further by the caller-supplied [`RecoveryPullBudget`]; an `Err` is a bounded
/// failure the caller may retry later, not a terminal state.
pub type RecoveryPull = Box<
    dyn FnMut(
            u64,
            RecoveryPullBudget,
        ) -> Pin<
            Box<dyn Future<Output = anyhow::Result<Vec<BroadcastEvent<PhaseEvent>>>> + Send>,
        > + Send,
>;

/// Loss recovery for a distributed subscription: a bounded snapshot pull plus
/// the tick at which pending waiters re-pull. No pull happens without a pending
/// waiter or an observed generation gap — there is no steady-state polling.
pub struct PhaserRecovery {
    /// The bounded snapshot pull.
    pub pull: RecoveryPull,
    /// How often a pending waiter re-pulls while its threshold is unmet.
    pub tick: Duration,
    /// Consecutive failed pulls that terminate the subscription unhealthy
    /// ([`PhaserSubscription::is_broken`]). Any successful pull — including an
    /// empty suffix from a live-but-slow producer — resets the count, so only a
    /// proven-unreachable control plane (hard death, torn-down host) ends the
    /// wait instead of retrying forever.
    pub max_consecutive_pull_failures: u32,
}

/// Consumer-side view of the phaser: replay then live, tracking the highest generation
/// observed. `await_generation` blocks until the producer reaches a target generation.
pub struct PhaserSubscription {
    sub: Subscription<PhaseEvent>,
    /// Cursor into the replay snapshot.
    cursor: usize,
    /// Highest generation observed so far.
    seen_generation: u64,
    /// Whether START itself was observed; dataset generations do not release START.
    started: bool,
    /// Named phase-advance generations already observed through replay or live events.
    seen_phase_advances: BTreeMap<String, u64>,
    /// Set once the terminal `Finalized` was observed.
    finalized: bool,
    /// Events a recovery pull injected; drained before the live tail so a lost
    /// push is recovered before anything past it is recorded.
    recovered: VecDeque<BroadcastEvent<PhaseEvent>>,
    /// A live hint retained across cancellation while its missing prefix is pulled.
    pending_live: Option<BroadcastEvent<PhaseEvent>>,
    /// Whether the pending terminal hint was DELIVERED through the admitted
    /// push channel (MAC-verified against the committed controller session)
    /// rather than synthesized from a closed live channel. Only a delivered
    /// hint authorizes single-trial verification pulls: it proves the producer
    /// sealed this stream by an attested act, so no legitimate retry exists
    /// that a forged refusal could suppress.
    has_attested_terminal_hint: bool,
    /// The recovery source, when this subscription is distributed.
    recovery: Option<PhaserRecovery>,
    /// Sticky once any pull injected events: from then on, events at or below the
    /// observed generation are delayed duplicates (a pulled event's push arriving
    /// late) and are skipped rather than recorded twice.
    recovered_any: bool,
    /// Set when a gap-triggered pull failed past its deadline or consecutive
    /// waiter-tick pulls exhausted the recovery budget: the subscription is
    /// terminated unhealthy. Distinct from `finalized` (a producer seal) —
    /// waiters fail closed either way, but `broken` never claims a clean end.
    broken: bool,
    /// Consecutive failed recovery pulls; reset by any successful pull.
    consecutive_pull_failures: u32,
}

impl PhaserSubscription {
    /// Wrap a raw broadcast [`Subscription`] (replay + live) as a phaser subscription.
    /// The velo worker group client uses this to reconstruct a subscription from the replay it
    /// received in the subscribe response plus the live channel the push handler feeds.
    pub fn from_subscription(sub: Subscription<PhaseEvent>) -> Self {
        Self {
            sub,
            cursor: 0,
            seen_generation: 0,
            started: false,
            seen_phase_advances: BTreeMap::new(),
            finalized: false,
            recovered: VecDeque::new(),
            pending_live: None,
            has_attested_terminal_hint: false,
            recovery: None,
            recovered_any: false,
            broken: false,
            consecutive_pull_failures: 0,
        }
    }

    /// Install the distributed recovery source (bounded snapshot pull + waiter
    /// tick). Called once by the velo client when it reconstructs the
    /// subscription; in-process subscriptions never install one.
    pub fn install_recovery(&mut self, recovery: PhaserRecovery) {
        self.recovery = Some(recovery);
    }

    /// The waiter re-pull tick, when a recovery source is installed.
    pub fn recovery_tick(&self) -> Option<Duration> {
        self.recovery.as_ref().map(|recovery| recovery.tick)
    }

    /// Whether a gap-triggered recovery pull failed past its deadline and this
    /// subscription is terminated unhealthy (distinct from a clean finalization).
    pub fn is_broken(&self) -> bool {
        self.broken
    }

    /// The highest generation this subscriber has observed (from replay + drained live).
    pub fn seen_generation(&self) -> u64 {
        self.seen_generation
    }

    /// The generation at which this subscriber observed the named phase advance, if any.
    pub fn seen_phase_advance(&self, phase: &str) -> Option<u64> {
        self.seen_phase_advances.get(phase).copied()
    }

    /// One bounded recovery pull: inject any events past the observed generation
    /// ahead of the live tail. Returns whether anything was injected. A no-op
    /// without a recovery source or once finalized. A successful pull — even an
    /// empty suffix — resets the consecutive-failure count; failures accumulate,
    /// and at the recovery source's budget the subscription breaks (a
    /// proven-unreachable control plane ends pending waits instead of retrying
    /// forever).
    pub async fn recover_once(&mut self) -> bool {
        if self.finalized || self.broken {
            return false;
        }
        let Some(recovery) = self.recovery.as_mut() else {
            return false;
        };
        let max_failures = recovery.max_consecutive_pull_failures;
        // While a delivered terminal hint awaits verification, every pull —
        // wherever it is driven from — is a single-trial terminal verification.
        let budget = if self.has_attested_terminal_hint {
            RecoveryPullBudget::TerminalVerification
        } else {
            RecoveryPullBudget::Full
        };
        let pull = &mut recovery.pull;
        match pull(self.seen_generation, budget).await {
            Ok(events) => {
                self.consecutive_pull_failures = 0;
                if events.is_empty() {
                    return false;
                }
                self.recovered_any = true;
                self.recovered.extend(events);
                true
            }
            Err(_) => {
                self.consecutive_pull_failures += 1;
                if self.consecutive_pull_failures >= max_failures {
                    self.broken = true;
                }
                false
            }
        }
    }

    /// One single-trial verification of a DELIVERED (attested) terminal hint
    /// against the authoritative snapshot. Unlike [`Self::recover_once`], the
    /// outcome distinguishes an authoritative "not sealed" answer from an
    /// unanswered trial, because a hint the producer never sealed must fail
    /// closed rather than pend forever on successful empty pulls.
    async fn verify_terminal_hint_once(&mut self) -> TerminalHintVerification {
        let Some(recovery) = self.recovery.as_mut() else {
            return TerminalHintVerification::Unanswered;
        };
        let max_failures = recovery.max_consecutive_pull_failures;
        let pull = &mut recovery.pull;
        match pull(
            self.seen_generation,
            RecoveryPullBudget::TerminalVerification,
        )
        .await
        {
            Ok(events) => {
                self.consecutive_pull_failures = 0;
                if events.is_empty() {
                    // The authoritative snapshot is not sealed: the hint was
                    // premature. Fail closed rather than seal on it.
                    TerminalHintVerification::PrematureHint
                } else {
                    self.recovered_any = true;
                    self.recovered.extend(events);
                    TerminalHintVerification::Verified
                }
            }
            Err(_) => {
                self.consecutive_pull_failures += 1;
                if self.consecutive_pull_failures >= max_failures {
                    self.broken = true;
                }
                TerminalHintVerification::Unanswered
            }
        }
    }

    /// Gap-triggered recovery inside [`Self::next`]: the pull already retried
    /// until its bounded deadline, so a failure here means the control plane is
    /// unrecoverable for this subscription — terminate it (fail closed) rather
    /// than record past the gap and lose the missing transitions.
    async fn recover_once_or_break(&mut self) -> bool {
        if self.recover_once().await {
            return true;
        }
        self.broken = true;
        false
    }

    /// Pull the next phaser event, recovering lost pushes while this consumer
    /// waits. `None` means the authoritative stream is drained or broken.
    pub async fn next(&mut self) -> Option<PhaseEvent> {
        loop {
            match self.next_or_tick().await {
                PendingNext::Event(event) => return event,
                PendingNext::Tick => {}
            }
        }
    }

    /// Consume pushed progress without periodic polling. The host pump owns its
    /// application-waiter count and activates silence recovery only for waiters.
    /// Observed gaps and terminal hints still require authoritative recovery.
    pub(crate) async fn next_push(&mut self) -> Option<PhaseEvent> {
        loop {
            if self.cursor < self.sub.replay.len() {
                let event = self.sub.replay[self.cursor].clone();
                self.cursor += 1;
                if let Some(item) = self.record_or_skip(event) {
                    return Some(item);
                }
                continue;
            }
            match self.drain_recovered() {
                PendingNext::Event(event) => return event,
                PendingNext::Tick => {}
            }
            if self.pending_live.is_none() {
                match self.sub.live.recv().await {
                    Some(event) => {
                        // Every event on this channel passed the push handler's
                        // MAC verification against the committed controller
                        // session, so a delivered Finalized is an ATTESTED
                        // terminal hint — unlike the synthesized one below.
                        self.has_attested_terminal_hint =
                            matches!(event, BroadcastEvent::Finalized);
                        self.pending_live = Some(event);
                    }
                    None => {
                        if self.recovery.is_none() {
                            self.finalized = true;
                            return None;
                        }
                        // A closed channel is silence, not a seal: the
                        // synthesized hint is unattested and keeps full-budget
                        // verification.
                        self.has_attested_terminal_hint = false;
                        self.pending_live = Some(BroadcastEvent::Finalized);
                    }
                }
            }
            let needs_recovery = self.recovery.is_some()
                && match self.pending_live.as_ref() {
                    Some(BroadcastEvent::Item(item)) => {
                        item.generation > self.seen_generation.saturating_add(1)
                    }
                    Some(BroadcastEvent::Finalized) => true,
                    None => false,
                };
            if needs_recovery {
                if self.has_attested_terminal_hint {
                    // The hint is attested: verify it with one bounded trial.
                    match self.verify_terminal_hint_once().await {
                        TerminalHintVerification::Verified => continue,
                        TerminalHintVerification::PrematureHint => {
                            self.broken = true;
                            return None;
                        }
                        TerminalHintVerification::Unanswered => {
                            if self.broken {
                                return None;
                            }
                            // The hint stays pending and the waiter tick
                            // re-drives verification. No post-terminal push can
                            // change this state, so wait for the tick: every
                            // next_push caller is tick-bounded once recovery is
                            // installed (see next_or_tick).
                            return std::future::pending().await;
                        }
                    }
                }
                // Keep the live hint separate from the authoritative prefix.
                // Cancellation during the pull must not put a later generation
                // ahead of missing events, or turn a terminal hint into a seal.
                if !self.recover_once_or_break().await {
                    return None;
                }
                continue;
            }
            if let Some(event) = self.pending_live.take() {
                self.has_attested_terminal_hint = false;
                if let Some(item) = self.record_or_skip(event) {
                    return Some(item);
                }
            }
        }
    }

    fn drain_recovered(&mut self) -> PendingNext {
        if self.finalized || self.broken {
            return PendingNext::Event(None);
        }
        while let Some(event) = self.recovered.pop_front() {
            if let BroadcastEvent::Item(item) = &event
                && item.generation > self.seen_generation.saturating_add(1)
            {
                // A snapshot suffix is authoritative and must be contiguous.
                self.broken = true;
                return PendingNext::Event(None);
            }
            if let Some(item) = self.record_or_skip(event) {
                return PendingNext::Event(Some(item));
            }
            if self.finalized {
                return PendingNext::Event(None);
            }
        }
        PendingNext::Tick
    }

    /// Record one event, or skip it as a delayed duplicate of an already-recovered
    /// generation. Duplicate filtering engages only after a recovery pull, so an
    /// unrecovered subscription's stream passes through verbatim.
    fn record_or_skip(&mut self, event: BroadcastEvent<PhaseEvent>) -> Option<PhaseEvent> {
        match event {
            BroadcastEvent::Item(phase) => {
                if self.recovered_any && phase.generation <= self.seen_generation {
                    return None;
                }
                self.seen_generation = self.seen_generation.max(phase.generation);
                self.started |= matches!(phase.transition, PhaseTransition::Started);
                if let Some(name) = phase.transition.phase_name() {
                    self.seen_phase_advances
                        .entry(name.to_owned())
                        .and_modify(|generation| *generation = (*generation).max(phase.generation))
                        .or_insert(phase.generation);
                }
                Some(phase)
            }
            BroadcastEvent::Finalized => {
                self.finalized = true;
                None
            }
        }
    }

    /// The next event for a pending waiter: the plain stream when no recovery is
    /// installed, else the stream bounded by the waiter tick — each tick runs one
    /// bounded pull so a lost push (including the terminal one) or a silent
    /// post-reconnect channel is recovered while the waiter pends. Live hints
    /// remain owned by the subscription across cancellation of a gap pull.
    async fn next_or_tick(&mut self) -> PendingNext {
        let Some(tick) = self.recovery_tick() else {
            return PendingNext::Event(self.next_push().await);
        };
        match tokio::time::timeout(tick, self.next_push()).await {
            Ok(event) => PendingNext::Event(event),
            Err(_elapsed) => {
                self.recover_once().await;
                self.drain_recovered()
            }
        }
    }

    /// Block until the producer has reached `target` generation (`generation >= target`).
    /// Returns `Ok(())` on reaching it, or `Err` if the stream finalized first (the
    /// producer sealed the phaser before that generation — e.g. an aborted run). Because
    /// generations are monotonic, "reached target" = observing any event with
    /// `generation >= target`; already-passed targets return immediately from replay.
    pub async fn await_generation(&mut self, target: u64) -> Result<(), PhaserClosed> {
        while self.seen_generation < target {
            match self.next_or_tick().await {
                PendingNext::Event(Some(_)) | PendingNext::Tick => {}
                PendingNext::Event(None) => return Err(PhaserClosed),
            }
        }
        Ok(())
    }

    /// Block until the named phase advance has been observed through replay or the live
    /// tail, returning the generation that carried it.
    pub async fn await_phase_advance(&mut self, phase: &str) -> Result<u64, PhaserClosed> {
        loop {
            if let Some(generation) = self.seen_phase_advance(phase) {
                return Ok(generation);
            }
            match self.next_or_tick().await {
                PendingNext::Event(Some(_)) | PendingNext::Tick => {}
                PendingNext::Event(None) => return Err(PhaserClosed),
            }
        }
    }

    /// Await the START transition, independently of earlier readiness generations.
    pub async fn await_started(&mut self) -> Result<(), PhaserClosed> {
        while !self.started {
            match self.next_or_tick().await {
                PendingNext::Event(Some(_)) | PendingNext::Tick => {}
                PendingNext::Event(None) => return Err(PhaserClosed),
            }
        }
        Ok(())
    }
}

/// The outcome of one single-trial verification of a delivered (attested)
/// terminal hint against the authoritative snapshot.
enum TerminalHintVerification {
    /// The sealed suffix was injected; the hint may now be recorded.
    Verified,
    /// The authoritative snapshot is not sealed: the hint was premature, so
    /// the subscription fails closed rather than sealing on it.
    PrematureHint,
    /// No authoritative answer within the trial; the waiter tick re-drives
    /// verification up to the consecutive-failure budget.
    Unanswered,
}

/// One step of a pending waiter's progress: a stream event (or its terminal
/// close), or a recovery tick after which the waiter re-evaluates its target.
enum PendingNext {
    /// A stream event; `None` closes the wait (finalized or broken).
    Event(Option<PhaseEvent>),
    /// The waiter tick fired and a recovery pull ran; re-evaluate the target.
    Tick,
}

/// The phaser was finalized before the awaited generation was reached (an aborted or
/// completed run).
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("phaser finalized before the awaited generation was reached")]
pub struct PhaserClosed;

#[cfg(test)]
#[path = "phaser/recovery_tests.rs"]
mod recovery_tests;

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn generations_are_monotonic_and_carry_transitions() {
        let p = Phaser::new();
        assert_eq!(p.current_generation(), 0);
        assert_eq!(p.advance(PhaseTransition::Started), 1);
        assert_eq!(p.advance(PhaseTransition::ShardsAvailable(10)), 2);
        assert_eq!(
            p.advance(PhaseTransition::PhaseAdvance("profiling".into())),
            3
        );
        assert_eq!(p.current_generation(), 3);

        let mut sub = p.subscribe();
        assert_eq!(
            sub.next().await.unwrap().transition,
            PhaseTransition::Started
        );
        assert_eq!(
            sub.next().await.unwrap().transition,
            PhaseTransition::ShardsAvailable(10)
        );
        assert_eq!(
            sub.next().await.unwrap().transition,
            PhaseTransition::PhaseAdvance("profiling".into())
        );
    }

    #[tokio::test]
    async fn await_generation_returns_from_replay_for_already_passed_targets() {
        let p = Phaser::new();
        p.advance(PhaseTransition::Started);
        p.advance(PhaseTransition::ShardsAvailable(5));
        // A worker group that attaches late still reaches generation 2 immediately (replay).
        let mut sub = p.subscribe();
        sub.await_generation(2)
            .await
            .expect("gen 2 already reached");
        assert!(sub.seen_generation() >= 2);
    }

    #[tokio::test]
    async fn await_generation_blocks_then_wakes_on_live_advance() {
        let p = Phaser::new();
        let mut sub = p.subscribe();
        // Must outlive this call so it can block on `sub` concurrently while
        // the test drives `p.advance` below, then be joined via `waiter.await`.
        let waiter = tokio::spawn(async move {
            sub.await_started().await.expect("started");
            sub.await_generation(3).await.expect("gen 3");
            sub.seen_generation()
        });
        // Not started yet; drive the phaser forward.
        p.advance(PhaseTransition::Started);
        p.advance(PhaseTransition::PhaseAdvance("warmup".into()));
        p.advance(PhaseTransition::PhaseAdvance("profiling".into()));
        assert!(waiter.await.unwrap() >= 3);
    }

    #[tokio::test]
    async fn cyclic_gate_on_ge_never_reuses_a_generation() {
        // Multi-round: never reset; each round is a higher generation. A consumer
        // gating on `>= round*2` advances round by round with no ABA.
        let p = Phaser::new();
        for round in 1..=3u64 {
            p.advance(PhaseTransition::PhaseAdvance(format!(
                "round-{round}-start"
            )));
            p.advance(PhaseTransition::PhaseAdvance(format!("round-{round}-end")));
        }
        let mut sub = p.subscribe();
        for round in 1..=3u64 {
            sub.await_generation(round * 2 - 1)
                .await
                .expect("round start");
            sub.await_generation(round * 2).await.expect("round end");
        }
        assert_eq!(sub.seen_generation(), 6);
    }

    #[test]
    fn concurrent_producers_publish_contiguous_generations() {
        let phaser = Phaser::new();
        let barrier = Arc::new(std::sync::Barrier::new(8));
        std::thread::scope(|scope| {
            for producer in 0..8 {
                let phaser = phaser.clone();
                let barrier = barrier.clone();
                scope.spawn(move || {
                    barrier.wait();
                    for event in 0..256 {
                        phaser.advance(PhaseTransition::PhaseAdvance(format!(
                            "producer-{producer}-{event}"
                        )));
                    }
                });
            }
        });
        phaser.finalize();
        let snapshot = phaser.snapshot();
        assert_eq!(snapshot.len(), 8 * 256 + 2);
        for (index, event) in snapshot[..snapshot.len() - 1].iter().enumerate() {
            let BroadcastEvent::Item(event) = event else {
                panic!("terminal marker preceded a published generation");
            };
            assert_eq!(event.generation, index as u64 + 1);
        }
        assert_eq!(snapshot.last(), Some(&BroadcastEvent::Finalized));
    }

    #[test]
    fn finalization_is_idempotent_and_late_advance_keeps_terminal_generation() {
        let phaser = Phaser::new();
        phaser.advance(PhaseTransition::Started);
        phaser.finalize();
        let terminal = phaser.snapshot();
        phaser.finalize();
        assert_eq!(phaser.advance(PhaseTransition::ShardsAvailable(9)), 2);
        assert_eq!(phaser.current_generation(), 2);
        assert_eq!(phaser.snapshot(), terminal);
    }

    #[tokio::test]
    async fn readiness_and_abort_do_not_release_start() {
        let phaser = Phaser::new();
        phaser.advance(PhaseTransition::ShardsAvailable(4));
        phaser.finalize();
        assert_eq!(phaser.subscribe().await_started().await, Err(PhaserClosed));
    }

    #[tokio::test]
    async fn start_after_readiness_is_replayed_and_remembered() {
        let phaser = Phaser::new();
        phaser.advance(PhaseTransition::ShardsAvailable(4));
        phaser.advance(PhaseTransition::Started);
        let mut subscription = phaser.subscribe();
        subscription.await_started().await.expect("START replayed");
        assert_eq!(subscription.seen_generation(), 2);
        subscription
            .await_started()
            .await
            .expect("START remembered");
    }

    #[tokio::test]
    async fn replayed_phase_cannot_regress_a_named_threshold() {
        let (sender, live) = tokio::sync::mpsc::unbounded_channel();
        let mut subscription = PhaserSubscription::from_subscription(Subscription {
            replay: vec![BroadcastEvent::Item(PhaseEvent {
                generation: 3,
                transition: PhaseTransition::PhaseAdvance("profiling".into()),
            })],
            live,
        });
        subscription.next().await.expect("newest phase");
        sender
            .send(BroadcastEvent::Item(PhaseEvent {
                generation: 1,
                transition: PhaseTransition::PhaseAdvance("profiling".into()),
            }))
            .expect("receiver alive");
        subscription.next().await.expect("replayed phase");
        assert_eq!(subscription.seen_generation(), 3);
        assert_eq!(subscription.seen_phase_advance("profiling"), Some(3));
    }

    #[tokio::test]
    async fn await_after_finalize_errors_if_target_never_reached() {
        let p = Phaser::new();
        p.advance(PhaseTransition::Started); // generation 1
        p.finalize(); // advance(Done)=2, then seal
        let mut sub = p.subscribe();
        // Generation 2 (Done) was reached, so awaiting 2 is fine...
        sub.await_generation(2)
            .await
            .expect("reached Done generation");
        // ...but a target beyond the sealed stream errors.
        let mut sub2 = p.subscribe();
        assert!(sub2.await_generation(99).await.is_err());
    }

    /// An in-process stand-in for the velo snapshot pull: serves the real
    /// producer's bounded suffix.
    fn scripted_pull(server: Phaser) -> RecoveryPull {
        Box::new(move |after_generation, _budget| {
            let server = server.clone();
            Box::pin(async move { Ok(server.snapshot_events_after(after_generation, 4096)) })
        })
    }

    #[test]
    fn gate_completion_publishes_once_and_caches_generation() {
        let phaser = Phaser::with_planned_membership(2);
        phaser
            .open_gate(GateId(0), PhaseTransition::PhaseAdvance("warmup".into()))
            .expect("open");
        let first = phaser.arrive(GateId(0), 0).expect("arrive 0");
        assert!(first.newly_counted);
        assert!(!first.ready);
        assert_eq!(first.completed_generation, None);
        let second = phaser.arrive(GateId(0), 1).expect("arrive 1");
        assert!(second.newly_counted);
        assert!(second.ready, "the covering arrival reports ready once");
        assert_eq!(second.completed_generation, Some(1));
        // A duplicate re-acks the cached completion without counting or re-firing.
        let dup = phaser.arrive(GateId(0), 1).expect("duplicate re-ack");
        assert!(!dup.newly_counted);
        assert!(!dup.ready);
        assert_eq!(dup.completed_generation, Some(1));
        assert_eq!(phaser.current_generation(), 1, "completion published once");
        let status = phaser.gate_status(GateId(0)).expect("status");
        assert_eq!(status.arrived, 2);
        assert!(status.ready);
        assert_eq!(status.completed, Some(1));
        let snapshot = phaser.snapshot();
        assert!(matches!(&snapshot[0], BroadcastEvent::Item(event)
                if event.generation == 1
                    && event.transition == PhaseTransition::PhaseAdvance("warmup".into())));
    }

    #[test]
    fn unplanned_unknown_and_finalized_arrivals_are_rejected_without_counting() {
        let phaser = Phaser::with_planned_membership(2);
        phaser
            .open_gate(GateId(0), PhaseTransition::PhaseAdvance("x".into()))
            .expect("open");
        assert_eq!(
            phaser.arrive(GateId(0), 2),
            Err(GateArrivalRejection::UnplannedMember {
                member: 2,
                planned: 2
            })
        );
        assert_eq!(
            phaser.arrive(GateId(9), 0),
            Err(GateArrivalRejection::UnknownGate { gate: GateId(9) })
        );
        assert_eq!(phaser.gate_status(GateId(0)).expect("status").arrived, 0);
        let bare = Phaser::new();
        assert_eq!(
            bare.arrive(GateId(0), 0),
            Err(GateArrivalRejection::NoPlannedMembership)
        );
        // Finalized with the gate still open: a committed arrival re-acks, a new
        // one is rejected; neither counts.
        phaser.arrive(GateId(0), 0).expect("arrive 0");
        phaser.finalize();
        assert_eq!(
            phaser.arrive(GateId(0), 1),
            Err(GateArrivalRejection::PhaserFinalized { gate: GateId(0) })
        );
        let committed = phaser.arrive(GateId(0), 0).expect("committed re-ack");
        assert!(!committed.newly_counted);
        assert_eq!(phaser.gate_status(GateId(0)).expect("status").arrived, 1);
    }

    #[test]
    fn deferred_gate_publishes_only_via_complete_gate() {
        let phaser = Phaser::with_planned_membership(1);
        phaser
            .open_gate_deferred(GateId(7), PhaseTransition::PhaseAdvance("profiling".into()))
            .expect("open deferred");
        let arrival = phaser.arrive(GateId(7), 0).expect("arrive");
        assert!(arrival.ready);
        assert_eq!(arrival.completed_generation, None);
        assert_eq!(
            phaser.current_generation(),
            0,
            "a deferred gate holds at ready; the phaser never publishes it"
        );
        let dup = phaser.arrive(GateId(7), 0).expect("duplicate while ready");
        assert!(!dup.ready, "the hook guard must not fire twice");
        phaser
            .open_gate_deferred(GateId(8), PhaseTransition::PhaseAdvance("drain".into()))
            .expect("open second");
        assert_eq!(
            phaser.complete_gate(GateId(8)),
            None,
            "not-ready gate cannot publish"
        );
        assert_eq!(phaser.complete_gate(GateId(7)), Some(1));
        assert_eq!(phaser.complete_gate(GateId(7)), Some(1), "idempotent cache");
        assert_eq!(phaser.current_generation(), 1);
    }

    #[test]
    fn gate_reopen_is_idempotent_and_conflicts_fail() {
        let phaser = Phaser::with_planned_membership(1);
        phaser
            .open_gate(GateId(3), PhaseTransition::PhaseAdvance("a".into()))
            .expect("open");
        phaser
            .open_gate(GateId(3), PhaseTransition::PhaseAdvance("a".into()))
            .expect("idempotent reopen");
        assert_eq!(
            phaser.open_gate(GateId(3), PhaseTransition::PhaseAdvance("b".into())),
            Err(GateOpenError::ConflictingTransition { gate: GateId(3) })
        );
        assert_eq!(
            phaser.open_gate_deferred(GateId(3), PhaseTransition::PhaseAdvance("a".into())),
            Err(GateOpenError::ConflictingTransition { gate: GateId(3) }),
            "a publication-mode mismatch is a conflict"
        );
        assert_eq!(phaser.gate_count(), 1);
    }

    #[test]
    fn pre_start_excusal_is_rejected_and_finalize_fabricates_no_start() {
        let phaser = Phaser::with_planned_membership(2);
        phaser
            .open_gate(GateId(0), PhaseTransition::PhaseAdvance("dataset".into()))
            .expect("open");
        phaser.arrive(GateId(0), 0).expect("arrive");
        assert_eq!(
            phaser.exclude_member(1, MemberExcusal::Liveness),
            Err(GateExcusalError::ExcusalRequiresStart),
            "before START every planned member is required"
        );
        phaser.finalize();
        assert_eq!(
            phaser.gate_status(GateId(0)).expect("status").completed,
            None
        );
        let snapshot = phaser.snapshot();
        assert!(
            snapshot.iter().all(|event| !matches!(
                event,
                BroadcastEvent::Item(item) if matches!(item.transition, PhaseTransition::Started)
            )),
            "an aborted phaser must never fabricate Started"
        );
    }

    #[test]
    fn post_start_excusal_releases_open_gates_observably() {
        let phaser = Phaser::with_planned_membership(3);
        phaser
            .open_gate(GateId(0), PhaseTransition::PhaseAdvance("dataset".into()))
            .expect("auto gate");
        phaser
            .open_gate_deferred(GateId(1), PhaseTransition::PhaseAdvance("warmup".into()))
            .expect("deferred gate");
        phaser.advance(PhaseTransition::Started); // generation 1
        phaser.arrive(GateId(0), 0).expect("auto arrival 0");
        phaser.arrive(GateId(0), 1).expect("auto arrival 1");
        phaser.arrive(GateId(1), 0).expect("deferred arrival 0");
        phaser.arrive(GateId(1), 1).expect("deferred arrival 1");
        // Member 2 is excused after START: both open gates release rather than deadlock.
        let outcome = phaser
            .exclude_member(2, MemberExcusal::Liveness)
            .expect("excusal");
        assert!(outcome.newly_excused);
        assert_eq!(
            outcome.ready_gates,
            vec![(GateId(1), PhaseTransition::PhaseAdvance("warmup".into()))],
            "only the deferred gate needs the controller's hook-then-complete"
        );
        assert_eq!(
            phaser
                .gate_status(GateId(0))
                .expect("auto status")
                .completed,
            Some(2),
            "the auto gate published inline"
        );
        assert_eq!(phaser.complete_gate(GateId(1)), Some(3));
        // Observable excusal; first cause stands.
        assert_eq!(
            phaser.excused_members().get(&2),
            Some(&MemberExcusal::Liveness)
        );
        let repeat = phaser
            .exclude_member(2, MemberExcusal::CancelTermination)
            .expect("repeat excusal");
        assert!(!repeat.newly_excused);
        assert_eq!(
            phaser.excused_members().get(&2),
            Some(&MemberExcusal::Liveness)
        );
        // Absorbing: a late arrival from the excused member is refused, not counted.
        assert_eq!(
            phaser.arrive(GateId(0), 2),
            Err(GateArrivalRejection::MemberExcused { member: 2 })
        );
        assert_eq!(
            phaser.gate_status(GateId(0)).expect("auto status").arrived,
            2
        );
    }

    #[test]
    fn snapshot_events_after_is_a_bounded_suffix() {
        let phaser = Phaser::new();
        for phase in 1..=5u64 {
            phaser.advance(PhaseTransition::PhaseAdvance(format!("p{phase}")));
        }
        let suffix = phaser.snapshot_events_after(2, 4096);
        assert_eq!(suffix.len(), 3);
        assert!(matches!(&suffix[0], BroadcastEvent::Item(event) if event.generation == 3));
        assert!(
            suffix
                .iter()
                .all(|event| matches!(event, BroadcastEvent::Item(_))),
            "an unfinished stream carries no terminal marker"
        );
        phaser.finalize(); // generation 6 = Done, sealed
        let full = phaser.snapshot_events_after(4, 4096);
        assert!(matches!(full.last(), Some(BroadcastEvent::Finalized)));
        let capped = phaser.snapshot_events_after(0, 2);
        assert_eq!(capped.len(), 2);
        assert!(
            capped
                .iter()
                .all(|event| matches!(event, BroadcastEvent::Item(_))),
            "a truncated snapshot never claims finality"
        );
    }

    #[tokio::test]
    async fn recover_once_injects_missed_events_before_delayed_duplicates() {
        let server = Phaser::new();
        server.advance(PhaseTransition::Started);
        server.advance(PhaseTransition::PhaseAdvance("warmup".into()));
        server.advance(PhaseTransition::PhaseAdvance("profiling".into()));
        let (tx, live) = tokio::sync::mpsc::unbounded_channel();
        let mut subscription = PhaserSubscription::from_subscription(Subscription {
            replay: vec![],
            live,
        });
        subscription.install_recovery(PhaserRecovery {
            pull: scripted_pull(server.clone()),
            tick: Duration::from_millis(100),
            max_consecutive_pull_failures: 6,
        });
        // The pushes for generations 1-3 were all lost; one bounded pull recovers them.
        assert!(subscription.recover_once().await);
        for generation in 1..=3 {
            assert_eq!(
                subscription.next().await.map(|event| event.generation),
                Some(generation)
            );
        }
        // A delayed duplicate push of generation 2 arrives late: skipped, not replayed.
        tx.send(BroadcastEvent::Item(PhaseEvent {
            generation: 2,
            transition: PhaseTransition::PhaseAdvance("warmup".into()),
        }))
        .expect("live open");
        server.advance(PhaseTransition::PhaseAdvance("drain".into())); // generation 4
        tx.send(BroadcastEvent::Item(PhaseEvent {
            generation: 4,
            transition: PhaseTransition::PhaseAdvance("drain".into()),
        }))
        .expect("live open");
        assert_eq!(
            subscription.next().await.map(|event| event.generation),
            Some(4),
            "the duplicate was skipped and the next fresh event recorded"
        );
        assert_eq!(subscription.seen_phase_advance("warmup"), Some(2));
        drop(tx);
        assert_eq!(subscription.next().await, None);
    }

    #[tokio::test]
    async fn live_gap_triggers_inline_recovery_before_recording() {
        let server = Phaser::new();
        server.advance(PhaseTransition::Started); // 1
        server.advance(PhaseTransition::PhaseAdvance("warmup".into())); // 2
        server.advance(PhaseTransition::PhaseAdvance("profiling".into())); // 3
        let replay = vec![BroadcastEvent::Item(PhaseEvent {
            generation: 1,
            transition: PhaseTransition::Started,
        })];
        let (tx, live) = tokio::sync::mpsc::unbounded_channel();
        let mut subscription = PhaserSubscription::from_subscription(Subscription { replay, live });
        subscription.install_recovery(PhaserRecovery {
            pull: scripted_pull(server),
            tick: Duration::from_millis(100),
            max_consecutive_pull_failures: 6,
        });
        // The generation-2 push was lost; generation 3 arrives with a gap.
        tx.send(BroadcastEvent::Item(PhaseEvent {
            generation: 3,
            transition: PhaseTransition::PhaseAdvance("profiling".into()),
        }))
        .expect("live open");
        assert_eq!(
            subscription.next().await.map(|event| event.generation),
            Some(1)
        );
        // The gap pull recovers generation 2 before 3 is recorded, so a named-phase
        // waiter on "warmup" is never skipped.
        assert_eq!(
            subscription.next().await.map(|event| event.generation),
            Some(2)
        );
        assert_eq!(
            subscription.next().await.map(|event| event.generation),
            Some(3)
        );
        assert_eq!(subscription.seen_phase_advance("warmup"), Some(2));
        drop(tx);
        assert_eq!(subscription.next().await, None);
    }

    #[tokio::test]
    async fn failed_gap_pull_breaks_the_subscription_without_a_false_start() {
        let replay = vec![BroadcastEvent::Item(PhaseEvent {
            generation: 1,
            transition: PhaseTransition::ShardsAvailable(4),
        })];
        let (tx, live) = tokio::sync::mpsc::unbounded_channel();
        let mut subscription = PhaserSubscription::from_subscription(Subscription { replay, live });
        subscription.install_recovery(PhaserRecovery {
            pull: Box::new(|_, _| {
                Box::pin(async { Err(anyhow::anyhow!("controller unreachable")) })
            }),
            tick: Duration::from_millis(100),
            max_consecutive_pull_failures: 6,
        });
        tx.send(BroadcastEvent::Item(PhaseEvent {
            generation: 3,
            transition: PhaseTransition::Started,
        }))
        .expect("live open");
        assert!(subscription.next().await.is_some(), "replay drains first");
        // The gap pull retries to its deadline and fails: terminate unhealthy —
        // the lost prefix (and its Started) is never skipped into existence.
        assert_eq!(subscription.next().await, None);
        assert!(subscription.is_broken());
        assert!(
            subscription.await_started().await.is_err(),
            "a broken subscription never issues Started"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn pending_waiter_recovers_a_lost_terminal_push_by_bounded_pull() {
        let server = Phaser::new();
        server.advance(PhaseTransition::Started); // generation 1
        // The live channel stays open but silent: every push is lost.
        let (_silent, live) = tokio::sync::mpsc::unbounded_channel();
        let mut subscription = PhaserSubscription::from_subscription(Subscription {
            replay: vec![],
            live,
        });
        subscription.install_recovery(PhaserRecovery {
            pull: scripted_pull(server.clone()),
            tick: Duration::from_millis(100),
            max_consecutive_pull_failures: 6,
        });
        let waiter = tokio::spawn(async move {
            subscription
                .await_started()
                .await
                .expect("started via pull");
            subscription
                .await_generation(2)
                .await
                .expect("terminal generation via pull");
            subscription.await_generation(99).await
        });
        // Let the waiter pend, then run one tick: the pull recovers Started.
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(100)).await;
        tokio::task::yield_now().await;
        // The producer finalizes; the terminal push is lost too.
        server.finalize();
        tokio::time::advance(Duration::from_millis(100)).await;
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(100)).await;
        tokio::task::yield_now().await;
        let outcome = waiter.await.expect("waiter joins");
        assert_eq!(
            outcome,
            Err(PhaserClosed),
            "the lost terminal push was recovered"
        );
    }

    /// Total control-plane silence (finalized host torn down, or a hard-dead
    /// controller): each pending-waiter tick runs one bounded pull, and the
    /// sixth consecutive failure breaks the subscription instead of retrying
    /// forever. No event is ever fabricated.
    #[tokio::test(start_paused = true)]
    async fn total_silence_breaks_the_waiter_after_the_failure_budget() {
        let (_silent, live) = tokio::sync::mpsc::unbounded_channel();
        let mut subscription = PhaserSubscription::from_subscription(Subscription {
            replay: vec![],
            live,
        });
        subscription.install_recovery(PhaserRecovery {
            pull: Box::new(|_, _| {
                Box::pin(async { Err(anyhow::anyhow!("controller unreachable")) })
            }),
            tick: Duration::from_millis(100),
            max_consecutive_pull_failures: 6,
        });
        let waiter = tokio::spawn(async move { subscription.await_started().await });
        for tick in 1..=5 {
            tokio::task::yield_now().await;
            tokio::time::advance(Duration::from_millis(100)).await;
            tokio::task::yield_now().await;
            assert!(!waiter.is_finished(), "tick {tick}: waiter must still pend");
        }
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(100)).await;
        tokio::task::yield_now().await;
        let outcome = waiter.await.expect("waiter joins after the budget");
        assert_eq!(
            outcome,
            Err(PhaserClosed),
            "the sixth failed pull is terminal"
        );
    }

    /// A successful pull — even an empty suffix from a live-but-slow producer —
    /// resets the consecutive-failure count, so only a proven-unreachable
    /// control plane is terminal.
    #[tokio::test(start_paused = true)]
    async fn successful_empty_pulls_reset_the_failure_budget() {
        let (_silent, live) = tokio::sync::mpsc::unbounded_channel();
        let mut subscription = PhaserSubscription::from_subscription(Subscription {
            replay: vec![],
            live,
        });
        let failures_remaining = Arc::new(std::sync::atomic::AtomicUsize::new(5));
        let pull_failures = failures_remaining.clone();
        subscription.install_recovery(PhaserRecovery {
            pull: Box::new(move |_, _| {
                let failures_remaining = pull_failures.clone();
                Box::pin(async move {
                    if failures_remaining
                        .try_update(
                            std::sync::atomic::Ordering::SeqCst,
                            std::sync::atomic::Ordering::SeqCst,
                            |remaining| remaining.checked_sub(1),
                        )
                        .is_ok()
                    {
                        Err(anyhow::anyhow!("controller unreachable"))
                    } else {
                        Ok(Vec::new())
                    }
                })
            }),
            tick: Duration::from_millis(100),
            max_consecutive_pull_failures: 6,
        });
        let waiter = tokio::spawn(async move { subscription.await_started().await });
        // Five failures, then a successful empty pull resets the budget...
        for _ in 0..6 {
            tokio::task::yield_now().await;
            tokio::time::advance(Duration::from_millis(100)).await;
            tokio::task::yield_now().await;
        }
        assert!(!waiter.is_finished(), "the empty success reset the budget");
        // ...then five more failures are still not terminal...
        // Six further failures are available so the sixth consecutive one is terminal.
        failures_remaining.store(6, std::sync::atomic::Ordering::SeqCst);
        for _ in 0..5 {
            tokio::task::yield_now().await;
            tokio::time::advance(Duration::from_millis(100)).await;
            tokio::task::yield_now().await;
        }
        assert!(
            !waiter.is_finished(),
            "five consecutive failures are not terminal"
        );
        // ...but the sixth consecutive failure is.
        tokio::task::yield_now().await;
        tokio::time::advance(Duration::from_millis(100)).await;
        tokio::task::yield_now().await;
        let outcome = waiter.await.expect("waiter joins after the renewed budget");
        assert_eq!(outcome, Err(PhaserClosed));
    }
}
