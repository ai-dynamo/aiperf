// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Continuation-priority request-rate scheduling.
//!
//! This module realizes the continuation-priority request-rate policy on the
//! native [`Workload`] and [`ScheduledRuntime`] seams. One interval generator
//! tick admits at most one turn. A FIFO continuation queued by a returned request
//! always wins over the first turn of a new sampled session. New-session
//! admission is nonblocking, while a continuation may wait for prefill capacity
//! because it already owns a session slot.
//!
//! Session guards live from turn zero through the final return. Prefill guards
//! live from issuance through the first meaningful token, with terminal return
//! as the no-token fallback. Think time delays continuation queue insertion on
//! the injected [`Clock`](aiperf_core::clock::Clock), so the same workload remains
//! deterministic under `SimClock`. This linear policy owns only root
//! conversation chains.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, VecDeque};
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::adaptive::{IntervalGenerator, SlotGuard, SlotPool, make_interval_generator};
use aiperf_core::protocol::protocol_dto::ArrivalPattern;
use anyhow::{Result, anyhow, bail};
use async_trait::async_trait;
use tokio::sync::{Notify, watch};

use crate::multiturn::ConversationSource;
use crate::scheduling::fixed_schedule::milliseconds_to_ns;
use crate::scheduling::scheduled::{ScheduledRuntime, Workload};
use crate::timing::arrival::{bounded_reanchor_target, max_catchup_ns_from_environment};
use crate::timing::scheduler::LocalTaskScheduler;
use aiperf_core::config::failure::OnFailure;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;

/// Arrival and admission settings for a request-rate workload.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RequestRateConfig {
    /// Distribution used to draw one interval per turn.
    pub arrival_pattern: ArrivalPattern,
    /// Mean turns per second. Required except for `ConcurrencyBurst`.
    pub request_rate: Option<f64>,
    /// Gamma shape parameter; omitted means `1.0`.
    pub arrival_smoothness: Option<f64>,
    /// Maximum simultaneously active root conversations.
    pub session_concurrency: Option<usize>,
    /// Maximum requests waiting for their first meaningful token.
    pub prefill_concurrency: Option<usize>,
    /// Root seed the arrival generator derives its oracle-labelled stream from.
    pub seed: u64,
}

impl RequestRateConfig {
    fn validate(self) -> Result<Self> {
        if self.arrival_pattern != ArrivalPattern::ConcurrencyBurst
            && self
                .request_rate
                .is_none_or(|rate| !rate.is_finite() || rate <= 0.0)
        {
            bail!("request-rate workload requires a positive finite request rate");
        }
        if self.arrival_pattern == ArrivalPattern::Gamma
            && self
                .arrival_smoothness
                .is_some_and(|value| !value.is_finite() || value <= 0.0)
        {
            bail!("gamma arrival smoothness must be positive and finite");
        }
        if self.session_concurrency == Some(0) {
            bail!("request-rate session concurrency must be positive");
        }
        if self.prefill_concurrency == Some(0) {
            bail!("request-rate prefill concurrency must be positive");
        }
        Ok(self)
    }
}

#[derive(Default)]
struct RequestRateState {
    continuations: RefCell<VecDeque<TurnToSend>>,
    session_guards: RefCell<HashMap<String, SlotGuard>>,
    failure: RefCell<Option<String>>,
    consecutive_connect_failures: Cell<u32>,
    connect_backoff_until_ns: Cell<i64>,
    /// Run-shared notice ownership, borrowed only after a failed connect terminal.
    connect_backoff_notice: RefCell<Arc<AtomicBool>>,
    progress: Notify,
    /// The conversation source, so a released session can drop the identity
    /// binding retained for its label. `None` only in unit construction.
    conversations: Option<Rc<RefCell<Box<dyn ConversationSource>>>>,
}

impl RequestRateState {
    /// Pace new admissions after actual connect failures, not provider errors,
    /// cancellations, or unclassified dispatcher faults. This is local load
    /// protection, not an abort policy or a change to terminal classification.
    fn observe_terminal(
        &self,
        outcome: &aiperf_core::model::exchange::measure::TurnDispatchOutcome,
        now_ns: i64,
    ) {
        if outcome.terminal == ReplayTerminalStatus::Completed {
            self.consecutive_connect_failures.set(0);
            self.connect_backoff_until_ns.set(0);
            self.progress.notify_one();
        } else if outcome.terminal == ReplayTerminalStatus::Failed
            && matches!(
                outcome.model_response.error_kind.as_deref(),
                Some("connect_error" | "connect" | "grpc_connect")
            )
        {
            let failures = self.consecutive_connect_failures.get().saturating_add(1);
            self.consecutive_connect_failures.set(failures);
            // 250ms, 500ms, 1s, 2s, 4s, then a 5s ceiling. Clamp before
            // shifting so arbitrarily many failures cannot overflow arithmetic.
            let delay_ns =
                (250_000_000_i64 << failures.saturating_sub(1).min(5)).min(5_000_000_000);
            self.connect_backoff_until_ns
                .set(now_ns.saturating_add(delay_ns));
            tracing::debug!(
                consecutive_connect_failures = failures,
                backoff_ms = delay_ns / 1_000_000,
                "Worker-local connect-failure admission backoff engaged"
            );
            // Only failed connect terminals touch the run-shared latch.
            // Relaxed ordering suffices: it publishes no state, only notice ownership.
            if !self
                .connect_backoff_notice
                .borrow()
                .swap(true, Ordering::Relaxed)
            {
                tracing::info!(
                    error_kind = outcome.model_response.error_kind.as_deref(),
                    initial_backoff_ms = 250,
                    max_backoff_ms = 5_000,
                    "Connect-failure admission backoff engaged; affected-worker admissions pause, so the authored request rate may be under-delivered; existing exit policy is unchanged"
                );
            }
            self.progress.notify_one();
        }
    }

    fn enqueue(&self, turn: TurnToSend) {
        self.continuations.borrow_mut().push_back(turn);
        self.progress.notify_one();
    }

    fn pop_continuation(&self) -> Option<TurnToSend> {
        self.continuations.borrow_mut().pop_front()
    }

    fn hold_session(&self, correlation_id: String, guard: SlotGuard) -> Result<()> {
        let mut guards = self.session_guards.borrow_mut();
        if guards.contains_key(&correlation_id) {
            bail!("duplicate active request-rate session {correlation_id:?}");
        }
        guards.insert(correlation_id, guard);
        Ok(())
    }

    fn release_session(&self, correlation_id: &str) {
        self.session_guards.borrow_mut().remove(correlation_id);
        // A released session has ended: let the source drop the identity
        // binding it retains for this label, or the binding outlives the run's
        // conversation and accumulates.
        if let Some(conversations) = &self.conversations {
            conversations
                .borrow()
                .retire_conversation_identity(correlation_id);
        }
        self.progress.notify_one();
    }

    fn release_all_sessions(&self) {
        self.session_guards.borrow_mut().clear();
    }

    fn fail(&self, error: impl Into<String>) {
        let mut failure = self.failure.borrow_mut();
        if failure.is_none() {
            *failure = Some(error.into());
        }
    }

    fn has_failed(&self) -> bool {
        self.failure.borrow().is_some()
    }

    fn take_failure(&self) -> Option<String> {
        self.failure.borrow_mut().take()
    }
}

/// A single-loop, continuation-priority request-rate [`Workload`].
///
/// The conversation source remains behind its trait, and the interval and slot
/// handles are exposed for phase ramps and adaptive actuators. Construction
/// validates metadata without drawing. Execution caches one owned first turn
/// after the first interval draw, then refills after each accepted new session
/// unless that credit completed the sending plan. Duration and multi-turn
/// session stops can leave an unused lookahead, just like the oracle.
pub struct RequestRateWorkload {
    /// Maximum local schedule lag retained for catch-up, resolved once at
    /// construction so pacing ticks perform only integer arithmetic.
    max_catchup_ns: i64,
    conversations: Rc<RefCell<Box<dyn ConversationSource>>>,
    next_new_turn: RefCell<Option<TurnToSend>>,
    intervals: Rc<RefCell<Box<dyn IntervalGenerator>>>,
    /// Rate-change subscriber, created at construction so a ramp, series, or
    /// adaptive controller that runs before `execute` cannot be missed.
    ///
    /// The oracle's `set_request_rate` sets a sticky event, and a ramp's first
    /// assignment precedes `execute_phase`, so the rate loop consumes one
    /// replacement draw for it. Subscribing inside `execute` here marks the
    /// current value seen and loses that assignment. `IntervalGenerator`
    /// sends nothing when the new rate equals the current one, so a flat
    /// series initial assignment remains a no-op exactly as the oracle's
    /// early return makes it.
    rate_changes: Option<watch::Receiver<()>>,
    session_slots: Option<Rc<SlotPool>>,
    prefill_slots: Option<Rc<SlotPool>>,
    /// This worker thread's arrival stagger under `independent` dispatch: the
    /// first local-pacing target shifts forward by this offset so the `W`
    /// sliced streams interleave on the single-issuer grid instead of firing
    /// in coincident batches. The streams coincide when every thread's
    /// generator draws one shared sequence: a seeded run derives each
    /// thread's stream from the same run root (`rng_root` in
    /// `execute::dataset_build`), and a `constant` pattern draws no
    /// randomness at all. A seedless jittered run draws fresh entropy per
    /// thread, so its streams are already independent and the stagger only
    /// shifts them.
    /// Zero under every other mode and on the single-thread path. See
    /// `sharded_scheduled::independent_arrival_stagger_ns`.
    arrival_stagger_ns: i64,
    /// Independent multi-worker waits retain their targets across rate updates.
    has_independent_peers: bool,
    state: Rc<RequestRateState>,
    on_failure: OnFailure,
    /// Opt-in connect-failure admission backoff. The oracle has none, so the
    /// default is off; `AIPERF_TIMING_CONNECT_FAILURE_BACKOFF` enables it.
    connect_failure_backoff: bool,
    /// Whether this phase routes credits whose request body the WORKER builds
    /// (`--dispatch centralized`), so the issuer does not pay materialization on
    /// the one thread that bounds that mode.
    ///
    /// Applied to SINGLE-TURN sessions only. A continuation's body can splice
    /// the live model reply, which the worker's replay of
    /// `build_turn_at` cannot reproduce, so a multi-turn session keeps
    /// issuer-side materialization and stays byte-identical.
    defer_single_turn_bodies: bool,
    /// Setup-time full-pass marker and its run-global draw base.
    full_pass: Option<u64>,
}

impl RequestRateWorkload {
    /// Validate the source/configuration without advancing the sampler.
    pub fn new(
        config: RequestRateConfig,
        conversations: Box<dyn ConversationSource>,
    ) -> Result<Self> {
        let config = config.validate()?;
        Self::with_components(
            conversations,
            Rc::new(RefCell::new(make_interval_generator(
                config.arrival_pattern,
                config.request_rate,
                config.arrival_smoothness,
                aiperf_core::rng::RngRoot::new(Some(config.seed)),
            )?)),
            config
                .session_concurrency
                .map(|limit| Rc::new(SlotPool::new(limit))),
            config
                .prefill_concurrency
                .map(|limit| Rc::new(SlotPool::new(limit))),
        )
    }

    /// Build with injected arrival and admission components.
    ///
    /// Custom arrival distributions implement [`IntervalGenerator`] and enter
    /// here without extending an enum or changing the issuer loop. Supplying
    /// existing slot pools also lets a phase orchestrator own their lifecycle
    /// while this workload owns only acquire/release policy.
    pub fn with_components(
        conversations: Box<dyn ConversationSource>,
        intervals: Rc<RefCell<Box<dyn IntervalGenerator>>>,
        session_slots: Option<Rc<SlotPool>>,
        prefill_slots: Option<Rc<SlotPool>>,
    ) -> Result<Self> {
        let max_catchup_ns = max_catchup_ns_from_environment()?;
        // Both checks read `conversations()` — this shard's residue class — even
        // though a position-addressed shard DRAWS the full corpus through
        // `next_at_position`. That narrower basis is exact, not an oversight, so
        // do not widen it to `sampled_conversations()`:
        //
        // - A turn-less conversation cannot reach any source. `Dataset::new`
        //   rejects one for EVERY conversation at construction, before a
        //   partition exists (`dataset/runtime_dataset.rs`,
        //   `validate_conversation_handles`), so no residue can hide a row the
        //   full corpus would have caught.
        // - An empty residue cannot reach here either: a partitioned source bails
        //   with "partition owns no sampleable sessions" and an unpartitioned one
        //   bails with `DatasetError::EmptySampler`, both inside the source
        //   constructor. This bail guards a non-native `ConversationSource`, whose
        //   default `sampled_conversations()` is `conversations()` anyway.
        //
        // So a widened scan could not reject anything the narrow one accepts.
        // It is declined because it is redundant, not because of what it would
        // cost: `can_address_draws_by_slot` below runs exactly that full-corpus
        // scan per shard, where the answer is not decidable any other way.
        //
        // The invariant the narrow basis rests on is pinned by
        // `multiturn::tests::request_rate_zero_turn_validation_cannot_miss_a_row_outside_the_residue`.
        if conversations.conversations().len() == 0 {
            bail!("request-rate conversation dataset cannot be empty");
        }
        if let Some(empty) = conversations
            .conversations()
            .find(|conversation| conversation.turns.is_empty())
        {
            bail!(
                "request-rate conversation {:?} has no turns",
                empty.conversation_id
            );
        }
        // Phase plans are built before any phase executes. Drawing here would
        // consume a future phase's sample from the run-scoped owned sampler.
        let conversations_handle = Rc::new(RefCell::new(conversations));
        let rate_changes = {
            let intervals = intervals.borrow();
            let changes = intervals.rate_changes();
            anyhow::ensure!(
                !intervals.supports_rate_control() || changes.is_some(),
                "rate-controlled interval generator requires a rate-change signal"
            );
            changes
        };
        Ok(Self {
            max_catchup_ns,
            conversations: conversations_handle.clone(),
            next_new_turn: RefCell::new(None),
            intervals,
            rate_changes,
            session_slots,
            prefill_slots,
            arrival_stagger_ns: 0,
            has_independent_peers: false,
            state: Rc::new(RequestRateState {
                conversations: Some(conversations_handle),
                ..RequestRateState::default()
            }),
            // Transport failures are recorded and issuance continues by default.
            on_failure: OnFailure::for_scheduled_default(),
            connect_failure_backoff: crate::timing::connect_failure_backoff_enabled(),
            defer_single_turn_bodies: false,
            full_pass: None,
        })
    }

    /// Mark this workload for setup-time full-pass sampler realignment.
    #[cfg(any(test, feature = "test-util"))]
    pub fn with_full_pass(mut self, phase_draw_base: u64) -> Self {
        self.full_pass = Some(phase_draw_base);
        self
    }

    /// Route single-turn credits without materializing their bodies, leaving
    /// that to the worker (`--dispatch centralized`).
    pub fn with_deferred_single_turn_bodies(mut self, defer: bool) -> Self {
        self.defer_single_turn_bodies = defer;
        // The first draw uses this policy too: construction caches no turn.
        self
    }

    /// Build the next new session's turn under this phase's materialization
    /// policy: deferred when the session is single-turn and the worker will
    /// build it, eagerly materialized otherwise.
    fn build_new_session_turn(
        &self,
        sampled: &aiperf_core::dispatch::turn::SampledSession,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<TurnToSend> {
        if self.defer_single_turn_bodies && sampled.available_turns() == 1 {
            sampled.build_deferred_turn(
                0,
                None,
                aiperf_core::dispatch::turn::TurnBuildOptions {
                    phase,
                    ..Default::default()
                },
            )
        } else {
            sampled.build_first_turn(
                None,
                aiperf_core::dispatch::turn::TurnBuildOptions {
                    phase,
                    ..Default::default()
                },
            )
        }
    }

    /// Share once-per-run backoff disclosure without sharing worker-local pacing state.
    pub fn with_connect_backoff_notice(self, notice: Arc<AtomicBool>) -> Self {
        self.state.connect_backoff_notice.replace(notice);
        self
    }

    /// Select the run-failure discipline. `Abort` latches the whole run on the
    /// first `Failed` terminal (a real transport failure — cancellations and
    /// admission rejections never latch); `Continue` (the default) records the
    /// failed request and keeps issuing.
    pub fn with_failure_policy(mut self, on_failure: OnFailure) -> Self {
        self.on_failure = on_failure;
        self
    }

    /// Opt into (or out of) the connect-failure admission backoff.
    ///
    /// Off by default, matching the oracle, which has no connect-failure
    /// issuance backoff. The production constructor reads
    /// `AIPERF_TIMING_CONNECT_FAILURE_BACKOFF`; tests use this builder.
    #[cfg(any(test, feature = "test-util"))]
    pub fn with_connect_failure_backoff(mut self, enabled: bool) -> Self {
        self.connect_failure_backoff = enabled;
        self
    }

    /// Shift this worker's local arrival schedule forward by `stagger_ns`.
    ///
    /// `independent` dispatch slices a rate phase `1/workers` per thread and
    /// anchors every thread's local schedule at the same phase start, so
    /// without an offset the `W` threads fire in coincident batches whenever
    /// their generators draw one shared sequence: a seeded run derives every
    /// thread's stream from the same run root (`rng_root` in
    /// `execute::dataset_build`), and a `constant` pattern draws no randomness.
    /// A seedless jittered run draws fresh entropy per thread, so its streams
    /// are independent and the offset is harmless rather than required. `sharded_scheduled::independent_arrival_stagger_ns`
    /// computes each thread's offset; the default `0` keeps the un-staggered
    /// schedule for single-thread runs.
    pub fn with_arrival_stagger_ns(mut self, stagger_ns: i64) -> Self {
        self.arrival_stagger_ns = stagger_ns;
        self
    }

    /// Identify independent shards that share a sliced arrival sequence.
    ///
    /// This includes shard zero: its zero stagger cannot distinguish peers from
    /// an ungated single issuer, whose rate-change wake must remain enabled.
    pub fn with_independent_peers(mut self, has_peers: bool) -> Self {
        self.has_independent_peers = has_peers;
        self
    }

    /// Whether a tick that cannot admit is consumed rather than held.
    ///
    /// Python's request-rate loop advances its target BEFORE attempting
    /// admission and, when no slot is free, just yields to the event loop
    /// (`execute_phase`, `try_issue_credit` -> `None`): the
    /// tick is spent, past ticks are burnt through one per iteration (re-anchored
    /// to now once more than `MAX_CATCHUP_SECONDS` behind), and the cached
    /// session waits for the next tick that finds capacity. A locally paced
    /// phase does the same, so a freed slot admits on the next authored arrival
    /// rather than the instant it is released. Parking on a release is kept for
    /// zero-interval bursts, which have no future arrival to pace against.
    fn consumes_unadmitted_ticks(&self) -> bool {
        self.intervals.borrow().supports_rate_control()
    }

    /// Fill the owned lookahead from the run-scoped sampler, never at construction.
    fn cache_next_new_session(
        &self,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<()> {
        let sampled = self.conversations.borrow_mut().next(None)?;
        let turn = self.build_new_session_turn(&sampled, phase)?;
        *self.next_new_turn.borrow_mut() = Some(turn);
        Ok(())
    }

    /// Live interval generator used by the issuer and rate actuators.
    pub fn intervals(&self) -> Rc<RefCell<Box<dyn IntervalGenerator>>> {
        self.intervals.clone()
    }

    /// Session admission pool, when configured.
    pub fn session_slots(&self) -> Option<Rc<SlotPool>> {
        self.session_slots.clone()
    }

    /// Prefill admission pool, when configured.
    pub fn prefill_slots(&self) -> Option<Rc<SlotPool>> {
        self.prefill_slots.clone()
    }

    async fn issue_continuation(
        &self,
        runtime: Rc<ScheduledRuntime>,
        turn: TurnToSend,
        scheduled_ns: i64,
    ) -> bool {
        // Continuations may wait for prefill admission because turn zero already
        // holds the session slot.
        let prefill_guard = match &self.prefill_slots {
            Some(pool) => Some(pool.acquire().await),
            None => None,
        };
        if self.state.has_failed() || !runtime.can_issue(false) {
            drop(prefill_guard);
            self.state.release_session(&turn.x_correlation_id);
            return false;
        }
        issue_rate_turn(
            runtime,
            self.conversations.clone(),
            self.state.clone(),
            turn,
            scheduled_ns,
            prefill_guard,
            self.on_failure,
            self.connect_failure_backoff,
        )
    }

    fn try_issue_new_session(
        &self,
        runtime: Rc<ScheduledRuntime>,
        scheduled_ns: i64,
    ) -> Result<NewSessionOutcome> {
        if !runtime.can_issue(true) {
            return Ok(NewSessionOutcome::Stopped);
        }

        // New sessions use nonblocking admission. A failed prefill acquisition
        // drops the just-acquired session guard; either cache model retains its
        // pending turn without advancing the sampler on an unadmitted tick.
        let session_guard = match &self.session_slots {
            Some(pool) => match pool.try_acquire() {
                Some(guard) => Some(guard),
                None => return Ok(NewSessionOutcome::NoSessionSlot),
            },
            None => None,
        };
        let prefill_guard = match &self.prefill_slots {
            Some(pool) => match pool.try_acquire() {
                Some(guard) => Some(guard),
                None => {
                    drop(session_guard);
                    return Ok(NewSessionOutcome::NoPrefillSlot);
                }
            },
            None => None,
        };
        if !runtime.can_issue(true) {
            drop(prefill_guard);
            drop(session_guard);
            return Ok(NewSessionOutcome::Stopped);
        }

        let turn = self
            .next_new_turn
            .borrow_mut()
            .take()
            .ok_or_else(|| anyhow!("request-rate issuer lost its cached new session"))?;
        if let Some(guard) = session_guard {
            self.state
                .hold_session(turn.x_correlation_id.clone(), guard)?;
        }
        let correlation_id = turn.x_correlation_id.clone();
        if !issue_rate_turn(
            runtime.clone(),
            self.conversations.clone(),
            self.state.clone(),
            turn,
            scheduled_ns,
            prefill_guard,
            self.on_failure,
            self.connect_failure_backoff,
        ) {
            self.state.release_session(&correlation_id);
            return Ok(NewSessionOutcome::Stopped);
        }

        // `issue_rate_turn` reports acceptance, not the oracle issuer's
        // "more credits" result. Only a final count/session-plan credit suppresses
        // lookahead; checking can_issue(true) here would incorrectly suppress the
        // unused draw after the last multi-turn session's first credit.
        if !runtime.is_sending_complete() {
            self.cache_next_new_session(runtime.credit_phase())?;
        }
        Ok(NewSessionOutcome::Issued)
    }

    /// Park until EITHER this phase's own progress signal fires OR `pool`
    /// frees a slot — whichever lands first.
    ///
    /// `state.progress` covers the closed-loop case: this phase's own
    /// completions release its own held slots. The pool race covers the
    /// seamless handoff: the receiver starts while the PREDECESSOR phase
    /// still holds every slot of the shared pool, so the next release comes
    /// from the predecessor's completions, which never fire THIS phase's
    /// `state.progress` (only this phase's own `enqueue`/`release_session`
    /// do). A receiver that has issued nothing would otherwise park on a
    /// signal that can never fire and send zero requests forever.
    /// `Notify::notify_one` stores a permit and
    /// [`SlotPool::wait_for_release`] enables-then-rechecks, so neither side
    /// of the race can miss a wakeup.
    async fn wait_for_progress_or_pool_release(&self, pool: &SlotPool) {
        let progress = self.state.progress.notified();
        let release = pool.wait_for_release();
        tokio::select! {
            biased;
            () = progress => {}
            () = release => {}
        }
    }

    async fn wait_for_connect_backoff(&self, runtime: &ScheduledRuntime) -> bool {
        loop {
            let progress = self.state.progress.notified();
            if self.state.has_failed() || !runtime.can_issue(false) {
                return false;
            }
            let target_ns = self.state.connect_backoff_until_ns.get();
            if target_ns <= runtime.now_ns() {
                return true;
            }
            // A successful in-flight request can reset the delay. Another
            // connect failure can extend it. Neither holds admission capacity,
            // and stop/duration/cancellation still interrupt the Clock wait.
            tokio::select! {
                () = progress => {},
                can_issue = runtime.wait_until_or_stop(target_ns) => {
                    if !can_issue {
                        return false;
                    }
                }
            }
        }
    }

    /// Consume one saturated tick without starving a virtual clock.
    ///
    /// Under a real clock a bare yield is correct: wall time advances on its own,
    /// so retrying costs a task reschedule and an in-flight response eventually
    /// frees a slot. Under [`SimClock`](aiperf_core::clock::SimClock) nothing advances
    /// virtual time unless a task is parked on a clock timer, and a self-waking
    /// yield makes the virtual driver re-poll the same instant forever. Park on
    /// the clock instead, racing this thread's own progress notification, so the
    /// driver advances to the earliest pending event and the slot is released.
    async fn wait_for_capacity(&self, runtime: &ScheduledRuntime) {
        let clock = runtime.clock();
        if !clock.is_virtual() {
            tokio::task::yield_now().await;
            return;
        }
        let progress = self.state.progress.notified();
        let idle = clock.sleep(VIRTUAL_IDLE_HORIZON_NS);
        tokio::select! {
            biased;
            () = progress => {}
            () = idle => {}
        }
    }
}

/// Virtual-time horizon for a saturated retry when no event is pending.
///
/// Any in-flight request's own clock event is earlier than this, so the horizon
/// only bounds a fully idle wait; it never delays a release that is already
/// scheduled.
pub const VIRTUAL_IDLE_HORIZON_NS: i64 = 1_000_000_000;

enum NewSessionOutcome {
    Issued,
    NoSessionSlot,
    NoPrefillSlot,
    Stopped,
}

#[async_trait(?Send)]
impl Workload for RequestRateWorkload {
    fn name(&self) -> &'static str {
        "request_rate"
    }

    async fn setup(&self) -> Result<()> {
        if let Some(base) = self.full_pass {
            self.conversations.borrow_mut().start_full_pass(base)?;
        }
        Ok(())
    }

    fn set_full_pass(&mut self, phase_draw_base: u64) {
        self.full_pass = Some(phase_draw_base);
    }

    async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> Result<()> {
        // Subscribed at construction; see `Self::rate_changes`.
        let mut rate_changes = self.rate_changes.clone();
        // Local pacing puts the first arrival one interval after phase start
        // (plus this worker's `independent`-dispatch stagger, which interleaves
        // the sliced per-thread streams) and preserves an absolute schedule
        // while lag remains inside the bounded catch-up window. This loop keeps
        // its own interval arithmetic because it eagerly advances and peeks the
        // following target for closed-loop backpressure (the `NoSlot`
        // block-vs-yield decisions below read `next_target_ns`).
        let mut next_target_ns = runtime
            .phase_start_ns()
            .saturating_add(self.arrival_stagger_ns)
            .saturating_add(self.intervals.borrow_mut().next_interval_ns());
        // Oracle draws interval, then session before
        // waiting for capacity. Plans are all constructed before execution, so
        // filling this cache in the constructor would steal a prior phase's draw.
        if self.next_new_turn.borrow().is_none() {
            self.cache_next_new_session(runtime.credit_phase())?;
        }

        'issuance: loop {
            if self.state.has_failed() || !runtime.can_issue(false) {
                break;
            }
            if rate_changes
                .as_ref()
                .is_some_and(|changes| changes.has_changed().is_err())
            {
                self.state
                    .fail("request-rate change signal closed while pacing".to_owned());
                break;
            }

            // Absolute pacing with no catch-up burst. The interval for the
            // following tick is drawn before this tick trials admission.
            let now_ns = runtime.now_ns();
            next_target_ns = bounded_reanchor_target(next_target_ns, now_ns, self.max_catchup_ns);
            let mut scheduled_ns = next_target_ns;
            if scheduled_ns > now_ns {
                if let Some(changes) = rate_changes.as_mut() {
                    loop {
                        tokio::select! {
                            biased;
                            changed = changes.changed() => {
                                if changed.is_err() {
                                    self.state.fail("request-rate change signal closed while pacing".to_owned());
                                    break 'issuance;
                                }
                                if self.state.has_failed() || !runtime.can_issue(false) {
                                    break 'issuance;
                                }
                                // Independent W>1 retains pending targets:
                                // identical local retargets create persistent worker bursts.
                                // Independent shard zero also has peers despite its zero stagger.
                                // The centralized issuer keeps its wake behavior.
                                // Peers do not share one multi-worker rate authority.
                                if self.has_independent_peers {
                                    continue;
                                }
                                let now_ns = runtime.now_ns();
                                scheduled_ns = scheduled_ns.min(now_ns.saturating_add(
                                    self.intervals.borrow_mut().next_interval_ns(),
                                ));
                                if scheduled_ns <= now_ns {
                                    tokio::task::yield_now().await;
                                    break;
                                }
                            }
                            can_issue = runtime.wait_until_or_stop(scheduled_ns) => {
                                if !can_issue {
                                    break 'issuance;
                                }
                                break;
                            }
                        }
                    }
                } else if !runtime.wait_until_or_stop(scheduled_ns).await {
                    break;
                }
            } else {
                if let Some(changes) = rate_changes.as_mut()
                    && matches!(changes.has_changed(), Ok(true))
                {
                    changes.borrow_and_update();
                    if self.state.has_failed() || !runtime.can_issue(false) {
                        break;
                    }
                    // An overdue replacement cannot postpone the promised tick,
                    // but its stochastic draw still precedes the ordinary draw.
                    if !self.has_independent_peers {
                        self.intervals.borrow_mut().next_interval_ns();
                    }
                }
                // Zero/rounded-zero intervals must yield so dispatch returns can
                // enqueue continuations and release slots. This tick has not yet
                // attempted admission, so it stays a bare yield: parking on the
                // clock here would delay an arrival that capacity can accept.
                tokio::task::yield_now().await;
            }
            tracing::debug!(
                target: crate::scheduling::credit_timeline::TARGET,
                scheduled_ns,
                late_ns = runtime.now_ns() - scheduled_ns,
                "issuer woke for arrival"
            );
            next_target_ns =
                scheduled_ns.saturating_add(self.intervals.borrow_mut().next_interval_ns());

            if self.state.has_failed() || !runtime.can_issue(false) {
                break;
            }

            if self.connect_failure_backoff && !self.wait_for_connect_backoff(&runtime).await {
                break;
            }

            if let Some(turn) = self.state.pop_continuation() {
                if !self
                    .issue_continuation(runtime.clone(), turn, scheduled_ns)
                    .await
                    && !runtime.can_issue(false)
                {
                    break;
                }
                continue;
            }

            if runtime.can_issue(true) {
                match self.try_issue_new_session(runtime.clone(), scheduled_ns) {
                    Ok(NewSessionOutcome::Issued) => {}
                    Ok(NewSessionOutcome::NoSessionSlot) => {
                        let is_saturated_now =
                            !self.consumes_unadmitted_ticks() && next_target_ns <= runtime.now_ns();
                        if is_saturated_now {
                            // A session slot stays held until its continuation
                            // completes, so waiting on that slot here can hide
                            // the queued continuation that must release it —
                            // park on this phase's own progress. Race the pool's
                            // releases too: a seamless receiver holds no slots
                            // of its own yet, so only the predecessor's
                            // releases into the shared pool can admit it
                            // `NoSessionSlot` implies a session
                            // pool exists.
                            if let Some(pool) = self.session_slots.as_ref() {
                                self.wait_for_progress_or_pool_release(pool).await;
                            }
                        } else {
                            // Paced modes preserve the nonblocking skipped-tick
                            // behavior and retry at the next authored arrival,
                            // which is itself the clock event that advances time.
                            tokio::task::yield_now().await;
                        }
                    }
                    Ok(NewSessionOutcome::NoPrefillSlot) => {
                        let is_saturated_now =
                            !self.consumes_unadmitted_ticks() && next_target_ns <= runtime.now_ns();
                        if is_saturated_now {
                            // Race the pool's releases for the same seamless
                            // reason as the session-slot arm above.
                            // `NoPrefillSlot` implies a prefill pool exists.
                            if let Some(pool) = self.prefill_slots.as_ref() {
                                self.wait_for_progress_or_pool_release(pool).await;
                            }
                        } else {
                            tokio::task::yield_now().await;
                        }
                    }
                    // The phase lifecycle may reject a turn while the local
                    // stop counter still permits issuance. Its refusal is
                    // authoritative: the owned lookahead was already consumed
                    // by that attempt and must not be retried as a missing turn.
                    Ok(NewSessionOutcome::Stopped) => break,
                    Err(error) => self.state.fail(format!(
                        "request-rate new-session issuance failed: {error:#}"
                    )),
                }
            } else if !runtime.can_issue(false) {
                break;
            } else {
                // The session quota/cap is full, but returned requests may still
                // produce continuations. Consume this tick without busy-spinning.
                if !self.consumes_unadmitted_ticks() && next_target_ns <= runtime.now_ns() {
                    self.wait_for_capacity(&runtime).await;
                } else {
                    tokio::task::yield_now().await;
                }
            }
        }

        runtime.scheduler().cancel_pending();
        runtime.scheduler().wait_idle().await;
        self.state.release_all_sessions();
        if let Some(error) = self.state.take_failure() {
            bail!(error);
        }
        Ok(())
    }
}

#[allow(clippy::too_many_arguments)]
fn issue_rate_turn(
    runtime: Rc<ScheduledRuntime>,
    conversations: Rc<RefCell<Box<dyn ConversationSource>>>,
    state: Rc<RequestRateState>,
    turn: TurnToSend,
    scheduled_ns: i64,
    prefill_guard: Option<SlotGuard>,
    on_failure: OnFailure,
    connect_failure_backoff: bool,
) -> bool {
    let correlation_id = turn.x_correlation_id.clone();
    // Allocated only when a prefill admission pool is configured. With the
    // default (no `prefill_concurrency`) the guard is always `None`, so an
    // unconditional `Rc<RefCell<_>>` would be per-turn overhead for a cell that
    // is only ever `take()`n empty.
    let prefill_guard = prefill_guard.map(|guard| Rc::new(RefCell::new(Some(guard))));
    let prefill_for_first_token = prefill_guard.clone();
    let prefill_for_terminal = prefill_guard.clone();
    let runtime_for_completion = runtime.clone();
    let state_for_completion = state.clone();
    let issued = runtime.issue_turn_with_hooks(
        turn,
        scheduled_ns,
        None,
        Box::new(move |_ttft_ns| {
            if let Some(cell) = &prefill_for_first_token {
                cell.borrow_mut().take();
            }
        }),
        Box::new(move |credit, outcome| {
            Box::pin(async move {
                // Terminal is the fallback for errors, cancellation, or an empty
                // response that never produced the first-token callback.
                if let Some(cell) = &prefill_for_terminal {
                    cell.borrow_mut().take();
                }
                // Borrowed from the credit the runtime lends this callback;
                // the session release below needs the id, not an owned copy.
                let correlation_id = credit.x_correlation_id.as_str();
                if connect_failure_backoff {
                    state_for_completion.observe_terminal(outcome, runtime_for_completion.now_ns());
                }
                // Abort policy latches transport failures only; cancellations and
                // admission rejections remain ordinary terminal outcomes.
                if on_failure.is_abort()
                    && matches!(outcome.terminal, ReplayTerminalStatus::Failed)
                {
                    state_for_completion.fail(format!(
                        "request-rate turn {correlation_id:?} failed under abort-on-failure policy"
                    ));
                    state_for_completion.release_session(correlation_id);
                    return;
                }
                if credit.is_final_turn() {
                    state_for_completion.release_session(correlation_id);
                    return;
                }
                if state_for_completion.has_failed() || !runtime_for_completion.can_issue(false) {
                    state_for_completion.release_session(correlation_id);
                    return;
                }

                // A truncated non-final root turn ends its conversation: the
                // remaining prompts assume a complete prior answer, so sending
                // them would measure off-distribution generations. The
                // truncated turn stays measured.
                let end_on_truncation = crate::multiturn::ends_conversation_on_truncation(
                    conversations.borrow().end_conversation_on_truncation(),
                    credit,
                    outcome,
                );
                if end_on_truncation {
                    let skipped = crate::multiturn::turns_skipped_on_truncation(credit);
                    if let Err(error) =
                        runtime_for_completion.end_conversation_on_truncation(correlation_id, skipped)
                    {
                        state_for_completion.fail(format!(
                            "request-rate truncation retirement failed for {correlation_id:?}: {error}"
                        ));
                    }
                    state_for_completion.release_session(correlation_id);
                    return;
                }

                let capture = conversations
                    .borrow()
                    .prepare_reply_capture(credit, outcome.to_turn_response());
                let response = capture.await;
                if state_for_completion.has_failed() || !runtime_for_completion.can_issue(false) {
                    state_for_completion.release_session(correlation_id);
                    return;
                }
                let next_turn = match response.and_then(|response| {
                    conversations.borrow().next_turn_by_id(credit, response, aiperf_core::dispatch::turn::TurnBuildOptions { phase: runtime_for_completion.credit_phase(), ..Default::default() })
                }) {
                    Ok(Some(turn)) => turn,
                    Ok(None) => {
                        state_for_completion.release_session(correlation_id);
                        return;
                    }
                    Err(error) => {
                        state_for_completion.fail(format!(
                            "request-rate continuation materialization failed for {correlation_id:?}: {error:#}"
                        ));
                        state_for_completion.release_session(correlation_id);
                        return;
                    }
                };

                let delay_ns = match next_turn.delay_ms {
                    Some(delay_ms) => match milliseconds_to_ns(delay_ms) {
                        Ok(delay_ns) if delay_ns >= 0 => delay_ns,
                        Ok(_) => {
                            state_for_completion.fail(format!(
                                "request-rate continuation {correlation_id:?} has negative think time"
                            ));
                            state_for_completion.release_session(correlation_id);
                            return;
                        }
                        Err(error) => {
                            state_for_completion.fail(format!(
                                "request-rate continuation {correlation_id:?} has invalid think time: {error:#}"
                            ));
                            state_for_completion.release_session(correlation_id);
                            return;
                        }
                    },
                    None => 0,
                };
                if delay_ns == 0 {
                    state_for_completion.enqueue(next_turn);
                } else {
                    let state_for_delay = state_for_completion.clone();
                    runtime_for_completion.scheduler().schedule_later(
                        delay_ns,
                        Box::pin(async move {
                            if !state_for_delay.has_failed() {
                                state_for_delay.enqueue(next_turn);
                            }
                        }),
                    );
                }
            })
        }),
    );
    if !issued {
        if let Some(cell) = &prefill_guard {
            cell.borrow_mut().take();
        }
        state.release_session(&correlation_id);
    }
    issued
}

#[cfg(test)]
mod tests;
