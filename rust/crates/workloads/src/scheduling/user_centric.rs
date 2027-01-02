// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Per-user open-loop pacing with virtual-history steady-state seeding.
//!
//! The pure setup math lives in `crate::timing::plan_user_centric`; this module
//! binds the plan to sampled sessions, schedules initial users, maintains a
//! deterministic absolute spawn heap, paces each continuation at
//! `max(now, previous_send + turn_gap)`, holds an optional session slot from
//! turn 0 through the final response, holds an optional prefill slot on every
//! turn from dispatch until its first token (terminal completion is the
//! fallback release), and exposes passive adaptive user control.

use std::cell::{Cell, OnceCell, RefCell};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashSet};
use std::rc::Rc;

use crate::adaptive::{SlotGuard, SlotPool};
use crate::timing::plan_user_centric;
use crate::timing::user_centric::next_replacement_spawn_ns;
use aiperf_core::model::distributed::{ModuloWorkerGroupPartition, WorkerGroupPartition};
use anyhow::{Result, anyhow, bail};
use async_trait::async_trait;
use rustc_hash::FxHashMap;
use tokio::sync::Notify;

use crate::multiturn::ConversationSource;
use crate::scheduling::scheduled::{ScheduledRuntime, UserControlSnapshot, Workload};
use crate::timing::scheduler::LocalTaskScheduler;
use aiperf_core::dispatch::turn::{SampledSession, TurnToSend};

/// User-centric workload configuration.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UserCentricConfig {
    /// Initial number of simulated users.
    pub num_users: usize,
    /// Aggregate request rate across those users, in requests per second.
    pub request_rate: f64,
    /// Optional concurrent-session ceiling. `None` preserves strict open-loop
    /// churn; `Some` is the documented closed-loop exception.
    pub concurrency: Option<usize>,
    /// Optional prefill admission cap. `Some` bounds how many of this phase's
    /// requests may sit between dispatch and first token at once; the slot is
    /// acquired per turn (first turns and continuations alike) and released
    /// when the first token arrives, with terminal completion as the fallback.
    pub prefill_concurrency: Option<usize>,
}

impl UserCentricConfig {
    fn validate(self) -> Result<Self> {
        if self.num_users == 0 {
            bail!("num_users must be set and non-zero for user-centric rate mode");
        }
        if !self.request_rate.is_finite() || self.request_rate <= 0.0 {
            bail!("request_rate must be set and positive for user-centric rate mode");
        }
        if self.concurrency == Some(0) {
            bail!("user-centric concurrency must be positive");
        }
        if self.prefill_concurrency == Some(0) {
            bail!("user-centric prefill_concurrency must be positive");
        }
        Ok(self)
    }
}

/// The authored user-centric cohort and this shard's place in it.
///
/// The virtual-history steady-state seeding belongs to the *authored* cohort,
/// not to a shard: `plan_user_centric` derives each seeded user's remaining-turn
/// cap from the cohort size (`session_age = virtual_age / num_users`), so a
/// shard that re-plans from its own sliced `users` does not reproduce the
/// authored seeding. At maximal sharding (`workers == users`) every shard's plan
/// is a single fresh user and no shard starts in steady state, which is the one
/// thing the seeding exists to provide.
#[derive(Clone, Copy, Debug)]
pub struct AuthoredUserCentricCohort {
    /// The authored user count, before the phase slicer partitioned it.
    pub users: usize,
    /// The authored aggregate request rate, before the slicer scaled it.
    pub request_rate: f64,
    /// This shard's index in the thread-per-core partition.
    pub thread_id: u32,
    /// The spawned thread count the authored `users` were sliced across.
    pub workers: u32,
}

impl AuthoredUserCentricCohort {
    /// This shard's share of the authored initial users, under the same
    /// round-robin residue rule the phase slicer applies to `users`
    /// (`position % workers == thread_id`), so the shards' shares reconstruct
    /// the authored cohort exactly.
    ///
    /// `plan_user_centric` emits exactly one entry per authored user (the single
    /// virtually-done user is skipped and its fresh replacement appended), so the
    /// residue class over `initial_users` has the same cardinality as the
    /// slicer's `owned_users` for this thread.
    fn shard_initial_users(
        &self,
        avg_session_turns: usize,
    ) -> (Vec<crate::timing::user_centric::InitialUser>, u64) {
        let plan = plan_user_centric(self.users, avg_session_turns, self.request_rate);
        let next_user_id = plan
            .initial_users
            .iter()
            .map(|user| user.user_id)
            .max()
            .unwrap_or(0)
            .saturating_add(1);
        let workers = self.workers.max(1);
        let share = plan
            .initial_users
            .iter()
            .enumerate()
            .filter(|(index, _)| (*index as u32) % workers == self.thread_id % workers)
            .map(|(_, user)| *user)
            .collect();
        (share, next_user_id)
    }
}

/// This phase's residue in the run's user-centric phase axis.
///
/// Every user-centric phase builds its own [`UserCentricWorkload`], and each
/// workload's plan mints the same dense local user-id sequence, so without a
/// phase scope two phases in one run re-issue each other's
/// `metadata.x_correlation_id` values for different sessions — and consumers
/// group by that id alone (it is documented as the unique user-session
/// identifier). The scope
/// maps the phase-local id `l` to `l * count + ordinal`, so each phase mints
/// into its own residue class of the run-global id space and the exported id
/// stays unique across phases. The churn allocator continues the same class
/// from the remapped `next_user_id`, advancing by `count`.
///
/// The single-phase run is the identity scope `(0, 1)`: every id maps to
/// itself, so the pinned oracle's dense sequence is byte-identical. The phase
/// list — and with it every phase's `(ordinal, count)` — is fixed at plan
/// time and identical on every shard and worker group, so the mapping needs
/// no runtime coordination. The controller-owned distributed path already
/// scopes its cursor ids by phase (`user-p{phase}-{id}` in
/// `aiperf_engine::distributed::user_centric_cursor`); this scope gives
/// the engine-issued path the same run-global uniqueness while keeping the
/// field a plain decimal string.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct UserCentricPhaseScope {
    ordinal: u32,
    count: u32,
}

impl UserCentricPhaseScope {
    /// The identity scope: a run with a single user-centric phase maps every
    /// id to itself, preserving the pinned oracle's dense sequence.
    pub const fn single() -> Self {
        Self {
            ordinal: 0,
            count: 1,
        }
    }

    /// A non-identity scope: `ordinal` is this phase's position among the
    /// run's user-centric phases, `count` their total. `ordinal` must be
    /// strictly below `count`.
    pub fn new(ordinal: u32, count: u32) -> Result<Self> {
        if count == 0 || ordinal >= count {
            bail!("user-centric phase scope ({ordinal}, {count}) requires ordinal < count");
        }
        Ok(Self { ordinal, count })
    }

    /// Map a phase-local user id into this phase's run-global residue class.
    fn map_id(self, local_id: u64) -> u64 {
        local_id
            .wrapping_mul(u64::from(self.count))
            .wrapping_add(u64::from(self.ordinal))
    }

    /// The stride between this phase's consecutive churn-allocated ids.
    fn id_stride(self) -> u64 {
        u64::from(self.count)
    }
}

struct User {
    user_id: u64,
    next_send_ns: i64,
    max_turns: usize,
    order: usize,
    session_guard: Option<SlotGuard>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct SpawnEntry {
    at_ns: i64,
    seq_no: u64,
}

impl Ord for SpawnEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reverse chronological order so BinaryHeap pops the earliest entry.
        other
            .at_ns
            .cmp(&self.at_ns)
            .then_with(|| other.seq_no.cmp(&self.seq_no))
    }
}

impl PartialOrd for SpawnEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Single-owner pool for per-user timing, churn, and adaptive state.
pub struct UserPool {
    /// Keyed by the session correlation id, which this pool mints itself as the
    /// decimal form of a dense `user_id`. A single turn performs 2–6 lookups
    /// here, so the keys are hashed with `FxHashMap` rather than SipHash: they
    /// are internally generated, not hostile input.
    users: RefCell<FxHashMap<String, User>>,
    /// Live caller identities owning exactly one source retirement. This is
    /// populated with or without cache-bust markers so duplicate predecessor
    /// cleanup cannot consume a later successor's retention ownership.
    identity_retention: RefCell<HashSet<String>>,
    identity_retention_closed: Cell<bool>,
    has_marker_source: bool,
    target_users: Cell<usize>,
    adaptive_enabled: Cell<bool>,
    request_rate: f64,
    stagger_ns: i64,
    turn_gap_ns: Cell<i64>,
    /// Next run-global user id this phase's shard mints. Ids are already
    /// mapped into the cell's composed residue class (see
    /// [`UserCentricWorkload::with_prefill_slots`]), so the counter advances by
    /// `id_stride`, not one.
    next_user_id: Cell<u64>,
    /// Stride between consecutive user ids — the composed modulus: the run's
    /// user-centric phase count times the `(worker_group × thread)` grid
    /// modulus. `1` for a single-phase single-issuer run.
    id_stride: u64,
    spawns: RefCell<BinaryHeap<SpawnEntry>>,
    next_spawn_seq: Cell<u64>,
    queue_initialized: Cell<bool>,
    queue_changed: Notify,
    retired_user_cancellations: Cell<usize>,
    session_slots: Option<Rc<SlotPool>>,
    prefill_slots: Option<Rc<SlotPool>>,
}

impl UserPool {
    fn new(
        config: UserCentricConfig,
        stagger_ns: i64,
        turn_gap_ns: i64,
        next_user_id: u64,
        id_stride: u64,
        has_marker_source: bool,
        prefill_slots: Option<Rc<SlotPool>>,
    ) -> Rc<Self> {
        Rc::new(Self {
            users: RefCell::new(FxHashMap::default()),
            identity_retention: RefCell::new(HashSet::new()),
            identity_retention_closed: Cell::new(false),
            has_marker_source,
            target_users: Cell::new(config.num_users),
            adaptive_enabled: Cell::new(false),
            request_rate: config.request_rate,
            stagger_ns,
            turn_gap_ns: Cell::new(turn_gap_ns),
            next_user_id: Cell::new(next_user_id),
            id_stride,
            spawns: RefCell::new(BinaryHeap::new()),
            next_spawn_seq: Cell::new(0),
            queue_initialized: Cell::new(false),
            queue_changed: Notify::new(),
            retired_user_cancellations: Cell::new(0),
            session_slots: config
                .concurrency
                .map(|limit| Rc::new(SlotPool::new(limit))),
            prefill_slots,
        })
    }

    fn retain_identity(&self, correlation_id: &str) -> Result<()> {
        if self.identity_retention_closed.get() {
            bail!("user-centric identity retention is closed");
        }
        self.identity_retention
            .borrow_mut()
            .insert(correlation_id.to_owned());
        Ok(())
    }

    fn release_retained_source(
        &self,
        source: &RefCell<Box<dyn ConversationSource>>,
        correlation_id: &str,
    ) {
        let source = source.borrow();
        if self.has_marker_source {
            source.release_marker(correlation_id);
        }
        // Identity and walker retirement do not depend on marker allocation.
        source.retire_conversation_identity(correlation_id);
    }

    // A late predecessor callback must not revoke a successor's numeric caller.
    fn release_identity(
        &self,
        source: &RefCell<Box<dyn ConversationSource>>,
        correlation_id: &str,
    ) {
        let owned = self.identity_retention.borrow_mut().remove(correlation_id);
        if owned {
            self.release_retained_source(source, correlation_id);
        }
    }

    fn close_identity_retention(&self, source: &RefCell<Box<dyn ConversationSource>>) {
        self.identity_retention_closed.set(true);
        let retained = std::mem::take(&mut *self.identity_retention.borrow_mut());
        for key in retained {
            self.release_retained_source(source, &key);
        }
    }

    fn insert_user(
        &self,
        user_id: u64,
        session: &SampledSession,
        next_send_ns: i64,
        max_turns: usize,
        order: usize,
    ) -> Result<()> {
        if self.users.borrow().contains_key(&session.x_correlation_id) {
            bail!("duplicate user correlation id {}", session.x_correlation_id);
        }
        self.users.borrow_mut().insert(
            session.x_correlation_id.clone(),
            User {
                user_id,
                next_send_ns,
                max_turns,
                order,
                session_guard: None,
            },
        );
        Ok(())
    }

    fn set_initial_send(&self, correlation_id: &str, at_ns: i64) -> Result<()> {
        let mut users = self.users.borrow_mut();
        let user = users
            .get_mut(correlation_id)
            .ok_or_else(|| anyhow!("user not found for x_correlation_id: {correlation_id}"))?;
        user.next_send_ns = at_ns;
        Ok(())
    }

    fn user_id(&self, correlation_id: &str) -> Option<u64> {
        self.users
            .borrow()
            .get(correlation_id)
            .map(|user| user.user_id)
    }

    fn max_turns(&self, correlation_id: &str) -> Option<usize> {
        self.users
            .borrow()
            .get(correlation_id)
            .map(|user| user.max_turns)
    }

    fn order(&self, correlation_id: &str) -> Option<usize> {
        self.users
            .borrow()
            .get(correlation_id)
            .map(|user| user.order)
    }

    async fn acquire_session_slot(&self, correlation_id: &str) -> bool {
        let Some(slots) = self.session_slots.clone() else {
            return self.users.borrow().contains_key(correlation_id);
        };
        if self
            .users
            .borrow()
            .get(correlation_id)
            .is_some_and(|user| user.session_guard.is_some())
        {
            return true;
        }
        let guard = slots.acquire().await;
        let mut users = self.users.borrow_mut();
        let Some(user) = users.get_mut(correlation_id) else {
            drop(guard);
            return false;
        };
        user.session_guard = Some(guard);
        true
    }

    /// Acquire one prefill admission slot for a turn about to dispatch.
    ///
    /// Every turn — a user's first and each continuation — holds a slot from
    /// issuance until the response's first token (oracle parity). Awaiting a
    /// saturated pool parks only this user's turn task; the spawn pump and
    /// every other user's scheduled turns keep running, and the park always
    /// resolves because each in-flight holder releases on its first token or
    /// terminal callback.
    async fn acquire_prefill_slot(&self) -> Option<SlotGuard> {
        match &self.prefill_slots {
            Some(slots) => Some(slots.acquire().await),
            None => None,
        }
    }

    fn pace_next(&self, correlation_id: &str, now_ns: i64) -> Result<i64> {
        let mut users = self.users.borrow_mut();
        let user = users
            .get_mut(correlation_id)
            .ok_or_else(|| anyhow!("user not found for x_correlation_id: {correlation_id}"))?;
        user.next_send_ns = now_ns.max(user.next_send_ns.saturating_add(self.turn_gap_ns.get()));
        Ok(user.next_send_ns)
    }

    fn retire(&self, correlation_id: &str) {
        self.users.borrow_mut().remove(correlation_id);
    }

    fn active_user_count(&self) -> usize {
        self.users.borrow().len()
    }

    fn should_spawn(&self) -> bool {
        !self.adaptive_enabled.get() || self.active_user_count() < self.target_users.get()
    }

    fn should_spawn_replacement(&self) -> bool {
        !self.adaptive_enabled.get() || self.active_user_count() <= self.target_users.get()
    }

    fn push_spawn(&self, at_ns: i64) {
        let seq_no = self.next_spawn_seq.get();
        self.next_spawn_seq.set(seq_no.wrapping_add(1));
        self.spawns.borrow_mut().push(SpawnEntry { at_ns, seq_no });
        self.queue_changed.notify_waiters();
    }

    fn peek_spawn(&self) -> Option<i64> {
        self.spawns.borrow().peek().map(|entry| entry.at_ns)
    }

    fn pop_due_spawn(&self, now_ns: i64) -> Option<i64> {
        let mut spawns = self.spawns.borrow_mut();
        if spawns.peek().is_some_and(|entry| entry.at_ns <= now_ns) {
            spawns.pop().map(|entry| entry.at_ns)
        } else {
            None
        }
    }

    fn defer_spawn(&self, now_ns: i64) {
        self.push_spawn(now_ns.saturating_add(self.stagger_ns));
    }

    fn schedule_replacement(&self, spawned_at_ns: i64, max_turns: usize) {
        if self.should_spawn_replacement() {
            self.push_spawn(next_replacement_spawn_ns(
                spawned_at_ns,
                max_turns,
                self.turn_gap_ns.get(),
            ));
        }
    }

    fn schedule_replacement_for_user(
        &self,
        correlation_id: &str,
        spawned_at_ns: i64,
    ) -> Result<()> {
        let max_turns = self
            .max_turns(correlation_id)
            .ok_or_else(|| anyhow!("user not found for x_correlation_id: {correlation_id}"))?;
        self.schedule_replacement(spawned_at_ns, max_turns);
        Ok(())
    }

    fn allocate_user_id(&self) -> u64 {
        let id = self.next_user_id.get();
        self.next_user_id.set(id.wrapping_add(self.id_stride));
        id
    }

    fn snapshot(&self) -> UserControlSnapshot {
        let active = self.active_user_count();
        let target = self.target_users.get();
        UserControlSnapshot {
            target_value: target,
            actual_value: active,
            active_users: active,
            retiring_users: active.saturating_sub(target),
            cancelled: self.retired_user_cancellations.get(),
        }
    }
}

/// Adaptive-control seam for user-centric workloads.
pub trait UserTargetController {
    /// Current target user count.
    fn target_users(&self) -> usize;

    /// Change the target at `now_ns`. Scale-up schedules new users at staggered
    /// offsets; scale-down drains excess users by suppressing replacements.
    fn set_target_users(&self, value: usize, now_ns: i64) -> Result<()>;

    /// Current target/actual/retiring snapshot.
    fn snapshot(&self) -> UserControlSnapshot;
}

/// Cloneable handle implementing [`UserTargetController`].
#[derive(Clone)]
pub struct UserCentricControl {
    pool: Rc<UserPool>,
}

impl UserTargetController for UserCentricControl {
    fn target_users(&self) -> usize {
        self.pool.target_users.get()
    }

    fn set_target_users(&self, value: usize, now_ns: i64) -> Result<()> {
        if value == 0 {
            bail!("target users must be positive");
        }
        let old_target = self.pool.target_users.replace(value);
        self.pool.adaptive_enabled.set(true);
        self.pool
            .turn_gap_ns
            .set(crate::scheduling::time_units::seconds_to_ns(
                value as f64 / self.pool.request_rate,
            )?);
        if self.pool.queue_initialized.get() && value > old_target {
            for slot in 0..(value - old_target) {
                self.pool
                    .push_spawn(now_ns.saturating_add(slot as i64 * self.pool.stagger_ns));
            }
        }
        Ok(())
    }

    fn snapshot(&self) -> UserControlSnapshot {
        self.pool.snapshot()
    }
}

impl crate::adaptive::UserTarget for UserCentricControl {
    fn set_target_users(
        &self,
        value: usize,
        now_ns: i64,
    ) -> Result<(), crate::adaptive::AdaptiveError> {
        UserTargetController::set_target_users(self, value, now_ns)
            .map_err(|error| crate::adaptive::AdaptiveError::Actuator(error.to_string()))
    }

    fn user_control_snapshot(&self) -> crate::adaptive::ControlSnapshot {
        let snapshot = UserTargetController::snapshot(self);
        crate::adaptive::ControlSnapshot {
            target_value: snapshot.target_value as f64,
            actual_value: snapshot.actual_value as f64,
            active_users: Some(snapshot.active_users),
            retiring_users: Some(snapshot.retiring_users),
            cancelled: Some(snapshot.cancelled),
        }
    }
}

#[derive(Clone)]
struct InitialUser {
    turn: TurnToSend,
}

/// User-centric plan with a cohort bound once during phase setup.
pub struct UserCentricWorkload {
    source: Rc<RefCell<Box<dyn ConversationSource>>>,
    pool: Rc<UserPool>,
    phase: aiperf_core::model::exchange::credit::CreditPhase,
    planned_users: Vec<crate::timing::user_centric::InitialUser>,
    initial_users: OnceCell<Result<Vec<InitialUser>, String>>,
}

impl UserCentricWorkload {
    /// Validate the deterministic virtual-history plan without sampling sessions.
    /// Phase setup binds its initial users before the lifecycle start timestamp.
    ///
    /// The prefill admission pool is built privately from
    /// `config.prefill_concurrency`; engine callers that resolve a shared
    /// phase pool (seamless cross-phase debt) use [`Self::with_prefill_slots`]
    /// instead.
    ///
    /// This is the single-phase single-issuer constructor: both id scopes are
    /// the identity partition, so exported `x_correlation_id` values keep the
    /// pinned oracle's dense sequence.
    pub fn new(
        config: UserCentricConfig,
        source: Box<dyn ConversationSource>,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<Self> {
        let prefill_slots = config
            .prefill_concurrency
            .map(|limit| Rc::new(SlotPool::new(limit)));
        Self::with_prefill_slots(
            config,
            source,
            prefill_slots,
            phase,
            None,
            ModuloWorkerGroupPartition::direct(),
            UserCentricPhaseScope::single(),
        )
    }

    /// Validate the unbound plan with an injected prefill admission pool.
    ///
    /// `config.prefill_concurrency` must be `Some` exactly when `prefill_slots`
    /// is `Some`: the authored cap remains the validation surface while the
    /// pool is the admission authority. An injected pool's limit is owned by
    /// the caller (the engine's per-phase `SlotPoolPhaseResources::configure`
    /// applies the phase's authored value), so this constructor never resizes
    /// it. A privately built pool starts at the authored limit directly.
    ///
    /// `id_scope` is this shard's residue in the run's `(worker_group × thread)`
    /// grid, `phase_scope` this phase's residue in the run's user-centric phase
    /// axis. The plan mints per-phase-shard-local user ids `1..=n`; they are
    /// remapped first by the phase scope (`local * phases + ordinal`), then by
    /// the shard scope (the phase-mapped id's `* stride + index`), so the
    /// exported session correlation id (`metadata.x_correlation_id` —
    /// documented as the unique user-session identifier) stays unique across
    /// every phase and every shard instead of each cell re-issuing the same
    /// dense sequence. The composed mapping is `local * (phases * stride) +
    /// ordinal * stride + index` with churn stride `phases * stride` — the
    /// shard scope's own round-robin law
    /// ([`ModuloWorkerGroupPartition`], the issuance authority's global
    /// dispatch-ordinal reconstruction) applied on top of the phase axis. The
    /// identity scopes `(0, 1)` on both axes map every id to itself,
    /// preserving the pinned oracle's single-phase single-issuer sequence
    /// exactly.
    pub fn with_prefill_slots(
        config: UserCentricConfig,
        source: Box<dyn ConversationSource>,
        prefill_slots: Option<Rc<SlotPool>>,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
        authored_cohort: Option<AuthoredUserCentricCohort>,
        id_scope: ModuloWorkerGroupPartition,
        phase_scope: UserCentricPhaseScope,
    ) -> Result<Self> {
        let config = config.validate()?;
        if config.prefill_concurrency.is_some() != prefill_slots.is_some() {
            bail!(
                "user-centric prefill pool presence ({}) must match the authored \
                 prefill_concurrency ({:?})",
                prefill_slots.is_some(),
                config.prefill_concurrency
            );
        }
        // The DRAW corpus, not the enumeration corpus: averaging a population the
        // source does not sample would shape the virtual-history plan for the
        // wrong conversations. This mean sets `session_lifetime` (hence
        // every seeded user's turn cap and the coprime `spacing_step`) and gates
        // the `average turns >= 2` admission below, so a residue class whose mean
        // turn count differs from the corpus mean would also reject runs the
        // corpus admits — a hard failure whose presence depended on `workers`.
        // `Independent` shards keep the residue basis: there the shard's draw and its
        // enumeration are the same self-contained sub-corpus.
        let average_turns = {
            let corpus = source.sampled_conversations();
            let count = corpus.len();
            if count == 0 {
                bail!("user-centric conversation dataset cannot be empty");
            }
            corpus
                .map(|conversation| conversation.turns.len())
                .sum::<usize>() as f64
                / count as f64
        };
        let rounded_turns = average_turns.round_ties_even() as usize;
        if rounded_turns < 2 {
            bail!("user-centric mode requires multi-turn conversations (average turns >= 2)");
        }
        let plan = plan_user_centric(config.num_users, rounded_turns, config.request_rate);
        // A sharded phase reproduces the *authored* cohort's seeding: this shard
        // binds its residue class of the authored initial users, while `stagger`,
        // `turn_gap` and `rate` stay the shard's own sliced values (pacing is
        // already correct and must not move).
        let (mut planned_users, authored_next_user_id) = match authored_cohort {
            Some(cohort) => cohort.shard_initial_users(rounded_turns),
            None => {
                let next_user_id = plan
                    .initial_users
                    .iter()
                    .map(|user| user.user_id)
                    .max()
                    .unwrap_or(0)
                    .saturating_add(1);
                (plan.initial_users.clone(), next_user_id)
            }
        };
        // First remap the phase's local ids into the phase's residue of the
        // run's user-centric phase axis (`local * phases + ordinal`), covering
        // the seeded plan and the cohort arm uniformly; the identity scope of
        // a single-phase run maps every id to itself.
        for user in &mut planned_users {
            user.user_id = phase_scope.map_id(user.user_id);
        }
        let phase_mapped_next = phase_scope.map_id(authored_next_user_id);
        // Then remap the phase-mapped ids into this shard's run-global residue
        // class (`mapped * stride + index`): the exported session correlation
        // id (`metadata.x_correlation_id`) stays unique across phases AND
        // shards even where two cells' plans minted the same local id — the
        // cohort share itself only guarantees uniqueness across the *initial*
        // users. The churn allocator continues the same composed class past
        // the authored plan's mapped end — stride `phases * shard_modulus`, so
        // a replacement can collide with neither another cell's initial users
        // nor its churn. The wrong composition (churn stride `phases` alone)
        // collides cross-shard under multi-phase sharded runs; the composed
        // stride is pinned by
        // `composed_phase_and_shard_scopes_mint_disjoint_ids`.
        let id_index = u64::from(id_scope.worker_group_id());
        let shard_stride = u64::from(id_scope.worker_group_count());
        for user in &mut planned_users {
            user.user_id = user
                .user_id
                .wrapping_mul(shard_stride)
                .wrapping_add(id_index);
        }
        let next_user_id = phase_mapped_next
            .wrapping_mul(shard_stride)
            .wrapping_add(id_index);
        let id_stride = phase_scope.id_stride().wrapping_mul(shard_stride);
        let pool = UserPool::new(
            config,
            plan.stagger_ns,
            plan.turn_gap_ns,
            next_user_id,
            id_stride,
            source.cache_bust_phase().is_some(),
            prefill_slots,
        );

        Ok(Self {
            source: Rc::new(RefCell::new(source)),
            pool,
            phase,
            planned_users,
            initial_users: OnceCell::new(),
        })
    }

    fn prepared_initial_users(&self) -> Result<&[InitialUser]> {
        self.initial_users
            .get_or_init(|| {
                let prepare = || -> Result<Vec<InitialUser>> {
                    let mut source = self.source.borrow_mut();
                    let mut initial_users = Vec::with_capacity(self.planned_users.len());
                    for planned in self.planned_users.iter() {
                        let correlation_id = planned.user_id.to_string();
                        self.pool.retain_identity(&correlation_id)?;
                        let sampled = source.next(Some(correlation_id))?;
                        // The fresh t=0 replacement uses its actual sampled
                        // length, not the sampler-free virtual-history mean. It
                        // is the `order == 0` entry, which a shard's share may
                        // hold anywhere rather than last.
                        let cap = if planned.order == 0 {
                            None
                        } else {
                            Some(planned.max_turns)
                        };
                        let turn = sampled.build_first_turn(
                            cap,
                            aiperf_core::dispatch::turn::TurnBuildOptions {
                                phase: self.phase,
                                ..Default::default()
                            },
                        )?;
                        self.pool.insert_user(
                            planned.user_id,
                            &sampled,
                            0,
                            turn.num_turns,
                            planned.order,
                        )?;
                        initial_users.push(InitialUser { turn });
                    }
                    Ok(initial_users)
                };
                // Partial preparation consumes the shared source; retries must
                // preserve that failure rather than sampling another cohort.
                let prepared = prepare();
                if prepared.is_err() {
                    self.pool.close_identity_retention(self.source.as_ref());
                }
                prepared.map_err(|error| format!("{error:#}"))
            })
            .as_ref()
            .map(Vec::as_slice)
            .map_err(|error| anyhow!("{error}"))
    }

    /// Adaptive target handle for ramping controllers.
    pub fn control(&self) -> UserCentricControl {
        UserCentricControl {
            pool: self.pool.clone(),
        }
    }

    /// Session admission pool consumed by phase ramps and adaptive actuators.
    pub fn session_slots(&self) -> Option<Rc<SlotPool>> {
        self.pool.session_slots.clone()
    }

    /// Prefill admission pool, when `prefill_concurrency` is configured.
    pub fn prefill_slots(&self) -> Option<Rc<SlotPool>> {
        self.pool.prefill_slots.clone()
    }
}

#[async_trait(?Send)]
impl Workload for UserCentricWorkload {
    fn name(&self) -> &'static str {
        "user_centric_rate"
    }

    async fn setup(&self) -> Result<()> {
        self.prepared_initial_users().map(|_| ())
    }

    async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> Result<()> {
        let initial_users = self.prepared_initial_users()?;
        self.pool.queue_initialized.set(true);

        // Initial steady state: all first turns are registered up front at their
        // absolute order*stagger targets, then each target seeds one replacement.
        for initial in initial_users {
            let order = self
                .pool
                .order(&initial.turn.x_correlation_id)
                .ok_or_else(|| anyhow!("initial user disappeared before execution"))?;
            let target_ns = runtime
                .phase_start_ns()
                .saturating_add(order as i64 * self.pool.stagger_ns);
            self.pool
                .set_initial_send(&initial.turn.x_correlation_id, target_ns)?;
            self.pool
                .schedule_replacement_for_user(&initial.turn.x_correlation_id, target_ns)?;
            schedule_user_turn(
                runtime.clone(),
                self.source.clone(),
                self.pool.clone(),
                initial.turn.clone(),
                target_ns,
            );
        }

        // Open-loop churn pump. It awaits only clock pacing and the optional
        // session slot; HTTP completion remains in independent dispatch tasks.
        while runtime.can_issue(false) {
            let Some(target_ns) = self.pool.peek_spawn() else {
                // The queue can be empty transiently during adaptive drain.
                let changed = self.pool.queue_changed.notified();
                let stop = runtime.wait_until_or_stop(runtime.now_ns().saturating_add(100_000_000));
                tokio::pin!(changed);
                tokio::pin!(stop);
                tokio::select! {
                    _ = &mut changed => continue,
                    keep_running = &mut stop => {
                        if !keep_running { break; }
                        continue;
                    }
                }
            };

            let changed = self.pool.queue_changed.notified();
            let wait = runtime.wait_until_or_stop(target_ns);
            tokio::pin!(changed);
            tokio::pin!(wait);
            let reached = tokio::select! {
                _ = &mut changed => false,
                reached = &mut wait => reached,
            };
            if !reached {
                if !runtime.can_issue(false) {
                    break;
                }
                continue;
            }
            let Some(spawn_ns) = self.pool.pop_due_spawn(runtime.now_ns()) else {
                continue;
            };

            if !self.pool.should_spawn() {
                self.pool.defer_spawn(runtime.now_ns());
                continue;
            }

            let user_id = self.pool.allocate_user_id();
            let correlation_id = user_id.to_string();
            self.pool.retain_identity(&correlation_id)?;
            let sampled = self.source.borrow_mut().next(Some(correlation_id))?;
            let turn = sampled.build_first_turn(
                None,
                aiperf_core::dispatch::turn::TurnBuildOptions {
                    phase: runtime.credit_phase(),
                    ..Default::default()
                },
            )?;
            let max_turns = turn.num_turns;
            self.pool
                .insert_user(user_id, &sampled, spawn_ns, max_turns, 0)?;
            if !issue_user_turn(
                runtime.clone(),
                self.source.clone(),
                self.pool.clone(),
                turn,
                spawn_ns,
            )
            .await
            {
                // A session-count bound can reject this new turn-0 while
                // already-started users still have continuations to drain.
                // Only terminate the pump when the less-restrictive any-turn
                // gate is also closed.
                if !runtime.can_issue(false) {
                    break;
                }
                continue;
            }
            self.pool
                .schedule_replacement_for_user(&sampled.x_correlation_id, spawn_ns)?;
        }

        runtime.scheduler().cancel_pending();
        runtime.scheduler().wait_idle().await;
        Ok(())
    }

    fn on_sending_complete(&self) {
        self.pool.close_identity_retention(self.source.as_ref());
    }

    fn user_control_snapshot(&self) -> Option<UserControlSnapshot> {
        Some(self.pool.snapshot())
    }
}

fn schedule_user_turn(
    runtime: Rc<ScheduledRuntime>,
    source: Rc<RefCell<Box<dyn ConversationSource>>>,
    pool: Rc<UserPool>,
    turn: TurnToSend,
    target_ns: i64,
) {
    let scheduler = runtime.scheduler();
    scheduler.schedule_at_ns(
        target_ns,
        Box::pin(async move {
            issue_user_turn(runtime, source, pool, turn, target_ns).await;
        }),
    );
}

async fn issue_user_turn(
    runtime: Rc<ScheduledRuntime>,
    source: Rc<RefCell<Box<dyn ConversationSource>>>,
    pool: Rc<UserPool>,
    turn: TurnToSend,
    target_ns: i64,
) -> bool {
    let correlation_id = turn.x_correlation_id.clone();
    let new_session = turn.turn_index == 0;
    if new_session {
        if !runtime.can_issue(true) {
            pool.retire(&correlation_id);
            pool.release_identity(source.as_ref(), &correlation_id);
            return false;
        }
        if !pool.acquire_session_slot(&correlation_id).await {
            pool.release_identity(source.as_ref(), &correlation_id);
            return false;
        }
        if !runtime.can_issue(true) {
            pool.retire(&correlation_id);
            pool.release_identity(source.as_ref(), &correlation_id);
            return false;
        }
    } else if !runtime.can_issue(false) {
        pool.retire(&correlation_id);
        pool.release_identity(source.as_ref(), &correlation_id);
        return false;
    }

    // Prefill admission, after the session and stop gates exactly as the
    // oracle orders them: EVERY turn —
    // turn 0 and each continuation — holds one slot from dispatch until the
    // response's first token. `acquire` parks only this user's turn task; the
    // park resolves because each in-flight holder releases on first token or
    // on its terminal callback below.
    let prefill_guard = pool.acquire_prefill_slot().await;
    if !runtime.can_issue(new_session) {
        drop(prefill_guard);
        pool.retire(&correlation_id);
        pool.release_identity(source.as_ref(), &correlation_id);
        return false;
    }

    let user_id = pool.user_id(&correlation_id);
    // Allocated only when a prefill admission pool is actually configured.
    // With the default (no `prefill_concurrency`) the guard is always `None`,
    // so an unconditional `Rc<RefCell<_>>` and its two refcount bumps would be
    // per-turn overhead for a cell that is only ever `take()`n empty.
    let prefill_guard = prefill_guard.map(|guard| Rc::new(RefCell::new(Some(guard))));
    let prefill_for_first_token = prefill_guard.clone();
    let prefill_for_terminal = prefill_guard.clone();
    let runtime_for_completion = runtime.clone();
    let source_for_completion = source.clone();
    let pool_for_completion = pool.clone();
    let issued = runtime.issue_turn_with_hooks(
        turn,
        target_ns,
        user_id,
        Box::new(move |_ttft_ns| {
            // The slot's purpose ends at the first token; releasing here
            // admits the next turn while this response streams out.
            if let Some(cell) = &prefill_for_first_token {
                cell.borrow_mut().take();
            }
        }),
        Box::new(move |credit, outcome| {
            Box::pin(async move {
                // Terminal is the fallback for an error, a cancellation, or an
                // empty response that never produced a first token.
                if let Some(cell) = &prefill_for_terminal {
                    cell.borrow_mut().take();
                }
                // Borrowed, not cloned: every consumer below takes `&str` and
                // `credit` outlives the whole block, so a fresh `String` per
                // completed turn would be pure allocation.
                let correlation_id = credit.x_correlation_id.as_str();
                if credit.is_final_turn() {
                    pool_for_completion.retire(correlation_id);
                    pool_for_completion
                        .release_identity(source_for_completion.as_ref(), correlation_id);
                    return;
                }
                if !runtime_for_completion.can_issue(false) {
                    pool_for_completion.retire(correlation_id);
                    pool_for_completion
                        .release_identity(source_for_completion.as_ref(), correlation_id);
                    return;
                }

                // A truncated non-final root turn ends its conversation: the
                // remaining prompts assume a complete prior answer, so sending
                // them would measure off-distribution generations. The
                // truncated turn stays measured.
                let end_on_truncation = crate::multiturn::ends_conversation_on_truncation(
                    source_for_completion
                        .borrow()
                        .end_conversation_on_truncation(),
                    credit,
                    outcome,
                );
                if end_on_truncation {
                    let skipped = crate::multiturn::turns_skipped_on_truncation(credit);
                    if let Err(error) = runtime_for_completion
                        .end_conversation_on_truncation(correlation_id, skipped)
                    {
                        // Same severity as the request-rate hook's run latch: a
                        // retirement fault means the session-turn reservation
                        // and the truncation counts disagree, which must not be
                        // a warning a reader can miss.
                        tracing::error!(
                            error = %error,
                            %correlation_id,
                            "user-centric truncation retirement failed"
                        );
                    }
                    pool_for_completion.retire(correlation_id);
                    pool_for_completion
                        .release_identity(source_for_completion.as_ref(), correlation_id);
                    return;
                }

                let capture = source_for_completion
                    .borrow()
                    .prepare_reply_capture(credit, outcome.to_turn_response());
                let response = capture.await;
                if !runtime_for_completion.can_issue(false) {
                    pool_for_completion.retire(correlation_id);
                    pool_for_completion
                        .release_identity(source_for_completion.as_ref(), correlation_id);
                    return;
                }
                let next_turn = {
                    match response.and_then(|response| {
                        source_for_completion.borrow().next_turn_by_id(
                            credit,
                            response,
                            aiperf_core::dispatch::turn::TurnBuildOptions {
                                phase: runtime_for_completion.credit_phase(),
                                ..Default::default()
                            },
                        )
                    }) {
                        Ok(Some(turn)) => turn,
                        Ok(None) => {
                            pool_for_completion.retire(correlation_id);
                            pool_for_completion
                                .release_identity(source_for_completion.as_ref(), correlation_id);
                            return;
                        }
                        Err(error) => {
                            tracing::warn!(
                                error = %error,
                                %correlation_id,
                                "user-centric continuation materialization failed"
                            );
                            pool_for_completion.retire(correlation_id);
                            pool_for_completion
                                .release_identity(source_for_completion.as_ref(), correlation_id);
                            return;
                        }
                    }
                };
                let next_target = match pool_for_completion
                    .pace_next(correlation_id, runtime_for_completion.now_ns())
                {
                    Ok(target) => target,
                    Err(error) => {
                        tracing::warn!(error = %error, "user-centric pacing failed");
                        pool_for_completion
                            .release_identity(source_for_completion.as_ref(), correlation_id);
                        return;
                    }
                };
                schedule_user_turn(
                    runtime_for_completion,
                    source_for_completion,
                    pool_for_completion,
                    next_turn,
                    next_target,
                );
            })
        }),
    );
    if !issued {
        pool.retire(&correlation_id);
        pool.release_identity(source.as_ref(), &correlation_id);
    }
    issued
}

#[cfg(test)]
mod tests;
