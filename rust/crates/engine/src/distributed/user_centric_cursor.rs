// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Controller-side user-centric arrival timing.
//!
//! A `user_centric` phase is not a fifth arrival-rate shape. It is a closed-loop
//! population simulation: `num_users` virtual users, each sending its own
//! session's turns `turn_gap = users / rate` apart, seeded at `t = 0` across
//! staggered virtual ages so cache pressure starts at steady state instead of
//! ramping from zero.
//!
//! # Why this is a cursor and not a new execution lane
//!
//! Under controller-owned routing a worker group owns no admission and no
//! arrival timing at all — [`build_controller_credit_phase_plan`] builds a
//! purely credit-driven workload whose only timing input is the credit stream
//! itself. So "when does user `u` send its next turn" is a question only the
//! controller asks, and the *only* thing a `user_centric` phase changes about
//! controller-owned routing is which credit is ready when. Session continuity,
//! placement, sticky binding, settlement, and per-turn materialization are
//! already exactly what the scheduled multi-turn path does.
//!
//! That makes this a [`ConversationCursor`] — the issuer's existing "what should
//! I issue next" seam — plus one additive trait method for *timed* readiness
//! ([`ConversationCursor::ready_at_ns`]), because a user-centric phase can have
//! nothing ready now, nothing in flight, and still owe work later. No new wire
//! message, no new credit kind, and no change to
//! [`aiperf_workloads::routing`] exists here.
//!
//! # What the controller reproduces, and what it cannot
//!
//! The pure virtual-history math is reused unchanged from
//! [`aiperf_workloads::timing::plan_user_centric`], so a controller-owned run seeds the same
//! population, the same per-user turn caps, and the same stagger a local run
//! does. What differs is conversation *selection*: a local run asks its sampler
//! for the next conversation, while the controller names absolute corpus
//! positions (`draw % conversations`), exactly as
//! [`CorpusConversationCursor`] already does for every other controller-owned
//! phase. That is the established controller-side addressing contract, not a
//! user-centric concession.
//!
//! [`build_controller_credit_phase_plan`]: crate::runtime::execute
//! [`CorpusConversationCursor`]: super::credit::issuer::CorpusConversationCursor

use std::cell::{Cell, RefCell};
use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap, HashSet, VecDeque};
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_workloads::adaptive::intervals::secs_to_ns;
use aiperf_workloads::routing::events::CreditReturnKind;
use aiperf_workloads::routing::ids::CorrelationId;
use aiperf_workloads::timing::plan_user_centric;
use aiperf_workloads::timing::user_centric::next_replacement_spawn_ns;

use super::credit::issuer::{
    ControllerCorpus, ConversationCursor, CreditIssuerError, CursorAdmission, PlannedCredit,
};

/// The authored `user_centric` population one controller-owned phase simulates.
///
/// Lowered at admission so the issuer never re-reads the authored config, and
/// carrying [`Self::average_turns`] because the plan's virtual ages are derived
/// from the corpus's mean session length — which the controller resolves once,
/// from the same turn vector its multi-turn cursor reads.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UserCentricShape {
    /// Initial simulated user population, and the adaptive controller's
    /// starting target.
    pub users: usize,
    /// Aggregate request rate across the whole population, in requests/second.
    /// `turn_gap = users / rate`, so this and [`Self::users`] jointly set the
    /// per-user cadence.
    pub request_rate: f64,
    /// Rounded mean turn count of the corpus, which sets every seeded user's
    /// virtual age and turn cap.
    pub average_turns: usize,
}

/// One entry in a time-ordered heap.
///
/// `seq` is a monotonic push ordinal, so two entries due at the same nanosecond
/// pop in push order rather than an arbitrary one — the heap is part of the
/// run's reproducible schedule, not an implementation detail.
#[derive(Clone, Debug, Eq, PartialEq)]
struct TimedEntry {
    at_ns: i64,
    seq: u64,
    /// The user this entry releases, or `None` for a new-user spawn slot.
    user: Option<CorrelationId>,
}

impl Ord for TimedEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Reversed so `BinaryHeap` pops the earliest entry.
        other
            .at_ns
            .cmp(&self.at_ns)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}

impl PartialOrd for TimedEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// One simulated user's live state.
struct ControllerUser {
    /// Absolute corpus position this user's session executes.
    conversation_index: u64,
    cache_bust: Option<aiperf_core::model::exchange::cache_bust::CacheBustMarker>,
    /// Scheduled send time of this user's most recent turn. The next turn is
    /// paced from this, never from when the previous one actually settled, so a
    /// slow response does not permanently shift a user off its cadence.
    last_send_ns: i64,
    /// Turns issued so far.
    turns_sent: u32,
    /// Turns this user will send before retiring, already capped by both its
    /// virtual age and its conversation's authored length.
    max_turns: u32,
}

/// A `user_centric` phase's session pool, held per user from its first turn to
/// its last.
///
/// The local workload acquires a session slot before a user's turn 0 and
/// releases it when the user retires (`crate::runtime::user_centric`). The
/// limit is read from the phase's concurrency actuator cell, so a
/// `concurrency_ramp` resizes the pool exactly as it resizes the local one. A
/// user whose first turn comes due with the pool full waits, in arrival order,
/// for the next retirement. Because each held session has at most one turn in
/// flight, the issuer's per-credit cap over the same cell never binds tighter
/// than this pool.
pub(crate) struct SessionAdmission {
    limit: RefCell<Option<Rc<Cell<Option<usize>>>>>,
    holders: RefCell<HashSet<CorrelationId>>,
    waiting: RefCell<VecDeque<CorrelationId>>,
}

impl SessionAdmission {
    fn unbounded() -> Self {
        Self {
            limit: RefCell::new(None),
            holders: RefCell::new(HashSet::new()),
            waiting: RefCell::new(VecDeque::new()),
        }
    }

    /// Whether `user` holds a slot after this call: it already did, or one was
    /// free. A user refused here must [`Self::wait`].
    fn try_acquire(&self, user: &CorrelationId) -> bool {
        let Some(limit) = self.limit.borrow().as_ref().and_then(|cell| cell.get()) else {
            return true;
        };
        let mut holders = self.holders.borrow_mut();
        if holders.contains(user) {
            return true;
        }
        if holders.len() >= limit {
            return false;
        }
        holders.insert(user.clone());
        true
    }

    fn wait(&self, user: CorrelationId) {
        self.waiting.borrow_mut().push_back(user);
    }

    /// Release a retiring user's slot (or its place in line), returning the
    /// longest-waiting user the freed capacity now admits.
    fn release(&self, user: &CorrelationId) -> Option<CorrelationId> {
        self.holders.borrow_mut().remove(user);
        self.waiting.borrow_mut().retain(|waiting| waiting != user);
        self.waiting.borrow_mut().pop_front()
    }
}

/// Shared, single-threaded population state.
///
/// Held behind an [`Rc`] because the adaptive `users` actuator retargets it from
/// a `spawn_local` driver task while the issue loop reads it — the same sharing
/// discipline every other controller-side actuator target already uses. Nothing
/// here is `Send`, and nothing needs to be.
pub struct ControllerUserPool {
    users: RefCell<HashMap<CorrelationId, ControllerUser>>,
    /// Users whose next turn is scheduled, and when.
    ready: RefCell<BinaryHeap<TimedEntry>>,
    /// Times at which a brand-new user is spawned (open-loop churn).
    spawns: RefCell<BinaryHeap<TimedEntry>>,
    next_seq: Cell<u64>,
    next_user_id: Cell<u64>,
    /// Monotonic corpus draw ordinal; the corpus position is `draw % conversations`.
    /// Phase index, so two `user_centric` phases in one run never mint the same
    /// correlation id and collide in the router's sticky table.
    phase_index: u32,
    stagger_ns: i64,
    turn_gap_ns: Cell<i64>,
    request_rate: f64,
    target_users: Cell<usize>,
    /// Set by the first adaptive decision. Until then the population is fixed
    /// and every replacement is spawned unconditionally, exactly as the local
    /// pool's `should_spawn` gate behaves before an actuator touches it.
    adaptive_enabled: Cell<bool>,
    /// Run-wide sampler, turn geometry and ordinary marker mint.
    corpus: ControllerCorpus,
    /// The authored session pool: a user holds a slot from its first turn to
    /// its last, exactly as the local workload's session `SlotPool` does.
    sessions: SessionAdmission,
    clock: Rc<dyn Clock>,
}

impl ControllerUserPool {
    fn push(
        &self,
        heap: &RefCell<BinaryHeap<TimedEntry>>,
        at_ns: i64,
        user: Option<CorrelationId>,
    ) {
        let seq = self.next_seq.get();
        self.next_seq.set(seq.wrapping_add(1));
        heap.borrow_mut().push(TimedEntry { at_ns, seq, user });
    }

    fn peek(heap: &RefCell<BinaryHeap<TimedEntry>>) -> Option<i64> {
        heap.borrow().peek().map(|entry| entry.at_ns)
    }

    fn active_user_count(&self) -> usize {
        self.users.borrow().len()
    }

    /// Whether a due spawn slot may mint a new user.
    ///
    /// Before any adaptive decision this is unconditionally true: a fixed
    /// population replaces every retiring user one-for-one. After a scale-down
    /// it goes false until the population has drained to the new target, which
    /// is how a scale-down retires users — by withholding their replacements,
    /// never by cancelling work already in flight.
    fn should_spawn(&self) -> bool {
        !self.adaptive_enabled.get() || self.active_user_count() < self.target_users.get()
    }

    /// The same gate for a *replacement* of a user that is retiring now. One
    /// wider than `Self::should_spawn` because the retiring user is still
    /// counted in `active` at the moment its replacement is scheduled.
    fn should_spawn_replacement(&self) -> bool {
        !self.adaptive_enabled.get() || self.active_user_count() <= self.target_users.get()
    }

    /// Turns conversation `index` authored, which caps every user bound to it.
    fn turns_at(&self, index: u64) -> u32 {
        self.corpus.turns.turns_at(index)
    }

    fn allocate_user(&self) -> (u64, CorrelationId) {
        let user_id = self.next_user_id.get();
        self.next_user_id.set(user_id.wrapping_add(1));
        (
            user_id,
            CorrelationId::from(format!("user-p{}-{user_id}", self.phase_index)),
        )
    }

    fn next_conversation(&self) -> u64 {
        self.corpus.draw.borrow_mut().next_conversation()
    }

    /// Bound this phase's session pool by `limit`, the phase's concurrency
    /// actuator cell (the authored cap, retargeted by a `concurrency_ramp`).
    pub fn bind_session_limit(&self, limit: Rc<Cell<Option<usize>>>) {
        *self.sessions.limit.borrow_mut() = Some(limit);
    }

    /// Current target, active, and retiring counts, for the adaptive
    /// controller's own reporting.
    pub fn snapshot(&self) -> (usize, usize, usize) {
        let active = self.active_user_count();
        let target = self.target_users.get();
        (target, active, active.saturating_sub(target))
    }

    /// Retarget the population, mirroring the local
    /// `UserCentricControl::set_target_users` exactly.
    ///
    /// Scaling up pushes one staggered spawn slot per added user; scaling down
    /// pushes nothing and lets `Self::should_spawn` drain the excess. Either
    /// way `turn_gap` is recomputed, because the authored invariant is
    /// `rate = users / turn_gap` — a population change that left the cadence
    /// alone would silently change the phase's aggregate request rate.
    pub fn set_target_users(&self, value: usize, now_ns: i64) -> Result<(), String> {
        if value == 0 {
            return Err("target users must be positive".to_owned());
        }
        let previous = self.target_users.replace(value);
        self.adaptive_enabled.set(true);
        self.turn_gap_ns
            .set(secs_to_ns(value as f64 / self.request_rate));
        if value > previous {
            for slot in 0..(value - previous) {
                self.push(
                    &self.spawns,
                    now_ns.saturating_add(slot as i64 * self.stagger_ns),
                    None,
                );
            }
        }
        Ok(())
    }

    /// The live target, for the adaptive actuator's `current()` reading.
    pub fn target_users(&self) -> usize {
        self.target_users.get()
    }

    /// [`Self::set_target_users`] at the pool's own injected clock.
    ///
    /// The adaptive actuator has no clock of its own, and taking one here rather
    /// than plumbing a second handle keeps the population's staggered spawn
    /// slots on exactly the clock the cursor schedules against.
    pub fn retarget(&self, value: usize) -> Result<(), String> {
        self.set_target_users(value, self.clock.now_ns())
    }
}

/// A [`ConversationCursor`] that issues one controller-owned `user_centric`
/// phase.
///
/// Owns no dataset and materializes no conversation content, exactly like
/// [`CorpusConversationCursor`]: it names a corpus position, a session
/// identity, and a turn index, and the worker group that receives the credit
/// resolves the rest locally.
///
/// [`CorpusConversationCursor`]: super::credit::issuer::CorpusConversationCursor
pub struct UserCentricCursor {
    pool: Rc<ControllerUserPool>,
}

impl UserCentricCursor {
    /// Remove a user and hand its session admission to the next waiting one.
    ///
    /// The user's conversation ended (its final turn, a truncation, or a worker
    /// loss), so nothing schedules its next turn. Absent users are a no-op: the
    /// settlement may name a user this cursor already retired.
    fn retire_user(&mut self, correlation_id: &CorrelationId) {
        if self
            .pool
            .users
            .borrow_mut()
            .remove(correlation_id)
            .is_none()
        {
            return;
        }
        if let Some(admitted) = self.pool.sessions.release(correlation_id) {
            let now_ns = self.pool.clock.now_ns();
            self.pool.push(&self.pool.ready, now_ns, Some(admitted));
        }
    }

    /// Seed the steady-state population for a phase starting at `phase_start_ns`.
    ///
    /// The seeding is the whole point of the virtual-history plan, so it happens
    /// here rather than lazily: every initial user is registered with its own
    /// `order * stagger` first-send offset and its own turn cap, and each one
    /// schedules the open-loop replacement that will take its place when it
    /// retires.
    ///
    /// # Panics
    ///
    /// `plan_user_centric` asserts `shape.users > 0` and
    /// `shape.request_rate.is_finite() && shape.request_rate > 0.0`. Both are
    /// guaranteed by admission (`credit/activation.rs`'s `user_centric` block
    /// checks `users > 0` and `rate.is_finite() && rate > 0.0`, and the
    /// adaptive `users` path clamps its retargeted value with `.max(1.0)`) for
    /// every production caller. A caller driving this constructor directly
    /// with a hand-built, unvalidated `UserCentricShape` can still panic.
    pub fn new(
        shape: &UserCentricShape,
        corpus: ControllerCorpus,
        clock: Rc<dyn Clock>,
        phase_index: u32,
        phase_start_ns: i64,
    ) -> Result<Self, CreditIssuerError> {
        let plan = plan_user_centric(shape.users, shape.average_turns, shape.request_rate);
        let pool = Rc::new(ControllerUserPool {
            users: RefCell::new(HashMap::new()),
            ready: RefCell::new(BinaryHeap::new()),
            spawns: RefCell::new(BinaryHeap::new()),
            next_seq: Cell::new(0),
            next_user_id: Cell::new(0),
            phase_index,
            stagger_ns: plan.stagger_ns,
            turn_gap_ns: Cell::new(plan.turn_gap_ns),
            request_rate: shape.request_rate,
            target_users: Cell::new(shape.users),
            adaptive_enabled: Cell::new(false),
            corpus,
            sessions: SessionAdmission::unbounded(),
            clock,
        });

        for planned in &plan.initial_users {
            let conversation_index = pool.next_conversation();
            let cache_bust = pool.corpus.mint_marker(conversation_index)?;
            let (_, correlation) = pool.allocate_user();
            let authored_turns = pool.turns_at(conversation_index);
            // The plan's fresh `t = 0` replacement for the user that was
            // virtually done before the phase began runs its conversation's
            // full length, while every seeded user is truncated to the turns
            // its virtual age leaves it. Identified by the semantic property
            // (`order == 0` fires first in the stagger sequence, and its
            // `first_send_offset_ns` is therefore exactly 0) rather than by
            // position in `plan.initial_users` -- `aiperf_workloads::timing`'s own
            // module doc names this entry as "the fresh order = 0
            // replacement", which is the invariant this reads, not an
            // incidental placement in the plan's own `Vec`. Truncation needs
            // no wire field — the controller simply stamps `is_final_turn`
            // early and stops issuing, which is what the worker group already
            // reads to decide whether to park a continuation.
            let is_fresh_replacement = planned.order == 0 && planned.first_send_offset_ns == 0;
            let max_turns = if is_fresh_replacement {
                authored_turns
            } else {
                authored_turns.min(u32::try_from(planned.max_turns).unwrap_or(u32::MAX))
            }
            .max(1);
            let first_send_ns = phase_start_ns.saturating_add(planned.first_send_offset_ns);
            pool.users.borrow_mut().insert(
                correlation.clone(),
                ControllerUser {
                    conversation_index,
                    cache_bust,
                    last_send_ns: first_send_ns,
                    turns_sent: 0,
                    max_turns,
                },
            );
            pool.push(&pool.ready, first_send_ns, Some(correlation));
            pool.push(
                &pool.spawns,
                next_replacement_spawn_ns(
                    first_send_ns,
                    max_turns as usize,
                    pool.turn_gap_ns.get(),
                ),
                None,
            );
        }

        Ok(Self { pool })
    }

    /// The shared population handle, for the adaptive `users` actuator.
    pub fn pool(&self) -> Rc<ControllerUserPool> {
        self.pool.clone()
    }

    /// Emit the next turn of an already-seeded user whose slot just came due.
    fn issue_ready(&mut self, correlation: &CorrelationId) -> Option<PlannedCredit> {
        let mut users = self.pool.users.borrow_mut();
        let user = users.get_mut(correlation)?;
        if user.turns_sent == 0 && !self.pool.sessions.try_acquire(correlation) {
            drop(users);
            self.pool.sessions.wait(correlation.clone());
            return None;
        }
        let turn_index = user.turns_sent;
        user.turns_sent += 1;
        Some(PlannedCredit {
            cache_bust: user.cache_bust.clone(),
            x_correlation_id: correlation.clone(),
            conversation_index: user.conversation_index,
            turn_index,
            is_final_turn: user.turns_sent >= user.max_turns,
            agentic: None,
            graph_loop: None,
        })
    }

    /// Mint a brand-new user for a spawn slot that came due; its turn 0 is
    /// issued through [`Self::issue_ready`], behind the session pool.
    fn spawn_user(&mut self, spawn_ns: i64) -> Result<CorrelationId, CreditIssuerError> {
        let conversation_index = self.pool.next_conversation();
        let cache_bust = self.pool.corpus.mint_marker(conversation_index)?;
        let (_, correlation) = self.pool.allocate_user();
        let max_turns = self.pool.turns_at(conversation_index).max(1);
        self.pool.users.borrow_mut().insert(
            correlation.clone(),
            ControllerUser {
                conversation_index,
                cache_bust,
                last_send_ns: spawn_ns,
                turns_sent: 0,
                max_turns,
            },
        );
        // Open-loop churn: this user's own replacement is scheduled now, from
        // its spawn time and its turn count, and is independent of how fast its
        // turns actually complete.
        if self.pool.should_spawn_replacement() {
            self.pool.push(
                &self.pool.spawns,
                next_replacement_spawn_ns(
                    spawn_ns,
                    max_turns as usize,
                    self.pool.turn_gap_ns.get(),
                ),
                None,
            );
        }
        Ok(correlation)
    }
}

impl ConversationCursor for UserCentricCursor {
    fn next_credit(
        &mut self,
        admission: CursorAdmission,
    ) -> Result<Option<PlannedCredit>, CreditIssuerError> {
        let now_ns = self.pool.clock.now_ns();
        loop {
            let ready_due = ControllerUserPool::peek(&self.pool.ready).filter(|at| *at <= now_ns);
            let spawn_due = ControllerUserPool::peek(&self.pool.spawns).filter(|at| *at <= now_ns);
            // A continuation always outranks a new user due at the same instant:
            // an already-started session losing its cadence is a measurement
            // fault, while a new user starting a nanosecond late is not.
            let take_ready = match (ready_due, spawn_due) {
                (Some(ready), Some(spawn)) => ready <= spawn,
                (Some(_), None) => true,
                _ => false,
            };
            if take_ready {
                let Some(entry) = self.pool.ready.borrow_mut().pop() else {
                    return Ok(None);
                };
                let Some(correlation) = entry.user else {
                    continue;
                };
                // A user retired between being scheduled and coming due leaves a
                // stale slot behind; drop it and look at the next one.
                if let Some(credit) = self.issue_ready(&correlation) {
                    return Ok(Some(credit));
                }
                continue;
            }
            if spawn_due.is_none() || !admission.new_sessions {
                return Ok(None);
            }
            let Some(entry) = self.pool.spawns.borrow_mut().pop() else {
                return Ok(None);
            };
            if !self.pool.should_spawn() {
                // Scaled down: this slot is not replaced, and the population
                // shrinks by one.
                continue;
            }
            let correlation = self.spawn_user(entry.at_ns)?;
            if let Some(credit) = self.issue_ready(&correlation) {
                return Ok(Some(credit));
            }
        }
    }

    fn return_unplaced(&mut self, credit: PlannedCredit) {
        // Undo exactly the state the draw advanced, and re-arm the user at the
        // same instant it was already due, so an unplaceable credit costs the
        // run nothing but a retry. The corpus draw ordinal is deliberately NOT
        // rewound: it is a monotonic naming counter, and reusing a position
        // would be indistinguishable from a second pass over it.
        let mut users = self.pool.users.borrow_mut();
        let Some(user) = users.get_mut(&credit.x_correlation_id) else {
            return;
        };
        user.turns_sent = user.turns_sent.saturating_sub(1);
        let at_ns = user.last_send_ns;
        drop(users);
        self.pool
            .push(&self.pool.ready, at_ns, Some(credit.x_correlation_id));
    }

    fn on_settled(&mut self, settled: &PlannedCredit, kind: CreditReturnKind) {
        // A user's last turn ends it. Any other terminal a live worker reports —
        // failed or cancelled as much as completed — leaves the user in the
        // population: Python's `UserCentricStrategy.handle_credit_return`
        // ignores the error it is passed, and the worker parks the continuation
        // from the authored content when the turn produced no reply to splice.
        // A worker loss ends the user too: its parked continuation died with the
        // fenced incarnation and the router evicted the session's sticky root.
        if settled.is_final_turn || kind == CreditReturnKind::WorkerLoss {
            self.retire_user(&settled.x_correlation_id);
            return;
        }
        let mut users = self.pool.users.borrow_mut();
        let Some(user) = users.get_mut(&settled.x_correlation_id) else {
            return;
        };
        // Pace from the previous SCHEDULED send, not from this settlement, so a
        // user that fell behind catches up rather than compounding the lag —
        // `max(now, last_send + turn_gap)`, identical to the local pool's
        // `pace_next`.
        let next_send_ns = self.pool.clock.now_ns().max(
            user.last_send_ns
                .saturating_add(self.pool.turn_gap_ns.get()),
        );
        user.last_send_ns = next_send_ns;
        drop(users);
        self.pool.push(
            &self.pool.ready,
            next_send_ns,
            Some(settled.x_correlation_id.clone()),
        );
    }

    /// A truncation-ended session retires its user: the oracle's output-cap
    /// signal ends the conversation, so no further turn is scheduled.
    fn on_settled_with_detail(
        &mut self,
        settled: &PlannedCredit,
        kind: CreditReturnKind,
        detail: aiperf_workloads::routing::events::ReturnDetail,
    ) {
        if detail.end_conversation_on_truncation {
            self.retire_user(&settled.x_correlation_id);
            return;
        }
        self.on_settled(settled, kind);
    }

    fn turns_skipped_on_truncation(&self, settled: &PlannedCredit) -> u64 {
        self.pool
            .users
            .borrow()
            .get(&settled.x_correlation_id)
            .map_or(0, |user| {
                u64::from(user.max_turns.saturating_sub(settled.turn_index + 1))
            })
    }

    fn may_yield_after_a_settlement(&self) -> bool {
        // A settlement releases the settled user's next turn, so any live user
        // or any pending spawn means more work can still appear.
        !self.pool.users.borrow().is_empty() || !self.pool.spawns.borrow().is_empty()
    }

    fn ready_at_ns(&self, admission: CursorAdmission) -> Option<i64> {
        let ready = ControllerUserPool::peek(&self.pool.ready);
        let spawn = ControllerUserPool::peek(&self.pool.spawns)
            .filter(|_| admission.new_sessions && self.pool.should_spawn());
        match (ready, spawn) {
            (Some(ready), Some(spawn)) => Some(ready.min(spawn)),
            (value @ Some(_), None) | (None, value @ Some(_)) => value,
            (None, None) => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::distributed::credit::issuer::CorpusTurnCounts;
    use aiperf_core::clock::SimClock;

    fn cursor(
        users: usize,
        rate: f64,
        turns: u32,
        conversations: u64,
    ) -> (UserCentricCursor, Rc<SimClock>) {
        let clock = Rc::new(SimClock::new());
        let shape = UserCentricShape {
            users,
            request_rate: rate,
            average_turns: turns as usize,
        };
        let cursor = UserCentricCursor::new(
            &shape,
            ControllerCorpus::in_order(CorpusTurnCounts::uniform(conversations, turns)),
            clock.clone() as Rc<dyn Clock>,
            0,
            clock.now_ns(),
        )
        .unwrap();
        (cursor, clock)
    }

    /// The session pool admits a user's first turn only while a slot is free,
    /// holds it to the user's last turn, and hands the freed slot to the
    /// longest-waiting user on retirement.
    #[test]
    fn a_session_cap_holds_slots_from_first_turn_to_last() {
        let (mut cursor, clock) = cursor(4, 4.0, 2, 64);
        cursor
            .pool()
            .bind_session_limit(Rc::new(Cell::new(Some(1))));
        // Drain every first turn due within the seeded stagger.
        clock.advance_to(clock.now_ns() + 2_000_000_000);
        let first = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("the first due user takes the only slot");
        assert_eq!(first.turn_index, 0);
        while let Some(other) = cursor.next_credit(CursorAdmission::ANY).unwrap() {
            assert_eq!(
                other.x_correlation_id, first.x_correlation_id,
                "no other user may start while the only session slot is held"
            );
        }
        assert!(!cursor.pool.sessions.waiting.borrow().is_empty());
        // Retiring the holder admits the longest-waiting user.
        let waiting_head = cursor.pool.sessions.waiting.borrow()[0].clone();
        let retired = PlannedCredit {
            is_final_turn: true,
            ..first
        };
        cursor.on_settled(&retired, CreditReturnKind::Normal);
        let admitted = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("the freed slot admits a waiting user");
        assert_eq!(admitted.x_correlation_id, waiting_head);
        assert_eq!(admitted.turn_index, 0);
    }

    /// The seeded population fires on the plan's staggered grid rather than all
    /// at once, which is the whole point of virtual-history seeding.
    #[test]
    fn seeded_users_fire_on_the_staggered_grid() {
        let (mut cursor, clock) = cursor(4, 4.0, 4, 64);
        // stagger = 1 / rate = 250ms.
        let stagger_ns = 250_000_000;
        let mut offsets = Vec::new();
        for _ in 0..4 {
            // Only one user is due at each stagger slot.
            let credit = cursor.next_credit(CursorAdmission::ANY).unwrap();
            if let Some(credit) = credit {
                offsets.push((clock.now_ns(), credit.turn_index));
            }
            let next = cursor.ready_at_ns(CursorAdmission::ANY);
            if let Some(next) = next {
                clock.advance_to(next);
            }
        }
        assert_eq!(offsets.len(), 4, "every seeded user fires");
        // Distinct, increasing fire times one stagger apart.
        for window in offsets.windows(2) {
            assert_eq!(window[1].0 - window[0].0, stagger_ns);
        }
    }

    /// A user's next turn is paced `turn_gap` after its PREVIOUS SEND, not after
    /// its settlement — the closed-loop contract the local pool implements.
    #[test]
    fn a_continuation_is_paced_a_turn_gap_after_the_previous_send() {
        let (mut cursor, clock) = cursor(2, 2.0, 3, 8);
        // turn_gap = users / rate = 1s.
        let turn_gap_ns = 1_000_000_000;
        let first = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("a due user");
        assert_eq!(first.turn_index, 0);
        // Settle 100 ms later. The continuation is still due a full turn_gap
        // after this user's own SEND, so a fast response does not pull its next
        // turn forward — which is what separates a closed-loop population from
        // a concurrency loop. Read from the user's own state rather than from
        // the heap minimum: other seeded users sit in that heap at their own
        // stagger slots and would mask this one.
        clock.advance_to(100_000_000);
        cursor.on_settled(&first, CreditReturnKind::Normal);
        let paced = cursor
            .pool
            .users
            .borrow()
            .get(&first.x_correlation_id)
            .map(|user| user.last_send_ns)
            .expect("the user is still live after a normal, non-final turn");
        assert_eq!(
            paced, turn_gap_ns,
            "paced from the previous send, not from the settlement"
        );
    }

    /// A failed turn does not retire its user: the oracle's
    /// `UserCentricStrategy.handle_credit_return` ignores the error it is given,
    /// and the worker parks the continuation from authored content when the turn
    /// produced no reply to splice. Only the user's final turn ends it.
    #[test]
    fn a_failed_turn_keeps_its_user_until_the_final_turn() {
        let (mut cursor, clock) = cursor(1, 1.0, 4, 4);
        let first = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("a due user");
        assert!(!first.is_final_turn);
        cursor.on_settled(&first, CreditReturnKind::Failed);
        assert!(
            cursor
                .pool
                .users
                .borrow()
                .contains_key(&first.x_correlation_id),
            "a failed turn leaves the user in the population"
        );
        clock.advance_to(clock.now_ns() + 1_000_000_000);
        let second = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("the failed user's next turn is still due");
        assert_eq!(second.x_correlation_id, first.x_correlation_id);
        assert_eq!(second.turn_index, 1);

        let last = PlannedCredit {
            is_final_turn: true,
            ..second
        };
        cursor.on_settled(&last, CreditReturnKind::Failed);
        assert!(
            !cursor
                .pool
                .users
                .borrow()
                .contains_key(&first.x_correlation_id),
            "the final turn retires the user whatever the terminal kind"
        );
    }

    /// Scaling up pushes staggered spawn slots and raises the target; scaling
    /// down withholds replacements instead of cancelling in-flight work.
    #[test]
    fn adaptive_resize_adds_staggered_spawns_and_drains_on_scale_down() {
        let (cursor, _clock) = cursor(2, 2.0, 3, 8);
        let pool = cursor.pool();
        let before = pool.spawns.borrow().len();
        pool.set_target_users(4, 5_000).expect("a positive target");
        assert_eq!(pool.target_users(), 4);
        // turn_gap tracks the new population: 4 / 2.0 = 2s.
        assert_eq!(pool.turn_gap_ns.get(), 2_000_000_000);
        assert_eq!(
            pool.spawns.borrow().len(),
            before + 2,
            "one staggered spawn slot per added user"
        );

        pool.set_target_users(1, 6_000).expect("a positive target");
        let (target, active, retiring) = pool.snapshot();
        assert_eq!(target, 1);
        assert_eq!(retiring, active.saturating_sub(1));
        assert!(
            !pool.should_spawn(),
            "a scaled-down population mints no new users until it drains"
        );
    }

    #[test]
    fn a_zero_user_target_is_refused() {
        let (cursor, _clock) = cursor(2, 2.0, 3, 8);
        assert!(cursor.pool().set_target_users(0, 0).is_err());
    }

    /// A seeded user truncated by its virtual age reaches `is_final_turn` early,
    /// which is how a partial session is expressed without a new wire field.
    #[test]
    fn a_truncated_seeded_user_ends_at_its_virtual_turn_cap() {
        let (mut cursor, clock) = cursor(4, 4.0, 4, 64);
        let mut seen = Vec::new();
        // Drive one user to completion and record where it declares finality.
        let first = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("a due user");
        let correlation = first.x_correlation_id.clone();
        let cap = cursor
            .pool
            .users
            .borrow()
            .get(&correlation)
            .map(|user| user.max_turns)
            .expect("the user is live");
        seen.push(first.clone());
        let mut current = first;
        while !current.is_final_turn {
            clock.advance_to(clock.now_ns() + 10_000_000);
            cursor.on_settled(&current, CreditReturnKind::Normal);
            let due = cursor.ready_at_ns(CursorAdmission::ANY).expect("more work");
            clock.advance_to(due.max(clock.now_ns()));
            // Skip any other user's slot; follow only this correlation id.
            loop {
                match cursor.next_credit(CursorAdmission::ANY).unwrap() {
                    Some(credit) if credit.x_correlation_id == correlation => {
                        current = credit;
                        break;
                    }
                    Some(_) => continue,
                    None => {
                        let next = cursor.ready_at_ns(CursorAdmission::ANY).expect("more work");
                        clock.advance_to(next.max(clock.now_ns()));
                    }
                }
            }
            seen.push(current.clone());
        }
        assert_eq!(
            seen.len() as u32,
            cap,
            "the user sends exactly its virtual-age turn cap and no more"
        );
    }

    #[test]
    fn truncation_counts_virtual_age_remaining_turns_and_releases_the_session() {
        let (mut cursor, clock) = cursor(2, 2.0, 4, 8);
        cursor
            .pool()
            .bind_session_limit(Rc::new(Cell::new(Some(1))));
        let first = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("the fresh replacement starts with its full authored turn count");
        assert!(!first.is_final_turn);
        assert_eq!(cursor.turns_skipped_on_truncation(&first), 3);

        let next = cursor
            .ready_at_ns(CursorAdmission::ANY)
            .expect("another user");
        clock.advance_to(next);
        assert!(
            cursor.next_credit(CursorAdmission::ANY).unwrap().is_none(),
            "the other user waits for the truncated user's session slot"
        );
        assert!(!cursor.pool.sessions.waiting.borrow().is_empty());

        cursor.on_settled_with_detail(
            &first,
            CreditReturnKind::Normal,
            aiperf_workloads::routing::events::ReturnDetail {
                end_conversation_on_truncation: true,
                ..Default::default()
            },
        );

        assert!(
            !cursor
                .pool
                .users
                .borrow()
                .contains_key(&first.x_correlation_id),
            "truncation retires the user instead of pacing a continuation"
        );
        assert!(
            !cursor
                .pool
                .sessions
                .holders
                .borrow()
                .contains(&first.x_correlation_id),
            "truncation releases the user's session slot"
        );
        let admitted = cursor
            .next_credit(CursorAdmission::ANY)
            .unwrap()
            .expect("the freed slot admits the longest-waiting user");
        assert_ne!(admitted.x_correlation_id, first.x_correlation_id);
        assert_eq!(admitted.turn_index, 0);
    }

    #[test]
    fn truncation_uses_a_seeded_users_virtual_age_remaining_turns() {
        let (mut cursor, clock) = cursor(4, 4.0, 4, 64);
        let (aged_id, max_turns) = cursor
            .pool
            .users
            .borrow()
            .iter()
            .find(|(_, user)| user.max_turns > 1 && user.max_turns < 4)
            .map(|(id, user)| (id.clone(), user.max_turns))
            .expect("the seeded population includes a virtually aged user");
        let mut aged = None;
        for _ in 0..4 {
            let next = cursor.ready_at_ns(CursorAdmission::ANY).expect("due user");
            clock.advance_to(next);
            let credit = cursor
                .next_credit(CursorAdmission::ANY)
                .unwrap()
                .expect("the due user issues a first turn");
            if credit.x_correlation_id == aged_id {
                aged = Some(credit);
                break;
            }
        }
        let aged = aged.expect("the virtually aged user issued");
        assert_eq!(aged.turn_index, 0);
        assert!(!aged.is_final_turn);
        assert_eq!(
            cursor.turns_skipped_on_truncation(&aged),
            u64::from(max_turns - 1)
        );

        cursor.on_settled_with_detail(
            &aged,
            CreditReturnKind::Normal,
            aiperf_workloads::routing::events::ReturnDetail {
                end_conversation_on_truncation: true,
                ..Default::default()
            },
        );
        assert!(!cursor.pool.users.borrow().contains_key(&aged_id));
    }
}
