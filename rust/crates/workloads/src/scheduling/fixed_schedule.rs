// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Absolute-timestamp trace replay workload.
//!
//! This validates and stable-sorts first-turn timestamps, resolves the schedule
//! zero, then issues first turns from one sequential loop in schedule order —
//! the oracle's issuer emits one credit at a time, so an equal-timestamp tie
//! resolves to dataset order and a session-blocked conversation delays later
//! first turns instead of letting them overtake — while each continuation is
//! scheduled per turn, selecting absolute `timestamp_ms`, relative `delay_ms`,
//! or immediate dispatch (in that precedence order). Every turn passes the same
//! credit admission the oracle's `CreditIssuer.issue_credit` applies: a turn
//! whose target arrives while every prefill slot is held waits for one, holding
//! it until its first token (or terminal), and
//! the phase dispatch tracker refuses a turn once a stop bound (requests,
//! duration) is reached. The workload does not enforce stop bounds locally.
//! A continuation that cannot be resolved or scheduled — missing metadata,
//! materialization failure, or non-finite/out-of-range authored timing — is fatal
//! to the phase. The oracle raises these failures out of its credit-return callback
//! (`get_next_turn_metadata`, `handle_credit_return`), so they are
//! recorded on the runtime via `ScheduledRuntime::record_fatal_error` and
//! surfaced by the phase driver once in-flight turns drain.

use std::cell::{OnceCell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

use crate::adaptive::{SlotGuard, SlotPool};
use aiperf_core::clock::cancellation::RunCancellation;
use parking_lot::Mutex;

/// One fixed-schedule zero and phase-start epoch for every local shard.
/// A failed/dropped shard aborts the rendezvous so its peers cannot hang.
pub struct FixedScheduleOrigin {
    pub schedule_zero_ms: Option<f64>,
    participants: usize,
    cancellation: Option<RunCancellation>,
    state: Mutex<FixedScheduleOriginState>,
    ready: tokio::sync::Notify,
}

#[derive(Default)]
struct FixedScheduleOriginState {
    arrived: usize,
    epoch_ns: Option<i64>,
    aborted: bool,
}

impl FixedScheduleOrigin {
    pub fn new(
        participants: usize,
        schedule_zero_ms: Option<f64>,
        cancellation: Option<RunCancellation>,
    ) -> Arc<Self> {
        assert!(participants > 0);
        Arc::new(Self {
            schedule_zero_ms,
            participants,
            cancellation,
            state: Mutex::new(FixedScheduleOriginState::default()),
            ready: tokio::sync::Notify::new(),
        })
    }

    pub fn abort(&self) {
        self.state.lock().aborted = true;
        self.ready.notify_waiters();
    }

    /// A cancelled peer may skip this phase with a successful cancelled outcome.
    /// Cancellation therefore retires readiness without becoming a setup error;
    /// genuine failed/dropped peers still abort the origin as an error.
    pub async fn synchronize(&self, local_epoch_ns: i64) -> Result<Option<i64>> {
        {
            let mut state = self.state.lock();
            state.arrived += 1;
            state.epoch_ns = Some(
                state
                    .epoch_ns
                    .map_or(local_epoch_ns, |epoch| epoch.max(local_epoch_ns)),
            );
        }
        self.ready.notify_waiters();
        loop {
            // Register before checking state: a final arrival/abort must not be lost.
            let notified = self.ready.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            {
                let state = self.state.lock();
                if state.aborted {
                    bail!("fixed-schedule shard rendezvous aborted");
                }
                if self
                    .cancellation
                    .as_ref()
                    .is_some_and(RunCancellation::is_cancelled)
                {
                    return Ok(None);
                }
                if state.arrived == self.participants {
                    return state.epoch_ns.map(Some).ok_or_else(|| {
                        anyhow::anyhow!("fixed-schedule participants arrived without an epoch")
                    });
                }
            }
            tokio::select! {
                () = &mut notified => {},
                () = async {
                    match &self.cancellation {
                        Some(cancellation) => cancellation.cancelled().await,
                        None => std::future::pending().await,
                    }
                } => {},
            }
            // Recheck state even after cancellation so an already-aborted
            // origin retains genuine failure precedence.
        }
    }
}

/// Abort every phase origin if a worker or its launcher cannot complete.
/// Installed outside runtime construction so initialization errors and unwinding
/// cannot leave healthy shards waiting for a participant that will never arrive.
pub struct FixedScheduleOriginAbortGuard<'a> {
    origins: &'a HashMap<usize, Arc<FixedScheduleOrigin>>,
    completed: bool,
}

impl<'a> FixedScheduleOriginAbortGuard<'a> {
    pub fn new(origins: &'a HashMap<usize, Arc<FixedScheduleOrigin>>) -> Self {
        Self {
            origins,
            completed: false,
        }
    }

    pub fn complete(&mut self) {
        self.completed = true;
    }
}

impl Drop for FixedScheduleOriginAbortGuard<'_> {
    fn drop(&mut self) {
        if !self.completed {
            for origin in self.origins.values() {
                origin.abort();
            }
        }
    }
}

#[cfg(any(test, feature = "test-util"))]
impl FixedScheduleOrigin {
    pub fn is_aborted(&self) -> bool {
        self.state.lock().aborted
    }
}

use anyhow::{Context, Result, bail};
use async_trait::async_trait;

use aiperf_core::model::exchange::credit::IssuedCredit;

use crate::multiturn::ConversationSource;
use crate::scheduling::scheduled::{ScheduledRuntime, Workload};
use crate::timing::scheduler::LocalTaskScheduler;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;

/// Fixed-schedule anchoring configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FixedScheduleConfig {
    /// Slide the trace so its earliest first turn lands at run start.
    pub auto_offset_timestamps: bool,
    /// Explicit trace timestamp treated as run start when auto-offset is off.
    pub start_offset_ms: Option<f64>,
}

/// One first-turn entry in the sorted replay schedule.
#[derive(Clone, Debug)]
pub struct FixedScheduleEntry {
    /// Trace timestamp in milliseconds.
    pub timestamp_ms: f64,
    /// Authored conversation selected for this root.
    pub conversation_id: String,
    /// Original enumeration position, before stable timestamp sorting.
    pub source_order: usize,
}

/// Validated fixed replay plan.
#[derive(Clone, Debug)]
pub struct FixedSchedule {
    /// Timestamp subtracted from every absolute trace timestamp.
    pub schedule_zero_ms: f64,
    /// Stable timestamp-sorted first turns.
    pub entries: Vec<FixedScheduleEntry>,
}

/// Source seam that lowers conversation metadata into a fixed replay plan.
pub trait FixedScheduleSource {
    /// Validate metadata and build a plan without binding runtime sessions.
    fn build_schedule(&self, conversations: &dyn ConversationSource) -> Result<FixedSchedule>;

    /// Convert a trace timestamp to an absolute clock target.
    fn timestamp_to_ns(
        &self,
        started_ns: i64,
        schedule_zero_ms: f64,
        timestamp_ms: f64,
    ) -> Result<i64>;
}

/// Dataset metadata implementation of [`FixedScheduleSource`].
#[derive(Debug)]
pub struct DatasetFixedScheduleSource {
    config: FixedScheduleConfig,
}

impl DatasetFixedScheduleSource {
    /// Create a schedule source with explicit anchoring behavior.
    pub fn new(config: FixedScheduleConfig) -> Result<Self> {
        // Authoring surfaces (CLI flags, Config v2 conversion, engine plan
        // validation) reject this pair first; this fail-closed backstop covers
        // constructions that bypass them.
        if config.auto_offset_timestamps && config.start_offset_ms.is_some() {
            bail!("fixed-schedule auto-offset conflicts with an explicit start offset");
        }
        if config
            .start_offset_ms
            .is_some_and(|value| !value.is_finite() || value < 0.0)
        {
            bail!("fixed-schedule start offset must be finite and non-negative");
        }
        Ok(Self { config })
    }
}

impl FixedScheduleSource for DatasetFixedScheduleSource {
    fn build_schedule(&self, conversations: &dyn ConversationSource) -> Result<FixedSchedule> {
        let mut entries = Vec::new();
        let mut saw_dag_child = false;
        for (source_order, conversation) in conversations.conversations().enumerate() {
            // DAG children belong to their root's session and are dispatched by
            // the branch orchestrator when the parent's SPAWN branch fires.
            // Scheduling them here too dispatches every child request twice,
            // and the duplicates consume the phase's credit budget, so the
            // parent's join turn is later refused and every parent turn after
            // the spawn is silently dropped.
            if conversation.dag.as_ref().is_some_and(|dag| !dag.is_root) {
                saw_dag_child = true;
                continue;
            }
            if conversation.turns.is_empty() {
                continue;
            }
            let Some(timestamp_ms) = conversation.turns[0].timestamp_ms else {
                bail!(
                    "First turn of {} missing timestamp_ms",
                    conversation.conversation_id
                );
            };
            if !timestamp_ms.is_finite() {
                bail!(
                    "First turn of {} has non-finite timestamp_ms",
                    conversation.conversation_id
                );
            }
            entries.push(FixedScheduleEntry {
                timestamp_ms,
                conversation_id: conversation.conversation_id.to_string(),
                source_order,
            });
        }
        if entries.is_empty() {
            // Distinguish the two causes: a dataset of only DAG children would
            // otherwise be reported as a timestamp problem.
            if saw_dag_child {
                bail!(
                    "No root conversations to schedule: every conversation in this dataset is a \
                     DAG child, which the branch orchestrator dispatches from its parent's SPAWN \
                     branch rather than the schedule"
                );
            }
            bail!("No conversations with valid first-turn timestamps found");
        }

        // `sort_by` is stable: equal-timestamp conversations retain dataset
        // insertion order, matching the Clock's deterministic registration tie.
        entries.sort_by(|left, right| left.timestamp_ms.total_cmp(&right.timestamp_ms));
        let schedule_zero_ms = if self.config.auto_offset_timestamps {
            entries[0].timestamp_ms
        } else {
            self.config.start_offset_ms.unwrap_or(0.0)
        };
        Ok(FixedSchedule {
            schedule_zero_ms,
            entries,
        })
    }

    fn timestamp_to_ns(
        &self,
        started_ns: i64,
        schedule_zero_ms: f64,
        timestamp_ms: f64,
    ) -> Result<i64> {
        let offset_ns = milliseconds_to_ns(timestamp_ms - schedule_zero_ms)?;
        Ok(started_ns.saturating_add(offset_ns))
    }
}

/// Convert a finite millisecond interval to integer nanoseconds with ties-to-even
/// rounding, preserving deterministic `SimClock` behavior.
pub fn milliseconds_to_ns(milliseconds: f64) -> Result<i64> {
    if !milliseconds.is_finite() {
        bail!("timestamp interval must be finite");
    }
    let nanoseconds = milliseconds * 1_000_000.0;
    if nanoseconds < i64::MIN as f64 || nanoseconds >= i64::MAX as f64 {
        bail!("timestamp interval is outside the i64 nanosecond range");
    }
    Ok(nanoseconds.round_ties_even() as i64)
}

/// Fixed-schedule [`Workload`] over a conversation source and schedule source.
pub struct FixedScheduleWorkload {
    conversations: Rc<RefCell<Box<dyn ConversationSource>>>,
    schedule_source: Rc<dyn FixedScheduleSource>,
    schedule: FixedSchedule,
    phase: aiperf_core::model::exchange::credit::CreditPhase,
    prepared: OnceCell<Result<Vec<BoundFixedScheduleEntry>, String>>,
    origin: Option<Arc<FixedScheduleOrigin>>,
    admission: FixedAdmission,
    full_pass: Option<u64>,
}

struct BoundFixedScheduleEntry {
    timestamp_ms: f64,
    turn: TurnToSend,
}

/// The phase caps a fixed-schedule replay admits through, as the oracle's
/// `CreditIssuer.issue_credit` does for every credit: a conversation holds one
/// session slot from its first turn until its chain ends, and every turn holds
/// one prefill slot until its first token.
#[derive(Clone, Default)]
struct FixedAdmission {
    session_slots: Option<Rc<SlotPool>>,
    prefill_slots: Option<Rc<SlotPool>>,
}

impl FixedAdmission {
    /// The conversation's session slot, acquired on its first turn only
    /// (`acquire_session_slot` for `turn_index == 0`).
    async fn session(&self, turn: &TurnToSend) -> Option<SlotGuard> {
        match &self.session_slots {
            Some(pool) if turn.turn_index == 0 => Some(pool.acquire().await),
            _ => None,
        }
    }

    /// The turn's prefill slot (`acquire_prefill_slot`).
    async fn prefill(&self) -> Option<SlotGuard> {
        match &self.prefill_slots {
            Some(pool) => Some(pool.acquire().await),
            None => None,
        }
    }
}

impl FixedScheduleWorkload {
    /// Build and validate the full first-turn schedule before run start.
    pub fn new(
        conversations: Box<dyn ConversationSource>,
        schedule_source: Rc<dyn FixedScheduleSource>,
        phase: aiperf_core::model::exchange::credit::CreditPhase,
    ) -> Result<Self> {
        let schedule = schedule_source.build_schedule(conversations.as_ref())?;
        Ok(Self {
            conversations: Rc::new(RefCell::new(conversations)),
            schedule_source,
            schedule,
            phase,
            prepared: OnceCell::new(),
            origin: None,
            admission: FixedAdmission::default(),
            full_pass: None,
        })
    }

    fn prepared_entries(&self) -> Result<&[BoundFixedScheduleEntry]> {
        self.prepared
            .get_or_init(|| {
                let prepare = || -> Result<Vec<BoundFixedScheduleEntry>> {
                    let mut ordered: Vec<_> = self.schedule.entries.iter().collect();
                    ordered.sort_by_key(|entry| entry.source_order);
                    let source = self.conversations.borrow();
                    let mut bound = Vec::with_capacity(ordered.len());
                    for entry in ordered {
                        let session = source.root_session_for(
                            &entry.conversation_id,
                            format!("fixed-schedule-{}", entry.conversation_id),
                        )?;
                        bound.push(BoundFixedScheduleEntry {
                            timestamp_ms: entry.timestamp_ms,
                            turn: session.build_first_turn(
                                None,
                                aiperf_core::dispatch::turn::TurnBuildOptions {
                                    phase: self.phase,
                                    ..Default::default()
                                },
                            )?,
                        });
                    }
                    bound.sort_by(|left, right| left.timestamp_ms.total_cmp(&right.timestamp_ms));
                    Ok(bound)
                };
                // A partial failure may already have minted roots. Never retry
                // that stateful operation on a second setup or direct execute.
                prepare().map_err(|error| format!("{error:#}"))
            })
            .as_ref()
            .map(Vec::as_slice)
            .map_err(|error| anyhow::anyhow!("{error}"))
    }

    /// Admit the replay through the phase's caps: `session_slots` (its
    /// `concurrency`, one slot per open conversation) and `prefill_slots` (its
    /// `prefill_concurrency`, one slot per turn until first token), as the
    /// oracle's issuer does. `None` leaves that dimension unadmitted.
    pub fn with_admission(
        mut self,
        session_slots: Option<Rc<SlotPool>>,
        prefill_slots: Option<Rc<SlotPool>>,
    ) -> Self {
        self.admission = FixedAdmission {
            session_slots,
            prefill_slots,
        };
        self
    }

    pub fn with_origin(mut self, origin: Option<Arc<FixedScheduleOrigin>>) -> Self {
        if let Some(zero) = origin.as_ref().and_then(|origin| origin.schedule_zero_ms) {
            self.schedule.schedule_zero_ms = zero;
        }
        self.origin = origin;
        self
    }

    /// Validated schedule used by this workload.
    pub fn schedule(&self) -> &FixedSchedule {
        &self.schedule
    }
}

#[async_trait(?Send)]
impl Workload for FixedScheduleWorkload {
    fn name(&self) -> &'static str {
        "fixed_schedule"
    }

    /// Every fixed-schedule entry is issued as a credit at its target time, and
    /// the oracle stamps `credit_issued_ns` there, so the
    /// records carry the credit timestamp and credit-relative latencies.
    fn has_credit_timestamps(&self) -> bool {
        true
    }

    async fn setup(&self) -> Result<()> {
        if let Some(base) = self.full_pass {
            self.conversations.borrow_mut().start_full_pass(base)?;
        }
        self.prepared_entries().map(|_| ())
    }

    fn set_full_pass(&mut self, phase_draw_base: u64) {
        self.full_pass = Some(phase_draw_base);
    }

    async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> Result<()> {
        let entries = self.prepared_entries()?;
        // The schedule zero maps onto the phase start, exactly as the oracle's
        // `_timestamp_to_perf_sec` maps it onto `lifecycle.started_at_perf_sec`:
        // no warm-up round trip, no scheduling lead. An entry whose target has
        // already passed fires immediately, as `schedule_at_perf_sec` does.
        let local_anchor_ns = runtime.phase_start_ns();
        let anchor_ns = match &self.origin {
            Some(origin) => match origin.synchronize(local_anchor_ns).await? {
                Some(anchor_ns) => anchor_ns,
                None => return Ok(()), // normal phase cancellation owns finalization
            },
            None => local_anchor_ns,
        };
        // A shard assigned zero requests still joins the shared origin before
        // retiring. Walking its remaining timestamps would delay run completion
        // even though every turn is refused by the phase's wire cap.
        if runtime.has_phase_ended() {
            return Ok(());
        }
        let replay = Rc::new(FixedReplay {
            conversations: self.conversations.clone(),
            schedule_source: self.schedule_source.clone(),
            schedule_zero_ms: self.schedule.schedule_zero_ms,
            anchor_ns,
            admission: self.admission.clone(),
        });
        // First turns issue from this one loop, in schedule order, as the
        // oracle's sequential credit issuer emits them: an entry whose session
        // slot is still occupied delays later first turns instead of letting
        // them overtake, and equal timestamps resolve to dataset order. The
        // per-entry scheduler tasks would race to `issue_turn`'s credit/session
        // ordinals; the executor's poll order for tasks made ready at the same
        // instant is not their registration order, so equal-timestamp entries
        // could mint their exported session numbers in either order.
        // Continuations keep
        // per-turn timer tasks: each reuses its conversation's established
        // session number, so their firing order cannot reorder the ordinals
        // first turns publish.
        let clock = runtime.clock();
        for entry in entries {
            let target_ns = replay.target_ns(entry.timestamp_ms)?;
            loop {
                // Register before checking terminal issuance state. A final
                // continuation may finish while this root waits; notify_waiters
                // does not retain a wake for a later subscriber.
                let stopped = runtime.stop_notified();
                tokio::pin!(stopped);
                stopped.as_mut().enable();
                if runtime.has_fatal_error()
                    || runtime.has_phase_ended()
                    || runtime.is_issuance_finished()
                    || runtime.is_sending_complete()
                {
                    return Ok(());
                }
                let sleep = clock.clone().sleep_until(target_ns);
                tokio::pin!(sleep);
                tokio::select! {
                    () = &mut stopped => continue,
                    () = &mut sleep => break,
                }
            }
            if runtime.has_fatal_error()
                || runtime.has_phase_ended()
                || runtime.is_issuance_finished()
                || runtime.is_sending_complete()
            {
                break;
            }
            issue_fixed_turn(&runtime, &replay, entry.turn.clone(), target_ns, None).await;
        }
        Ok(())
    }
}

/// What every turn of one fixed-schedule replay shares: the source, the
/// anchored schedule clock, and the admission it passes through.
struct FixedReplay {
    conversations: Rc<RefCell<Box<dyn ConversationSource>>>,
    schedule_source: Rc<dyn FixedScheduleSource>,
    schedule_zero_ms: f64,
    anchor_ns: i64,
    admission: FixedAdmission,
}

impl FixedReplay {
    /// Absolute clock target of a trace timestamp.
    fn target_ns(&self, timestamp_ms: f64) -> Result<i64> {
        self.schedule_source
            .timestamp_to_ns(self.anchor_ns, self.schedule_zero_ms, timestamp_ms)
    }
}

/// Schedule one continuation turn at `target_ns`. `session` is the
/// conversation's session slot, carried down its chain and released when the
/// chain ends — at the final turn, a refused or failed continuation, or phase
/// cancellation, all of which drop it. First turns do not pass through here:
/// they issue sequentially from [`FixedScheduleWorkload::execute`] so their
/// credit/session ordinals always mint in schedule order.
fn schedule_fixed_turn(
    runtime: Rc<ScheduledRuntime>,
    replay: Rc<FixedReplay>,
    turn: TurnToSend,
    target_ns: i64,
    session: Option<SlotGuard>,
) {
    let scheduler = runtime.scheduler();
    scheduler.schedule_at_ns(
        target_ns,
        Box::pin(async move {
            issue_fixed_turn(&runtime, &replay, turn, target_ns, session).await;
        }),
    );
}

/// Issue one fixed-schedule turn at its target, acquiring the session slot a
/// first turn still needs (a continuation carries its own) and holding a
/// prefill slot until the first token, then dispatch with the hooks that
/// chain the conversation's next turn. `session` carries the lifecycle
/// documented on [`schedule_fixed_turn`].
async fn issue_fixed_turn(
    runtime: &Rc<ScheduledRuntime>,
    replay: &Rc<FixedReplay>,
    turn: TurnToSend,
    target_ns: i64,
    session: Option<SlotGuard>,
) {
    // Session before prefill, in the oracle issuer's order.
    let session = match session {
        Some(session) => Some(session),
        None => replay.admission.session(&turn).await,
    };
    // The prefill slot is held until the first token, falling back to
    // the terminal for errors, cancellation and empty responses.
    // Allocated only when a prefill admission pool is configured: with
    // the default (no `prefill_concurrency`) the guard is always
    // `None`, so an unconditional `Rc<RefCell<_>>` would be per-turn
    // overhead for a cell that is only ever `take()`n empty.
    let prefill_guard = replay
        .admission
        .prefill()
        .await
        .map(|guard| Rc::new(RefCell::new(Some(guard))));
    let prefill_for_first_token = prefill_guard.clone();
    let runtime_for_completion = runtime.clone();
    let replay = replay.clone();
    // The completion credit owns the issued correlation label.
    runtime.issue_turn_with_hooks(
        turn,
        target_ns,
        None,
        Box::new(move |_ttft_ns| {
            if let Some(cell) = &prefill_for_first_token {
                cell.borrow_mut().take();
            }
        }),
        Box::new(move |credit, outcome| {
            Box::pin(async move {
                if let Some(cell) = &prefill_guard {
                    cell.borrow_mut().take();
                }
                if credit.is_final_turn() {
                    replay
                        .conversations
                        .borrow()
                        .retire_conversation_identity(&credit.x_correlation_id);
                    return;
                }
                // Stop chained issuance once a fatal error is latched:
                // `record_fatal_error`'s `cancel_pending` clears only
                // the work pending at that instant, so without this
                // check a healthy conversation whose in-flight turn
                // settles afterwards would keep scheduling its
                // remaining chain. In-flight turns still settle; they
                // just do not re-issue.
                if runtime_for_completion.has_fatal_error() {
                    replay
                        .conversations
                        .borrow()
                        .retire_conversation_identity(&credit.x_correlation_id);
                    return;
                }
                // A truncated non-final root turn ends its conversation:
                // the remaining prompts assume a complete prior answer,
                // so sending them would measure off-distribution
                // generations. The truncated turn stays measured.
                let end_on_truncation = crate::multiturn::ends_conversation_on_truncation(
                    replay
                        .conversations
                        .borrow()
                        .end_conversation_on_truncation(),
                    credit,
                    outcome,
                );
                if end_on_truncation {
                    let skipped = crate::multiturn::turns_skipped_on_truncation(credit);
                    if let Err(error) = runtime_for_completion
                        .end_conversation_on_truncation(&credit.x_correlation_id, skipped)
                    {
                        runtime_for_completion.record_fatal_error(anyhow::anyhow!(
                            "fixed-schedule truncation retirement failed for {:?}: {error}",
                            credit.x_correlation_id
                        ));
                    }
                    // The authored final turn never runs, so the
                    // settlement path that retires the label does not
                    // fire; drop the source's identity binding and
                    // retained walking state here or they outlive the
                    // conversation for the rest of the phase.
                    replay
                        .conversations
                        .borrow()
                        .retire_conversation_identity(&credit.x_correlation_id);
                    return;
                }
                let capture = replay
                    .conversations
                    .borrow()
                    .prepare_reply_capture(credit, outcome.to_turn_response());
                let response = capture.await;
                if runtime_for_completion.has_fatal_error() {
                    return;
                }
                match response.and_then(|response| {
                    next_fixed_turn(
                        &replay,
                        credit,
                        outcome,
                        response,
                        runtime_for_completion.credit_phase(),
                    )
                }) {
                    Ok(Some((next_turn, next_target))) => schedule_fixed_turn(
                        runtime_for_completion,
                        replay,
                        next_turn,
                        next_target,
                        session,
                    ),
                    Ok(None) => {}
                    Err(error) => runtime_for_completion.record_fatal_error(error),
                }
            })
        }),
    );
}

/// The continuation after `credit` and its clock target: absolute
/// `timestamp_ms`, else `delay_ms` after the previous turn ended, else
/// immediately. Every failure is fatal to the replay: the oracle raises out of
/// `handle_credit_return` for the same conditions, so the phase fails with the
/// root cause instead of silently dropping the conversation's remaining turns.
fn next_fixed_turn(
    replay: &FixedReplay,
    credit: &IssuedCredit,
    outcome: &TurnDispatchOutcome,
    response: aiperf_core::dispatch::turn::PreparedTurnResponse,
    phase: aiperf_core::model::exchange::credit::CreditPhase,
) -> Result<Option<(TurnToSend, i64)>> {
    let next_index = credit.turn_index + 1;
    let context = |what: &str| {
        format!(
            "fixed-schedule continuation {what} for conversation {} turn {next_index}",
            credit.conversation_id,
        )
    };
    let (metadata, next_turn) = {
        let source = replay.conversations.borrow();
        let metadata = source
            .next_turn_metadata_by_id(credit)
            .with_context(|| context("metadata failed"))?;
        let Some(next_turn) = source
            .next_turn_by_id(
                credit,
                response,
                aiperf_core::dispatch::turn::TurnBuildOptions {
                    phase,
                    ..Default::default()
                },
            )
            .with_context(|| context("materialization failed"))?
        else {
            return Ok(None);
        };
        (metadata, next_turn)
    };
    let target_ns = if let Some(timestamp_ms) = metadata.timestamp_ms {
        replay
            .target_ns(timestamp_ms)
            .with_context(|| context("has an invalid timestamp_ms"))?
    } else if let Some(delay_ms) = metadata.delay_ms {
        outcome.end_ns.saturating_add(
            milliseconds_to_ns(delay_ms).with_context(|| context("has an invalid delay_ms"))?,
        )
    } else {
        outcome.end_ns
    };
    Ok(Some((next_turn, target_ns)))
}

#[cfg(test)]
mod tests {
    use crate::scheduling::test_util::{synthetic_prepared_source, timestamped_prepared_source};

    use super::*;
    use std::cell::Cell;

    use crate::scheduling::scheduled::TurnDispatcher;
    use aiperf_core::clock::{Clock, SimClock, drive_sim};
    use aiperf_core::model::exchange::dispatch::{ReplayTerminalStatus, RequestObserver};
    use aiperf_core::model::exchange::measure::{ModelResponseMetadata, TurnDispatchOutcome};
    use async_trait::async_trait;

    /// Records each dispatched turn's identity and virtual issue time, then
    /// completes it at once, so order and timing can be asserted exactly.
    struct DispatchOrderRecorder {
        clock: Rc<dyn Clock>,
        sent: Rc<RefCell<Vec<(String, i64)>>>,
    }

    #[async_trait(?Send)]
    impl TurnDispatcher for DispatchOrderRecorder {
        async fn dispatch_turn(
            &self,
            turn: TurnToSend,
            observer: &dyn RequestObserver,
            _on_first_token: &dyn Fn(i64),
        ) -> Result<TurnDispatchOutcome> {
            let now_ns = self.clock.now_ns();
            self.sent
                .borrow_mut()
                .push((turn.conversation_id.clone(), now_ns));
            observer.on_terminal(turn.uuid, ReplayTerminalStatus::Completed);
            Ok(TurnDispatchOutcome {
                completion_error:
                    aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                start_ns: now_ns,
                end_ns: now_ns,
                last_content_ns: None,
                terminal: ReplayTerminalStatus::Completed,
                response_text: String::new(),
                model_response: ModelResponseMetadata::default(),
                chat_capture: None,
                prompt_tokens: None,
                completion_tokens: None,
                http: Default::default(),
            })
        }
    }

    /// Two first turns recorded for the same instant issue in schedule order:
    /// the equal-deadline tie the schedule's stable sort promises is what the
    /// sequential first-turn issuer publishes, never an executor poll-order
    /// race. Auto-offset makes both deadlines due at the phase anchor — the
    /// same replay shape the sagemaker path-order e2e depends on.
    /// Deterministic virtual-time proof via drive_sim with a dispatch-order
    /// recorder; no wall-clock involvement.
    #[test]
    fn equal_timestamp_entries_issue_in_schedule_order() {
        let clock = Rc::new(SimClock::new());
        let dispatched = Rc::new(RefCell::new(Vec::new()));
        let outcome = drive_sim(clock.clone(), {
            let clock = clock.clone();
            let dispatched = dispatched.clone();
            move |_handle| async move {
                let source =
                    timestamped_prepared_source(&[("entry-y", 1000.0), ("entry-x", 1000.0)], "m")
                        .await;
                let workload = FixedScheduleWorkload::new(
                    source,
                    Rc::new(
                        DatasetFixedScheduleSource::new(FixedScheduleConfig {
                            auto_offset_timestamps: true,
                            start_offset_ms: None,
                        })
                        .unwrap(),
                    ),
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
                let runtime = crate::scheduling::test_util::scheduled_runtime(
                    clock.clone(),
                    0,
                    Rc::new(DispatchOrderRecorder {
                        clock,
                        sent: dispatched.clone(),
                    }),
                    crate::timing::StopConfig {
                        total_expected_requests: Some(2),
                        ..Default::default()
                    },
                    true,
                    crate::timing::Phase::Profiling,
                );
                workload.execute(runtime).await.unwrap();
                let expected = 2;
                while dispatched.borrow().len() < expected {
                    tokio::task::yield_now().await;
                }
            }
        });
        assert!(
            !outcome.deadlocked,
            "both equal-deadline turns must issue, not starve"
        );
        assert_eq!(
            *dispatched.borrow(),
            vec![("entry-y".into(), 0), ("entry-x".into(), 0)],
            "equal timestamps issue in dataset order"
        );
    }

    /// Exact offset timing uses the real workload over SimClock, not whole-CLI
    /// elapsed time. The absolute arm is the negative control: it must wait for
    /// the first timestamp, whereas auto and manual zeroing issue immediately.
    #[test]
    fn offset_modes_issue_at_exact_virtual_deadlines() {
        const TRACE: [(&str, f64); 3] = [("c0", 3000.0), ("c1", 3050.0), ("c2", 3120.0)];
        // A nonzero phase epoch keeps trace zeroing distinct from clock zero.
        const EPOCH_NS: i64 = 17_000_000_000;
        for (label, config, trace, expected_ms) in [
            (
                "auto",
                FixedScheduleConfig {
                    auto_offset_timestamps: true,
                    start_offset_ms: None,
                },
                &TRACE[..],
                vec![("c0", 0), ("c1", 50), ("c2", 120)],
            ),
            (
                "absolute",
                FixedScheduleConfig::default(),
                &TRACE[..],
                vec![("c0", 3000), ("c1", 3050), ("c2", 3120)],
            ),
            (
                "manual",
                FixedScheduleConfig {
                    auto_offset_timestamps: false,
                    start_offset_ms: Some(3050.0),
                },
                // Trace loaders own row filtering; the native-binary companion
                // proves the first entry is dropped before scheduling.
                &TRACE[1..],
                vec![("c1", 0), ("c2", 70)],
            ),
        ] {
            let clock = Rc::new(SimClock::new_at(EPOCH_NS));
            let dispatched = Rc::new(RefCell::new(Vec::new()));
            let outcome = drive_sim(clock.clone(), {
                let clock = clock.clone();
                let dispatched = dispatched.clone();
                move |_handle| async move {
                    let source = timestamped_prepared_source(trace, "m").await;
                    let workload = FixedScheduleWorkload::new(
                        source,
                        Rc::new(DatasetFixedScheduleSource::new(config).unwrap()),
                        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    )
                    .unwrap();
                    let runtime = crate::scheduling::test_util::scheduled_runtime(
                        clock.clone(),
                        EPOCH_NS,
                        Rc::new(DispatchOrderRecorder {
                            clock,
                            sent: dispatched.clone(),
                        }),
                        crate::timing::StopConfig {
                            total_expected_requests: Some(trace.len() as u64),
                            ..Default::default()
                        },
                        true,
                        crate::timing::Phase::Profiling,
                    );
                    workload.execute(runtime).await.unwrap();
                    while dispatched.borrow().len() < trace.len() {
                        tokio::task::yield_now().await;
                    }
                }
            });
            assert!(!outcome.deadlocked, "{label}: every turn must issue");
            let expected: Vec<_> = expected_ms
                .into_iter()
                .map(|(name, ms)| (name.to_owned(), EPOCH_NS + ms * 1_000_000))
                .collect();
            assert_eq!(*dispatched.borrow(), expected, "{label}: issue deadlines");
        }
    }

    /// The sequential first-turn issuer drives issuance, not just timer
    /// registration: `execute` returns only after every first turn has been
    /// issued, not while turns are still pending behind a timer.
    #[test]
    fn execute_returns_only_after_first_turns_issue() {
        let clock = Rc::new(SimClock::new());
        let complete_at_return = Rc::new(Cell::new(false));
        let outcome = drive_sim(clock.clone(), {
            let clock = clock.clone();
            let complete_at_return = complete_at_return.clone();
            move |_handle| async move {
                let source =
                    timestamped_prepared_source(&[("entry-y", 1000.0), ("entry-x", 1000.0)], "m")
                        .await;
                let workload = FixedScheduleWorkload::new(
                    source,
                    Rc::new(
                        DatasetFixedScheduleSource::new(FixedScheduleConfig {
                            auto_offset_timestamps: true,
                            start_offset_ms: None,
                        })
                        .unwrap(),
                    ),
                    aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                )
                .unwrap();
                let runtime = crate::scheduling::test_util::scheduled_runtime(
                    clock.clone(),
                    0,
                    Rc::new(DispatchOrderRecorder {
                        clock,
                        sent: Rc::new(RefCell::new(Vec::new())),
                    }),
                    crate::timing::StopConfig {
                        total_expected_requests: Some(2),
                        ..Default::default()
                    },
                    true,
                    crate::timing::Phase::Profiling,
                );
                workload.execute(runtime.clone()).await.unwrap();
                complete_at_return.set(runtime.is_sending_complete());
            }
        });
        assert!(
            !outcome.deadlocked,
            "the sequential issuer must finish, not starve"
        );
        assert!(
            complete_at_return.get(),
            "execute returns only after every first turn issued"
        );
    }

    /// A positive shard budget must retire before a later, unused trace root.
    /// The asynchronous arm finishes issuance while that root is already asleep.
    #[test]
    fn capped_replay_does_not_wait_for_unused_first_turns() {
        for finish_while_sleeping in [false, true] {
            let clock = Rc::new(SimClock::new());
            let returned_at = Rc::new(Cell::new(-1));
            let sent = Rc::new(RefCell::new(Vec::new()));
            let outcome = drive_sim(clock.clone(), {
                let clock = clock.clone();
                let returned_at = returned_at.clone();
                let sent = sent.clone();
                move |_handle| async move {
                    let source =
                        timestamped_prepared_source(&[("first", 0.0), ("unused", 60_000.0)], "m")
                            .await;
                    let workload = FixedScheduleWorkload::new(
                        source,
                        Rc::new(
                            DatasetFixedScheduleSource::new(FixedScheduleConfig::default())
                                .unwrap(),
                        ),
                        aiperf_core::model::exchange::credit::CreditPhase::Profiling,
                    )
                    .unwrap();
                    let runtime = crate::scheduling::test_util::scheduled_runtime(
                        clock.clone(),
                        0,
                        Rc::new(DispatchOrderRecorder {
                            clock: clock.clone(),
                            sent: sent.clone(),
                        }),
                        crate::timing::StopConfig {
                            total_expected_requests: if finish_while_sleeping {
                                None
                            } else {
                                Some(1)
                            },
                            ..Default::default()
                        },
                        true,
                        crate::timing::Phase::Profiling,
                    );
                    let finish = async {
                        if finish_while_sleeping {
                            clock.clone().sleep_until(5_000_000).await;
                            runtime.finish_issuance();
                        }
                    };
                    let execute = async {
                        workload.execute(runtime.clone()).await.unwrap();
                        returned_at.set(clock.now_ns());
                    };
                    tokio::join!(execute, finish);
                    runtime.scheduler().wait_idle().await;
                }
            });
            assert!(!outcome.deadlocked);
            assert_eq!(
                returned_at.get(),
                if finish_while_sleeping { 5_000_000 } else { 0 }
            );
            assert_eq!(*sent.borrow(), vec![("first".to_owned(), 0)]);
        }
    }

    struct ObservedRoots {
        source: Box<dyn ConversationSource>,
        bindings: Rc<RefCell<Vec<String>>>,
        fail_on: Option<&'static str>,
    }

    impl ConversationSource for ObservedRoots {
        fn conversations(
            &self,
        ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_>
        {
            self.source.conversations()
        }

        fn next(
            &mut self,
            correlation: Option<String>,
        ) -> Result<aiperf_core::dispatch::turn::SampledSession> {
            self.source.next(correlation)
        }

        fn session_for(
            &self,
            conversation_id: &str,
            correlation: String,
        ) -> Result<aiperf_core::dispatch::turn::SampledSession> {
            self.source.session_for(conversation_id, correlation)
        }

        fn root_session_for(
            &self,
            conversation_id: &str,
            correlation: String,
        ) -> Result<aiperf_core::dispatch::turn::SampledSession> {
            self.bindings.borrow_mut().push(conversation_id.to_owned());
            if self.fail_on == Some(conversation_id) {
                bail!("injected root binding failure");
            }
            self.source.root_session_for(conversation_id, correlation)
        }
    }

    #[tokio::test]
    async fn roots_bind_once_at_setup_in_enumeration_not_timestamp_order() {
        let bindings = Rc::new(RefCell::new(Vec::new()));
        let source = ObservedRoots {
            source: timestamped_prepared_source(
                &[("late", 1200.0), ("first", 1000.0), ("tie", 1000.0)],
                "m",
            )
            .await,
            bindings: bindings.clone(),
            fail_on: None,
        };
        let workload = FixedScheduleWorkload::new(
            Box::new(source),
            Rc::new(DatasetFixedScheduleSource::new(FixedScheduleConfig::default()).unwrap()),
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap();
        assert!(bindings.borrow().is_empty());
        workload.setup().await.unwrap();
        workload.setup().await.unwrap();
        let entries = workload.prepared_entries().unwrap();
        assert_eq!(*bindings.borrow(), ["late", "first", "tie"]);
        assert_eq!(
            entries
                .iter()
                .map(|entry| entry.turn.conversation_id.as_str())
                .collect::<Vec<_>>(),
            ["first", "tie", "late"]
        );
    }

    #[tokio::test]
    async fn root_binding_failure_is_sticky_without_resampling() {
        let bindings = Rc::new(RefCell::new(Vec::new()));
        let source = ObservedRoots {
            source: timestamped_prepared_source(&[("late", 1200.0), ("first", 1000.0)], "m").await,
            bindings: bindings.clone(),
            fail_on: Some("first"),
        };
        let workload = FixedScheduleWorkload::new(
            Box::new(source),
            Rc::new(DatasetFixedScheduleSource::new(FixedScheduleConfig::default()).unwrap()),
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap();
        let first = workload.setup().await.unwrap_err().to_string();
        assert!(first.contains("injected root binding failure"));
        assert_eq!(workload.setup().await.unwrap_err().to_string(), first);
        assert_eq!(*bindings.borrow(), ["late", "first"]);
    }

    #[tokio::test]
    async fn malformed_metadata_fails_before_binding_any_roots() {
        let bindings = Rc::new(RefCell::new(Vec::new()));
        let source = ObservedRoots {
            source: synthetic_prepared_source(2, 2, 1, None, "m").await,
            bindings: bindings.clone(),
            fail_on: None,
        };
        let error = FixedScheduleWorkload::new(
            Box::new(source),
            Rc::new(DatasetFixedScheduleSource::new(FixedScheduleConfig::default()).unwrap()),
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .err()
        .unwrap();
        let message = error.to_string();
        assert!(message.contains("First turn of"), "{message}");
        assert!(message.contains("missing timestamp_ms"), "{message}");
        assert!(bindings.borrow().is_empty());
    }

    #[tokio::test]
    async fn shared_origin_preserves_residue_offsets_and_uses_last_ready_epoch() {
        let origin = FixedScheduleOrigin::new(2, Some(5_000.0), Some(RunCancellation::new()));
        let source = timestamped_prepared_source(&[("residue-one", 5_500.0)], "m").await;
        let schedule_source = Rc::new(
            DatasetFixedScheduleSource::new(FixedScheduleConfig {
                auto_offset_timestamps: true,
                start_offset_ms: None,
            })
            .unwrap(),
        );
        let workload = FixedScheduleWorkload::new(
            source,
            schedule_source.clone(),
            aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        )
        .unwrap()
        .with_origin(Some(origin.clone()));
        assert_eq!(workload.schedule().schedule_zero_ms, 5_000.0);
        let (early, late) = tokio::join!(origin.synchronize(10_000), origin.synchronize(20_000));
        assert_eq!(early.unwrap(), Some(20_000));
        assert_eq!(late.unwrap(), Some(20_000));
        assert_eq!(
            schedule_source
                .timestamp_to_ns(20_000, workload.schedule().schedule_zero_ms, 5_500.0)
                .unwrap(),
            500_020_000
        );
    }

    #[tokio::test]
    async fn run_cancellation_releases_waiter_when_another_shard_skips_the_phase() {
        let cancellation = RunCancellation::new();
        let origin = FixedScheduleOrigin::new(2, None, Some(cancellation.clone()));
        let waiting = origin.synchronize(10);
        tokio::pin!(waiting);
        assert!(futures::poll!(&mut waiting).is_pending());
        // The other participant never enters this phase and returns a normal
        // cancelled outcome instead; no failure guard should need to abort it.
        cancellation.cancel();
        assert_eq!(waiting.await.unwrap(), None);
        assert!(!origin.is_aborted());
    }

    #[tokio::test]
    async fn already_latched_cancellation_skips_even_a_ready_origin() {
        let cancellation = RunCancellation::new();
        cancellation.cancel();
        for participants in [1, 2] {
            let origin = FixedScheduleOrigin::new(participants, None, Some(cancellation.clone()));
            assert_eq!(origin.synchronize(10).await.unwrap(), None);
            assert!(!origin.is_aborted());
        }
    }

    #[tokio::test]
    async fn latched_cancellation_does_not_mask_a_genuine_origin_abort() {
        let cancellation = RunCancellation::new();
        let origin = FixedScheduleOrigin::new(2, None, Some(cancellation.clone()));
        let waiting = origin.synchronize(10);
        tokio::pin!(waiting);
        assert!(futures::poll!(&mut waiting).is_pending());
        cancellation.cancel();
        origin.abort();
        assert!(
            waiting
                .await
                .unwrap_err()
                .to_string()
                .contains("rendezvous aborted")
        );
    }

    #[tokio::test]
    async fn failed_shard_releases_origin_waiters() {
        let origin = FixedScheduleOrigin::new(2, None, None);
        let (waiting, ()) = tokio::join!(origin.synchronize(10), async {
            tokio::task::yield_now().await;
            origin.abort();
        });
        assert!(
            waiting
                .unwrap_err()
                .to_string()
                .contains("rendezvous aborted")
        );
    }

    #[tokio::test]
    async fn dropped_origin_guard_releases_waiters_for_every_phase() {
        let origins: HashMap<_, _> = (0..2)
            .map(|index| (index, FixedScheduleOrigin::new(2, None, None)))
            .collect();
        let waiting = origins[&0].synchronize(10);
        tokio::pin!(waiting);
        assert!(futures::poll!(&mut waiting).is_pending());
        drop(FixedScheduleOriginAbortGuard::new(&origins));
        assert!(
            waiting
                .await
                .unwrap_err()
                .to_string()
                .contains("rendezvous aborted")
        );
        assert!(origins.values().all(|origin| origin.is_aborted()));
    }

    #[test]
    fn origin_guard_can_abort_after_a_panic_while_origin_state_was_locked() {
        let origin = FixedScheduleOrigin::new(2, None, None);
        let origins = HashMap::from([(0, origin.clone())]);
        let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _guard = FixedScheduleOriginAbortGuard::new(&origins);
            let _state = origin.state.lock();
            panic!("injected panic with origin state locked");
        }));
        assert!(panic.is_err());
        assert!(origin.is_aborted());
    }

    #[tokio::test]
    async fn setup_sorts_stably_and_resolves_all_zero_modes() {
        let auto = DatasetFixedScheduleSource::new(FixedScheduleConfig {
            auto_offset_timestamps: true,
            start_offset_ms: None,
        })
        .unwrap();
        let source = timestamped_prepared_source(
            &[("late", 1200.0), ("first", 1000.0), ("tie", 1000.0)],
            "m",
        )
        .await;
        let schedule = auto.build_schedule(source.as_ref()).unwrap();
        assert_eq!(schedule.schedule_zero_ms, 1000.0);
        assert_eq!(
            schedule
                .entries
                .iter()
                .map(|entry| entry.conversation_id.as_str())
                .collect::<Vec<_>>(),
            vec!["first", "tie", "late"]
        );

        let manual = DatasetFixedScheduleSource::new(FixedScheduleConfig {
            auto_offset_timestamps: false,
            start_offset_ms: Some(500.0),
        })
        .unwrap();
        assert_eq!(
            manual
                .build_schedule(source.as_ref())
                .unwrap()
                .schedule_zero_ms,
            500.0
        );
        let zero = DatasetFixedScheduleSource::new(FixedScheduleConfig::default()).unwrap();
        assert_eq!(
            zero.build_schedule(source.as_ref())
                .unwrap()
                .schedule_zero_ms,
            0.0
        );
    }

    #[tokio::test]
    async fn setup_rejects_missing_first_timestamp_and_empty_dataset() {
        let source = synthetic_prepared_source(2, 2, 1, None, "m").await;
        let fixed = DatasetFixedScheduleSource::new(FixedScheduleConfig::default()).unwrap();
        let message = fixed
            .build_schedule(source.as_ref())
            .unwrap_err()
            .to_string();
        assert!(message.contains("First turn of"), "{message}");
        assert!(message.contains("missing timestamp_ms"), "{message}");

        let empty = EmptyConversationSource;
        let message = fixed.build_schedule(&empty).unwrap_err().to_string();
        assert_eq!(
            message, "No conversations with valid first-turn timestamps found",
            "{message}"
        );
    }

    struct EmptyConversationSource;

    impl ConversationSource for EmptyConversationSource {
        fn conversations(
            &self,
        ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_>
        {
            Box::new(std::iter::empty())
        }

        fn next(
            &mut self,
            _x_correlation_id: Option<String>,
        ) -> anyhow::Result<aiperf_core::dispatch::turn::SampledSession> {
            anyhow::bail!("empty conversation source")
        }

        fn session_for(
            &self,
            _conversation_id: &str,
            _x_correlation_id: String,
        ) -> anyhow::Result<aiperf_core::dispatch::turn::SampledSession> {
            anyhow::bail!("empty conversation source")
        }
    }

    #[test]
    fn timestamp_conversion_handles_past_and_fractional_values() {
        let fixed = DatasetFixedScheduleSource::new(FixedScheduleConfig::default()).unwrap();
        assert_eq!(fixed.timestamp_to_ns(1_000, 10.0, 9.5).unwrap(), -499_000);
        assert_eq!(milliseconds_to_ns(0.000_001_5).unwrap(), 2);
        assert_eq!(milliseconds_to_ns(0.000_002_5).unwrap(), 2);
    }

    struct DagMetadataSource {
        conversations: Vec<crate::dataset::model::ConversationMetadata>,
    }

    impl ConversationSource for DagMetadataSource {
        fn conversations(
            &self,
        ) -> Box<dyn ExactSizeIterator<Item = &crate::dataset::model::ConversationMetadata> + '_>
        {
            Box::new(self.conversations.iter())
        }

        fn next(
            &mut self,
            _x_correlation_id: Option<String>,
        ) -> anyhow::Result<aiperf_core::dispatch::turn::SampledSession> {
            anyhow::bail!("dag metadata source is schedule-only")
        }

        fn session_for(
            &self,
            _conversation_id: &str,
            _x_correlation_id: String,
        ) -> anyhow::Result<aiperf_core::dispatch::turn::SampledSession> {
            anyhow::bail!("dag metadata source is schedule-only")
        }
    }

    fn dag_conversation(
        id: &str,
        is_root: bool,
        timestamp_ms: f64,
    ) -> crate::dataset::model::ConversationMetadata {
        crate::dataset::model::ConversationMetadata {
            conversation_id: id.into(),
            turns: vec![crate::dataset::model::TurnMetadata {
                timestamp_ms: Some(timestamp_ms),
                delay_ms: None,
                trace_hash_ids: None,
                input_tokens: None,
                branch_ids: Default::default(),
                has_forks: false,
                prerequisites: Default::default(),
                audio_duration_seconds: None,
                source_kind: None,
                replay_source: None,
            }]
            .into(),
            context_mode: None,
            accuracy: None,
            dag: Some(crate::dataset::model::DagMetadata {
                branches: Default::default(),
                is_root,
                agent_depth: if is_root { 0 } else { 1 },
                parent_conversation_id: if is_root { None } else { Some("root".into()) },
                root_conversation_id: "root".into(),
            }),
        }
    }

    #[test]
    fn schedule_skips_dag_children_and_reports_an_all_child_dataset() {
        // Red control (root-only schedule): a DAG child must not be
        // scheduled as its own root, and a dataset of only children must say so
        // rather than reporting a timestamp problem.
        let fixed = DatasetFixedScheduleSource::new(FixedScheduleConfig::default()).unwrap();
        let source = DagMetadataSource {
            conversations: vec![
                dag_conversation("root", true, 1000.0),
                dag_conversation("child", false, 1000.0),
            ],
        };
        let schedule = fixed.build_schedule(&source).unwrap();
        assert_eq!(schedule.entries.len(), 1);
        assert_eq!(schedule.entries[0].conversation_id, "root");

        let only_children = DagMetadataSource {
            conversations: vec![dag_conversation("child", false, 1000.0)],
        };
        let message = fixed
            .build_schedule(&only_children)
            .unwrap_err()
            .to_string();
        assert!(
            message.contains("No root conversations to schedule"),
            "{message}"
        );
    }

    #[test]
    fn manual_offset_rejects_negative_or_non_finite_values() {
        for value in [-1.0, f64::NAN, f64::INFINITY] {
            assert!(
                DatasetFixedScheduleSource::new(FixedScheduleConfig {
                    auto_offset_timestamps: false,
                    start_offset_ms: Some(value),
                })
                .is_err()
            );
        }
    }

    #[test]
    fn auto_offset_conflicts_with_an_explicit_start_offset() {
        assert!(
            DatasetFixedScheduleSource::new(FixedScheduleConfig {
                auto_offset_timestamps: true,
                start_offset_ms: Some(500.0),
            })
            .unwrap_err()
            .to_string()
            .contains("auto-offset conflicts with an explicit start offset")
        );
        // Each anchoring mode on its own still builds.
        assert!(
            DatasetFixedScheduleSource::new(FixedScheduleConfig {
                auto_offset_timestamps: true,
                start_offset_ms: None,
            })
            .is_ok()
        );
        assert!(
            DatasetFixedScheduleSource::new(FixedScheduleConfig {
                auto_offset_timestamps: false,
                start_offset_ms: Some(500.0),
            })
            .is_ok()
        );
    }
}
