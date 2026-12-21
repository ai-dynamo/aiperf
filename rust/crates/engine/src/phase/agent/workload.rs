// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `AgentWorkload`: live agent sessions as `aiperf profile` phase load.
//!
//! A phase admits closed-loop agent sessions. A `concurrency` phase is `N`
//! live sessions (the phase's long-lived session pool); a rate phase
//! (`poisson`, `gamma`, `constant`) is a session-ARRIVAL rate, paced exactly
//! as [`RequestRateWorkload`](aiperf_workloads::scheduling::request_rate::RequestRateWorkload) paces
//! requests: under `independent` sharding the worker's sliced stream is
//! staggered on the single-issuer grid.
//!
//! The admission loop only takes a slot and spawns the session task. The
//! session task starts the session's live wall budget, opens its environment
//! (so admission never waits on a container start), runs
//! [`AgentSessionRunner::run`], closes the environment, releases the slot and
//! notifies the workload's progress.
//!
//! **Transient refusal versus terminal stop.** The loop runs while
//! `can_issue(false)` holds. A refused new session (`!can_issue(true)`), a
//! turn-0 refusal (`NotStarted`), or no free slot waits and re-checks: the
//! wait races this workload's progress (every session close), the session
//! pool's release, the runtime's stop notification, and — on a virtual clock
//! — the idle horizon, so SimClock time advances. A transient refusal never
//! soft-stops a live session; only a terminal stop (below) does, and after
//! admission ends `execute` drains its live sessions before returning.
//!
//! **Phase end.** `execute` owns the phase-scoped `phase_stop` latch through a
//! `CancelOnDrop { PhaseEnd }`; every session's `stop` latch is its child
//! (`SessionCancel::profile`). A watcher fires it when `!can_issue(false)`
//! after a stop notification, and the phase dropping the workload future
//! fires it through the guard. The watcher arms no clock timer. In-flight
//! model calls are not cancelled by a soft stop; they settle in return grace.
//! Grace escalation (`cancel_all`) aborts the session tasks; their guards
//! retire as `SessionEnd::Aborted`.
//!
//! **Environments.** With the Docker opt-in, each worker's phase owns an
//! [`AgentEnvironmentSidecar`]: its `start` creates the phase's environment
//! reaper (untracked, so `cancel_all` cannot abort it) and its `finish` —
//! which the phase awaits after the scheduler is idle, on every phase end —
//! drains the reaper and sweeps the phase's run label.
//!
//! **Admission breaker.** Each worker owns one
//! [`AdmissionBreaker`] (the type the eval suite scheduler consults
//! before Provision) across its phases. A sandbox that fails to open, a
//! session lost with its sandbox, and a transient provider failure
//! (`unavailable`, `rate_limit_exhausted`, `malformed`; the suite's rule)
//! record an infrastructure failure; enough inside the window trip it. While
//! tripped, admission waits on the breaker's probes (the environment
//! factory's [`probe`](AgentEnvironmentFactory::probe) and a TCP connect to
//! every endpoint `host:port`) or the phase's stop and then re-checks: it
//! never exits on a paused breaker, and live sessions and their continuations
//! are never paused (the breaker is not an `IssuanceGate`). A backend whose
//! probes pass while its sandboxes still never open would cycle the breaker
//! forever, so that many consecutive open failures — four breaker thresholds
//! — fail the workload closed.

use std::cell::{Cell, RefCell};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::Arc;

use anyhow::{Result, bail};
use async_trait::async_trait;
use bytes::Bytes;
use tokio::sync::Notify;

use crate::kernel::agent::admission::endpoint_probes;
use crate::kernel::agent::runner::AgentRunResult;
use crate::kernel::agent::trajectory::TrajectoryStore;
use aiperf_core::clock::Clock;
use aiperf_core::clock::ClockDeadline;
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_workloads::agent::admission::{AdmissionBreaker, AdmissionPolicy, AdmissionProbe};
use aiperf_workloads::agent::api::cancel::CancelLatch;
use aiperf_workloads::agent::api::cancel::CancelOnDrop;
use aiperf_workloads::agent::api::tool::ToolDispatcher;
use aiperf_workloads::agent::cancel::SessionCancel;
use aiperf_workloads::routing::events::CreditReturnKind;
use aiperf_workloads::routing::ids::CreditId;
use aiperf_workloads::timing::LocalPhaseFuture;
use {
    aiperf_workloads::adaptive::IntervalGenerator, aiperf_workloads::adaptive::SlotGuard,
    aiperf_workloads::adaptive::SlotPool,
};
use {
    aiperf_workloads::agent::api::environment::AgentEnvironmentFactory,
    aiperf_workloads::agent::api::environment::AgentEnvironmentGuard,
    aiperf_workloads::agent::api::environment::EnvLabel,
    aiperf_workloads::agent::api::environment::EnvironmentOpenContext,
    aiperf_workloads::agent::api::environment::EnvironmentReaper,
    aiperf_workloads::agent::api::environment::ResolvedEnvironmentSpec,
};
use {
    aiperf_workloads::timing::arrival::bounded_reanchor_target,
    aiperf_workloads::timing::arrival::max_catchup_ns_from_environment,
};

use aiperf_workloads::scheduling::agent_task::AgentTaskPlan;
use aiperf_workloads::scheduling::phase_sidecar::ScheduledPhaseSidecar;
use aiperf_workloads::scheduling::request_rate::VIRTUAL_IDLE_HORIZON_NS;
use aiperf_workloads::timing::scheduler::LocalTaskScheduler;
use {
    crate::phase::agent::session_runner::AgentSessionRequest,
    crate::phase::agent::session_runner::AgentSessionRunner,
    crate::phase::agent::session_runner::AgentTask,
    crate::phase::agent::session_runner::SessionEnvelope,
};
use {
    aiperf_workloads::scheduling::scheduled::ScheduledRuntime,
    aiperf_workloads::scheduling::scheduled::Workload,
};

/// The reaper's bounded queue per worker phase.
const REAPER_CAPACITY: usize = 64;
/// Bound on one environment close inside the reaper.
const ENVIRONMENT_CLOSE_TIMEOUT_NS: u64 = 60_000_000_000;
/// The session's wall stop lands this far before its live budget ends, so the
/// session ends on its own wall limit rather than on a command deadline
/// clamped to the exhausted budget (eval's trial guard, same value).
const WALL_STOP_GUARD_NS: u64 = 2_000_000_000;
/// Breaker thresholds of consecutive environment-open failures, with no open
/// succeeding in between, that fail the workload closed. With opens arriving
/// one at a time, the breaker has paused and resumed admission on passing
/// probes three times before this and the backend still opens nothing. Opens
/// already in flight when the breaker trips still fail and count, so under
/// concurrency at or above the limit one burst of failed opens (a daemon blip)
/// can reach it before the breaker probes at all: still fail-closed, earlier.
const ENVIRONMENT_FAILURE_THRESHOLDS: u32 = 4;
/// Real-clock bound on one admission wait: re-checks admission changes no
/// local notification reports (another worker's retirement under shared
/// admission). Real-clock timers are never virtual jump targets.
const REAL_RECHECK_HORIZON_NS: i64 = 10_000_000;
/// The bounded echo output of the environment-free `echo` preset's tool.
const ECHO_TOOL_OUTPUT: &[u8] = b"{}";

/// Run-level agent inputs every worker builds its phases from.
///
/// Plain `Send + Sync` data: each worker thread derives its own worker-local
/// services ([`AgentWorkerServices`]) from it.
#[derive(Clone)]
pub struct AgentRunInputs {
    /// The lowered task corpus and policy.
    pub plan: AgentTaskPlan,
    /// The default endpoint profile's envelope facts under the run's model.
    pub envelope: SessionEnvelope,
    /// The default endpoint profile's prepared binding.
    pub endpoint: PreparedEndpointReference,
    /// The run's label root; each worker phase labels its sandboxes
    /// `{root}-w{worker}-p{phase}` so a phase-end sweep never removes another
    /// worker's or phase's live sandbox.
    pub label_root: String,
    /// The trial directory handed to the trajectory store (profile sessions
    /// record no trajectory files; validation refuses `trajectory` other than
    /// `off` under `aiperf profile`).
    pub artifact_dir: PathBuf,
    /// The default endpoint profile's URLs: the breaker's TCP probe targets.
    pub endpoint_urls: Vec<String>,
    /// The admission breaker's policy (5 failures in 60 s, probe every
    /// 10 s; tests shorten it).
    pub admission: AdmissionPolicy,
    /// Each phase's authored (unsliced) `requests` budget, by phase index.
    pub phase_requests: Vec<Option<u64>>,
}

impl AgentRunInputs {
    /// Bind the run's inputs; the label root is minted once per run.
    pub fn new(
        plan: AgentTaskPlan,
        envelope: SessionEnvelope,
        endpoint: PreparedEndpointReference,
        endpoint_urls: Vec<String>,
        phase_requests: Vec<Option<u64>>,
        artifact_dir: PathBuf,
    ) -> Result<Self> {
        Ok(Self {
            plan,
            envelope,
            endpoint,
            label_root: mint_label_root()?,
            artifact_dir,
            endpoint_urls,
            admission: AdmissionPolicy::default(),
            phase_requests,
        })
    }
}

/// The run's sandbox label root: `aiperf-profile-` and 128 bits from the OS
/// CSPRNG as 32 lowercase hex characters.
///
/// Random per execution by decision: a destructive phase-end sweep selects
/// sandboxes by this label, so no two executions, not even concurrent runs
/// of one seeded configuration, may share it. It never derives from the run
/// seed, a counter or a timestamp. An unavailable OS RNG refuses the run
/// before any sandbox exists.
fn mint_label_root() -> Result<String> {
    let token = aiperf_core::rng::os_entropy::hex::<16>()
        .map_err(|error| anyhow::anyhow!("minting the agent sandbox label root: {error}"))?;
    Ok(format!("aiperf-profile-{token}"))
}

/// The empty resident view an agent run hands the shared scheduled plumbing.
///
/// Agent phases admit sessions over the task corpus and never read a resident
/// dataset; the scheduled driver's view-typed inputs (the sharded bundle, the
/// unused conversation-source factory) get this view, which no agent phase
/// samples.
pub fn empty_agent_dataset_view() -> Result<aiperf_workloads::dataset::ResidentDatasetView> {
    let dataset = aiperf_workloads::dataset::Dataset::new(
        Vec::new(),
        Arc::new(aiperf_core::segment_store::layered::LayeredSegmentBuilder::new().freeze()?),
        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        aiperf_workloads::dataset::model::ConversationContextMode::MessageArrayWithResponses,
    )?;
    Ok(aiperf_workloads::dataset::ResidentDatasetView::full(
        Arc::new(dataset),
    ))
}

/// One worker's agent services, built on its own thread.
pub struct AgentWorkerServices {
    inputs: AgentRunInputs,
    /// This worker's index in the run's worker grid.
    worker: usize,
    /// The run's worker-grid width.
    workers: usize,
    /// The worker-local environment factory (the Docker opt-in only).
    factory: Option<Rc<dyn AgentEnvironmentFactory>>,
    /// The worker's trajectory store (no files under `trajectory: off`).
    trajectories: Rc<TrajectoryStore>,
    /// Sessions admitted on this worker across all phases, the corpus cursor.
    admitted: Cell<u64>,
    /// Sessions spawned on this worker across all phases and both spawn paths
    /// (autonomous and controller-credit): the per-session retry-jitter
    /// identity, so concurrent sessions of one task do not share one backoff
    /// schedule.
    spawned: Cell<u64>,
    /// The worker's trial-admission breaker, shared by its phases.
    breaker: Rc<AdmissionBreaker>,
    /// Consecutive environment-open failures, with no open succeeding in
    /// between, across the worker's phases.
    environment_failures: Cell<u32>,
}

impl AgentWorkerServices {
    /// Build one worker's services on its thread. A Docker run builds the
    /// worker's factory here, its fail-closed preflight point.
    pub fn build(
        inputs: &AgentRunInputs,
        worker: usize,
        workers: usize,
        clock: &Rc<dyn Clock>,
    ) -> Result<Rc<Self>> {
        Self::build_with_trajectories(inputs, worker, workers, clock, TrajectoryStore::new)
    }

    fn build_with_trajectories(
        inputs: &AgentRunInputs,
        worker: usize,
        workers: usize,
        clock: &Rc<dyn Clock>,
        trajectories: impl FnOnce() -> TrajectoryStore,
    ) -> Result<Rc<Self>> {
        let factory = match (
            inputs.plan.environment_spec().is_some(),
            inputs.plan.environments.as_ref(),
        ) {
            (true, Some(source)) => Some(source.build(&format!("w{worker}"), clock).map_err(
                |error| anyhow::anyhow!("building the agent environment factory: {error}"),
            )?),
            (true, None) => bail!(
                "agent.environment.kind: docker needs the Docker agent environment, which this \
                 runner distribution does not provide"
            ),
            (false, _) => None,
        };
        let mut probes: Vec<AdmissionProbe> = Vec::new();
        if let Some(factory) = factory.clone() {
            let clock = clock.clone();
            probes.push(Box::new(move || {
                let factory = factory.clone();
                let clock = clock.clone();
                Box::pin(async move { factory.probe(&clock).await })
            }));
        }
        probes.extend(endpoint_probes(
            clock,
            inputs.endpoint_urls.iter().map(String::as_str),
        ));
        let breaker = AdmissionBreaker::new(clock.clone(), inputs.admission, probes)
            .map_err(|error| anyhow::anyhow!("building the agent admission breaker: {error}"))?;
        Ok(Rc::new(Self {
            inputs: inputs.clone(),
            worker,
            workers: workers.max(1),
            factory,
            trajectories: Rc::new(trajectories()),
            admitted: Cell::new(0),
            spawned: Cell::new(0),
            breaker: Rc::new(breaker),
            environment_failures: Cell::new(0),
        }))
    }

    /// Packed identity scope for this absolute worker-grid index, local lane zero.
    /// Refuse an index outside the identity format instead of truncating it.
    pub(crate) fn identity_lane(&self) -> Result<u64> {
        let worker = u32::try_from(self.worker).map_err(|_| {
            anyhow::anyhow!(
                "agent worker index exceeds identity format: {}",
                self.worker
            )
        })?;
        Ok(aiperf_core::dispatch::identity::absolute_lane(worker, 0))
    }

    /// Record one infrastructure failure on the worker's breaker.
    fn record_infrastructure_failure(&self, cause: &dyn std::fmt::Debug) {
        tracing::debug!(worker = self.worker, ?cause, "agent infrastructure failure");
        if self.breaker.record_infrastructure_failure() {
            tracing::warn!(
                worker = self.worker,
                ?cause,
                "agent admission breaker tripped: new sessions pause until the environment \
                 and endpoint probes pass; live sessions continue"
            );
        }
    }

    /// Warn once per phase (from grid worker 0) when the phase's `requests`
    /// budget — model calls, sliced per worker — leaves some worker less than
    /// one session's `model_calls`: every session on that worker then ends at
    /// its slice rather than at submit, which is not closed-loop agent load.
    /// Slices are non-increasing in the worker index, so the last worker's is
    /// the smallest. `sessions` and `duration` slice whole sessions and have
    /// no such trap.
    pub fn warn_on_truncating_request_slice(&self, phase_index: usize, phase: &str) {
        let Some(Some(requests)) = self.inputs.phase_requests.get(phase_index).copied() else {
            return;
        };
        let (Ok(workers), Ok(last)) = (
            u32::try_from(self.workers),
            u32::try_from(self.workers.saturating_sub(1)),
        ) else {
            return;
        };
        let model_calls = u64::from(self.inputs.plan.agent().limits.model_calls);
        let smallest_slice =
            aiperf_core::model::distributed::owned_positions(requests, last, workers);
        if self.worker == 0 && workers > 1 && smallest_slice < model_calls {
            tracing::warn!(
                phase,
                requests,
                workers,
                smallest_slice,
                model_calls,
                "an agent phase's requests budget (model calls) is split across runtime.workers; \
                 a worker's slice is below agent.limits.model_calls, so its sessions end at the \
                 slice, not at submit; prefer sessions or duration, fewer workers, or a larger \
                 requests budget"
            );
        }
    }

    /// Consecutive environment-open failures that fail the workload closed.
    fn max_environment_failures(&self) -> u32 {
        self.inputs
            .admission
            .failure_threshold
            .saturating_mul(ENVIRONMENT_FAILURE_THRESHOLDS)
    }

    /// The phase-scoped environment sidecar for a Docker run, or `None`.
    pub fn environment_sidecar(
        &self,
        phase_index: usize,
        clock: Rc<dyn Clock>,
    ) -> Result<Option<Rc<AgentEnvironmentSidecar>>> {
        let (Some(factory), Some(spec)) =
            (self.factory.clone(), self.inputs.plan.environment_spec())
        else {
            return Ok(None);
        };
        let label = EnvLabel::new(format!(
            "{}-w{}-p{phase_index}",
            self.inputs.label_root, self.worker
        ))
        .map_err(|error| anyhow::anyhow!("minting the agent phase label: {error}"))?;
        Ok(Some(Rc::new(AgentEnvironmentSidecar {
            factory,
            spec,
            label,
            clock,
            reaper: RefCell::new(None),
        })))
    }
}

/// The phase sidecar that owns one worker phase's sandbox teardown.
///
/// `finish` runs in the phase's finalize after the scheduler is idle, on every
/// phase end (including the request-count and duration stops that drop the
/// workload future): it drains the phase's reaper, then sweeps the phase label.
pub struct AgentEnvironmentSidecar {
    factory: Rc<dyn AgentEnvironmentFactory>,
    spec: ResolvedEnvironmentSpec,
    label: EnvLabel,
    clock: Rc<dyn Clock>,
    reaper: RefCell<Option<Rc<EnvironmentReaper>>>,
}

impl AgentEnvironmentSidecar {
    /// Open one session's sandbox under the phase's reaper and label.
    async fn open(
        &self,
        deadline: Option<&ClockDeadline>,
    ) -> Result<AgentEnvironmentGuard, String> {
        let reaper = self
            .reaper
            .borrow()
            .clone()
            .ok_or_else(|| "the phase environment sidecar has not started".to_owned())?;
        self.factory
            .open(
                &self.spec,
                EnvironmentOpenContext {
                    reaper: &reaper,
                    clock: &self.clock,
                    label: &self.label,
                    agent_deadline: deadline,
                },
            )
            .await
            .map_err(|error| error.to_string())
    }
}

impl ScheduledPhaseSidecar for AgentEnvironmentSidecar {
    fn start(&self) -> LocalPhaseFuture<Result<()>> {
        // The reaper spawns its untracked task on the phase's `LocalSet`; the
        // sidecar start is the first point that runs there.
        let reaper = EnvironmentReaper::new(
            self.clock.clone(),
            REAPER_CAPACITY,
            ENVIRONMENT_CLOSE_TIMEOUT_NS,
        );
        *self.reaper.borrow_mut() = Some(reaper);
        Box::pin(async { Ok(()) })
    }

    fn finish(&self) -> LocalPhaseFuture<Result<()>> {
        let reaper = self.reaper.borrow_mut().take();
        let factory = self.factory.clone();
        let label = self.label.clone();
        Box::pin(async move {
            if let Some(reaper) = reaper {
                reaper.drain().await;
                let leaked = reaper.leaked_environments();
                if leaked > 0 {
                    tracing::warn!(
                        %label,
                        leaked,
                        "agent sandboxes left to the run-label sweep"
                    );
                }
            }
            match factory.sweep(&label).await {
                Ok(0) => {}
                Ok(removed) => {
                    tracing::warn!(%label, removed, "the run-label sweep removed agent sandboxes")
                }
                Err(error) => tracing::warn!(
                    %label,
                    %error,
                    "the run-label sweep failed; agent sandboxes may remain labelled"
                ),
            }
            Ok(())
        })
    }
}

/// Workload-local state shared with the `'static` session tasks.
#[derive(Default)]
pub struct AgentWorkloadState {
    /// Fired on every session close (permit semantics: a close between a
    /// check and the await is not lost).
    progress: Notify,
    /// Session tasks spawned and not yet closed.
    live: Cell<u32>,
    /// Sessions that ran to a terminal outcome.
    completed: Cell<u64>,
    /// Sessions whose terminal outcome was a cancellation.
    cancelled: Cell<u64>,
    /// Sessions refused at turn zero (transient admission).
    not_started: Cell<u64>,
    failure: RefCell<Option<String>>,
}

impl AgentWorkloadState {
    fn fail(&self, error: impl Into<String>) {
        let mut failure = self.failure.borrow_mut();
        if failure.is_none() {
            *failure = Some(error.into());
        }
        drop(failure);
        self.progress.notify_one();
    }

    fn has_failed(&self) -> bool {
        self.failure.borrow().is_some()
    }

    fn close_session(&self) {
        self.live.set(self.live.get().saturating_sub(1));
        self.progress.notify_one();
    }

    /// Terminal-outcome counts: `(completed, cancelled, not_started)`.
    #[cfg(test)]
    pub fn counts(&self) -> (u64, u64, u64) {
        (
            self.completed.get(),
            self.cancelled.get(),
            self.not_started.get(),
        )
    }
}

/// The phase-scoped agent session workload.
pub struct AgentWorkload {
    services: Rc<AgentWorkerServices>,
    /// The session-arrival generator of a rate phase; `None` for a
    /// `concurrency` phase (closed loop, no arrival pacing).
    arrivals: Option<Rc<RefCell<Box<dyn IntervalGenerator>>>>,
    /// `independent` sharding: this worker's arrival stagger.
    arrival_stagger_ns: i64,
    /// The phase's long-lived session pool (`concurrency` cap), when authored.
    session_slots: Option<Rc<SlotPool>>,
    /// The phase's sandbox sidecar (the Docker opt-in only).
    environments: Option<Rc<AgentEnvironmentSidecar>>,
    max_catchup_ns: i64,
    state: Rc<AgentWorkloadState>,
    controller: Option<AgentCreditAdmission>,
}

/// Session credits hold controller admission until the complete tool loop closes.
struct AgentCreditAdmission {
    source: Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>,
    phase: u32,
    owned: Rc<RefCell<std::collections::HashMap<CreditId, CancelLatch>>>,
}

struct PendingAgentSession {
    credit: CreditId,
    entry: aiperf_workloads::scheduling::agent_task::AgentTaskEntry,
    cancel: CancelLatch,
}

impl AgentCreditAdmission {
    fn cancel(&self, credits: &[CreditId]) {
        for (credit, cancel) in self.owned.borrow().iter() {
            if credits.is_empty() || credits.contains(credit) {
                cancel.fire(CancelSource::PhaseEnd);
            }
        }
    }

    async fn settle_cancelled(
        &self,
        pending: &mut std::collections::VecDeque<PendingAgentSession>,
    ) -> Result<()> {
        for _ in 0..pending.len() {
            let Some(session) = pending.pop_front() else {
                break;
            };
            if session.cancel.source().is_some() {
                self.source
                    .report(
                        aiperf_workloads::scheduling::credit_work::WorkerCreditEvent::Return {
                            credit: session.credit,
                            kind: CreditReturnKind::Cancelled,
                            context_overflow: false,
                            end_conversation_on_truncation: false,
                            completion_error:
                                aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                        },
                    )
                    .await?;
                self.owned.borrow_mut().remove(&session.credit);
            } else {
                pending.push_back(session);
            }
        }
        Ok(())
    }
}

struct AgentCreditScope(Rc<RefCell<std::collections::HashMap<CreditId, CancelLatch>>>);

impl Drop for AgentCreditScope {
    fn drop(&mut self) {
        for cancel in self.0.borrow().values() {
            cancel.fire(CancelSource::PhaseEnd);
        }
    }
}

impl AgentWorkload {
    /// Build one phase's workload over the worker's services.
    pub fn new(
        services: Rc<AgentWorkerServices>,
        arrivals: Option<Rc<RefCell<Box<dyn IntervalGenerator>>>>,
        session_slots: Option<Rc<SlotPool>>,
        environments: Option<Rc<AgentEnvironmentSidecar>>,
    ) -> Result<Self> {
        Ok(Self {
            services,
            arrivals,
            arrival_stagger_ns: 0,
            session_slots,
            environments,
            max_catchup_ns: max_catchup_ns_from_environment()?,
            state: Rc::new(AgentWorkloadState::default()),
            controller: None,
        })
    }

    /// Replace autonomous session admission with controller-issued task positions.
    pub fn with_controller(
        mut self,
        source: Rc<dyn aiperf_workloads::scheduling::credit_work::CreditWorkSource>,
        phase: u32,
    ) -> Self {
        self.controller = Some(AgentCreditAdmission {
            source,
            phase,
            owned: Rc::new(RefCell::new(std::collections::HashMap::new())),
        });
        self
    }

    /// Stagger this worker's sliced arrival stream (`independent`).
    pub fn with_arrival_stagger_ns(mut self, stagger_ns: i64) -> Self {
        self.arrival_stagger_ns = stagger_ns;
        self
    }

    /// The workload-local state (test seam).
    #[cfg(test)]
    pub fn state(&self) -> &Rc<AgentWorkloadState> {
        &self.state
    }

    /// Wait for a reason to re-check admission: a session close, the
    /// runtime's stop notification (armed by the caller before its checks, so
    /// a stop between check and await is not lost), a pool release when the
    /// wait is for a free slot, and a bounded re-check horizon on the clock.
    ///
    /// The pool is raced only when the wait is for a slot: while new sessions
    /// are refused, a free slot is already releasable and racing it would
    /// complete immediately and spin the loop. The horizon covers the
    /// admission changes no local notification reports and, on a virtual
    /// clock, parks on the clock so virtual time advances
    /// (`RequestRateWorkload`'s idle horizon).
    async fn wait_for_admission_change(
        &self,
        runtime: &ScheduledRuntime,
        stop: std::pin::Pin<&mut tokio::sync::futures::Notified<'_>>,
        is_waiting_for_slot: bool,
    ) {
        let clock = runtime.clock();
        let progress = self.state.progress.notified();
        let pool_release = async {
            match self.session_slots.as_ref() {
                Some(pool) if is_waiting_for_slot => pool.wait_for_release().await,
                _ => std::future::pending().await,
            }
        };
        let horizon_ns = if clock.is_virtual() {
            VIRTUAL_IDLE_HORIZON_NS
        } else {
            REAL_RECHECK_HORIZON_NS
        };
        let horizon = clock.sleep(horizon_ns);
        tokio::select! {
            biased;
            () = progress => {}
            () = stop => {}
            () = pool_release => {}
            () = horizon => {}
        }
    }

    /// The next arrival target of a rate phase, or `None` for `concurrency`.
    fn next_arrival_ns(
        &self,
        runtime: &ScheduledRuntime,
        local_target_ns: &mut i64,
    ) -> Option<i64> {
        let arrivals = self.arrivals.as_ref()?;
        let target =
            bounded_reanchor_target(*local_target_ns, runtime.now_ns(), self.max_catchup_ns);
        *local_target_ns = target.saturating_add(arrivals.borrow_mut().next_interval_ns());
        Some(target)
    }

    /// Wait out a tripped breaker: `true` once its probes pass, `false` once
    /// admission has ended (the phase's stop, or a live session failed the
    /// workload). A paused breaker never ends admission by itself.
    ///
    /// One `admitted()` future spans every wake-up, so a session close or a
    /// stop notification that does not end admission never cancels and
    /// restarts the probe round (which would starve resumption while live
    /// sessions keep closing).
    async fn wait_for_breaker(&self, runtime: &ScheduledRuntime) -> bool {
        let admitted = self.services.breaker.admitted();
        tokio::pin!(admitted);
        loop {
            let stop = runtime.stop_notified();
            tokio::pin!(stop);
            stop.as_mut().enable();
            if self.state.has_failed() || !runtime.can_issue(false) {
                return false;
            }
            tokio::select! {
                () = admitted.as_mut() => {
                    tracing::info!(
                        worker = self.services.worker,
                        "agent admission breaker resumed: the environment and endpoint probes \
                         passed"
                    );
                    return true;
                }
                () = stop => {}
                () = self.state.progress.notified() => {}
            }
        }
    }

    /// Wait until one session may be admitted, returning its slot (when the
    /// phase has a pool), or `None` once admission has ended.
    async fn admit_one(&self, runtime: &ScheduledRuntime) -> Option<Option<SlotGuard>> {
        loop {
            let stop = runtime.stop_notified();
            tokio::pin!(stop);
            stop.as_mut().enable();
            if self.state.has_failed() || !runtime.can_issue(false) {
                return None;
            }
            if self.services.breaker.is_paused() {
                if !self.wait_for_breaker(runtime).await {
                    return None;
                }
                continue;
            }
            let is_refused = !runtime.can_issue(true);
            if !is_refused {
                match self.session_slots.as_ref() {
                    None => return Some(None),
                    Some(pool) => {
                        if let Some(guard) = pool.try_acquire() {
                            return Some(Some(guard));
                        }
                    }
                }
            }
            // Transient: a refused new session, no free slot, or a turn-0
            // refusal that just released its slot. Wait and re-check; never
            // exit while `can_issue(false)` holds.
            self.wait_for_admission_change(runtime, stop.as_mut(), !is_refused)
                .await;
        }
    }

    /// Spawn one session task on the phase scheduler.
    fn spawn_session(
        &self,
        runtime: &Rc<ScheduledRuntime>,
        runner: &Rc<AgentSessionRunner>,
        phase_stop: &CancelLatch,
        slot: Option<SlotGuard>,
    ) {
        let services = self.services.clone();
        let ordinal = services.admitted.get();
        services.admitted.set(ordinal.saturating_add(1));
        let entry = services
            .inputs
            .plan
            .task_for(services.worker, services.workers, ordinal)
            .clone();
        self.spawn_entry(runtime, runner, phase_stop, slot, entry, None);
    }

    fn spawn_entry(
        &self,
        runtime: &Rc<ScheduledRuntime>,
        runner: &Rc<AgentSessionRunner>,
        phase_stop: &CancelLatch,
        slot: Option<SlotGuard>,
        entry: aiperf_workloads::scheduling::agent_task::AgentTaskEntry,
        credit: Option<CreditId>,
    ) {
        let services = self.services.clone();
        // The worker-local spawn ordinal joins the session's model-retry
        // jitter seed (with the worker index) so concurrent sessions of one
        // task draw independent backoff schedules; the bump precedes the
        // spawn, keeping the identity stable for the session's whole life.
        let session_ordinal = services
            .spawned
            .replace(services.spawned.get().saturating_add(1));
        let completion = self.controller.as_ref().and_then(|controller| {
            credit.map(|credit| (controller.source.clone(), controller.owned.clone(), credit))
        });
        let state = self.state.clone();
        let runner = runner.clone();
        let environments = self.environments.clone();
        let clock = runtime.clock();
        let cancel = SessionCancel::profile(phase_stop);
        state.live.set(state.live.get().saturating_add(1));
        runtime.scheduler().execute_async(Box::pin(async move {
            let kind = run_session(SessionTask {
                services,
                entry_task_id: entry.task_id,
                instruction: entry.instruction,
                session_ordinal,
                state: state.clone(),
                runner,
                environments,
                clock,
                cancel,
            })
            .await;
            drop(slot);
            if let Some((source, owned, credit)) = completion {
                owned.borrow_mut().remove(&credit);
                if let Err(error) = source
                    .report(
                        aiperf_workloads::scheduling::credit_work::WorkerCreditEvent::Return {
                            credit,
                            kind,
                            context_overflow: false,
                            end_conversation_on_truncation: false,
                            completion_error:
                                aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                        },
                    )
                    .await
                {
                    state.fail(format!("returning an agent session credit: {error:#}"));
                }
            }
            state.close_session();
        }));
    }

    async fn admit(&self, runtime: &Rc<ScheduledRuntime>, phase_stop: &CancelLatch) {
        let runner = Rc::new(AgentSessionRunner::over_phase_runtime(
            runtime.clone(),
            self.services.trajectories.clone(),
            self.services.inputs.envelope.clone(),
        ));
        let mut rate_changes = self
            .arrivals
            .as_ref()
            .and_then(|arrivals| arrivals.borrow().rate_changes());
        // Local pacing owns an eager lookahead.
        let mut local_target_ns = self
            .arrivals
            .as_ref()
            .map(|arrivals| {
                runtime
                    .phase_start_ns()
                    .saturating_add(self.arrival_stagger_ns)
                    .saturating_add(arrivals.borrow_mut().next_interval_ns())
            })
            .unwrap_or_default();
        loop {
            if self.state.has_failed() || !runtime.can_issue(false) {
                return;
            }
            if let Some(mut scheduled_ns) = self.next_arrival_ns(runtime, &mut local_target_ns) {
                let following_interval_ns = local_target_ns.saturating_sub(scheduled_ns);
                if scheduled_ns > runtime.now_ns() {
                    loop {
                        tokio::select! {
                            biased;
                            changed = async {
                                match rate_changes.as_mut() {
                                    Some(changes) => changes.changed().await,
                                    None => std::future::pending().await,
                                }
                            } => {
                                if changed.is_err() {
                                    self.state.fail("agent rate-change signal closed while pacing".to_owned());
                                    return;
                                }
                                if self.state.has_failed() || !runtime.can_issue(false) {
                                    return;
                                }
                                if self.services.workers > 1 {
                                    continue;
                                }
                                if let Some(arrivals) = &self.arrivals {
                                    scheduled_ns = scheduled_ns.min(runtime.now_ns().saturating_add(
                                        arrivals.borrow_mut().next_interval_ns(),
                                    ));
                                }
                                // Keep the eagerly drawn following interval after moving this arrival.
                                local_target_ns = scheduled_ns.saturating_add(following_interval_ns);
                                if scheduled_ns <= runtime.now_ns() {
                                    tokio::task::yield_now().await;
                                    break;
                                }
                            }
                            can_issue = runtime.wait_until_or_stop(scheduled_ns) => {
                                if !can_issue {
                                    return;
                                }
                                break;
                            }
                        }
                    }
                } else {
                    tokio::task::yield_now().await;
                }
            }
            let Some(slot) = self.admit_one(runtime).await else {
                return;
            };
            self.spawn_session(runtime, &runner, phase_stop, slot);
            // Let the spawned session reach its first issue before the next
            // admission check reads the stop counters.
            tokio::task::yield_now().await;
        }
    }

    async fn consume_controller(&self, runtime: &Rc<ScheduledRuntime>) -> Result<()> {
        use {
            aiperf_workloads::scheduling::credit_work::ControllerWorkCommand,
            aiperf_workloads::scheduling::credit_work::WorkerCreditEvent,
        };
        let Some(controller) = &self.controller else {
            return Ok(());
        };
        let _scope = AgentCreditScope(controller.owned.clone());
        if controller.phase == 0 {
            controller
                .source
                .report(WorkerCreditEvent::Connected {
                    worker_slots: controller.source.worker_slots(),
                })
                .await?;
        }
        let mut dispatchable = !self.services.breaker.is_paused();
        controller
            .source
            .report(WorkerCreditEvent::Dispatchable(dispatchable))
            .await?;
        let mut pending = std::collections::VecDeque::<PendingAgentSession>::new();
        // One probe future spans control traffic and session completions; a
        // receive wake-up must not restart the breaker's probe interval.
        let mut recovery: Option<LocalPhaseFuture<()>> = None;
        let mut heartbeat_deadline = runtime.now_ns().saturating_add(1_000_000_000);
        let runner = Rc::new(AgentSessionRunner::over_phase_runtime(
            runtime.clone(),
            self.services.trajectories.clone(),
            self.services.inputs.envelope.clone(),
        ));
        let result: Result<()> = async {
            loop {
                if self.state.has_failed() {
                    bail!("an agent session failed while consuming controller credits");
                }
                controller.settle_cancelled(&mut pending).await?;
                let paused = self.services.breaker.is_paused();
                let wants_dispatchable = !paused;
                if dispatchable != wants_dispatchable {
                    dispatchable = wants_dispatchable;
                    controller.source.report(WorkerCreditEvent::Dispatchable(dispatchable)).await?;
                }
                if paused && recovery.is_none() {
                    let breaker = self.services.breaker.clone();
                    recovery = Some(Box::pin(async move { breaker.admitted().await; }));
                }
                if !paused {
                    recovery = None;
                    if let Some(session) = pending.pop_front() {
                        self.spawn_entry(runtime, &runner, &session.cancel, None, session.entry, Some(session.credit));
                        tokio::task::yield_now().await;
                    }
                }
                let heartbeat = runtime.clock().sleep(heartbeat_deadline.saturating_sub(runtime.now_ns()).max(0));
                let progress = self.state.progress.notified();
                let command = tokio::select! {
                    biased;
                    () = async {
                        match recovery.as_mut() {
                            Some(probe) => probe.as_mut().await,
                            None => std::future::pending().await,
                        }
                    }, if paused => { recovery = None; continue; }
                    () = heartbeat => {
                        heartbeat_deadline = runtime.now_ns().saturating_add(1_000_000_000);
                        let credits: Vec<_> = controller.owned.borrow().keys().copied().collect();
                        if credits.is_empty() {
                            // Idle tail work and a paused admission breaker
                            // still belong to a live worker group. Repeat the
                            // current dispatchability as the credit-free
                            // liveness proof, exactly as the ordinary credit
                            // workload does; never invent a credit id.
                            controller
                                .source
                                .report(WorkerCreditEvent::Dispatchable(dispatchable))
                                .await?;
                        } else {
                            for credit in credits {
                                controller.source.report(WorkerCreditEvent::Heartbeat(credit)).await?;
                            }
                        }
                        continue;
                    }
                    command = controller.source.recv() => command?,
                    () = progress => continue,
                    () = async {}, if !paused && !pending.is_empty() => continue,
                };
                match command {
                    Some(ControllerWorkCommand::Credit(credit)) => {
                        let profiling = runtime.credit_phase() == aiperf_core::model::exchange::credit::CreditPhase::Profiling;
                        anyhow::ensure!(credit.execution_phase == controller.phase && credit.profiling == profiling,
                            "controller agent credit execution phase/role does not match the active program");
                        anyhow::ensure!(credit.agentic.is_none(),
                            "an agent phase executes whole agent sessions; refusing an agentic replay node credit");
                        anyhow::ensure!(credit.graph_loop.is_none(),
                            "an agent phase executes whole agent sessions; refusing a graph loop lane instance");
                        anyhow::ensure!(credit.turn_index == 0 && credit.is_final_turn,
                            "an agent credit must name one complete session, not a model-call continuation");
                        anyhow::ensure!(!controller.owned.borrow().contains_key(&credit.credit),
                            "duplicate in-flight agent session credit");
                        let entry = self.services.inputs.plan.task_at(credit.conversation_index)?.clone();
                        let cancel = CancelLatch::new();
                        controller.owned.borrow_mut().insert(credit.credit, cancel.clone());
                        pending.push_back(PendingAgentSession { credit: credit.credit, entry, cancel });
                    }
                    Some(ControllerWorkCommand::Cancel { credits }) => controller.cancel(&credits),
                    Some(ControllerWorkCommand::Ping { at }) => {
                        controller.source.report(WorkerCreditEvent::Pong { ping_at: at }).await?;
                    }
                    Some(ControllerWorkCommand::TimePong { .. }) => {
                        // Agent phases run no clock-offset tracker and never send
                        // a `TimePing`, so an echo here has nothing to measure.
                    }
                    Some(ControllerWorkCommand::PhaseComplete { phase }) => {
                        if phase < controller.phase {
                            // Retained ordinary-control FIFOs precede a rejoin's
                            // completed-prefix replay on this shared lane. The
                            // sequential phase runner already crossed older
                            // boundaries; replay must not terminate this phase.
                            tracing::debug!(
                                phase,
                                current = controller.phase,
                                "ignoring an agent phase boundary older than this workload's own phase"
                            );
                            continue;
                        }
                        anyhow::ensure!(phase == controller.phase, "agent credit phase boundary mismatch");
                        break;
                    }
                    Some(ControllerWorkCommand::Shutdown) => {
                        controller.cancel(&[]);
                        break;
                    }
                    Some(ControllerWorkCommand::AdaptiveSustain { .. }) => {
                        bail!("agent phases do not support adaptive-scale credit commands");
                    }
                    Some(ControllerWorkCommand::BeginGraphPhase { .. }
                        | ControllerWorkCommand::FlushGraphWindow { .. }
                        | ControllerWorkCommand::GraphPrefillTarget { .. }
                        | ControllerWorkCommand::FinishGraphLoop { .. }) => {
                        bail!("graph directives cannot admit agent sessions");
                    }
                    None => bail!("controller agent credit lane closed before its phase boundary"),
                }
            }
            Ok(())
        }.await;
        if result.is_err() {
            controller.cancel(&[]);
        }
        // Phase termination never starts a still-queued session. Running
        // sessions drain normally unless cancellation was explicitly requested.
        for session in &pending {
            session.cancel.fire(CancelSource::PhaseEnd);
        }
        let leaving = controller
            .source
            .report(WorkerCreditEvent::Dispatchable(false))
            .await;
        let settled_pending = controller.settle_cancelled(&mut pending).await;
        self.drain().await;
        result?;
        settled_pending?;
        leaving?;
        if let Some(error) = self.state.failure.borrow_mut().take() {
            bail!(error);
        }
        Ok(())
    }

    /// Await every live session's close.
    async fn drain(&self) {
        while self.state.live.get() > 0 {
            self.state.progress.notified().await;
        }
    }
}

/// Classify the whole session's execution, not whether its model solved the task.
fn session_credit_return_kind(stop: AgentStopReason) -> CreditReturnKind {
    match stop {
        AgentStopReason::Submitted
        | AgentStopReason::Limit { .. }
        | AgentStopReason::ContextOverflow
        | AgentStopReason::FormatErrors { .. }
        | AgentStopReason::ProviderFailed {
            class: aiperf_core::model::agent::stop::ProviderFailureClass::Refused,
        } => CreditReturnKind::Normal,
        AgentStopReason::ProviderFailed { .. }
        | AgentStopReason::SandboxLost
        | AgentStopReason::HarnessFault { .. } => CreditReturnKind::Failed,
        AgentStopReason::Cancelled { .. } => CreditReturnKind::Cancelled,
    }
}

/// Whether a session's terminal stop is an infrastructure failure for the
/// admission breaker: the sandbox was lost, or the provider failed with a
/// retryable class (`unavailable`, `rate_limit_exhausted`, `malformed`: the
/// eval suite scheduler's transient-provider rule). An `auth` or
/// `model_not_found` failure is a configuration fault that probes cannot
/// clear, so it does not trip the breaker.
fn is_infrastructure_stop(stop: AgentStopReason) -> bool {
    match stop {
        AgentStopReason::SandboxLost => true,
        AgentStopReason::ProviderFailed { class } => class.is_retryable(),
        _ => false,
    }
}

/// One session task's inputs.
struct SessionTask {
    services: Rc<AgentWorkerServices>,
    entry_task_id: String,
    instruction: String,
    /// The session's worker-local spawn ordinal; joins the model-retry jitter
    /// seed so concurrent sessions of one task draw independent schedules.
    session_ordinal: u64,
    state: Rc<AgentWorkloadState>,
    runner: Rc<AgentSessionRunner>,
    environments: Option<Rc<AgentEnvironmentSidecar>>,
    clock: Rc<dyn Clock>,
    cancel: SessionCancel,
}

/// Run one admitted session: start its live budget, open its environment,
/// run the session, close the environment.
async fn run_session(task: SessionTask) -> CreditReturnKind {
    let SessionTask {
        services,
        entry_task_id,
        instruction,
        session_ordinal,
        state,
        runner,
        environments,
        clock,
        cancel,
    } = task;
    let plan = &services.inputs.plan;
    let spec = match plan.resolve_spec(&instruction, services.worker, session_ordinal) {
        Ok(spec) => spec,
        Err(error) => {
            state.fail(format!("resolving the agent session spec: {error:#}"));
            return CreditReturnKind::Failed;
        }
    };
    // The session's wall budget starts at admission, before its environment
    // opens, so provisioning consumes it.
    let deadline = spec
        .limits
        .wall_time_ns
        .map(|wall| ClockDeadline::start(clock.clone(), wall.get()));
    let (environment, tools): (
        Option<AgentEnvironmentGuard>,
        Option<Rc<dyn ToolDispatcher>>,
    ) = match environments.as_ref() {
        None => (
            None,
            Some(Rc::new(
                aiperf_workloads::agent::presets::EchoToolDispatcher::new(Bytes::from_static(
                    ECHO_TOOL_OUTPUT,
                )),
            )),
        ),
        Some(environments) => match environments.open(deadline.as_ref()).await {
            Ok(guard) => {
                services.environment_failures.set(0);
                let tools = guard.environment().tool_dispatcher();
                (Some(guard), tools)
            }
            Err(error) => {
                let failures = services.environment_failures.get().saturating_add(1);
                services.environment_failures.set(failures);
                tracing::warn!(%error, failures, "an agent session's sandbox failed to open");
                services.record_infrastructure_failure(&"sandbox open");
                if failures >= services.max_environment_failures() {
                    state.fail(format!(
                        "{failures} consecutive agent sandboxes failed to open; last: {error}"
                    ));
                }
                return CreditReturnKind::Failed;
            }
        },
    };
    // Keep the admitted start through provisioning; the guard narrows the original
    // allowance, never a remaining duration restarted after environment setup.
    let allowance = deadline.map(|deadline| {
        aiperf_workloads::agent::allowance::SessionAllowance::under(ClockDeadline::from_started(
            deadline.clock().clone(),
            deadline.started_ns(),
            deadline.timeout_ns().saturating_sub(WALL_STOP_GUARD_NS),
        ))
    });
    let agent_task = AgentTask {
        task_id: entry_task_id,
        instruction,
        endpoint: services.inputs.endpoint.clone(),
    };
    let result = runner
        .run(
            AgentSessionRequest {
                trajectory_metadata: None,
                spec,
                task: &agent_task,
                tools,
                cancel,
                allowance,
            },
            &services.inputs.artifact_dir,
        )
        .await;
    let kind = match result {
        AgentRunResult::Stopped(outcome) => {
            match outcome.stop {
                AgentStopReason::HarnessFault { code } => {
                    state.fail(format!("an agent session hit a harness fault: {code:?}"));
                }
                AgentStopReason::Cancelled { .. } => {
                    state.cancelled.set(state.cancelled.get().saturating_add(1));
                }
                stop => {
                    if is_infrastructure_stop(stop) {
                        services.record_infrastructure_failure(&stop);
                    }
                    state.completed.set(state.completed.get().saturating_add(1));
                }
            }
            session_credit_return_kind(outcome.stop)
        }
        AgentRunResult::NotStarted { refusal } => {
            // Transient admission: the slot releases below and the loop
            // re-checks `can_issue(false)`.
            tracing::debug!(?refusal, "an agent session's turn zero was refused");
            state
                .not_started
                .set(state.not_started.get().saturating_add(1));
            CreditReturnKind::Failed
        }
    };
    if let Some(environment) = environment
        && let Err(error) = environment.close().await
    {
        tracing::warn!(%error, "an agent session's sandbox close failed; left to the label sweep");
    }
    kind
}

#[async_trait(?Send)]
impl Workload for AgentWorkload {
    fn name(&self) -> &'static str {
        "agent"
    }

    async fn execute(&self, runtime: Rc<ScheduledRuntime>) -> Result<()> {
        if self.controller.is_some() {
            return self.consume_controller(&runtime).await;
        }
        let phase_stop = CancelLatch::new();
        // Dropping the execute future (the phase's stop won its select) fires
        // the soft stop on every live session.
        let _phase_stop = CancelOnDrop::new(phase_stop.clone(), CancelSource::PhaseEnd);
        let work = async {
            self.admit(&runtime, &phase_stop).await;
            if self.state.has_failed() {
                // A failed workload stops its live sessions softly; their
                // in-flight model calls still settle.
                phase_stop.fire(CancelSource::PhaseEnd);
            }
            self.drain().await;
        };
        // The watcher arms no clock timer: it waits on the runtime's stop
        // notification only (armed before the check), so it is never a
        // virtual-clock jump target.
        let watcher = async {
            loop {
                let notified = runtime.stop_notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if !runtime.can_issue(false) {
                    phase_stop.fire(CancelSource::PhaseEnd);
                    return;
                }
                notified.await;
            }
        };
        tokio::pin!(work);
        tokio::select! {
            biased;
            () = &mut work => {}
            () = watcher => work.await,
        }
        if let Some(error) = self.state.failure.borrow_mut().take() {
            bail!(error);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests;
