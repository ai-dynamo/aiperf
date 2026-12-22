// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Ordered warmup → profiling orchestration with optional seamless overlap.
//!
//! A fresh [`PhaseRunner`]
//! owns each phase's counters and lifecycle. The shared [`PhaseRunnerFactory`]
//! owns long-lived execution state such as the conversation source, slot pools,
//! cancellation policy, and endpoint selector, so debt-draining capacity and
//! deterministic sampler state survive phase boundaries without IPC.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::error::Error;
use std::fmt::{Display, Formatter};
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::cancellation::RunCancellation;
use tokio::sync::Notify;

use super::{
    ClockPhaseRunner, LocalPhaseFuture, PhaseConfig, PhaseExecutionError, PhaseExecutionFactory,
    PhaseKind, PhaseObserver, PhaseRunError, PhaseRunner, PhaseStats,
};
use crate::timing::SharedRunState;

/// Factory seam creating one fresh runner per phase.
pub trait PhaseRunnerFactory {
    /// Build a runner with isolated lifecycle/progress state.
    fn create(&self, config: PhaseConfig) -> Result<Rc<dyn PhaseRunner>, PhaseRunError>;

    /// Clock for whole-program stall judging; shard factories defer to their aggregate owner.
    fn progress_stall_clock(&self) -> Option<Rc<dyn Clock>> {
        None
    }

    /// Cancel backend work shared across all active phase runners.
    fn cancel_all(&self) -> LocalPhaseFuture<Result<(), PhaseRunError>> {
        Box::pin(async { Ok(()) })
    }
}

/// Default runner factory over one shared execution factory and clock.
pub struct ClockPhaseRunnerFactory {
    clock: Rc<dyn Clock>,
    observer: Rc<dyn PhaseObserver>,
    execution_factory: Rc<dyn PhaseExecutionFactory>,
    /// Externally owned per-phase [`crate::timing::SharedRunState`] mirrors, keyed by
    /// [`PhaseConfig::id`]. A backend built before its runner exists (the graph
    /// thread-per-core placement) registers its mirror here so both sides hold
    /// the same `Arc`; a phase with no entry gets a runner-owned mirror.
    run_state_mirrors: HashMap<String, SharedRunState>,
    is_shard_diagnostics: bool,
    is_progress_stall_enabled: bool,
}

impl ClockPhaseRunnerFactory {
    /// Create a factory whose execution state is shared across every phase.
    pub fn new(
        clock: Rc<dyn Clock>,
        observer: Rc<dyn PhaseObserver>,
        execution_factory: Rc<dyn PhaseExecutionFactory>,
    ) -> Self {
        Self {
            clock,
            observer,
            execution_factory,
            run_state_mirrors: HashMap::new(),
            is_shard_diagnostics: false,
            is_progress_stall_enabled: true,
        }
    }

    /// Make each runner defer no-completion warnings to its aggregate coordinator.
    ///
    /// Observer delivery is unchanged; aggregate ownership also prevents a
    /// shard-local progress-stall decision.
    pub fn with_shard_diagnostics(mut self) -> Self {
        self.is_shard_diagnostics = true;
        self
    }

    /// Delegate progress-stall policy to an external aggregate owner, without
    /// changing lifecycle diagnostics (used by distributed worker groups).
    pub fn without_progress_stall(mut self) -> Self {
        self.is_progress_stall_enabled = false;
        self
    }

    /// Register the per-phase run-state mirrors an off-thread backend already
    /// holds, keyed by phase config id.
    pub fn with_run_state_mirrors(mut self, mirrors: HashMap<String, SharedRunState>) -> Self {
        self.run_state_mirrors = mirrors;
        self
    }
}

impl PhaseRunnerFactory for ClockPhaseRunnerFactory {
    fn create(&self, config: PhaseConfig) -> Result<Rc<dyn PhaseRunner>, PhaseRunError> {
        let mirror = self
            .run_state_mirrors
            .get(&config.id)
            .cloned()
            .unwrap_or_else(|| {
                // A run with no off-thread backend registers no mirrors at all,
                // which is the normal case. But once some phase registered one,
                // a miss is a keying bug: the runner and the backend would hold
                // different `Arc`s, and the backend's never-written default
                // (`started_at_ns: 0`) reads under a real clock as an elapsed
                // time of the whole process uptime, silently refusing every DAG
                // child. Make that observable instead of silent.
                if !self.run_state_mirrors.is_empty() {
                    tracing::warn!(
                        phase_id = %config.id,
                        "no registered run-state mirror for phase; using a fresh default \
                         mirror that the backend cannot observe"
                    );
                }
                crate::timing::RunState::default().into_shared()
            });
        let mut runner = ClockPhaseRunner::new_with_run_state_mirror(
            config,
            self.clock.clone(),
            self.observer.clone(),
            self.execution_factory.clone(),
            mirror,
        )?;
        if self.is_shard_diagnostics {
            runner = runner.with_shard_diagnostics();
        }
        if !self.is_progress_stall_enabled {
            runner.delegate_progress_stall();
        }
        Ok(Rc::new(runner))
    }

    fn progress_stall_clock(&self) -> Option<Rc<dyn Clock>> {
        (self.is_progress_stall_enabled && !self.is_shard_diagnostics && !self.clock.is_virtual())
            .then(|| self.clock.clone())
    }

    fn cancel_all(&self) -> LocalPhaseFuture<Result<(), PhaseRunError>> {
        let factory = self.execution_factory.clone();
        Box::pin(async move { factory.cancel_all().await.map_err(PhaseRunError::Execution) })
    }
}

/// Object-safe multi-phase orchestration seam.
pub trait PhaseOrchestrator {
    /// Run every configured phase and return final snapshots in config order.
    fn run_all(&self) -> LocalPhaseFuture<Result<Vec<PhaseStats>, PhaseOrchestratorError>>;

    /// Cancel shared in-flight work, then signal every active runner.
    fn cancel(&self) -> LocalPhaseFuture<Result<(), PhaseOrchestratorError>>;

    /// Number of runners that are issuing or waiting for returns.
    fn active_phase_count(&self) -> usize;
}

struct AbortStallTask(tokio::task::JoinHandle<()>);

impl Drop for AbortStallTask {
    fn drop(&mut self) {
        self.0.abort();
    }
}

struct OrchestratorInner {
    configs: Vec<PhaseConfig>,
    runner_factory: Rc<dyn PhaseRunnerFactory>,
    observer: Rc<dyn PhaseObserver>,
    active: RefCell<Vec<Rc<dyn PhaseRunner>>>,
    observed: RefCell<Vec<Rc<dyn PhaseRunner>>>,
    seamless_failures: SeamlessFailureSignal,
    run_started: Cell<bool>,
    is_shard_diagnostics: Cell<bool>,
    cancelled: Cell<bool>,
    /// Whole-run abort reason, set when a phase's [`PhaseRunner::abort_reason`]
    /// reports a run-abort condition (e.g. `--failed-request-threshold`
    /// exceeded), distinguishing it from an ordinary SIGINT/SIGTERM
    /// cancellation.
    abort_reason: RefCell<Option<super::RunAbort>>,
}

#[derive(Clone)]
struct SeamlessFailure {
    phase_id: String,
    source: PhaseRunError,
}

#[derive(Default)]
struct SeamlessFailureSignal {
    first: RefCell<Option<SeamlessFailure>>,
    notify: Notify,
}

impl SeamlessFailureSignal {
    fn record(&self, failure: SeamlessFailure) {
        let mut first = self.first.borrow_mut();
        if first.is_none() {
            *first = Some(failure);
            self.notify.notify_waiters();
        }
    }

    fn first(&self) -> Option<SeamlessFailure> {
        self.first.borrow().clone()
    }

    async fn wait(&self) -> SeamlessFailure {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            if let Some(failure) = self.first() {
                return failure;
            }
            notified.await;
        }
    }
}

/// Default ordered phase orchestrator.
#[derive(Clone)]
pub struct ClockPhaseOrchestrator {
    inner: Rc<OrchestratorInner>,
    phase_acknowledged: Option<tokio::sync::watch::Receiver<Option<u32>>>,
}

impl ClockPhaseOrchestrator {
    /// Validate phase order and construct an idle orchestrator.
    pub fn new(
        configs: Vec<PhaseConfig>,
        runner_factory: Rc<dyn PhaseRunnerFactory>,
        observer: Rc<dyn PhaseObserver>,
    ) -> Result<Self, PhaseOrchestratorError> {
        validate_phase_order(&configs)?;
        Ok(Self {
            inner: Rc::new(OrchestratorInner {
                configs,
                runner_factory,
                observer,
                active: RefCell::new(Vec::new()),
                observed: RefCell::new(Vec::new()),
                seamless_failures: SeamlessFailureSignal::default(),
                run_started: Cell::new(false),
                is_shard_diagnostics: Cell::new(false),
                cancelled: Cell::new(false),
                abort_reason: RefCell::new(None),
            }),
            phase_acknowledged: None,
        })
    }

    /// Hold each successor phase until the credit issuer acknowledges its
    /// predecessor's boundary and warmup barrier. Non-agentic callers omit it.
    pub fn with_phase_acknowledged(
        mut self,
        phase_acknowledged: tokio::sync::watch::Receiver<Option<u32>>,
    ) -> Self {
        self.phase_acknowledged = Some(phase_acknowledged);
        self
    }

    /// Report shard initialization and cancellation bookkeeping at DEBUG.
    ///
    /// Select before running; this does not alter errors or observer callbacks.
    /// Pair with [`ClockPhaseRunnerFactory::with_shard_diagnostics`] and an
    /// aggregate coordinator that owns user-visible lifecycle messages.
    pub fn with_shard_diagnostics(self) -> Self {
        self.inner.is_shard_diagnostics.set(true);
        self
    }

    /// Emit the single aggregate initialization message before phases start.
    ///
    /// Sharded coordinators use their unsliced phase program here, while shard
    /// orchestrators emit their own initialization detail only at DEBUG.
    pub fn log_initialized_phases(configs: &[PhaseConfig]) {
        aiperf_core::oracle_log!(
            aiperf_core::model::report::oracle_log::phase::PhasesInitialized {
                phase_names: configs.iter().map(|config| config.id.as_str()).collect(),
            }
        );
    }

    /// Whole-run abort reason recorded when a phase detected a run-abort
    /// condition (e.g. `--failed-request-threshold` exceeded). `None` after
    /// an ordinary completion or an external SIGINT/SIGTERM cancellation.
    pub fn abort_reason(&self) -> Option<super::RunAbort> {
        self.inner.abort_reason.borrow().clone()
    }

    async fn run_all_entry(self) -> Result<Vec<PhaseStats>, PhaseOrchestratorError> {
        if self.inner.run_started.replace(true) {
            return Err(PhaseOrchestratorError::AlreadyRun);
        }

        if self.inner.is_shard_diagnostics.get() {
            let phase_names: Vec<&str> = self.inner.configs.iter().map(|c| c.id.as_str()).collect();
            tracing::debug!(
                "Initialized {} phase(s): {:?}",
                self.inner.configs.len(),
                phase_names,
            );
        } else {
            Self::log_initialized_phases(&self.inner.configs);
        }

        let _stall_task = self.start_stall_loop()?;
        let mut cleanup_tasks = tokio::task::JoinSet::new();
        let result = self.run_ordered(&mut cleanup_tasks).await;
        // A completion notification does not release a task's runner clone.
        // Drain the seamless waiters on both success and failure before callers
        // tear down the execution factories and placements those runners own.
        while cleanup_tasks.join_next().await.is_some() {}
        result
    }

    async fn run_ordered(
        &self,
        cleanup_tasks: &mut tokio::task::JoinSet<()>,
    ) -> Result<Vec<PhaseStats>, PhaseOrchestratorError> {
        let mut ordered_runners = Vec::with_capacity(self.inner.configs.len());
        for (index, config) in self.inner.configs.iter().cloned().enumerate() {
            self.fail_if_seamless_predecessor_failed().await?;
            if self.inner.cancelled.get() || self.inner.abort_reason.borrow().is_some() {
                break;
            }
            self.prune_completed();
            self.await_predecessor_acknowledged(index, &config.id)
                .await?;
            if self.inner.cancelled.get() || self.inner.abort_reason.borrow().is_some() {
                break;
            }
            let phase_id = config.id.clone();
            let is_final = index + 1 == self.inner.configs.len();
            let seamless_non_final =
                config.seamless && !is_final && config.kind != PhaseKind::Warmup;
            let runner = match self.inner.runner_factory.create(config) {
                Ok(runner) => runner,
                Err(source) => {
                    let _ = self.cancel_active().await;
                    return Err(PhaseOrchestratorError::Runner { phase_id, source });
                }
            };
            if self.inner.runner_factory.progress_stall_clock().is_some() {
                runner.delegate_progress_stall();
            }
            let inner = Rc::downgrade(&self.inner);
            runner.set_abort_handler(Rc::new(move |abort| {
                if let Some(inner) = inner.upgrade() {
                    if inner.abort_reason.borrow().is_none() {
                        *inner.abort_reason.borrow_mut() = Some(abort);
                    }
                    inner.cancelled.set(true);
                    let active = inner.active.borrow().clone();
                    for runner in active {
                        runner.cancel();
                    }
                }
            }));
            self.inner.observed.borrow_mut().push(runner.clone());
            self.inner.active.borrow_mut().push(runner.clone());
            ordered_runners.push(runner.clone());

            self.await_runner_operation(&phase_id, runner.run(is_final))
                .await?;

            if seamless_non_final {
                self.spawn_active_cleanup(runner.clone(), cleanup_tasks);
            } else {
                self.await_runner_operation(&phase_id, runner.wait_complete())
                    .await?;
                self.remove_active(&runner);
            }
            // Distinct from an ordinary SIGINT/SIGTERM cancellation:
            // `--failed-request-threshold` must abort the whole run, not
            // merely stop the phase that detected it, so later phases never
            // start. A seamless predecessor still draining in the background
            // publishes its reason from `spawn_active_cleanup`, so consult the
            // run-scoped reason rather than only this phase's runner.
            self.record_abort_reason(runner.abort_reason());
            if self.inner.abort_reason.borrow().is_some() {
                let _ = self.cancel_active().await;
                break;
            }
            if self.inner.cancelled.get() {
                break;
            }
        }

        let mut final_stats = Vec::with_capacity(ordered_runners.len());
        for runner in &ordered_runners {
            let phase_id = runner.config().id;
            final_stats.push(
                self.await_runner_operation(&phase_id, runner.wait_complete())
                    .await?,
            );
            self.remove_active(runner);
        }
        // A seamless non-final phase returns from `run()` before its drain
        // window closes, so its abort gate can trip after the loop above
        // already inspected it. Every runner has now completed, so this is the
        // last point at which a late abort can still be surfaced.
        for runner in &ordered_runners {
            self.record_abort_reason(runner.abort_reason());
        }
        // A whole-run cancellation is authoritative even when a runner completed
        // through its shared backend's sending-complete event before observing its
        // local cancellation latch. Preserve it in every returned phase snapshot so
        // report construction cannot mistake an interrupted run for success.
        if self.inner.cancelled.get() {
            if self.inner.is_shard_diagnostics.get() {
                tracing::debug!("marking completed phases as cancelled");
            } else {
                tracing::info!("marking completed phases as cancelled");
            }
            for stats in &mut final_stats {
                stats.was_cancelled = true;
            }
        }
        self.inner.observer.on_phases_complete(final_stats.clone());
        Ok(final_stats)
    }

    /// Wait for the issuer's acknowledgement before constructing the successor
    /// runner and starting its deadline. A closed channel is an explicit error.
    async fn await_predecessor_acknowledged(
        &self,
        index: usize,
        phase_id: &str,
    ) -> Result<(), PhaseOrchestratorError> {
        let Some(mut acknowledged) = self.phase_acknowledged.clone() else {
            return Ok(());
        };
        let Some(predecessor) = index.checked_sub(1) else {
            return Ok(());
        };
        let predecessor =
            u32::try_from(predecessor).map_err(|error| PhaseOrchestratorError::Runner {
                phase_id: phase_id.to_owned(),
                source: PhaseRunError::Execution(PhaseExecutionError::new(format!(
                    "invalid predecessor phase index {predecessor}: {error}"
                ))),
            })?;
        while *acknowledged.borrow() != Some(predecessor) {
            acknowledged
                .changed()
                .await
                .map_err(|error| PhaseOrchestratorError::Runner {
                    phase_id: phase_id.to_owned(),
                    source: PhaseRunError::Execution(PhaseExecutionError::new(format!(
                        "issuer acknowledgement channel closed before phase {predecessor} was acknowledged: {error}"
                    ))),
                })?;
        }
        Ok(())
    }

    /// Record the first whole-run abort reason observed; later reasons are
    /// ignored so the phase that tripped the gate stays attributable.
    fn record_abort_reason(&self, reason: Option<super::RunAbort>) {
        let Some(reason) = reason else {
            return;
        };
        let mut recorded = self.inner.abort_reason.borrow_mut();
        if recorded.is_none() {
            *recorded = Some(reason);
        }
    }

    fn start_stall_loop(&self) -> Result<Option<AbortStallTask>, PhaseOrchestratorError> {
        let Some(clock) = self.inner.runner_factory.progress_stall_clock() else {
            return Ok(None);
        };
        let config =
            super::progress_stall_config().map_err(|error| PhaseOrchestratorError::Runner {
                phase_id: "profiling".to_owned(),
                source: PhaseRunError::InvalidConfig(
                    super::PhaseConfigError::InvalidProgressStallEnv(error),
                ),
            })?;
        if config.timeout_ns == 0 {
            return Ok(None);
        }
        let inner = Rc::downgrade(&self.inner);
        let task = tokio::task::spawn_local(async move {
            let mut watchdog = super::ProgressStallWatchdog::new(config);
            loop {
                clock.clone().sleep(config.check_interval_ns).await;
                let Some(inner) = inner.upgrade() else {
                    return;
                };
                if inner.cancelled.get() || inner.abort_reason.borrow().is_some() {
                    return;
                }
                let runners = inner.observed.borrow().clone();
                let snapshots = runners
                    .iter()
                    .filter_map(|runner| runner.progress_snapshot())
                    .collect::<Vec<_>>();
                // The streamed-activity signal is process-wide, so one local
                // source describes this whole process.
                let stream_progress = [super::StreamProgressSample {
                    source_id: 0,
                    chunks_received: aiperf_core::model::exchange::measure::STREAM_PROGRESS
                        .received(),
                }];
                if let Some(abort) = watchdog.check(clock.now_ns(), &snapshots, &stream_progress) {
                    if let Some(runner) = runners
                        .iter()
                        .find(|runner| runner.config().kind == PhaseKind::Profiling)
                    {
                        runner.abort_run(abort);
                    }
                    return;
                }
            }
        });
        Ok(Some(AbortStallTask(task)))
    }

    fn spawn_active_cleanup(
        &self,
        runner: Rc<dyn PhaseRunner>,
        cleanup_tasks: &mut tokio::task::JoinSet<()>,
    ) {
        let inner = Rc::downgrade(&self.inner);
        let runner_for_wait = runner.clone();
        let phase_id = runner.config().id;
        cleanup_tasks.spawn_local(async move {
            let result = runner_for_wait.wait_complete().await;
            if let Some(inner) = inner.upgrade() {
                // The drain this task awaits is exactly the window in which a
                // seamless phase's `--failed-request-threshold` gate can trip,
                // and no one else re-reads this runner before the run ends.
                if let Some(reason) = runner_for_wait.abort_reason() {
                    let mut recorded = inner.abort_reason.borrow_mut();
                    if recorded.is_none() {
                        *recorded = Some(reason);
                    }
                }
                if let Err(source) = result {
                    inner
                        .seamless_failures
                        .record(SeamlessFailure { phase_id, source });
                }
                inner
                    .active
                    .borrow_mut()
                    .retain(|active| !Rc::ptr_eq(active, &runner));
            }
        });
    }

    async fn await_runner_operation(
        &self,
        phase_id: &str,
        operation: LocalPhaseFuture<Result<PhaseStats, PhaseRunError>>,
    ) -> Result<PhaseStats, PhaseOrchestratorError> {
        if let Some(failure) = self.inner.seamless_failures.first() {
            let _ = self.cancel_active().await;
            return Err(background_failure(failure));
        }
        let background = self.inner.seamless_failures.wait();
        tokio::pin!(background);
        tokio::pin!(operation);
        tokio::select! {
            biased;
            failure = &mut background => {
                let _ = self.cancel_active().await;
                let _ = operation.await;
                Err(background_failure(failure))
            }
            result = &mut operation => match result {
                Ok(stats) => Ok(stats),
                Err(source) => {
                    let _ = self.cancel_active().await;
                    Err(PhaseOrchestratorError::Runner {
                        phase_id: phase_id.to_string(),
                        source,
                    })
                }
            }
        }
    }

    async fn fail_if_seamless_predecessor_failed(&self) -> Result<(), PhaseOrchestratorError> {
        let Some(failure) = self.inner.seamless_failures.first() else {
            return Ok(());
        };
        let _ = self.cancel_active().await;
        Err(background_failure(failure))
    }

    fn remove_active(&self, runner: &Rc<dyn PhaseRunner>) {
        self.inner
            .active
            .borrow_mut()
            .retain(|active| !Rc::ptr_eq(active, runner));
    }

    fn prune_completed(&self) {
        self.inner
            .active
            .borrow_mut()
            .retain(|runner| !runner.is_complete());
    }

    fn force_active(&self) {
        self.inner.cancelled.set(true);
        for runner in self.inner.active.borrow().iter() {
            if !runner.is_complete() {
                runner.force_cancel();
            }
        }
    }

    async fn cancel_active(&self) -> Result<(), PhaseOrchestratorError> {
        self.inner.cancelled.set(true);
        // Flip each active runner's lifecycle to cancelled BEFORE cancelling the
        // shared backend. Cancelling shared issuance first can let a runner
        // observe "sending complete" and finish through the normal completion
        // path, dropping the `was_cancelled` flag even though the run was
        // interrupted; signalling the runner first guarantees the Cancelled
        // completion path and a `was_cancelled = true` snapshot.
        let active = self.inner.active.borrow().clone();
        for runner in &active {
            if !runner.is_complete() {
                runner.cancel();
            }
        }
        let shared_result = self.inner.runner_factory.cancel_all().await;
        shared_result.map_err(PhaseOrchestratorError::Cancel)
    }
}

fn background_failure(failure: SeamlessFailure) -> PhaseOrchestratorError {
    PhaseOrchestratorError::Runner {
        phase_id: failure.phase_id,
        source: failure.source,
    }
}

impl PhaseOrchestrator for ClockPhaseOrchestrator {
    fn run_all(&self) -> LocalPhaseFuture<Result<Vec<PhaseStats>, PhaseOrchestratorError>> {
        let orchestrator = self.clone();
        Box::pin(async move { orchestrator.run_all_entry().await })
    }

    fn cancel(&self) -> LocalPhaseFuture<Result<(), PhaseOrchestratorError>> {
        let orchestrator = self.clone();
        Box::pin(async move { orchestrator.cancel_active().await })
    }

    fn active_phase_count(&self) -> usize {
        self.prune_completed();
        self.inner.active.borrow().len()
    }
}

fn validate_phase_order(configs: &[PhaseConfig]) -> Result<(), PhaseOrchestratorError> {
    if configs.is_empty() {
        return Err(PhaseOrchestratorError::NoPhases);
    }
    let mut profiling_seen = false;
    let mut ids = std::collections::BTreeSet::new();
    for config in configs {
        config
            .validate()
            .map_err(|source| PhaseOrchestratorError::InvalidConfig {
                phase_id: config.id.clone(),
                source,
            })?;
        if !ids.insert(config.id.clone()) {
            return Err(PhaseOrchestratorError::DuplicatePhaseId(config.id.clone()));
        }
        match config.kind {
            PhaseKind::Profiling => profiling_seen = true,
            PhaseKind::Warmup => {}
        }
    }
    if !profiling_seen {
        return Err(PhaseOrchestratorError::ProfilingPhaseRequired);
    }
    Ok(())
}

/// Multi-phase configuration or execution failure.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PhaseOrchestratorError {
    /// No phases were configured.
    NoPhases,
    /// A benchmark cannot consist exclusively of warmup traffic.
    ProfilingPhaseRequired,
    /// One phase failed local validation.
    InvalidConfig {
        /// Stable phase identifier.
        phase_id: String,
        /// Validation failure.
        source: super::PhaseConfigError,
    },
    /// Two phases used the same stable identifier.
    DuplicatePhaseId(String),
    /// The same orchestrator was started more than once.
    AlreadyRun,
    /// One phase runner failed.
    Runner {
        /// Stable phase identifier.
        phase_id: String,
        /// Runner failure.
        source: PhaseRunError,
    },
    /// Shared cancellation failed.
    Cancel(PhaseRunError),
}

impl Display for PhaseOrchestratorError {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoPhases => write!(f, "at least one phase must be configured"),
            Self::ProfilingPhaseRequired => {
                write!(f, "at least one profiling phase must be configured")
            }
            Self::InvalidConfig { phase_id, source } => {
                write!(f, "invalid configuration for phase {phase_id:?}: {source}")
            }
            Self::DuplicatePhaseId(id) => write!(f, "duplicate phase id {id:?}"),
            Self::AlreadyRun => write!(f, "phase orchestrator was already run"),
            Self::Runner { phase_id, source } => {
                write!(f, "phase {phase_id:?} failed: {source}")
            }
            Self::Cancel(source) => write!(f, "shared phase cancellation failed: {source}"),
        }
    }
}

/// Drive an orchestrator to completion under the standard signal-cancellation
/// discipline, armed only under a wall clock.
///
/// Scheduled and graph phase entries share this path so both install the
/// SIGINT/SIGTERM graceful-drain listener. On the first delivered signal the
/// active phase drains through the cancellation latch and yields
/// `PhaseStats { was_cancelled: true }`; the listener is aborted and joined
/// before the run returns.
pub async fn drive_phases(
    orchestrator: ClockPhaseOrchestrator,
    clock_is_virtual: bool,
) -> Result<Vec<PhaseStats>, PhaseOrchestratorError> {
    drive_phases_with_cancellation(orchestrator, clock_is_virtual, None).await
}

/// Drive phases while also observing a run-scoped cooperative cancellation source.
///
/// The source is consumed even for a virtual clock, where operating-system signal
/// listeners stay disabled to preserve deterministic clock behavior.
pub async fn drive_phases_with_cancellation(
    orchestrator: ClockPhaseOrchestrator,
    clock_is_virtual: bool,
    cancellation: Option<RunCancellation>,
) -> Result<Vec<PhaseStats>, PhaseOrchestratorError> {
    let signal_guard = spawn_cancel_listener(
        orchestrator.clone(),
        !clock_is_virtual && cancellation.is_none(),
        cancellation,
    );
    let result = orchestrator.run_all().await;
    // Abort queues local teardown; joining proves the listener has released
    // its orchestrator clone on both success and failure.
    signal_guard.shutdown().await;
    result
}

/// Spawn a `LocalSet` task that cancels the orchestrator on the first
/// SIGINT/SIGTERM or external cancellation, returning a guard that aborts the listener on drop.
///
/// Only `tokio::signal` (async, driven by the runtime's signal driver) is used
/// so the listener obeys the thread-per-core `!Send` model — no raw OS handler
/// runs outside the executor. On the first delivered signal the active phase is
/// cancelled once. With an external source the listener then waits for its
/// force request to skip drain while preserving phase finalization; the
/// standalone Tokio-signal listener returns after the first cancellation.
#[cfg(unix)]
fn spawn_cancel_listener(
    orchestrator: ClockPhaseOrchestrator,
    enabled: bool,
    cancellation: Option<RunCancellation>,
) -> SignalCancelGuard {
    if !enabled && cancellation.is_none() {
        // OS signals are disabled for virtual clocks and there is no externally
        // owned cancellation source: preserve deterministic offline behavior.
        return SignalCancelGuard { handle: None };
    }
    let handle = tokio::task::spawn_local(async move {
        let force_source = cancellation.clone();
        let external_cancellation = async move {
            if let Some(cancellation) = cancellation {
                cancellation.cancelled().await;
            } else {
                std::future::pending::<()>().await;
            }
        };
        tokio::pin!(external_cancellation);
        if enabled {
            use tokio::signal::unix::{SignalKind, signal};
            let mut sigint = signal(SignalKind::interrupt()).ok();
            let mut sigterm = signal(SignalKind::terminate()).ok();
            match (sigint.as_mut(), sigterm.as_mut()) {
                (Some(interrupt), Some(terminate)) => {
                    tokio::select! {
                        _ = interrupt.recv() => {}
                        _ = terminate.recv() => {}
                        _ = &mut external_cancellation => {}
                    }
                }
                (Some(interrupt), None) => {
                    tokio::select! {
                        _ = interrupt.recv() => {}
                        _ = &mut external_cancellation => {}
                    }
                }
                (None, Some(terminate)) => {
                    tokio::select! {
                        _ = terminate.recv() => {}
                        _ = &mut external_cancellation => {}
                    }
                }
                (None, None) => external_cancellation.await,
            }
        } else {
            external_cancellation.await;
        }
        tracing::debug!("cancellation requested; cancelling active phases");
        let _ = orchestrator.cancel().await;
        if let Some(source) = force_source {
            source.forced().await;
            orchestrator.force_active();
        }
    });
    SignalCancelGuard {
        handle: Some(handle),
    }
}

/// Windows equivalent: cancel on the first Ctrl+C or Ctrl+Break. tokio's
/// `ctrl_c`/`ctrl_break` sources are async and runtime-driven, so the listener
/// stays on the thread-per-core `!Send` model exactly like the unix path.
#[cfg(windows)]
fn spawn_cancel_listener(
    orchestrator: ClockPhaseOrchestrator,
    enabled: bool,
    cancellation: Option<RunCancellation>,
) -> SignalCancelGuard {
    if !enabled && cancellation.is_none() {
        return SignalCancelGuard { handle: None };
    }
    let handle = tokio::task::spawn_local(async move {
        let force_source = cancellation.clone();
        let external_cancellation = async move {
            if let Some(cancellation) = cancellation {
                cancellation.cancelled().await;
            } else {
                std::future::pending::<()>().await;
            }
        };
        tokio::pin!(external_cancellation);
        if enabled {
            use tokio::signal::windows::{ctrl_break, ctrl_c};
            let mut interrupt = ctrl_c().ok();
            let mut brk = ctrl_break().ok();
            match (interrupt.as_mut(), brk.as_mut()) {
                (Some(interrupt), Some(brk)) => {
                    tokio::select! {
                        _ = interrupt.recv() => {}
                        _ = brk.recv() => {}
                        _ = &mut external_cancellation => {}
                    }
                }
                (Some(interrupt), None) => {
                    tokio::select! {
                        _ = interrupt.recv() => {}
                        _ = &mut external_cancellation => {}
                    }
                }
                (None, Some(brk)) => {
                    tokio::select! {
                        _ = brk.recv() => {}
                        _ = &mut external_cancellation => {}
                    }
                }
                (None, None) => external_cancellation.await,
            }
        } else {
            external_cancellation.await;
        }
        let _ = orchestrator.cancel().await;
        if let Some(source) = force_source {
            source.forced().await;
            orchestrator.force_active();
        }
    });
    SignalCancelGuard {
        handle: Some(handle),
    }
}

/// Aborts the background signal listener when the phase run returns. `handle` is
/// `None` when the listener was skipped to preserve deterministic virtual-clock
/// execution.
#[cfg(any(unix, windows))]
struct SignalCancelGuard {
    handle: Option<tokio::task::JoinHandle<()>>,
}

#[cfg(any(unix, windows))]
impl SignalCancelGuard {
    async fn shutdown(mut self) {
        if let Some(handle) = self.handle.as_mut() {
            handle.abort();
            let _ = handle.await;
        }
        self.handle.take();
    }
}

#[cfg(not(any(unix, windows)))]
impl SignalCancelGuard {
    async fn shutdown(self) {}
}

#[cfg(any(unix, windows))]
impl Drop for SignalCancelGuard {
    fn drop(&mut self) {
        if let Some(handle) = &self.handle {
            handle.abort();
        }
    }
}

/// Other targets carry no signal listener; the product target is Linux.
#[cfg(not(any(unix, windows)))]
fn spawn_cancel_listener(
    _orchestrator: ClockPhaseOrchestrator,
    _enabled: bool,
    _cancellation: Option<RunCancellation>,
) -> SignalCancelGuard {
    SignalCancelGuard
}

/// Placeholder guard on platforms without a supported signal source.
#[cfg(not(any(unix, windows)))]
struct SignalCancelGuard;

impl Error for PhaseOrchestratorError {}

#[cfg(test)]
#[path = "orchestrator_lifecycle_tests.rs"]
mod lifecycle_tests;
