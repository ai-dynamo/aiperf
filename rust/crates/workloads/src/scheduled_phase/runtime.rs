// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production composition of scheduled workloads through the phase driver.
//!
//! [`run_scheduled_phases`] connects the transport-neutral
//! [`crate::scheduling::scheduled::TurnDispatcher`] and
//! [`crate::scheduling::scheduled::Workload`] seams to
//! `crate::timing::{PhaseRunner, PhaseOrchestrator}`. The adapter records sends,
//! first tokens, and terminal returns at the dispatcher boundary, so workload
//! implementations remain schedule generators and do not learn phase lifecycle
//! policy. One factory is shared across every phase; each phase still receives
//! a fresh runtime, observer graph, counter set, and report.

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::rc::Rc;

use crate::scheduled_phase::measurement::finish_native_at;
use crate::timing::scheduler::LocalTaskScheduler;
use aiperf_core::dispatch::observer::{CollectorObserver, ObserverTee};
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::model::report::oracle_log::phase::AllCreditsCompleted;
use aiperf_core::model::report::oracle_log::phase::IntervalGeneratorCreated;
use aiperf_core::model::report::oracle_log::phase::PhaseComplete;
use aiperf_core::model::report::oracle_log::phase::PhaseIdentity;
use aiperf_core::model::report::oracle_log::phase::PhaseSendingComplete;
use aiperf_core::model::report::oracle_log::phase::PhaseStarted;
use aiperf_core::model::report::oracle_log::records::RequestsCompleted;
use aiperf_core::model::report::oracle_log::records::RequestsSent;
use aiperf_core::model::report::oracle_log::system::SystemProfiling;
use anyhow::{Result, anyhow};
use rustc_hash::{FxHashMap, FxHashSet};
use serde::Serialize;
use uuid::Uuid;
use {
    crate::timing::ClockPhaseOrchestrator, crate::timing::ClockPhaseRunnerFactory,
    crate::timing::LocalPhaseFuture, crate::timing::PhaseBranchStats, crate::timing::PhaseConfig,
    crate::timing::PhaseContext, crate::timing::PhaseExecution, crate::timing::PhaseExecutionError,
    crate::timing::PhaseExecutionFactory, crate::timing::PhaseKind, crate::timing::PhaseObserver,
    crate::timing::PhaseProgressError, crate::timing::PhaseReturn, crate::timing::PhaseSend,
    crate::timing::PhaseStats, crate::timing::ReleasedStuckSlots, crate::timing::RetireError,
    crate::timing::RetireOutcome, crate::timing::SessionRetirement,
};

use aiperf_core::host_probe::memory_footprint::MemoryTracker;
use {
    aiperf_core::protocol::runner_v2::event::MemoryInventoryClassV2,
    aiperf_core::protocol::runner_v2::event::MemoryInventoryPointV2,
};

use crate::input::dataset_input::ScheduledMemoryCensus;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::IssuedCredit;
use aiperf_core::model::exchange::credit::TurnAccounting;
use aiperf_core::model::metrics::observer_metadata::{
    NativeReportObserver, NativeReportObserverFactory,
};
use {
    crate::scheduling::memory_inventory::MemoryInventoryCensus,
    crate::scheduling::memory_inventory::memory_inventory_coverage,
};
use {
    crate::scheduling::scheduled::CreditReturnDemux, crate::scheduling::scheduled::IssuanceGate,
    crate::scheduling::scheduled::ScheduledAncillaryPolicies,
    crate::scheduling::scheduled::ScheduledRunReport,
    crate::scheduling::scheduled::ScheduledRuntime,
    crate::scheduling::scheduled::TerminalProcessingOutcome,
    crate::scheduling::scheduled::TurnDispatcher,
    crate::scheduling::scheduled::TurnLifecycleObserver,
    crate::scheduling::scheduled::UserControlSnapshot, crate::scheduling::scheduled::Workload,
};
use {
    aiperf_core::model::exchange::dispatch::TurnRecordProcessor,
    aiperf_core::model::exchange::measure::TurnDispatchOutcome,
};

/// Optional phase-owned actuator/ramp lifecycle, owned by `crate::timing`
/// because `timing::rate_series` implements it and `timing` cannot depend on
/// this module.
use crate::timing::ScheduledPhaseController;
use {
    crate::scheduling::phase_report::PhasedScheduledRunReport,
    crate::scheduling::phase_report::ScheduledPhaseReport,
    crate::scheduling::phase_sidecar::ScheduledPhaseSidecar,
};

/// Fatal profile cancellation, matching the oracle's `ErrorDetails` type.
#[derive(Debug, thiserror::Error)]
#[error("{reason_detail}")]
pub struct ProfileCancelAbort {
    /// Stable cancellation reason, separate from its human-readable detail.
    pub reason: &'static str,
    /// Oracle cancellation detail carried verbatim into the terminal failure.
    pub reason_detail: String,
}

/// Build the typed execution envelope aborting the whole run, not just
/// cancelling one phase and allowing later phases to run.
///
/// Shared with the graph runtime. The typed `ProfileCancelAbort` cause retains
/// the oracle cancellation identity without extending the native protocol's
/// stage/code/message envelope. The runner-built detail is never re-prefixed.
pub fn profile_cancel_abort_error(reason: &crate::timing::RunAbort) -> anyhow::Error {
    let abort = ProfileCancelAbort {
        reason: reason.reason.as_str(),
        reason_detail: reason.detail.clone(),
    };
    match crate::prepared_run::PreparedRunFailure::new(
        aiperf_core::protocol::runner_v2::FailureStageV2::Execution,
        abort.reason,
        abort.reason_detail.clone(),
    ) {
        Ok(failure) => anyhow::Error::new(abort).context(failure),
        Err(error) => error,
    }
}

fn phase_abort_disposition<T>(
    result: anyhow::Result<T>,
    abort: Option<&crate::timing::RunAbort>,
) -> anyhow::Result<T> {
    match (result, abort) {
        (Ok(_), Some(reason)) => Err(profile_cancel_abort_error(reason)),
        (Err(error), Some(reason)) => {
            let mut abort = profile_cancel_abort_error(reason);
            if let Some(failure) = abort.downcast_mut::<crate::prepared_run::PreparedRunFailure>() {
                // The coordinator publishes the typed message, not anyhow's context chain.
                failure
                    .message
                    .push_str(&format!("; phase also failed: {error:#}"));
            }
            Err(abort)
        }
        (result, None) => result,
    }
}

/// Runtime additions constructed at the actual start of one phase.
///
/// This is the extension seam for policies that consume request observations,
/// gate issuance, and own an asynchronous controller. Construction occurs only
/// after the ordinary collector and native metrics observer exist, so an
/// extension decorates rather than replaces benchmark measurement.
pub struct ScheduledRuntimeExtensionParts {
    /// External-proof witness for the exact sampler installed by production composition.
    #[cfg(any(test, feature = "test-util"))]
    pub sampler_witness: Option<crate::adaptive::SharedWindowSampler>,
    /// Observer that includes the supplied ordinary measurement delegate.
    pub observer: Rc<dyn RequestObserver>,
    /// Optional policy gate consulted before every root or continuation issue.
    pub issuance_gate: Option<Rc<dyn IssuanceGate>>,
    /// Effective phase controller, normally wrapping the supplied controller.
    pub controller: Rc<dyn ScheduledPhaseController>,
    /// Per-turn record processors the extension needs registered on the runtime.
    ///
    /// An extension whose policy consumes finished worker records (rather than
    /// the callback observer) contributes them here, since the sampler and its
    /// feed are both created at phase start. They run alongside the plan's own
    /// processors, after normal measurement and credit return.
    pub record_processors: Vec<Rc<dyn TurnRecordProcessor>>,
}

/// Object-safe factory for one phase-local runtime policy extension.
pub trait ScheduledRuntimeExtension {
    /// Decorate ordinary measurement and controller policy for this phase.
    ///
    /// `observer_origin_ns` is the timestamp origin used by transport callback
    /// offsets. `phase_start_ns` is the actual phase boundary and should anchor
    /// phase-local windows. They differ when warmup and profiling share one
    /// transport timeline.
    #[allow(clippy::too_many_arguments)]
    fn build(
        &self,
        clock: Rc<dyn aiperf_core::clock::Clock>,
        observer_origin_ns: i64,
        phase_start_ns: i64,
        delegate: Rc<dyn RequestObserver>,
        controller: Rc<dyn ScheduledPhaseController>,
    ) -> Result<ScheduledRuntimeExtensionParts>;
}

use crate::scheduled_phase::{
    NoopScheduledPhaseController, NoopScheduledPhaseResources, ScheduledPhasePolicy,
    ScheduledPhaseResources,
};

/// The [`ScheduledPhaseSidecar`] set each phase of a run attaches, by phase
/// position. A pipeline that runs its phases through this runtime hands each
/// phase plan its set, so every phase transition drives every sidecar's
/// start, phase-start, phase-end, and finish hooks.
#[derive(Default)]
pub struct PhaseSidecarSets(Vec<Vec<Rc<dyn ScheduledPhaseSidecar>>>);

impl PhaseSidecarSets {
    /// One set per phase, in phase order.
    pub fn new(sets: Vec<Vec<Rc<dyn ScheduledPhaseSidecar>>>) -> Self {
        Self(sets)
    }

    /// Whether phase `phase_index` has real coordinator sidecars that need a
    /// worker-proxy rendezvous.
    pub fn has_sidecars(&self, phase_index: usize) -> bool {
        self.0
            .get(phase_index)
            .is_some_and(|sidecars| !sidecars.is_empty())
    }

    /// Move out phase `phase_index`'s set; a phase without one attaches none.
    pub fn take(&mut self, phase_index: usize) -> Vec<Rc<dyn ScheduledPhaseSidecar>> {
        self.0
            .get_mut(phase_index)
            .map(std::mem::take)
            .unwrap_or_default()
    }
}

/// One worker-to-coordinator sidecar transition for thread-sharded execution.
pub struct CoordinatorSidecarEvent {
    pub worker_id: usize,
    pub phase_index: usize,
    pub timestamp_ns: i64,
    pub kind: CoordinatorSidecarEventKind,
    pub acknowledge: Option<tokio::sync::oneshot::Sender<Result<(), String>>>,
}

impl CoordinatorSidecarEvent {
    /// Retire one worker whose outcome is not known to be successful. The
    /// bridge fails pending acknowledgements before reducing membership;
    /// worker-result collection retains the original panic or execution error.
    pub fn retire(worker_id: usize) -> Self {
        Self::retire_with_outcome(worker_id, false)
    }

    /// Retire a worker after its full run completed successfully. Only this
    /// explicit success can reduce rendezvous membership without an error.
    pub fn retire_success(worker_id: usize) -> Self {
        Self::retire_with_outcome(worker_id, true)
    }

    fn retire_with_outcome(worker_id: usize, succeeded: bool) -> Self {
        Self {
            worker_id,
            phase_index: 0,
            timestamp_ns: 0,
            kind: CoordinatorSidecarEventKind::Retire { failed: !succeeded },
            acknowledge: None,
        }
    }
}

#[derive(Clone, Copy)]
pub enum CoordinatorSidecarEventKind {
    Start,
    Finish,
    Retire { failed: bool },
}

/// A worker-local proxy that keeps the coordinator's real sidecars on their
/// owning thread. Every phase START waits for the real START barrier; warmup
/// additionally waits for the real finish/flush acknowledgement before its
/// successor can issue. Non-warmup finish remains detached for seamless overlap.
pub struct CoordinatorSidecar {
    pub worker_id: usize,
    pub phase_index: usize,
    pub wait_for_finish: bool,
    pub clock: Rc<dyn aiperf_core::clock::Clock>,
    pub sender: tokio::sync::mpsc::UnboundedSender<CoordinatorSidecarEvent>,
    pub phase_end_ns: Cell<Option<i64>>,
}

impl CoordinatorSidecar {
    fn send(
        &self,
        kind: CoordinatorSidecarEventKind,
        wait: bool,
    ) -> crate::timing::LocalPhaseFuture<Result<()>> {
        let (acknowledge, receiver) = if wait {
            let (sender, receiver) = tokio::sync::oneshot::channel();
            (Some(sender), Some(receiver))
        } else {
            (None, None)
        };
        let timestamp_ns = match kind {
            CoordinatorSidecarEventKind::Start => self.clock.now_ns(),
            CoordinatorSidecarEventKind::Finish => self
                .phase_end_ns
                .get()
                .unwrap_or_else(|| self.clock.now_ns()),
            CoordinatorSidecarEventKind::Retire { .. } => 0,
        };
        let event = CoordinatorSidecarEvent {
            worker_id: self.worker_id,
            phase_index: self.phase_index,
            timestamp_ns,
            kind,
            acknowledge,
        };
        let result = self.sender.send(event);
        Box::pin(async move {
            result.map_err(|_| anyhow!("coordinator sidecar bridge is closed"))?;
            if let Some(receiver) = receiver {
                return receiver
                    .await
                    .map_err(|_| anyhow!("coordinator sidecar bridge dropped its acknowledgement"))?
                    .map_err(|error| anyhow!(error));
            }
            Ok(())
        })
    }
}

impl ScheduledPhaseSidecar for CoordinatorSidecar {
    fn finish_only_after_success(&self) -> bool {
        true
    }

    fn start(&self) -> crate::timing::LocalPhaseFuture<Result<()>> {
        self.send(CoordinatorSidecarEventKind::Start, true)
    }

    fn on_phase_end(&self, timestamp_ns: i64) {
        self.phase_end_ns.set(Some(timestamp_ns));
    }

    fn finish(&self) -> crate::timing::LocalPhaseFuture<Result<()>> {
        self.send(CoordinatorSidecarEventKind::Finish, self.wait_for_finish)
    }
}

/// Start every phase sidecar, then mark the phase-start instant on each.
/// Reading the clock after every START keeps activation probes and slow setup
/// outside the barrier-inclusive measurement window.
///
/// If setup fails, finish every sidecar that was already started before
/// returning the setup error.
///
/// Shared by the scheduled and graph `PhaseExecution::setup` paths; `label`
/// selects the workload word in the error context ("scheduled"/"graph").
pub async fn start_phase_sidecars(
    sidecars: &[Rc<dyn ScheduledPhaseSidecar>],
    clock: &dyn aiperf_core::clock::Clock,
    label: &str,
) -> Result<(), PhaseExecutionError> {
    for (index, sidecar) in sidecars.iter().enumerate() {
        if let Err(error) = sidecar.start().await {
            let mut cleanup_errors = Vec::new();
            for started_sidecar in sidecars[..index].iter().rev() {
                if started_sidecar.finish_only_after_success() {
                    continue;
                }
                if let Err(cleanup_error) = started_sidecar.finish().await {
                    tracing::warn!(
                        error = %cleanup_error,
                        component = "phase_runtime",
                        "failed to finish sidecar after setup failure"
                    );
                    cleanup_errors.push(format!("{cleanup_error:#}"));
                }
            }
            if let Err(abort_error) = abort_phase_sidecars(sidecars, label).await {
                cleanup_errors.push(abort_error.to_string());
            }
            let cleanup_context = if cleanup_errors.is_empty() {
                String::new()
            } else {
                format!("; cleanup: {}", cleanup_errors.join("; "))
            };
            return Err(PhaseExecutionError::new(format!(
                "starting {label} phase sidecar: {error:#}{cleanup_context}"
            )));
        }
    }
    let phase_start_ns = clock.now_ns();
    for sidecar in sidecars {
        sidecar.on_phase_start(phase_start_ns);
    }
    Ok(())
}

/// Mark the phase-end instant on every sidecar, then finish ordinary cleanup.
/// Success-only external acknowledgements run only when the workload and every
/// ordinary sidecar succeeded. Any failure aborts those external barriers so a
/// peer never waits for an END/Complete vote that local failure suppressed.
///
/// Shared by the scheduled and graph `PhaseExecution::execute` finish paths.
pub async fn finish_phase_sidecars(
    sidecars: &[Rc<dyn ScheduledPhaseSidecar>],
    clock: &dyn aiperf_core::clock::Clock,
    label: &str,
    phase_succeeded: bool,
) -> Result<(), PhaseExecutionError> {
    finish_phase_sidecars_at(sidecars, clock.now_ns(), label, phase_succeeded).await
}

/// [`finish_phase_sidecars`] with an already-observed phase-end instant.
pub async fn finish_phase_sidecars_at(
    sidecars: &[Rc<dyn ScheduledPhaseSidecar>],
    phase_end_ns: i64,
    label: &str,
    phase_succeeded: bool,
) -> Result<(), PhaseExecutionError> {
    for sidecar in sidecars {
        sidecar.on_phase_end(phase_end_ns);
    }
    let mut first_error = None;
    for sidecar in sidecars
        .iter()
        .filter(|sidecar| !sidecar.finish_only_after_success())
    {
        if let Err(error) = sidecar.finish().await
            && first_error.is_none()
        {
            first_error = Some(format!("finishing {label} phase sidecar: {error:#}"));
        }
    }
    if phase_succeeded && first_error.is_none() {
        for sidecar in sidecars
            .iter()
            .filter(|sidecar| sidecar.finish_only_after_success())
        {
            if let Err(error) = sidecar.finish().await {
                first_error = Some(format!("finishing {label} phase sidecar: {error:#}"));
                break;
            }
        }
    }
    if (!phase_succeeded || first_error.is_some())
        && let Err(error) = abort_phase_sidecars(sidecars, label).await
    {
        let error = error.to_string();
        first_error = Some(match first_error {
            Some(original) => format!("{original}; {error}"),
            None => error,
        });
    }
    first_error.map_or(Ok(()), |error| Err(PhaseExecutionError::new(error)))
}

async fn abort_phase_sidecars(
    sidecars: &[Rc<dyn ScheduledPhaseSidecar>],
    label: &str,
) -> Result<(), PhaseExecutionError> {
    let mut first_error = None;
    for sidecar in sidecars {
        if let Err(error) = sidecar.abort().await
            && first_error.is_none()
        {
            first_error = Some(PhaseExecutionError::new(format!(
                "aborting {label} phase sidecar: {error:#}"
            )));
        }
    }
    first_error.map_or(Ok(()), Err)
}

/// One prepared phase lowered into the shared scheduled runtime.
pub struct ScheduledPhasePlan {
    /// Resolved run identity shared with this phase's coordinate-owning issuer.
    pub identity_scope: Option<aiperf_core::dispatch::identity::IdentityScope>,
    /// Lifecycle, stop, grace, concurrency, and seamless policy.
    pub config: PhaseConfig,
    /// Schedule generator for this phase.
    pub workload: Rc<dyn Workload>,
    /// Cancellation and endpoint-selection policies.
    pub ancillary: ScheduledAncillaryPolicies,
    /// Terminal record processors attached to this phase.
    pub record_processors: Vec<Rc<dyn TurnRecordProcessor>>,
    /// Semantic switches controlling phase execution and retained outputs.
    pub policy: ScheduledPhasePolicy,
    /// Optional pre-captured observer/transport timeline origin.
    pub start_ns: Option<i64>,
    /// Phase-owned actuator/ramp lifecycle.
    pub controller: Rc<dyn ScheduledPhaseController>,
    /// Long-lived admission state and force cleanup.
    pub resources: Rc<dyn ScheduledPhaseResources>,
    /// Low-rate control-plane services synchronized to phase barriers.
    pub sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>>,
    /// Optional phase-local observer/gate/controller decorator.
    pub runtime_extension: Option<Rc<dyn ScheduledRuntimeExtension>>,
    /// Optional native disposition sink, explicitly attached by a native plan constructor.
    pub capture_ledger: Option<Rc<dyn crate::scheduling::ledger_facts::LedgerSink>>,
    /// Native metric policy for this phase's owned accumulator.
    pub metrics_config: MetricsConfig,
    /// Run-wide observers that receive the exact phase-local measurement
    /// stream in addition to the phase's own collector and native metrics.
    ///
    /// This is the aggregation seam for a backend that owns one engine across
    /// multiple phases. It avoids reconstructing a whole-run report by merging
    /// already-finalized phase summaries.
    pub additional_observers: Vec<Rc<dyn RequestObserver>>,
}

impl ScheduledPhasePlan {
    /// Build a phase plan with no ramps, processors, or external guard cleanup.
    pub fn new(
        config: PhaseConfig,
        workload: Rc<dyn Workload>,
        ancillary: ScheduledAncillaryPolicies,
    ) -> Self {
        Self {
            config,
            workload,
            ancillary,
            identity_scope: None,
            record_processors: Vec::new(),
            policy: ScheduledPhasePolicy::default(),
            start_ns: None,
            controller: Rc::new(NoopScheduledPhaseController),
            resources: Rc::new(NoopScheduledPhaseResources),
            sidecars: Vec::new(),
            runtime_extension: None,
            capture_ledger: None,
            metrics_config: MetricsConfig::default(),
            additional_observers: Vec::new(),
        }
    }

    /// Bind the phase to the run's resolved identity and duplicate custody.
    pub fn with_identity_scope(
        mut self,
        scope: aiperf_core::dispatch::identity::IdentityScope,
    ) -> Self {
        self.identity_scope = Some(scope);
        self
    }

    /// Route this phase's issued turns as credits returned out of band.
    pub fn with_credit_dispatch(mut self, credit_dispatch: bool) -> Self {
        self.policy.is_credit_dispatch_enabled = credit_dispatch;
        self
    }

    /// Declare that nothing reads this phase's own collector / native-metrics
    /// planes (the report is built from drained worker records).
    pub fn with_discarded_local_measurement(mut self, discard: bool) -> Self {
        self.policy.is_local_measurement_discarded = discard;
        self
    }

    /// Preserve native agent admission without changing dataset wire-cap policy.
    pub fn with_agent_request_reservation(mut self) -> Self {
        self.policy.needs_agent_request_reservation = true;
        self
    }

    /// Preserve natural-exhaustion workloads that own their authored bounds.
    pub fn with_enforce_stop(mut self, enforce_stop: bool) -> Self {
        self.policy.is_stop_enforced = enforce_stop;
        self
    }

    /// Reuse an origin captured while constructing a phase-specific dispatcher.
    pub fn with_start_ns(mut self, start_ns: i64) -> Self {
        self.start_ns = Some(start_ns);
        self
    }

    /// Attach terminal consumers that run after credit return.
    pub fn with_record_processors(
        mut self,
        record_processors: Vec<Rc<dyn TurnRecordProcessor>>,
    ) -> Self {
        self.record_processors = record_processors;
        self
    }

    /// Attach the phase-owned actuator lifecycle.
    pub fn with_controller(mut self, controller: Rc<dyn ScheduledPhaseController>) -> Self {
        self.controller = controller;
        self
    }

    /// Attach shared admission resources used across phase workloads.
    pub fn with_resources(mut self, resources: Rc<dyn ScheduledPhaseResources>) -> Self {
        self.resources = resources;
        self
    }

    /// Attach control-plane services that share this phase's hard barriers.
    pub fn with_sidecars(mut self, sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>>) -> Self {
        self.sidecars = sidecars;
        self
    }

    /// Attach a phase-local observer, issuance-gate, and controller extension.
    pub fn with_runtime_extension(mut self, extension: Rc<dyn ScheduledRuntimeExtension>) -> Self {
        self.runtime_extension = Some(extension);
        self
    }

    /// Attach a native disposition sink without giving the scheduler a concrete writer.
    pub fn with_capture_ledger(
        mut self,
        ledger: Option<Rc<dyn crate::scheduling::ledger_facts::LedgerSink>>,
    ) -> Self {
        self.capture_ledger = ledger;
        self
    }

    /// Configure the phase-local native metric accumulator.
    pub fn with_metrics_config(mut self, metrics_config: MetricsConfig) -> Self {
        self.metrics_config = metrics_config;
        self
    }

    /// Configure compatibility-only per-request record retention.
    pub fn with_performance_record_capture(mut self, capture: bool) -> Self {
        self.policy.needs_performance_records = capture;
        self
    }

    /// Configure whether this phase independently collects compatibility metrics.
    pub fn with_performance_summary_collection(mut self, collect: bool) -> Self {
        self.policy.needs_performance_summary = collect;
        self
    }

    /// Configure retention of native exporter/join-only row identities.
    pub fn with_native_metric_record_dimensions(mut self, retain: bool) -> Self {
        self.policy.needs_native_record_dimensions = retain;
        self
    }

    /// Configure retention of full per-turn timing records.
    pub fn with_timing_record_capture(mut self, capture: bool) -> Self {
        self.policy.needs_timing_records = capture;
        self
    }

    /// Configure whether retained per-turn timing rows carry the conversation
    /// and session identities.
    ///
    /// Disable where the rows are read for `uuid`/`issued_offset_ns` only: the
    /// identities cost two heap copies per issued turn, retained for the whole
    /// run.
    pub fn with_timing_record_identities(mut self, capture: bool) -> Self {
        self.policy.needs_timing_record_identities = capture;
        self
    }

    /// Attach observers that span phase boundaries on the shared dispatcher
    /// timeline.
    pub fn with_additional_observers(mut self, observers: Vec<Rc<dyn RequestObserver>>) -> Self {
        self.additional_observers = observers;
        self
    }
}

enum PendingScheduledPhaseReport {
    Finalized(Box<ScheduledRunReport>),
    Deferred {
        runtime: Rc<ScheduledRuntime>,
        native_metrics: Rc<dyn NativeReportObserver>,
        end_ns: i64,
        strategy: &'static str,
        user_control: Option<UserControlSnapshot>,
        branch_stats: Option<aiperf_core::model::report::report_output::BranchStats>,
    },
}

impl PendingScheduledPhaseReport {
    fn finish(self) -> ScheduledRunReport {
        match self {
            Self::Finalized(report) => *report,
            Self::Deferred {
                runtime,
                native_metrics,
                end_ns,
                strategy,
                user_control,
                branch_stats,
            } => {
                let mut report = finish_native_at(
                    &runtime,
                    native_metrics.as_ref(),
                    end_ns,
                    strategy,
                    user_control,
                );
                report.branch_stats = branch_stats;
                report
            }
        }
    }
}

/// Drained phase runtimes whose aggregate reduction has not run yet.
///
/// The value is intentionally `!Send`: it preserves the worker-local
/// `Rc`/`RefCell` observer graph while allowing an offline driver to leave its
/// Tokio `LocalSet` before performing metric sweeps and report construction on
/// the same OS thread.
pub struct DeferredPhasedScheduledRunReport {
    phases: Vec<PhaseStats>,
    order: BTreeMap<String, (usize, PhaseKind)>,
    reports: Vec<(String, PendingScheduledPhaseReport)>,
}

impl DeferredPhasedScheduledRunReport {
    /// Reduce captured observer facts into ordered phase reports.
    pub fn finish(mut self) -> PhasedScheduledRunReport {
        self.reports.sort_by_key(|(phase_id, _)| {
            self.order
                .get(phase_id)
                .map(|(index, _)| *index)
                .unwrap_or(usize::MAX)
        });
        // Borrow each phase snapshot for the reduction. The previous owned,
        // `String`-keyed index cloned every `PhaseStats` (a ~40-field row plus
        // its phase id) into the map and then cloned it again out of it, once
        // per phase, at every run's terminal reduction.
        let reports = {
            let order = &self.order;
            let stats_by_phase = self
                .phases
                .iter()
                .map(|stats| (stats.phase_id.as_str(), stats))
                .collect::<BTreeMap<_, _>>();
            self.reports
                .into_iter()
                .map(|(phase_id, report)| ScheduledPhaseReport {
                    kind: order
                        .get(&phase_id)
                        .map(|(_, kind)| *kind)
                        .unwrap_or(PhaseKind::Profiling),
                    stats: stats_by_phase.get(phase_id.as_str()).copied().cloned(),
                    phase_id,
                    report: report.finish(),
                })
                .collect()
        };
        PhasedScheduledRunReport {
            phases: self.phases,
            reports,
        }
    }
}

/// Phased result plus one compatibility report accumulated directly from the
/// live observer stream across the complete shared clock/dispatcher lifecycle.
#[derive(Debug, Serialize)]
pub struct AggregatedPhasedScheduledRunReport {
    /// Independently finalized phase lifecycle and performance reports.
    pub phased: PhasedScheduledRunReport,
    /// Whole-run compatibility metrics observed before phase finalization.
    pub performance: aiperf_core::dispatch::collector::TraceSimulationReport,
}

/// Drained phased execution plus its still-unreduced whole-run collector.
pub struct DeferredAggregatedPhasedScheduledRunReport {
    phased: DeferredPhasedScheduledRunReport,
    aggregate: Box<dyn DeferredAggregateStrategy>,
    wall_ms: f64,
}

impl DeferredAggregatedPhasedScheduledRunReport {
    /// Finalize phase-local and whole-run collectors after the live runtime has
    /// been torn down.
    pub fn finish(self) -> AggregatedPhasedScheduledRunReport {
        let phased = self.phased.finish();
        let performance = self.aggregate.finish(&phased, self.wall_ms);
        AggregatedPhasedScheduledRunReport {
            phased,
            performance,
        }
    }
}

trait DeferredAggregateStrategy {
    fn observer(&self) -> Option<Rc<dyn RequestObserver>>;

    fn finish(
        self: Box<Self>,
        phased: &PhasedScheduledRunReport,
        wall_ms: f64,
    ) -> aiperf_core::dispatch::collector::TraceSimulationReport;
}

struct DedicatedAggregateCollector {
    collector: Rc<CollectorObserver>,
}

impl DeferredAggregateStrategy for DedicatedAggregateCollector {
    fn observer(&self) -> Option<Rc<dyn RequestObserver>> {
        Some(self.collector.clone())
    }

    fn finish(
        self: Box<Self>,
        _phased: &PhasedScheduledRunReport,
        wall_ms: f64,
    ) -> aiperf_core::dispatch::collector::TraceSimulationReport {
        self.collector.finish(wall_ms)
    }
}

struct SinglePhaseAggregateReuse;

impl DeferredAggregateStrategy for SinglePhaseAggregateReuse {
    fn observer(&self) -> Option<Rc<dyn RequestObserver>> {
        None
    }

    #[expect(
        clippy::expect_used,
        reason = "invariant: the single-phase aggregate strategy runs exactly one phase"
    )]
    fn finish(
        self: Box<Self>,
        phased: &PhasedScheduledRunReport,
        _wall_ms: f64,
    ) -> aiperf_core::dispatch::collector::TraceSimulationReport {
        phased
            .reports
            .first()
            .expect("single-phase aggregate strategy requires one phase report")
            .report
            .performance
            .clone()
    }
}

/// Run one retained-memory census of the scheduled engine and hand it to the
/// publication sink.
///
/// Synchronous and coordinator-local: the scheduled engine runs every worker
/// on this reactor, so the root census walks the admitted resident dataset
/// (shared, immutable after preparation) and the dispatcher answers for any
/// worker-local state it retains — there is no cross-thread fanout and never
/// a hot-path scan. Admission runs after every plan is admitted and before
/// the first turn is dispatched; final runs only after every phase is
/// terminal and terminal processing has drained. Neither runs on an error or
/// abort path: failure dominates, and a half-state census is never published.
pub fn publish_scheduled_memory_inventory(
    census: &ScheduledMemoryCensus,
    point: MemoryInventoryPointV2,
    dispatcher: &Rc<dyn TurnDispatcher>,
) {
    let mut tracker = MemoryTracker::default();
    if let Some(dataset) = &census.dataset {
        crate::input::dataset_input::record_scheduled_dataset_root(&mut tracker, dataset);
    }
    // Retained run state with no visitor coverage is labelled, never silently
    // omitted: the admitted phase plans (schedule generators, sidecars, record
    // processors) and, for runs without a resident dataset, the agent task
    // corpus and services.
    tracker.unknown("scheduled.phase_plans");
    if census.dataset.is_none() {
        tracker.unknown("scheduled.agent_task_corpus_and_services");
    }
    let workers = dispatcher.worker_memory_census();
    // The scheduled engine names only the classes it actually walked: the
    // dataset visitor covers lowered programs and the shared segment store.
    // No live sinks exist at admission and every sink is drained at final,
    // and no scoped store-pin visitor exists yet, so those classes are
    // explicitly absent rather than claimed. The `WorkerStatics` class is
    // claimed only when a worker actually answered (the coverage helper's
    // rule).
    let (classes_present, classes_absent) = if census.dataset.is_some() {
        (
            vec![
                MemoryInventoryClassV2::PlansArenas,
                MemoryInventoryClassV2::SharedStore,
            ],
            vec![
                MemoryInventoryClassV2::ActiveSinks,
                MemoryInventoryClassV2::Pins,
            ],
        )
    } else {
        (
            Vec::new(),
            vec![
                MemoryInventoryClassV2::PlansArenas,
                MemoryInventoryClassV2::SharedStore,
                MemoryInventoryClassV2::ActiveSinks,
                MemoryInventoryClassV2::Pins,
            ],
        )
    };
    let declared_targets = workers.len();
    let mut coverage = memory_inventory_coverage(&workers, classes_present, classes_absent);
    let point_note = match point {
        MemoryInventoryPointV2::Admission => "admission: plans admitted, no turn dispatched",
        MemoryInventoryPointV2::Final => "final: every phase terminal, terminal processing drained",
        MemoryInventoryPointV2::OnDemand => {
            // Defensive: the scheduled engine never services on-demand
            // requests (the control authority rejects them as unavailable
            // while no trigger is wired), so this arm exists only to keep the
            // note honest if a future caller wires one.
            "on-demand request"
        }
    };
    let dataset_note = if census.dataset.is_some() {
        "resident dataset walked once"
    } else {
        "no resident dataset admitted; task corpus and services labelled unknown"
    };
    coverage.residency_note = Some(format!(
        "scheduled engine retained census: {point_note}; {dataset_note}; \
         phase plans labelled unknown; declared worker census targets={declared_targets} \
         (a declaration count, NOT a zero-worker claim)"
    ));
    census.publication.sink.publish(
        point,
        MemoryInventoryCensus {
            root: tracker.finish(),
            workers,
            coverage,
        },
    );
}

/// Run scheduled phases to quiescence while deferring all aggregate reduction.
///
/// This is the virtual-time backend boundary: the returned value owns the
/// drained worker-local observer graph and can be finalized after the DES
/// `LocalSet` has exited. No request, engine, or clock decision is deferred.
pub async fn run_scheduled_phases_with_aggregate_deferred(
    mut plans: Vec<ScheduledPhasePlan>,
    clock: Rc<dyn aiperf_core::clock::Clock>,
    start_ns: i64,
    dispatcher: Rc<dyn TurnDispatcher>,
    observer: Rc<dyn PhaseObserver>,
    native_results: &'static dyn NativeReportObserverFactory,
) -> Result<DeferredAggregatedPhasedScheduledRunReport> {
    let aggregate: Box<dyn DeferredAggregateStrategy> = if plans.len() == 1 {
        Box::new(SinglePhaseAggregateReuse)
    } else {
        Box::new(DedicatedAggregateCollector {
            collector: Rc::new(CollectorObserver::new(true)),
        })
    };
    if let Some(observer) = aggregate.observer() {
        for plan in &mut plans {
            plan.additional_observers.push(observer.clone());
        }
    }
    let phased =
        run_scheduled_phases_deferred(plans, clock.clone(), dispatcher, observer, native_results)
            .await?;
    let wall_ms = clock.now_ns().saturating_sub(start_ns) as f64 / 1_000_000.0;
    Ok(DeferredAggregatedPhasedScheduledRunReport {
        phased,
        aggregate,
        wall_ms,
    })
}

/// Run controls bundled by every public wrapper before the shared inner loop.
/// Keeping them as one struct keeps the driver's arity inside the lint budget;
/// the public wrapper signatures are unchanged.
struct ScheduledRunControls {
    /// Defer aggregate reduction to the caller (virtual-time backends).
    defer_reports: bool,
    /// Runtime-only cancellation handle.
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    /// Owner of user-visible lifecycle diagnostics.
    diagnostics: PhaseDiagnostics,
    /// Retained-memory census inputs; `None` publishes nothing.
    memory: Option<ScheduledMemoryCensus>,
}

/// Run prepared scheduled workloads through the shared phase orchestrator.
pub async fn run_scheduled_phases(
    plans: Vec<ScheduledPhasePlan>,
    clock: Rc<dyn aiperf_core::clock::Clock>,
    dispatcher: Rc<dyn TurnDispatcher>,
    observer: Rc<dyn PhaseObserver>,
    native_results: &'static dyn NativeReportObserverFactory,
) -> Result<PhasedScheduledRunReport> {
    run_scheduled_phases_with_cancellation(
        plans,
        clock,
        dispatcher,
        observer,
        native_results,
        None,
        None,
    )
    .await
}

/// Run prepared scheduled workloads while holding each successor phase until
/// the credit issuer acknowledges its predecessor's boundary and warmup barrier.
pub async fn run_scheduled_phases_with_acknowledgement(
    plans: Vec<ScheduledPhasePlan>,
    clock: Rc<dyn aiperf_core::clock::Clock>,
    dispatcher: Rc<dyn TurnDispatcher>,
    observer: Rc<dyn PhaseObserver>,
    native_results: &'static dyn NativeReportObserverFactory,
    phase_acknowledged: tokio::sync::watch::Receiver<Option<u32>>,
) -> Result<PhasedScheduledRunReport> {
    Ok(run_scheduled_phases_inner(
        plans,
        clock,
        dispatcher,
        observer,
        native_results,
        ScheduledRunControls {
            defer_reports: false,
            cancellation: None,
            diagnostics: PhaseDiagnostics::Aggregate,
            memory: None,
        },
        Some(phase_acknowledged),
    )
    .await?
    .finish())
}

/// Run prepared scheduled workloads while observing runtime-only cancellation.
///
/// `memory` carries the run's retained-memory census inputs; `None` publishes
/// nothing. When set, the admission census publishes after every plan is
/// admitted (before the first dispatch) and the final census publishes only
/// after a fully drained success — a run that fails or aborts after admission
/// publishes admission alone, never a half-state final. This is the
/// single-issuer publication path — the shard wrapper below never publishes.
pub async fn run_scheduled_phases_with_cancellation(
    plans: Vec<ScheduledPhasePlan>,
    clock: Rc<dyn aiperf_core::clock::Clock>,
    dispatcher: Rc<dyn TurnDispatcher>,
    observer: Rc<dyn PhaseObserver>,
    native_results: &'static dyn NativeReportObserverFactory,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    memory: Option<ScheduledMemoryCensus>,
) -> Result<PhasedScheduledRunReport> {
    Ok(run_scheduled_phases_inner(
        plans,
        clock,
        dispatcher,
        observer,
        native_results,
        ScheduledRunControls {
            defer_reports: false,
            cancellation,
            diagnostics: PhaseDiagnostics::Aggregate,
            memory,
        },
        None,
    )
    .await?
    .finish())
}

/// Run phases with an explicit owner for user-visible lifecycle diagnostics.
///
/// Shard callers must select [`PhaseDiagnostics::Shard`] and arrange for their
/// aggregate coordinator to emit lifecycle observations and no-completion warnings.
/// Measurement, observer forwarding, and execution-error diagnostics are unchanged.
///
/// Shards are per-thread slices of one process and never publish retained-memory
/// censuses; the single-issuer path owns the two publications, so this wrapper
/// forwards no census inputs.
pub async fn run_scheduled_phases_with_cancellation_and_diagnostics(
    plans: Vec<ScheduledPhasePlan>,
    clock: Rc<dyn aiperf_core::clock::Clock>,
    dispatcher: Rc<dyn TurnDispatcher>,
    observer: Rc<dyn PhaseObserver>,
    native_results: &'static dyn NativeReportObserverFactory,
    cancellation: Option<aiperf_core::clock::cancellation::RunCancellation>,
    diagnostics: PhaseDiagnostics,
) -> Result<PhasedScheduledRunReport> {
    Ok(run_scheduled_phases_inner(
        plans,
        clock,
        dispatcher,
        observer,
        native_results,
        ScheduledRunControls {
            defer_reports: false,
            cancellation,
            diagnostics,
            memory: None,
        },
        None,
    )
    .await?
    .finish())
}

/// Run prepared phases to quiescence without reducing their retained metrics.
pub async fn run_scheduled_phases_deferred(
    plans: Vec<ScheduledPhasePlan>,
    clock: Rc<dyn aiperf_core::clock::Clock>,
    dispatcher: Rc<dyn TurnDispatcher>,
    observer: Rc<dyn PhaseObserver>,
    native_results: &'static dyn NativeReportObserverFactory,
) -> Result<DeferredPhasedScheduledRunReport> {
    run_scheduled_phases_inner(
        plans,
        clock,
        dispatcher,
        observer,
        native_results,
        ScheduledRunControls {
            defer_reports: true,
            cancellation: None,
            diagnostics: PhaseDiagnostics::Aggregate,
            memory: None,
        },
        None,
    )
    .await
}

async fn run_scheduled_phases_inner(
    mut plans: Vec<ScheduledPhasePlan>,
    clock: Rc<dyn aiperf_core::clock::Clock>,
    dispatcher: Rc<dyn TurnDispatcher>,
    observer: Rc<dyn PhaseObserver>,
    native_results: &'static dyn NativeReportObserverFactory,
    controls: ScheduledRunControls,
    phase_acknowledged: Option<tokio::sync::watch::Receiver<Option<u32>>>,
) -> Result<DeferredPhasedScheduledRunReport> {
    let ScheduledRunControls {
        defer_reports,
        cancellation,
        diagnostics,
        memory,
    } = controls;
    for (phase_index, plan) in plans.iter_mut().enumerate() {
        plan.config.phase_index = phase_index;
    }
    let configs = plans
        .iter()
        .map(|plan| plan.config.clone())
        .collect::<Vec<_>>();
    let order = configs
        .iter()
        .enumerate()
        .map(|(index, config)| (config.id.clone(), (index, config.kind)))
        .collect::<BTreeMap<_, _>>();
    // Emit the profiling marker only after readiness and signal cancellation
    // are active, so an immediate interrupt can still produce partial results.
    let observer: Rc<dyn PhaseObserver> =
        Rc::new(PhaseDiagnosticsObserver::new(observer, diagnostics));
    let reports = Rc::new(RefCell::new(Vec::new()));
    let capture_ledgers = plans
        .iter()
        .filter_map(|plan| plan.capture_ledger.clone())
        .collect::<Vec<_>>();
    // The census keeps its own dispatcher handle: the factory takes the
    // dispatcher below, and both publication points still need it afterwards.
    // This clones the handle only — the dispatcher itself is run-retained
    // through the factory until terminal processing completes.
    let census_dispatcher = memory.is_some().then(|| dispatcher.clone());
    let execution_factory = Rc::new(ScheduledPhaseExecutionFactory {
        clock: clock.clone(),
        native_results,
        credit_returns: CreditReturnDemux::new(dispatcher.clone()),
        dispatcher,
        plans: RefCell::new(
            plans
                .into_iter()
                .map(|plan| (plan.config.id.clone(), plan))
                .collect(),
        ),
        reports: reports.clone(),
        runtimes: RefCell::new(Vec::new()),
        defer_reports,
        capture_ledgers: RefCell::new(capture_ledgers),
    });
    let phase_execution_factory: Rc<dyn PhaseExecutionFactory> = execution_factory.clone();
    // Preserve deterministic offline execution by arming OS signal listeners
    // only under the wall clock; capture the axis before the clock is moved.
    let clock_is_virtual = clock.is_virtual();
    let mut runner_factory =
        ClockPhaseRunnerFactory::new(clock, observer.clone(), phase_execution_factory);
    if diagnostics == PhaseDiagnostics::Shard {
        runner_factory = runner_factory.with_shard_diagnostics();
    }
    if aiperf_core::model::distributed::ModuloWorkerGroupPartition::from_env().is_some() {
        runner_factory = runner_factory.without_progress_stall();
    }
    let mut orchestrator = ClockPhaseOrchestrator::new(configs, Rc::new(runner_factory), observer)
        .map_err(|error| anyhow!(error))?;
    if diagnostics == PhaseDiagnostics::Shard {
        orchestrator = orchestrator.with_shard_diagnostics();
    }
    if let Some(phase_acknowledged) = phase_acknowledged {
        orchestrator = orchestrator.with_phase_acknowledged(phase_acknowledged);
    }
    // `drive_phases` arms run-level cancellation on the first SIGINT/SIGTERM (only
    // under a wall clock) and drives the orchestrator to completion. The active
    // phase then drains through the existing cancellation latch and yields
    // `PhaseStats { was_cancelled: true }` while the runner still writes its
    // partial native report.
    //
    // Admission census: every plan is admitted into the execution factory and
    // no turn has been dispatched, so live per-request state legitimately does
    // not exist yet.
    if let (Some(census), Some(dispatcher)) = (&memory, &census_dispatcher) {
        publish_scheduled_memory_inventory(census, MemoryInventoryPointV2::Admission, dispatcher);
    }
    let phase_result = crate::timing::drive_phases_with_cancellation(
        orchestrator.clone(),
        clock_is_virtual,
        cancellation,
    )
    .await
    .map_err(|error| anyhow!(error));
    // `--failed-request-threshold` aborts the whole run, not just the phase
    // that detected it: the orchestrator already stopped later phases from
    // starting, so surface that as a hard failure instead of silently
    // returning only the phases that ran (distinct from an ordinary
    // SIGINT/SIGTERM cancellation, which drains gracefully and is not
    // itself an error).
    let phase_result = phase_abort_disposition(phase_result, orchestrator.abort_reason().as_ref());
    let terminal = execution_factory.finalize_terminal_processing().await;
    // A checked accounting/authority invariant is surfaced BEFORE any report is
    // constructed: the counters the report would be built from are the ones
    // known to be wrong.
    #[cfg(feature = "streaming")]
    if let Some(invariant) = terminal.invariant {
        let invariant_error = anyhow!("streaming terminal accounting invariant: {invariant:?}");
        return match phase_result {
            Ok(_) => Err(invariant_error),
            Err(phase_error) => Err(phase_error.context(format!(
                "terminal processing also failed: {invariant_error:#}"
            ))),
        };
    }
    debug_assert!(!terminal.has_checked_invariant());
    let export_incomplete = terminal.export_incomplete;
    // Ordinary processor/export faults degrade a streaming run's derived-sink
    // status instead of failing it. Trajectory finite runs keep the existing hard
    // failure: `export_incomplete` is never set without a lane.
    let processor_result = match terminal.ordinary_error {
        Some(error) if export_incomplete => {
            tracing::warn!(
                error = %error,
                component = "streaming_terminal_lane",
                "terminal export is incomplete; the run report is retained"
            );
            Ok(())
        }
        Some(error) => Err(error),
        None => Ok(()),
    };
    let phases = match (phase_result, processor_result) {
        (Ok(phases), Ok(())) => phases,
        (Err(phase_error), Ok(())) => return Err(phase_error),
        (Ok(_), Err(processor_error)) => return Err(processor_error),
        (Err(phase_error), Err(processor_error)) => {
            return Err(phase_error.context(format!(
                "terminal record processing also failed: {processor_error:#}"
            )));
        }
    };

    // Final census: every phase is terminal and terminal processing has
    // drained, so active per-request state is empty by construction. The
    // error and abort paths above returned without publishing — failure
    // dominates and a half-state census never reaches the stream.
    if let (Some(census), Some(dispatcher)) = (&memory, &census_dispatcher) {
        publish_scheduled_memory_inventory(census, MemoryInventoryPointV2::Final, dispatcher);
    }

    let reports = reports.borrow_mut().drain(..).collect::<Vec<_>>();
    Ok(DeferredPhasedScheduledRunReport {
        phases,
        order,
        reports,
    })
}

/// Ownership of user-visible phase lifecycle diagnostics.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PhaseDiagnostics {
    /// The single runner or aggregate coordinator owns INFO events and the banner.
    #[default]
    Aggregate,
    /// A shard reports lifecycle detail at DEBUG; its coordinator owns warnings.
    Shard,
}

// Keep the same text at both levels, without filtering unrelated warnings or
// requiring a process-wide subscriber policy: a shard demotes each oracle
// lifecycle line to DEBUG.
macro_rules! phase_diagnostic {
    ($diagnostics:expr, $event:expr) => {
        aiperf_core::oracle_log!($event, demoted = $diagnostics == PhaseDiagnostics::Shard)
    };
}

/// Lifecycle diagnostics decorator that forwards every observation unchanged.
///
/// A sharded coordinator uses one aggregate instance and calls it only at
/// aggregate transitions. Shard instances never write the stderr banner.
pub struct PhaseDiagnosticsObserver {
    inner: Rc<dyn PhaseObserver>,
    diagnostics: PhaseDiagnostics,
    announced: Cell<bool>,
    profiling_started: Cell<usize>,
}

impl PhaseDiagnosticsObserver {
    /// Bind a delegate and explicitly choose aggregate or shard diagnostics.
    pub fn new(inner: Rc<dyn PhaseObserver>, diagnostics: PhaseDiagnostics) -> Self {
        Self {
            inner,
            diagnostics,
            announced: Cell::new(false),
            profiling_started: Cell::new(0),
        }
    }
}

impl PhaseObserver for PhaseDiagnosticsObserver {
    fn on_phase_start(&self, config: &PhaseConfig, stats: PhaseStats) {
        if self.diagnostics == PhaseDiagnostics::Aggregate && !self.announced.replace(true) {
            aiperf_core::oracle_log!(
                aiperf_core::model::report::oracle_log::system::NativeExecutionStarted
            );
            if aiperf_core::model::distributed::ModuloWorkerGroupPartition::from_env().is_none() {
                use aiperf_core::model::report::oracle_log::system::SystemStage;
                use aiperf_core::model::report::oracle_log::system::SystemStateChanged;
                aiperf_core::oracle_log!(SystemStateChanged {
                    previous: SystemStage::Ready,
                    current: SystemStage::Profiling,
                });
            }
            aiperf_core::oracle_log!(SystemProfiling);
            if aiperf_core::model::distributed::ModuloWorkerGroupPartition::from_env().is_none() {
                aiperf_core::oracle_log!(
                    aiperf_core::model::report::oracle_log::system::WaitingForNativeResults
                );
            }
        }
        let profiling_index = (config.kind == PhaseKind::Profiling).then(|| {
            let index = self.profiling_started.get();
            self.profiling_started.set(index + 1);
            index
        });
        if let Some(arrival) = &config.arrival {
            phase_diagnostic!(
                self.diagnostics,
                IntervalGeneratorCreated {
                    pattern: arrival.pattern,
                    rate: arrival.rate,
                    smoothness: arrival.smoothness,
                }
            );
        }
        phase_diagnostic!(
            self.diagnostics,
            phase_started_event(&stats, profiling_index)
        );
        self.inner.on_phase_start(config, stats);
    }

    fn wants_live_counters(&self) -> bool {
        self.inner.wants_live_counters()
    }

    fn on_live_counters(
        &self,
        phase_index: usize,
        counters: std::sync::Arc<crate::timing::PhaseLiveCounters>,
    ) {
        self.inner.on_live_counters(phase_index, counters);
    }

    fn on_progress(&self, stats: PhaseStats) {
        self.inner.on_progress(stats);
    }

    fn on_sending_complete(&self, stats: PhaseStats) {
        phase_diagnostic!(self.diagnostics, phase_sending_complete_event(&stats));
        if stats.kind == PhaseKind::Profiling {
            phase_diagnostic!(
                self.diagnostics,
                RequestsSent {
                    sent: stats.final_requests_sent.unwrap_or(stats.requests_sent),
                }
            );
        }
        self.inner.on_sending_complete(stats);
    }

    fn on_phase_complete(&self, stats: PhaseStats, branch_stats: Option<PhaseBranchStats>) {
        phase_diagnostic!(self.diagnostics, phase_complete_event(&stats));
        if stats.kind == PhaseKind::Profiling {
            // The native capture takes each request's record as it returns,
            // in-process, so the oracle's cross-process backlog (records still
            // in flight to its records manager) is always empty here.
            let completed = stats
                .final_requests_completed
                .unwrap_or(stats.requests_completed);
            phase_diagnostic!(
                self.diagnostics,
                RequestsCompleted {
                    processed: completed,
                    completed,
                }
            );
        }
        self.inner.on_phase_complete(stats, branch_stats);
    }

    fn on_phases_complete(&self, stats: Vec<PhaseStats>) {
        phase_diagnostic!(self.diagnostics, AllCreditsCompleted);
        self.inner.on_phases_complete(stats);
    }
}

/// Low-rate lifecycle signal from one shard to its diagnostic owner.
#[derive(Clone, Debug)]
pub enum ShardPhaseDiagnosticsEvent {
    Start {
        shard_id: usize,
        config: PhaseConfig,
        stats: PhaseStats,
    },
    SendingComplete {
        shard_id: usize,
        stats: PhaseStats,
    },
    Complete {
        shard_id: usize,
        stats: PhaseStats,
        branch_stats: Option<PhaseBranchStats>,
    },
}

/// Forward ordinary observation while sending only lifecycle edges across threads.
///
/// The channel receives three events per phase per shard, never request/token
/// progress. Its backlog is bounded by the resolved phase program and workers.
pub struct ShardPhaseDiagnosticsObserver {
    shard_id: usize,
    tx: tokio::sync::mpsc::UnboundedSender<ShardPhaseDiagnosticsEvent>,
    inner: Rc<dyn PhaseObserver>,
}

impl ShardPhaseDiagnosticsObserver {
    /// Bind one worker's lifecycle channel without replacing its delegate.
    pub fn new(
        shard_id: usize,
        tx: tokio::sync::mpsc::UnboundedSender<ShardPhaseDiagnosticsEvent>,
        inner: Rc<dyn PhaseObserver>,
    ) -> Self {
        Self {
            shard_id,
            tx,
            inner,
        }
    }
}

impl PhaseObserver for ShardPhaseDiagnosticsObserver {
    fn on_phase_start(&self, config: &PhaseConfig, stats: PhaseStats) {
        self.inner.on_phase_start(config, stats.clone());
        let _ = self.tx.send(ShardPhaseDiagnosticsEvent::Start {
            shard_id: self.shard_id,
            config: config.clone(),
            stats,
        });
    }
    fn on_progress(&self, stats: PhaseStats) {
        self.inner.on_progress(stats);
    }
    fn on_sending_complete(&self, stats: PhaseStats) {
        self.inner.on_sending_complete(stats.clone());
        let _ = self.tx.send(ShardPhaseDiagnosticsEvent::SendingComplete {
            shard_id: self.shard_id,
            stats,
        });
    }
    fn on_phase_complete(&self, stats: PhaseStats, branch_stats: Option<PhaseBranchStats>) {
        self.inner
            .on_phase_complete(stats.clone(), branch_stats.clone());
        let _ = self.tx.send(ShardPhaseDiagnosticsEvent::Complete {
            shard_id: self.shard_id,
            stats,
            branch_stats,
        });
    }
    fn on_phases_complete(&self, stats: Vec<PhaseStats>) {
        self.inner.on_phases_complete(stats);
    }
    fn wants_live_counters(&self) -> bool {
        self.inner.wants_live_counters()
    }
    fn on_live_counters(
        &self,
        phase_index: usize,
        counters: std::sync::Arc<crate::timing::PhaseLiveCounters>,
    ) {
        self.inner.on_live_counters(phase_index, counters);
    }
}

/// The phase's oracle identity: `Phase {name} ({kind})`.
fn phase_identity(stats: &PhaseStats) -> PhaseIdentity<'_> {
    PhaseIdentity {
        name: &stats.phase_id,
        kind: stats.kind.as_str(),
    }
}

/// The oracle runner's phase-start notice over a phase's stats.
fn phase_started_event(stats: &PhaseStats, profiling_index: Option<usize>) -> PhaseStarted<'_> {
    PhaseStarted {
        phase: phase_identity(stats),
        phase_index: stats.phase_index,
        profiling_index,
        total_expected_requests: stats.total_expected_requests,
        // The authored seconds were rounded to whole nanoseconds; dividing
        // back is correctly rounded, so any authored value with at most nine
        // decimals recovers the oracle's `expected_duration_sec` float
        // exactly.
        expected_duration_s: stats
            .expected_duration_ns
            .map(|duration_ns| duration_ns as f64 / 1e9),
        expected_num_sessions: stats.expected_num_sessions,
    }
}

/// The oracle runner's sending-complete notice over a phase's stats.
fn phase_sending_complete_event(stats: &PhaseStats) -> PhaseSendingComplete<'_> {
    PhaseSendingComplete {
        phase: phase_identity(stats),
        requests_sent: stats.requests_sent,
        requests_completed: stats.requests_completed,
        in_flight_requests: stats.in_flight_requests,
        sent_sessions: stats.sent_sessions,
        completed_sessions: stats.completed_sessions,
        timeout_triggered: stats.timeout_triggered,
    }
}

/// The oracle runner's phase-complete notice over a phase's final stats.
fn phase_complete_event(stats: &PhaseStats) -> PhaseComplete<'_> {
    let elapsed_s = match (stats.start_ns, stats.requests_end_ns) {
        (Some(start), Some(end)) => (end - start) as f64 / 1e9,
        _ => 0.0,
    };
    PhaseComplete {
        phase: phase_identity(stats),
        completed: stats
            .final_requests_completed
            .unwrap_or(stats.requests_completed),
        cancelled: stats
            .final_requests_cancelled
            .unwrap_or(stats.requests_cancelled),
        errors: stats.final_request_errors.unwrap_or(stats.request_errors),
        sent_sessions: stats.final_sent_sessions,
        completed_sessions: stats.final_completed_sessions.unwrap_or(0),
        cancelled_sessions: stats.final_cancelled_sessions.unwrap_or(0),
        sessions_ended_on_truncation: stats.sessions_ended_on_truncation,
        turns_skipped_on_truncation: stats.turns_skipped_on_truncation,
        elapsed_s,
        grace_period_timeout: stats.grace_period_timeout_triggered,
        was_cancelled: stats.was_cancelled,
    }
}

struct ScheduledPhaseExecutionFactory {
    clock: Rc<dyn aiperf_core::clock::Clock>,
    native_results: &'static dyn NativeReportObserverFactory,
    dispatcher: Rc<dyn TurnDispatcher>,
    /// The run's single credit-return reader, shared by every phase so
    /// overlapping (seamless) phases never read the dispatcher's one return
    /// stream concurrently.
    credit_returns: Rc<CreditReturnDemux>,
    plans: RefCell<BTreeMap<String, ScheduledPhasePlan>>,
    reports: Rc<RefCell<Vec<(String, PendingScheduledPhaseReport)>>>,
    runtimes: RefCell<Vec<Rc<ScheduledRuntime>>>,
    defer_reports: bool,
    /// Native ledger sinks explicitly supplied by the prepared plans.
    capture_ledgers: RefCell<Vec<Rc<dyn crate::scheduling::ledger_facts::LedgerSink>>>,
}

impl ScheduledPhaseExecutionFactory {
    async fn finalize_terminal_processing(&self) -> TerminalProcessingOutcome {
        let runtimes = self.runtimes.borrow().clone();
        let mut merged = TerminalProcessingOutcome::default();
        for runtime in &runtimes {
            // No `?`: every phase must be joined even after one reports a
            // fault, or a later phase's processors are never awaited at all.
            merged.absorb(runtime.finalize_terminal_processing().await);
        }
        // Every phase has drained and joined: release the ledger's closure
        // barrier so its owner can close the stream.
        for runtime in &runtimes {
            runtime.release_capture_ledger();
        }
        self.capture_ledgers.borrow_mut().clear();
        merged
    }
}

/// Inputs for one phase's runtime construction.
///
/// Borrowed rather than owned where the current inline body borrows, so the
/// default implementation performs the same moves in the same order.
pub struct PhaseRuntimeBuildRequest<'a> {
    /// The pipeline clock.
    pub clock: Rc<dyn aiperf_core::clock::Clock>,
    /// Native accumulation explicitly composed by the executing host.
    pub native_results: &'static dyn NativeReportObserverFactory,
    /// The pipeline's bound turn dispatcher.
    pub dispatcher: Rc<dyn TurnDispatcher>,
    /// The orchestrator's config for this phase.
    pub config: &'a PhaseConfig,
    /// The phase plan, consumed by construction.
    pub plan: ScheduledPhasePlan,
    /// Shared transport timeline origin for this phase.
    pub start_ns: i64,
    /// This phase's own boundary.
    pub phase_start_ns: i64,
    /// Per-phase dispatch tracker installed as the lifecycle observer.
    pub tracker: Rc<PhaseDispatchTracker>,
}

/// One phase's constructed runtime and the controls its finalization needs.
pub struct BuiltPhaseRuntime {
    #[cfg(any(test, feature = "test-util"))]
    pub sampler_witness: Option<crate::adaptive::SharedWindowSampler>,
    /// The constructed scheduled runtime.
    pub runtime: Rc<ScheduledRuntime>,
    /// The runtime's native measurement, finalized into the phase report.
    pub native_metrics: Rc<dyn NativeReportObserver>,
    /// The phase controller, possibly replaced by a runtime extension.
    pub controller: Rc<dyn ScheduledPhaseController>,
    /// The phase's workload.
    pub workload: Rc<dyn Workload>,
    /// Shared phase resources.
    pub resources: Rc<dyn ScheduledPhaseResources>,
    /// Ordered phase sidecars; finalization runs them before the terminal join.
    pub sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>>,
    /// Whether the phase waits for natural drain rather than stop enforcement.
    pub wait_for_natural_drain: bool,
}

/// Why a phase runtime could not be constructed.
///
/// Carries the same message the inline body puts into
/// `FailedScheduledPhaseExecution`, so the failure text is unchanged.
#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct PhaseRuntimeBuildError(String);

/// Construction seam for one scheduled phase's runtime.
///
/// The default implementation is the finite path: observers, the observer tee
/// collapse, the optional runtime extension, and the `ScheduledRuntime` with
/// its ancillary configuration. The trait exists so a
/// later streaming phase factory can override construction — for example to
/// install a terminal processing lane and its single drain owner — without
/// forking phase orchestration, credit dispatch, or finalization ordering. The
/// finite factory overrides nothing.
pub trait ScheduledPhaseRuntimeBuilder {
    /// Build one phase's runtime and finalization controls.
    fn build_phase_runtime(
        &self,
        request: PhaseRuntimeBuildRequest<'_>,
    ) -> Result<BuiltPhaseRuntime, PhaseRuntimeBuildError> {
        let PhaseRuntimeBuildRequest {
            clock,
            native_results,
            dispatcher,
            config,
            mut plan,
            start_ns,
            phase_start_ns,
            tracker,
        } = request;
        let mut controller = plan.controller.clone();
        let collector = Rc::new(CollectorObserver::new(
            plan.policy.needs_performance_records,
        ));
        let native_metrics = native_results.create(
            clock.clone(),
            start_ns,
            plan.metrics_config,
            plan.policy.needs_native_record_dimensions,
        );
        let mut delegates: Vec<Rc<dyn RequestObserver>> = Vec::with_capacity(
            usize::from(plan.policy.needs_performance_summary)
                + 1
                + plan.additional_observers.len(),
        );
        if plan.policy.needs_performance_summary {
            delegates.push(collector.clone());
        }
        delegates.push(native_metrics.clone());
        delegates.append(&mut plan.additional_observers);
        // The common offline phase has only native metrics. Avoid routing every
        // callback through a fan-out allocation and loop when there is no fan-out.
        let delegate: Rc<dyn RequestObserver> = match <[_; 1]>::try_from(delegates) {
            Ok([delegate]) => delegate,
            Err(delegates) => Rc::new(ObserverTee::new(delegates)),
        };
        #[cfg(any(test, feature = "test-util"))]
        let mut sampler_witness = None;
        let (observer, issuance_gate, extension_processors) =
            if let Some(extension) = plan.runtime_extension.take() {
                let extension = match extension.build(
                    clock.clone(),
                    start_ns,
                    phase_start_ns,
                    delegate,
                    controller,
                ) {
                    Ok(extension) => extension,
                    Err(error) => {
                        return Err(PhaseRuntimeBuildError(format!(
                            "building phase runtime extension: {error:#}"
                        )));
                    }
                };
                #[cfg(any(test, feature = "test-util"))]
                {
                    sampler_witness = extension.sampler_witness;
                }
                controller = extension.controller;
                (
                    extension.observer,
                    extension.issuance_gate,
                    extension.record_processors,
                )
            } else {
                (delegate, None, Vec::new())
            };
        let runtime = ScheduledRuntime::new(
            clock,
            start_ns,
            dispatcher,
            config.stop,
            plan.policy.is_stop_enforced,
            collector,
            native_metrics.clone(),
            observer,
            issuance_gate,
            plan.ancillary.phase,
        );
        if let Some(scope) = plan.identity_scope.take() {
            runtime.configure_identity_scope(scope).map_err(|error| {
                PhaseRuntimeBuildError(format!("configuring deterministic identity: {error:#}"))
            })?;
        }
        runtime.set_phase_start_ns(phase_start_ns);
        runtime.set_agent_request_reservation(plan.policy.needs_agent_request_reservation);
        runtime.set_parallel_report_reduction(plan.policy.needs_parallel_report_reduction);
        runtime.set_timing_record_capture(plan.policy.needs_timing_records);
        runtime.set_timing_record_identities(plan.policy.needs_timing_record_identities);
        runtime.set_local_measurement_discarded(plan.policy.is_local_measurement_discarded);
        runtime.set_credit_latency_enabled(plan.workload.has_credit_timestamps());
        runtime.set_turn_lifecycle_observer(tracker);
        for processor in plan.record_processors {
            runtime.add_record_processor(processor);
        }
        for processor in extension_processors {
            runtime.add_record_processor(processor);
        }
        runtime.configure_ancillary(
            plan.ancillary.cancellation_policy,
            plan.ancillary.url_selector,
        );
        if plan.policy.is_credit_dispatch_enabled
            && let Err(error) = runtime.enable_credit_dispatch()
        {
            return Err(PhaseRuntimeBuildError(format!("{error:#}")));
        }
        Ok(BuiltPhaseRuntime {
            #[cfg(any(test, feature = "test-util"))]
            sampler_witness,
            runtime,
            native_metrics,
            controller,
            workload: plan.workload,
            resources: plan.resources,
            sidecars: plan.sidecars,
            wait_for_natural_drain: !plan.policy.is_stop_enforced,
        })
    }
}

impl ScheduledPhaseRuntimeBuilder for ScheduledPhaseExecutionFactory {}

impl PhaseExecutionFactory for ScheduledPhaseExecutionFactory {
    fn create(&self, config: &PhaseConfig, context: PhaseContext) -> Rc<dyn PhaseExecution> {
        let Some(mut plan) = self.plans.borrow_mut().remove(&config.id) else {
            return Rc::new(MissingScheduledPhaseExecution {
                phase_id: config.id.clone(),
            });
        };
        plan.ancillary.phase = match config.kind {
            PhaseKind::Warmup => crate::timing::Phase::Warmup,
            PhaseKind::Profiling => crate::timing::Phase::Profiling,
        };
        context
            .progress()
            .configure_session_stats(plan.workload.session_stats_contract());
        let tracker = Rc::new(PhaseDispatchTracker::new(context));
        let phase_start_ns = self.clock.now_ns();
        // `plan` is moved into the request, so read its authored origin and native sink first.
        let start_ns = plan.start_ns.unwrap_or(phase_start_ns);
        let capture_ledger = plan.capture_ledger.clone();
        let built = match self.build_phase_runtime(PhaseRuntimeBuildRequest {
            clock: self.clock.clone(),
            native_results: self.native_results,
            dispatcher: self.dispatcher.clone(),
            config,
            plan,
            start_ns,
            phase_start_ns,
            tracker: tracker.clone(),
        }) {
            Ok(built) => built,
            Err(error) => {
                return Rc::new(FailedScheduledPhaseExecution {
                    phase_id: config.id.clone(),
                    error: error.to_string(),
                });
            }
        };
        if let Some(producer) = capture_ledger {
            let phase_kind = match config.kind {
                PhaseKind::Warmup => "warmup",
                PhaseKind::Profiling => "profiling",
            };
            if let Err(error) = built.runtime.attach_capture_ledger(
                config.phase_index,
                &config.id,
                phase_kind,
                producer,
            ) {
                return Rc::new(FailedScheduledPhaseExecution {
                    phase_id: config.id.clone(),
                    error: error.to_string(),
                });
            }
        }
        // Registration stays with the factory: `finalize_terminal_processing`
        // iterates it, and a builder override must not mutate factory state.
        self.runtimes.borrow_mut().push(built.runtime.clone());
        Rc::new(ScheduledPhaseExecution {
            phase_id: config.id.clone(),
            clock: self.clock.clone(),
            workload: built.workload,
            runtime: built.runtime,
            native_metrics: built.native_metrics,
            tracker,
            wait_for_natural_drain: built.wait_for_natural_drain,
            credit_returns: self.credit_returns.clone(),
            controller: built.controller,
            resources: built.resources,
            sidecars: built.sidecars,
            reports: self.reports.clone(),
            defer_report: self.defer_reports,
            finalized: Cell::new(false),
        })
    }

    fn cancel_all(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        let runtimes = self.runtimes.borrow().clone();
        let dispatcher = self.dispatcher.clone();
        Box::pin(async move {
            for runtime in runtimes {
                runtime.record_cancellation_intent(
                    crate::scheduling::ledger_facts::CancellationScope::Run,
                );
                runtime.scheduler().cancel_all();
                runtime.cancel_outstanding_credits();
            }
            // Run-wide teardown, unlike one phase's grace escalation, also
            // cancels the shared credit transport itself.
            if let Some(transport) = dispatcher.credit_transport() {
                transport.cancel_credits();
            }
            tokio::task::yield_now().await;
            Ok(())
        })
    }
}

struct FailedScheduledPhaseExecution {
    phase_id: String,
    error: String,
}

impl PhaseExecution for FailedScheduledPhaseExecution {
    fn configure(&self, _config: &PhaseConfig) -> Result<(), PhaseExecutionError> {
        Err(PhaseExecutionError::new(format!(
            "phase {:?}: {}",
            self.phase_id, self.error
        )))
    }

    fn execute(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        Box::pin(async { Ok(()) })
    }
}

struct MissingScheduledPhaseExecution {
    phase_id: String,
}

impl PhaseExecution for MissingScheduledPhaseExecution {
    fn configure(&self, _config: &PhaseConfig) -> Result<(), PhaseExecutionError> {
        Err(PhaseExecutionError::new(format!(
            "missing scheduled phase plan for {:?}",
            self.phase_id
        )))
    }

    fn execute(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        Box::pin(async { Ok(()) })
    }
}

struct ScheduledPhaseExecution {
    phase_id: String,
    clock: Rc<dyn aiperf_core::clock::Clock>,
    workload: Rc<dyn Workload>,
    runtime: Rc<ScheduledRuntime>,
    native_metrics: Rc<dyn NativeReportObserver>,
    tracker: Rc<PhaseDispatchTracker>,
    wait_for_natural_drain: bool,
    /// The run's single credit-return reader. A credit-dispatch phase attaches
    /// before routing its first credit and detaches at `finalize`, after the
    /// drain barrier that depends on it; the reader is shared, never per
    /// phase, so a seamless successor cannot consume this phase's returns.
    credit_returns: Rc<CreditReturnDemux>,
    controller: Rc<dyn ScheduledPhaseController>,
    resources: Rc<dyn ScheduledPhaseResources>,
    sidecars: Vec<Rc<dyn ScheduledPhaseSidecar>>,
    reports: Rc<RefCell<Vec<(String, PendingScheduledPhaseReport)>>>,
    defer_report: bool,
    finalized: Cell<bool>,
}

impl PhaseExecution for ScheduledPhaseExecution {
    fn configure(&self, config: &PhaseConfig) -> Result<(), PhaseExecutionError> {
        self.resources.configure(config).map_err(|error| {
            PhaseExecutionError::new(format!("configuring shared phase resources: {error:#}"))
        })
    }

    fn start_ramps(&self) -> Result<(), PhaseExecutionError> {
        let started_at_ns = self.tracker.context.started_at_ns().ok_or_else(|| {
            PhaseExecutionError::new("scheduled phase lifecycle has no start epoch")
        })?;
        self.runtime.set_phase_start_ns(started_at_ns);
        self.controller
            .start()
            .map_err(|error| PhaseExecutionError::new(format!("starting phase ramps: {error:#}")))
    }

    fn setup(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        let workload = self.workload.clone();
        let sidecars = self.sidecars.clone();
        let clock = self.clock.clone();
        Box::pin(async move {
            workload.setup().await.map_err(|error| {
                PhaseExecutionError::new(format!("setting up scheduled workload: {error:#}"))
            })?;
            start_phase_sidecars(&sidecars, clock.as_ref(), "scheduled").await
        })
    }

    fn execute(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        let workload = self.workload.clone();
        let runtime = self.runtime.clone();
        let wait_for_natural_drain = self.wait_for_natural_drain;
        let controller = self.controller.clone();
        // Attach to the run's credit-return reader before the first credit
        // can be routed. The attachment outlives this future on purpose: the
        // natural drain below and `finalize`'s barrier both wait on returns
        // only the reader delivers, so `finalize` owns detaching.
        if self.runtime.uses_credit_dispatch() {
            self.credit_returns.attach(self.runtime.clone());
        }
        Box::pin(async move {
            let execution = workload.execute(runtime.clone());
            let stop = controller.wait_until_stop();
            tokio::pin!(execution);
            tokio::pin!(stop);
            // Biased, completion first: preserve a ready workload's result.
            // An unbiased tie can choose the stop arm's `Ok(())` and discard a
            // completed workload's `Err`. This is a result-propagation rule,
            // not a pending-work preservation rule: request-rate execution
            // already cancels pending work and waits idle before returning,
            // and the phase runner cancels pending work at sending handoff.
            let result = tokio::select! {
                biased;
                result = &mut execution => result.map_err(|error| {
                    PhaseExecutionError::new(format!("scheduled workload: {error:#}"))
                }),
                () = &mut stop => {
                    runtime.scheduler().cancel_pending();
                    Ok(())
                }
            };
            if result.is_ok() && wait_for_natural_drain {
                // Authored/naturally exhausted workloads do not have a stop
                // counter that can publish the last-send edge. Their scheduler
                // is therefore the authoritative completion signal.
                runtime.scheduler().wait_idle().await;
            }
            // A workload continuation runs as a fire-and-forget scheduler task
            // and cannot return an error; a fatal one is recorded on the
            // runtime instead (the oracle raises the same failure out of its
            // credit-return callback into the phase's fatal-error sink).
            // Surface it here — after in-flight work has drained — so the
            // phase fails with the root cause.
            match (result, runtime.take_fatal_error()) {
                (Ok(()), Some(error)) => Err(PhaseExecutionError::new(format!(
                    "scheduled workload: {error:#}"
                ))),
                (result @ Err(_), Some(fatal)) => {
                    // The workload already failed on its own; keep the latched
                    // continuation root cause visible in diagnostics instead of
                    // discarding it.
                    tracing::debug!(
                        error = %format_args!("{fatal:#}"),
                        "scheduled workload also latched a fatal continuation error"
                    );
                    result
                }
                (result, _) => result,
            }
        })
    }

    fn sending_sealed(&self) -> Result<(), PhaseExecutionError> {
        self.workload.sending_sealed().map_err(|error| {
            PhaseExecutionError::new(format!("sealing scheduled source production: {error:#}"))
        })
    }

    fn stop_issuing(&self) {
        self.runtime.scheduler().cancel_pending();
    }

    fn cancel_pending(&self) {
        self.runtime.scheduler().cancel_pending();
        // The timing runner may already have aborted workload.execute. Its
        // strategy-owned cutoff bookkeeping must still run before wire drain.
        self.workload.on_sending_complete();
    }

    fn cancel_inflight(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        let runtime = self.runtime.clone();
        let tracker = self.tracker.clone();
        Box::pin(async move {
            runtime.record_cancellation_intent(
                crate::scheduling::ledger_facts::CancellationScope::Phase,
            );
            runtime.scheduler().cancel_all();
            // `cancel_all` aborts local futures; a credit is held by a worker
            // thread and has none, so it must be cancelled at the worker. Each
            // is still returned, so its slot and drain enrolment release
            // normally.
            runtime.cancel_outstanding_credits();
            tracker.cancel_active();
            tokio::task::yield_now().await;
            Ok(())
        })
    }

    fn release_stuck_slots(&self) -> ReleasedStuckSlots {
        let active = self.tracker.cancel_active();
        let cleanup = self.resources.release_stuck();
        ReleasedStuckSlots {
            session: cleanup.session,
            prefill: cleanup.prefill.saturating_add(active),
        }
    }

    fn stop_ramps(&self) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        let controller = self.controller.clone();
        Box::pin(async move {
            controller.stop().await.map_err(|error| {
                PhaseExecutionError::new(format!("stopping phase ramps: {error:#}"))
            })
        })
    }

    fn finalize(&self, phase_succeeded: bool) -> LocalPhaseFuture<Result<(), PhaseExecutionError>> {
        if self.finalized.replace(true) {
            return Box::pin(async { Ok(()) });
        }
        let phase_id = self.phase_id.clone();
        let strategy = self.workload.name();
        let snapshot = self.workload.user_control_snapshot();
        let workload = self.workload.clone();
        let runtime = self.runtime.clone();
        let native_metrics = self.native_metrics.clone();
        let credit_returns = self.credit_returns.clone();
        let sidecars = self.sidecars.clone();
        let clock = self.clock.clone();
        let reports = self.reports.clone();
        let defer_report = self.defer_report;
        Box::pin(async move {
            // The drain barrier resolves only once every routed credit has been
            // returned AND settled, so this phase owns no outstanding credit by
            // the time it detaches from the run's reader.
            runtime.scheduler().wait_idle().await;
            // All measured work and credit callbacks have drained. Idempotent
            // auxiliary cancellation advances its epoch before sidecar teardown
            // can yield, so a pending watchdog cannot race the phase_end stamp.
            runtime.scheduler().cancel_pending();
            workload.on_phase_complete();
            let branch_stats = workload.branch_stats_snapshot();
            credit_returns.detach(&runtime);
            // execute may have been aborted at sending cutoff before a grace
            // callback latched its fatal error. Never turn that into success.
            let fatal = runtime.take_fatal_error();
            let sidecar_result = finish_phase_sidecars(
                &sidecars,
                clock.as_ref(),
                "scheduled",
                phase_succeeded && fatal.is_none(),
            )
            .await;
            if let Some(error) = fatal {
                if let Err(sidecar) = sidecar_result {
                    tracing::debug!(error = %sidecar, "sidecar cleanup also failed after fatal scheduled callback");
                }
                return Err(PhaseExecutionError::new(format!(
                    "scheduled workload: {error:#}"
                )));
            }
            sidecar_result?;
            let report = if defer_report {
                PendingScheduledPhaseReport::Deferred {
                    runtime,
                    native_metrics,
                    end_ns: clock.now_ns(),
                    strategy,
                    user_control: snapshot,
                    branch_stats,
                }
            } else {
                let mut report = finish_native_at(
                    &runtime,
                    native_metrics.as_ref(),
                    clock.now_ns(),
                    strategy,
                    snapshot,
                );
                report.branch_stats = branch_stats;
                PendingScheduledPhaseReport::Finalized(Box::new(report))
            };
            reports.borrow_mut().push((phase_id, report));
            Ok(())
        })
    }
}

#[derive(Clone, Copy)]
struct ActiveTurn {
    completes_session: bool,
    completes_root_session: bool,
    first_token_seen: bool,
}

pub struct PhaseDispatchTracker {
    context: PhaseContext,
    // Lifecycle updates address requests by UUID and cancellation only reduces
    // counts, so maintaining key order adds work without observable ordering.
    active: RefCell<FxHashMap<Uuid, ActiveTurn>>,
    // Present only for root-credit reporting. Retired owners release identities,
    // keeping this bounded by live physical trees rather than run length.
    root_sessions: Option<RefCell<FxHashSet<String>>>,
}

impl TurnLifecycleObserver for PhaseDispatchTracker {
    fn has_phase_ended(&self) -> bool {
        self.context.progress().all_sent() || !self.context.can_send_any()
    }

    fn can_send_child_turn(&self) -> bool {
        self.context.can_send_dag_child_turn()
    }

    fn on_issuance_finished(&self) {
        self.context.finish_issuance();
    }

    fn on_issue(&self, turn: &TurnToSend) -> bool {
        // A DAG child is admitted through the child gate — Python's
        // `can_send_child_turn`, the alias of `can_send_dag_child_turn` (oracle `30e1005d6`)
        // —
        // which skips the conditions that opt out of child gating
        // (`SessionCount`, `:163`, and the sending-complete `Lifecycle`, `:98`)
        // while cancellation (`DagLifecycle`, `:124`), request count and
        // duration still apply. A root or continuation turn takes the
        // unchanged `can_send_any` gate.
        let admitted = match turn.accounting {
            TurnAccounting::DagChild => self.can_send_child_turn(),
            TurnAccounting::Session | TurnAccounting::OwnedRoot => self.context.can_send_any(),
        };
        if !admitted {
            return false;
        }
        // A duplicate UUID is an invariant violation rather than a recoverable error.
        #[expect(
            clippy::expect_used,
            reason = "invariant: the phase runtime observes each accepted turn exactly once"
        )]
        self.start(turn)
            .expect("phase runtime must observe each accepted turn exactly once");
        true
    }

    fn on_first_token(&self, uuid: Uuid) {
        self.first_token(uuid);
    }

    fn on_terminal(&self, credit: &IssuedCredit, outcome: &TurnDispatchOutcome) {
        self.finish(credit.turn_uuid, outcome.terminal);
    }

    fn on_session_opened(&self) {
        // Bracket the session as branch work so phase completion (all-returned,
        // the cancel-drain wait, and the completed-count freeze) waits for its
        // retirement even when the session ends after its last request return.
        self.context.begin_branch_work();
    }

    fn on_root_session_started(&self, session_id: &str) {
        self.start_root_session(session_id);
    }

    fn on_conversation_ended_on_truncation(&self, skipped_turns: u64) {
        // The kernel counter already released the unsent turns; this mirror
        // keeps the phase snapshot's reservation and truncation counts equal to
        // it. A fault means the two counters disagree — log it rather than
        // silently keeping a wrong reservation.
        let progress = self.context.progress();
        if let Err(error) = progress.end_session_early(skipped_turns) {
            tracing::error!(
                error = %error,
                skipped_turns,
                "truncation end could not release the phase session-turn reservation"
            );
            return;
        }
        // The truncated turn's own return was not a session terminal (it is not
        // the authored final turn), so the ended conversation is closed here.
        // Without this, `sent_sessions` would permanently exceed
        // `completed + cancelled` and live session progress would stall below
        // 100% on a run that finished.
        progress.record_session_terminal(false);
    }

    fn on_tree_owner_admitted(&self, remaining_root_turns: u64) -> Result<(), PhaseProgressError> {
        self.context.admit_tree_owner(remaining_root_turns)?;
        self.context.begin_branch_work();
        Ok(())
    }

    fn on_tree_owner_retired(
        &self,
        retirement: &SessionRetirement<'_>,
    ) -> Result<RetireOutcome, RetireError> {
        let outcome = self.finish_session_retirement(self.context.retire_tree_owner(retirement));
        if let Some(roots) = &self.root_sessions {
            roots.borrow_mut().remove(retirement.session_id);
        }
        outcome
    }

    fn on_owner_session_opened(&self) -> Result<(), PhaseProgressError> {
        self.context.open_owner_session()
    }

    fn on_retry_reserved(&self) -> Result<(), PhaseProgressError> {
        self.context.reserve_session_turn()
    }

    fn on_retry_released(&self) -> Result<(), PhaseProgressError> {
        self.context.release_session_turn()
    }

    fn on_owner_session_retired(
        &self,
        retirement: &SessionRetirement<'_>,
    ) -> Result<RetireOutcome, RetireError> {
        self.retire_tracked_session(retirement, true)
    }

    fn on_session_retired(
        &self,
        retirement: &SessionRetirement<'_>,
    ) -> Result<RetireOutcome, RetireError> {
        self.retire_tracked_session(retirement, false)
    }
}

impl PhaseDispatchTracker {
    fn retire_tracked_session(
        &self,
        retirement: &SessionRetirement<'_>,
        is_owner_managed: bool,
    ) -> Result<RetireOutcome, RetireError> {
        let outcome = if is_owner_managed {
            self.context.retire_owner_session(retirement)
        } else {
            self.context.retire_session(retirement)
        };
        self.finish_session_retirement(outcome)
    }

    fn finish_session_retirement(
        &self,
        outcome: Result<RetireOutcome, RetireError>,
    ) -> Result<RetireOutcome, RetireError> {
        // Close the bracket even when counter retirement reports an error.
        let finished = self.context.finish_branch_work();
        match (outcome, finished) {
            (Err(error), _) => Err(error),
            // Branch-work underflow is `finish_branch_work`'s only failure.
            (Ok(_), Err(_)) => Err(RetireError::BranchWorkUnderflow),
            (Ok(outcome), Ok(_)) => Ok(outcome),
        }
    }
}

impl PhaseDispatchTracker {
    pub fn new(context: PhaseContext) -> Self {
        let root_sessions = context
            .progress()
            .snapshot()
            .root_credit_sessions
            .is_some()
            .then(|| RefCell::new(FxHashSet::default()));
        Self {
            context,
            active: RefCell::new(FxHashMap::default()),
            root_sessions,
        }
    }

    fn start_root_session(&self, session_id: &str) {
        if let Some(roots) = &self.root_sessions {
            // Probe with the borrowed id first: a repeat owned-root turn must
            // not allocate a key that `insert` would immediately drop.
            let mut roots = roots.borrow_mut();
            if !roots.contains(session_id) {
                roots.insert(session_id.to_owned());
                self.context.progress().record_root_session_start();
            }
        }
    }

    fn start(&self, turn: &TurnToSend) -> Result<()> {
        // One hash lookup and one borrow for the whole turn: probe and insert
        // through a single `entry` guard instead of hashing the uuid twice.
        let mut active = self.active.borrow_mut();
        let std::collections::hash_map::Entry::Vacant(slot) = active.entry(turn.uuid) else {
            return Err(anyhow!("duplicate active phase request {}", turn.uuid));
        };
        match turn.accounting {
            // A DAG child acquires no session slot of its own (Python computes
            // `needs_session_slot = is_session_start and not is_child`, oracle `30e1005d6`),
            // recorded
            // as `PhaseSend::dag_child()`. Python's counter never refuses a
            // child — children dispatch while the DAG drains, after the
            // strategy loop's sending-complete — so the child records through
            // the freeze-tolerant arm, not the root path's `SentAfterFreeze`.
            TurnAccounting::DagChild => {
                self.context
                    .record_dag_child_sent_with_eligibility(turn.generate != Some(false));
            }
            TurnAccounting::OwnedRoot => {
                // Before record_sent can freeze the last credit's sent snapshot.
                self.start_root_session(&turn.x_correlation_id);
                self.context
                    .record_sent_with_eligibility(
                        PhaseSend::root_continuation(),
                        turn.generate != Some(false),
                    )
                    .map_err(|error| anyhow!(error))?;
            }
            TurnAccounting::Session => {
                self.context
                    .record_sent_with_eligibility(
                        PhaseSend {
                            is_root: true,
                            starts_session: turn.turn_index == 0,
                            planned_session_turns: if turn.turn_index == 0 {
                                turn.num_turns as u64
                            } else {
                                0
                            },
                        },
                        turn.generate != Some(false),
                    )
                    .map_err(|error| anyhow!(error))?;
            }
        }
        slot.insert(ActiveTurn {
            // A child's final turn never closes its session (Python's
            // `increment_returned`: `if is_final_turn and not is_child:`):
            // its return bumps only the request-level counters.
            completes_session: turn.accounting == TurnAccounting::Session && turn.is_final_turn(),
            completes_root_session: self.root_sessions.is_some()
                && turn.accounting == TurnAccounting::OwnedRoot
                && turn.is_final_turn(),
            first_token_seen: false,
        });
        Ok(())
    }

    fn first_token(&self, uuid: Uuid) {
        if let Some(active) = self.active.borrow_mut().get_mut(&uuid)
            && !active.first_token_seen
        {
            active.first_token_seen = true;
            self.context.record_first_token();
        }
    }

    fn finish(&self, uuid: Uuid, terminal: ReplayTerminalStatus) {
        let Some(active) = self.active.borrow_mut().remove(&uuid) else {
            return;
        };
        if active.completes_root_session {
            self.context
                .progress()
                .record_root_session_return(terminal == ReplayTerminalStatus::Canceled);
        }
        self.context.record_returned(PhaseReturn {
            completes_session: active.completes_session,
            cancelled: terminal == ReplayTerminalStatus::Canceled,
            errored: matches!(
                terminal,
                ReplayTerminalStatus::Failed | ReplayTerminalStatus::Rejected
            ),
            releases_prefill: !active.first_token_seen,
        });
    }

    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn finish_for_probe(&self, uuid: Uuid, terminal: ReplayTerminalStatus) {
        self.finish(uuid, terminal);
    }

    fn cancel_active(&self) -> u64 {
        let active = std::mem::take(&mut *self.active.borrow_mut());
        let count = active.len() as u64;
        for (_, active) in active {
            if active.completes_root_session {
                self.context.progress().record_root_session_return(true);
            }
            self.context.record_returned(PhaseReturn {
                completes_session: active.completes_session,
                cancelled: true,
                releases_prefill: !active.first_token_seen,
                ..PhaseReturn::default()
            });
        }
        count
    }
}

/// Caller-owned inputs to the actual finite phase-runtime constructor.
#[cfg(any(test, feature = "test-util"))]
pub struct PhaseRuntimeProbeRequest<'a> {
    /// Original pipeline clock.
    pub clock: Rc<dyn aiperf_core::clock::Clock>,
    /// Native accumulation composed by the probe caller.
    pub native_results: &'static dyn NativeReportObserverFactory,
    /// Original bound dispatcher.
    pub dispatcher: Rc<dyn TurnDispatcher>,
    /// Original phase configuration.
    pub config: &'a PhaseConfig,
    /// Original consumed phase plan.
    pub plan: ScheduledPhasePlan,
    /// Original transport origin.
    pub start_ns: i64,
    /// Original phase boundary.
    pub phase_start_ns: i64,
    /// Original phase context retained by the dispatch tracker.
    pub context: crate::timing::PhaseContext,
}

/// Retains the complete actual constructed phase and its finalization controls.
#[cfg(any(test, feature = "test-util"))]
pub struct BuiltPhaseRuntimeProbe(BuiltPhaseRuntime);

#[cfg(any(test, feature = "test-util"))]
impl BuiltPhaseRuntimeProbe {
    /// Clone the original constructed runtime handle.
    pub fn runtime(&self) -> Rc<ScheduledRuntime> {
        self.0.runtime.clone()
    }

    /// Clone the exact sampler installed by the production runtime extension.
    pub fn sampler_witness(&self) -> Option<crate::adaptive::SharedWindowSampler> {
        self.0.sampler_witness.clone()
    }
}

/// Construct the actual finite phase runtime without supplying scenario policy.
#[cfg(any(test, feature = "test-util"))]
pub fn build_phase_runtime_for_probe(
    request: PhaseRuntimeProbeRequest<'_>,
) -> Result<BuiltPhaseRuntimeProbe> {
    struct FiniteBuilder;
    impl ScheduledPhaseRuntimeBuilder for FiniteBuilder {}
    FiniteBuilder
        .build_phase_runtime(PhaseRuntimeBuildRequest {
            clock: request.clock,
            native_results: request.native_results,
            dispatcher: request.dispatcher,
            config: request.config,
            plan: request.plan,
            start_ns: request.start_ns,
            phase_start_ns: request.phase_start_ns,
            tracker: Rc::new(PhaseDispatchTracker::new(request.context)),
        })
        .map(BuiltPhaseRuntimeProbe)
        .map_err(Into::into)
}

#[cfg(test)]
mod agentic_session_stats_tests;
#[cfg(test)]
mod branch_stats_carrier_tests;
#[cfg(test)]
mod diagnostics_tests;
#[cfg(test)]
mod execution_tests;
#[cfg(test)]
mod test_support;
