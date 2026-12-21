// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native scheduled diagnostics and results-backed convenience constructors.

use std::collections::BTreeMap;
use std::rc::Rc;

use aiperf_core::model::exchange::dispatch::TurnRecordProcessor;
use aiperf_core::model::report::oracle_log::phase::PhaseEventWaitStarted;
use aiperf_core::model::report::oracle_log::phase::PhaseEventWaitTimedOut;
use aiperf_core::model::report::oracle_log::phase::PhaseWait;
use aiperf_core::model::report::oracle_log::phase::PhaseWaitEvent;
use aiperf_workloads::scheduled_phase::runtime::PhaseDiagnostics;
use aiperf_workloads::scheduled_phase::runtime::PhaseDiagnosticsObserver;
use aiperf_workloads::scheduled_phase::runtime::ScheduledPhasePlan;
use aiperf_workloads::scheduled_phase::runtime::ShardPhaseDiagnosticsEvent;
use aiperf_workloads::scheduled_phase::runtime::run_scheduled_phases;
use aiperf_workloads::scheduling::scheduled::ScheduledAncillaryPolicies;
use aiperf_workloads::scheduling::scheduled::ScheduledRunReport;
use aiperf_workloads::scheduling::scheduled::TurnDispatcher;
use aiperf_workloads::scheduling::scheduled::Workload;
use aiperf_workloads::timing::NoopPhaseObserver;
use aiperf_workloads::timing::PhaseConfig;
use aiperf_workloads::timing::PhaseKind;
use aiperf_workloads::timing::PhaseObserver;
use aiperf_workloads::timing::PhaseStats;
use aiperf_workloads::timing::StopConfig;
use aiperf_workloads::timing::oracle_seconds_left;
use aiperf_workloads::timing::{ClockPhaseOrchestrator, GracePeriod, PhaseBranchStats};
use anyhow::{Result, anyhow};

struct ShardDiagnosticPhase {
    snapshots: Vec<Option<(PhaseStats, i64)>>,
    branches: Vec<Option<PhaseBranchStats>>,
    emitted_rank: u8,
    terminal: Option<PhaseStats>,
    /// The aggregate return-wait deadline logged at sending completion.
    returns_timeout_s: Option<f64>,
}

/// Coordinator-owned aggregate lifecycle diagnostics, independent of live metrics.
///
/// `configs` are the unsliced phase program. Raw snapshots retain phase-specific
/// counts: cumulative run heartbeats cannot distinguish warmup from profiling.
pub struct ShardedPhaseDiagnostics {
    configs: Vec<PhaseConfig>,
    phases: BTreeMap<(usize, String), ShardDiagnosticPhase>,
    observer: PhaseDiagnosticsObserver,
    regressions: crate::capture::live_streaming::CounterRegressionTracker,
    is_initialized: bool,
    is_finished: bool,
}

impl ShardedPhaseDiagnostics {
    /// Bind the full participant count and unsliced, ordered phase program.
    pub fn new(workers: usize, mut configs: Vec<PhaseConfig>) -> Self {
        let mut phases = BTreeMap::new();
        for (index, config) in configs.iter_mut().enumerate() {
            config.phase_index = index;
            phases.insert(
                (index, config.id.clone()),
                ShardDiagnosticPhase {
                    snapshots: vec![None; workers],
                    branches: vec![None; workers],
                    emitted_rank: 0,
                    terminal: None,
                    returns_timeout_s: None,
                },
            );
        }
        Self {
            configs,
            phases,
            observer: PhaseDiagnosticsObserver::new(
                Rc::new(NoopPhaseObserver),
                PhaseDiagnostics::Aggregate,
            ),
            regressions: crate::capture::live_streaming::CounterRegressionTracker::default(),
            is_initialized: false,
            is_finished: false,
        }
    }

    #[cfg(test)]
    fn new_with_phase_observer(
        workers: usize,
        configs: Vec<PhaseConfig>,
        delegate: Rc<dyn PhaseObserver>,
    ) -> Self {
        let mut diagnostics = Self::new(workers, configs);
        diagnostics.observer = PhaseDiagnosticsObserver::new(delegate, PhaseDiagnostics::Aggregate);
        diagnostics
    }

    /// Accept an edge and emit each aggregate transition only after full coverage.
    pub fn observe(&mut self, event: ShardPhaseDiagnosticsEvent) {
        use {
            aiperf_workloads::timing::ClockPhaseRunner,
            aiperf_workloads::timing::PhaseCompletionReason, aiperf_workloads::timing::PhaseState,
        };
        if self.is_finished {
            return;
        }
        let (shard_id, mut stats, branches, state) = match event {
            ShardPhaseDiagnosticsEvent::Start {
                shard_id,
                config,
                stats,
            } => {
                if config.id != stats.phase_id || config.phase_index != stats.phase_index {
                    tracing::warn!(shard_id, "inconsistent shard diagnostic phase identity");
                    return;
                }
                (shard_id, stats, None, PhaseState::Started)
            }
            ShardPhaseDiagnosticsEvent::SendingComplete { shard_id, stats } => {
                (shard_id, stats, None, PhaseState::SendingComplete)
            }
            ShardPhaseDiagnosticsEvent::Complete {
                shard_id,
                stats,
                branch_stats,
            } => (shard_id, stats, branch_stats, PhaseState::Complete),
        };
        let key = (stats.phase_index, stats.phase_id.clone());
        let Some(phase) = self.phases.get_mut(&key) else {
            tracing::warn!(shard_id, phase_id = %stats.phase_id, "unknown shard diagnostic phase");
            return;
        };
        let Some(slot) = phase.snapshots.get_mut(shard_id) else {
            tracing::warn!(shard_id, "unknown shard in phase diagnostics");
            return;
        };
        if slot.as_ref().is_some_and(|(previous, _)| {
            diagnostic_state_rank(previous.state) > diagnostic_state_rank(state)
        }) {
            return;
        }
        stats.state = state;
        let observed_at_ns = stats
            .requests_end_ns
            .or(stats.sent_end_ns)
            .or(stats.start_ns)
            .unwrap_or(0);
        *slot = Some((stats.clone(), observed_at_ns));
        phase.branches[shard_id] = branches;
        if phase.snapshots.is_empty() || phase.snapshots.iter().any(Option::is_none) {
            return;
        }
        let (mut merged, _) = crate::capture::live_streaming::merge_phase_snapshots(
            &phase.snapshots,
            &stats,
            observed_at_ns,
            &mut self.regressions,
        );
        let rank = phase
            .snapshots
            .iter()
            .flatten()
            .map(|(stats, _)| diagnostic_state_rank(stats.state))
            .min()
            .unwrap_or(0);
        let config = &self.configs[key.0];
        merged.total_expected_requests = config.stop.total_expected_requests;
        merged.expected_num_sessions = config.stop.expected_num_sessions;
        merged.expected_duration_ns = config.stop.expected_duration_ns;
        merged.completion_reason = None;
        if !self.is_initialized {
            ClockPhaseOrchestrator::log_initialized_phases(&self.configs);
            self.is_initialized = true;
        }
        // Shard runners report their own bounded event waits at DEBUG; the
        // aggregate owns the oracle's INFO lines over the unsliced policy.
        let sending_event = PhaseWaitEvent {
            phase_kind: config.kind.as_str(),
            wait: PhaseWait::Sending,
        };
        let returned_event = PhaseWaitEvent {
            phase_kind: config.kind.as_str(),
            wait: PhaseWait::CreditsReturned,
        };
        let sending_timeout_s = config_seconds_left(config, false, 0);
        if rank >= 1 && phase.emitted_rank < 1 {
            merged.state = PhaseState::Started;
            self.observer.on_phase_start(config, merged.clone());
            if let Some(timeout) = sending_timeout_s.filter(|timeout| *timeout > 0.0) {
                aiperf_core::oracle_log!(PhaseEventWaitStarted {
                    event: sending_event,
                    timeout_s: timeout,
                });
            }
        }
        if rank >= 2 && phase.emitted_rank < 2 {
            merged.state = PhaseState::SendingComplete;
            if merged.timeout_triggered
                && let Some(timeout) = sending_timeout_s
            {
                aiperf_core::oracle_log!(PhaseEventWaitTimedOut {
                    event: sending_event,
                    timeout_s: timeout,
                });
            }
            self.observer.on_sending_complete(merged.clone());
            if merged.in_flight_requests > 0 {
                let elapsed_ns = merged
                    .sent_end_ns
                    .zip(merged.start_ns)
                    .map_or(0, |(end, start)| end.saturating_sub(start));
                phase.returns_timeout_s = config_seconds_left(config, true, elapsed_ns);
                if let Some(timeout) = phase.returns_timeout_s.filter(|timeout| *timeout > 0.0) {
                    aiperf_core::oracle_log!(PhaseEventWaitStarted {
                        event: returned_event,
                        timeout_s: timeout,
                    });
                }
            }
        }
        if rank == 3 && phase.emitted_rank < 3 {
            merged.state = PhaseState::Complete;
            // Stable escalation precedence, independent of shard id or delivery order.
            let reasons = phase
                .snapshots
                .iter()
                .flatten()
                .filter_map(|(stats, _)| stats.completion_reason)
                .collect::<Vec<_>>();
            merged.completion_reason = [
                PhaseCompletionReason::Failed,
                PhaseCompletionReason::Cancelled,
                PhaseCompletionReason::ForceCompleted,
                PhaseCompletionReason::GraceTimeout,
                PhaseCompletionReason::Completed,
            ]
            .into_iter()
            .find(|reason| reasons.contains(reason));
            let deadline_reason = [
                PhaseCompletionReason::ForceCompleted,
                PhaseCompletionReason::GraceTimeout,
            ]
            .into_iter()
            .find(|reason| reasons.contains(reason));
            if let Some(reason) = deadline_reason {
                ClockPhaseRunner::warn_if_no_request_completed(&merged, reason);
            }
            if merged.completion_reason == Some(PhaseCompletionReason::GraceTimeout)
                && let Some(timeout) = phase.returns_timeout_s
            {
                aiperf_core::oracle_log!(PhaseEventWaitTimedOut {
                    event: returned_event,
                    timeout_s: timeout,
                });
            }
            let branches = phase
                .branches
                .iter()
                .flatten()
                .cloned()
                .reduce(|mut merged, next| {
                    merged.pending_work = merged.pending_work.saturating_add(next.pending_work);
                    merged.started = merged.started.saturating_add(next.started);
                    merged.completed = merged.completed.saturating_add(next.completed);
                    merged.suppressed = merged.suppressed.saturating_add(next.suppressed);
                    merged
                });
            self.observer.on_phase_complete(merged.clone(), branches);
            phase.terminal = Some(merged);
        }
        phase.emitted_rank = rank;
    }

    /// Emit run completion once, after queued terminal edges have been drained.
    pub fn finish(&mut self) {
        if self.is_finished {
            return;
        }
        let observed = self
            .phases
            .values()
            .filter(|phase| phase.snapshots.iter().any(Option::is_some))
            .collect::<Vec<_>>();
        if observed.is_empty() || observed.iter().any(|phase| phase.terminal.is_none()) {
            return;
        }
        self.observer.on_phases_complete(
            observed
                .iter()
                .filter_map(|phase| phase.terminal.clone())
                .collect(),
        );
        self.is_finished = true;
    }
}

fn diagnostic_state_rank(state: aiperf_workloads::timing::PhaseState) -> u8 {
    match state {
        aiperf_workloads::timing::PhaseState::Created => 0,
        aiperf_workloads::timing::PhaseState::Started => 1,
        aiperf_workloads::timing::PhaseState::SendingComplete => 2,
        aiperf_workloads::timing::PhaseState::Complete => 3,
    }
}

/// Seconds left of a phase's authored deadline after `elapsed_ns`
/// ([`oracle_seconds_left`]); `None` without a duration.
fn config_seconds_left(config: &PhaseConfig, include_grace: bool, elapsed_ns: i64) -> Option<f64> {
    oracle_seconds_left(
        config.stop.expected_duration_ns?,
        config.grace_period,
        include_grace,
        elapsed_ns,
    )
}

/// Drive an already-prepared workload from `start_ns` to quiescence.
pub async fn run_scheduled_workload(
    workload: Rc<dyn Workload>,
    clock: Rc<dyn aiperf_core::clock::Clock>,
    start_ns: i64,
    dispatcher: Rc<dyn TurnDispatcher>,
    stop: StopConfig,
    enforce_stop: bool,
) -> Result<ScheduledRunReport> {
    run_scheduled_workload_with_ancillary(
        workload,
        clock,
        start_ns,
        dispatcher,
        stop,
        enforce_stop,
        ScheduledAncillaryPolicies::default(),
    )
    .await
}

/// Drive a prepared workload with cancellation and endpoint-selection policy.
#[allow(clippy::too_many_arguments)]
pub async fn run_scheduled_workload_with_ancillary(
    workload: Rc<dyn Workload>,
    clock: Rc<dyn aiperf_core::clock::Clock>,
    start_ns: i64,
    dispatcher: Rc<dyn TurnDispatcher>,
    stop: StopConfig,
    enforce_stop: bool,
    policies: ScheduledAncillaryPolicies,
) -> Result<ScheduledRunReport> {
    run_scheduled_workload_with_processors(
        workload,
        clock,
        start_ns,
        dispatcher,
        stop,
        enforce_stop,
        policies,
        Vec::new(),
    )
    .await
}

/// Drive a prepared workload through the normal pipeline with terminal processors.
#[allow(clippy::too_many_arguments)]
pub async fn run_scheduled_workload_with_processors(
    workload: Rc<dyn Workload>,
    clock: Rc<dyn aiperf_core::clock::Clock>,
    start_ns: i64,
    dispatcher: Rc<dyn TurnDispatcher>,
    stop: StopConfig,
    enforce_stop: bool,
    policies: ScheduledAncillaryPolicies,
    record_processors: Vec<Rc<dyn TurnRecordProcessor>>,
) -> Result<ScheduledRunReport> {
    let config = PhaseConfig::new("profiling", PhaseKind::Profiling, stop)
        // Single-phase callers drain admitted work; multi-phase callers
        // choose grace policy explicitly.
        .with_grace_period(GracePeriod::Infinite);
    let capture_ledger = crate::kernel::capture_ledger::scoped_producer().map(|producer| {
        Rc::new(producer) as Rc<dyn aiperf_workloads::scheduling::ledger_facts::LedgerSink>
    });
    let plan = ScheduledPhasePlan::new(config, workload, policies)
        .with_capture_ledger(capture_ledger)
        .with_enforce_stop(enforce_stop)
        .with_start_ns(start_ns)
        .with_record_processors(record_processors);
    let observer: Rc<dyn PhaseObserver> = Rc::new(NoopPhaseObserver);
    let mut result = run_scheduled_phases(
        vec![plan],
        clock,
        dispatcher,
        observer,
        aiperf_results::metrics::native_report_observer_factory(),
    )
    .await?;
    let phase = result
        .reports
        .pop()
        .ok_or_else(|| anyhow!("profiling phase completed without a scheduled report"))?;
    debug_assert!(result.reports.is_empty());
    Ok(phase.report)
}

#[cfg(test)]
#[path = "phase_runtime/agentic_idle_activity_tests.rs"]
mod agentic_idle_activity_tests;
#[cfg(test)]
#[path = "phase_runtime/prefix_cache_pipeline_tests.rs"]
mod prefix_cache_pipeline_tests;

#[cfg(test)]
mod tests;
