// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Runtime-owned reduction for one distributed worker group's live snapshot.

use std::collections::BTreeMap;
use std::sync::Arc;

#[cfg(test)]
use std::rc::Rc;

use parking_lot::Mutex;
use {
    aiperf_core::model::distributed::heartbeat::HeartbeatAccumulator,
    aiperf_core::model::distributed::heartbeat::HeartbeatCounters,
    aiperf_core::model::distributed::heartbeat::HeartbeatSaturation,
    aiperf_core::model::distributed::heartbeat::MetricsHeartbeat,
};
use {
    aiperf_core::protocol::runner_v2::PhaseCompletionReasonV2,
    aiperf_core::protocol::runner_v2::PhaseKindV2,
    aiperf_core::protocol::runner_v2::PhaseLifecycleStateV2,
};
use {
    aiperf_workloads::timing::PhaseCompletionReason, aiperf_workloads::timing::PhaseLiveCounters,
    aiperf_workloads::timing::PhaseState, aiperf_workloads::timing::PhaseStats,
};

use crate::kernel::heartbeat_lane;
use {
    crate::capture::execute::live_presentation::LiveTimeline,
    crate::capture::execute::live_presentation::RecordCounters,
    crate::capture::execute::live_presentation::phase_progress_stats,
};
use {
    crate::kernel::distributed_hooks::DistributedWorkerGroupLiveObservation,
    crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink,
    crate::kernel::distributed_hooks::DistributedWorkerGroupPhaseState,
};

/// Serializes tests that set the worker-group environment pair
/// (`WorkerGroupLiveObserver::from_env` reads it).
#[cfg(any(test, feature = "test-util"))]
pub static WORKER_GROUP_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Keep the live transport owned beyond phase completion, through artifact and
/// terminal delivery. Error/unwind paths request the same bounded sender close.
#[derive(Debug)]
pub(crate) struct WorkerGroupLiveDeliveryGuard(Option<Arc<dyn DistributedWorkerGroupLiveSink>>);

impl WorkerGroupLiveDeliveryGuard {
    /// Retain this run's optional transport until delivery completes.
    pub(crate) fn new(sink: Option<Arc<dyn DistributedWorkerGroupLiveSink>>) -> Self {
        Self(sink)
    }
}

impl Drop for WorkerGroupLiveDeliveryGuard {
    fn drop(&mut self) {
        if let Some(sink) = self.0.as_ref() {
            sink.finish_delivery();
        }
    }
}

/// Best-effort, whole-worker-group reduction attached to runtime live fanout.
///
/// It never performs transport work. The bounded distributed adapter owns
/// cadence and delivery. Runtime callbacks reduce local state only before
/// offering the newest observation to that adapter.
#[derive(Debug)]
pub struct WorkerGroupLiveObserver {
    sink: Arc<dyn DistributedWorkerGroupLiveSink>,
    timeline: LiveTimeline,
    run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities,
    state: Mutex<WorkerGroupLiveState>,
}

#[derive(Debug)]
struct WorkerGroupLiveState {
    accumulator: HeartbeatAccumulator,
    phases: BTreeMap<(u32, String), DistributedWorkerGroupPhaseState>,
    phase_counters: BTreeMap<(u32, String), HeartbeatCounters>,
    concurrency_limits: BTreeMap<(u32, String), u64>,
    record_counters: HeartbeatCounters,
    local_record_counters: HeartbeatCounters,
    local_phase_records: BTreeMap<usize, RecordCounters>,
    saturation: HeartbeatSaturation,
    last_heartbeat: MetricsHeartbeat,
    /// Per-phase folded record counters for the phase progress view.
    phase_records: BTreeMap<usize, RecordCounters>,
    current_phase: Option<usize>,
    /// Each phase's live counter mirror, current on every issue and return,
    /// unlike its `PhaseStats` (refreshed at the progress cadence). The
    /// heartbeat reads issued, returned, and in-flight counts from it so a
    /// group with requests outstanding never reads as idle.
    live_counters: BTreeMap<usize, Arc<PhaseLiveCounters>>,
    /// Latest cumulative partitions; only the coordinator's channel drain updates these.
    processors: BTreeMap<usize, (MetricsHeartbeat, BTreeMap<usize, RecordCounters>)>,
}

impl Default for WorkerGroupLiveState {
    fn default() -> Self {
        let accumulator = HeartbeatAccumulator::new();
        let last_heartbeat = accumulator.snapshot(
            0,
            HeartbeatCounters::default(),
            HeartbeatSaturation::default(),
        );
        Self {
            accumulator,
            phases: BTreeMap::new(),
            phase_counters: BTreeMap::new(),
            concurrency_limits: BTreeMap::new(),
            record_counters: HeartbeatCounters::default(),
            local_record_counters: HeartbeatCounters::default(),
            local_phase_records: BTreeMap::new(),
            saturation: HeartbeatSaturation::default(),
            last_heartbeat,
            phase_records: BTreeMap::new(),
            current_phase: None,
            live_counters: BTreeMap::new(),
            processors: BTreeMap::new(),
        }
    }
}

impl WorkerGroupLiveObserver {
    /// Test-only: production threads the one worker-group session (created by
    /// the execute dispatcher) into each consumer instead of constructing
    /// observers from the environment at multiple sites.
    #[cfg(test)]
    pub fn from_env(
        hooks: Option<&dyn crate::kernel::distributed_hooks::DistributedExecutionHooks>,
        benchmark_id: &str,
        timeline: LiveTimeline,
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities,
    ) -> anyhow::Result<Option<Arc<Self>>> {
        Ok(worker_group_live_sink_from_env(hooks, benchmark_id)?
            .map(|sink| Self::new(sink, timeline, run_capabilities)))
    }

    /// An observer whose phase progress timestamps project through `timeline`.
    pub fn new(
        sink: Arc<dyn DistributedWorkerGroupLiveSink>,
        timeline: LiveTimeline,
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities,
    ) -> Arc<Self> {
        Arc::new(Self {
            sink,
            timeline,
            run_capabilities,
            state: Mutex::new(WorkerGroupLiveState::default()),
        })
    }

    /// The distributed sink this observer offers to.
    pub fn sink(&self) -> Arc<dyn DistributedWorkerGroupLiveSink> {
        self.sink.clone()
    }

    pub fn observe_record(
        &self,
        ingest: &aiperf_core::model::metrics::RecordIngest,
        execution_phase_index: Option<usize>,
        observed_at_ns: i64,
        clock_now_ns: i64,
    ) {
        let mut state = self.state.lock();
        if let Some(phase_index) = execution_phase_index {
            state
                .local_phase_records
                .entry(phase_index)
                .or_default()
                .observe(ingest);
            let records = state.phase_records.entry(phase_index).or_default();
            records.observe(ingest);
            let records = *records;
            for ((index, _), phase) in state
                .phases
                .range_mut((phase_index as u32, String::new())..)
            {
                if *index as usize != phase_index {
                    break;
                }
                if let Some(progress) = &mut phase.progress {
                    progress.success_records = records.success;
                    progress.error_records = records.error;
                    super::live_presentation::derive_progress_rates(
                        progress,
                        self.timeline.wall_ns(clock_now_ns),
                    );
                }
            }
        }
        if !heartbeat_lane::observe_counters(&mut state.record_counters, ingest) {
            return;
        }
        heartbeat_lane::observe_counters(&mut state.local_record_counters, ingest);
        let _ =
            heartbeat_lane::observe_ingest(&mut state.accumulator, ingest, self.run_capabilities);
        refresh_counters(&mut state);
        let phases = state.phases.values().cloned().collect();
        // The sink's cadence decides whether this record's observation is
        // published at all, so materializing the heartbeat — three t-digest
        // clones — is deferred until it is. A dropped offer still pays the
        // counter folds above and the phase-table clone below: the trait takes
        // the phases by value and the adapter's drain consumes them even when
        // the cadence drops the observation.
        //
        // The state lock is deliberately held across `offer`, because the
        // closure needs `&mut state`. `offer` is synchronous with no `.await`,
        // and nothing it calls re-enters this observer.
        let records_folded = profiling_records_folded(&state);
        self.sink
            .offer(observed_at_ns, phases, records_folded, &mut || {
                materialize_heartbeat(&mut state, observed_at_ns);
                state.last_heartbeat.clone()
            });
    }

    /// Adopt one processor's cumulative record partition, never a second phase
    /// authority. Called on the coordinator at aggregate cadence, not per record.
    pub fn absorb_processor(
        &self,
        update: &super::sharded_live::ShardLiveUpdate,
        observed_at_ns: i64,
        clock_now_ns: i64,
    ) {
        let mut state = self.state.lock();
        state.processors.insert(
            update.shard_id,
            (update.heartbeat.clone(), update.facts.records.clone()),
        );
        let mut records = state.local_phase_records.clone();
        let mut counters = state.local_record_counters;
        for (heartbeat, phase_records) in state.processors.values() {
            counters.issued = counters.issued.saturating_add(heartbeat.counters.issued);
            counters.completed = counters
                .completed
                .saturating_add(heartbeat.counters.completed);
            counters.errored = counters.errored.saturating_add(heartbeat.counters.errored);
            for (&index, &counts) in phase_records {
                let total = records.entry(index).or_default();
                *total = total.merged(counts);
            }
        }
        state.record_counters = counters;
        state.phase_records = records;
        let phase_records = state.phase_records.clone();
        for ((index, _), phase) in &mut state.phases {
            if let Some(progress) = &mut phase.progress {
                let counts = phase_records
                    .get(&(*index as usize))
                    .copied()
                    .unwrap_or_default();
                progress.success_records = counts.success;
                progress.error_records = counts.error;
                super::live_presentation::derive_progress_rates(
                    progress,
                    self.timeline.wall_ns(clock_now_ns),
                );
            }
        }
        refresh_counters(&mut state);
        let phases = state.phases.values().cloned().collect();
        let records_folded = profiling_records_folded(&state);
        self.sink
            .offer(observed_at_ns, phases, records_folded, &mut || {
                materialize_heartbeat(&mut state, observed_at_ns);
                state.last_heartbeat.clone()
            });
    }

    /// Observe one phase callback. `clock_now_ns` is the run clock reading
    /// (`observed_at_ns` is relative to the run origin); this observer runs
    /// on the group's single phase executor, so the phase's own `PhaseStats`
    /// already describe one instant.
    pub fn observe_phase(
        &self,
        stats: &PhaseStats,
        observed_at_ns: i64,
        clock_now_ns: i64,
        concurrency_limit: Option<usize>,
    ) {
        let mut state = self.state.lock();
        state.current_phase = Some(stats.phase_index);
        update_phase_state(&mut state, stats, observed_at_ns, concurrency_limit);
        let records = state
            .phase_records
            .get(&stats.phase_index)
            .copied()
            .unwrap_or_default();
        let key = (stats.phase_index as u32, stats.phase_id.clone());
        if let Some(phase) = state.phases.get_mut(&key) {
            phase.progress = Some(phase_progress_stats(
                stats,
                records,
                &self.timeline,
                self.timeline.wall_ns(clock_now_ns),
            ));
        }
        let phases = state.phases.values().cloned().collect();
        let records_folded = profiling_records_folded(&state);
        self.sink
            .offer(observed_at_ns, phases, records_folded, &mut || {
                materialize_heartbeat(&mut state, observed_at_ns);
                state.last_heartbeat.clone()
            });
    }

    /// Read phase `phase_index`'s counts from its live mirror from now on.
    pub fn attach_live_counters(&self, phase_index: usize, counters: Arc<PhaseLiveCounters>) {
        self.state
            .lock()
            .live_counters
            .insert(phase_index, counters);
    }

    pub fn finish(&self, observed_at_ns: i64) {
        let mut state = self.state.lock();
        // The last published observation can predate the final record fold, so
        // the terminal heartbeat is materialized here rather than reused.
        materialize_heartbeat(&mut state, observed_at_ns);
        let observation = observation_from_state(&state, observed_at_ns);
        drop(state);
        self.sink.finish(observation);
    }
}

pub fn worker_group_live_sink_from_env(
    hooks: Option<&dyn crate::kernel::distributed_hooks::DistributedExecutionHooks>,
    benchmark_id: &str,
) -> anyhow::Result<Option<Arc<dyn DistributedWorkerGroupLiveSink>>> {
    if aiperf_core::model::distributed::ModuloWorkerGroupPartition::from_env().is_none() {
        return Ok(None);
    }
    let Some(hooks) = hooks else {
        return Ok(None);
    };
    let sink = match hooks.worker_group_live_sink_from_env(benchmark_id) {
        Ok(sink) => sink,
        Err(error) => {
            tracing::warn!(
                error = %error,
                "could not initialize distributed worker-group live streaming; continuing benchmark"
            );
            return Ok(None);
        }
    };
    let Some(sink) = sink else {
        return Ok(None);
    };
    sink.offer(0, Vec::new(), 0, &mut || {
        HeartbeatAccumulator::new().snapshot(
            0,
            HeartbeatCounters::default(),
            HeartbeatSaturation::default(),
        )
    });
    Ok(Some(sink))
}

fn update_phase_state(
    state: &mut WorkerGroupLiveState,
    stats: &PhaseStats,
    observed_at_ns: i64,
    concurrency_limit: Option<usize>,
) {
    let key = (stats.phase_index as u32, stats.phase_id.clone());
    if let Some(concurrency_limit) = concurrency_limit {
        state
            .concurrency_limits
            .insert(key.clone(), concurrency_limit as u64);
    }
    let phase =
        state
            .phases
            .entry(key.clone())
            .or_insert_with(|| DistributedWorkerGroupPhaseState {
                phase_index: stats.phase_index as u32,
                phase_name: stats.phase_id.clone(),
                phase_kind: phase_kind(stats.kind),
                revision: 0,
                state: phase_state(stats.state),
                observed_at_ns,
                completion_reason: completion_reason(stats.completion_reason),
                progress: None,
            });
    let next_state = phase_state(stats.state);
    if phase.state != next_state {
        phase.revision = phase.revision.saturating_add(1);
        phase.state = next_state;
    }
    phase.observed_at_ns = observed_at_ns;
    phase.completion_reason = completion_reason(stats.completion_reason);

    let issued = stats
        .benchmark_requests_sent
        .unwrap_or_else(|| stats.final_requests_sent.unwrap_or(stats.requests_sent));
    let request_errors = stats.final_request_errors.unwrap_or(stats.request_errors);
    // `requests_completed` counts errored returns too; they are `errored` here.
    let completed = stats
        .final_requests_completed
        .unwrap_or(stats.requests_completed)
        .saturating_sub(request_errors);
    let errored = request_errors.saturating_add(
        stats
            .final_requests_cancelled
            .unwrap_or(stats.requests_cancelled),
    );
    state.phase_counters.insert(
        key.clone(),
        HeartbeatCounters {
            issued,
            completed,
            errored,
        },
    );
    state.saturation = HeartbeatSaturation {
        in_flight: stats.in_flight_requests,
        concurrency_limit: state
            .concurrency_limits
            .get(&key)
            .copied()
            .unwrap_or_default(),
    };
    refresh_counters(state);
}

/// Refresh the counter mirrors a heartbeat is built from, from the phases'
/// live mirrors. Runs on every observation: it reads shared counters and
/// allocates nothing.
fn refresh_counters(state: &mut WorkerGroupLiveState) {
    for ((phase_index, _), counters) in &mut state.phase_counters {
        let Some(mirror) = state.live_counters.get(&(*phase_index as usize)) else {
            continue;
        };
        // Runs once per record: one mirror, no allocation.
        let live = mirror.load_consistent();
        *counters = HeartbeatCounters {
            issued: mirror.load_benchmark_issued(),
            completed: live.requests_completed.saturating_sub(live.request_errors),
            errored: live.request_errors.saturating_add(live.requests_cancelled),
        };
        if state.current_phase == Some(*phase_index as usize) {
            state.saturation.in_flight = live.in_flight_requests();
        }
    }
}

/// Materialize `last_heartbeat` from the refreshed counters and the folded
/// accumulator. Clones three t-digests, so it runs only when an observation is
/// actually built, or at the terminal flush.
fn materialize_heartbeat(state: &mut WorkerGroupLiveState, observed_at_ns: i64) {
    refresh_counters(state);
    let counters = aggregate_counters(&state.phase_counters, state.record_counters);
    state.last_heartbeat = if state.processors.is_empty() {
        state
            .accumulator
            .snapshot(observed_at_ns, counters, state.saturation)
    } else {
        let mut partitions = state.processors.values().map(|(heartbeat, _)| heartbeat);
        // Nonempty by the branch above; retain the local empty snapshot if the
        // iterator ever changes rather than manufacturing partial metrics.
        let mut merged = partitions.next().cloned().unwrap_or_else(|| {
            state
                .accumulator
                .snapshot(observed_at_ns, counters, state.saturation)
        });
        for partition in partitions {
            merged.merge(partition);
        }
        if state.local_record_counters != HeartbeatCounters::default() {
            merged.merge(&state.accumulator.snapshot(
                observed_at_ns,
                state.local_record_counters,
                HeartbeatSaturation::default(),
            ));
        }
        merged.observed_at_ns = observed_at_ns;
        merged.counters = counters;
        merged.saturation = state.saturation;
        merged
    };
}

fn aggregate_counters(
    phase_counters: &BTreeMap<(u32, String), HeartbeatCounters>,
    record_counters: HeartbeatCounters,
) -> HeartbeatCounters {
    let issued = phase_counters.values().fold(0_u64, |issued, counters| {
        issued.saturating_add(counters.issued)
    });
    HeartbeatCounters {
        issued: issued.max(record_counters.issued),
        // Scheduler returns do not classify empty content or skipped records.
        completed: record_counters.completed,
        errored: record_counters.errored,
    }
}

#[cfg(test)]
fn started_phase_stats(
    clock: Rc<dyn aiperf_core::clock::Clock>,
    name: &str,
    kind: aiperf_workloads::timing::PhaseKind,
) -> PhaseStats {
    let config = aiperf_workloads::timing::PhaseConfig::new(
        name,
        kind,
        aiperf_workloads::timing::StopConfig::default(),
    );
    let mut lifecycle = aiperf_workloads::timing::PhaseLifecycle::new(clock, &config);
    lifecycle.start().expect("phase starts");
    PhaseStats::snapshot(
        &config,
        &lifecycle,
        &aiperf_workloads::timing::PhaseProgress::new(config.stop),
    )
}

#[cfg(test)]
fn with_phase_counters(
    mut stats: PhaseStats,
    issued: u64,
    completed: u64,
    errored: u64,
    in_flight: u64,
) -> PhaseStats {
    stats.requests_sent = issued;
    stats.benchmark_requests_sent = Some(issued);
    stats.requests_completed = completed;
    stats.request_errors = errored;
    stats.in_flight_requests = in_flight;
    stats
}

fn observation_from_state(
    state: &WorkerGroupLiveState,
    observed_at_ns: i64,
) -> DistributedWorkerGroupLiveObservation {
    let mut heartbeat = state.last_heartbeat.clone();
    heartbeat.observed_at_ns = observed_at_ns;
    DistributedWorkerGroupLiveObservation {
        observed_at_ns,
        phases: state.phases.values().cloned().collect(),
        heartbeat,
        records_folded: profiling_records_folded(state),
    }
}

/// Cumulative records folded for this group's profiling phase(s).
///
/// Mirrors the oracle's `total_records_for_phase(PROFILING)`: the completion
/// barrier needs one record per completed request, so a worker that completes
/// requests without emitting records leaves this count short. Warmup records
/// are excluded because they arrive before credits complete and would mask a
/// profiling stall.
fn profiling_records_folded(state: &WorkerGroupLiveState) -> u64 {
    state
        .phases
        .values()
        .filter(|phase| phase.phase_kind == PhaseKindV2::Profiling)
        .filter_map(|phase| state.phase_records.get(&(phase.phase_index as usize)))
        .map(|records| records.success.saturating_add(records.error))
        .fold(0_u64, u64::saturating_add)
}

fn phase_kind(kind: aiperf_workloads::timing::PhaseKind) -> PhaseKindV2 {
    match kind {
        aiperf_workloads::timing::PhaseKind::Warmup => PhaseKindV2::Warmup,
        aiperf_workloads::timing::PhaseKind::Profiling => PhaseKindV2::Profiling,
    }
}

fn phase_state(state: PhaseState) -> PhaseLifecycleStateV2 {
    match state {
        PhaseState::Created => PhaseLifecycleStateV2::Created,
        PhaseState::Started => PhaseLifecycleStateV2::Started,
        PhaseState::SendingComplete => PhaseLifecycleStateV2::SendingComplete,
        PhaseState::Complete => PhaseLifecycleStateV2::Complete,
    }
}

fn completion_reason(reason: Option<PhaseCompletionReason>) -> Option<PhaseCompletionReasonV2> {
    reason.map(|reason| match reason {
        PhaseCompletionReason::Completed => PhaseCompletionReasonV2::Completed,
        PhaseCompletionReason::GraceTimeout => PhaseCompletionReasonV2::GraceTimeout,
        PhaseCompletionReason::Cancelled => PhaseCompletionReasonV2::Cancelled,
        PhaseCompletionReason::ForceCompleted => PhaseCompletionReasonV2::ForceCompleted,
        PhaseCompletionReason::Failed => PhaseCompletionReasonV2::Failed,
    })
}

#[cfg(test)]
mod tests;
