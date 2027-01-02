// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cross-shard live-metrics aggregation for thread-per-core sharded
//! (`workers > 1`, `Independent` dispatch) `--execute-v2` runs.
//!
//! A duplex session needs one run-wide live view, not
//! one partial view per shard. [`live_publisher::LivePublisherHandle`]
//! (`super::live_publisher`) already solves this for the single-thread
//! (`workers == 1`) path by owning a private `MetricsAccumulator` on the same
//! thread that also owns the `EventWriterHandle`. The thread-per-core sharded
//! path cannot reuse that mechanism directly: each shard runs on its own OS
//! thread with its own reactor, and `MetricsAccumulator::merge` performs a full
//! column-store append -- correct for a one-time final-report merge, wrong for
//! a value repeatedly merged on the run's resolved live statistics cadence
//! (unbounded, non-idempotent growth).
//!
//! Instead, each shard thread owns a [`ShardLiveHandle`] that sends a
//! [`ShardLiveUpdate`] to the coordinator thread at most every two seconds.
//! Only the coordinator ever touches the `EventWriterHandle`/`Sequencer`; a
//! shard thread never publishes directly. An update carries two independent
//! payloads:
//!
//! - A t-digest [`MetricsHeartbeat`] (built on
//!   [`aiperf_core::model::distributed::heartbeat::HeartbeatAccumulator`]) plus
//!   cumulative phase states, consumed only by the distributed worker-group
//!   live sink. The coordinator keeps the latest per shard (latest-wins).
//! - With a duplex `--execute-v2` publisher attached, a
//!   [`ShardPresentationUpdate`]: the shard's latest `PhaseStats` and record
//!   counters per phase, and a *delta* [`MetricsAccumulator`] holding only the
//!   records the shard folded since its previous update. Each shard folds its
//!   own records on its own core; the coordinator's [`ShardedPresentation`]
//!   merges every delta exactly once into one cumulative accumulator, so the
//!   run-wide `live_metrics`/`metrics_snapshot` equal the report's own fold
//!   (same catalog tags and statistics as the single-thread path).
//!
//! # Documented approximations
//!
//! - **`counters.issued`**: phase snapshots carry the scheduler's authoritative
//!   `requests_sent` / final request totals, retaining admitted-but-in-flight
//!   work. Completed-record folding only advances terminal counters and never
//!   fabricates a new admission; across phases the reducer sums the latest
//!   per-phase counters and preserves the larger record-derived totals.
//! - **`saturation`**: phase callbacks provide current in-flight and configured
//!   concurrency values. The merged observation therefore represents the latest
//!   shard phase snapshots rather than a synchronized global instant. In-flight
//!   requests sum across shards, and so does the concurrency limit: every
//!   shard's stamp is its per-thread partition of the group cap
//!   (`slice_phase_for_thread` slices every capped phase under `Independent`).
//! - **Scope**: the coordinator publishes the `Run` scope plus, once every
//!   shard has reported a profiling phase, that profiling phase's scope. Like
//!   the single-thread path, the phase table summarizes every record of the
//!   profiling kind from the same cumulative fold (the fold keys records by
//!   phase kind, not authored phase index). No warmup-scoped table is
//!   published: shards can be in different phases at slightly different
//!   wall-clock moments, and no consumer renders a warmup table.
//! - **Worker health**: each shard is one `worker_status` row sampled from its
//!   own thread's `/proc/self/task/<tid>` CPU and I/O counters; resident
//!   memory is process-wide and therefore absent per shard.
//! - **`DispatchMode::Centralized`**: its single scheduling pipeline (shard 0)
//!   runs on the coordinator's reactor. A distributed worker group reports
//!   through the direct `WorkerGroupLiveObserver`; a local run's duplex
//!   presentation reads this channel through
//!   `sharded_scheduled::drive_centralized_live`, which runs beside the issuer
//!   loop with a one-shard presentation.
//! - **Phase coverage**: every shard retains its latest state for every phase
//!   it has entered. The coordinator emits a phase only after all local shards
//!   have reported that same `(phase_index, phase_name)`, so a fast shard
//!   entering profiling cannot make a partial profiling state visible while
//!   another shard is still in warmup.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

#[cfg(any(test, feature = "test-util"))]
use std::cell::Cell;

use aiperf_core::clock::Clock;
use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::model::metrics::capabilities::Capabilities;
use aiperf_core::model::metrics::window::ExportContext;
use aiperf_core::protocol::runner_v2::RunEventKindV2;
use aiperf_results::metrics::MetricsAccumulator;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender};
use {
    aiperf_core::model::distributed::heartbeat::HeartbeatAccumulator,
    aiperf_core::model::distributed::heartbeat::HeartbeatCounters,
    aiperf_core::model::distributed::heartbeat::HeartbeatSaturation,
    aiperf_core::model::distributed::heartbeat::MetricsHeartbeat,
};
use {
    aiperf_core::model::metrics::AccumulatorSummary, aiperf_core::model::metrics::MetricsConfig,
    aiperf_core::model::metrics::Phase, aiperf_core::model::metrics::RecordIngest,
};
use {
    aiperf_core::protocol::runner_v2::event::LiveMetricsV2,
    aiperf_core::protocol::runner_v2::event::PhaseProgressStatsV2,
    aiperf_core::protocol::runner_v2::event::PhaseProgressV2,
    aiperf_core::protocol::runner_v2::event::RunEventV2,
    aiperf_core::protocol::runner_v2::event::WorkerStatusV2,
};
use {
    aiperf_workloads::timing::PhaseLiveCounters,
    aiperf_workloads::timing::PhaseLiveCountersSnapshot, aiperf_workloads::timing::PhaseState,
    aiperf_workloads::timing::PhaseStats,
};

use {
    crate::capture::execute::live_presentation::LiveTimeline,
    crate::capture::execute::live_presentation::PhaseStateTracker,
    crate::capture::execute::live_presentation::ProcSampler,
    crate::capture::execute::live_presentation::ProcTarget,
    crate::capture::execute::live_presentation::RecordCounters,
    crate::capture::execute::live_presentation::WORKER_HEALTH_INTERVAL_NS,
    crate::capture::execute::live_presentation::WorkerStatusTracker,
    crate::capture::execute::live_presentation::WorkerTaskCounters,
    crate::capture::execute::live_presentation::completion_reason_v2,
    crate::capture::execute::live_presentation::current_thread_id,
    crate::capture::execute::live_presentation::derive_progress_rates,
    crate::capture::execute::live_presentation::live_metrics_from_summary,
    crate::capture::execute::live_presentation::merge_phase_progress,
    crate::capture::execute::live_presentation::phase_kind_v2,
    crate::capture::execute::live_presentation::phase_progress_stats,
    crate::capture::execute::live_presentation::phase_state_v2,
    crate::capture::execute::live_presentation::snapshot_metrics,
};
use {
    crate::kernel::distributed_hooks::DistributedWorkerGroupLiveObservation,
    crate::kernel::distributed_hooks::DistributedWorkerGroupLiveSink,
    crate::kernel::distributed_hooks::DistributedWorkerGroupPhaseState,
};
use {crate::kernel::event_writer::EventWriterHandle, crate::kernel::event_writer::Sequencer};
use {
    aiperf_core::protocol::runner_v2::PhaseCompletionReasonV2,
    aiperf_core::protocol::runner_v2::PhaseKindV2,
    aiperf_core::protocol::runner_v2::PhaseLifecycleStateV2,
};
use {
    aiperf_core::protocol::runner_v2::event::MetricsSnapshotV2,
    aiperf_core::protocol::runner_v2::event::SnapshotCoverageV2,
    aiperf_core::protocol::runner_v2::event::SnapshotScopeV2,
};

/// What `crate::phase::sharded_scheduled::run_sharded_scheduled`'s coordinator loop
/// needs to drain per-shard updates and publish the merged live presentation:
/// the receiver half of the channel every shard's [`ShardLiveHandle`] sends on,
/// plus the duplex [`ShardedPresentation`] publisher (which writes under the
/// SAME process-wide `Sequencer` as every other stdout event) and/or the
/// distributed worker-group live sink.
pub struct ShardedLiveInputs {
    pub rx: UnboundedReceiver<ShardLiveUpdate>,
    pub presentation: Option<ShardedPresentation>,
    pub worker_group_sink: Option<Arc<dyn DistributedWorkerGroupLiveSink>>,
    /// Wall-clock projection for worker-group progress observations.
    pub timeline: LiveTimeline,
    /// Test-only coordinator scheduling hook. Private, so no consumer has to be
    /// `cfg`-aware of it; see [`Self::with_force_results_first`]. The field is
    /// unconditional so the getter can be too: a downstream `test-support`
    /// build reads it without enabling this crate's `test-util`, and every
    /// non-test build simply leaves it false.
    force_results_first: bool,
}

impl ShardedLiveInputs {
    /// Compose the coordinator's live inputs.
    ///
    /// The one constructor. The test-only `force_results_first` scheduling hook
    /// stays private to this crate, so its `cfg` never reaches a caller and this
    /// signature is identical in every build.
    pub fn new(
        rx: UnboundedReceiver<ShardLiveUpdate>,
        presentation: Option<ShardedPresentation>,
        worker_group_sink: Option<Arc<dyn DistributedWorkerGroupLiveSink>>,
        timeline: LiveTimeline,
    ) -> Self {
        Self {
            rx,
            presentation,
            worker_group_sink,
            timeline,
            force_results_first: false,
        }
    }

    /// Force the coordinator to drain results before terminal shard updates.
    ///
    /// A `test-support` hook, gated with the rest of this crate's fixture
    /// surface; it is `pub` rather than `pub(crate)` because the feature exists
    /// precisely so a downstream crate's tests can reach it.
    #[cfg(any(test, feature = "test-util"))]
    #[must_use]
    pub fn with_force_results_first(mut self, force: bool) -> Self {
        self.force_results_first = force;
        self
    }

    /// Whether the coordinator drains results before terminal shard updates.
    ///
    /// The getter stays unconditional: `with_force_results_first` is already
    /// `pub`, and a downstream crate's `test-support` build must be able to read
    /// the flag without enabling this crate's `test-util` (a feature may not
    /// forward another crate's `test-util`).
    pub fn force_results_first(&self) -> bool {
        self.force_results_first
    }
}

#[cfg(any(test, feature = "test-util"))]
thread_local! {
    static FORCE_RESULTS_FIRST_FOR_TESTS: Cell<bool> = const { Cell::new(false) };
}

/// Test-only coordinator scheduling hook. The prepared-native production
/// fixture sets this before composition so `run_sharded_scheduled` reaches its
/// real post-result drain path with every terminal shard update still queued.
#[cfg(any(test, feature = "test-util"))]
pub fn force_results_first_for_tests() -> bool {
    FORCE_RESULTS_FIRST_FOR_TESTS.with(Cell::get)
}

#[cfg(feature = "test-util")]
pub fn set_force_results_first_for_tests(force: bool) {
    FORCE_RESULTS_FIRST_FOR_TESTS.with(|value| value.set(force));
}

/// One shard's cumulative phase-state view, keyed by the stable protocol phase
/// identity. A shard carries completed predecessor phases forward while later
/// phases begin, allowing the coordinator to require full local-shard coverage
/// separately for every phase.
pub type ShardPhaseStates = BTreeMap<(u32, String), DistributedWorkerGroupPhaseState>;

/// One shard's latest full live snapshot for the coordinator.
pub struct ShardLiveUpdate {
    pub shard_id: usize,
    pub heartbeat: MetricsHeartbeat,
    pub phases: ShardPhaseStates,
    /// The shard's per-phase progress facts (cumulative, latest-wins).
    pub facts: ShardFacts,
    /// Duplex presentation facts; `None` when no duplex publisher is attached.
    pub presentation: Option<ShardPresentationUpdate>,
}

/// One shard's per-phase progress facts: its latest scheduler statistics,
/// folded record counters, and each phase's cross-thread counter mirror,
/// which a coordinator reads at publication time so merged progress
/// describes one instant.
#[derive(Clone, Debug, Default)]
pub struct ShardFacts {
    pub phase_stats: BTreeMap<usize, PhaseStats>,
    pub records: BTreeMap<usize, RecordCounters>,
    pub live_counters: BTreeMap<usize, Arc<PhaseLiveCounters>>,
}

/// One shard's duplex-only facts: the metrics folded since its previous
/// update (a delta, merged exactly once) and the kernel thread id the
/// coordinator samples for worker health.
pub struct ShardPresentationUpdate {
    pub metrics_delta: MetricsAccumulator,
    /// Absolute slots for a compact centralized exact delta; append shards omit this.
    pub ordinals: Option<Vec<usize>>,
    pub thread_id: Option<i64>,
}

/// Shard-thread presentation state. Each shard folds its own records into a
/// delta [`MetricsAccumulator`] on its own core, so the coordinator only
/// appends column deltas instead of re-folding every record on one thread.
struct ShardPresentationState {
    metrics_config: MetricsConfig,
    metrics_delta: MetricsAccumulator,
    ordinals: Option<Vec<usize>>,
    thread_id: Option<i64>,
}

/// Mutable per-shard state behind [`ShardLiveHandle`]'s `RefCell`. Worker-local:
/// never shared across threads, so no `Mutex` is needed.
struct ShardLiveState {
    accumulator: HeartbeatAccumulator,
    presentation: Option<ShardPresentationState>,
    facts: ShardFacts,
    current_phase: Option<usize>,
    last_sent_ns: i64,
    phase_counters: BTreeMap<(u32, String), HeartbeatCounters>,
    record_counters: HeartbeatCounters,
    counters: HeartbeatCounters,
    saturation: HeartbeatSaturation,
    phases: ShardPhaseStates,
}

/// One shard thread's lightweight live-metrics feed into the coordinator.
///
/// Fed by `LiveFanout::on_record`
/// through [`observe_record`](Self::observe_record) and phase updates through
/// [`observe_phase`](Self::observe_phase), mirroring
/// [`live_publisher::LivePublisherHandle`](super::live_publisher::LivePublisherHandle)'s
/// own record/phase entry points exactly, but sending a
/// [`MetricsHeartbeat`] to the coordinator instead of publishing a
/// `MetricsSnapshotV2` directly.
pub struct ShardLiveHandle {
    shard_id: usize,
    clock: Rc<dyn Clock>,
    interval_ns: i64,
    origin_ns: i64,
    tx: UnboundedSender<ShardLiveUpdate>,
    run_capabilities: Capabilities,
    state: RefCell<ShardLiveState>,
}

impl ShardLiveHandle {
    /// `presentation_metrics` is the run's metrics configuration when a
    /// duplex presentation publisher consumes this shard's updates, enabling
    /// the per-shard metrics delta and phase facts; `None` sends heartbeats only.
    pub fn new(
        shard_id: usize,
        clock: Rc<dyn Clock>,
        interval: Duration,
        origin_ns: i64,
        tx: UnboundedSender<ShardLiveUpdate>,
        run_capabilities: Capabilities,
        presentation_metrics: Option<MetricsConfig>,
    ) -> Self {
        let last_sent_ns = clock.now_ns();
        Self {
            shard_id,
            clock,
            // Internal collection must not inherit a slow display cadence.
            interval_ns: i64::try_from(interval.min(Duration::from_secs(2)).as_nanos())
                .unwrap_or(i64::MAX),
            origin_ns,
            tx,
            run_capabilities,
            state: RefCell::new(ShardLiveState {
                accumulator: HeartbeatAccumulator::new(),
                presentation: presentation_metrics.map(|metrics_config| {
                    ShardPresentationState {
                        metrics_delta: MetricsAccumulator::with_config(metrics_config.clone()),
                        ordinals: None,
                        metrics_config,
                        // The handle is built on the shard thread it observes.
                        thread_id: current_thread_id(),
                    }
                }),
                facts: ShardFacts::default(),
                current_phase: None,
                last_sent_ns,
                phase_counters: BTreeMap::new(),
                record_counters: HeartbeatCounters::default(),
                counters: HeartbeatCounters::default(),
                saturation: HeartbeatSaturation::default(),
                phases: ShardPhaseStates::new(),
            }),
        }
    }

    /// Force a local update to establish initial coverage or flush before seal.
    pub fn flush(&self) {
        self.send_if_due(&mut self.state.borrow_mut(), true);
    }

    /// Enable compact ordinal-addressed exact deltas before observing any records.
    pub fn with_absolute_ordinals(mut self) -> Self {
        if let Some(presentation) = self.state.get_mut().presentation.as_mut()
            && matches!(
                presentation.metrics_config.storage_mode,
                aiperf_core::model::metrics::MetricsStorageMode::Exact
            )
        {
            presentation.ordinals = Some(Vec::new());
        }
        self
    }

    /// Fold one completed record's latency facts into this shard's own
    /// worker-local accumulator, using content-bounded latency, reconciled
    /// token counts and the shared first-chunk divisor used by report metrics.
    #[cfg(any(test, feature = "test-util"))]
    pub fn observe_record(&self, ingest: &RecordIngest, execution_phase_index: Option<usize>) {
        self.observe_record_at(ingest, execution_phase_index, ingest.global_dispatch_index);
    }

    pub fn observe_record_at(
        &self,
        ingest: &RecordIngest,
        execution_phase_index: Option<usize>,
        ordinal: Option<usize>,
    ) {
        let mut state = self.state.borrow_mut();
        if let Some(presentation) = state.presentation.as_mut() {
            // `request_index` is not a run-global identity in completion
            // order (see `LivePublisherHandle::observe_record`).
            let previous_rows = presentation.metrics_delta.column_store().row_count();
            presentation.metrics_delta.process_record_unindexed(ingest);
            // Prewarm and context-overflow skips do not insert an exact row.
            // Let the accumulator decide admission rather than duplicating its
            // eligibility rules in the live ordinal map.
            if presentation.metrics_delta.column_store().row_count() > previous_rows
                && let Some(ordinals) = presentation.ordinals.as_mut()
            {
                if let Some(ordinal) = ordinal {
                    ordinals.push(ordinal);
                } else {
                    // Keep the row so the receiver rejects the incomplete map
                    // and suppresses cumulative metrics rather than losing it.
                    tracing::error!("centralized live record lacks its assigned ordinal");
                }
            }
        }
        if let Some(phase_index) = execution_phase_index {
            state
                .facts
                .records
                .entry(phase_index)
                .or_default()
                .observe(ingest);
        }
        if !crate::kernel::heartbeat_lane::observe_counters(&mut state.record_counters, ingest) {
            self.send_if_due(&mut state, false);
            return;
        }
        if let Some(timings) =
            aiperf_core::model::metrics::live::live_record_timings(self.run_capabilities, ingest)
        {
            state
                .accumulator
                .observe(timings.ttft_ms, timings.itl_ms, timings.latency_ms);
        }
        state.counters = aggregate_shard_counters(&state.phase_counters, state.record_counters);
        self.send_if_due(&mut state, false);
    }

    /// Retain one phase's live counter mirror for every later update.
    pub fn attach_live_counters(&self, phase_index: usize, counters: Arc<PhaseLiveCounters>) {
        self.state
            .borrow_mut()
            .facts
            .live_counters
            .insert(phase_index, counters);
    }

    /// Send a heartbeat to the coordinator if at least `interval` has elapsed
    /// since the last one this shard sent. A failed send (coordinator not
    /// draining, e.g. `DispatchMode::Centralized` per the module doc) is
    /// silently dropped -- the same "best-effort live view" posture
    /// `live_publisher`'s own snapshot gating takes.
    pub fn observe_phase(
        &self,
        stats: &PhaseStats,
        concurrency_limit: Option<usize>,
        is_terminal: bool,
    ) {
        let observed_at_ns = self.clock.now_ns().saturating_sub(self.origin_ns);
        let mut state = self.state.borrow_mut();
        state.current_phase = Some(stats.phase_index);
        state
            .facts
            .phase_stats
            .insert(stats.phase_index, stats.clone());
        if let Some(concurrency_limit) = concurrency_limit {
            state.saturation.concurrency_limit = concurrency_limit as u64;
        }
        let phase = DistributedWorkerGroupPhaseState {
            phase_index: stats.phase_index as u32,
            phase_name: stats.phase_id.clone(),
            phase_kind: phase_kind_v2(stats.kind),
            revision: match stats.state {
                PhaseState::Created => 0,
                PhaseState::Started => 0,
                PhaseState::SendingComplete => 1,
                PhaseState::Complete => 2,
            },
            state: phase_state_v2(stats.state),
            observed_at_ns,
            completion_reason: stats.completion_reason.map(completion_reason_v2),
            // Filled in by the coordinator's whole-group merge.
            progress: None,
        };
        let key = (phase.phase_index, phase.phase_name.clone());
        let is_first_observation = !state.phases.contains_key(&key);
        state.phase_counters.insert(
            key.clone(),
            HeartbeatCounters {
                issued: stats
                    .benchmark_requests_sent
                    .unwrap_or_else(|| stats.final_requests_sent.unwrap_or(stats.requests_sent)),
                // `requests_completed` counts errored returns; they are `errored`.
                completed: stats
                    .final_requests_completed
                    .unwrap_or(stats.requests_completed)
                    .saturating_sub(stats.final_request_errors.unwrap_or(stats.request_errors)),
                errored: stats
                    .final_request_errors
                    .unwrap_or(stats.request_errors)
                    .saturating_add(
                        stats
                            .final_requests_cancelled
                            .unwrap_or(stats.requests_cancelled),
                    ),
            },
        );
        state.phases.insert(key, phase);
        state.counters = aggregate_shard_counters(&state.phase_counters, state.record_counters);
        state.saturation.in_flight = stats.in_flight_requests;
        // Establish initial full shard coverage before the first display tick,
        // even when no request finishes for a long time.
        self.send_if_due(&mut state, is_terminal || is_first_observation);
    }

    fn send_if_due(&self, state: &mut ShardLiveState, force: bool) {
        let now = self.clock.now_ns();
        if !force && now.saturating_sub(state.last_sent_ns) < self.interval_ns {
            return;
        }
        state.last_sent_ns = now;
        let observed_at_ns = now.saturating_sub(self.origin_ns);
        let heartbeat =
            state
                .accumulator
                .snapshot(observed_at_ns, state.counters, state.saturation);
        let presentation =
            state
                .presentation
                .as_mut()
                .map(|presentation| ShardPresentationUpdate {
                    metrics_delta: std::mem::replace(
                        &mut presentation.metrics_delta,
                        MetricsAccumulator::with_config(presentation.metrics_config.clone()),
                    ),
                    ordinals: presentation.ordinals.as_mut().map(std::mem::take),
                    thread_id: presentation.thread_id,
                });
        let _ = self.tx.send(ShardLiveUpdate {
            shard_id: self.shard_id,
            heartbeat,
            phases: state.phases.clone(),
            facts: state.facts.clone(),
            presentation,
        });
    }
}

impl Drop for ShardLiveHandle {
    fn drop(&mut self) {
        // Completion/cancellation callbacks can precede the last record fold.
        // The worker sends its result only after dropping this final cumulative
        // update, so a results-first coordinator can safely drain it.
        self.send_if_due(&mut self.state.borrow_mut(), true);
    }
}

fn aggregate_shard_counters(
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

/// The wall-clock context a worker group's merged per-phase progress is
/// computed in: the group's own projection and the merge instant.
#[derive(Clone, Copy, Debug)]
pub struct ProgressInstant<'a> {
    pub timeline: &'a LiveTimeline,
    pub now_wall: i64,
}

pub fn merge_worker_group_observation(
    shard_heartbeats: &[Option<MetricsHeartbeat>],
    shard_phases: &[ShardPhaseStates],
    shard_facts: &[ShardFacts],
    instant: ProgressInstant<'_>,
    observed_at_ns: i64,
) -> Option<DistributedWorkerGroupLiveObservation> {
    let facts: Vec<&ShardFacts> = shard_facts.iter().collect();
    let mut heartbeat: Option<MetricsHeartbeat> = None;
    for shard in shard_heartbeats.iter().flatten() {
        match &mut heartbeat {
            Some(merged) => merged.merge(shard),
            None => heartbeat = Some(shard.clone()),
        }
    }
    // Do not emit partial phase state. Each shard's map is cumulative, so a
    // phase remains visible after a faster shard advances, but it enters the
    // whole-worker-group observation only once every shard has reached it.
    let phase_keys: std::collections::BTreeSet<(u32, String)> = shard_phases
        .iter()
        .flat_map(|phases| phases.keys().cloned())
        .collect();
    let mut phases = BTreeMap::new();
    for key in phase_keys {
        let Some(first) = shard_phases.first().and_then(|phases| phases.get(&key)) else {
            continue;
        };
        let mut merged = first.clone();
        let mut complete_coverage = true;
        for shard in shard_phases.iter().skip(1) {
            let Some(phase) = shard.get(&key) else {
                complete_coverage = false;
                break;
            };
            if phase_state_rank(phase.state) < phase_state_rank(merged.state) {
                merged.state = phase.state;
                merged.completion_reason = phase.completion_reason;
                merged.revision = phase.revision;
            } else if phase.state == merged.state {
                merged.revision = merged.revision.min(phase.revision);
            }
            merged.observed_at_ns = merged.observed_at_ns.max(phase.observed_at_ns);
        }
        if complete_coverage {
            // One consistent instant across this group's shards (see
            // `merged_shard_progress`).
            merged.progress =
                merged_shard_progress(&facts, key.0 as usize, instant.timeline, instant.now_wall)
                    .map(|(_, _, progress)| progress);
            phases.insert(key, merged);
        }
    }
    heartbeat.map(|heartbeat| DistributedWorkerGroupLiveObservation {
        observed_at_ns,
        records_folded: profiling_records_folded(&phases, &facts),
        phases: phases.into_values().collect(),
        heartbeat,
    })
}

/// Cumulative records folded for this group's profiling phase(s), summed across
/// every shard. Mirrors the oracle's `total_records_for_phase(PROFILING)`; see
/// `worker_group_live::profiling_records_folded`.
fn profiling_records_folded(
    phases: &BTreeMap<(u32, String), DistributedWorkerGroupPhaseState>,
    facts: &[&ShardFacts],
) -> u64 {
    phases
        .values()
        .filter(|phase| phase.phase_kind == PhaseKindV2::Profiling)
        .map(|phase| {
            facts
                .iter()
                .filter_map(|facts| facts.records.get(&(phase.phase_index as usize)))
                .map(|records| records.success.saturating_add(records.error))
                .fold(0_u64, u64::saturating_add)
        })
        .fold(0_u64, u64::saturating_add)
}

/// Merge every shard's progress for `phase_index` into one run-wide view at
/// wall-clock `now_wall`: scheduler expectations and timestamps from each
/// shard's latest `PhaseStats`, request/session counters from the shards'
/// live mirrors read at one instant (when every shard has one), record
/// counters from each shard's latest update, then the oracle rate/ETA
/// derivations. `None` until every shard reports the phase.
pub fn merged_shard_progress(
    shards: &[&ShardFacts],
    phase_index: usize,
    timeline: &LiveTimeline,
    now_wall: i64,
) -> Option<(String, PhaseKindV2, PhaseProgressStatsV2)> {
    let stats: Vec<&PhaseStats> = shards
        .iter()
        .map(|shard| shard.phase_stats.get(&phase_index))
        .collect::<Option<_>>()?;
    let first = stats.first()?;
    let parts: Vec<PhaseProgressStatsV2> = stats
        .iter()
        .zip(shards)
        .map(|(stats, shard)| {
            phase_progress_stats(
                stats,
                shard.records.get(&phase_index).copied().unwrap_or_default(),
                timeline,
                now_wall,
            )
        })
        .collect();
    let mut merged = merge_phase_progress(&parts);
    if let Some(instant) = consistent_counters(shards, phase_index) {
        apply_consistent_counters(&mut merged, instant);
    }
    derive_progress_rates(&mut merged, now_wall);
    Some((first.phase_id.clone(), phase_kind_v2(first.kind), merged))
}

/// Aggregate profiling credit counters for the watchdog, independent of UI.
/// Terminal snapshots remain eligible: forced completion can retain credit debt.
pub fn progress_stall_snapshots(
    shards: &[ShardFacts],
) -> Vec<aiperf_workloads::timing::ProgressStallSnapshot> {
    let Some(first) = shards.first() else {
        return Vec::new();
    };
    let refs = shards.iter().collect::<Vec<_>>();
    first
        .phase_stats
        .iter()
        .filter_map(|(index, first)| {
            if first.kind != aiperf_workloads::timing::PhaseKind::Profiling
                || first.start_ns.is_none()
            {
                return None;
            }
            let stats = shards
                .iter()
                .map(|shard| shard.phase_stats.get(index))
                .collect::<Option<Vec<_>>>()?;
            if stats.iter().any(|stats| stats.start_ns.is_none()) {
                return None;
            }
            let (completed, in_flight) = if let Some(counters) = consistent_counters(&refs, *index)
            {
                (
                    counters.requests_completed,
                    counters
                        .requests_sent
                        .saturating_sub(counters.requests_completed)
                        .saturating_sub(counters.requests_cancelled),
                )
            } else {
                (
                    stats.iter().map(|stats| stats.requests_completed).sum(),
                    stats.iter().map(|stats| stats.in_flight_requests).sum(),
                )
            };
            Some(aiperf_workloads::timing::ProgressStallSnapshot {
                phase_index: *index,
                requests_completed: completed,
                in_flight_requests: in_flight,
            })
        })
        .collect()
}

/// Every shard's counters for `phase_index` read at one instant from their
/// live mirrors, summed; `None` unless every shard has a mirror.
///
/// Each shard's own `PhaseStats` is snapshotted on that shard's progress
/// callback, so summing them mixes instants: with a shared concurrency pool,
/// slots migrate between shards and `sum(sent) - sum(terminal)` can count one
/// in-flight slot on two shards. The mirrors are read issued-first
/// ([`PhaseLiveCountersSnapshot::read_consistent`]), so the summed in-flight
/// count never exceeds the true global value.
fn consistent_counters(
    shards: &[&ShardFacts],
    phase_index: usize,
) -> Option<PhaseLiveCountersSnapshot> {
    let mirrors: Vec<&PhaseLiveCounters> = shards
        .iter()
        .map(|shard| shard.live_counters.get(&phase_index).map(Arc::as_ref))
        .collect::<Option<_>>()?;
    let snapshots = PhaseLiveCountersSnapshot::read_consistent(mirrors.iter().copied());
    Some(
        snapshots
            .into_iter()
            .fold(PhaseLiveCountersSnapshot::default(), |mut sum, shard| {
                sum.requests_sent += shard.requests_sent;
                sum.sent_sessions += shard.sent_sessions;
                sum.requests_completed += shard.requests_completed;
                sum.requests_cancelled += shard.requests_cancelled;
                sum.request_errors += shard.request_errors;
                sum.completed_sessions += shard.completed_sessions;
                sum.cancelled_sessions += shard.cancelled_sessions;
                sum
            }),
    )
}

/// Replace a merged progress's request and session counters with one
/// consistent instant's counters.
fn apply_consistent_counters(
    merged: &mut PhaseProgressStatsV2,
    instant: PhaseLiveCountersSnapshot,
) {
    merged.requests_sent = instant.requests_sent;
    merged.requests_completed = instant.requests_completed;
    merged.requests_cancelled = instant.requests_cancelled;
    merged.request_errors = instant.request_errors;
    merged.sent_sessions = instant.sent_sessions;
    merged.completed_sessions = instant.completed_sessions;
    merged.cancelled_sessions = instant.cancelled_sessions;
}

fn phase_state_rank(state: PhaseLifecycleStateV2) -> u8 {
    match state {
        PhaseLifecycleStateV2::Created => 0,
        PhaseLifecycleStateV2::Started => 1,
        PhaseLifecycleStateV2::SendingComplete => 2,
        PhaseLifecycleStateV2::Complete => 3,
    }
}

/// One live tick's summaries of the coordinator's cumulative fold: the
/// run-wide table and the profiling-kind table. Both are computed from the
/// same as-of-tick accumulator, so the two scopes describe one instant.
#[derive(Debug)]
pub struct LiveTickSummary {
    /// Every record folded so far (the `Run` scope).
    pub run: AccumulatorSummary,
    /// Every profiling-kind record folded so far (the profiling `Phase`
    /// scope), matching the single-thread publisher's phase-kind slice.
    pub profiling: AccumulatorSummary,
}

impl LiveTickSummary {
    /// Summarize `accumulator` for both published scopes.
    pub fn compute(accumulator: &MetricsAccumulator) -> Self {
        Self {
            run: accumulator.export_metric_results(&ExportContext::all()),
            profiling: accumulator.export_metric_results(&ExportContext::phase(Phase::Profiling)),
        }
    }
}

/// The coordinator-side duplex presentation publisher of a thread-per-core
/// sharded run: folds every shard's metrics delta into one cumulative exact
/// [`MetricsAccumulator`], merges per-shard phase facts, and publishes the
/// run-wide `phase_state`, `phase_progress`, `worker_status`,
/// `metrics_snapshot`, and `live_metrics` events. Only the coordinator thread
/// owns it, so no synchronization is needed.
pub struct ShardedPresentation {
    events: EventWriterHandle,
    sequencer: Arc<Sequencer>,
    benchmark_id: String,
    timeline: LiveTimeline,
    accumulator: Option<MetricsAccumulator>,
    shards: Vec<CoordinatorShard>,
    states: PhaseStateTracker,
    progress_revisions: BTreeMap<usize, u64>,
    last_progress_ns: Option<i64>,
    last_workers_ns: Option<i64>,
    worker_revision: u64,
    metrics_revision: u64,
    /// Next revision per published profiling phase scope, keyed by phase index.
    phase_metrics_revisions: BTreeMap<u32, u64>,
    /// Set while an owned as-of-tick accumulator snapshot computes its exact
    /// summary off the coordinator thread: `absorb` folds incoming metrics
    /// deltas into `pending_metrics_delta` instead of the missing fold, so the
    /// restore merges them into the returned accumulator exactly once, in
    /// arrival order (never adopting one as a fresh history).
    summary_snapshot_pending: bool,
    /// The ONE pending aggregate of metrics deltas absorbed while
    /// `summary_snapshot_pending`: each heartbeat merges into it at ordinary
    /// absorb cost (bounded by one accumulator, never a per-update queue of
    /// containers), and the restore folds it back once.
    pending_metrics_delta: Option<MetricsAccumulator>,
    /// Set when a summary job never returned its snapshot (blocking-pool
    /// abort): the pre-tick cumulative fold is destroyed with it, so no
    /// further metrics publish may claim full coverage — later deltas are
    /// dropped rather than fabricating a partial "cumulative" state. Phase
    /// and worker-table publishing are unaffected (they never read the fold).
    metrics_summary_lost: bool,
    has_absolute_ordinals: Option<bool>,
    /// Centralized issuance has one scheduler, independent of record partitions.
    /// Its channel index follows the actual processor indices and is not a worker.
    centralized_phase_facts: Option<ShardFacts>,
    centralized_residual_facts: ShardFacts,
}

/// The coordinator's latest view of one shard.
struct CoordinatorShard {
    facts: ShardFacts,
    has_reported: bool,
    worker: WorkerStatusTracker,
    sampler: Option<ProcSampler>,
}

impl ShardedPresentation {
    /// A publisher for `workers` shards writing to the run's stdout writer.
    pub fn new(
        workers: usize,
        events: EventWriterHandle,
        sequencer: Arc<Sequencer>,
        benchmark_id: String,
        run_utc_anchor: Option<UtcMonotonicAnchor>,
    ) -> Self {
        Self {
            events,
            sequencer,
            benchmark_id,
            timeline: LiveTimeline::new(run_utc_anchor),
            accumulator: None,
            shards: (0..workers)
                .map(|shard_id| CoordinatorShard {
                    facts: ShardFacts::default(),
                    has_reported: false,
                    worker: WorkerStatusTracker::new(format!("worker_{shard_id}")),
                    sampler: None,
                })
                .collect(),
            states: PhaseStateTracker::default(),
            progress_revisions: BTreeMap::new(),
            last_progress_ns: None,
            last_workers_ns: None,
            worker_revision: 0,
            metrics_revision: 0,
            phase_metrics_revisions: BTreeMap::new(),
            summary_snapshot_pending: false,
            pending_metrics_delta: None,
            metrics_summary_lost: false,
            has_absolute_ordinals: None,
            centralized_phase_facts: None,
            centralized_residual_facts: ShardFacts::default(),
        }
    }

    /// One scheduling authority and `workers` independent record partitions.
    pub fn with_centralized_phases(mut self) -> Self {
        self.centralized_phase_facts = Some(ShardFacts::default());
        self
    }

    /// Accept scheduler-only facts without adopting an empty metrics delta or
    /// counting the coordinator as an execution worker. Record partitions never
    /// overwrite scheduler expectations, live counters or lifecycle state.
    pub fn absorb_centralized_phase(&mut self, facts: ShardFacts, now_ns: i64) {
        let Some(phase_facts) = self.centralized_phase_facts.as_mut() else {
            return;
        };
        *phase_facts = facts;
        self.publish_phase_updates(now_ns);
    }

    fn centralized_progress_facts(&self) -> Option<ShardFacts> {
        let mut facts = self.centralized_phase_facts.clone()?;
        facts.records = self.centralized_residual_facts.records.clone();
        for shard in &self.shards {
            for (&index, &records) in &shard.facts.records {
                let total = facts.records.entry(index).or_default();
                *total = total.merged(records);
            }
        }
        Some(facts)
    }

    fn publish_phase_updates(&mut self, now_ns: i64) {
        let now_wall = self.timeline.wall_ns(now_ns);
        let transitioned = self.publish_transitions(now_wall);
        if transitioned
            || self
                .last_progress_ns
                .is_none_or(|last| now_ns.saturating_sub(last) >= WORKER_HEALTH_INTERVAL_NS)
        {
            self.last_progress_ns = Some(now_ns);
            self.publish_progress(now_wall);
        }
    }

    /// Route the centralized scheduler's reserved index separately from records.
    pub fn absorb_update(&mut self, update: ShardLiveUpdate, now_ns: i64) {
        if self.centralized_phase_facts.is_some() && update.shard_id == self.shards.len() {
            self.absorb_centralized_phase(update.facts, now_ns);
        } else if self.centralized_phase_facts.is_some() && update.shard_id == self.shards.len() + 1
        {
            self.centralized_residual_facts = update.facts;
            if let Some(presentation) = update.presentation {
                self.absorb_metrics(presentation, update.shard_id);
            }
            self.publish_phase_updates(now_ns);
        } else if let Some(presentation) = update.presentation {
            self.absorb(update.shard_id, update.facts, presentation, now_ns);
        }
    }

    /// Fold one shard update observed at coordinator clock `now_ns`, then
    /// publish any new phase transition immediately and progress/worker
    /// tables at most once per progress/health interval.
    pub fn absorb(
        &mut self,
        shard_id: usize,
        facts: ShardFacts,
        update: ShardPresentationUpdate,
        now_ns: i64,
    ) {
        if shard_id >= self.shards.len() {
            return;
        }
        let now_wall = self.timeline.wall_ns(now_ns);
        let thread_id = update.thread_id;
        self.absorb_metrics(update, shard_id);
        let Some(shard) = self.shards.get_mut(shard_id) else {
            return;
        };
        shard.facts = facts;
        shard.has_reported = true;
        if shard.sampler.is_none() {
            shard.sampler =
                thread_id.map(|tid| ProcSampler::new(ProcTarget::CurrentProcessThread(tid)));
        }
        let tasks = shard
            .facts
            .phase_stats
            .values()
            .map(WorkerTaskCounters::of_phase)
            .fold(WorkerTaskCounters::default(), WorkerTaskCounters::merged);
        let health = shard
            .sampler
            .as_mut()
            .map(|sampler| sampler.sample(now_ns))
            .unwrap_or_default();
        shard.worker.update(tasks, health, now_wall);

        self.publish_phase_updates(now_ns);
        self.maybe_publish_workers(now_ns, now_wall);
    }

    fn absorb_metrics(&mut self, update: ShardPresentationUpdate, shard_id: usize) {
        if !self.metrics_summary_lost {
            let absolute = update.ordinals.is_some();
            if self
                .has_absolute_ordinals
                .is_some_and(|mode| mode != absolute)
            {
                self.poison_metrics_summary();
            } else {
                self.has_absolute_ordinals = Some(absolute);
                // Both destinations hold expanded absolute rows in centralized
                // mode, including the first delta received during a snapshot.
                let destination = if self.summary_snapshot_pending {
                    &mut self.pending_metrics_delta
                } else {
                    &mut self.accumulator
                };
                let result = if destination.is_none() && !absolute {
                    *destination = Some(update.metrics_delta);
                    Ok(())
                } else {
                    let accumulator =
                        destination.get_or_insert_with(|| update.metrics_delta.empty_like());
                    match update.ordinals.as_deref() {
                        Some(ordinals) => {
                            accumulator.merge_rows_at_ordinals(&update.metrics_delta, ordinals)
                        }
                        None => accumulator.merge(&update.metrics_delta),
                    }
                };
                if let Err(error) = result {
                    tracing::debug!(%error, shard_id, "live metrics delta was not merged");
                    self.poison_metrics_summary();
                }
            }
        }
    }

    /// Every phase index every shard has reported, with each shard's latest
    /// statistics for it. A phase becomes visible only at full shard coverage,
    /// so a fast shard cannot expose a partial phase.
    fn covered_phases(&self) -> BTreeMap<usize, Vec<&PhaseStats>> {
        let mut covered = BTreeMap::new();
        if let Some(facts) = &self.centralized_phase_facts {
            return facts
                .phase_stats
                .iter()
                .map(|(&index, stats)| (index, vec![stats]))
                .collect();
        }
        let Some(first) = self.shards.first() else {
            return covered;
        };
        for &phase_index in first.facts.phase_stats.keys() {
            let stats: Option<Vec<&PhaseStats>> = self
                .shards
                .iter()
                .map(|shard| shard.facts.phase_stats.get(&phase_index))
                .collect();
            if let Some(stats) = stats {
                covered.insert(phase_index, stats);
            }
        }
        covered
    }

    fn publish_transitions(&mut self, now_wall: i64) -> bool {
        let mut transitions = Vec::new();
        for (phase_index, stats) in self.covered_phases() {
            // The run-wide state is the least advanced shard's; a terminal
            // reason other than `completed` wins over `completed`.
            let Some(least) = stats
                .iter()
                .min_by_key(|stats| phase_state_rank(phase_state_v2(stats.state)))
            else {
                continue;
            };
            let state = phase_state_v2(least.state);
            let reason = stats
                .iter()
                .filter_map(|stats| stats.completion_reason)
                .map(completion_reason_v2)
                .find(|reason| *reason != PhaseCompletionReasonV2::Completed)
                .or_else(|| least.completion_reason.map(completion_reason_v2));
            transitions.push((
                phase_index,
                least.phase_id.clone(),
                phase_kind_v2(least.kind),
                state,
                reason,
            ));
        }
        let mut emitted = false;
        for (phase_index, phase_name, phase_kind, state, reason) in transitions {
            let sequencer = &self.sequencer;
            let queue = self.events.lock_reliable();
            for event in self.states.advance(
                &self.benchmark_id,
                phase_index as u32,
                &phase_name,
                phase_kind,
                state,
                reason,
                now_wall,
                || sequencer.next(),
            ) {
                emitted = true;
                if let Err(outcome) = queue.enqueue(RunEventV2::PhaseState(event)) {
                    tracing::warn!(?outcome, "phase_state event was not queued");
                }
            }
        }
        emitted
    }

    fn publish_progress(&mut self, now_wall: i64) {
        let centralized = self.centralized_progress_facts();
        let facts: Vec<&ShardFacts> = match &centralized {
            Some(facts) => vec![facts],
            None => self.shards.iter().map(|shard| &shard.facts).collect(),
        };
        let merged: Vec<(usize, String, PhaseKindV2, PhaseProgressStatsV2)> = self
            .covered_phases()
            .into_keys()
            .filter_map(|phase_index| {
                merged_shard_progress(&facts, phase_index, &self.timeline, now_wall)
                    .map(|(name, kind, stats)| (phase_index, name, kind, stats))
            })
            .collect();
        for (phase_index, phase_name, phase_kind, stats) in merged {
            let revision = self.progress_revisions.entry(phase_index).or_insert(0);
            let event = PhaseProgressV2 {
                protocol_version: 2,
                event: RunEventKindV2::PhaseProgress,
                // Stamped at publication.
                sequence: 0,
                benchmark_id: self.benchmark_id.clone(),
                phase_index: phase_index as u32,
                phase_name,
                phase_kind,
                revision: *revision,
                observed_at_ns: now_wall,
                stats,
            };
            *revision += 1;
            self.events
                .publish_coalesced_with(&self.sequencer, |sequence| PhaseProgressV2 {
                    sequence,
                    ..event
                });
        }
    }

    fn maybe_publish_workers(&mut self, now_ns: i64, now_wall: i64) {
        if self
            .last_workers_ns
            .is_some_and(|last| now_ns.saturating_sub(last) < WORKER_HEALTH_INTERVAL_NS)
        {
            return;
        }
        self.last_workers_ns = Some(now_ns);
        let workers = self
            .shards
            .iter_mut()
            // Every shard has a stable row from the first table on; one that
            // has not reported yet stays in the oracle's initial `idle`.
            .map(|shard| {
                shard.worker.mark_stale(now_wall);
                shard.worker.entry()
            })
            .collect();
        let revision = self.worker_revision;
        self.worker_revision += 1;
        self.events
            .publish_coalesced_with(&self.sequencer, |sequence| WorkerStatusV2 {
                protocol_version: 2,
                event: RunEventKindV2::WorkerStatus,
                sequence,
                benchmark_id: self.benchmark_id.clone(),
                revision,
                observed_at_ns: now_wall,
                workers,
            });
    }

    /// The live-publish gate plus the cumulative accumulator MOVED OUT as an
    /// owned exact as-of-tick snapshot for off-thread summarization (an `O(1)`
    /// handoff — no coordinator-thread deep copy). Publish nothing until every
    /// shard has reported (the 1/1 worker-group coverage claim stays honest).
    /// While the snapshot is out, `absorb` folds incoming metrics deltas into
    /// the single pending aggregate; `restore_metrics_snapshot` merges it back
    /// once, preserving arrival order, so no record is lost or double-counted
    /// and a later tick always snapshots the freshest state.
    ///
    /// Exact stores only: a sketch store returns `None` so its run keeps the
    /// synchronous sequential absorb/summarize path — the bounded sketch
    /// summary is cheap, and its non-associative merge statistics must not
    /// change grouping.
    pub fn take_metrics_snapshot(&mut self) -> Option<MetricsAccumulator> {
        if self.metrics_summary_lost
            || self.summary_snapshot_pending
            || self.shards.iter().any(|shard| !shard.has_reported)
        {
            return None;
        }
        if self.accumulator.as_ref()?.column_store().sketch().is_some() {
            return None;
        }
        let snapshot = self.accumulator.take()?;
        self.summary_snapshot_pending = true;
        Some(snapshot)
    }

    /// Return a tick snapshot's accumulator to the live fold and merge the
    /// single pending aggregate of deltas absorbed while it computed — once,
    /// with its rows still in arrival order. The snapshot itself computed over
    /// owned state and never touched this fold.
    pub fn restore_metrics_snapshot(&mut self, snapshot: MetricsAccumulator) {
        if self.metrics_summary_lost {
            return;
        }
        debug_assert!(self.summary_snapshot_pending);
        debug_assert!(self.accumulator.is_none());
        self.summary_snapshot_pending = false;
        let mut accumulator = snapshot;
        if self.metrics_summary_lost {
            return;
        }
        if let Some(pending) = self.pending_metrics_delta.take() {
            let result = if self.has_absolute_ordinals == Some(true) {
                accumulator.merge_ordinals(&pending)
            } else {
                accumulator.merge(&pending)
            };
            if let Err(error) = result {
                tracing::debug!(%error, "live metrics deltas absorbed during a tick summary were not merged");
                self.poison_metrics_summary();
                return;
            }
        }
        self.accumulator = Some(accumulator);
    }

    /// Recover when a summary job never returned its snapshot (blocking-pool
    /// abort; a compute panic is contained inside the job and returns the
    /// accumulator normally): the pre-tick cumulative fold is destroyed with
    /// the task, so live metrics publishing is POISONED — no later publish may
    /// present a fold rebuilt from post-loss deltas as full-coverage
    /// cumulative state. Phase, progress, and worker-table publishing are
    /// unaffected: they never read the fold.
    pub fn poison_metrics_summary(&mut self) {
        self.summary_snapshot_pending = false;
        self.pending_metrics_delta = None;
        self.metrics_summary_lost = true;
    }

    /// Publish the run-scoped `metrics_snapshot` and `live_metrics` (plus the
    /// covered profiling phase's pair) from the cumulative exact accumulator,
    /// computing the summaries synchronously in place. Used on the final
    /// drain path (and by tests); the periodic tick instead summarizes an
    /// owned snapshot on the blocking pool (see `take_metrics_snapshot` and
    /// `sharded_scheduled::spawn_summary_job`). Never publishes after the fold
    /// was lost to an aborted summary job. Returns whether the run-scoped
    /// snapshot was handed to the writer.
    pub fn publish_metrics(&mut self, now_ns: i64) -> bool {
        if self.metrics_summary_lost || self.shards.iter().any(|shard| !shard.has_reported) {
            return false;
        }
        let Some(accumulator) = self.accumulator.as_ref() else {
            return false;
        };
        let summary = LiveTickSummary::compute(accumulator);
        self.publish_computed_summary(now_ns, summary)
    }

    /// The `(phase index, phase name)` of the profiling phase this
    /// coordinator publishes beside the run scope: the latest phase of the
    /// profiling kind that every shard has reported, or `None` while the run
    /// is still warming up.
    fn profiling_phase(&self) -> Option<(u32, String)> {
        self.covered_phases()
            .into_iter()
            .rev()
            .find_map(|(phase_index, stats)| {
                let stats = stats.first()?;
                (stats.kind == aiperf_workloads::timing::PhaseKind::Profiling)
                    .then(|| (phase_index as u32, stats.phase_id.clone()))
            })
    }

    /// Publish the `metrics_snapshot`/`live_metrics` pairs for summaries
    /// ALREADY computed as of `now_ns`: the run scope, then the covered
    /// profiling phase's scope (the single-thread publisher's order). This is
    /// the cheap coordinator-side tail — revision allocation, event assembly,
    /// and the coalescing publish stay on the coordinator thread whether the
    /// summaries were computed synchronously (final drain) or off-thread
    /// (periodic tick). Returns whether the run-scoped snapshot was handed to
    /// the writer.
    pub fn publish_computed_summary(&mut self, now_ns: i64, summary: LiveTickSummary) -> bool {
        if self.metrics_summary_lost {
            return false;
        }
        // A consumer joins each phase table with that phase's latest
        // `phase_progress` (the realtime block's counters and delta rate).
        // Progress otherwise publishes only once per worker-health interval,
        // so a faster live cadence would pair tables with stale counters;
        // refresh it at this instant, ahead of the tables, so each pair
        // describes one tick.
        self.last_progress_ns = Some(now_ns);
        self.publish_progress(self.timeline.wall_ns(now_ns));
        let LiveTickSummary { run, profiling } = summary;
        let revision = self.metrics_revision;
        let published = self.publish_scope(now_ns, SnapshotScopeV2::Run, revision, &run);
        if published {
            self.metrics_revision += 1;
        }
        if let Some((phase_index, phase_name)) = self.profiling_phase() {
            let revision = self
                .phase_metrics_revisions
                .get(&phase_index)
                .copied()
                .unwrap_or(0);
            let scope = SnapshotScopeV2::Phase {
                phase_index,
                phase_name,
            };
            if self.publish_scope(now_ns, scope, revision, &profiling) {
                self.phase_metrics_revisions
                    .insert(phase_index, revision + 1);
            }
        }
        published
    }

    /// Hand one scope's `metrics_snapshot`/`live_metrics` pair to the writer.
    /// Returns whether the snapshot was accepted.
    fn publish_scope(
        &self,
        now_ns: i64,
        scope: SnapshotScopeV2,
        revision: u64,
        summary: &AccumulatorSummary,
    ) -> bool {
        let metrics = live_metrics_from_summary(summary);
        let now_wall = self.timeline.wall_ns(now_ns);
        // Shards are not separate worker groups on the public wire.
        let coverage = SnapshotCoverageV2 {
            worker_groups_observed: 1,
            worker_groups_expected: 1,
            stale_worker_groups: Vec::new(),
        };
        // Built before the stamp lock; only the sequence is set under it.
        let snapshot = MetricsSnapshotV2 {
            protocol_version: 2,
            event: RunEventKindV2::MetricsSnapshot,
            sequence: 0,
            benchmark_id: self.benchmark_id.clone(),
            scope: scope.clone(),
            revision,
            observed_at_ns: now_wall,
            coverage: coverage.clone(),
            metrics: snapshot_metrics(&metrics),
        };
        let published = self
            .events
            .publish_coalesced_with(&self.sequencer, |sequence| MetricsSnapshotV2 {
                sequence,
                ..snapshot
            });
        self.events
            .publish_coalesced_with(&self.sequencer, |sequence| LiveMetricsV2 {
                profiling_final_sequence: None,
                protocol_version: 2,
                event: RunEventKindV2::LiveMetrics,
                sequence,
                benchmark_id: self.benchmark_id.clone(),
                scope,
                revision,
                observed_at_ns: now_wall,
                coverage,
                metrics,
            });
        published
    }

    /// Publish the final transitions, progress, and worker table once every
    /// shard has finished (independent of cadence).
    pub fn finish(&mut self, now_ns: i64) {
        let now_wall = self.timeline.wall_ns(now_ns);
        self.publish_transitions(now_wall);
        self.publish_progress(now_wall);
        self.last_workers_ns = None;
        self.maybe_publish_workers(now_ns, now_wall);
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests;
