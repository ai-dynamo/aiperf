// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clock-paced, worker-local reduction of live accumulator state into typed
//! `MetricsSnapshotV2` values, outside the request hot path.
//!
//! Each execution shard owns its
//! existing single-threaded live accumulator; `LiveFanout` folds into that
//! worker-local state without synchronization or an await on the completion
//! path. At the configured live interval, a clock-paced publisher snapshots
//! each shard ... The publisher offers that view to a dedicated stdout
//! writer.
//!
//! [`LivePublisherHandle`] is that publisher for one shard. It owns a
//! dedicated [`MetricsAccumulator`], fed the same completed-record facts
//! `super::live_fanout::LiveFanout` already folds into its other consumers, so
//! it never depends on any of those being attached. The accumulator and
//! per-scope cadence state are `RefCell`-guarded, never `Mutex`-guarded: this
//! runs worker-local inside `LiveFanout`'s existing single-threaded fold, and
//! no accumulator is shared across shard threads.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use std::collections::BTreeMap;

use aiperf_core::clock::Clock;
use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::host_probe::process_memory::ProcessMemoryScope;
use aiperf_core::model::metrics::window::ExportContext;
use aiperf_core::protocol::runner_v2::RunEventKindV2;
use aiperf_results::metrics::MetricsAccumulator;
use aiperf_workloads::timing::PhaseStats;
use {
    aiperf_core::model::metrics::MetricsConfig, aiperf_core::model::metrics::Phase,
    aiperf_core::model::metrics::RecordIngest,
};
use {
    aiperf_core::protocol::runner_v2::event::LiveMetricsV2,
    aiperf_core::protocol::runner_v2::event::MetricsSnapshotV2,
    aiperf_core::protocol::runner_v2::event::PhaseProgressV2,
    aiperf_core::protocol::runner_v2::event::RunEventV2,
    aiperf_core::protocol::runner_v2::event::SnapshotCoverageV2,
    aiperf_core::protocol::runner_v2::event::SnapshotScopeV2,
    aiperf_core::protocol::runner_v2::event::WorkerStatusV2,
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
    crate::capture::execute::live_presentation::live_metrics_from_summary,
    crate::capture::execute::live_presentation::phase_kind_v2,
    crate::capture::execute::live_presentation::phase_progress_stats,
    crate::capture::execute::live_presentation::phase_state_v2,
    crate::capture::execute::live_presentation::snapshot_metrics,
};
use {crate::kernel::event_writer::EventWriterHandle, crate::kernel::event_writer::Sequencer};

/// Internal worker-group heartbeat cadence. Distributed workers sample their
/// local state frequently; the controller gates user-visible snapshots at the
/// run's resolved 5s/30s (or explicitly configured) statistics interval.
pub const WORKER_GROUP_HEARTBEAT_INTERVAL: Duration = Duration::from_millis(250);

/// Coordinator-pinned root and the coordinator's actual publication decision.
/// The direct caller reads this once the successful terminal is settled; no
/// path is resolved again after the coordinator relinquishes readiness.
#[derive(Clone)]
pub struct CompleteReadinessHandoff {
    /// The root whose identity the coordinator pinned before benchmark work.
    pub results_root: Arc<aiperf_core::fsio::results_root::PreparedResultsRoot>,
    /// Whether the direct caller, rather than the coordinator or no one, owns
    /// complete-marker publication. Solo-debug worker partitions set false.
    pub caller_owns: bool,
}

/// The runtime-only, non-serializable identity a duplex `--execute-v2`
/// session already owns (spawned by `run_v2_direct_execute`) that a prepared
/// native run needs to construct a real [`LivePublisherHandle`] at the point
/// `super::live_fanout::LiveFanout` is built.
///
/// Threaded the same way `RunContext` already threads
/// `Option<aiperf_core::clock::cancellation::RunCancellation>`: attached
/// post-construction via `RunContext::with_live_publisher`, captured at
/// prepare time into the relevant `PreparedRunnerOperation`, and carried
/// alongside `cancellation` through every execution layer down to
/// `compose_sidecars::execute_native_inner`.
///
/// `sequencer` is `Arc`, not `Rc`: it must be the *same* shared,
/// process-wide [`Sequencer`] instance the direct engine's control-reader
/// thread already shares (`Arc<Sequencer>` in
/// `aiperf-engine`'s `execute_mode.rs`), because `Sequencer` assigns one
/// monotonically increasing counter for the *entire* stdout event stream --
/// a fresh, unrelated counter here would silently violate that "never
/// decreases" contract between `metrics_snapshot` and every other event this
/// process writes.
#[derive(Clone)]
pub struct LivePublisherInputs {
    /// The direct engine's single stdout writer thread handle.
    pub events: EventWriterHandle,
    /// The one per-process sequence counter shared by every stdout event.
    pub sequencer: Arc<Sequencer>,
    /// The run's live GPU telemetry switch, shared with the control authority.
    pub live_gpu_telemetry: Arc<crate::kernel::control_reader::LiveGpuTelemetry>,
    /// The validated owned-tree anchor for this session, or `None` when the
    /// caller supplied none or the supplied one was refused.
    ///
    /// Runtime-only and never serialized: the anchor names a live process
    /// instance, so a serialized copy would outlive what it names. `None` is
    /// not an error — the census then falls back to the current process and
    /// makes no owned-tree claim, because optional residency evidence must
    /// never fail a benchmark.
    pub owned_tree: Option<ProcessMemoryScope>,
    /// The run's on-demand census request cell, shared with the control
    /// authority (same instance pattern as `live_gpu_telemetry`). `None`
    /// means the control channel cannot trigger a census; a
    /// `capture_memory_inventory` command is then rejected as unavailable
    /// rather than silently dropped.
    pub memory_census_trigger:
        Option<Arc<aiperf_workloads::scheduling::memory_inventory::MemoryCensusTrigger>>,
    /// The caller owns the terminal control-failure fence and will publish
    /// complete readiness after it settles the outcome. Direct protocol
    /// execution sets this; workers and ordinary library callers do not.
    pub defer_complete_readiness_to_caller: bool,
    /// One-shot coordinator handoff containing both the pinned root and the
    /// actual publication disposition. Absence means the caller must not write
    /// a complete marker, including when the coordinator already published.
    pub complete_readiness: Arc<std::sync::OnceLock<CompleteReadinessHandoff>>,
}

/// Per-scope cadence and revision bookkeeping. `SnapshotScopeV2` carries
/// neither `Eq`/`Hash` nor `Ord` and its cardinality is always small (one run
/// scope plus a handful of phases), so a linear-scan `Vec` keyed by
/// `PartialEq` mirrors `event_writer::CoalescingSlot`'s own representation
/// choice for the same type.
struct ScopeState {
    scope: SnapshotScopeV2,
    /// Clock time of the last snapshot published for this scope, or of this
    /// scope's first observation when nothing has been published yet — the
    /// baseline a cadence gate compares against either way.
    last_published_ns: i64,
    /// Next revision to assign; increases by one on every snapshot actually
    /// published for this scope.
    revision: u64,
}

/// Clock-paced producer of every live presentation event for one
/// single-thread (`workers == 1`) execution: reliable `phase_state`
/// transitions, `phase_progress` at the phase runner's progress cadence,
/// `worker_status` at the oracle worker-health cadence, and `metrics_snapshot`
/// plus `live_metrics` at the run's live statistics cadence.
///
/// Fed by `super::live_fanout::LiveFanout::on_record`
/// through `Self::observe_record` and polled by
/// `super::live_fanout::LiveFanout`'s phase fold point through
/// `Self::observe_phase` and
/// `Self::maybe_snapshot`; every coalescable event is handed
/// to [`EventWriterHandle::publish_coalesced_with`].
pub struct LivePublisherHandle {
    events: EventWriterHandle,
    clock: Rc<dyn Clock>,
    timeline: LiveTimeline,
    live_interval_ns: i64,
    benchmark_id: String,
    sequencer: Arc<Sequencer>,
    accumulator: RefCell<MetricsAccumulator>,
    scopes: RefCell<Vec<ScopeState>>,
    phases: RefCell<PhaseBook>,
    worker: RefCell<LocalWorker>,
}

/// Latest per-phase scheduler statistics, folded record counters, lifecycle
/// emission state, and progress revisions.
#[derive(Default)]
struct PhaseBook {
    states: PhaseStateTracker,
    latest: BTreeMap<usize, PhaseStats>,
    records: BTreeMap<usize, RecordCounters>,
    progress_revisions: BTreeMap<usize, u64>,
}

/// The single execution unit of a `workers == 1` run: this engine process.
struct LocalWorker {
    tracker: WorkerStatusTracker,
    sampler: ProcSampler,
    last_sample_ns: Option<i64>,
    revision: u64,
}

impl LivePublisherHandle {
    /// Build a publisher that gates snapshot emission on `live_interval`
    /// elapsed clock time, projects timestamps through the run's UTC anchor,
    /// and assigns wire identity (`benchmark_id`, shared `sequencer`)
    /// matching the rest of this run's stdout event stream.
    pub fn new(
        events: EventWriterHandle,
        clock: Rc<dyn Clock>,
        run_utc_anchor: Option<UtcMonotonicAnchor>,
        live_interval: Duration,
        benchmark_id: String,
        sequencer: Arc<Sequencer>,
        metrics_config: MetricsConfig,
    ) -> Self {
        Self {
            events,
            clock,
            timeline: LiveTimeline::new(run_utc_anchor),
            live_interval_ns: i64::try_from(live_interval.as_nanos()).unwrap_or(i64::MAX),
            benchmark_id,
            sequencer,
            accumulator: RefCell::new(MetricsAccumulator::with_config(metrics_config)),
            scopes: RefCell::new(Vec::new()),
            phases: RefCell::new(PhaseBook::default()),
            worker: RefCell::new(LocalWorker {
                tracker: WorkerStatusTracker::new("worker_0"),
                sampler: ProcSampler::new(ProcTarget::CurrentProcess),
                last_sample_ns: None,
                revision: 0,
            }),
        }
    }

    /// Fold one completed record's ingest facts into this publisher's own
    /// worker-local accumulator and its phase's record counters. Kept as a
    /// separate accumulator instance so this publisher's data never depends on
    /// another live consumer being attached.
    pub fn observe_record(&self, ingest: &RecordIngest, execution_phase_index: Option<usize>) {
        // Live summaries only need aggregate facts; `request_index` is not a
        // stable run-global identity in completion order.
        self.accumulator
            .borrow_mut()
            .process_record_unindexed(ingest);
        let completed_tail = {
            let mut phases = self.phases.borrow_mut();
            execution_phase_index.and_then(|phase_index| {
                phases
                    .records
                    .entry(phase_index)
                    .or_default()
                    .observe(ingest);
                // Active phases publish at the scheduler's cadence. A completed
                // owner has no future callback to publish its late report tail.
                let phase_name = {
                    let stats = phases.latest.get(&phase_index)?;
                    if stats.state != aiperf_workloads::timing::PhaseState::Complete {
                        return None;
                    }
                    stats.phase_id.clone()
                };
                let now_wall = self.timeline.wall_ns(self.clock.now_ns());
                let progress = self.phase_progress(&mut phases, phase_index, now_wall);
                let scope = SnapshotScopeV2::Phase {
                    phase_index: phase_index as u32,
                    phase_name,
                };
                Some((progress, scope))
            })
        };
        if let Some((progress, scope)) = completed_tail {
            if let Some(progress) = progress {
                self.publish_progress(progress);
            }
            // The same late tail the progress publication above exists for: a
            // phase-scoped table published from the completion callback (or
            // from the cadence between callbacks) precedes these records, so
            // without this the phase's published table stays stale for the
            // rest of the run. The refresh only updates a table the cadence
            // already produced: a phase that never reached its first interval
            // never had a table, and the fold must not introduce one — the
            // cadence contract is the scheduler's, not the fold's.
            self.refresh_published_snapshot(scope);
        }
    }

    /// Observe one phase-runner callback: emit any new reliable `phase_state`
    /// transition, the phase's `phase_progress`, and, once per worker-health
    /// interval, the `worker_status` table.
    pub fn observe_phase(&self, stats: &PhaseStats) {
        let now = self.clock.now_ns();
        let now_wall = self.timeline.wall_ns(now);
        let phase_index = stats.phase_index;
        let phase_kind = phase_kind_v2(stats.kind);
        let progress = {
            let mut phases = self.phases.borrow_mut();
            phases.latest.insert(phase_index, stats.clone());
            let queue = self.events.lock_reliable();
            let transitions = phases.states.advance(
                &self.benchmark_id,
                phase_index as u32,
                &stats.phase_id,
                phase_kind,
                phase_state_v2(stats.state),
                stats.completion_reason.map(completion_reason_v2),
                now_wall,
                || self.sequencer.next(),
            );
            for transition in transitions {
                if let Err(outcome) = queue.enqueue(RunEventV2::PhaseState(transition)) {
                    tracing::warn!(?outcome, "phase_state event was not queued");
                }
            }
            drop(queue);
            self.phase_progress(&mut phases, phase_index, now_wall)
        };
        if let Some(progress) = progress {
            self.publish_progress(progress);
        }
        self.maybe_worker_status(now, now_wall);
    }

    fn phase_progress(
        &self,
        phases: &mut PhaseBook,
        phase_index: usize,
        now_wall: i64,
    ) -> Option<PhaseProgressV2> {
        let stats = phases.latest.get(&phase_index)?;
        let records = phases
            .records
            .get(&phase_index)
            .copied()
            .unwrap_or_default();
        let revision = phases.progress_revisions.entry(phase_index).or_insert(0);
        let progress = PhaseProgressV2 {
            protocol_version: 2,
            event: RunEventKindV2::PhaseProgress,
            sequence: 0,
            benchmark_id: self.benchmark_id.clone(),
            phase_index: phase_index as u32,
            phase_name: stats.phase_id.clone(),
            phase_kind: phase_kind_v2(stats.kind),
            revision: *revision,
            observed_at_ns: now_wall,
            stats: phase_progress_stats(stats, records, &self.timeline, now_wall),
        };
        *revision += 1;
        Some(progress)
    }

    fn publish_progress(&self, progress: PhaseProgressV2) {
        self.events
            .publish_coalesced_with(&self.sequencer, |sequence| PhaseProgressV2 {
                sequence,
                ..progress
            });
    }

    fn maybe_worker_status(&self, now: i64, now_wall: i64) {
        let mut worker = self.worker.borrow_mut();
        if worker
            .last_sample_ns
            .is_some_and(|last| now.saturating_sub(last) < WORKER_HEALTH_INTERVAL_NS)
        {
            return;
        }
        worker.last_sample_ns = Some(now);
        let tasks = self
            .phases
            .borrow()
            .latest
            .values()
            .map(WorkerTaskCounters::of_phase)
            .fold(WorkerTaskCounters::default(), WorkerTaskCounters::merged);
        // Off the record hot path: three bounded `/proc` reads per health tick.
        let health = worker.sampler.sample(now);
        worker.tracker.update(tasks, health, now_wall);
        let revision = worker.revision;
        worker.revision += 1;
        let event = WorkerStatusV2 {
            protocol_version: 2,
            event: RunEventKindV2::WorkerStatus,
            // Stamped at publication.
            sequence: 0,
            benchmark_id: self.benchmark_id.clone(),
            revision,
            observed_at_ns: now_wall,
            workers: vec![worker.tracker.entry()],
        };
        drop(worker);
        self.events
            .publish_coalesced_with(&self.sequencer, |sequence| WorkerStatusV2 {
                sequence,
                ..event
            });
    }

    /// Emit one `metrics_snapshot` and one `live_metrics` for `scope` if at
    /// least `live_interval` has elapsed since the last ones published for
    /// that scope — including the scope's first observation, which only
    /// establishes the cadence baseline and never itself publishes. Returns
    /// whether the snapshot was actually handed to the event writer. Both
    /// observations share the injected clock's UTC or virtual timeline reading.
    ///
    /// A phase scope summarizes the records of that phase's kind (warmup or
    /// profiling); the run scope summarizes every record this shard folded.
    pub fn maybe_snapshot(&self, scope: SnapshotScopeV2) -> bool {
        self.snapshot(scope, false)
    }

    /// Re-publish a scope's table for a completed phase's late fold, but only
    /// when the cadence already produced one: the fold refreshes data a
    /// published table predates; it never introduces a table for a phase that
    /// never reached its first interval (a short run under the default
    /// cadence publishes no phase tables at all).
    fn refresh_published_snapshot(&self, scope: SnapshotScopeV2) -> bool {
        let has_published = self
            .scopes
            .borrow()
            .iter()
            .any(|state| state.scope == scope && state.revision > 0);
        if !has_published {
            return false;
        }
        self.snapshot(scope, true)
    }

    /// Publishes `scope`'s snapshot, gated on the cadence interval unless
    /// `force`. A forced publication serves a completed phase's late tail:
    /// those records fold through the report join *after* the phase's
    /// completion callbacks have run, so no callback would publish them. Each
    /// late record forces another cumulative table for the same scope —
    /// successive updates, not duplicate frames — advancing its revision and
    /// resetting its cadence.
    fn snapshot(&self, scope: SnapshotScopeV2, force: bool) -> bool {
        let now = self.clock.now_ns();
        let mut scopes = self.scopes.borrow_mut();
        let existing = scopes.iter().position(|state| state.scope == scope);
        let (index, due) = match existing {
            Some(index) => {
                let due = force
                    || now.saturating_sub(scopes[index].last_published_ns) >= self.live_interval_ns;
                (index, due)
            }
            None => {
                scopes.push(ScopeState {
                    scope: scope.clone(),
                    last_published_ns: now,
                    revision: 0,
                });
                (scopes.len() - 1, force)
            }
        };
        if !due {
            return false;
        }
        let revision = scopes[index].revision;
        scopes[index].revision += 1;
        scopes[index].last_published_ns = now;
        drop(scopes);

        let summary = {
            let accumulator = self.accumulator.borrow();
            match &scope {
                SnapshotScopeV2::Run => accumulator.export_metric_results(&ExportContext::all()),
                SnapshotScopeV2::Phase { phase_index, .. } => {
                    let kind = self
                        .phases
                        .borrow()
                        .latest
                        .get(&(*phase_index as usize))
                        .map(|stats| stats.kind);
                    // The live fold keys records by phase kind (warmup vs
                    // profiling); it does not retain the authored phase index,
                    // so a phase scope summarizes every record of its kind.
                    match kind {
                        Some(aiperf_workloads::timing::PhaseKind::Warmup) => {
                            accumulator.export_metric_results(&ExportContext::phase(Phase::Warmup))
                        }
                        Some(aiperf_workloads::timing::PhaseKind::Profiling) => accumulator
                            .export_metric_results(&ExportContext::phase(Phase::Profiling)),
                        None => accumulator.export_metric_results(&ExportContext::all()),
                    }
                }
            }
        };
        let metrics = live_metrics_from_summary(&summary);
        let observed_at_ns = self.timeline.wall_ns(now);
        // Non-distributed local run: this shard is the only worker group
        // and is never stale relative to itself.
        let coverage = SnapshotCoverageV2 {
            worker_groups_observed: 1,
            worker_groups_expected: 1,
            stale_worker_groups: Vec::new(),
        };
        let event = MetricsSnapshotV2 {
            protocol_version: 2,
            event: RunEventKindV2::MetricsSnapshot,
            // Stamped at publication.
            sequence: 0,
            benchmark_id: self.benchmark_id.clone(),
            scope: scope.clone(),
            revision,
            observed_at_ns,
            coverage: coverage.clone(),
            metrics: snapshot_metrics(&metrics),
        };
        let published = self
            .events
            .publish_coalesced_with(&self.sequencer, |sequence| MetricsSnapshotV2 {
                sequence,
                ..event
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
                observed_at_ns,
                coverage,
                metrics,
            });
        published
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::clock::SimClock;
    use aiperf_core::model::metrics::Phase;

    use crate::kernel::event_writer;

    fn sample_ingest() -> RecordIngest {
        RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling)
    }

    /// A publisher wired to a discard sink — these tests exercise cadence
    /// gating and revision bookkeeping, not the writer thread itself (that's
    /// `event_writer`'s own coverage).
    fn publisher(clock: Rc<SimClock>, live_interval: Duration) -> LivePublisherHandle {
        let (events, _join) = event_writer::spawn(
            std::io::sink(),
            SimClock::new(),
            event_writer::EVENT_WRITE_DEADLINE,
        );
        LivePublisherHandle::new(
            events,
            clock,
            None,
            live_interval,
            "bm-1".to_string(),
            Arc::new(Sequencer::new()),
            MetricsConfig::default(),
        )
    }

    #[test]
    fn snapshot_is_produced_only_after_the_cadence_interval_elapses() {
        let clock = Rc::new(SimClock::new());
        let handle = publisher(clock.clone(), Duration::from_millis(100));
        handle.observe_record(&sample_ingest(), Some(0));

        assert!(!handle.maybe_snapshot(SnapshotScopeV2::Run));

        clock.advance_to(clock.now_ns() + Duration::from_millis(150).as_nanos() as i64);

        assert!(handle.maybe_snapshot(SnapshotScopeV2::Run));
    }

    #[test]
    fn cadence_and_revision_state_are_independent_per_scope() {
        let clock = Rc::new(SimClock::new());
        // A zero-length interval is due on every call after the first.
        let handle = publisher(clock.clone(), Duration::from_millis(0));
        handle.observe_record(&sample_ingest(), Some(0));

        let run_scope = SnapshotScopeV2::Run;
        let phase_scope = SnapshotScopeV2::Phase {
            phase_index: 0,
            phase_name: "profiling".to_string(),
        };

        // First observation of each scope only establishes the baseline —
        // publishing a snapshot for one scope must not affect the other's
        // untouched baseline.
        assert!(!handle.maybe_snapshot(run_scope.clone()));
        assert!(!handle.maybe_snapshot(phase_scope.clone()));

        assert!(handle.maybe_snapshot(run_scope.clone()));
        assert!(handle.maybe_snapshot(phase_scope.clone()));
    }

    #[test]
    fn revision_increases_only_on_an_actually_published_snapshot() {
        let clock = Rc::new(SimClock::new());
        let handle = publisher(clock.clone(), Duration::from_millis(100));
        handle.observe_record(&sample_ingest(), Some(0));

        let scope = SnapshotScopeV2::Run;
        assert!(!handle.maybe_snapshot(scope.clone()));
        // Still inside the interval: no publish, no revision bump.
        clock.advance_to(Duration::from_millis(50).as_nanos() as i64);
        assert!(!handle.maybe_snapshot(scope.clone()));

        clock.advance_to(Duration::from_millis(150).as_nanos() as i64);
        assert!(handle.maybe_snapshot(scope.clone()));
        // Immediately re-checking the same instant is not yet due again.
        assert!(!handle.maybe_snapshot(scope.clone()));

        clock.advance_to(Duration::from_millis(260).as_nanos() as i64);
        assert!(handle.maybe_snapshot(scope));
    }

    #[test]
    fn active_phase_record_progress_remains_callback_cadenced() {
        use event_writer::{
            CoalescedEvent,
            test_support::{drain_coalesced, recording_handle},
        };
        use {
            aiperf_workloads::timing::PhaseConfig, aiperf_workloads::timing::PhaseKind,
            aiperf_workloads::timing::PhaseLifecycle, aiperf_workloads::timing::PhaseProgress,
            aiperf_workloads::timing::StopConfig,
        };
        let clock = Rc::new(SimClock::new());
        let (events, _reliable) = recording_handle();
        let handle = LivePublisherHandle::new(
            events.clone(),
            clock.clone(),
            None,
            Duration::ZERO,
            "cadence".into(),
            Arc::new(Sequencer::new()),
            MetricsConfig::default(),
        );
        let config = PhaseConfig::new("active", PhaseKind::Profiling, StopConfig::default());
        let mut lifecycle = PhaseLifecycle::new(clock.clone(), &config);
        lifecycle.start().unwrap();
        let stats = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
        handle.observe_phase(&stats);
        let _ = drain_coalesced(&events);
        let mut ingest = sample_ingest();
        ingest.first_token_ns = Some(1_500_000);
        handle.observe_record(&ingest, Some(stats.phase_index));
        assert!(drain_coalesced(&events).is_empty());
        handle.observe_phase(&stats);
        let progress = drain_coalesced(&events)
            .into_iter()
            .find_map(|event| match event {
                CoalescedEvent::PhaseProgress(progress) => Some(progress),
                _ => None,
            })
            .unwrap();
        assert_eq!(progress.stats.success_records, 1);
    }

    #[test]
    fn late_records_publish_final_phase_progress_without_replaying_lifecycle() {
        use event_writer::{
            CoalescedEvent,
            test_support::{drain_coalesced, recording_handle},
        };
        use {
            aiperf_workloads::timing::PhaseCompletionReason, aiperf_workloads::timing::PhaseConfig,
            aiperf_workloads::timing::PhaseKind, aiperf_workloads::timing::PhaseLifecycle,
            aiperf_workloads::timing::PhaseProgress, aiperf_workloads::timing::StopConfig,
        };
        for kind in [PhaseKind::Warmup, PhaseKind::Profiling] {
            let clock = Rc::new(SimClock::new());
            let (events, reliable) = recording_handle();
            let handle = LivePublisherHandle::new(
                events.clone(),
                clock.clone(),
                None,
                Duration::ZERO,
                "late".into(),
                Arc::new(Sequencer::new()),
                MetricsConfig::default(),
            );
            let config = PhaseConfig::new("first", kind, StopConfig::default()).with_phase_index(0);
            let mut lifecycle = PhaseLifecycle::new(clock.clone(), &config);
            lifecycle.start().unwrap();
            clock.advance_to(100);
            lifecycle.mark_sending_complete(false).unwrap();
            lifecycle
                .mark_complete(PhaseCompletionReason::Completed)
                .unwrap();
            let stats = PhaseStats::snapshot(&config, &lifecycle, &PhaseProgress::new(config.stop));
            handle.observe_phase(&stats);
            let initial = drain_coalesced(&events)
                .into_iter()
                .find_map(|event| match event {
                    CoalescedEvent::PhaseProgress(progress) => Some(progress),
                    _ => None,
                })
                .unwrap();
            assert_eq!(initial.stats.success_records, 0);
            let next = PhaseConfig::new("second", PhaseKind::Profiling, StopConfig::default())
                .with_phase_index(1);
            let mut lifecycle = PhaseLifecycle::new(clock.clone(), &next);
            lifecycle.start().unwrap();
            handle.observe_phase(&PhaseStats::snapshot(
                &next,
                &lifecycle,
                &PhaseProgress::new(next.stop),
            ));
            drain_coalesced(&events);
            let transitions: Vec<_> = reliable.try_iter().collect();
            assert!(!transitions.is_empty());
            let mut ingest = RecordIngest::minimal(
                0,
                100,
                if kind == PhaseKind::Warmup {
                    Phase::Warmup
                } else {
                    Phase::Profiling
                },
            );
            ingest.first_token_ns = Some(10);
            ingest.phase_index = if kind == PhaseKind::Warmup {
                None
            } else {
                Some(7)
            };
            clock.advance_to(200);
            handle.observe_record(&ingest, Some(0));
            ingest.errored = true;
            handle.observe_record(&ingest, Some(0));
            ingest.errored = false;
            ingest.canceled = true;
            handle.observe_record(&ingest, Some(0));
            let published = drain_coalesced(&events)
                .into_iter()
                .find_map(|event| match event {
                    CoalescedEvent::PhaseProgress(progress) => Some(progress),
                    _ => None,
                })
                .unwrap();
            let raw = serde_json::to_value(&published).unwrap();
            assert_eq!(raw["phase_index"], 0);
            assert_eq!(raw["stats"]["success_records"], 1);
            assert_eq!(raw["stats"]["error_records"], 2);
            assert!(published.revision > initial.revision);
            assert!(published.sequence > initial.sequence);
            assert_eq!(published.stats.start_ns, initial.stats.start_ns);
            assert_eq!(
                published.stats.requests_end_ns,
                initial.stats.requests_end_ns
            );
            assert_eq!(
                published.stats.requests_completed,
                initial.stats.requests_completed
            );
            assert!(
                reliable.try_recv().is_err(),
                "late progress cannot replay lifecycle transitions"
            );
        }
    }

    /// A phase's last records fold through the report join *after* its
    /// completion callbacks, so the table published from those callbacks (or
    /// from the cadence between them) precedes them and is empty. The
    /// late-record hook must publish a table carrying them, or the phase's
    /// only table stays empty for the rest of the run — which is what a
    /// viewer of that phase's table would see.
    #[test]
    fn late_records_publish_the_phase_scoped_metrics_table() {
        use event_writer::{
            CoalescedEvent,
            test_support::{drain_coalesced, recording_handle},
        };
        use {
            aiperf_workloads::timing::PhaseCompletionReason, aiperf_workloads::timing::PhaseConfig,
            aiperf_workloads::timing::PhaseKind, aiperf_workloads::timing::PhaseLifecycle,
            aiperf_workloads::timing::PhaseProgress, aiperf_workloads::timing::StopConfig,
        };
        let clock = Rc::new(SimClock::new());
        let (events, _reliable) = recording_handle();
        let handle = LivePublisherHandle::new(
            events.clone(),
            clock.clone(),
            None,
            Duration::from_millis(100),
            "late-table".into(),
            Arc::new(Sequencer::new()),
            MetricsConfig::default(),
        );
        let config = PhaseConfig::new("profiling", PhaseKind::Profiling, StopConfig::default())
            .with_phase_index(0);
        let mut lifecycle = PhaseLifecycle::new(clock.clone(), &config);
        lifecycle.start().unwrap();
        clock.advance_to(100);
        lifecycle.mark_sending_complete(false).unwrap();
        lifecycle
            .mark_complete(PhaseCompletionReason::Completed)
            .unwrap();
        handle.observe_phase(&PhaseStats::snapshot(
            &config,
            &lifecycle,
            &PhaseProgress::new(config.stop),
        ));
        let phase_scope = SnapshotScopeV2::Phase {
            phase_index: 0,
            phase_name: "profiling".into(),
        };
        let live_table = |drained: Vec<CoalescedEvent>| {
            drained.into_iter().find_map(|event| match event {
                CoalescedEvent::LiveMetrics(table) => Some(table),
                _ => None,
            })
        };
        // The scope's first observation only establishes the cadence baseline.
        assert!(!handle.maybe_snapshot(phase_scope.clone()));
        clock.advance_to(clock.now_ns() + Duration::from_millis(150).as_nanos() as i64);
        // The completion callback's own table: due, and published before any
        // record of the phase has folded.
        assert!(handle.maybe_snapshot(phase_scope.clone()));
        let first = live_table(drain_coalesced(&events))
            .expect("the completion callback publishes the phase's table");
        assert!(
            first.metrics.is_empty(),
            "published before the phase's records folded"
        );

        // The phase's record folds inside the cadence interval: only the
        // late-record hook can publish it.
        handle.observe_record(&sample_ingest(), Some(0));
        let late_table = live_table(drain_coalesced(&events))
            .expect("the late record publishes a table for the phase");
        assert!(
            !late_table.metrics.is_empty(),
            "the late record's table carries the phase's records"
        );
        assert!(late_table.revision > first.revision);
    }

    /// A completed phase whose cadence never produced a table gets none from
    /// the fold either: the late-record hook refreshes a published table, it
    /// does not introduce one a run shorter than its live interval never had.
    #[test]
    fn late_records_do_not_introduce_a_table_the_cadence_never_published() {
        use event_writer::{
            CoalescedEvent,
            test_support::{drain_coalesced, recording_handle},
        };
        use {
            aiperf_workloads::timing::PhaseCompletionReason, aiperf_workloads::timing::PhaseConfig,
            aiperf_workloads::timing::PhaseKind, aiperf_workloads::timing::PhaseLifecycle,
            aiperf_workloads::timing::PhaseProgress, aiperf_workloads::timing::StopConfig,
        };
        let clock = Rc::new(SimClock::new());
        let (events, _reliable) = recording_handle();
        let handle = LivePublisherHandle::new(
            events.clone(),
            clock.clone(),
            None,
            // The unauthored live cadence is far longer than this run.
            Duration::from_secs(30),
            "no-table".into(),
            Arc::new(Sequencer::new()),
            MetricsConfig::default(),
        );
        let config = PhaseConfig::new("profiling", PhaseKind::Profiling, StopConfig::default())
            .with_phase_index(0);
        let mut lifecycle = PhaseLifecycle::new(clock.clone(), &config);
        lifecycle.start().unwrap();
        lifecycle.mark_sending_complete(false).unwrap();
        lifecycle
            .mark_complete(PhaseCompletionReason::Completed)
            .unwrap();
        handle.observe_phase(&PhaseStats::snapshot(
            &config,
            &lifecycle,
            &PhaseProgress::new(config.stop),
        ));
        let _ = drain_coalesced(&events);
        handle.observe_record(&sample_ingest(), Some(0));
        let published = drain_coalesced(&events);
        assert!(
            published.iter().all(|event| !matches!(
                event,
                CoalescedEvent::MetricsSnapshot(_) | CoalescedEvent::LiveMetrics(_)
            )),
            "the late fold introduced a table the cadence never published: {published:#?}"
        );
    }

    /// The live wire carries the sweep family only when the run renders it.
    /// A non-dashboard run drops it from the published `live_metrics` table;
    /// the dashboard run keeps it. The final export is unaffected either way.
    #[test]
    fn live_snapshot_sweeps_follow_the_run_ui_gate() {
        use event_writer::{
            CoalescedEvent,
            test_support::{drain_coalesced, recording_handle},
        };
        for live_sweeps in [false, true] {
            let clock = Rc::new(SimClock::new());
            let (events, _reliable) = recording_handle();
            let handle = LivePublisherHandle::new(
                events.clone(),
                clock.clone(),
                None,
                Duration::ZERO,
                "sweeps".into(),
                Arc::new(Sequencer::new()),
                MetricsConfig {
                    live_sweeps,
                    ..MetricsConfig::default()
                },
            );
            for index in 0..3i64 {
                let start = index * 300_000_000;
                let mut ingest =
                    RecordIngest::minimal(start, start + 150_000_000, Phase::Profiling);
                ingest.first_token_ns = Some(start + 20_000_000);
                ingest.last_content_ns = Some(start + 140_000_000);
                ingest.tokens.output = Some(4);
                handle.observe_record(&ingest, Some(0));
            }
            // The run scope's first observation only establishes the baseline.
            assert!(!handle.maybe_snapshot(SnapshotScopeV2::Run));
            clock.advance_to(clock.now_ns() + 1);
            assert!(handle.maybe_snapshot(SnapshotScopeV2::Run));
            let table = drain_coalesced(&events)
                .into_iter()
                .find_map(|event| match event {
                    CoalescedEvent::LiveMetrics(table) => Some(table),
                    _ => None,
                })
                .expect("the run scope publishes a live table");
            let has_sweeps = table
                .metrics
                .iter()
                .any(|metric| metric.tag == "effective_concurrency");
            assert_eq!(
                has_sweeps, live_sweeps,
                "the live table's sweep family must follow live_sweeps={live_sweeps}"
            );
        }
    }

    #[test]
    fn record_phase_provenance_never_uses_authored_or_current_identity() {
        let clock = Rc::new(SimClock::new());
        let handle = publisher(clock.clone(), Duration::ZERO);
        let config = aiperf_workloads::timing::PhaseConfig::new(
            "current",
            aiperf_workloads::timing::PhaseKind::Profiling,
            aiperf_workloads::timing::StopConfig::default(),
        )
        .with_phase_index(2);
        let mut lifecycle = aiperf_workloads::timing::PhaseLifecycle::new(clock, &config);
        lifecycle.start().unwrap();
        let stats = aiperf_workloads::timing::PhaseStats::snapshot(
            &config,
            &lifecycle,
            &aiperf_workloads::timing::PhaseProgress::new(config.stop),
        );
        handle.observe_phase(&stats);
        let mut ingest = sample_ingest();
        ingest.first_token_ns = Some(1_500_000);
        ingest.phase_index = Some(0);
        handle.observe_record(&ingest, Some(1));
        handle.observe_record(&ingest, None);
        let phases = handle.phases.borrow();
        assert_eq!(phases.records.get(&1).map(|counts| counts.success), Some(1));
        assert!(!phases.records.contains_key(&0));
        assert!(!phases.records.contains_key(&2));
        assert_eq!(ingest.phase_index, Some(0));
    }
}
