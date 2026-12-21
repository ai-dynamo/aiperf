// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Kubernetes controller partial-checkpoint snapshots.
//!
//! The results sidecar serves this compact counter snapshot before final
//! readiness. It deliberately contains no `metrics` export: terminated-controller
//! salvage preserves the artifact and falls back to live CR status when no
//! metrics-shaped checkpoint is available.

use std::collections::BTreeMap;
use std::future::Future;
use std::path::Path;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

use aiperf_core::clock::{Clock, UtcMonotonicAnchor};
use aiperf_core::fsio::results_root::PreparedResultsRoot;
use aiperf_core::protocol::runner_v2::PhaseKindV2;
use serde::Serialize;

use crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2;

/// Oracle-compatible checkpoint filename below the run artifact directory.
#[cfg(any(test, feature = "test-util"))]
pub const PARTIAL_CHECKPOINT_FILENAME: &str = "profile_export_partial.json";
const PARTIAL_CHECKPOINT_RELATIVE_PATH: &str = "checkpoints/profile_export_partial.json";

/// One concrete phase instance in [`ProfileCheckpointSnapshot`].
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ProfileCheckpointPhase {
    phase: String,
    phase_index: u32,
    phase_name: String,
    total_records: u64,
    successful_request_count: u64,
    error_request_count: u64,
}

/// The cheap counter projection served while a Kubernetes run is in flight.
///
/// Fields and nullability match the oracle's `build_checkpoint_snapshot`; this
/// is not a partial `ProfileResults` or metrics export.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ProfileCheckpointSnapshot {
    partial: bool,
    written_ns: i64,
    total_records: u64,
    successful_request_count: u64,
    error_request_count: u64,
    start_ns: Option<i64>,
    end_ns: Option<i64>,
    phases: Vec<ProfileCheckpointPhase>,
}

#[derive(Default)]
struct PhaseCounters {
    successful: u64,
    errored: u64,
    start_ns: Option<i64>,
    end_by_group: BTreeMap<u32, Option<i64>>,
}

impl PhaseCounters {
    fn observe(
        &mut self,
        worker_group_id: u32,
        progress: &aiperf_core::protocol::runner_v2::event::PhaseProgressStatsV2,
    ) {
        self.successful = self.successful.saturating_add(progress.success_records);
        self.errored = self.errored.saturating_add(progress.error_records);
        self.start_ns = match (self.start_ns, progress.start_ns) {
            (Some(left), Some(right)) => Some(left.min(right)),
            (left, right) => left.or(right),
        };
        self.end_by_group
            .insert(worker_group_id, progress.requests_end_ns);
    }

    fn end_ns(&self) -> Option<i64> {
        self.end_by_group
            .values()
            .copied()
            .collect::<Option<Vec<_>>>()?
            .into_iter()
            .max()
    }

    fn total_records(&self) -> u64 {
        self.successful.saturating_add(self.errored)
    }
}

/// Build the native producer's exact snapshot schema from the latest live
/// worker-group states. Repeated phase identities fold in worker-group-id order.
/// Expected groups use IDs `0..expected_worker_groups`; an unreported group,
/// missing phase/progress, or eviction keeps that phase's end empty.
///
/// Within one snapshot each `(phase_index, phase_name)` is observed exactly
/// once. That is an invariant of the input, not something this fold can repair:
/// a repeated identity carries cumulative counters twice, and this fold would
/// add both. Authenticated transport and `ControllerLiveMerger::ingest` reject
/// a snapshot that repeats an identity, so every snapshot reaching this
/// projection is well-formed.
pub fn build_checkpoint_snapshot<'a>(
    groups: impl IntoIterator<Item = &'a WorkerGroupLiveSnapshotV2>,
    expected_worker_groups: u32,
    written_ns: i64,
) -> ProfileCheckpointSnapshot {
    let mut phases: BTreeMap<(u32, String), (PhaseKindV2, PhaseCounters)> = BTreeMap::new();
    for group in groups {
        for phase in &group.phases {
            let counters = &mut phases
                .entry((phase.phase_index, phase.phase_name.clone()))
                .or_insert_with(|| (phase.phase_kind, PhaseCounters::default()))
                .1;
            if let Some(progress) = phase.progress.as_ref() {
                counters.observe(group.worker_group_id, progress);
            }
        }
    }
    for (_, counters) in phases.values_mut() {
        for worker_group_id in 0..expected_worker_groups {
            counters.end_by_group.entry(worker_group_id).or_insert(None);
        }
    }

    let mut successful_request_count = 0_u64;
    let mut error_request_count = 0_u64;
    let mut start_ns: Option<i64> = None;
    let mut end_ns: Option<i64> = None;
    let phases = phases
        .into_iter()
        .map(|((phase_index, phase_name), (kind, counters))| {
            successful_request_count = successful_request_count.saturating_add(counters.successful);
            error_request_count = error_request_count.saturating_add(counters.errored);
            start_ns = match (start_ns, counters.start_ns) {
                (Some(left), Some(right)) => Some(left.min(right)),
                (left, right) => left.or(right),
            };
            end_ns = match (end_ns, counters.end_ns()) {
                (Some(left), Some(right)) => Some(left.max(right)),
                (left, right) => left.or(right),
            };
            ProfileCheckpointPhase {
                phase: match kind {
                    PhaseKindV2::Warmup => "warmup",
                    PhaseKindV2::Profiling => "profiling",
                }
                .to_owned(),
                phase_index,
                phase_name,
                total_records: counters.total_records(),
                successful_request_count: counters.successful,
                error_request_count: counters.errored,
            }
        })
        .collect();

    ProfileCheckpointSnapshot {
        partial: true,
        written_ns,
        total_records: successful_request_count.saturating_add(error_request_count),
        successful_request_count,
        error_request_count,
        start_ns,
        end_ns,
        phases,
    }
}

/// The next checkpoint deadline, or `None` when no timer or writer may exist.
pub(crate) fn partial_checkpoint_deadline(
    interval_ns: i64,
    is_kubernetes: bool,
    started_ns: i64,
) -> Option<i64> {
    (interval_ns > 0 && is_kubernetes).then_some(started_ns.saturating_add(interval_ns))
}

/// Arm a real checkpoint deadline on the injected clock. The disabled case is
/// a permanently pending future with no clock registration.
pub(crate) fn partial_checkpoint_sleep(
    clock: Rc<dyn Clock>,
    deadline_ns: Option<i64>,
) -> Pin<Box<dyn Future<Output = ()>>> {
    match deadline_ns {
        Some(deadline_ns) => clock.sleep_until(deadline_ns),
        None => Box::pin(std::future::pending()),
    }
}

/// Controller-owned periodic writer. `None` is the complete disabled state:
/// no deadline is armed for zero intervals or non-Kubernetes runs.
pub(crate) struct PartialCheckpointWriter {
    root: PreparedResultsRoot,
    expected_worker_groups: u32,
    last_total_records: Option<u64>,
    anchor: UtcMonotonicAnchor,
    activity: Arc<AtomicBool>,
    #[cfg(test)]
    test_gate: Option<(std::sync::mpsc::Sender<()>, std::sync::mpsc::Receiver<()>)>,
    #[cfg(test)]
    test_finished: Option<std::sync::mpsc::Sender<()>>,
}

impl PartialCheckpointWriter {
    pub(crate) fn new(
        root: PreparedResultsRoot,
        interval_ns: i64,
        is_kubernetes: bool,
        expected_worker_groups: u32,
        anchor: UtcMonotonicAnchor,
    ) -> Option<Self> {
        if interval_ns <= 0 || !is_kubernetes {
            return None;
        }
        Some(Self {
            root,
            expected_worker_groups,
            // The oracle starts at -1 so the first snapshot is written even
            // when no records have arrived yet.
            last_total_records: None,
            anchor,
            activity: Arc::new(AtomicBool::new(false)),
            #[cfg(test)]
            test_gate: None,
            #[cfg(test)]
            test_finished: None,
        })
    }

    /// Shared indication that a blocking filesystem generation is still running.
    pub(crate) fn activity(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.activity)
    }

    /// Write one due snapshot, returning true only when a new generation was
    /// published. Publication failure is advisory and does not fail the run.
    pub(crate) fn publish_due<'b>(
        &mut self,
        groups: impl IntoIterator<Item = &'b WorkerGroupLiveSnapshotV2>,
        now_ns: i64,
    ) -> bool {
        let written_ns = match self.anchor.utc_ns_at(now_ns) {
            Ok(written_ns) => written_ns,
            Err(error) => {
                tracing::warn!(%error, "Failed to write partial checkpoint: UTC projection failed");
                return false;
            }
        };
        let snapshot = build_checkpoint_snapshot(groups, self.expected_worker_groups, written_ns);
        if self.last_total_records == Some(snapshot.total_records) {
            return false;
        }
        // Match the oracle: a failed write is not retried until record progress
        // changes, and the last published file/mtime remains untouched.
        self.last_total_records = Some(snapshot.total_records);
        let bytes = match serde_json::to_vec(&snapshot) {
            Ok(bytes) => bytes,
            Err(error) => {
                tracing::warn!(%error, "Failed to encode partial checkpoint");
                return false;
            }
        };
        #[cfg(test)]
        if let Some((entered, release)) = self.test_gate.take() {
            let _ = entered.send(());
            let _ = release.recv();
        }
        if let Err(error) = self
            .root
            .publish_artifact_replace(Path::new(PARTIAL_CHECKPOINT_RELATIVE_PATH), &bytes)
        {
            tracing::warn!(
                error = %aiperf_core::model::exchange::redact::redact_diagnostic(format!("{error:#}")),
                "Failed to write partial checkpoint"
            );
            return false;
        }
        tracing::debug!(
            path = PARTIAL_CHECKPOINT_RELATIVE_PATH,
            total_records = snapshot.total_records,
            "Wrote partial checkpoint"
        );
        true
    }
}

async fn publish_checkpoint_generation(
    writer: PartialCheckpointWriter,
    latest: Vec<WorkerGroupLiveSnapshotV2>,
    now_ns: i64,
) -> Result<PartialCheckpointWriter, tokio::task::JoinError> {
    let activity = writer.activity();
    activity.store(true, Ordering::Relaxed);
    tokio::task::spawn_blocking(move || {
        let mut writer = writer;
        writer.publish_due(latest.iter(), now_ns);
        writer.activity.store(false, Ordering::Relaxed);
        #[cfg(test)]
        if let Some(finished) = &writer.test_finished {
            let _ = finished.send(());
        }
        writer
    })
    .await
}

const PARTIAL_CHECKPOINT_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// Bound controller teardown without cancelling an advisory filesystem write.
/// Tokio detaches any generation still running after the deadline; the activity
/// flag preserves that degraded condition in diagnostics.
pub(crate) fn shutdown_controller_runtime(
    runtime: tokio::runtime::Runtime,
    activity: Arc<AtomicBool>,
) {
    shutdown_controller_runtime_with_timeout(
        runtime,
        activity,
        PARTIAL_CHECKPOINT_SHUTDOWN_TIMEOUT,
    );
}

fn shutdown_controller_runtime_with_timeout(
    runtime: tokio::runtime::Runtime,
    activity: Arc<AtomicBool>,
    timeout: Duration,
) {
    runtime.shutdown_timeout(timeout);
    if activity.load(Ordering::Relaxed) {
        tracing::warn!(
            "Partial checkpoint write exceeded controller shutdown bound; latest checkpoint may remain incomplete"
        );
    }
}

/// Drive publication from a latest-value watch channel. Each write runs on a
/// blocking worker and is awaited only by this task, never by the controller's
/// transport-drain task. A newer generation supersedes queued intermediate ones.
pub(crate) fn spawn_partial_checkpoint_worker(
    mut writer: PartialCheckpointWriter,
    mut snapshots: tokio::sync::watch::Receiver<Vec<WorkerGroupLiveSnapshotV2>>,
    clock: Rc<dyn Clock>,
) -> tokio::task::JoinHandle<()> {
    tokio::task::spawn_local(async move {
        // The controller's delayed tick supplies the first merged generation.
        // Unchanged-count suppression applies to an early empty generation just
        // as it does to a later zero-record phase.
        loop {
            if snapshots.changed().await.is_err() {
                break;
            }
            let latest = snapshots.borrow_and_update().clone();
            let now_ns = clock.now_ns();
            let published = publish_checkpoint_generation(writer, latest, now_ns).await;
            match published {
                Ok(returned) => writer = returned,
                Err(error) => {
                    tracing::warn!(%error, "Partial checkpoint blocking worker failed");
                    break;
                }
            }
        }
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::distributed::heartbeat::MetricsHeartbeat;
    use aiperf_core::model::report::sketch::TDigest;
    use aiperf_core::protocol::runner_v2::PhaseLifecycleStateV2;
    use aiperf_core::protocol::runner_v2::event::PhaseProgressStatsV2;
    use serde_json::json;

    #[expect(
        clippy::too_many_arguments,
        reason = "test helper mirrors the full phase-progress fixture shape"
    )]
    fn live_snapshot(
        worker_group_id: u32,
        phase_index: u32,
        phase_name: &str,
        kind: PhaseKindV2,
        success_records: u64,
        error_records: u64,
        start_ns: Option<i64>,
        requests_end_ns: Option<i64>,
    ) -> WorkerGroupLiveSnapshotV2 {
        WorkerGroupLiveSnapshotV2 {
            protocol_version: 2,
            benchmark_id: "checkpoint-test".to_owned(),
            worker_group_id,
            revision: 0,
            observed_at_ns: 0,
            phases: vec![
                crate::distributed::worker_group::live::WorkerGroupPhaseStateV2 {
                    phase_index,
                    phase_name: phase_name.to_owned(),
                    phase_kind: kind,
                    revision: 0,
                    state: PhaseLifecycleStateV2::Started,
                    observed_at_ns: 0,
                    completion_reason: None,
                    progress: Some(PhaseProgressStatsV2 {
                        start_ns,
                        requests_end_ns,
                        success_records,
                        error_records,
                        ..Default::default()
                    }),
                },
            ],
            accumulator: crate::distributed::worker_group::live::MergeableAccumulatorV2 {
                schema_version: 1,
                heartbeat: MetricsHeartbeat {
                    observed_at_ns: 0,
                    counters: Default::default(),
                    saturation: Default::default(),
                    ttft_ms: TDigest::new(),
                    itl_ms: TDigest::new(),
                    latency_ms: TDigest::new(),
                },
            },
            health: None,
            gpus: Vec::new(),
            stream_chunks_received: None,
            records_folded: None,
            memory: None,
        }
    }

    fn anchor() -> UtcMonotonicAnchor {
        UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0).expect("valid test anchor")
    }

    #[test]
    fn duplicate_group_phase_entries_are_rejected_at_admission_and_never_double_count() {
        use crate::distributed::controller::ControllerLiveMerger;

        let mut merger = ControllerLiveMerger::new("checkpoint-test", 1);
        let group = live_snapshot(
            0,
            0,
            "profile",
            PhaseKindV2::Profiling,
            4,
            1,
            Some(20),
            Some(30),
        );
        assert!(merger.ingest(group.clone(), 10));

        // A peer that reports the same phase twice in one frame is malformed:
        // both entries carry cumulative counters, so the fold would add both
        // and double-count every counter unless admission refuses the frame.
        let mut duplicate = group;
        duplicate.revision = 1;
        duplicate.phases.push(duplicate.phases[0].clone());
        assert!(
            !merger.ingest(duplicate, 20),
            "a repeated phase identity must not be admitted"
        );

        let snapshot =
            build_checkpoint_snapshot(merger.group_snapshots().map(|(_, group, _)| group), 1, 50);

        assert_eq!(snapshot.successful_request_count, 4);
        assert_eq!(snapshot.error_request_count, 1);
        assert_eq!(snapshot.total_records, 5);
    }

    #[test]
    fn unique_phase_entry_projection_is_unchanged() {
        let group = live_snapshot(
            0,
            0,
            "profile",
            PhaseKindV2::Profiling,
            4,
            1,
            Some(20),
            Some(30),
        );

        let snapshot = build_checkpoint_snapshot([&group], 1, 50);

        assert_eq!(snapshot.successful_request_count, 4);
        assert_eq!(snapshot.error_request_count, 1);
        assert_eq!(snapshot.total_records, 5);
        assert_eq!(snapshot.phases.len(), 1);
        assert_eq!(snapshot.start_ns, Some(20));
        assert_eq!(snapshot.end_ns, Some(30));
    }

    fn run_local_test(future: impl std::future::Future<Output = ()>) {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("local test runtime");
        runtime.block_on(tokio::task::LocalSet::new().run_until(future));
    }

    #[test]
    fn snapshot_matches_the_oracle_counter_schema_and_folds_worker_groups() {
        let warmup = live_snapshot(
            0,
            0,
            "warmup",
            PhaseKindV2::Warmup,
            2,
            0,
            Some(20),
            Some(30),
        );
        let first = live_snapshot(
            0,
            1,
            "profile-a",
            PhaseKindV2::Profiling,
            4,
            1,
            Some(100),
            Some(200),
        );
        let second = live_snapshot(
            1,
            1,
            "profile-a",
            PhaseKindV2::Profiling,
            3,
            2,
            Some(90),
            Some(250),
        );
        let snapshot = build_checkpoint_snapshot([&warmup, &first, &second], 2, 999);

        assert_eq!(
            serde_json::to_value(snapshot).expect("snapshot JSON"),
            json!({
                "partial": true,
                "written_ns": 999,
                "total_records": 12,
                "successful_request_count": 9,
                "error_request_count": 3,
                "start_ns": 20,
                "end_ns": 250,
                "phases": [
                    {
                        "phase": "warmup",
                        "phase_index": 0,
                        "phase_name": "warmup",
                        "total_records": 2,
                        "successful_request_count": 2,
                        "error_request_count": 0,
                    },
                    {
                        "phase": "profiling",
                        "phase_index": 1,
                        "phase_name": "profile-a",
                        "total_records": 10,
                        "successful_request_count": 7,
                        "error_request_count": 3,
                    },
                ],
            })
        );
    }

    #[test]
    fn snapshot_end_waits_for_every_worker_group_in_the_phase() {
        let first = live_snapshot(
            0,
            0,
            "profiling",
            PhaseKindV2::Profiling,
            1,
            0,
            Some(20),
            Some(90),
        );
        let unfinished = live_snapshot(
            1,
            0,
            "profiling",
            PhaseKindV2::Profiling,
            2,
            0,
            Some(30),
            None,
        );
        let pending = build_checkpoint_snapshot([&first, &unfinished], 2, 999);
        assert_eq!(pending.end_ns, None);
        let mut empty_phase = unfinished.clone();
        empty_phase.phases.clear();
        let empty_pending = build_checkpoint_snapshot([&first, &empty_phase], 2, 999);
        assert_eq!(empty_pending.end_ns, None);
        let unreported = build_checkpoint_snapshot([&first], 2, 999);
        assert_eq!(unreported.end_ns, None);

        let finished = live_snapshot(
            1,
            0,
            "profiling",
            PhaseKindV2::Profiling,
            2,
            0,
            Some(30),
            Some(250),
        );
        let completed = build_checkpoint_snapshot([&first, &finished], 2, 999);
        assert_eq!(completed.end_ns, Some(250));
    }

    #[test]
    fn snapshot_end_is_the_latest_finished_phase_end() {
        let warmup = live_snapshot(
            0,
            0,
            "warmup",
            PhaseKindV2::Warmup,
            1,
            0,
            Some(20),
            Some(30),
        );
        let profiling = live_snapshot(
            0,
            1,
            "profiling",
            PhaseKindV2::Profiling,
            2,
            0,
            Some(40),
            None,
        );

        // The oracle folds only non-null phase ends; a running later phase does
        // not erase the completed warmup's timestamp.
        let snapshot = build_checkpoint_snapshot([&warmup, &profiling], 1, 999);
        assert_eq!(snapshot.end_ns, Some(30));
    }

    #[cfg(unix)]
    #[test]
    fn writer_grows_before_ready_and_unchanged_progress_preserves_mtime() {
        let temporary = tempfile::tempdir().expect("checkpoint root");
        let root = PreparedResultsRoot::prepare(temporary.path()).expect("prepared root");
        let checkpoint = temporary
            .path()
            .join("checkpoints/profile_export_partial.json");
        let mut writer = PartialCheckpointWriter::new(root, 5, true, 1, anchor())
            .expect("Kubernetes writer enabled");
        let idle = live_snapshot(0, 0, "profiling", PhaseKindV2::Profiling, 0, 0, None, None);

        assert!(writer.publish_due([&idle], 5));
        assert!(!temporary.path().join(".aiperf_results_ready.json").exists());
        let first = std::fs::read(&checkpoint).expect("initial checkpoint");
        let first_mtime = std::fs::metadata(&checkpoint)
            .and_then(|metadata| metadata.modified())
            .expect("initial mtime");
        let first_json: serde_json::Value = serde_json::from_slice(&first).expect("initial JSON");
        assert_eq!(first_json["total_records"], 0);
        assert_eq!(first_json["written_ns"], 1_700_000_000_000_000_005_i64);

        assert!(!writer.publish_due([&idle], 10));
        assert_eq!(
            std::fs::read(&checkpoint).expect("unchanged checkpoint"),
            first
        );
        assert_eq!(
            std::fs::metadata(&checkpoint)
                .and_then(|metadata| metadata.modified())
                .expect("unchanged mtime"),
            first_mtime
        );

        let progressed = live_snapshot(
            0,
            0,
            "profiling",
            PhaseKindV2::Profiling,
            2,
            1,
            Some(40),
            Some(50),
        );
        assert!(writer.publish_due([&progressed], 15));
        let grown: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&checkpoint).expect("grown checkpoint"))
                .expect("grown JSON");
        assert_eq!(grown["total_records"], 3);
        assert_eq!(grown["successful_request_count"], 2);
        assert_eq!(grown["error_request_count"], 1);
        assert_eq!(grown["written_ns"], 1_700_000_000_000_000_015_i64);
    }

    #[test]
    fn zero_and_non_kubernetes_disable_the_actual_sleep_path_without_spinning() {
        run_local_test(async {
            let clock = std::rc::Rc::new(aiperf_core::clock::sim_clock::SimClock::new());
            let temporary = tempfile::tempdir().expect("checkpoint root");

            for deadline in [
                partial_checkpoint_deadline(0, true, clock.now_ns()),
                partial_checkpoint_deadline(30, false, clock.now_ns()),
            ] {
                assert_eq!(deadline, None);
                let disabled = partial_checkpoint_sleep(clock.clone(), deadline);
                assert_eq!(clock.scheduled_count(), 0);
                drop(disabled);
                let ordinary_progress = tokio::spawn(async { 42 });
                assert_eq!(ordinary_progress.await.expect("ordinary progress"), 42);
            }
            assert!(
                !temporary
                    .path()
                    .join("checkpoints/profile_export_partial.json")
                    .exists()
            );

            // Non-vacuity: an enabled deadline on the same production helper arms
            // exactly one SimClock event and fires at the authored instant.
            let enabled = partial_checkpoint_deadline(5, true, clock.now_ns());
            let due = tokio::task::spawn_local(partial_checkpoint_sleep(clock.clone(), enabled));
            tokio::task::yield_now().await;
            assert_eq!(clock.scheduled_count(), 1);
            clock.advance_to(5);
            due.await.expect("enabled checkpoint deadline");
        });
    }

    #[cfg(unix)]
    #[test]
    fn write_failure_is_advisory_and_later_progress_can_publish() {
        let temporary = tempfile::tempdir().expect("checkpoint root");
        let root = PreparedResultsRoot::prepare(temporary.path()).expect("prepared root");
        let checkpoints = temporary.path().join("checkpoints");
        std::fs::create_dir(&checkpoints).expect("checkpoint directory");
        let destination = checkpoints.join(PARTIAL_CHECKPOINT_FILENAME);
        std::fs::create_dir(&destination).expect("block publication with a directory");
        let mut writer = PartialCheckpointWriter::new(root, 5, true, 1, anchor())
            .expect("Kubernetes writer enabled");
        let first = live_snapshot(0, 0, "profiling", PhaseKindV2::Profiling, 1, 0, None, None);

        assert!(!writer.publish_due([&first], 5));
        // Only the publication blocker remains: a failed replacement removes
        // its named temporary from the checkpoint directory.
        assert_eq!(
            std::fs::read_dir(&checkpoints)
                .expect("checkpoint directory after failed replacement")
                .count(),
            1
        );
        std::fs::remove_dir(&destination).expect("remove publication blocker");
        // The failed generation is not retried unchanged, matching the oracle.
        assert!(!writer.publish_due([&first], 10));
        assert!(!destination.exists());
        assert_eq!(
            std::fs::read_dir(&checkpoints)
                .expect("checkpoint directory after unchanged suppression")
                .count(),
            0
        );

        let progressed = live_snapshot(0, 0, "profiling", PhaseKindV2::Profiling, 2, 0, None, None);
        assert!(writer.publish_due([&progressed], 15));
        let published: serde_json::Value = serde_json::from_slice(
            &std::fs::read(&destination).expect("checkpoint after progress"),
        )
        .expect("published JSON");
        assert_eq!(published["total_records"], 2);
    }

    #[cfg(unix)]
    #[test]
    fn first_real_zero_record_generation_preserves_the_started_phase() {
        run_local_test(async {
            let temporary = tempfile::tempdir().expect("checkpoint root");
            let root = PreparedResultsRoot::prepare(temporary.path()).expect("prepared root");
            let writer = PartialCheckpointWriter::new(root, 5, true, 1, anchor())
                .expect("Kubernetes writer enabled");
            let clock = std::rc::Rc::new(aiperf_core::clock::sim_clock::SimClock::new());
            let (snapshots_tx, snapshots_rx) = tokio::sync::watch::channel(Vec::new());
            let worker = spawn_partial_checkpoint_worker(writer, snapshots_rx, clock.clone());
            let started = live_snapshot(
                0,
                0,
                "profiling",
                PhaseKindV2::Profiling,
                0,
                0,
                Some(40),
                None,
            );

            clock.advance_to(5);
            snapshots_tx
                .send(vec![started])
                .expect("queue first real zero-record generation");
            drop(snapshots_tx);
            worker.await.expect("checkpoint worker finishes");

            let published: serde_json::Value = serde_json::from_slice(
                &std::fs::read(temporary.path().join(PARTIAL_CHECKPOINT_RELATIVE_PATH))
                    .expect("published checkpoint"),
            )
            .expect("published JSON");
            assert_eq!(published["total_records"], 0);
            assert_eq!(published["start_ns"], 40);
            assert_eq!(published["phases"].as_array().map(Vec::len), Some(1));
            assert_eq!(published["phases"][0]["phase_name"], "profiling");
        });
    }

    #[cfg(unix)]
    #[test]
    fn blocked_checkpoint_write_does_not_stall_message_progress_or_runtime_teardown() {
        run_local_test(async {
            let temporary = tempfile::tempdir().expect("checkpoint root");
            let root = PreparedResultsRoot::prepare(temporary.path()).expect("prepared root");
            let (entered_tx, entered_rx) = std::sync::mpsc::channel();
            let (release_tx, release_rx) = std::sync::mpsc::channel();
            let mut writer = PartialCheckpointWriter::new(root, 5, true, 1, anchor())
                .expect("Kubernetes writer enabled");
            writer.test_gate = Some((entered_tx, release_rx));
            let clock = std::rc::Rc::new(aiperf_core::clock::sim_clock::SimClock::new());
            let (snapshots_tx, snapshots_rx) = tokio::sync::watch::channel(Vec::new());
            let worker = spawn_partial_checkpoint_worker(writer, snapshots_rx, clock.clone());
            clock.advance_to(5);
            let first = live_snapshot(0, 0, "profiling", PhaseKindV2::Profiling, 1, 0, None, None);
            snapshots_tx
                .send(vec![first])
                .expect("queue first snapshot");
            tokio::task::spawn_blocking(move || entered_rx.recv())
                .await
                .expect("writer gate task")
                .expect("writer entered the blocked publication");

            // This is the same independence the controller needs: an ordinary
            // transport/message future completes while the filesystem write is
            // blocked, and the latest-value channel accepts the next generation.
            let ordinary_progress = tokio::spawn(async { "transport drained" });
            assert_eq!(
                ordinary_progress.await.expect("ordinary progress"),
                "transport drained"
            );
            let second = live_snapshot(0, 0, "profiling", PhaseKindV2::Profiling, 2, 0, None, None);
            snapshots_tx
                .send(vec![second])
                .expect("queue newer generation");
            release_tx.send(()).expect("release blocked publication");
            drop(snapshots_tx);
            worker.await.expect("checkpoint worker finishes");

            let published: serde_json::Value = serde_json::from_slice(
                &std::fs::read(temporary.path().join(PARTIAL_CHECKPOINT_RELATIVE_PATH))
                    .expect("published checkpoint"),
            )
            .expect("published JSON");
            assert_eq!(published["total_records"], 2);
        });

        // A generation still inside its unabortable filesystem write must not
        // hold controller runtime teardown after cancellation or completion.
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("teardown test runtime");
        let local = tokio::task::LocalSet::new();
        let temporary = tempfile::tempdir().expect("teardown checkpoint root");
        let root = PreparedResultsRoot::prepare(temporary.path()).expect("prepared teardown root");
        let (entered_tx, entered_rx) = std::sync::mpsc::channel();
        let (release_tx, release_rx) = std::sync::mpsc::channel();
        let (finished_tx, finished_rx) = std::sync::mpsc::channel();
        let mut writer = PartialCheckpointWriter::new(root, 5, true, 1, anchor())
            .expect("Kubernetes teardown writer enabled");
        writer.test_gate = Some((entered_tx, release_rx));
        writer.test_finished = Some(finished_tx);
        let activity = writer.activity();
        let activity_observed = Arc::clone(&activity);
        let clock = std::rc::Rc::new(aiperf_core::clock::sim_clock::SimClock::new());
        let (snapshots_tx, snapshots_rx) = tokio::sync::watch::channel(Vec::new());
        runtime.block_on(local.run_until(async move {
            let _worker = spawn_partial_checkpoint_worker(writer, snapshots_rx, clock.clone());
            clock.advance_to(5);
            let first = live_snapshot(0, 0, "profiling", PhaseKindV2::Profiling, 1, 0, None, None);
            snapshots_tx
                .send(vec![first])
                .expect("queue teardown snapshot");
            tokio::task::spawn_blocking(move || entered_rx.recv())
                .await
                .expect("teardown writer gate task")
                .expect("teardown writer entered the blocked publication");
            drop(snapshots_tx);
            assert!(activity_observed.load(Ordering::Relaxed));
        }));
        drop(local);
        shutdown_controller_runtime_with_timeout(runtime, Arc::clone(&activity), Duration::ZERO);
        assert!(activity.load(Ordering::Relaxed));

        // Let the detached advisory write finish before removing its run root.
        release_tx.send(()).expect("release detached publication");
        finished_rx
            .recv()
            .expect("detached publication finished after runtime teardown");
        assert!(!activity.load(Ordering::Relaxed));
    }

    #[cfg(not(unix))]
    #[test]
    fn unsupported_atomic_replacement_is_advisory_and_writes_no_checkpoint() {
        let temporary = tempfile::tempdir().expect("checkpoint root");
        let root = PreparedResultsRoot::prepare(temporary.path()).expect("prepared root");
        let mut writer = PartialCheckpointWriter::new(root, 5, true, 1, anchor())
            .expect("Kubernetes writer enabled");
        let snapshot = live_snapshot(0, 0, "profiling", PhaseKindV2::Profiling, 1, 0, None, None);

        assert!(!writer.publish_due([&snapshot], 5));
        assert!(
            !temporary
                .path()
                .join(PARTIAL_CHECKPOINT_RELATIVE_PATH)
                .exists()
        );
    }

    #[cfg(unix)]
    #[test]
    fn replacement_is_atomic_and_never_follows_the_destination_symlink() {
        let temporary = tempfile::tempdir().expect("checkpoint root");
        let root = PreparedResultsRoot::prepare(temporary.path()).expect("prepared root");
        let checkpoints = temporary.path().join("checkpoints");
        std::fs::create_dir(&checkpoints).expect("checkpoint directory");
        let destination = checkpoints.join(PARTIAL_CHECKPOINT_FILENAME);
        let victim = temporary.path().join("victim.json");
        std::fs::write(&victim, b"do-not-overwrite").expect("symlink target");
        std::os::unix::fs::symlink(&victim, &destination).expect("destination symlink");
        let mut writer = PartialCheckpointWriter::new(root, 5, true, 1, anchor())
            .expect("Kubernetes writer enabled");
        let snapshot = live_snapshot(0, 0, "profiling", PhaseKindV2::Profiling, 1, 0, None, None);

        assert!(writer.publish_due([&snapshot], 5));
        assert_eq!(
            std::fs::read(&victim).expect("untouched symlink target"),
            b"do-not-overwrite"
        );
        assert!(
            !std::fs::symlink_metadata(&destination)
                .expect("published metadata")
                .file_type()
                .is_symlink()
        );
        let published: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&destination).expect("replacement checkpoint"))
                .expect("replacement JSON");
        assert_eq!(published["total_records"], 1);
    }
}
