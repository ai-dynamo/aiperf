// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The distributed controller's duplex live presentation: run-wide
//! `phase_state` transitions, per-phase `phase_progress`, a `live_metrics`
//! table, one `worker_status` row per worker group (with the `/proc` health
//! each group samples of itself), and the concatenated `gpu_telemetry` table,
//! derived from the worker groups' latest live snapshots held by
//! [`ControllerLiveMerger`].
//!
//! Worker groups ship t-digest heartbeats rather than full metric folds, so
//! the live table here carries only the heartbeat-backed catalog metrics:
//! TTFT, ITL, and request latency (mean, exact min/max, sketch percentiles,
//! count) plus the successful request count.

use std::collections::BTreeMap;

use crate::kernel::event_writer::{EventWriterHandle, Sequencer};
use aiperf_core::clock::UtcMonotonicAnchor;
use aiperf_core::model::distributed::heartbeat::MetricsHeartbeat;
use aiperf_core::model::metrics::catalog::spec_for;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::model::report::sketch::TDigest;
use aiperf_core::protocol::runner_v2::event::{
    GpuTelemetryGpuV2, GpuTelemetryV2, LiveMetricV2, LiveMetricsV2, PhaseProgressStatsV2,
    PhaseProgressV2, RunEventV2, SnapshotCoverageV2, SnapshotScopeV2, WorkerStatusV2,
};
use aiperf_core::protocol::runner_v2::{
    PhaseCompletionReasonV2, PhaseLifecycleStateV2, RunEventKindV2,
};
use {
    crate::capture::execute::live_presentation::LiveTimeline,
    crate::capture::execute::live_presentation::PhaseStateTracker,
    crate::capture::execute::live_presentation::ProcessHealth,
    crate::capture::execute::live_presentation::WorkerStatusTracker,
    crate::capture::execute::live_presentation::WorkerTaskCounters,
    crate::capture::execute::live_presentation::derive_progress_rates,
    crate::capture::execute::live_presentation::merge_phase_progress,
};

use crate::distributed::controller::ControllerLiveMerger;
use crate::distributed::worker_group::live::WorkerGroupPhaseStateV2;

/// A phase's authored bounds, which only the controller knows under
/// controller-owned routing (worker groups run such phases unbounded).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(crate) struct PhaseExpectations {
    pub(crate) requests: Option<u64>,
    pub(crate) sessions: Option<u64>,
    pub(crate) duration_ns: Option<i64>,
}

/// Controller-thread publisher of the distributed live presentation.
pub(crate) struct ControllerPresentation {
    timeline: LiveTimeline,
    states: PhaseStateTracker,
    progress_revisions: BTreeMap<u32, u64>,
    workers: BTreeMap<u32, (WorkerStatusTracker, i64)>,
    worker_revision: u64,
    metrics_revision: u64,
    gpu_revision: u64,
    last_gpus: Option<Vec<GpuTelemetryGpuV2>>,
    /// The last census revision re-published per worker group (newest-only;
    /// a census superseded between ticks is never emitted twice).
    memory_revisions: BTreeMap<u32, u64>,
    /// Per phase index, bounds the merged progress lacks (controller-owned
    /// routing); empty when worker groups carry their own.
    expectations: BTreeMap<u32, PhaseExpectations>,
}

impl ControllerPresentation {
    /// A publisher projecting controller-clock readings through `anchor`.
    pub(crate) fn new(anchor: Option<UtcMonotonicAnchor>) -> Self {
        Self {
            timeline: LiveTimeline::new(anchor),
            states: PhaseStateTracker::default(),
            progress_revisions: BTreeMap::new(),
            workers: BTreeMap::new(),
            worker_revision: 0,
            metrics_revision: 0,
            gpu_revision: 0,
            last_gpus: None,
            memory_revisions: BTreeMap::new(),
            expectations: BTreeMap::new(),
        }
    }

    /// Fill the progress denominators (request budget, sessions, duration)
    /// that controller-owned worker groups cannot report, so rates and ETAs
    /// derive as for any other run.
    pub(crate) fn with_phase_expectations(
        mut self,
        expectations: BTreeMap<u32, PhaseExpectations>,
    ) -> Self {
        self.expectations = expectations;
        self
    }

    /// Publish every presentation event for one controller live tick at
    /// controller clock `now_ns`. Phase transitions and the metric table
    /// require full worker-group coverage; worker rows appear per group.
    ///
    /// A group whose latest snapshot is older than `stale_after_ns` (the
    /// controller's heartbeat-aware stale horizon) is reported `stale`.
    ///
    /// Within one tick, `phase_progress` rides AHEAD of that tick's
    /// `phase_state` transitions: the live-view reducer never reopens a
    /// terminal phase, so a phase's counters must reach consumers before its
    /// `complete` transition closes the row. A run shorter than the publish
    /// cadence may see only one tick — the final one — which then carries
    /// every phase's terminal state and final counters in this order.
    pub(crate) fn on_tick(
        &mut self,
        merger: &ControllerLiveMerger,
        events: &EventWriterHandle,
        sequencer: &Sequencer,
        now_ns: i64,
        stale_after_ns: i64,
    ) {
        let now_wall = self.timeline.wall_ns(now_ns);
        let benchmark_id = merger.benchmark_id();
        if merger.has_full_coverage() {
            let covered = covered_phases(merger, now_wall, &self.expectations);
            for (phase_index, phase_name, phase, progress) in &covered {
                let Some(stats) = progress else {
                    continue;
                };
                let revision = self.progress_revisions.entry(*phase_index).or_insert(0);
                events.publish_coalesced_with(sequencer, |sequence| PhaseProgressV2 {
                    protocol_version: 2,
                    event: RunEventKindV2::PhaseProgress,
                    sequence,
                    benchmark_id: benchmark_id.to_owned(),
                    phase_index: *phase_index,
                    phase_name: phase_name.clone(),
                    phase_kind: phase.phase_kind,
                    revision: *revision,
                    observed_at_ns: now_wall,
                    stats: stats.clone(),
                });
                *revision += 1;
            }
            for (phase_index, phase_name, phase, _) in &covered {
                let (phase_index, phase) = (*phase_index, phase.clone());
                let queue = events.lock_reliable();
                for event in self.states.advance(
                    benchmark_id,
                    phase_index,
                    phase_name,
                    phase.phase_kind,
                    phase.state,
                    phase.completion_reason,
                    now_wall,
                    || sequencer.next(),
                ) {
                    if let Err(outcome) = queue.enqueue(RunEventV2::PhaseState(event)) {
                        tracing::warn!(?outcome, "phase_state event was not queued");
                    }
                }
            }
            if let Some(heartbeat) = merger.merged_heartbeat() {
                let revision = self.metrics_revision;
                self.metrics_revision += 1;
                // Built before the stamp lock; only the sequence is set under it.
                let table = LiveMetricsV2 {
                    profiling_final_sequence: None,
                    protocol_version: 2,
                    event: RunEventKindV2::LiveMetrics,
                    sequence: 0,
                    benchmark_id: benchmark_id.to_owned(),
                    scope: SnapshotScopeV2::Run,
                    revision,
                    observed_at_ns: now_wall,
                    coverage: SnapshotCoverageV2 {
                        worker_groups_observed: merger.group_count(),
                        worker_groups_expected: merger.expected(),
                        // As the same tick's metrics_snapshot reports them.
                        stale_worker_groups: merger
                            .group_snapshots()
                            .filter(|(_, _, received_at_ns)| {
                                now_ns.saturating_sub(*received_at_ns) > stale_after_ns
                            })
                            .map(|(worker_group_id, _, _)| worker_group_id)
                            .collect(),
                    },
                    metrics: {
                        let mut metrics = heartbeat_live_metrics(&heartbeat);
                        if let Some(throughput) = request_throughput_metric(&covered, now_wall) {
                            metrics.push(throughput);
                            sort_by_display_order(&mut metrics);
                        }
                        metrics
                    },
                };
                events.publish_coalesced_with(sequencer, |sequence| LiveMetricsV2 {
                    sequence,
                    ..table
                });
            }
        }
        self.publish_gpus(merger, events, sequencer, now_wall);
        self.publish_memory_censuses(merger, events, sequencer);
        for (worker_group_id, snapshot, received_at_ns) in merger.group_snapshots() {
            let heartbeat = &snapshot.accumulator.heartbeat;
            let (tracker, last_received) =
                self.workers.entry(worker_group_id).or_insert_with(|| {
                    (
                        WorkerStatusTracker::new(format!("worker_group_{worker_group_id}")),
                        i64::MIN,
                    )
                });
            if received_at_ns > *last_received {
                *last_received = received_at_ns;
                tracker.update(
                    WorkerTaskCounters {
                        total: heartbeat.counters.issued,
                        completed: heartbeat.counters.completed,
                        failed: heartbeat.counters.errored,
                    },
                    snapshot
                        .health
                        .as_ref()
                        .map(|health| ProcessHealth {
                            cpu_percent: health.cpu_percent,
                            rss_bytes: health.rss_bytes,
                            read_chars: health.read_chars,
                            write_chars: health.write_chars,
                        })
                        .unwrap_or_default(),
                    self.timeline.wall_ns(received_at_ns),
                );
            }
            if now_ns.saturating_sub(received_at_ns) > stale_after_ns {
                tracker.force_stale();
            }
        }
        if self.workers.is_empty() {
            return;
        }
        let workers = self
            .workers
            .values_mut()
            .map(|(tracker, _)| {
                tracker.mark_stale(now_wall);
                tracker.entry()
            })
            .collect();
        let revision = self.worker_revision;
        self.worker_revision += 1;
        events.publish_coalesced_with(sequencer, |sequence| WorkerStatusV2 {
            protocol_version: 2,
            event: RunEventKindV2::WorkerStatus,
            sequence,
            benchmark_id: benchmark_id.to_owned(),
            revision,
            observed_at_ns: now_wall,
            workers,
        });
    }
}

impl ControllerPresentation {
    /// Publish every group's latest live GPU table as one `gpu_telemetry`
    /// event (groups in id order, each table already in the oracle display
    /// order), only when it changed and bounded to the event frame cap.
    fn publish_gpus(
        &mut self,
        merger: &ControllerLiveMerger,
        events: &EventWriterHandle,
        sequencer: &Sequencer,
        now_wall: i64,
    ) {
        let gpus: Vec<GpuTelemetryGpuV2> = merger
            .group_snapshots()
            .flat_map(|(_, snapshot, _)| snapshot.gpus.iter().cloned())
            .collect();
        if gpus.is_empty() || self.last_gpus.as_ref() == Some(&gpus) {
            return;
        }
        self.last_gpus = Some(gpus.clone());
        let mut event = GpuTelemetryV2 {
            protocol_version: 2,
            event: RunEventKindV2::GpuTelemetry,
            // Fitted at the widest sequence, stamped (no wider) at publication.
            sequence: u64::MAX,
            benchmark_id: merger.benchmark_id().to_owned(),
            revision: self.gpu_revision,
            observed_at_ns: now_wall,
            gpus,
            omitted_gpus: 0,
        };
        event.fit_to_frame();
        self.gpu_revision += 1;
        events.publish_coalesced_with(sequencer, |sequence| GpuTelemetryV2 { sequence, ..event });
    }

    /// Re-publish each group's newest completed retained-structure census as
    /// one `memory_inventory` event per group on the controller's own stream:
    /// the group's event verbatim except for the controller-stamped sequence
    /// and the producing `worker_group_id`. Censuses are never merged or
    /// summed across groups, and a group that has not published one emits
    /// nothing (absence, never a fabricated zero census). Only a census
    /// revision newer than the last forwarded one is re-published, so a
    /// census superseded between ticks is never emitted twice. Unlike the
    /// coalesced tables above, these enqueue individually so one group's
    /// census can never displace another's. A group's census revision is
    /// marked forwarded only once its event is queued, so a revision is never
    /// recorded as emitted before it actually is.
    fn publish_memory_censuses(
        &mut self,
        merger: &ControllerLiveMerger,
        events: &EventWriterHandle,
        sequencer: &Sequencer,
    ) {
        for (worker_group_id, snapshot, _) in merger.group_snapshots() {
            let Some(memory) = snapshot.memory.as_ref() else {
                continue;
            };
            if self
                .memory_revisions
                .get(&worker_group_id)
                .is_some_and(|revision| memory.revision <= *revision)
            {
                continue;
            }
            let revision = memory.revision;
            let event = memory.clone();
            // Stamped and queued as one step under the writer's stamp lock.
            let outcome = events.enqueue_reliable_with(sequencer, |sequence| {
                RunEventV2::MemoryInventory(
                    aiperf_core::protocol::runner_v2::event::MemoryInventoryV2 {
                        sequence,
                        worker_group_id: Some(worker_group_id),
                        ..event
                    },
                )
            });
            match outcome {
                Ok(()) => {
                    self.memory_revisions.insert(worker_group_id, revision);
                }
                Err(outcome) => {
                    // The reliable lane is unbounded, so an enqueue fails only
                    // when the writer is gone. The revision stays unforwarded,
                    // so a later tick retries it only if a replacement writer
                    // has been supplied.
                    tracing::warn!(
                        ?outcome,
                        worker_group_id,
                        "memory_inventory event was not queued; the writer is gone"
                    );
                }
            }
        }
    }
}

/// Every phase every worker group reports, merged to the least advanced
/// group's state (a terminal reason other than `completed` wins), with the
/// groups' per-phase progress merged at `now_wall` when every group carries
/// it.
///
/// Each group's progress is consistent at its own snapshot instant (its
/// shards' counters are read at one instant), and autonomous worker groups
/// own disjoint concurrency partitions, so summing groups never counts one
/// in-flight slot twice. Controller-owned routing can move credits between
/// groups within one snapshot interval, so a credit can briefly be counted by
/// both its old and new group.
fn covered_phases(
    merger: &ControllerLiveMerger,
    now_wall: i64,
    expectations: &BTreeMap<u32, PhaseExpectations>,
) -> Vec<(
    u32,
    String,
    WorkerGroupPhaseStateV2,
    Option<PhaseProgressStatsV2>,
)> {
    let groups: Vec<&[WorkerGroupPhaseStateV2]> = merger.group_phases().collect();
    let Some(first) = groups.first() else {
        return Vec::new();
    };
    let mut covered = Vec::new();
    for phase in first.iter() {
        let matching: Option<Vec<&WorkerGroupPhaseStateV2>> = groups
            .iter()
            .map(|phases| {
                phases.iter().find(|candidate| {
                    candidate.phase_index == phase.phase_index
                        && candidate.phase_name == phase.phase_name
                })
            })
            .collect();
        let Some(matching) = matching else {
            continue;
        };
        let Some(least) = matching.iter().min_by_key(|phase| state_rank(phase.state)) else {
            continue;
        };
        let mut merged = (*least).clone();
        merged.completion_reason = matching
            .iter()
            .filter_map(|phase| phase.completion_reason)
            .find(|reason| *reason != PhaseCompletionReasonV2::Completed)
            .or(least.completion_reason);
        let progress = matching
            .iter()
            .map(|phase| phase.progress.clone())
            .collect::<Option<Vec<_>>>()
            .map(|parts| {
                let mut merged = merge_phase_progress(&parts);
                if let Some(bounds) = expectations.get(&phase.phase_index) {
                    merged.total_expected_requests =
                        merged.total_expected_requests.or(bounds.requests);
                    merged.expected_num_sessions = merged.expected_num_sessions.or(bounds.sessions);
                    #[allow(clippy::cast_precision_loss)]
                    let duration_sec = bounds.duration_ns.map(|ns| ns as f64 / 1e9);
                    merged.expected_duration_sec = merged.expected_duration_sec.or(duration_sec);
                }
                derive_progress_rates(&mut merged, now_wall);
                merged
            });
        covered.push((
            phase.phase_index,
            phase.phase_name.clone(),
            merged,
            progress,
        ));
    }
    covered
}

fn state_rank(state: PhaseLifecycleStateV2) -> u8 {
    match state {
        PhaseLifecycleStateV2::Created => 0,
        PhaseLifecycleStateV2::Started => 1,
        PhaseLifecycleStateV2::SendingComplete => 2,
        PhaseLifecycleStateV2::Complete => 3,
    }
}

/// The heartbeat-backed catalog live metrics, in catalog display order.
pub(crate) fn heartbeat_live_metrics(heartbeat: &MetricsHeartbeat) -> Vec<LiveMetricV2> {
    let mut metrics: Vec<LiveMetricV2> = [
        (MetricTagId::TimeToFirstToken, &heartbeat.ttft_ms),
        (MetricTagId::InterTokenLatency, &heartbeat.itl_ms),
        (MetricTagId::RequestLatency, &heartbeat.latency_ms),
    ]
    .into_iter()
    .filter(|(_, sketch)| !sketch.is_empty())
    .map(|(tag, sketch)| sketch_metric(tag, sketch))
    .collect();
    metrics.push(LiveMetricV2 {
        avg: Some(heartbeat.counters.completed as f64),
        ..catalog_metric(MetricTagId::RequestCount)
    });
    // `completed_request_count` (successes plus errors) is the error-rate
    // denominator the operator's diagnosis reads off the live table, and
    // `request_error_rate` (a percent) is the only error signal present on
    // every payload path. Both follow from the heartbeat's own counters.
    let completed = heartbeat
        .counters
        .completed
        .saturating_add(heartbeat.counters.errored);
    metrics.push(LiveMetricV2 {
        avg: Some(completed as f64),
        ..catalog_metric(MetricTagId::CompletedRequestCount)
    });
    if completed > 0 {
        metrics.push(LiveMetricV2 {
            avg: Some(heartbeat.counters.errored as f64 / completed as f64 * 100.0),
            ..catalog_metric(MetricTagId::RequestErrorRate)
        });
    }
    sort_by_display_order(&mut metrics);
    metrics
}

fn sort_by_display_order(metrics: &mut [LiveMetricV2]) {
    metrics.sort_by_key(|metric| {
        aiperf_core::model::report::metric_tag::MetricTagId::resolve(&metric.tag)
            .and_then(|tag| spec_for(tag).display_order())
            .unwrap_or(u32::MAX)
    });
}

/// Successfully folded profiling requests per second over the earliest started
/// profiling phase's elapsed time, or `None` before profiling starts. Scheduler
/// completions include errors; run-wide heartbeat counts also include warmup.
fn request_throughput_metric(
    covered: &[(
        u32,
        String,
        WorkerGroupPhaseStateV2,
        Option<PhaseProgressStatsV2>,
    )],
    now_wall: i64,
) -> Option<LiveMetricV2> {
    let start_ns = covered
        .iter()
        .filter(|(_, _, phase, _)| {
            matches!(
                phase.phase_kind,
                aiperf_core::protocol::runner_v2::PhaseKindV2::Profiling
            )
        })
        .filter_map(|(_, _, _, progress)| progress.as_ref()?.start_ns)
        .min()?;
    let elapsed_ns = now_wall
        .checked_sub(start_ns)
        .filter(|elapsed| *elapsed > 0)?;
    let successful_requests = covered
        .iter()
        .filter(|(_, _, phase, _)| {
            matches!(
                phase.phase_kind,
                aiperf_core::protocol::runner_v2::PhaseKindV2::Profiling
            )
        })
        .filter_map(|(_, _, _, progress)| {
            progress.as_ref().map(|progress| progress.success_records)
        })
        .sum::<u64>();
    Some(LiveMetricV2 {
        avg: Some(successful_requests as f64 / (elapsed_ns as f64 / 1e9)),
        ..catalog_metric(MetricTagId::RequestThroughput)
    })
}

fn catalog_metric(tag: MetricTagId) -> LiveMetricV2 {
    let spec = spec_for(tag);
    LiveMetricV2 {
        tag: tag.as_str().to_owned(),
        header: spec.header().to_owned(),
        unit: spec
            .display_unit()
            .unwrap_or_else(|| spec.unit())
            .as_str()
            .to_owned(),
        avg: None,
        min: None,
        max: None,
        p1: None,
        p5: None,
        p10: None,
        p25: None,
        p50: None,
        p75: None,
        p90: None,
        p95: None,
        p99: None,
        std: None,
        count: None,
        sum: None,
        current: None,
    }
}

fn sketch_metric(tag: MetricTagId, sketch: &TDigest) -> LiveMetricV2 {
    let finite = |value: Option<f64>| value.filter(|value| value.is_finite());
    let quantiles = sketch.quantiles(&[0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]);
    LiveMetricV2 {
        avg: finite(sketch.mean()),
        min: finite(sketch.min()),
        max: finite(sketch.max()),
        p1: finite(quantiles[0]),
        p5: finite(quantiles[1]),
        p10: finite(quantiles[2]),
        p25: finite(quantiles[3]),
        p50: finite(quantiles[4]),
        p75: finite(quantiles[5]),
        p90: finite(quantiles[6]),
        p95: finite(quantiles[7]),
        p99: finite(quantiles[8]),
        count: Some(sketch.count()),
        ..catalog_metric(tag)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::distributed::heartbeat::{
        HeartbeatAccumulator, HeartbeatCounters, HeartbeatSaturation,
    };

    #[test]
    fn heartbeat_live_metrics_are_catalog_tagged_in_display_units() {
        let mut accumulator = HeartbeatAccumulator::new();
        accumulator.observe(Some(10.0), [1.0, 3.0], Some(20.0));
        accumulator.observe(Some(30.0), [5.0], Some(40.0));
        let heartbeat = accumulator.snapshot(
            0,
            HeartbeatCounters {
                issued: 2,
                completed: 2,
                errored: 0,
            },
            HeartbeatSaturation::default(),
        );
        let metrics = heartbeat_live_metrics(&heartbeat);
        let tags: Vec<&str> = metrics.iter().map(|metric| metric.tag.as_str()).collect();
        // The latency rows and `request_count` keep their catalog display order.
        let original: Vec<&str> = tags
            .iter()
            .copied()
            .filter(|tag| {
                matches!(
                    *tag,
                    "time_to_first_token"
                        | "request_latency"
                        | "inter_token_latency"
                        | "request_count"
                )
            })
            .collect();
        assert_eq!(
            original,
            [
                "time_to_first_token",
                "request_latency",
                "inter_token_latency",
                "request_count"
            ]
        );
        // The counters also yield the error-rate denominator and the rate.
        assert!(tags.contains(&"completed_request_count"), "{tags:?}");
        assert!(tags.contains(&"request_error_rate"), "{tags:?}");
        let metric = |tag: &str| metrics.iter().find(|metric| metric.tag == tag).unwrap();
        let ttft = metric("time_to_first_token");
        assert_eq!(ttft.unit, "ms");
        assert_eq!(
            (ttft.avg, ttft.min, ttft.max),
            (Some(20.0), Some(10.0), Some(30.0))
        );
        assert_eq!(ttft.count, Some(2));
        assert_eq!(metric("request_count").avg, Some(2.0));
        assert_eq!(metric("request_count").min, None);
        assert_eq!(metric("completed_request_count").avg, Some(2.0));
        assert_eq!(metric("request_error_rate").avg, Some(0.0));
    }

    #[test]
    fn heartbeat_request_count_uses_success_outcomes_without_latency_samples() {
        let heartbeat = HeartbeatAccumulator::new().snapshot(
            0,
            HeartbeatCounters {
                issued: 5,
                completed: 3,
                errored: 2,
            },
            HeartbeatSaturation::default(),
        );
        let metrics = heartbeat_live_metrics(&heartbeat);
        // No latency sketches: only the counter-derived rows remain.
        let metric = |tag: &str| metrics.iter().find(|metric| metric.tag == tag).unwrap();
        assert_eq!(metrics.len(), 3, "{metrics:?}");
        assert_eq!(metric("request_count").avg, Some(3.0));
        assert_eq!(metric("completed_request_count").avg, Some(5.0));
        assert_eq!(metric("request_error_rate").avg, Some(40.0));
    }

    #[test]
    fn serialized_heartbeat_live_table_matches_final_timing_statistics() {
        let mut accumulator = HeartbeatAccumulator::new();
        let mut final_metrics = aiperf_results::metrics::MetricsAccumulator::new();
        for latency_ms in [100, 200, 300] {
            let mut record = aiperf_core::model::metrics::RecordIngest::minimal(
                0,
                (latency_ms + 40) * 1_000_000,
                aiperf_core::model::metrics::Phase::Profiling,
            );
            record.set_token_arrivals(&[20_000_000, latency_ms * 1_000_000]);
            record.last_content_ns = Some(latency_ms * 1_000_000);
            record.tokens.output = Some(10);
            record.usage.completion_tokens = Some(99);
            record.tokens.first_content_chunk_tokens = Some(4);
            let _ = crate::kernel::heartbeat_lane::observe_ingest(
                &mut accumulator,
                &record,
                aiperf_core::model::metrics::capabilities::Capabilities::all(),
            );
            final_metrics.process_record(&record);
        }
        let heartbeat = accumulator.snapshot(
            0,
            crate::kernel::heartbeat_lane::counters_from_metrics(&final_metrics),
            HeartbeatSaturation::default(),
        );
        let raw = serde_json::to_value(heartbeat_live_metrics(&heartbeat)).unwrap();
        let request_count = raw
            .as_array()
            .unwrap()
            .iter()
            .find(|metric| metric["tag"] == "request_count")
            .unwrap();
        let summary = final_metrics.summarize();
        assert_eq!(
            request_count["avg"].as_f64(),
            summary.finite_value(MetricTagId::RequestCount)
        );
        for tag in [
            MetricTagId::TimeToFirstToken,
            MetricTagId::RequestLatency,
            MetricTagId::InterTokenLatency,
        ] {
            let metric = raw
                .as_array()
                .unwrap()
                .iter()
                .find(|metric| metric["tag"] == tag.as_str())
                .unwrap();
            let expected = summary.result(tag).unwrap().distribution().unwrap();
            assert_eq!(metric["unit"], "ms");
            assert_eq!(metric["count"].as_u64(), Some(expected.count as u64));
            for (key, expected) in [
                ("avg", &expected.avg),
                ("min", &expected.min),
                ("max", &expected.max),
            ] {
                let actual = metric[key].as_f64().unwrap();
                assert!(
                    (actual - expected.as_f64().unwrap()).abs() < 1e-12,
                    "{tag:?} {key}"
                );
            }
        }
    }

    #[derive(Clone, Default)]
    struct Frames(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for Frames {
        fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
            self.0.lock().unwrap().extend_from_slice(bytes);
            Ok(bytes.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    fn group(
        worker_group_id: u32,
        state: PhaseLifecycleStateV2,
        failed: u64,
    ) -> crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2 {
        let mut accumulator = HeartbeatAccumulator::new();
        accumulator.observe(Some(10.0), [1.0], Some(20.0));
        crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2 {
            protocol_version: 2,
            benchmark_id: "bm-dist".to_owned(),
            worker_group_id,
            revision: 1,
            observed_at_ns: 0,
            phases: vec![WorkerGroupPhaseStateV2 {
                phase_index: 0,
                phase_name: "profiling".to_owned(),
                phase_kind: aiperf_core::protocol::runner_v2::PhaseKindV2::Profiling,
                revision: 0,
                state,
                observed_at_ns: 0,
                completion_reason: None,
                progress: None,
            }],
            accumulator: crate::distributed::worker_group::live::MergeableAccumulatorV2 {
                schema_version: 1,
                heartbeat: accumulator.snapshot(
                    0,
                    HeartbeatCounters {
                        issued: 10,
                        completed: 4,
                        errored: failed,
                    },
                    HeartbeatSaturation::default(),
                ),
            },
            health: None,
            gpus: Vec::new(),
            stream_chunks_received: None,
            records_folded: None,
            memory: None,
        }
    }

    #[test]
    fn tick_publishes_least_advanced_phase_state_metrics_and_group_rows() {
        let frames = Frames::default();
        let (events, join) = crate::kernel::event_writer::spawn(
            frames.clone(),
            aiperf_core::clock::SimClock::new(),
            crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
        );
        let sequencer = Sequencer::new();
        let mut merger = ControllerLiveMerger::new("bm-dist", 2);
        let mut presentation = ControllerPresentation::new(None);
        assert!(merger.ingest(group(0, PhaseLifecycleStateV2::SendingComplete, 0), 5));
        // Partial coverage: only a worker row, no phase or metric table.
        presentation.on_tick(&merger, &events, &sequencer, 10, i64::MAX);
        assert!(merger.ingest(group(1, PhaseLifecycleStateV2::Started, 1), 15));
        presentation.on_tick(&merger, &events, &sequencer, 20, i64::MAX);
        drop(events);
        join.join().unwrap();
        let raw = frames.0.lock().unwrap();
        let frames: Vec<serde_json::Value> = std::str::from_utf8(&raw)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        let states: Vec<&str> = frames
            .iter()
            .filter(|frame| frame["event"] == "phase_state")
            .map(|frame| frame["state"].as_str().unwrap())
            .collect();
        assert_eq!(states, ["created", "started"]);
        let live = frames
            .iter()
            .find(|frame| frame["event"] == "live_metrics")
            .expect("live_metrics at full coverage");
        assert_eq!(live["coverage"]["worker_groups_observed"], 2);
        let workers = frames
            .iter()
            .rfind(|frame| frame["event"] == "worker_status")
            .expect("worker_status");
        assert_eq!(workers["workers"][0]["worker_id"], "worker_group_0");
        assert_eq!(workers["workers"][1]["status"], "error");
        assert!(workers["workers"][1]["cpu_percent"].is_null());
    }

    #[test]
    fn tick_republishes_each_groups_newest_census_verbatim_under_its_identity() {
        use aiperf_core::protocol::runner_v2::event::{
            MemoryInventoryClassV2, MemoryInventoryCoverageV2, MemoryInventoryPointV2,
            MemoryInventoryV2,
        };

        let census = |revision: u64, worker_id: &str| MemoryInventoryV2 {
            protocol_version: 2,
            event: RunEventKindV2::MemoryInventory,
            sequence: 0,
            benchmark_id: "bm-dist".to_owned(),
            worker_group_id: None,
            revision,
            observed_at_ns: 1_700_000_020_000_000_000,
            point: MemoryInventoryPointV2::Admission,
            coverage: MemoryInventoryCoverageV2 {
                classes_present: vec![MemoryInventoryClassV2::PlansArenas],
                classes_absent: vec![MemoryInventoryClassV2::ActiveSinks],
                workers_expected: 1,
                workers_observed: 1,
                workers_unavailable: Vec::new(),
                residency_note: None,
            },
            scopes: vec![
                aiperf_core::host_probe::memory_footprint::MemorySnapshotDiagnostic {
                    scope: aiperf_core::host_probe::memory_footprint::MemorySnapshotScope::Worker {
                        worker_id: worker_id.to_owned(),
                    },
                    sampled_at_unix_ns: 1_700_000_020_000_000_000,
                    footprint: None,
                    process: None,
                    omitted_components: 0,
                },
            ],
            omitted_scopes: 0,
        };
        let frames = Frames::default();
        let (events, join) = crate::kernel::event_writer::spawn(
            frames.clone(),
            aiperf_core::clock::SimClock::new(),
            crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
        );
        let sequencer = Sequencer::new();
        let mut merger = ControllerLiveMerger::new("bm-dist", 2);
        let mut presentation = ControllerPresentation::new(None);

        // Group 0 carries a completed census; group 1 has not published one.
        let mut with_census = group(0, PhaseLifecycleStateV2::Started, 0);
        with_census.memory = Some(census(0, "worker_0"));
        assert!(merger.ingest(with_census, 5));
        assert!(merger.ingest(group(1, PhaseLifecycleStateV2::Started, 0), 5));
        presentation.on_tick(&merger, &events, &sequencer, 10, i64::MAX);

        // A repeated tick over the same census re-publishes nothing.
        presentation.on_tick(&merger, &events, &sequencer, 20, i64::MAX);

        // A newer census from group 0 re-publishes under its own revision.
        let mut newer = group(0, PhaseLifecycleStateV2::Started, 0);
        newer.revision = 2;
        newer.memory = Some(census(1, "worker_0"));
        assert!(merger.ingest(newer, 25));
        presentation.on_tick(&merger, &events, &sequencer, 30, i64::MAX);

        drop(events);
        join.join().unwrap();
        let frames = frames_of(&frames);
        let censuses: Vec<&serde_json::Value> = frames
            .iter()
            .filter(|frame| frame["event"] == "memory_inventory")
            .collect();
        assert_eq!(
            censuses.len(),
            2,
            "one event per group census revision, never one per tick"
        );
        // Per-group identity is explicit; the group's own scopes and coverage
        // ride verbatim (no prefixing, merging, or summing at the controller).
        assert_eq!(censuses[0]["worker_group_id"], 0);
        assert_eq!(censuses[0]["revision"], 0);
        assert_eq!(censuses[1]["worker_group_id"], 0);
        assert_eq!(censuses[1]["revision"], 1);
        for frame in &censuses {
            assert_eq!(frame["scopes"][0]["scope"]["worker_id"], "worker_0");
            assert_eq!(frame["coverage"]["workers_observed"], 1);
        }
        // Group 1 never published a census: nothing was emitted for it, and
        // no cross-group total exists anywhere in the stream.
        assert!(
            censuses.iter().all(|frame| frame["worker_group_id"] != 1),
            "a group without a census emits nothing"
        );
        // The controller stamps its own sequence; the group's census revision
        // is preserved rather than renumbered.
        assert!(
            censuses[0]["sequence"].as_u64().unwrap() < censuses[1]["sequence"].as_u64().unwrap()
        );
    }

    fn progress(sent: u64, completed: u64, total: u64) -> PhaseProgressStatsV2 {
        PhaseProgressStatsV2 {
            start_ns: Some(1_000_000_000),
            requests_sent: sent,
            requests_completed: completed,
            total_expected_requests: Some(total),
            success_records: completed,
            ..PhaseProgressStatsV2::default()
        }
    }

    fn frames_of(frames: &Frames) -> Vec<serde_json::Value> {
        let raw = frames.0.lock().unwrap();
        std::str::from_utf8(&raw)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect()
    }

    #[test]
    fn tick_merges_per_phase_progress_health_and_gpus_and_marks_stale_groups() {
        let frames = Frames::default();
        let (events, join) = crate::kernel::event_writer::spawn(
            frames.clone(),
            aiperf_core::clock::SimClock::new(),
            crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
        );
        let sequencer = Sequencer::new();
        let mut merger = ControllerLiveMerger::new("bm-dist", 2);
        let mut presentation = ControllerPresentation::new(None);
        let gpu = |index: u32| GpuTelemetryGpuV2 {
            endpoint: format!("http://node{index}:9400/metrics"),
            gpu_index: 0,
            gpu_uuid: format!("GPU-{index}"),
            model: "H100".to_owned(),
            metrics: Vec::new(),
        };
        for (worker_group_id, sent, completed, cpu) in [(0, 10, 6, 20.0), (1, 8, 2, 30.0)] {
            let mut snapshot = group(worker_group_id, PhaseLifecycleStateV2::Started, 0);
            snapshot.phases[0].progress = Some(progress(sent, completed, 50));
            snapshot.health = Some(
                crate::distributed::worker_group::live::WorkerGroupHealthV2 {
                    cpu_percent: Some(cpu),
                    rss_bytes: Some(1 << 20),
                    read_chars: Some(1),
                    write_chars: Some(2),
                },
            );
            snapshot.gpus = vec![gpu(worker_group_id)];
            // Group 1 last reported long before the tick.
            let received_at = if worker_group_id == 0 { 9 } else { 1 };
            assert!(merger.ingest(snapshot, received_at));
        }
        // 5ns stale horizon: group 1 (received at 1) is stale at tick 10.
        presentation.on_tick(&merger, &events, &sequencer, 10, 5);
        drop(events);
        join.join().unwrap();
        let frames = frames_of(&frames);
        let progress = frames
            .iter()
            .find(|frame| frame["event"] == "phase_progress")
            .expect("phase_progress at full coverage");
        assert_eq!(progress["phase_name"], "profiling");
        assert_eq!(progress["stats"]["requests_sent"], 18);
        assert_eq!(progress["stats"]["requests_completed"], 8);
        assert_eq!(progress["stats"]["total_expected_requests"], 100);
        assert_eq!(progress["stats"]["success_records"], 8);
        let workers = frames
            .iter()
            .find(|frame| frame["event"] == "worker_status")
            .expect("worker_status");
        assert_eq!(workers["workers"][0]["worker_id"], "worker_group_0");
        assert_eq!(workers["workers"][0]["cpu_percent"], 20.0);
        assert_eq!(workers["workers"][0]["rss_bytes"], 1 << 20);
        assert_eq!(workers["workers"][1]["status"], "stale");
        let gpus = frames
            .iter()
            .find(|frame| frame["event"] == "gpu_telemetry")
            .expect("gpu_telemetry");
        assert_eq!(gpus["gpus"].as_array().unwrap().len(), 2);
        assert_eq!(gpus["gpus"][1]["gpu_uuid"], "GPU-1");
        assert_eq!(gpus["omitted_gpus"], 0);
    }

    #[test]
    fn tick_publishes_final_progress_before_the_phases_terminal_transition() {
        // A run shorter than the publish cadence may see exactly one tick
        // carrying terminal phase states. The live-view reducer never reopens
        // a terminal phase, so the tick's `phase_progress` — carrying the
        // final counters — must be emitted ahead of that tick's `phase_state`
        // transitions or the counters are discarded on arrival.
        let frames = Frames::default();
        let (events, join) = crate::kernel::event_writer::spawn(
            frames.clone(),
            aiperf_core::clock::SimClock::new(),
            crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
        );
        let sequencer = Sequencer::new();
        let mut merger = ControllerLiveMerger::new("bm-dist", 2);
        let mut presentation = ControllerPresentation::new(None);
        for worker_group_id in 0..2 {
            let mut snapshot = group(worker_group_id, PhaseLifecycleStateV2::Complete, 0);
            snapshot.phases[0].progress = Some(progress(10, 10, 10));
            assert!(merger.ingest(snapshot, 9));
        }
        presentation.on_tick(&merger, &events, &sequencer, 10, i64::MAX);
        drop(events);
        join.join().unwrap();
        let frames = frames_of(&frames);
        let progress_at = frames
            .iter()
            .position(|frame| frame["event"] == "phase_progress")
            .expect("phase_progress at full coverage");
        let first_state_at = frames
            .iter()
            .position(|frame| frame["event"] == "phase_state")
            .expect("phase_state at full coverage");
        assert!(
            progress_at < first_state_at,
            "a tick's progress must precede its transitions: {frames:?}"
        );
        let progress = &frames[progress_at];
        assert_eq!(progress["stats"]["requests_sent"], 20);
        assert_eq!(progress["stats"]["requests_completed"], 20);
        assert_eq!(progress["stats"]["total_expected_requests"], 20);
        let states: Vec<&str> = frames
            .iter()
            .filter(|frame| frame["event"] == "phase_state")
            .map(|frame| frame["state"].as_str().unwrap())
            .collect();
        // The terminal-only observation still synthesizes the full lifecycle.
        assert_eq!(
            states,
            ["created", "started", "sending_complete", "complete"]
        );
    }

    #[test]
    fn controller_owned_bounds_give_unbounded_group_progress_its_rates() {
        let frames = Frames::default();
        let (events, join) = crate::kernel::event_writer::spawn(
            frames.clone(),
            aiperf_core::clock::SimClock::new(),
            crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
        );
        let sequencer = Sequencer::new();
        let mut merger = ControllerLiveMerger::new("bm-dist", 2);
        let mut presentation =
            ControllerPresentation::new(None).with_phase_expectations(BTreeMap::from([(
                0,
                PhaseExpectations {
                    requests: Some(100),
                    sessions: None,
                    duration_ns: None,
                },
            )]));
        for (worker_group_id, sent, completed) in [(0, 10, 6), (1, 8, 2)] {
            let mut snapshot = group(worker_group_id, PhaseLifecycleStateV2::Started, 0);
            // Controller-owned groups run the phase unbounded.
            let mut stats = progress(sent, completed, 50);
            stats.total_expected_requests = None;
            snapshot.phases[0].progress = Some(stats);
            assert!(merger.ingest(snapshot, 9));
        }
        // Two seconds after the phase started (progress starts at 1s).
        presentation.on_tick(&merger, &events, &sequencer, 3_000_000_000, i64::MAX);
        drop(events);
        join.join().unwrap();
        let frames = frames_of(&frames);
        let progress = frames
            .iter()
            .find(|frame| frame["event"] == "phase_progress")
            .expect("phase_progress at full coverage");
        assert_eq!(progress["stats"]["total_expected_requests"], 100);
        // 8 completed in 2 s.
        assert_eq!(progress["stats"]["requests_per_second"], 4.0, "{progress}");
    }

    /// The latest published run-scope `live_metrics` row for `tag`.
    fn live_metric_of(frames: &[serde_json::Value], tag: &str) -> Option<serde_json::Value> {
        frames
            .iter()
            .rfind(|frame| frame["event"] == "live_metrics")?["metrics"]
            .as_array()?
            .iter()
            .find(|metric| metric["tag"] == tag)
            .cloned()
    }

    /// The oracle's live table carries `completed_request_count` (successes
    /// plus errors, the error-rate denominator the operator's diagnosis reads)
    /// and `request_error_rate` (a percent), not only the latency sketches and
    /// `request_count`. Both are derivable from the heartbeat's counters.
    #[test]
    fn live_table_carries_completed_count_and_error_rate_from_the_heartbeat() {
        let frames = Frames::default();
        let (events, join) = crate::kernel::event_writer::spawn(
            frames.clone(),
            aiperf_core::clock::SimClock::new(),
            crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
        );
        let sequencer = Sequencer::new();
        let mut merger = ControllerLiveMerger::new("bm-dist", 2);
        let mut presentation = ControllerPresentation::new(None);
        // Four successes per group; one and three errors: 8 ok + 4 err.
        for (worker_group_id, errors) in [(0, 1), (1, 3)] {
            assert!(merger.ingest(
                group(worker_group_id, PhaseLifecycleStateV2::Started, errors),
                9
            ));
        }
        presentation.on_tick(&merger, &events, &sequencer, 10, i64::MAX);
        drop(events);
        join.join().unwrap();
        let frames = frames_of(&frames);
        assert_eq!(
            live_metric_of(&frames, "request_count").expect("request_count")["avg"].as_f64(),
            Some(8.0)
        );
        let completed = live_metric_of(&frames, "completed_request_count")
            .expect("the live table carries completed_request_count");
        assert_eq!(completed["avg"].as_f64(), Some(12.0), "{completed}");
        let rate = live_metric_of(&frames, "request_error_rate")
            .expect("the live table carries request_error_rate");
        let value = rate["avg"].as_f64().expect("rate avg");
        assert!((value - 100.0 * 4.0 / 12.0).abs() < 1e-9, "{rate}");
        let spec = spec_for(MetricTagId::RequestErrorRate);
        assert_eq!(
            rate["unit"],
            spec.display_unit().unwrap_or_else(|| spec.unit()).as_str()
        );
    }

    /// Emitted profiling throughput counts successful records, not errored
    /// scheduler completions or the heartbeat's additional warmup successes.
    #[test]
    fn live_table_request_throughput_uses_successes_with_or_without_errors() {
        for errors_by_group in [[0, 0], [1, 3]] {
            let frames = Frames::default();
            let (events, join) = crate::kernel::event_writer::spawn(
                frames.clone(),
                aiperf_core::clock::SimClock::new(),
                crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
            );
            let sequencer = Sequencer::new();
            let mut merger = ControllerLiveMerger::new("bm-dist", 2);
            let mut presentation = ControllerPresentation::new(None);
            for (worker_group_id, errors) in (0..2).zip(errors_by_group) {
                let mut snapshot = group(worker_group_id, PhaseLifecycleStateV2::Started, errors);
                snapshot.phases[0].phase_index = 1;
                let mut stats = progress(5 + errors, 4 + errors, 50);
                stats.request_errors = errors;
                stats.success_records = 4;
                stats.error_records = errors;
                snapshot.phases[0].progress = Some(stats);
                let mut warmup = snapshot.phases[0].clone();
                warmup.phase_index = 0;
                warmup.phase_name = "warmup".to_owned();
                warmup.phase_kind = aiperf_core::protocol::runner_v2::PhaseKindV2::Warmup;
                warmup.progress = Some(PhaseProgressStatsV2 {
                    start_ns: Some(0),
                    ..progress(10, 10, 10)
                });
                snapshot.phases.push(warmup);
                // Heartbeat counters span warmup and profiling, unlike the
                // throughput window: ten warmup plus four profiling successes.
                snapshot.accumulator.heartbeat.counters.completed = 14;
                snapshot.accumulator.heartbeat.counters.issued = 20;
                assert!(merger.ingest(snapshot, 9));
            }
            // Profiling started at 1s, after warmup. At 3s, eight successes
            // yield 4 req/s even with four additional failed completions.
            presentation.on_tick(&merger, &events, &sequencer, 3_000_000_000, i64::MAX);
            drop(events);
            join.join().unwrap();
            let frames = frames_of(&frames);
            let errors = errors_by_group.into_iter().sum::<u64>();
            let progress = frames
                .iter()
                .find(|frame| frame["event"] == "phase_progress" && frame["phase_index"] == 1)
                .expect("profiling progress");
            assert_eq!(progress["stats"]["requests_completed"], 8 + errors);
            assert_eq!(
                live_metric_of(&frames, "request_count").expect("request_count")["avg"],
                28.0
            );
            assert_eq!(
                live_metric_of(&frames, "completed_request_count").expect("completed count")["avg"],
                (28 + errors) as f64
            );
            let throughput = live_metric_of(&frames, "request_throughput")
                .expect("the live table carries request_throughput");
            assert_eq!(throughput["avg"], 4.0, "{throughput}");
        }
    }

    /// Records that fold after a phase completes advance the group's record
    /// counters and heartbeat together. The latest published progress and the
    /// latest live table must then agree: successes equal `request_count`,
    /// successes plus errors equal `completed_request_count`, and the error
    /// rate follows from the same two numbers.
    #[test]
    fn late_record_ticks_keep_progress_and_live_table_counts_consistent() {
        let frames = Frames::default();
        let (events, join) = crate::kernel::event_writer::spawn(
            frames.clone(),
            aiperf_core::clock::SimClock::new(),
            crate::kernel::event_writer::EVENT_WRITE_DEADLINE,
        );
        let sequencer = Sequencer::new();
        let mut merger = ControllerLiveMerger::new("bm-dist", 1);
        let mut presentation = ControllerPresentation::new(None);
        let late_group = |revision: u64, success: u64, errors: u64| {
            let mut snapshot = group(0, PhaseLifecycleStateV2::Complete, errors);
            snapshot.revision = revision;
            snapshot.accumulator.heartbeat.counters.completed = success;
            snapshot.phases[0].progress = Some(PhaseProgressStatsV2 {
                start_ns: Some(1_000_000_000),
                requests_sent: 10,
                requests_completed: 10,
                total_expected_requests: Some(10),
                success_records: success,
                error_records: errors,
                ..PhaseProgressStatsV2::default()
            });
            snapshot
        };
        // The phase completes with 8 of its 10 records folded; two late
        // successes fold afterwards.
        assert!(merger.ingest(late_group(1, 7, 1), 9));
        presentation.on_tick(&merger, &events, &sequencer, 10, i64::MAX);
        assert!(merger.ingest(late_group(2, 9, 1), 19));
        presentation.on_tick(&merger, &events, &sequencer, 20, i64::MAX);
        drop(events);
        join.join().unwrap();
        let frames = frames_of(&frames);
        let progress = frames
            .iter()
            .rfind(|frame| frame["event"] == "phase_progress")
            .expect("phase_progress");
        assert_eq!(progress["stats"]["success_records"], 9, "{progress}");
        assert_eq!(progress["stats"]["error_records"], 1, "{progress}");
        let request_count = live_metric_of(&frames, "request_count").expect("request_count");
        assert_eq!(request_count["avg"].as_f64(), Some(9.0), "{request_count}");
        let completed = live_metric_of(&frames, "completed_request_count")
            .expect("the live table carries completed_request_count");
        assert_eq!(completed["avg"].as_f64(), Some(10.0), "{completed}");
        let rate = live_metric_of(&frames, "request_error_rate")
            .expect("the live table carries request_error_rate");
        let value = rate["avg"].as_f64().expect("rate avg");
        assert!((value - 10.0).abs() < 1e-9, "{rate}");
    }

    #[test]
    fn group_snapshot_health_progress_and_gpus_round_trip_strictly() {
        let mut snapshot = group(3, PhaseLifecycleStateV2::Started, 0);
        snapshot.phases[0].progress = Some(progress(4, 1, 8));
        snapshot.health = Some(
            crate::distributed::worker_group::live::WorkerGroupHealthV2 {
                cpu_percent: Some(1.5),
                ..Default::default()
            },
        );
        let json = serde_json::to_value(&snapshot).unwrap();
        let decoded: crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2 =
            serde_json::from_value(json.clone()).unwrap();
        assert_eq!(decoded, snapshot);
        let mut unknown = json;
        unknown["health"]["unexpected"] = serde_json::json!(1);
        assert!(
            serde_json::from_value::<
                crate::distributed::worker_group::live::WorkerGroupLiveSnapshotV2,
            >(unknown)
            .is_err()
        );
    }
}

#[cfg(feature = "test-util")]
#[doc(hidden)]
pub mod probe;
