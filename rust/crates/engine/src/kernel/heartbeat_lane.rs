// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Distributed heartbeat accumulation and NDJSON line serialization.
//!
//! This module owns the internal distributed concern only: the accumulator that
//! feeds `MetricsHeartbeat` snapshots (the `WorkerGroupLiveSnapshotV2` wire
//! payload) and the NDJSON serialization the cross-host controller emits for its
//! own live-progress bridge. A Python-owned `--execute-v2` child consumes direct
//! `RunEventV2` stdout events instead of a file-backed heartbeat bridge.
//!
//! The NDJSON carries a **percentile projection**, not raw centroids: an empty
//! t-digest has no min/max (the accessors return `None`, which JSON encodes as
//! `null`), and percentiles are the
//! directly comparable form for validating live→report convergence.

use std::collections::BTreeMap;

use aiperf_core::model::distributed::heartbeat::{
    HeartbeatAccumulator, HeartbeatCounters, HeartbeatSaturation, MetricsHeartbeat,
};
use aiperf_core::model::metrics::{PERCENTILES, RecordIngest};
use aiperf_core::model::report::sketch::TDigest;
use serde::Serialize;

const HEARTBEAT_PROTOCOL_VERSION: u32 = 1;

/// [`PERCENTILES`] as quantile fractions, evaluated at compile time so a
/// projection does not rebuild the band on every emitted heartbeat line.
const QUANTILE_BAND: [f64; PERCENTILES.len()] = {
    let mut band = [0.0_f64; PERCENTILES.len()];
    let mut index = 0;
    while index < PERCENTILES.len() {
        band[index] = PERCENTILES[index] as f64 / 100.0;
        index += 1;
    }
    band
};

/// Accumulates the shared local/distributed timing projection and returns its
/// benchmark outcome. Skipped records return `None`; failed returns add no samples.
pub fn observe_ingest(
    accumulator: &mut HeartbeatAccumulator,
    ingest: &RecordIngest,
    run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities,
) -> Option<aiperf_core::model::metrics::outcome::Outcome> {
    let timings = aiperf_core::model::metrics::live::live_record_timings(run_capabilities, ingest)?;
    accumulator.observe(timings.ttft_ms, timings.itl_ms, timings.latency_ms);
    Some(timings.outcome)
}

/// Folds the shared record counter projection; returns whether a benchmark
/// admission was observed. Prewarm and fired planned aborts are excluded;
/// skipped credits remain issued.
pub fn observe_counters(counters: &mut HeartbeatCounters, ingest: &RecordIngest) -> bool {
    let record = aiperf_core::model::metrics::live::live_record_counters(ingest);
    counters.issued = counters.issued.saturating_add(record.issued);
    counters.completed = counters.completed.saturating_add(record.completed);
    counters.errored = counters.errored.saturating_add(record.errored);
    record.issued > 0
}

/// Terminal fold-and-drop counters from canonical all-phase outcomes and skip credits.
pub fn counters_from_metrics(
    metrics: &aiperf_results::metrics::MetricsAccumulator,
) -> HeartbeatCounters {
    let (completed, errored) = metrics.column_store().benchmark_outcome_counts();
    HeartbeatCounters {
        issued: completed
            .saturating_add(errored)
            .saturating_add(metrics.skipped_context_overflow_count()),
        completed,
        errored,
    }
}

/// A JSON-safe percentile projection of one t-digest sketch.
#[derive(Serialize)]
struct SketchProjection {
    count: u64,
    min: Option<f64>,
    max: Option<f64>,
    /// Percentile band → value; empty when the sketch has no observations.
    percentiles: BTreeMap<u32, f64>,
}

impl SketchProjection {
    fn from_sketch(sketch: &TDigest) -> Self {
        // One clustering for the whole band, not one per percentile.
        let percentiles = PERCENTILES
            .iter()
            .zip(sketch.quantiles(&QUANTILE_BAND))
            .filter_map(|(&percentile, value)| value.map(|value| (percentile, value)))
            .collect();
        Self {
            count: sketch.count(),
            min: sketch.min(),
            max: sketch.max(),
            percentiles,
        }
    }
}

/// One NDJSON heartbeat line: counters, saturation, and percentile projections.
#[derive(Serialize)]
struct HeartbeatEvent {
    protocol_version: u32,
    event: &'static str,
    observed_at_ns: i64,
    counters: HeartbeatCounters,
    saturation: HeartbeatSaturation,
    ttft_ms: SketchProjection,
    itl_ms: SketchProjection,
    latency_ms: SketchProjection,
}

/// Serializes one [`MetricsHeartbeat`] into its NDJSON `metrics_heartbeat` line
/// (counters + saturation + percentile-projected TTFT/ITL/latency sketches), or
/// `None` on a serialization error. The full native-v2-level metric snapshot the
/// distributed controller emits as its live cross-worker-group aggregate (and the
/// k8s CR-status snapshot the frontend patches from it). No trailing newline — the
/// caller frames the stream.
pub fn heartbeat_event_line(heartbeat: &MetricsHeartbeat) -> Option<Vec<u8>> {
    let event = HeartbeatEvent {
        protocol_version: HEARTBEAT_PROTOCOL_VERSION,
        event: "metrics_heartbeat",
        observed_at_ns: heartbeat.observed_at_ns,
        counters: heartbeat.counters,
        saturation: heartbeat.saturation,
        ttft_ms: SketchProjection::from_sketch(&heartbeat.ttft_ms),
        itl_ms: SketchProjection::from_sketch(&heartbeat.itl_ms),
        latency_ms: SketchProjection::from_sketch(&heartbeat.latency_ms),
    };
    match serde_json::to_vec(&event) {
        Ok(line) => Some(line),
        Err(error) => {
            tracing::warn!(error = %error, "failed to serialize distributed heartbeat");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::metrics::Phase;
    use aiperf_core::model::metrics::ingest::AgentRecordFields;
    use aiperf_core::model::report::metric_tag::MetricTagId;
    use aiperf_results::metrics::MetricsAccumulator;

    #[test]
    fn heartbeat_store_counters_match_record_outcomes_in_exact_and_sketch_modes() {
        for storage_mode in [
            aiperf_core::model::metrics::storage::MetricsStorageMode::Exact,
            aiperf_core::model::metrics::storage::MetricsStorageMode::Sketch { compression: 100.0 },
        ] {
            let mut metrics =
                MetricsAccumulator::with_config(aiperf_core::model::metrics::MetricsConfig {
                    storage_mode,
                    ..Default::default()
                });
            let mut live = HeartbeatAccumulator::new();
            let mut expected = HeartbeatCounters::default();
            for phase in [Phase::Warmup, Phase::Profiling] {
                for variant in 0..7 {
                    let mut record = record();
                    record.phase = phase;
                    record.phase_index = Some(if phase == Phase::Warmup { 0 } else { 1 });
                    match variant {
                        1 => record.errored = true,
                        2 => record.canceled = true,
                        3 => {
                            record.first_token_ns = None;
                            record.last_content_ns = None;
                            record.token_frame_count = 0;
                        }
                        4 => record.is_prewarm = true,
                        5 => record.context_overflow_skip = true,
                        6 => {
                            // A fired planned abort: `Failed` at the transport
                            // but the plan's own outcome, so neither the live
                            // counters nor the terminal outcome counts may
                            // admit it.
                            record.errored = true;
                            record.canceled = true;
                            record.agent = Some(Box::new(AgentRecordFields {
                                compaction_expected_effect: Some("no_mutation_aborted".into()),
                                ..AgentRecordFields::default()
                            }));
                            assert!(record.planned_abort_fired());
                        }
                        _ => {}
                    }
                    metrics.process_record_unindexed(&record);
                    observe_counters(&mut expected, &record);
                    let _ = observe_ingest(
                        &mut live,
                        &record,
                        aiperf_core::model::metrics::capabilities::Capabilities::all(),
                    );
                }
            }
            assert_eq!(
                expected,
                HeartbeatCounters {
                    issued: 10,
                    completed: 2,
                    errored: 6
                }
            );
            assert_eq!(counters_from_metrics(&metrics), expected);
            if matches!(
                storage_mode,
                aiperf_core::model::metrics::storage::MetricsStorageMode::Sketch { .. }
            ) {
                assert_eq!(metrics.record_count(), 0);
            }
        }
    }

    #[test]
    fn heartbeat_exact_store_outcome_counts_ignore_sparse_index_holes() {
        let mut metrics = MetricsAccumulator::new();
        let mut successful = record();
        successful.request_index = Some(10);
        successful.phase_index = Some(0);
        metrics.process_record(&successful);
        let mut empty = record();
        empty.request_index = Some(20);
        empty.phase_index = Some(1);
        empty.first_token_ns = None;
        empty.last_content_ns = None;
        empty.token_frame_count = 0;
        metrics.process_record(&empty);
        assert_eq!(metrics.column_store().row_count(), 21);
        assert_eq!(metrics.record_count(), 2);
        assert_eq!(
            counters_from_metrics(&metrics),
            HeartbeatCounters {
                issued: 2,
                completed: 1,
                errored: 1
            }
        );
    }

    fn assert_matches_final(record: &RecordIngest) {
        assert_matches_final_with_capabilities(
            record,
            aiperf_core::model::metrics::capabilities::Capabilities::all(),
        );
    }

    fn assert_matches_final_with_capabilities(
        record: &RecordIngest,
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities,
    ) {
        let mut final_metrics =
            MetricsAccumulator::with_config(aiperf_core::model::metrics::MetricsConfig {
                run_capabilities,
                ..Default::default()
            });
        final_metrics.process_record(record);
        let summary = final_metrics.summarize();
        let mut live = HeartbeatAccumulator::new();
        let _ = observe_ingest(&mut live, record, run_capabilities);
        let heartbeat = live.snapshot(
            0,
            HeartbeatCounters::default(),
            HeartbeatSaturation::default(),
        );
        for (tag, sketch) in [
            (MetricTagId::TimeToFirstToken, &heartbeat.ttft_ms),
            (MetricTagId::RequestLatency, &heartbeat.latency_ms),
            (MetricTagId::InterTokenLatency, &heartbeat.itl_ms),
        ] {
            let expected = summary.result(tag).and_then(|result| result.distribution());
            assert_eq!(
                sketch.count(),
                expected.map_or(0, |value| value.count as u64),
                "{tag:?} count"
            );
            let expected = expected.and_then(|value| value.avg.as_f64());
            match (sketch.mean(), expected) {
                (Some(actual), Some(expected)) => assert!(
                    (actual - expected).abs() < 1e-12,
                    "{tag:?} mean: {actual} != {expected}"
                ),
                (actual, expected) => assert_eq!(actual, expected, "{tag:?} presence"),
            }
        }
    }

    fn record() -> RecordIngest {
        let mut record = RecordIngest::minimal(0, 120_000_000, Phase::Profiling);
        record.set_token_arrivals(&[20_000_000, 100_000_000]);
        record.tokens.output = Some(10);
        record.usage.completion_tokens = Some(10);
        record
    }

    #[test]
    fn heartbeat_empty_prewarm_and_context_skips_match_final_metrics() {
        let mut empty = record();
        empty.first_token_ns = None;
        empty.last_content_ns = None;
        empty.token_frame_count = 0;
        assert_matches_final(&empty);
        let mut prewarm = record();
        prewarm.is_prewarm = true;
        assert_matches_final(&prewarm);
        let mut skipped = record();
        skipped.context_overflow_skip = true;
        assert_matches_final(&skipped);
    }

    #[test]
    fn heartbeat_nonstreaming_and_non_token_content_match_final_metrics() {
        let mut nonstreaming = record();
        nonstreaming.first_token_ns = Some(nonstreaming.end_ns);
        assert_matches_final_with_capabilities(
            &nonstreaming,
            aiperf_core::model::metrics::capabilities::Capabilities::all()
                .difference(aiperf_core::model::metrics::capabilities::Capabilities::STREAMING),
        );
        let mut non_token = record();
        non_token.first_token_ns = None;
        non_token.token_frame_count = 0;
        non_token.tokens.output = None;
        non_token.last_content_ns = Some(100_000_000);
        assert_matches_final(&non_token);
        assert_matches_final_with_capabilities(
            &record(),
            aiperf_core::model::metrics::capabilities::Capabilities::all()
                .difference(aiperf_core::model::metrics::capabilities::Capabilities::OUTPUT_TOKENS),
        );
    }

    #[test]
    fn heartbeat_latency_matches_final_content_boundary() {
        let mut record = record();
        record.last_content_ns = Some(100_000_000);
        assert_matches_final(&record);
    }

    #[test]
    fn heartbeat_itl_matches_final_bundled_first_chunk() {
        let mut record = record();
        record.tokens.first_content_chunk_tokens = Some(4);
        assert_matches_final(&record);
    }

    #[test]
    fn heartbeat_itl_uses_resolved_output_and_reasoning_not_raw_usage() {
        for (output, reasoning, usage) in [
            (Some(10), None, Some(99)),
            (None, None, Some(10)),
            (None, Some(10), Some(12)),
            (Some(0), None, Some(10)),
            (Some(8), Some(2), Some(7)),
        ] {
            let mut record = record();
            record.tokens.output = output;
            record.tokens.reasoning = reasoning;
            record.usage.completion_tokens = usage;
            record.tokens.first_content_chunk_tokens = Some(4);
            assert_matches_final(&record);
        }
    }

    #[test]
    fn heartbeat_absent_itl_inputs_match_final_metrics() {
        for osl in [0, 1] {
            let mut record = record();
            record.tokens.output = Some(osl);
            record.usage.completion_tokens = Some(osl);
            assert_matches_final(&record);
        }
        let mut record = record();
        record.last_content_ns = Some(100_000_000);
        record.first_token_ns = None;
        assert_matches_final(&record);
    }

    #[test]
    fn heartbeat_formula_fallbacks_match_final_metrics() {
        for first_chunk in [None, Some(0), Some(10), Some(11)] {
            let mut record = record();
            record.tokens.first_content_chunk_tokens = first_chunk;
            assert_matches_final(&record);
        }
    }
}
