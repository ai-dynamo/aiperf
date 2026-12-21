// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hand-computable TIF populations through real record ingestion and phase export.

use std::collections::BTreeSet;

use aiperf_core::model::metrics::kernel::SweepStats;
use aiperf_core::model::metrics::{
    ExportContext, MetricResultData, MetricValue, Phase, RecordIngest,
};
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_results::metrics::MetricsAccumulator;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fixture {
    schema: String,
    cases: Vec<Case>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    id: String,
    export_phase: Phase,
    window_start_ns: i64,
    window_end_ns: i64,
    records: Vec<Record>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Record {
    phase: Phase,
    start_ns: i64,
    end_ns: i64,
    arrivals_ns: Vec<i64>,
    last_content_ns: Option<i64>,
    last_response_ns: Option<i64>,
    input_tokens: Option<u64>,
    output_tokens: u64,
}

fn case(id: &str) -> Case {
    let fixture: Fixture =
        serde_json::from_str(include_str!("../fixtures/tif_prefill_population.json")).unwrap();
    assert_eq!(fixture.schema, "tif-prefill-population-v1");
    assert_eq!(fixture.cases.len(), 8);
    assert_eq!(
        fixture
            .cases
            .iter()
            .map(|case| case.id.as_str())
            .collect::<BTreeSet<_>>()
            .len(),
        fixture.cases.len()
    );
    fixture
        .cases
        .into_iter()
        .find(|case| case.id == id)
        .unwrap()
}

fn accumulate(case: &Case) -> MetricsAccumulator {
    let mut accumulator = MetricsAccumulator::new();
    for (index, source) in case.records.iter().enumerate() {
        let mut record = RecordIngest::minimal(source.start_ns, source.end_ns, source.phase);
        record.request_index = Some(index);
        record.session_num = index as u64;
        record.correlation_id = format!("tif-prefill-{index}");
        record.set_token_arrivals(&source.arrivals_ns);
        record.first_output_token_ns = record.first_token_ns;
        record.last_content_ns = source.last_content_ns;
        record.http.last_response_ns = source.last_response_ns;
        record.tokens.input = source.input_tokens;
        record.tokens.output = Some(source.output_tokens);
        accumulator.process_record(&record);
    }
    accumulator
}

fn tif_stats(case: &Case, accumulator: &MetricsAccumulator) -> SweepStats {
    let summary = accumulator.export_results(&ExportContext {
        phase: Some(case.export_phase),
        phase_index: None,
        start_ns: Some(case.window_start_ns),
        end_ns: Some(case.window_end_ns),
    });
    let metric = summary.result(MetricTagId::TokensInFlight).unwrap();
    assert_eq!(metric.unit, "tokens");
    match &metric.data {
        MetricResultData::SweepCurve(stats) => stats.clone(),
        other => panic!("tokens in flight must be a sweep, got {other:?}"),
    }
}

fn assert_icl_owner(accumulator: &MetricsAccumulator) {
    let replay = accumulator
        .column_store()
        .inter_chunk_latency_replay()
        .unwrap();
    assert_eq!(replay.append_order, &[1]);
    assert_eq!(replay.lengths, &[0, 2]);
    assert_eq!(replay.values, &[5.0, 5.0]);
    assert_eq!(replay.record_indices().collect::<Vec<_>>(), vec![1, 1]);
}

fn assert_stats(stats: &SweepStats, avg: f64, min: f64, max: f64, p50: f64, p90: f64, std: f64) {
    assert_eq!(stats.avg, MetricValue::Finite(avg));
    assert_eq!(stats.min, MetricValue::Finite(min));
    assert_eq!(stats.max, MetricValue::Finite(max));
    // Analytic variances omit the end-clamped chunk's one-ULP duration.
    let actual_std = stats.std.unwrap();
    assert!((actual_std - std).abs() < 1e-12, "{actual_std} != {std}");
    assert_eq!(
        stats.percentiles.keys().copied().collect::<Vec<_>>(),
        vec![50, 90, 95, 99]
    );
    assert_eq!(stats.percentiles[&50], MetricValue::Finite(p50));
    for percentile in [90, 95, 99] {
        assert_eq!(stats.percentiles[&percentile], MetricValue::Finite(p90));
    }
}

#[test]
fn global_profiling_icl_keeps_warmup_input_only_population() {
    let case = case("mixed_phase_no_icl_prefill");
    let accumulator = accumulate(&case);
    assert_icl_owner(&accumulator);
    // Without raw-response timing, the retained-response end falls back to
    // last content.
    // W has no ICL: +100 at 0, -100 at 10, then zero until window end 20.
    // Profiling's ICL chooses the ICL-aware path but cannot own W's input events.
    assert_stats(
        &tif_stats(&case, &accumulator),
        50.0,
        0.0,
        100.0,
        0.0,
        100.0,
        50.0,
    );
}

#[test]
fn all_no_icl_keeps_existing_coarse_output_policy() {
    let case = case("all_no_icl_coarse_control");
    let accumulator = accumulate(&case);
    assert!(
        accumulator
            .column_store()
            .inter_chunk_latency_replay()
            .is_none()
    );
    // Coarse fallback: 100 over [0,10), then zero over [10,20).
    // Generation starts at the retained-response end, leaving no output interval.
    assert_stats(
        &tif_stats(&case, &accumulator),
        50.0,
        0.0,
        100.0,
        0.0,
        100.0,
        50.0,
    );
}

#[test]
fn later_retained_response_keeps_coarse_output_population() {
    let mut case = case("all_no_icl_coarse_control");
    case.window_end_ns = 30;
    let mut record = RecordIngest::minimal(0, 30, Phase::Warmup);
    record.set_token_arrivals(&[10]);
    record.first_output_token_ns = record.first_token_ns;
    record.last_content_ns = Some(10);
    record.http.last_response_ns = Some(20);
    record.tokens.input = Some(100);
    record.tokens.output = Some(1);
    let mut accumulator = MetricsAccumulator::new();
    accumulator.process_record(&record);
    // A retained terminal frame extends the response beyond content at 10,
    // but not to transport closure at 30: 100 for 10ns, 101 for 10ns, then
    // zero for 10ns. Including the idle tail distinguishes both wrong ends.
    assert_stats(
        &tif_stats(&case, &accumulator),
        67.0,
        0.0,
        101.0,
        100.0,
        101.0,
        (6734.0_f64 / 3.0).sqrt(),
    );
}

#[test]
fn same_phase_icl_and_no_icl_share_input_population() {
    let case = case("same_phase_mixed_prefill");
    let accumulator = accumulate(&case);
    assert_icl_owner(&accumulator);
    // 300 for 10ns, then the no-ICL input leaves at its response end:
    // 201 for 5ns, 202 for 5ns, then zero for 10ns. The final ICL chunk
    // is clamped just below 20, contributing 203 for only one float ULP.
    // No synthetic output event is added for the no-ICL request.
    assert_stats(
        &tif_stats(&case, &accumulator),
        5015.0 / 30.0,
        0.0,
        300.0,
        201.0,
        300.0,
        (14_030_525.0_f64 / 900.0).sqrt(),
    );
}

#[test]
fn icl_aware_retained_tail_does_not_fabricate_no_icl_output() {
    let case = case("same_phase_mixed_prefill_retained_tail");
    let accumulator = accumulate(&case);
    assert_icl_owner(&accumulator);
    // Both responses last until 25, beyond content at 10 (no ICL) and 20
    // (ICL). Only the ICL row gains output: 300/301/302/303 over 10/5/5/5ns,
    // then zero for 5ns. A coarse output event for the no-ICL row at 10
    // would add 1 for 15ns and change the average from 251 to 251.5.
    assert_stats(
        &tif_stats(&case, &accumulator),
        251.0,
        0.0,
        303.0,
        300.0,
        303.0,
        (37_804.0_f64 / 3.0).sqrt(),
    );
}

#[test]
fn missing_or_nonpositive_generation_interval_does_not_gain_input_events() {
    for id in [
        "unknown_generation_no_icl_neighbor",
        "equal_generation_no_icl_neighbor",
    ] {
        let case = case(id);
        let accumulator = accumulate(&case);
        assert_icl_owner(&accumulator);
        // The equal-generation neighbor has a retained response at 20 but
        // first token at start 0: admitting its input would add 100 for 20ns.
        // Only P contributes: 200/201/202 over 10/5/5ns, then zero for
        // 10ns. The final chunk reaches 203 for one float ULP before end 20.
        assert_stats(
            &tif_stats(&case, &accumulator),
            4015.0 / 30.0,
            0.0,
            203.0,
            200.0,
            202.0,
            (8_060_525.0_f64 / 900.0).sqrt(),
        );
    }
}

#[test]
fn absent_or_zero_input_no_icl_neighbor_preserves_observed_population() {
    for id in ["absent_input_no_icl_neighbor", "zero_input_no_icl_neighbor"] {
        let case = case(id);
        let accumulator = accumulate(&case);
        assert_icl_owner(&accumulator);
        // Absent/zero neighbor input adds no occupancy: P alone contributes
        // through response end 20; the rest of the 30ns window is idle.
        assert_stats(
            &tif_stats(&case, &accumulator),
            4015.0 / 30.0,
            0.0,
            203.0,
            200.0,
            202.0,
            (8_060_525.0_f64 / 900.0).sqrt(),
        );
    }
}
