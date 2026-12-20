// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public contract of the report-model vocabulary.
//!
//! Every import here is from `aiperf_core::model::report` alone. The test crate
//! declares no dependency on `aiperf-engine`, so a regression that pulls a
//! runtime type back into the report vocabulary fails this file at compile
//! time rather than at review time.
//!
//! This covers the report-model modules: the capture projections
//! and the histogram vocabulary they bucket with.

use std::collections::BTreeMap;

use aiperf_core::model::report::capture::{
    CaptureError, ExactRecordV1, ExactRecordsV1, ExplicitHistogramV1, FinalReportV1,
    GenAiClientHistogramsV1, HistogramDimensionV1, HistogramSeriesV1, MetricValueV1,
};
use aiperf_core::model::report::histogram::{GenAiHistogramMetric, TokenDirection, seconds_scale};
use aiperf_core::model::report::report_output::{
    ReportGraphOutcomeInfo, ReportGraphRunInfo, ReportPairRunFacts, ReportRun, ReportRunInfo,
    ReportRunMetadata,
};

#[test]
fn the_capture_projections_are_boundary_owned() {
    // An exporter plugin composes the projections it requires without naming a
    // runtime type, and the vocabulary it buckets with is the same one the
    // report model owns.
    let mut histogram = ExplicitHistogramV1::new(GenAiHistogramMetric::OperationDuration.bounds());
    histogram.observe(0.01);
    assert!(histogram.validate().is_ok());
    // The first-upper-bound rule admits the boundary value into its own bucket.
    assert_eq!(histogram.bucket_counts[0], 1);
    assert_eq!(histogram.count, 1);

    let series = HistogramSeriesV1 {
        histogram,
        ..HistogramSeriesV1::new(
            GenAiHistogramMetric::OperationDuration,
            HistogramDimensionV1::success(),
        )
    };
    let folded = GenAiClientHistogramsV1::from_series(vec![
        HistogramSeriesV1::new(
            GenAiHistogramMetric::TokenUsage,
            HistogramDimensionV1::token(TokenDirection::Input),
        ),
        series,
    ]);
    // Canonical order is metric emission order, not construction order.
    assert_eq!(
        folded.series[0].metric,
        GenAiHistogramMetric::OperationDuration.spec_name()
    );
    assert!(folded.validate().is_ok());

    let records = ExactRecordsV1::from_records(vec![ExactRecordV1 {
        record_index: 0,
        conversation_id: None,
        turn_index: 0,
        model: Some("m".to_owned()),
        start_ns: 1,
        end_ns: Some(2),
        error_type: None,
        metrics: BTreeMap::from([(
            "request_latency".to_owned(),
            MetricValueV1 {
                value: 10.0,
                unit: "ms".to_owned(),
            },
        )]),
    }]);
    assert!(records.validate().is_ok());
    assert!(records.records[0].is_success());
    assert_eq!(seconds_scale("ms"), 1e-3);

    // A projection tagged with a schema this crate does not define is refused
    // rather than reinterpreted.
    let mut wrong = FinalReportV1::new(serde_json::json!({}));
    wrong.version = 99;
    assert!(matches!(
        wrong.validate(),
        Err(CaptureError::UnsupportedVersion { found: 99 })
    ));
}

fn serialized_run(facts: ReportPairRunFacts) -> serde_json::Value {
    let mut run = ReportRun::unfinalized(ReportRunInfo::default());
    run.finalize(
        ReportRunMetadata::new(
            format!("blake3:{}", "a".repeat(64)),
            "http",
            "scheduled",
            vec![],
            vec![],
        )
        .unwrap(),
        facts,
    )
    .unwrap();
    serde_json::to_value(run).unwrap()
}

#[test]
fn pair_facts_are_absent_without_graph_accounting() {
    let ordinary = serialized_run(ReportPairRunFacts::new());
    assert!(ordinary.get("graph").is_none());
    assert!(ordinary.get("graph_facts_omission").is_none());
}

#[test]
fn graph_pair_facts_are_nested_and_preserve_terminal_counts() {
    let graph = ReportGraphRunInfo::new("dag_jsonl", 2, 4, 1, 1)
        .unwrap()
        .with_outcome(ReportGraphOutcomeInfo::new(4, 3, 1))
        .unwrap();
    let run = serialized_run(ReportPairRunFacts::new().with_graph(graph));
    assert_eq!(run["graph"]["input_format"], "dag_jsonl");
    assert_eq!(run["graph"]["outcome"]["completed"], 3);
    assert_eq!(run["graph"]["outcome"]["failed"], 1);
    assert!(run.get("outcome").is_none());
}
