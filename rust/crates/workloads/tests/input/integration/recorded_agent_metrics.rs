// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Contract tests for recorded-agent replay timing normalization.

use aiperf_workloads::graph::replay::{ReplayMetricsPolicy, StockReplayMetricsPolicy};
use aiperf_workloads::graph::supplement::TraceCallMeasurement;
use serde_json::json;

#[test]
fn anomalous_call_keeps_raw_values_but_makes_aggregate_normalized_values_none() {
    // Start from the valid measurement and perturb only the timing under test,
    // so a new measurement field cannot silently break this target again.
    let mut measurement = TraceCallMeasurement::completed("trace-a", 0);
    measurement.raw_end_to_end_ms = 12.0;
    measurement.raw_inference_ms = 10.0;
    measurement.raw_generation_ms = 0.0;
    measurement.stream_total_ms = Some(10.0);
    measurement.observed_isl = Some(9);
    measurement.observed_osl = Some(4);
    measurement.target_osl = 8;
    measurement.recorded_prompt_isl = Some(9);
    measurement.sse_event_count = 1;

    let metrics = StockReplayMetricsPolicy
        .analyze_call(&measurement)
        .expect("safe raw timing is retained as an anomalous call");

    assert_eq!(metrics.raw_end_to_end_ms, 12.0);
    assert_eq!(metrics.raw_inference_ms, 10.0);
    assert!(metrics.normalized_generation_ms.is_none());
    assert!(metrics.normalized_end_to_end_ms.is_none());
    assert!(
        metrics
            .anomaly_reasons
            .iter()
            .any(|reason| reason == "zero_generation_time")
    );
}

#[test]
fn recorded_replay_measurement_retains_its_stable_dto_labels() {
    let wire = serde_json::to_value(TraceCallMeasurement::completed("trace-a", 0))
        .expect("replay measurement serializes");
    let object = wire.as_object().expect("replay measurement is an object");
    let labels = object.keys().map(String::as_str).collect::<Vec<_>>();

    assert_eq!(
        labels,
        [
            "trace_id",
            "call_index",
            "raw_end_to_end_ms",
            "raw_inference_ms",
            "raw_generation_ms",
            "ttft_ms",
            "stream_total_ms",
            "observed_isl",
            "observed_osl",
            "target_osl",
            "recorded_prompt_isl",
            "sse_event_count",
            "has_meaningful_output",
            "has_done",
            "has_required_usage",
            "theoretical_prefix_cache_hit_blocks",
            "theoretical_prefix_cache_total_blocks",
        ]
    );
    for forbidden in [
        "live_result",
        "verification",
        "terminal_reason",
        "action_count",
    ] {
        assert!(
            !object.contains_key(forbidden),
            "recorded replay DTO label must remain unchanged and live-free: {forbidden}"
        );
    }
}

#[test]
fn recorded_replay_metric_result_retains_its_stable_labels() {
    let result = StockReplayMetricsPolicy
        .analyze_call(&TraceCallMeasurement::completed("trace-a", 0))
        .expect("completed replay measurement normalizes");
    let wire = serde_json::to_value(result).expect("replay metric result serializes");
    let labels = wire
        .as_object()
        .expect("replay metric result is an object")
        .keys()
        .map(String::as_str)
        .collect::<Vec<_>>();

    assert_eq!(
        labels,
        [
            "trace_id",
            "call_index",
            "raw_end_to_end_ms",
            "raw_inference_ms",
            "raw_generation_ms",
            "observed_isl",
            "observed_osl",
            "target_osl",
            "recorded_prompt_isl",
            "isl_delta",
            "ttft_ms",
            "stream_total_ms",
            "normalized_generation_ms",
            "normalized_stream_total_ms",
            "normalized_inference_ms",
            "normalized_end_to_end_ms",
            "anomaly_reasons",
        ]
    );
}

#[test]
fn recorded_replay_measurement_rejects_live_trial_result_payload() {
    let mut wire = serde_json::to_value(TraceCallMeasurement::completed("trace-a", 0))
        .expect("replay measurement serializes");
    wire["live_result"] = json!({
        "terminal_reason": "finished",
        "action_count": 1,
        "evidence_digest": "live-evidence"
    });

    let error = serde_json::from_value::<TraceCallMeasurement>(wire)
        .expect_err("replay measurements must not carry live-playback results");

    assert!(error.to_string().contains("unknown field `live_result`"));
}
