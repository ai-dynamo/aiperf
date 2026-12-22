// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parser-to-accumulator coverage for histogram bucket-bound edge cases.

use aiperf_core::model::metrics::{MetricSample, Phase, ServerMetricsRecord, SidecarStats};
use aiperf_results::server_metrics::{
    MetricsTextParser, PrometheusTextParser, ServerMetricsAccumulator, ServerMetricsPhaseBoundary,
};

fn parsed_record(
    timestamp_ns: i64,
    exposition: &str,
    expected_bucket: &str,
) -> ServerMetricsRecord {
    let metrics = PrometheusTextParser::default()
        .parse_classic(exposition)
        .expect("boundary scrape parses");
    let MetricSample::Histogram { value, .. } = &metrics["latency_seconds"].samples[0] else {
        panic!("latency_seconds remains a parsed histogram")
    };
    assert!(
        value.buckets.contains_key(expected_bucket),
        "parser must retain the {expected_bucket} bucket label"
    );
    ServerMetricsRecord {
        endpoint_url: "http://server/metrics".to_string(),
        timestamp_ns,
        endpoint_latency_ns: Some(10),
        request_sent_ns: Some(timestamp_ns - 10),
        first_byte_ns: Some(timestamp_ns),
        is_duplicate: false,
        benchmark_phase: Some(Phase::Profiling),
        phase_index: None,
        profiling_index: None,
        phase_name: None,
        phase_kind: None,
        metrics,
    }
}

#[test]
fn signed_and_non_finite_bucket_labels_omit_accumulated_percentiles_without_unwinding() {
    let cases = [
        (
            "signed",
            "-1",
            concat!(
                "# TYPE latency_seconds histogram\n",
                "latency_seconds_bucket{le=\"-1\"} 0\n",
                "latency_seconds_bucket{le=\"2\"} 0\n",
                "latency_seconds_bucket{le=\"+Inf\"} 0\n",
                "latency_seconds_sum 0\n",
                "latency_seconds_count 0\n",
            ),
            concat!(
                "# TYPE latency_seconds histogram\n",
                "latency_seconds_bucket{le=\"-1\"} 1\n",
                "latency_seconds_bucket{le=\"2\"} 2\n",
                "latency_seconds_bucket{le=\"+Inf\"} 2\n",
                "latency_seconds_sum 0.5\n",
                "latency_seconds_count 2\n",
            ),
            2,
        ),
        (
            "non-finite",
            "NaN",
            concat!(
                "# TYPE latency_seconds histogram\n",
                "latency_seconds_bucket{le=\"NaN\"} 0\n",
                "latency_seconds_bucket{le=\"+Inf\"} 0\n",
                "latency_seconds_sum 0\n",
                "latency_seconds_count 0\n",
            ),
            concat!(
                "# TYPE latency_seconds histogram\n",
                "latency_seconds_bucket{le=\"NaN\"} 1\n",
                "latency_seconds_bucket{le=\"+Inf\"} 1\n",
                "latency_seconds_sum 0.5\n",
                "latency_seconds_count 1\n",
            ),
            1,
        ),
    ];

    for (name, expected_bucket, start_body, end_body, expected_count) in cases {
        let start = parsed_record(0, start_body, expected_bucket);
        let end = parsed_record(1_000_000_000, end_body, expected_bucket);
        let mut accumulator = ServerMetricsAccumulator::new();
        accumulator
            .ingest_record(start.clone())
            .expect("start record is within the series budget");
        accumulator
            .ingest_record(end.clone())
            .expect("end record is within the series budget");
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: Phase::Profiling,
                start_ns: 0,
                end_ns: 1_000_000_000,
                start_records: [(start.endpoint_url.clone(), start)].into(),
                end_records: [(end.endpoint_url.clone(), end)].into(),
            })
            .expect("valid phase boundary");

        let summary = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            accumulator.summarize_phase(Phase::Profiling, None)
        }))
        .unwrap_or_else(|_| panic!("{name} bucket labels must not unwind report generation"));
        let series = &summary.sidecar_metrics()["latency_seconds"].series[0];
        let SidecarStats::Histogram {
            count,
            percentiles,
            buckets,
            ..
        } = &series.stats
        else {
            panic!("{name} case produces a histogram SidecarSeries")
        };
        assert_eq!(
            *count, expected_count,
            "{name} delta reaches the accumulator"
        );
        assert!(
            !buckets.is_empty(),
            "{name} bucket deltas remain observable"
        );
        assert!(
            percentiles.is_empty(),
            "{name} bounds must omit percentiles instead of inventing an interval"
        );
    }
}
