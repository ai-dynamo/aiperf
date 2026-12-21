// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Full versus metric-only export cost with identical recorded inputs.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use aiperf_core::model::metrics::{
    ExportContext, MetricsConfig, Phase, RecordIngest, TokenCounts, UsageMetrics,
};
use aiperf_results::metrics::MetricsAccumulator;

fn main() {
    let mut accumulator = MetricsAccumulator::with_config(MetricsConfig {
        slice_duration_ns: Some(10_000_000),
        ..MetricsConfig::default()
    });
    for index in 0..128 {
        let start = index * 5_000_000;
        accumulator.process_record(&successful_record(start, start + 50_000_000));
    }
    let context = ExportContext::all();
    let expected = serde_json::to_vec(accumulator.export_results(&context).result_map()).unwrap();
    let start = std::time::Instant::now();
    for _ in 0..20 {
        std::hint::black_box(accumulator.export_results(&context));
    }
    let full_ns = start.elapsed().as_nanos();
    let start = std::time::Instant::now();
    for _ in 0..20 {
        std::hint::black_box(accumulator.export_metric_results(&context));
    }
    let projected_ns = start.elapsed().as_nanos();
    assert_eq!(
        expected,
        serde_json::to_vec(accumulator.export_metric_results(&context).result_map()).unwrap()
    );
    eprintln!(
        "{{\"records\":128,\"exports\":20,\"full_ns\":{full_ns},\"projected_ns\":{projected_ns}}}"
    );
}

fn successful_record(start_ns: i64, end_ns: i64) -> RecordIngest {
    let mut record = RecordIngest::minimal(start_ns, end_ns, Phase::Profiling);
    record.admit_ns = Some(start_ns - 5_000_000);
    record.first_token_ns = Some(start_ns + 20_000_000);
    record.second_token_ns = Some(start_ns + 30_000_000);
    record.first_output_token_ns = record.first_token_ns;
    record.set_token_arrivals(&[
        start_ns + 20_000_000,
        start_ns + 30_000_000,
        start_ns + 40_000_000,
    ]);
    record.tokens = TokenCounts {
        input: Some(100),
        client_input: Some(100),
        output: Some(9),
        reasoning: Some(1),
        requested_output: Some(10),
        first_content_chunk_tokens: None,
        output_token_ids_count: None,
        server_error_input: None,
        uses_server_counts: false,
        first_content_chunk_explicit_empty: false,
    };
    record.usage = UsageMetrics {
        prompt_tokens: Some(100),
        completion_tokens: Some(10),
        total_tokens: Some(110),
        reasoning_tokens: Some(1),
        prompt_cache_read_tokens: Some(50),
        ..UsageMetrics::default()
    };
    record
}
