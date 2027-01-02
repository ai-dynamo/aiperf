// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Replay the base ICL kernel from a full-volume profile_export JSONL on stdin.
//!
//! The launcher owns regular-file/no-follow access and pre/post input hashing.
//! Loading, validation and display projection are outside kernel timing. This
//! replays neither shard merging, sweeps, clipped timeslices nor full finalization.
//! Compare the emitted metric object against the original summary before claiming
//! that reconstruction preserved the original base distribution. Empty stdin
//! skips replay unless `--retained-stdin` requires the corpus to be present.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::collections::BTreeMap;
use std::io::{BufRead, Read};
use std::time::Instant;

use aiperf_core::model::metrics::kernel::linear_distribution;
use serde::Deserialize;
use serde_json::{Map, Value};

const MAX_LINE_BYTES: u64 = 64 * 1024 * 1024;
const MAX_GAP_NS: f64 = 1_000_000_000_000.0;
const EXACT_INTEGER_LIMIT: u128 = 1_u128 << 53;

#[derive(Deserialize)]
struct Row {
    metadata: Metadata,
    metrics: Metrics,
}

#[derive(Deserialize)]
struct Metadata {
    benchmark_phase: String,
}

#[derive(Deserialize)]
struct Metrics {
    inter_chunk_latency: Option<GapMetric>,
}

#[derive(Deserialize)]
struct GapMetric {
    value: Vec<f64>,
    unit: String,
}

#[derive(Default)]
struct Population {
    rows: usize,
    gaps: Vec<f64>,
    integer_sum: u128,
    distinct_probe: std::collections::HashSet<u64>,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut replay = false;
    for argument in std::env::args().skip(1) {
        match argument.as_str() {
            "--retained-stdin" => replay = true,
            "--bench" | "--test" => {}
            _ => panic!("unknown argument: {argument}"),
        }
    }
    let started = Instant::now();
    let stdin = std::io::stdin();
    let mut reader = stdin.lock();
    let mut line = Vec::new();
    let mut populations: BTreeMap<String, Population> = BTreeMap::new();
    loop {
        line.clear();
        let count = Read::by_ref(&mut reader)
            .take(MAX_LINE_BYTES + 1)
            .read_until(b'\n', &mut line)?;
        if count == 0 {
            if populations.is_empty() && !replay {
                eprintln!("SKIP retained ICL replay: no corpus on stdin");
                return Ok(());
            }
            break;
        }
        assert!(
            count as u64 <= MAX_LINE_BYTES,
            "record exceeds bounded line size"
        );
        assert_eq!(line.last(), Some(&b'\n'), "unterminated retained record");
        let row: Row = serde_json::from_slice(&line)?;
        assert!(matches!(
            row.metadata.benchmark_phase.as_str(),
            "warmup" | "profiling"
        ));
        let is_profiling = row.metadata.benchmark_phase == "profiling";
        let population = populations.entry(row.metadata.benchmark_phase).or_default();
        if is_profiling && population.rows == 0 {
            population.gaps.try_reserve_exact(279_366_915)?;
        }
        population.rows += 1;
        if let Some(metric) = row.metrics.inter_chunk_latency {
            assert_eq!(metric.unit, "ms");
            assert!(
                is_profiling || metric.value.is_empty(),
                "unexpected warmup gaps"
            );
            for milliseconds in metric.value {
                assert!(milliseconds.is_finite() && milliseconds >= 0.0);
                let nanoseconds = (milliseconds * 1_000_000.0).round();
                assert!((0.0..=MAX_GAP_NS).contains(&nanoseconds));
                let nanoseconds = (nanoseconds as u64) as f64;
                assert!(population.gaps.len() < 279_366_915, "unexpected extra gap");
                // Verify every preimage with the producer's exact forward
                // operation, not merely a tolerance or rounded comparison.
                assert_eq!((nanoseconds * 0.000_001).to_bits(), milliseconds.to_bits());
                population.integer_sum = population
                    .integer_sum
                    .checked_add(nanoseconds as u128)
                    .expect("integer gap sum overflow");
                if population.distinct_probe.len() <= 256 {
                    population.distinct_probe.insert(nanoseconds.to_bits());
                }
                population.gaps.push(nanoseconds);
            }
        }
    }
    assert_eq!(populations.len(), 2);
    assert_eq!(populations["profiling"].rows, 281_843);
    assert_eq!(populations["warmup"].rows, 66_474);
    assert_eq!(populations["profiling"].gaps.len(), 279_366_915);
    assert!(populations["warmup"].gaps.is_empty());
    println!(
        "{}",
        serde_json::json!({
            "kind": "input_validated", "rows": 348_317, "profiling_gaps": 279_366_915,
            "load_and_validation_ns": started.elapsed().as_nanos(),
            "all_gap_forward_roundtrips_exact": true,
        })
    );
    for (phase, population) in populations {
        // Nonnegative integer partial sums below 2^53 are exact in any row order.
        // Fail rather than claiming the original summation order is immaterial
        // if the retained population does not establish this condition.
        assert!(population.integer_sum < EXACT_INTEGER_LIMIT);
        let gap_count = population.gaps.len();
        // Collected during loading, not by warming the vector just before the
        // timer. Above 256 this is only a lower bound; that is sufficient to
        // distinguish the pinned kernel's low-cardinality fast path.
        let distinct_lower_bound = population.distinct_probe.len();
        drop(population.distinct_probe);
        let started = Instant::now();
        let stats = linear_distribution(
            "inter_chunk_latency",
            population.gaps,
            population.integer_sum as f64,
            0,
        );
        let kernel_ns = started.elapsed().as_nanos();
        let metric = stats.map(|stats| {
            let display = |value: aiperf_core::model::metrics::MetricValue| {
                value.as_f64().map(|n| n * 0.000_001)
            };
            let mut metric = Map::from_iter([
                ("unit".to_owned(), Value::String("ms".to_owned())),
                ("avg".to_owned(), serde_json::json!(display(stats.avg))),
                ("min".to_owned(), serde_json::json!(display(stats.min))),
                ("max".to_owned(), serde_json::json!(display(stats.max))),
                (
                    "std".to_owned(),
                    serde_json::json!(stats.std.map(|n| n * 0.000_001)),
                ),
                ("sum".to_owned(), serde_json::json!(display(stats.sum))),
                ("count".to_owned(), serde_json::json!(stats.count)),
            ]);
            for (percentile, value) in stats.percentiles {
                metric.insert(format!("p{percentile}"), serde_json::json!(display(value)));
            }
            metric
        });
        println!(
            "{}",
            serde_json::json!({
                "kind": "base_icl_kernel_replay", "phase": phase, "rows": population.rows,
                "gaps": gap_count, "integer_sum_ns": population.integer_sum,
                "kernel_ns": kernel_ns, "metric": metric,
                "distinct_value_lower_bound": distinct_lower_bound,
                "scope": "base_icl_only_not_gather_shard_merge_sweeps_or_timeslices",
            })
        );
    }
    Ok(())
}
