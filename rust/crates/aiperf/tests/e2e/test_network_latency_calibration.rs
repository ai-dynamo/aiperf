// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! RTT-override diagnostics are a native contract. Their profile stdout
//! ownership is oracle-backed, not the native override/refusal wording.

use crate::common;
use common::*;

use aiperf_mock_server::config::MockServerConfig;

const NETWORK_LATENCY_GLOB: &str = "**/*network_latency.jsonl";
const ADJUSTED_KEYS: [&str; 2] = ["network_adjusted_time_to_first_token", "network_rtt"];

const REQUEST_COUNT: u32 = 10;
const CONCURRENCY: u32 = 2;
const WORKERS_MAX: u32 = 1;
const UI: &str = "simple";

const MODEL: &str = "Qwen/Qwen2.5-32B-Instruct";

fn read_network_lines(r: &RunResult) -> Option<Vec<serde_json::Value>> {
    let path = r.artifacts.find_file(NETWORK_LATENCY_GLOB)?;
    let text = std::fs::read_to_string(&path).expect("read network latency jsonl");
    Some(
        text.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).expect("parse network latency line"))
            .collect(),
    )
}

#[tokio::test]
async fn test_calibration_writes_jsonl_and_adjusted_metrics() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {MODEL} --url {} --endpoint-type chat --streaming \
         --network-latency-automatic --network-latency-ping-interval 0.05 \
         --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
         --workers-max {WORKERS_MAX} --ui {UI}",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, REQUEST_COUNT);

    let lines = read_network_lines(&r).expect("network latency JSONL artifact was not written");
    assert!(!lines.is_empty(), "network latency JSONL artifact is empty");
    for sample in &lines {
        assert!(sample.get("success").is_some(), "sample missing `success`");
        assert!(
            !sample["target_port"].is_null(),
            "sample target_port is null"
        );
    }

    let export = r.artifacts.json();
    for key in ADJUSTED_KEYS {
        assert!(export.get(key).is_some(), "{key} missing from JSON export");
    }
}

#[tokio::test]
async fn test_baseline_without_flag_has_no_network_artifacts() {
    let h = AIPerfHarness::new().await;
    let r = h.run(&format!(
        "--model {MODEL} --url {} --endpoint-type chat --streaming \
         --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
         --workers-max {WORKERS_MAX} --ui {UI}",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, REQUEST_COUNT);

    assert!(
        r.artifacts.find_file(NETWORK_LATENCY_GLOB).is_none(),
        "unexpected network latency JSONL artifact"
    );

    let export = r.artifacts.json();
    if let Some(obj) = export.as_object() {
        assert!(
            !obj.keys().any(|k| k.starts_with("network_adjusted_")),
            "unexpected network_adjusted_* keys in export"
        );
        assert!(
            !obj.contains_key("network_rtt"),
            "unexpected network_rtt key in export"
        );
    }
}

#[tokio::test]
async fn test_rtt_override_adjusts_without_probing() {
    let cfg = MockServerConfig {
        ttft: 80.0,
        itl: 10.0,
        workers: 8,
        no_tokenizer: true,
        ..MockServerConfig::default()
    };
    let h = AIPerfHarness::new_with(cfg).await;
    let r = h.run(&format!(
        "--model {MODEL} --url {} --endpoint-type chat --streaming \
         --network-latency-mean 5.0 \
         --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
         --workers-max {WORKERS_MAX} --ui {UI}",
        h.mock.url
    ));
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as u32, REQUEST_COUNT);

    let export = r.artifacts.json();
    for key in ADJUSTED_KEYS {
        assert!(
            export.get(key).is_some(),
            "{key} missing from JSON export with override"
        );
    }

    // Fixed RTT shifts latency averages without changing dispersion.
    let rtt_avg = export["network_rtt"]["avg"]
        .as_f64()
        .expect("network_rtt.avg");
    assert!((rtt_avg - 5.0).abs() <= 1e-3, "network_rtt.avg={rtt_avg}");

    // The oracle's network_rtt keeps the full statistics band even at one
    // fixed mean: unit + avg/min/max/sum/std + p1..p99, with the
    // derived metric's trivial count dropped.
    let rtt = export["network_rtt"]
        .as_object()
        .expect("network_rtt entry");
    let mut rtt_keys: Vec<&str> = rtt.keys().map(String::as_str).collect();
    rtt_keys.sort_unstable();
    assert_eq!(
        rtt_keys,
        vec![
            "avg", "max", "min", "p1", "p10", "p25", "p5", "p50", "p75", "p90", "p95", "p99",
            "std", "sum", "unit",
        ],
        "network_rtt must carry the oracle band at a fixed mean"
    );
    assert!((rtt["sum"].as_f64().expect("sum") - 5.0).abs() <= 1e-3);

    for (raw_tag, adjusted_tag) in [
        (
            "time_to_first_token",
            "network_adjusted_time_to_first_token",
        ),
        ("request_latency", "network_adjusted_request_latency"),
    ] {
        let raw_avg = export[raw_tag]["avg"].as_f64().expect("raw avg");
        let adj_avg = export[adjusted_tag]["avg"].as_f64().expect("adjusted avg");
        assert!(
            ((raw_avg - adj_avg) - 5.0).abs() <= 1e-2,
            "{raw_tag}: raw_avg={raw_avg} adj_avg={adj_avg}"
        );
        let raw_std = export[raw_tag]["std"].as_f64().expect("raw std");
        let adj_std = export[adjusted_tag]["std"].as_f64().expect("adjusted std");
        assert!(
            (raw_std - adj_std).abs() <= 1e-6,
            "{raw_tag}: raw_std={raw_std} adj_std={adj_std}"
        );
    }

    assert!(
        r.artifacts.find_file(NETWORK_LATENCY_GLOB).is_none(),
        "unexpected network latency JSONL artifact with override"
    );
}

// ---------------------------------------------------------------------------
// Per-worker-group RTT: distributed runs adjust each record by the RTT of the
// worker group that issued it.
// ---------------------------------------------------------------------------

const RTT_OVERRIDE_ENV: &str = "AIPERF_TEST_NETWORK_RTT_MS_BY_WORKER_GROUP";
const EXACT_FOLD_ENV: &str = "AIPERF_RUNTIME_EXACT_FOLD";
const WORKER_GROUPS: u64 = 4;
const GROUP_REQUESTS: u32 = 20;
/// Deliberately heterogeneous per-group RTTs (ms), all below every latency
/// the deterministic mock produces (TTFT 80 ms), so nothing clamps.
const HETEROGENEOUS_RTTS_MS: [f64; 4] = [0.1, 10.0, 25.0, 40.0];
/// Group 3's RTT exceeds every record's latency, so each of its records clamps.
const CLAMPING_RTTS_MS: [f64; 4] = [0.1, 10.0, 25.0, 5000.0];
/// Request-start-anchored metrics the network adjustment applies to.
const ADJUSTED_SOURCES: [&str; 3] = [
    "request_latency",
    "time_to_first_token",
    "time_to_first_output_token",
];

fn deterministic_mock() -> MockServerConfig {
    MockServerConfig {
        ttft: 80.0,
        itl: 10.0,
        ttft_jitter_cv: 0.0,
        itl_jitter_cv: 0.0,
        workers: 8,
        no_tokenizer: true,
        fixed_output_tokens: Some(8),
        ..MockServerConfig::default()
    }
}

fn override_value(rtts_ms: &[f64]) -> String {
    rtts_ms
        .iter()
        .enumerate()
        .map(|(group, rtt)| format!("{group}={rtt}"))
        .collect::<Vec<_>>()
        .join(",")
}

/// `--worker-groups 4` with a fixed authored mean that the test override then
/// replaces per group. Server metrics stay at their default (on), so each
/// group's scrape ships on the same partition as its RTT-adjusted records.
fn run_worker_groups(
    h: &AIPerfHarness,
    artifact_subdir: &str,
    rtts_ms: &[f64],
    exact_fold: bool,
) -> RunResult {
    let rtt_override = override_value(rtts_ms);
    h.run_env_in(
        &format!(
            "--model {MODEL} --url {} --endpoint-type chat --streaming \
             --dispatch independent --network-latency-mean 1.0 --worker-groups {WORKER_GROUPS} --random-seed 42 \
             --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
             --output-tokens-mean 8 --output-tokens-stddev 0 \
             --request-count {GROUP_REQUESTS} --concurrency 4 --ui {UI}",
            h.mock.url
        ),
        artifact_subdir,
        &[
            (RTT_OVERRIDE_ENV, rtt_override.as_str()),
            (EXACT_FOLD_ENV, if exact_fold { "1" } else { "0" }),
        ],
    )
}

fn stat(export: &serde_json::Value, tag: &str, key: &str) -> f64 {
    export[tag][key]
        .as_f64()
        .unwrap_or_else(|| panic!("{tag}.{key} missing from export: {}", export[tag]))
}

fn record_metric(record: &serde_json::Value, tag: &str) -> f64 {
    record["metrics"][tag]["value"]
        .as_f64()
        .unwrap_or_else(|| panic!("record metric {tag} missing: {}", record["metrics"]))
}

/// The worker group that issued a record. Every group's autonomous issuer
/// stamps its `m`-th profiling turn with global ordinal `m * groups + group`
/// (no warmup, so the phase base is 0), so the residue identifies the group.
/// The assertions below are self-checking: a wrong attribution would not
/// reproduce the exported adjusted min/max. This holds only under autonomous
/// issuance; controller-owned routing assigns ordinals dynamically, and the
/// assertions would then fail loudly rather than pass falsely.
fn issuing_group(record: &serde_json::Value) -> usize {
    let ordinal = record["metadata"]["global_dispatch_index"]
        .as_u64()
        .unwrap_or_else(|| {
            panic!(
                "record without global_dispatch_index: {}",
                record["metadata"]
            )
        });
    (ordinal % WORKER_GROUPS) as usize
}

fn assert_close(actual: f64, expected: f64, context: &str) {
    assert!(
        (actual - expected).abs() <= 1e-6,
        "{context}: actual={actual} expected={expected}"
    );
}

/// Assert a successful multi-group run of `expected_records` records whose
/// every record was adjusted by its own group's RTT, where `group_of` names the
/// worker group that issued a record and `rtts_ms[group]` is that group's RTT.
/// Returns the per-group record counts.
fn assert_per_group_adjustment(
    r: &RunResult,
    rtts_ms: &[f64],
    expected_records: usize,
    group_of: fn(&serde_json::Value) -> usize,
) -> Vec<usize> {
    assert!(r.success(), "distributed run failed: {}", r.stderr);
    assert_eq!(r.artifacts.request_count() as usize, expected_records);
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "--worker-groups did not reach the runner (single-process run)"
    );
    let export = r.artifacts.json();
    let records = r.artifacts.jsonl();
    assert_eq!(records.len(), expected_records);

    let mut per_group = vec![0_usize; rtts_ms.len()];
    for record in &records {
        per_group[group_of(record)] += 1;
    }
    assert!(
        per_group.iter().all(|count| *count > 0),
        "every worker group must issue records: {per_group:?}"
    );

    // `network_rtt` is the run-level mean RTT as the oracle's count=1
    // degenerate band: the worker-group count must not scale it,
    // so min == max == avg == sum == the pooled mean and std == 0, with the
    // derived metric's trivial count dropped at export.
    let pooled_mean = rtts_ms.iter().sum::<f64>() / rtts_ms.len() as f64;
    let rtt = export["network_rtt"]
        .as_object()
        .expect("network_rtt entry");
    assert!(
        !rtt.contains_key("count"),
        "the derived band drops its trivial count: {rtt:?}"
    );
    for key in ["min", "max", "avg", "sum", "p50"] {
        assert_close(
            stat(&export, "network_rtt", key),
            pooled_mean,
            &format!("network_rtt.{key} is the run-level pooled mean"),
        );
    }
    assert_close(stat(&export, "network_rtt", "std"), 0.0, "network_rtt.std");

    // Recompute every adjusted distribution from the raw per-record values,
    // subtracting each record's own group's RTT (clamped at zero).
    let mut clamped = vec![false; records.len()];
    for source in ADJUSTED_SOURCES {
        let adjusted: Vec<f64> = records
            .iter()
            .enumerate()
            .map(|(index, record)| {
                let raw = record_metric(record, source);
                let rtt = rtts_ms[group_of(record)];
                clamped[index] |= raw < rtt;
                (raw - rtt).max(0.0)
            })
            .collect();
        let tag = format!("network_adjusted_{source}");
        let min = adjusted.iter().copied().fold(f64::INFINITY, f64::min);
        let max = adjusted.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let avg = adjusted.iter().sum::<f64>() / adjusted.len() as f64;
        assert_close(stat(&export, &tag, "min"), min, &format!("{tag}.min"));
        assert_close(stat(&export, &tag, "max"), max, &format!("{tag}.max"));
        assert_close(stat(&export, &tag, "avg"), avg, &format!("{tag}.avg"));
        if !clamped.iter().any(|clamped| *clamped) {
            // No clamping: avg(raw) - avg(adjusted) is the record-weighted
            // mean of the group RTTs.
            let weighted_rtt = per_group
                .iter()
                .zip(rtts_ms)
                .map(|(count, rtt)| *count as f64 * rtt)
                .sum::<f64>()
                / records.len() as f64;
            assert_close(
                stat(&export, source, "avg") - stat(&export, &tag, "avg"),
                weighted_rtt,
                &format!("{source}: avg(raw) - avg(adjusted)"),
            );
        }
    }
    assert_eq!(
        stat(&export, "network_adjusted_clamped_records", "avg") as usize,
        clamped.iter().filter(|clamped| **clamped).count(),
        "clamped-record count"
    );

    // Network invariance: RTT cancels in inter-token / inter-chunk latency, so
    // neither has an adjusted variant and ITL is the unadjusted per-record mean.
    for tag in ["inter_token_latency", "inter_chunk_latency"] {
        assert!(export.get(tag).is_some(), "{tag} missing");
        assert!(
            export.get(format!("network_adjusted_{tag}")).is_none(),
            "{tag} must not be network-adjusted"
        );
    }
    let itl: Vec<f64> = records
        .iter()
        .map(|record| record_metric(record, "inter_token_latency"))
        .collect();
    assert_close(
        stat(&export, "inter_token_latency", "avg"),
        itl.iter().sum::<f64>() / itl.len() as f64,
        "inter_token_latency is untouched by the per-group RTT",
    );
    per_group
}

fn assert_even_split(per_group: &[usize]) {
    // 20 requests over 4 residue classes: 5 each.
    assert_eq!(per_group, [5, 5, 5, 5], "per-group record split");
}

#[tokio::test]
async fn test_worker_groups_heterogeneous_rtt_store_merge() {
    let h = AIPerfHarness::new_with(deterministic_mock()).await;
    let r = run_worker_groups(&h, "store", &HETEROGENEOUS_RTTS_MS, true);
    let per_group = assert_per_group_adjustment(
        &r,
        &HETEROGENEOUS_RTTS_MS,
        GROUP_REQUESTS as usize,
        issuing_group,
    );
    assert_even_split(&per_group);
    assert_eq!(
        stat(
            &r.artifacts.json(),
            "network_adjusted_clamped_records",
            "avg"
        ),
        0.0,
        "every latency exceeds its own group's RTT"
    );
}

#[tokio::test]
async fn test_network_rtt_is_the_degenerate_pooled_mean_band_in_raw_export() {
    // Even with heterogeneous per-group overrides, the exported
    // `network_rtt` is the oracle's count=1 degenerate band at the run-level
    // pooled mean — the worker-group count must not scale the sum or leave a
    // spread (the oracle's `_network_rtt_result` takes a single float).
    let h = AIPerfHarness::new_with(deterministic_mock()).await;
    let rtts_ms = [6.0, 6.0, 6.0, 4.0];
    let r = run_worker_groups(&h, "rtt-pooled-mean", &rtts_ms, false);
    assert!(r.success(), "run failed: {}", r.stderr);

    let export = r.artifacts.json();
    let pooled_mean = 5.5;
    for key in ["min", "max", "avg", "sum", "p1", "p50", "p99"] {
        assert_eq!(
            stat(&export, "network_rtt", key),
            pooled_mean,
            "network_rtt.{key}"
        );
    }
    assert_eq!(stat(&export, "network_rtt", "std"), 0.0, "network_rtt.std");
    assert!(
        export["network_rtt"].get("count").is_none(),
        "the derived band drops its trivial count: {}",
        export["network_rtt"]
    );
}

#[tokio::test]
async fn test_worker_groups_heterogeneous_rtt_records_merge() {
    let h = AIPerfHarness::new_with(deterministic_mock()).await;
    let r = run_worker_groups(&h, "records", &HETEROGENEOUS_RTTS_MS, false);
    let per_group = assert_per_group_adjustment(
        &r,
        &HETEROGENEOUS_RTTS_MS,
        GROUP_REQUESTS as usize,
        issuing_group,
    );
    assert_even_split(&per_group);
    assert_eq!(
        stat(
            &r.artifacts.json(),
            "network_adjusted_clamped_records",
            "avg"
        ),
        0.0,
        "every latency exceeds its own group's RTT"
    );
}

#[tokio::test]
async fn test_worker_groups_clamped_records_are_counted_per_group() {
    let h = AIPerfHarness::new_with(deterministic_mock()).await;
    for (subdir, exact_fold) in [("store", true), ("records", false)] {
        let r = run_worker_groups(&h, subdir, &CLAMPING_RTTS_MS, exact_fold);
        let per_group = assert_per_group_adjustment(
            &r,
            &CLAMPING_RTTS_MS,
            GROUP_REQUESTS as usize,
            issuing_group,
        );
        assert_even_split(&per_group);
        let export = r.artifacts.json();
        assert_eq!(
            stat(&export, "network_adjusted_clamped_records", "avg") as usize,
            per_group[3],
            "{subdir}: exactly group 3's records clamp under its 5 s RTT"
        );
        assert_eq!(
            stat(&export, "network_adjusted_request_latency", "min"),
            0.0,
            "{subdir}: clamped records floor at zero"
        );
    }
}

// ---------------------------------------------------------------------------
// Graph-mode distributed: the same per-group adjustment through the graph
// runner's two ship paths. Exact-fold (the default) ships a folded store the
// controller merges with `merge_store_partitions`; retain
// (`AIPERF_RUNTIME_EXACT_FOLD=0`) ships raw records the controller merges with
// `merge_records_by_concatenation`, which renumbers slots densely and must
// stamp each record with its own partition's RTT.
// ---------------------------------------------------------------------------

/// A multi-root single-turn DAG: each trace instance is a root plus two forks.
const GRAPH_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/dag/multi_root_single_turn.dag.jsonl"
);
const GRAPH_WORKER_GROUPS: u64 = 2;
const GRAPH_TRACES: u64 = 6;
/// Nodes per trace instance in [`GRAPH_FIXTURE`] (root + two forks).
const GRAPH_NODES_PER_TRACE: u64 = 3;
/// Two groups with different RTTs (ms), both below the mock's 80 ms TTFT.
const GRAPH_RTTS_MS: [f64; 2] = [1.0, 30.0];

/// The global trace-instance ordinal of a graph record, parsed from its
/// `"{template}::instance-{ordinal}"` conversation id.
fn graph_instance_ordinal(record: &serde_json::Value) -> u64 {
    let conversation_id = record["metadata"]["conversation_id"]
        .as_str()
        .unwrap_or_else(|| {
            panic!(
                "graph record without conversation_id: {}",
                record["metadata"]
            )
        });
    conversation_id
        .rsplit_once("::instance-")
        .and_then(|(_, ordinal)| ordinal.parse().ok())
        .unwrap_or_else(|| panic!("conversation_id {conversation_id:?} has no instance ordinal"))
}

/// The worker group that ran a graph record. Graph worker groups do not use the
/// scheduled issuer's dispatch-ordinal residue: `PartitionedGraphTraceSource`
/// (`aiperf_workloads::graph::workload`) gives group `g` of `C` the global trace
/// ordinals `g, g + C, g + 2C, ...` (no warmup, so the start ordinal is 0) and
/// stamps each ordinal into every node's trace id, which the record exports as
/// its `conversation_id`. As in the scheduled tests, the assertions are
/// self-checking: a wrong attribution would not reproduce the exported
/// adjusted min/max.
fn graph_issuing_group(record: &serde_json::Value) -> usize {
    (graph_instance_ordinal(record) % GRAPH_WORKER_GROUPS) as usize
}

fn run_graph_worker_groups(
    h: &AIPerfHarness,
    artifact_subdir: &str,
    exact_fold: bool,
) -> RunResult {
    let rtt_override = override_value(&GRAPH_RTTS_MS);
    h.run_env_in(
        &format!(
            "--model {MODEL} --url {} --endpoint-type chat --streaming \
             --input-file {GRAPH_FIXTURE} --custom-dataset-type dag_jsonl \
             --num-conversations {GRAPH_TRACES} --concurrency 3 \
             --dispatch independent --network-latency-mean 1.0 --worker-groups {GRAPH_WORKER_GROUPS} \
             --random-seed 7 --ui {UI}",
            h.mock.url
        ),
        artifact_subdir,
        &[
            (RTT_OVERRIDE_ENV, rtt_override.as_str()),
            (EXACT_FOLD_ENV, if exact_fold { "1" } else { "0" }),
        ],
    )
}

#[tokio::test]
async fn test_graph_worker_groups_heterogeneous_rtt() {
    let h = AIPerfHarness::new_with(deterministic_mock()).await;
    for (subdir, exact_fold) in [("store", true), ("records", false)] {
        let r = run_graph_worker_groups(&h, subdir, exact_fold);
        let per_group = assert_per_group_adjustment(
            &r,
            &GRAPH_RTTS_MS,
            (GRAPH_TRACES * GRAPH_NODES_PER_TRACE) as usize,
            graph_issuing_group,
        );
        // Six traces interleave over two groups: three traces (nine nodes) each.
        let per_trace_group = (GRAPH_TRACES / GRAPH_WORKER_GROUPS * GRAPH_NODES_PER_TRACE) as usize;
        assert_eq!(
            per_group,
            vec![per_trace_group; GRAPH_WORKER_GROUPS as usize],
            "{subdir}: per-group graph record split"
        );
        // V2 is a final report summary, so empty live sketches do not
        // discriminate store-vs-record shipping here. Both explicit environment
        // arms must preserve RTT-adjusted results above and report-equivalent
        // timings below; partition codec tests cover the internal wire shape.
        let heartbeat = r.artifacts.read_json_file("**/distributed-heartbeat.json");
        let report = r.artifacts.native_json();
        assert_eq!(heartbeat["schema_version"], 2);
        assert!(report["metrics"].get("request_latency").is_some());
        for metric in [
            "time_to_first_token",
            "inter_token_latency",
            "request_latency",
        ] {
            assert_eq!(
                heartbeat["metrics"].get(metric),
                report["metrics"].get(metric),
                "{subdir}: {metric}"
            );
        }
        assert_eq!(
            stat(
                &r.artifacts.json(),
                "network_adjusted_clamped_records",
                "avg"
            ),
            0.0,
            "{subdir}: every latency exceeds its own group's RTT"
        );
    }
}

// ---------------------------------------------------------------------------
// Host pooling: worker groups on one host measure one network path, so the
// controller pools their probe samples into one RTT instead of reporting N
// noisy means.
// ---------------------------------------------------------------------------

const POOLED_WORKER_GROUPS: u64 = 3;
const POOLED_REQUESTS: u32 = 30;

/// `--worker-groups 3` measuring RTT with live probes (no override), so every
/// group ships a probe summary under this machine's one host name.
fn run_probed_worker_groups(
    h: &AIPerfHarness,
    artifact_subdir: &str,
    exact_fold: bool,
) -> RunResult {
    h.run_env_in(
        &format!(
            "--model {MODEL} --url {} --endpoint-type chat --streaming \
             --network-latency-automatic --network-latency-ping-interval 0.05 \
             --worker-groups {POOLED_WORKER_GROUPS} --random-seed 42 \
             --synthetic-input-tokens-mean 64 --synthetic-input-tokens-stddev 0 \
             --output-tokens-mean 8 --output-tokens-stddev 0 \
             --request-count {POOLED_REQUESTS} --concurrency 3 --ui {UI}",
            h.mock.url
        ),
        artifact_subdir,
        &[(EXACT_FOLD_ENV, if exact_fold { "1" } else { "0" })],
    )
}

#[tokio::test]
async fn test_probed_worker_groups_on_one_host_share_one_pooled_rtt() {
    let h = AIPerfHarness::new_with(deterministic_mock()).await;
    for (subdir, exact_fold) in [("store", true), ("records", false)] {
        let r = run_probed_worker_groups(&h, subdir, exact_fold);
        assert!(
            r.success(),
            "{subdir}: distributed run failed: {}",
            r.stderr
        );
        assert_eq!(r.artifacts.request_count() as u32, POOLED_REQUESTS);
        assert!(
            r.artifacts
                .find_file("**/distributed-heartbeat.json")
                .is_some(),
            "{subdir}: --worker-groups did not reach the runner (single-process run)"
        );
        let export = r.artifacts.json();
        let records = r.artifacts.jsonl();
        assert_eq!(records.len(), POOLED_REQUESTS as usize);

        // Every group shares this host, so the per-group map holds one pooled
        // value. Under full-suite load the live probes can land slightly
        // different windows per group, so only the SHAPE is pinned here: the
        // oracle's full band keys with a sane spread, never a
        // bare scalar. The exact degenerate-equality case is pinned by
        // the fixed-mean witnesses above.
        let mean = stat(&export, "network_rtt", "avg");
        assert!(mean > 0.0, "{subdir}: network_rtt.avg={mean}");
        for key in [
            "min", "max", "sum", "std", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99",
        ] {
            assert!(
                export["network_rtt"].get(key).is_some(),
                "{subdir}: network_rtt.{key} missing from the band"
            );
        }
        assert!(
            !export["network_rtt"]
                .as_object()
                .unwrap()
                .contains_key("count")
        );
        // The measured values stay sane: spread is tiny relative to the mean.
        let rtt = stat(&export, "network_rtt", "avg");
        let min = stat(&export, "network_rtt", "min");
        let max = stat(&export, "network_rtt", "max");
        assert!(
            min > 0.0 && min <= rtt && rtt <= max && max - min <= rtt * 0.5,
            "{subdir}: pooled band must stay tight around the mean: min={min} avg={rtt} max={max}"
        );

        // Every record, whichever group issued it, is adjusted by that one RTT.
        for source in ADJUSTED_SOURCES {
            let tag = format!("network_adjusted_{source}");
            let adjusted: Vec<f64> = records
                .iter()
                .map(|record| {
                    let raw = record_metric(record, source);
                    assert!(raw > rtt, "{subdir}: {source}={raw} must exceed rtt={rtt}");
                    raw - rtt
                })
                .collect();
            let min = adjusted.iter().copied().fold(f64::INFINITY, f64::min);
            let max = adjusted.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            assert_close(
                stat(&export, &tag, "min"),
                min,
                &format!("{subdir}: {tag}.min"),
            );
            assert_close(
                stat(&export, &tag, "max"),
                max,
                &format!("{subdir}: {tag}.max"),
            );
            assert_close(
                stat(&export, source, "avg") - stat(&export, &tag, "avg"),
                rtt,
                &format!("{subdir}: {source}: avg(raw) - avg(adjusted)"),
            );
        }
        assert_eq!(
            stat(&export, "network_adjusted_clamped_records", "avg"),
            0.0,
            "{subdir}: no record is shorter than a loopback RTT"
        );
    }
}

#[tokio::test]
async fn test_single_process_rtt_override_keeps_scalar_shape() {
    let h = AIPerfHarness::new_with(deterministic_mock()).await;
    let r = h.run_env(
        &format!(
            "--model {MODEL} --url {} --endpoint-type chat --streaming \
             --network-latency-mean 1.0 \
             --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
             --workers-max {WORKERS_MAX} --ui {UI}",
            h.mock.url
        ),
        &[(RTT_OVERRIDE_ENV, "0=7.5,3=40")],
    );
    assert!(r.success(), "run failed: {}", r.stderr);
    assert!(
        r.stdout.contains(RTT_OVERRIDE_ENV),
        "an applied override must be warned"
    );
    let export = r.artifacts.json();
    // One group: the degenerate band, never a bare scalar.

    for key in ["avg", "min", "max"] {
        assert_close(
            stat(&export, "network_rtt", key),
            7.5,
            &format!("network_rtt.{key}"),
        );
    }
    // One value still lowers through the distribution kernel —
    // the oracle's degenerate band (std 0, every percentile the mean),
    // never a bare scalar.
    let mean = stat(&export, "network_rtt", "avg");
    for key in [
        "min", "max", "p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99",
    ] {
        assert_close(
            stat(&export, "network_rtt", key),
            mean,
            &format!("degenerate band's {key} must equal the mean"),
        );
    }
    assert_eq!(
        stat(&export, "network_rtt", "std"),
        0.0,
        "a single group's RTT keeps a zero-std band"
    );
    let raw = stat(&export, "request_latency", "avg");
    let adjusted = stat(&export, "network_adjusted_request_latency", "avg");
    assert!(
        ((raw - adjusted) - 7.5).abs() <= 1e-6,
        "raw={raw} adjusted={adjusted}"
    );

    // Same shape and value as an authored fixed mean with no override.
    let authored = h.run_in(
        &format!(
            "--model {MODEL} --url {} --endpoint-type chat --streaming \
             --network-latency-mean 7.5 \
             --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
             --workers-max {WORKERS_MAX} --ui {UI}",
            h.mock.url
        ),
        "authored",
    );
    assert!(authored.success(), "run failed: {}", authored.stderr);
    assert_eq!(
        authored.artifacts.json()["network_rtt"],
        export["network_rtt"],
        "override and authored mean produce the same network_rtt"
    );
}

#[tokio::test]
async fn test_malformed_rtt_override_fails_the_run() {
    let h = AIPerfHarness::new_with(deterministic_mock()).await;
    let r = h.run_env(
        &format!(
            "--model {MODEL} --url {} --endpoint-type chat --streaming \
             --network-latency-mean 1.0 \
             --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
             --workers-max {WORKERS_MAX} --ui {UI}",
            h.mock.url
        ),
        &[(RTT_OVERRIDE_ENV, "0=fast")],
    );
    assert!(!r.success(), "a malformed override must fail the run");
    assert!(
        r.stdout.contains(RTT_OVERRIDE_ENV),
        "the failure must name the override: {}",
        r.stdout
    );
}

/// Probe-sample rows of a run's network latency artifact (empty when absent).
fn probe_sample_count(r: &RunResult) -> usize {
    read_network_lines(r).map_or(0, |lines| lines.len())
}

/// Authored two-or-more-phase config with calibration probing every 50 ms
/// against the deterministic mock (about 160 ms per request).
fn phased_network_config(h: &AIPerfHarness, phases: &str, workers: u32) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         benchmark:\n\
        \x20 models: [{MODEL}]\n\
        \x20 endpoint:\n\
        \x20   urls: [\"{}\"]\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: synthetic\n\
        \x20   entries: 200\n\
        \x20   prompts:\n\
        \x20     isl: 8\n\
        \x20     osl: 8\n\
        \x20 phases:\n\
         {phases}\
        \x20 networkLatency: {{enabled: true, pingInterval: 0.05}}\n\
        \x20 gpuTelemetry: {{enabled: false}}\n\
        \x20 serverMetrics: {{enabled: false}}\n\
        \x20 runtime:\n\
        \x20   ui: none\n\
        \x20   workers: {workers}\n",
        h.mock.url
    )
}

fn run_phased_network_config(h: &AIPerfHarness, name: &str, config: &str) -> RunResult {
    let tmp = tempfile::TempDir::new().expect("tempdir");
    let cfg_file = tmp.path().join(name);
    std::fs::write(&cfg_file, config).expect("write config");
    h.run(&format!(
        "--config {} --random-seed 42 --export-level raw --tokenizer builtin",
        cfg_file.display()
    ))
}

/// Probes measure the PROFILING path only. A long warmup must not add probe
/// samples to the calibration mean: the oracle's own warmup contamination is a
/// defect to avoid, not behavior to copy, and the single-graph and
/// thread-sharded executors must agree. About 3 s of warmup at a 50 ms ping
/// interval would add roughly 60 samples; the profiling window is ~0.2 s, so a
/// run that excluded warmup stays far below the bound.
async fn assert_warmup_is_excluded_from_probing(workers: u32) {
    let h = AIPerfHarness::new_with(deterministic_mock()).await;
    let phases = "\
        \x20   - name: warmup\n\
        \x20     kind: warmup\n\
        \x20     type: concurrency\n\
        \x20     requests: 80\n\
        \x20     concurrency: 4\n\
        \x20   - name: profiling\n\
        \x20     kind: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: 4\n\
        \x20     concurrency: 4\n";
    let r = run_phased_network_config(
        &h,
        "warmup_excluded.yaml",
        &phased_network_config(&h, phases, workers),
    );
    assert!(
        r.success(),
        "warmup-then-profiling run failed: {}",
        r.stderr
    );
    let samples = probe_sample_count(&r);
    assert!(
        samples > 0,
        "calibration must still probe the profiling window"
    );
    assert!(
        samples <= 25,
        "{workers} worker(s): {samples} probe samples means warmup traffic was probed; \
         calibration must cover only the profiling phase"
    );
}

#[tokio::test]
async fn test_single_graph_calibration_excludes_warmup_probes() {
    assert_warmup_is_excluded_from_probing(1).await;
}

#[tokio::test]
async fn test_thread_sharded_calibration_excludes_warmup_probes() {
    assert_warmup_is_excluded_from_probing(4).await;
}

/// The probe sidecar is shared by every profiling phase, so it must keep
/// probing in later phases instead of stopping at the first phase's end. A short
/// first phase followed by a ~3 s second phase yields on the order of 60
/// samples when probing continues and only a handful when it stops.
#[tokio::test]
async fn test_calibration_keeps_probing_in_later_profiling_phases() {
    let h = AIPerfHarness::new_with(deterministic_mock()).await;
    let phases = "\
        \x20   - name: profiling-a\n\
        \x20     kind: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: 4\n\
        \x20     concurrency: 4\n\
        \x20   - name: profiling-b\n\
        \x20     kind: profiling\n\
        \x20     type: concurrency\n\
        \x20     requests: 20\n\
        \x20     concurrency: 1\n";
    let r = run_phased_network_config(
        &h,
        "later_phase_probing.yaml",
        &phased_network_config(&h, phases, 1),
    );
    assert!(r.success(), "two-profiling-phase run failed: {}", r.stderr);
    let samples = probe_sample_count(&r);
    assert!(
        samples >= 30,
        "only {samples} probe samples: probing stopped after the first profiling phase"
    );
}

/// Probe `timestamp_ns` rows are wall-clock epoch nanoseconds (the oracle's
/// `time.time_ns()` and the clock server-metrics rows use). A row carrying the
/// run's monotonic clock cannot be joined to another artifact or an external
/// system.
#[tokio::test]
async fn test_network_latency_jsonl_timestamps_are_utc_epoch_nanoseconds() {
    let epoch_ns = || {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("system clock after the epoch")
            .as_nanos() as i64
    };
    let h = AIPerfHarness::new().await;
    let before_ns = epoch_ns();
    let r = h.run(&format!(
        "--model {MODEL} --url {} --endpoint-type chat --streaming \
         --network-latency-automatic --network-latency-ping-interval 0.05 \
         --request-count {REQUEST_COUNT} --concurrency {CONCURRENCY} \
         --workers-max {WORKERS_MAX} --ui {UI}",
        h.mock.url
    ));
    let after_ns = epoch_ns();
    assert!(r.success(), "run failed: {}", r.stderr);

    let lines = read_network_lines(&r).expect("network latency JSONL artifact was not written");
    assert!(!lines.is_empty(), "network latency JSONL artifact is empty");
    let slack_ns = 60_000_000_000;
    for sample in &lines {
        let timestamp_ns = sample["timestamp_ns"].as_i64().expect("timestamp_ns");
        assert!(
            (before_ns - slack_ns..=after_ns + slack_ns).contains(&timestamp_ns),
            "probe timestamp_ns {timestamp_ns} is not a UTC epoch reading within the run \
             window [{before_ns}, {after_ns}]"
        );
    }
}
