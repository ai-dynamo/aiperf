// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! End-to-end graph distribution, including DAG and AIPerf traces, typed Public
//! sources, global session budgets and configured warmup directive capacities.
//!
//! `--worker-groups 3` on a graph dataset makes the launched `aiperf` a controller that
//! spawns three `aiperf --worker-group` children; each partitions the trace instances by
//! `instance_ordinal % worker_group_count` (PartitionedGraphTraceSource), runs its interleaved
//! slice, and ships its graph records; the controller concatenation-merges them (records
//! carry local per-worker-group indices, wall-clock ordered) into one report.
//!
//! `--dispatch centralized` selects the other shape: the controller's single
//! issuer names every whole trace and places it on a least-loaded worker group,
//! and each worker group drives its graph phase off the credit lane instead of
//! its own residue partition.

use crate::common;
use arrow::array::{Array, Float64Array, StringArray};
use common::*;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use serde_json::Value;

fn wall_epoch_ns() -> i64 {
    i64::try_from(
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos(),
    )
    .unwrap()
}

fn assert_adaptive_wall_times_are_measured(result: &RunResult, before: i64, after: i64) {
    let path = result
        .artifacts
        .find_file("**/adaptive_scale_events.jsonl")
        .unwrap();
    let raw = std::fs::read_to_string(path).unwrap();
    assert!(!raw.is_empty(), "adaptive events must exist");
    for line in raw.lines() {
        let event: Value = serde_json::from_str(line).unwrap();
        let timestamp = event["timestamp_ns"].as_i64().expect("measured wall epoch");
        assert!((before..=after).contains(&timestamp), "{event}");
        assert_eq!(event["timestamp"].as_i64(), Some(timestamp));
        assert!(
            event["timestamp_utc"]
                .as_str()
                .is_some_and(|utc| utc.ends_with('Z'))
        );
    }
}

fn assert_heartbeat_report_metrics(result: &RunResult, heartbeat: &Value) {
    let report = result.artifacts.native_json();
    assert_eq!(heartbeat["schema_version"], 2);
    assert_eq!(heartbeat["metrics_scope"], "profiling");
    assert!(report["metrics"].get("request_latency").is_some());
    for metric in [
        "time_to_first_token",
        "inter_token_latency",
        "request_latency",
    ] {
        assert_eq!(
            heartbeat["metrics"].get(metric),
            report["metrics"].get(metric),
            "{metric}"
        );
    }
    // The final summary does not discriminate store-vs-record shipping by
    // empty sketches. Partition codec tests own that internal wire distinction.
    assert!(heartbeat.get("latency_ms").is_none());
}

/// A multi-root single-turn DAG fixture: cheap to run many instances of, so a
/// `--num-conversations` sweep gives every worker group a non-empty interleaved slice.
const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/dag/multi_root_single_turn.dag.jsonl"
);

/// `aiperf profile --worker-groups 3` over a graph dataset runs end-to-end and merges every
/// worker group's graph records into one report.
#[tokio::test]
async fn test_graph_distributed() {
    let h = AIPerfHarness::new().await;
    let r = h.run_timeout(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
             --custom-dataset-type dag_jsonl --num-conversations 6 --concurrency 3 \
             --worker-groups 3 --random-seed 7 --ui simple",
            h.mock.url
        ),
        120,
    );
    assert!(r.success(), "graph distributed run failed: {}", r.stderr);

    // Only the controller emits the heartbeat after aggregating worker group heartbeats.
    assert!(
        r.artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "graph --worker-groups 3 must go through the controller (distributed-heartbeat.json sidecar)"
    );

    // The concatenation-merged report exists and carries the worker groups' graph records.
    let json = r.artifacts.json();
    assert!(
        !json.is_null(),
        "graph distributed merged report must exist"
    );
    assert!(
        r.artifacts.request_count() > 0.0,
        "merged graph report must carry records from the worker groups"
    );

    // The graph facts live in the authoritative native-v2 report, not in the
    // whole-run `profile_export_aiperf.json` summary export asserted above:
    // that export carries no `run` block at all, so `json["run"]["graph"]`
    // reads back as null for every format and would say nothing about this run.
    //
    // `sessions_started` is the `generated_agent` source's own tally. This run
    // is `dag_jsonl`, so the key must be absent rather than null or zero: a
    // reader has to be able to tell "this source has no sessions-started
    // notion" from "the tally is zero", and the controller writes it only for
    // the format that has one.
    let native = r.artifacts.native_json();
    let graph = &native["run"]["graph"];
    assert!(
        !graph.is_null(),
        "the merged report carries the graph facts: {native}"
    );
    assert!(
        graph.get("sessions_started").is_none(),
        "a dag_jsonl graph report carries no sessions_started: {graph}"
    );

    // A 1-worker-group run of the same seeded config dispatches the same conversations, so its
    // total record count and input-token distribution must match the 3-worker-group run
    // (deterministic-per-topology — the trace set is identical, only worker group ownership and
    // merge order differ). The 1-worker-group run takes the single-process path (no controller
    // sidecar), so it also confirms the sidecar above is a genuine multi-worker-group signal.
    let h1 = AIPerfHarness::new().await;
    let baseline = h1.run_timeout(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
             --custom-dataset-type dag_jsonl --num-conversations 6 --concurrency 3 \
             --worker-groups 1 --random-seed 7 --ui simple",
            h1.mock.url
        ),
        120,
    );
    assert!(
        baseline.success(),
        "1-worker-group graph run failed: {}",
        baseline.stderr
    );
    assert!(
        baseline
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_none(),
        "a 1-worker-group graph run must take the single-process path (no controller sidecar)"
    );
    assert_eq!(
        r.artifacts.request_count() as u64,
        baseline.artifacts.request_count() as u64,
        "3-worker-group graph run must dispatch the same total record count as 1-worker-group (same trace set)"
    );
    let worker_group_isl = &json["input_sequence_length"];
    let base_isl = &baseline.artifacts.json()["input_sequence_length"];
    assert!(
        !base_isl.is_null(),
        "baseline must report input_sequence_length"
    );
    assert_eq!(
        worker_group_isl, base_isl,
        "3-worker-group graph run must reproduce the 1-worker-group input-token distribution \
         (the partition covers the full trace set): 1-worker-group={base_isl} 3-worker-group={worker_group_isl}"
    );
}

/// Real graph-produced counters must survive both distributed shipping shapes:
/// retained raw records and the metrics-only folded Store. Two worker groups each
/// execute two joined DAG instances, so every group contributes non-zero stats.
///
/// Exact-fold defaults on and raw export does not disqualify it, so each arm
/// pins its retention decision through `AIPERF_RUNTIME_EXACT_FOLD` and proves
/// the selection from every worker group's DEBUG retention line: `0` ships
/// Records, `1` ships the folded Store.
#[tokio::test]
async fn test_distributed_dag_branch_stats_reach_merged_report_for_record_and_store_shipping() {
    const WORKER_GROUPS: usize = 2;
    for (export_level, exact_fold) in [("raw", false), ("summary", true)] {
        let h = AIPerfHarness::new().await;
        let input = write_jsonl(
            h.artifact_path(),
            "joined.dag.jsonl",
            &[
                serde_json::json!({"session_id":"root","turns":[
                    {"messages":[{"role":"user","content":"root-0"}],
                     "spawns":[{"children":["child"],"join_at":1}],"max_tokens":1},
                    {"messages":[{"role":"user","content":"root-1"}],"max_tokens":1}
                ]}),
                serde_json::json!({"session_id":"child","turns":[
                    {"messages":[{"role":"user","content":"child-0"}],"max_tokens":1}
                ]}),
            ],
        );
        let result = h.run_env_timeout_in_artifact_dir(
            &format!(
                "--model {DEFAULT_MODEL} --url {} --endpoint-type chat \
                 --input-file {} --custom-dataset-type dag_jsonl \
                 --num-conversations 4 --concurrency 2 --worker-groups {WORKER_GROUPS} \
                 --random-seed 7 --export-level {export_level} --ui simple \
                 --log-level DEBUG",
                h.mock.url,
                input.display(),
            ),
            &[(
                "AIPERF_RUNTIME_EXACT_FOLD",
                if exact_fold { "1" } else { "0" },
            )],
            180,
            h.artifact_path(),
        );
        assert!(result.success(), "{export_level}: {}", result.output());
        // The native logger writes to stdout; stderr mirrors must not double-count.
        let selections: Vec<&str> = result
            .stdout
            .lines()
            .filter(|line| line.contains("graph record retention path selected"))
            .collect();
        assert_eq!(
            selections.len(),
            WORKER_GROUPS,
            "{export_level}: expected one retention line per worker group, got {selections:?}"
        );
        let marker = format!("exact_fold={exact_fold}");
        assert!(
            selections.iter().all(|line| line.contains(&marker)),
            "{export_level}: every worker group must resolve {marker}; lines were {selections:?}"
        );
        let report = result.artifacts.native_json();
        let stats = &report["branch_stats"];
        assert_eq!(stats["children_spawned"], 4, "{export_level}: {report:#}");
        assert_eq!(stats["children_completed"], 4, "{export_level}: {report:#}");
        assert_eq!(stats["parents_suspended"], 4, "{export_level}: {report:#}");
        assert_eq!(stats["parents_resumed"], 4, "{export_level}: {report:#}");
    }
}

/// A graph run under controller-owned routing (`--dispatch centralized`) is
/// ADMITTED, binds its credit lane in every worker group, and completes with
/// exactly the trace set the autonomous partition produces.
///
/// The three log assertions are the structural proof that the controller-owned
/// path — not the autonomous one — actually executed: no autonomous graph run
/// can emit any of them. The issuer line additionally carries the per-worker-
/// group placement ledger, so this test fails if the issuer placed every credit
/// on one group (which is what a broken router, or a group that never bound its
/// lane, would look like) rather than distributing them.
///
/// The record assertions are what fails if placement were merely *plausible*:
/// the merged report's `request_count()` must equal the autonomous run's,
/// which catches a worker group replaying the whole corpus or dropping its
/// share (`trace_instances` itself dedups, so its `== 6` check alone would
/// not); and the deduplicated trace-instance set must equal the autonomous
/// run's too.
#[tokio::test]
async fn test_graph_centralized_dispatch_is_admitted_and_placed_dynamically() {
    let h = AIPerfHarness::new().await;
    let args = |extra: &str| {
        format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
             --custom-dataset-type dag_jsonl --num-conversations 6 --concurrency 3 \
             --worker-groups 2 --random-seed 7 --ui simple {extra}",
            h.mock.url
        )
    };
    let autonomous = h.run_timeout(&args(""), 120);
    assert!(
        autonomous.success(),
        "autonomous graph baseline failed: {}",
        autonomous.stderr
    );
    let baseline_traces = trace_instances(&autonomous);

    let r = h.run_timeout(&args("--max-workers 4 --dispatch centralized"), 120);
    assert!(
        r.success(),
        "a centralized graph run must be admitted and execute:\nstdout:\n{}\nstderr:\n{}",
        r.stdout,
        r.stderr
    );
    let output = format!("{}\n{}", r.stdout, r.stderr);
    assert!(
        output.contains("controller-owned routing: this controller issues every credit"),
        "the controller must admit the graph run to controller-owned routing:\n{output}"
    );
    assert!(
        output.contains(
            "graph phase executing controller-issued credits instead of its own trace partition"
        ),
        "each graph worker group must drive its phase from the credit lane:\n{output}"
    );
    assert!(
        output.contains("issued=6 settled=6"),
        "the issuer must place and settle exactly the authored six traces:\n{output}"
    );

    // `placements={0: 3, 1: 3}` — every worker group the router chose, and how
    // many credits it ran. Both must be non-zero: one group running everything
    // means the other never registered its lane.
    let placements = output
        .split("placements={")
        .nth(1)
        .and_then(|rest| rest.split('}').next())
        .unwrap_or_else(|| panic!("the issuer must report its placement ledger:\n{output}"))
        .to_owned();
    let counts: Vec<u64> = placements
        .split(',')
        .filter_map(|entry| entry.split(':').nth(1))
        .filter_map(|count| count.trim().parse().ok())
        .collect();
    assert_eq!(
        counts.len(),
        2,
        "both worker groups must appear: {placements}"
    );
    assert!(
        counts.iter().all(|count| *count > 0),
        "the router must place on both worker groups, not one: {placements}"
    );
    assert_eq!(
        counts.iter().sum::<u64>(),
        6,
        "the placement ledger must account for every issued credit: {placements}"
    );

    let traces = trace_instances(&r);
    assert_eq!(
        traces.len(),
        6,
        "six credits must produce six distinct trace instances, got {traces:?}"
    );
    assert_eq!(
        traces, baseline_traces,
        "controller-owned placement must execute the same trace set the autonomous partition \
         does: controller-owned={traces:?} autonomous={baseline_traces:?}"
    );
    assert_eq!(
        r.artifacts.request_count(),
        autonomous.artifacts.request_count(),
        "controller-owned routing must not duplicate or drop any node record"
    );
}

/// Every distinct `"{template}::instance-{ordinal}"` in a run's merged records,
/// sorted by ordinal. The ordinal is the controller's `dispatch_ordinal` under
/// controller-owned routing and the global session ordinal under the autonomous
/// partition, so the two are directly comparable.
fn trace_instances(run: &RunResult) -> Vec<String> {
    let mut ids: Vec<String> = run
        .artifacts
        .jsonl()
        .iter()
        .filter_map(|record| {
            record
                .get("metadata")?
                .get("conversation_id")?
                .as_str()
                .map(str::to_owned)
        })
        .collect();
    ids.sort_by_key(|id| {
        id.rsplit_once('-')
            .and_then(|(_, ordinal)| ordinal.parse::<u64>().ok())
            .unwrap_or(u64::MAX)
    });
    ids.dedup();
    ids
}

fn write_aiperf_trace_fixture() -> (tempfile::TempDir, std::path::PathBuf) {
    let directory = tempfile::TempDir::new().unwrap();
    let path = directory.path().join("sessions.jsonl");
    let records = (0..8)
        .map(|session| {
            serde_json::json!({
                "schema": "aiperf.trace.v1",
                "session_id": session,
                "block_size": 16,
                "segments": [
                    {"role": "user", "kind": ["text"], "hash_ids": [session + 1], "tokens": 16}
                ],
                "inference_calls": [
                    {"ts": 0.0, "segment_refs": [0], "usage": {"output_tokens": 3}}
                ]
            })
            .to_string()
        })
        .collect::<Vec<_>>()
        .join("\n");
    std::fs::write(&path, records).unwrap();
    (directory, path)
}

fn assert_trace_requests_received(
    harness: &AIPerfHarness,
    result: &RunResult,
    capture_start: usize,
    expected: usize,
    expected_model: &str,
) -> Vec<Value> {
    let records = result.artifacts.jsonl();
    assert_eq!(records.len(), expected, "{records:?}");
    let captures = harness.mock.state.request_captures();
    let posts: Vec<_> = captures[capture_start..]
        .iter()
        .filter(|capture| capture.method == "POST")
        .collect();
    assert_eq!(posts.len(), expected, "actual provider POST population");
    let mut ids = std::collections::BTreeSet::new();
    for record in &records {
        assert!(record["error"].is_null(), "{record}");
        assert_eq!(record["metadata"]["was_cancelled"], false);
        let id = record["metadata"]["x_request_id"].as_str().unwrap();
        assert!(ids.insert(id.to_owned()), "duplicate request UUID");
        let received: Vec<_> = posts
            .iter()
            .filter(|capture| capture.header("x-request-id") == Some(id.as_bytes()))
            .collect();
        assert_eq!(received.len(), 1, "unique record/provider UUID join");
        assert_eq!(received[0].route, "/v1/chat/completions");
        let payload: Value = serde_json::from_slice(&received[0].body).unwrap();
        assert_eq!(payload["model"], expected_model);
        assert!(!payload["messages"].as_array().unwrap().is_empty());
    }
    records
}

fn run_public_trace_request(
    inference_url: &str,
    source_url: &str,
    artifact_dir: &std::path::Path,
    groups: u32,
    dispatch: &str,
) -> RunResult {
    let cfg = serde_json::from_value(serde_json::json!({
        "models": {"strategy":"round_robin", "items":[{"name":"Qwen3-0.6B"}]},
        "endpoint": {
            "type":"chat", "urls":[format!("{inference_url}/v1/chat/completions")],
            "url_strategy":"round_robin", "streaming":true,
            "use_legacy_max_tokens":false, "use_server_token_count":true, "per_chunk_usage":false,
            "timeout_seconds":30.0, "connection_reuse":"pooled", "ssl_verify":true,
            "connection_limit":100, "keepalive_timeout":300.0, "download_video_content":false,
            "polling_interval_seconds":0.1, "extra":{}, "headers":{}, "http2":false,
            "wait_for_model_timeout":0.0, "wait_for_model_interval":5.0,
            "wait_for_model_mode":"inference", "proxy_from_env":false
        },
        "datasets": [{"type":"public", "name":"local-aiperf-traces", "format":"aiperf_trace",
            "source":{"type":"url", "url":source_url}, "sampling":"sequential", "options":{}}],
        "tokenizer": {"name":"cl100k_base", "revision":"main", "trust_remote_code":false, "apply_chat_template":false},
        "phases": [{"name":"profiling", "type":"concurrency", "concurrency":8, "sessions":8,
            "exclude_from_results":false, "seamless":false}],
        "runtime": {"workers":4, "workers_min":null, "worker_groups":groups, "dispatch":dispatch, "ui":"none"},
        "transport": {"type":"http"}, "metrics":{"slos":{}, "steady_state":{"enabled":false}},
        "artifacts": {"trace":false, "inputs_path":"inputs.json", "records_path":"profile_export.jsonl"},
        "export": {
            "visibility":{"dev_mode":false,"show_internal_metrics":false,"show_experimental_metrics":false},
            "genai_perf":{"enabled":false,"json":false,"csv":false},
            "console_txt":{"enabled":false,"width":140,"title":"AIPerf","metrics":{},"model_names":[],
                "usage_diff_threshold_pct":10.0,"osl_mismatch_threshold_pct":5.0,"osl_mismatch_max_tokens":50.0},
            "server_metrics":{"json":false,"csv":false}, "plugin_exporters":[]
        },
        "gpu_telemetry":{"enabled":false,"collector":"dcgm","mode":"summary","metrics_file":null,"urls":[]},
        "server_metrics":{"enabled":false,"formats":["json"],"urls":[],"discovery":{"mode":"auto","namespace":null,"label_selector":null}},
        "network_latency":{"enabled":false,"mean_ms":null,"ping_interval":1.0},
        "trajectory_start_min_ratio":0.0, "trajectory_start_max_ratio":0.0
    })).unwrap();
    let request = aiperf_core::protocol::runner_v2::RunRequestV2 {
        protocol_version: 2,
        run: aiperf_core::config::model::BenchmarkRun {
            benchmark_id: format!("public-graph-{groups}-{dispatch}"),
            artifact_dir: artifact_dir.to_path_buf(),
            cfg,
            cli_command: None,
            label: String::new(),
            random_seed: Some(7),
            planned_replay_traces: Default::default(),
            authored_corpus_bounds: None,
            sweep_id: None,
            trial: 0,
            variation: None,
            variables: Default::default(),
        },
    };
    let token_path = artifact_dir.join("no-token").display().to_string();
    let cache_path = artifact_dir.join("dataset-cache").display().to_string();
    common::run_execute_v2_request(
        &request,
        None,
        &[
            ("HF_TOKEN_PATH", &token_path),
            ("AIPERF_DATASET_CACHE_DIR", &cache_path),
        ],
        &[
            "HF_TOKEN",
            "HUGGING_FACE_HUB_TOKEN",
            "HUGGINGFACE_HUB_TOKEN",
            "HUGGINGFACE_TOKEN",
        ],
        120,
    )
}

#[tokio::test]
async fn aiperf_trace_distributed_preserves_eight_global_sessions() {
    let h = AIPerfHarness::new_with(aiperf_mock_server::config::MockServerConfig {
        ttft: 0.0,
        itl: 0.0,
        ttft_jitter_cv: 0.0,
        itl_jitter_cv: 0.0,
        no_tokenizer: true,
        request_capture_capacity: 128,
        ..Default::default()
    })
    .await;
    let (_directory, trace_path) = write_aiperf_trace_fixture();
    let mut baseline = None;
    for (groups, dispatch) in [(1, "independent"), (2, "independent"), (2, "centralized")] {
        let artifact_dir = h.artifact_path().join(format!("file-{groups}-{dispatch}"));
        let capture_start = h.mock.state.request_captures().len();
        let result = h.run_timeout_in_artifact_dir(
            &format!(
                "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file '{}' \
                 --graph-format aiperf_trace --num-conversations 8 --concurrency 8 \
                 --worker-groups {groups} --max-workers 4 --dispatch {dispatch} \
                 --random-seed 7 --tokenizer cl100k_base --no-server-metrics \
                 --no-gpu-telemetry --no-auto-plot --ui simple",
                h.mock.url,
                trace_path.display()
            ),
            120,
            &artifact_dir,
        );
        assert!(result.success(), "{groups}/{dispatch}: {}", result.output());
        assert_trace_requests_received(&h, &result, capture_start, 8, "Qwen3-0.6B");
        assert_eq!(result.artifacts.request_count(), 8.0);
        let traces = trace_instances(&result);
        assert_eq!(traces.len(), 8, "{groups}/{dispatch}: {traces:?}");
        let ordinals: Vec<_> = traces
            .iter()
            .map(|id| {
                id.rsplit_once("::instance-")
                    .unwrap()
                    .1
                    .parse::<u64>()
                    .unwrap()
            })
            .collect();
        assert_eq!(ordinals, (0..8).collect::<Vec<_>>());
        if let Some(expected) = &baseline {
            assert_eq!(&traces, expected, "{groups}/{dispatch}");
        } else {
            baseline = Some(traces);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn public_aiperf_trace_distributed_preserves_eight_global_sessions() {
    let h = AIPerfHarness::new_with(aiperf_mock_server::config::MockServerConfig {
        ttft: 0.0,
        itl: 0.0,
        ttft_jitter_cv: 0.0,
        itl_jitter_cv: 0.0,
        no_tokenizer: true,
        request_capture_capacity: 128,
        ..Default::default()
    })
    .await;
    let (directory, trace_path) = write_aiperf_trace_fixture();
    let body = bytes::Bytes::from(std::fs::read(trace_path).unwrap());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let source_url = format!("http://{}/sessions.jsonl", listener.local_addr().unwrap());
    let router = axum::Router::new().route(
        "/sessions.jsonl",
        axum::routing::get(move || {
            let body = body.clone();
            async move { body }
        }),
    );
    let server = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
    let mut baseline = None;
    // URL sources enter through strict RunRequestV2; the authoring source enum
    // still exposes HF, so this is not a new CLI source spelling.
    for (groups, dispatch) in [(1, "independent"), (2, "independent"), (2, "centralized")] {
        let artifact_dir = directory.path().join(format!("public-{groups}-{dispatch}"));
        let capture_start = h.mock.state.request_captures().len();
        let result =
            run_public_trace_request(&h.mock.url, &source_url, &artifact_dir, groups, dispatch);
        assert!(result.success(), "{groups}/{dispatch}: {}", result.output());
        let terminal = result
            .stdout
            .lines()
            .filter_map(|line| serde_json::from_str::<Value>(line).ok())
            .find(|event| event["event"] == "run_terminal")
            .unwrap();
        assert_eq!(terminal["success"], true, "{terminal}");
        assert_eq!(terminal["run_metadata"]["workload"], "graph", "{terminal}");
        assert_trace_requests_received(&h, &result, capture_start, 8, "Qwen3-0.6B");
        let traces = trace_instances(&result);
        assert_eq!(traces.len(), 8);
        let ordinals: Vec<_> = traces
            .iter()
            .map(|id| {
                id.rsplit_once("::instance-")
                    .unwrap()
                    .1
                    .parse::<u64>()
                    .unwrap()
            })
            .collect();
        assert_eq!(ordinals, (0..8).collect::<Vec<_>>());
        if let Some(expected) = &baseline {
            assert_eq!(&traces, expected, "{groups}/{dispatch}");
        } else {
            baseline = Some(traces);
        }
    }
    server.abort();
}

// An unbound warmup directive executes its finite corpus once. Its artifact
// describes configured capacities, not measured simultaneous warmup load.
#[tokio::test]
async fn aiperf_trace_centralized_unbound_directive_discloses_sliced_capacities() {
    let h = AIPerfHarness::new_with(aiperf_mock_server::config::MockServerConfig {
        ttft: 15.0,
        itl: 0.0,
        ttft_jitter_cv: 0.0,
        itl_jitter_cv: 0.0,
        no_tokenizer: true,
        request_capture_capacity: 128,
        ..Default::default()
    })
    .await;
    let (directory, trace_path) = write_aiperf_trace_fixture();
    let config = graph_artifact_config(&h.mock.url, true)
        .replace(FIXTURE, trace_path.to_str().unwrap())
        .replace("format: dag_jsonl", "format: aiperf_trace")
        .replace(
            "  phases:\n    type: concurrency\n    concurrency: 3\n    sessions: 6\n",
            "  phases:\n    - name: cache-prime\n      kind: warmup\n      type: concurrency\n      concurrency: 8\n      prefill_concurrency: 4\n      exclude_from_results: true\n    - name: profiling\n      type: concurrency\n      concurrency: 8\n      prefill_concurrency: 4\n      sessions: 8\n",
        );
    assert!(config.contains("name: cache-prime"));
    let path = directory.path().join("directive.yaml");
    std::fs::write(&path, config).unwrap();
    let capture_start = h.mock.state.request_captures().len();
    let result = h.run_env_in_artifact_dir(
        &format!(
            "--config '{}' --worker-groups 2 --max-workers 4 --dispatch centralized \
             --tokenizer cl100k_base --no-server-metrics --no-gpu-telemetry --no-auto-plot",
            path.display()
        ),
        &[("AIPERF_LOG", "info")],
        h.artifact_path(),
    );
    assert!(result.success(), "{}", result.output());
    let records = assert_trace_requests_received(&h, &result, capture_start, 16, "Qwen3-0.6B");
    assert_eq!(
        records
            .iter()
            .filter(|record| record["metadata"]["phase_kind"] == "warmup")
            .count(),
        8
    );
    assert_eq!(
        records
            .iter()
            .filter(|record| record["metadata"]["phase_kind"] == "profiling")
            .count(),
        8
    );
    let status = result
        .artifacts
        .read_json_file("**/graph_warmup_directive-phase-0.json");
    assert_eq!(status["work"], "autonomous_warmup_directive");
    assert_eq!(status["credits"], 0);
    assert_eq!(status["session_concurrency_target"], 8);
    assert_eq!(
        status["worker_group_session_caps"],
        serde_json::json!([4, 4])
    );
    assert_eq!(status["effective_configured_session_capacity"], 8);
    assert_eq!(status["node_prefill_target"], 4);
    assert_eq!(status["worker_group_node_caps"], serde_json::json!([2, 2]));
    assert_eq!(status["effective_configured_node_capacity"], 4);
    assert_eq!(status["floor_applied"], false);
    assert_eq!(status["exact_fleet_admission"], false);
    let output = result.output();
    assert!(
        output.contains("graph warmup directive finalized every surviving worker-group frontier"),
        "{output}"
    );
    assert!(
        output.contains("issued=8 settled=8"),
        "ordinary profiling remains TraceCredits: {output}"
    );
}

/// A forced-HTTP `--worker-groups N` graph run ships its single-file `dag_jsonl` trace
/// from controller to worker groups over the HTTP+zstd dataset plane, and each worker group
/// recompiles the trace and reproduces the
/// 1-worker-group trace set.
///
/// Drives the real cross-host mechanism same-host via the `AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE`
/// seam (true multi-host k8s cannot run in-sandbox): the controller binds its artifact
/// server on loopback, registers the single-file trace source, injects the authority into
/// each locally-launched worker group, and the worker groups `GET /dataset/{name}` it back over real TCP +
/// zstd. The test explicitly raises the artifact target to `debug`, and the controller logs
/// `served dataset source over TLS/authenticated transfer … content_encoding=zstd` for each
/// transfer.
#[tokio::test]
async fn test_graph_distributed_single_file_dataset_shipping() {
    // Flaky on macOS CI like the other artifact e2es; skip there.
    if cfg!(target_os = "macos") {
        return;
    }

    const EXPECTED_WORKER_GROUP_FETCHES: usize = 3;
    const EXPECTED_PROFILING_ROWS: usize = 18;

    let h_base = AIPerfHarness::new().await;
    let baseline = h_base.run_timeout(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
             --custom-dataset-type dag_jsonl --num-conversations 6 --concurrency 3 \
             --worker-groups 1 --random-seed 7 --ui simple",
            h_base.mock.url
        ),
        120,
    );
    assert!(
        baseline.success(),
        "1-worker-group graph baseline failed: {}",
        baseline.stderr
    );
    let baseline_observables = dataset_serve_observables(&baseline)
        .unwrap_or_else(|error| panic!("single-worker-group baseline log artifact: {error}"));
    assert!(
        baseline_observables.is_empty(),
        "single-worker-group baseline must not serve a dataset over HTTP: {baseline_observables:?}"
    );

    // Forced multi-process HTTP shipping: 3 worker group subprocesses GET the single-file
    // dag_jsonl trace from the controller's loopback server over zstd, then recompile it.
    let h_worker_group = AIPerfHarness::new().await;
    let distributed = h_worker_group.run_env(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
             --custom-dataset-type dag_jsonl --num-conversations 6 --concurrency 3 \
             --worker-groups 3 --random-seed 7 --ui simple",
            h_worker_group.mock.url
        ),
        &[
            // `aiperf=info` is required: the serve event fires in the `--execute` child and the
            // parent re-emits forwarded child lines under target `aiperf` into `logs/aiperf.log`;
            // the artifact target is explicitly raised to `debug` for this observable.
            (
                "AIPERF_LOG",
                "warn,aiperf=info,aiperf_distributed_artifact=debug",
            ),
            ("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1"),
        ],
    );
    assert!(
        distributed.success(),
        "forced-HTTP 3-worker-group graph dataset-ship run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        distributed.exit_code,
        distributed.stdout,
        distributed.stderr
    );

    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "graph --worker-groups 3 must go through the controller (distributed-heartbeat.json sidecar)"
    );

    let observables = dataset_serve_observables(&distributed)
        .unwrap_or_else(|error| panic!("forced-HTTP distributed log artifact: {error}"));
    assert_eq!(
        observables.len(),
        EXPECTED_WORKER_GROUP_FETCHES,
        "the completed three-worker-group run must record exactly one source fetch per worker \
         group for its one-file, no-retry fixture. Log tail:\n{}",
        aiperf_log(&distributed)
            .unwrap_or_else(|error| panic!("forced-HTTP distributed log artifact: {error}"))
            .lines()
            .rev()
            .take(40)
            .collect::<Vec<_>>()
            .join("\n")
    );
    for line in &observables {
        assert!(
            line.contains("content_encoding=\"zstd\"") || line.contains("content_encoding=zstd"),
            "graph dataset-serve observable is not zstd-encoded: {line}"
        );
    }
    eprintln!(
        "HTTP+zstd GRAPH dataset shipping observed: {} serve(s):\n{}",
        observables.len(),
        observables.join("\n")
    );

    assert_eq!(
        distributed.artifacts.request_count() as u64,
        baseline.artifacts.request_count() as u64,
        "HTTP-shipped 3-worker-group graph run must dispatch the same total record count as 1-worker-group"
    );
    let worker_group_isl = &distributed.artifacts.json()["input_sequence_length"];
    let base_isl = &baseline.artifacts.json()["input_sequence_length"];
    assert!(
        !base_isl.is_null(),
        "baseline must report input_sequence_length"
    );
    assert_eq!(
        worker_group_isl, base_isl,
        "HTTP-shipped 3-worker-group graph run must reproduce the 1-worker-group input-token distribution: \
         1-worker-group={base_isl} 3-worker-group={worker_group_isl}"
    );

    let baseline_records = graph_record_projection_multiset(
        &baseline,
        EXPECTED_PROFILING_ROWS,
        "single-worker-group baseline",
    );
    let distributed_records = graph_record_projection_multiset(
        &distributed,
        EXPECTED_PROFILING_ROWS,
        "HTTP-shipped distributed run",
    );
    eprintln!(
        "direct graph raw projection:\n{}\ndistributed graph raw projection:\n{}",
        baseline_records.join("\n"),
        distributed_records.join("\n")
    );
    assert_eq!(
        baseline_records, distributed_records,
        "HTTP-shipped graph source must recompile into the baseline deterministic raw record projection"
    );
}

/// A METRICS-ONLY (`--export-level summary`, no per-record artifacts) `--worker-groups N` graph
/// run uses exact folding: each worker group folds every record into its own
/// exact accumulator, DROPS it, and ships the folded EXACT STORE (`StorePartition`)
/// instead of the full record `Vec`; the controller merges the worker groups' stores into
/// one report matching a 1-worker-group metrics-only graph run within tolerance.
///
/// Controller receipt events must identify one accepted StorePartition per
/// worker group, proving runtime store shipping independently of final heartbeat
/// timings, which must reproduce the committed report.
#[tokio::test]
async fn test_graph_distributed_metrics_only_exact_fold_ships_store() {
    let h = AIPerfHarness::new().await;
    let r = h.run_env_timeout_in_artifact_dir(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
             --custom-dataset-type dag_jsonl --num-conversations 6 --concurrency 3 \
             --worker-groups 3 --random-seed 7 --export-level summary --ui simple",
            h.mock.url
        ),
        STORE_PARTITION_LOG_ENV,
        120,
        h.artifact_path(),
    );
    assert!(
        r.success(),
        "metrics-only graph distributed run failed: {}",
        r.stderr
    );

    let heartbeat = r.artifacts.read_json_file("**/distributed-heartbeat.json");
    assert!(
        !heartbeat.is_null(),
        "metrics-only graph --worker-groups 3 must go through the controller (distributed-heartbeat.json)"
    );
    assert_three_worker_group_stores_accepted(&r);

    // Final counters and report timings are independent of the shipping variant.
    let issued = heartbeat["counters"]["issued"].as_u64().unwrap_or(0);
    assert_eq!(
        issued, 18,
        "six three-node benchmark sessions; got {heartbeat}"
    );
    assert_eq!(heartbeat["counters"]["completed"], 18);
    assert_eq!(heartbeat["counters"]["errored"], 0);
    assert_heartbeat_report_metrics(&r, &heartbeat);

    let json = r.artifacts.json();
    assert!(!json.is_null(), "metrics-only merged report must exist");
    assert!(
        r.artifacts.request_count() > 0.0,
        "merged metrics-only report must carry records folded from the worker groups"
    );

    let h1 = AIPerfHarness::new().await;
    let baseline = h1.run_timeout(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
             --custom-dataset-type dag_jsonl --num-conversations 6 --concurrency 3 \
             --worker-groups 1 --random-seed 7 --export-level summary --ui simple",
            h1.mock.url
        ),
        120,
    );
    assert!(
        baseline.success(),
        "1-worker-group metrics-only graph run failed: {}",
        baseline.stderr
    );
    assert!(
        baseline
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_none(),
        "a 1-worker-group metrics-only run must take the single-process path (no controller sidecar)"
    );
    assert_eq!(
        r.artifacts.request_count() as u64,
        baseline.artifacts.request_count() as u64,
        "3-worker-group metrics-only graph run must fold the same total record count as 1-worker-group"
    );
    let base_json = baseline.artifacts.json();
    // Graph responses have no response-tokenizer or explicit server-count source
    // in this invocation, so OSL is intentionally absent. Compare the metrics
    // the run actually authors rather than reviving frame-count estimation.
    for metric in ["input_sequence_length", "request_count"] {
        let base = &base_json[metric];
        let worker_group = &json[metric];
        assert!(!base.is_null(), "baseline missing metric {metric}");
        for stat in ["min", "max", "avg", "p50", "p99"] {
            if let (Some(b), Some(c)) = (base[stat].as_f64(), worker_group[stat].as_f64()) {
                assert!(
                    (b - c).abs() <= 1e-9 * b.abs().max(1.0),
                    "metrics-only graph distributed {metric}.{stat} diverged: 1-worker-group={b} 3-worker-group={c}"
                );
            }
        }
    }
}

/// SKETCH graph distributed (bounded memory): `--worker-groups 3 --sketch-metrics` over a graph
/// dataset folds each record into the per-`(phase, tag)` t-digest and DROPS it, then a
/// worker group ships its folded SKETCH STORE (a `WorkerGroupMessage::StorePartition`), which the
/// controller merges (`merge_store_partitions` → t-digest merge) into one report — the
/// SAME store path exact-fold uses, so it works through the shared graph fold gate
/// (`graph_fold = graph_exact_fold || sketch`). Counts/sums/min/max stay EXACT; only
/// percentiles are approximate.
///
/// Controller receipt events identify the actual accepted StorePartition for
/// every worker group; final heartbeat timings separately match the committed report.
#[tokio::test]
async fn test_graph_distributed_sketch_ships_store() {
    let h = AIPerfHarness::new().await;
    let r = h.run_env_timeout_in_artifact_dir(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
             --custom-dataset-type dag_jsonl --num-conversations 6 --concurrency 3 \
             --worker-groups 3 --random-seed 7 --sketch-metrics --export-level summary --ui simple",
            h.mock.url
        ),
        STORE_PARTITION_LOG_ENV,
        120,
        h.artifact_path(),
    );
    assert!(
        r.success(),
        "sketch graph distributed run failed: {}",
        r.stderr
    );

    let heartbeat = r.artifacts.read_json_file("**/distributed-heartbeat.json");
    assert!(
        !heartbeat.is_null(),
        "sketch graph --worker-groups 3 must go through the controller (distributed-heartbeat.json)"
    );

    assert_three_worker_group_stores_accepted(&r);
    // Final counters and report timings are independent of the shipping variant.
    let issued = heartbeat["counters"]["issued"].as_u64().unwrap_or(0);
    assert_eq!(
        issued, 18,
        "six three-node benchmark sessions; got {heartbeat}"
    );
    assert_eq!(heartbeat["counters"]["completed"], 18);
    assert_eq!(heartbeat["counters"]["errored"], 0);
    assert_heartbeat_report_metrics(&r, &heartbeat);

    let json = r.artifacts.json();
    assert!(!json.is_null(), "sketch merged report must exist");
    assert!(
        r.artifacts.request_count() > 0.0,
        "merged sketch report must carry the worker groups' folded record total"
    );

    let h1 = AIPerfHarness::new().await;
    let baseline = h1.run_timeout(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
             --custom-dataset-type dag_jsonl --num-conversations 6 --concurrency 3 \
             --worker-groups 1 --random-seed 7 --sketch-metrics --export-level summary --ui simple",
            h1.mock.url
        ),
        120,
    );
    assert!(
        baseline.success(),
        "1-worker-group sketch graph run failed: {}",
        baseline.stderr
    );
    assert_eq!(
        r.artifacts.request_count() as u64,
        baseline.artifacts.request_count() as u64,
        "3-worker-group sketch graph run must fold the same total record count as 1-worker-group"
    );
    let base_json = baseline.artifacts.json();
    // OSL is absent without a response tokenizer or --use-server-token-count.
    for metric in ["input_sequence_length"] {
        let base = &base_json[metric];
        let worker_group = &json[metric];
        assert!(!base.is_null(), "sketch baseline missing metric {metric}");
        for stat in ["min", "max", "avg"] {
            if let (Some(b), Some(c)) = (base[stat].as_f64(), worker_group[stat].as_f64()) {
                assert!(
                    (b - c).abs() <= 1e-9 * b.abs().max(1.0),
                    "sketch graph distributed {metric}.{stat} diverged: 1-worker-group={b} 3-worker-group={c}"
                );
            }
        }
    }
}

/// The sorted multiset of each PROFILING graph record's dataset-deterministic
/// `(input_sequence_length, output_sequence_length)` projection, read from
/// `profile_export.jsonl`. Wall-clock timing differs run to run, but this projection
/// depends only on the seeded trace + deterministic mock, so it is a stable per-record
/// key for a row-SET comparison across topologies (completion order accepted).
fn graph_record_isl_osl_multiset(r: &RunResult) -> Vec<(i64, i64)> {
    let metric = |record: &serde_json::Value, tag: &str| -> i64 {
        record["metrics"][tag]["value"].as_f64().unwrap_or(f64::NAN) as i64
    };
    let mut rows: Vec<(i64, i64)> = r
        .artifacts
        .jsonl()
        .iter()
        .filter(|record| record["metadata"]["benchmark_phase"] == "profiling")
        .map(|record| {
            (
                metric(record, "input_sequence_length"),
                metric(record, "output_sequence_length"),
            )
        })
        .collect();
    rows.sort_unstable();
    rows
}

/// The sorted multiset of each profiling graph record's deterministic raw
/// `profile_export.jsonl` projection. It retains graph identity, phase, cancellation,
/// error, and token fields while excluding wall-clock timing, so equal projections
/// prove artifact compatibility across topologies despite completion-order differences.
fn graph_record_projection_multiset(r: &RunResult, expected_rows: usize, arm: &str) -> Vec<String> {
    let profiling_records: Vec<Value> = r
        .artifacts
        .jsonl()
        .into_iter()
        .filter(|record| record["metadata"]["benchmark_phase"] == "profiling")
        .collect();
    assert_eq!(
        profiling_records.len(),
        expected_rows,
        "{arm} must emit exactly {expected_rows} profiling rows"
    );

    let mut rows: Vec<String> = profiling_records
        .into_iter()
        .map(|record| {
            let metadata = record
                .get("metadata")
                .and_then(Value::as_object)
                .unwrap_or_else(|| panic!("{arm} raw record metadata is not an object: {record}"));
            let metrics = record
                .get("metrics")
                .and_then(Value::as_object)
                .unwrap_or_else(|| panic!("{arm} raw record metrics is not an object: {record}"));

            assert!(
                metadata
                    .get("conversation_id")
                    .and_then(Value::as_str)
                    .is_some_and(|value| !value.is_empty()),
                "{arm} raw record has no string conversation_id: {record}"
            );
            assert!(
                metadata.get("turn_index").and_then(Value::as_u64).is_some(),
                "{arm} raw record has no unsigned turn_index: {record}"
            );
            assert_eq!(
                metadata.get("benchmark_phase").and_then(Value::as_str),
                Some("profiling"),
                "{arm} raw record has the wrong benchmark phase: {record}"
            );
            assert!(
                metadata
                    .get("x_correlation_id")
                    .and_then(Value::as_str)
                    .is_some_and(|value| !value.is_empty()),
                "{arm} raw record has no string x_correlation_id: {record}"
            );
            assert_eq!(
                metadata.get("was_cancelled").and_then(Value::as_bool),
                Some(false),
                "{arm} raw record was cancelled or has no boolean cancellation field: {record}"
            );
            assert!(
                matches!(record.get("error"), None | Some(Value::Null)),
                "{arm} raw record has an error: {record}"
            );

            for tag in [
                "input_sequence_length",
                "output_sequence_length",
                "osl_mismatch_diff_pct",
            ] {
                let metric = metrics
                    .get(tag)
                    .and_then(Value::as_object)
                    .unwrap_or_else(|| panic!("{arm} metric {tag} is not an object: {record}"));
                assert!(
                    metric
                        .get("value")
                        .and_then(Value::as_f64)
                        .is_some_and(f64::is_finite),
                    "{arm} metric {tag}.value is not a finite number: {record}"
                );
                assert!(
                    metric.get("unit").and_then(Value::as_str).is_some(),
                    "{arm} metric {tag}.unit is not a string: {record}"
                );
            }
            if let Some(metric) = metrics.get("reasoning_token_count") {
                let metric = metric.as_object().unwrap_or_else(|| {
                    panic!("{arm} metric reasoning_token_count is not an object: {record}")
                });
                assert!(
                    metric
                        .get("value")
                        .and_then(Value::as_f64)
                        .is_some_and(f64::is_finite),
                    "{arm} metric reasoning_token_count.value is not a finite number: {record}"
                );
                assert!(
                    metric.get("unit").and_then(Value::as_str).is_some(),
                    "{arm} metric reasoning_token_count.unit is not a string: {record}"
                );
            }

            serde_json::json!({
                "conversation_id": metadata["conversation_id"],
                "turn_index": metadata["turn_index"],
                "benchmark_phase": metadata["benchmark_phase"],
                "x_correlation_id": metadata["x_correlation_id"],
                "was_cancelled": metadata["was_cancelled"],
                "input_sequence_length": metrics["input_sequence_length"],
                "output_sequence_length": metrics["output_sequence_length"],
                "reasoning_token_count_present": metrics.contains_key("reasoning_token_count"),
                "reasoning_token_count": metrics.get("reasoning_token_count"),
                "osl_mismatch_diff_pct": metrics["osl_mismatch_diff_pct"],
                "error": record["error"],
            })
            .to_string()
        })
        .collect();
    rows.sort_unstable();
    rows
}

/// A `--worker-groups N` graph run with per-record artifacts (`--export-level raw`)
/// takes the exact-fold STREAMING LANE path — each worker group folds each record into its exact
/// accumulator and DROPS it while STREAMING that record's artifact rows to its worker group dir
/// (records/raw via `RecordArtifactLane`), then ships the folded EXACT STORE
/// (`StorePartition`: empty heartbeat sketches, exact counters) instead of the full
/// record `Vec`. The controller concatenates the per-worker-group artifact files into the run
/// dir and merges the store partitions.
///
/// Exact-fold execution still publishes report-equivalent final heartbeat
/// timings and emits the per-record `profile_export.jsonl`/`_raw.jsonl` artifacts.
/// Its merged per-record row set equals a 1-worker-group run's for the same seed,
/// and the summary matches within tolerance. Controller receipt events assert
/// actual runtime store shipping independently of the report-equivalent timings.
#[tokio::test]
async fn test_graph_distributed_exact_fold_streams_per_record_artifacts() {
    let h3 = AIPerfHarness::new().await;
    let distributed = h3.run_env_timeout_in_artifact_dir(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
             --custom-dataset-type dag_jsonl --num-conversations 6 --concurrency 3 \
             --worker-groups 3 --random-seed 7 --export-level raw --ui simple",
            h3.mock.url
        ),
        STORE_PARTITION_LOG_ENV,
        120,
        h3.artifact_path(),
    );
    assert!(
        distributed.success(),
        "graph distributed artifact run failed: {}",
        distributed.stderr
    );

    let heartbeat = distributed
        .artifacts
        .read_json_file("**/distributed-heartbeat.json");
    assert!(
        !heartbeat.is_null(),
        "graph --worker-groups 3 with artifacts must go through the controller (distributed-heartbeat.json)"
    );

    assert_three_worker_group_stores_accepted(&distributed);
    // Final counters and report timings are independent of the shipping variant.
    let issued = heartbeat["counters"]["issued"].as_u64().unwrap_or(0);
    assert_eq!(
        issued, 18,
        "six three-node benchmark sessions; got {heartbeat}"
    );
    assert_eq!(heartbeat["counters"]["completed"], 18);
    assert_eq!(heartbeat["counters"]["errored"], 0);
    assert_heartbeat_report_metrics(&distributed, &heartbeat);

    // The controller concatenates the worker groups' streaming-lane output.
    assert!(
        distributed
            .artifacts
            .find_file("**/profile_export.jsonl")
            .is_some(),
        "graph --worker-groups 3 must emit the merged profile_export.jsonl"
    );
    assert!(
        distributed
            .artifacts
            .find_file("**/profile_export_raw.jsonl")
            .is_some(),
        "graph --worker-groups 3 must emit the merged profile_export_raw.jsonl"
    );

    let h1 = AIPerfHarness::new().await;
    let baseline = h1.run_timeout(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
             --custom-dataset-type dag_jsonl --num-conversations 6 --concurrency 3 \
             --worker-groups 1 --random-seed 7 --export-level raw --ui simple",
            h1.mock.url
        ),
        120,
    );
    assert!(
        baseline.success(),
        "1-worker-group graph artifact run failed: {}",
        baseline.stderr
    );
    assert!(
        baseline
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_none(),
        "a 1-worker-group graph run must take the single-process path (no controller sidecar)"
    );

    let base_records = graph_record_isl_osl_multiset(&baseline);
    let worker_group_records = graph_record_isl_osl_multiset(&distributed);
    assert!(
        !base_records.is_empty(),
        "1-worker-group graph baseline must emit per-record rows"
    );
    assert_eq!(
        base_records, worker_group_records,
        "3-worker-group merged graph per-record row SET must equal the 1-worker-group run's for the same seed"
    );
    assert_eq!(
        baseline.artifacts.raw_records().len(),
        distributed.artifacts.raw_records().len(),
        "1-worker-group and 3-worker-group graph runs must emit the same number of raw per-record rows"
    );

    let base_json = baseline.artifacts.json();
    let worker_group_json = distributed.artifacts.json();
    assert_eq!(
        distributed.artifacts.request_count() as u64,
        baseline.artifacts.request_count() as u64,
        "3-worker-group graph run must dispatch the same total record count as 1-worker-group"
    );
    // OSL is absent without a response tokenizer or --use-server-token-count.
    for metric in ["input_sequence_length", "request_count"] {
        let base = &base_json[metric];
        let worker_group = &worker_group_json[metric];
        assert!(!base.is_null(), "baseline missing metric {metric}");
        for stat in ["min", "max", "avg", "p50", "p99"] {
            if let (Some(b), Some(c)) = (base[stat].as_f64(), worker_group[stat].as_f64()) {
                assert!(
                    (b - c).abs() <= 1e-9 * b.abs().max(1.0),
                    "graph distributed artifact {metric}.{stat} diverged: 1-worker-group={b} 3-worker-group={c}"
                );
            }
        }
    }
}

/// Base conversation id with the topology-dependent instance ordinal stripped.
///
/// Graph distributed partitions the trace instances across worker groups and each worker group
/// renumbers its slice DENSELY (see `distributed/shard.rs` — "renumbers densely"), so a
/// record's `session_num` and its `conversation_id` instance suffix (`r1::instance-4`)
/// depend on how many worker groups ran and which worker group owned the instance. The BASE session
/// (`r1`) plus the seeded token metrics are topology-independent, so the row-SET
/// comparison keys on the base id, exactly as [`graph_record_isl_osl_multiset`] keys on
/// `(ISL, OSL)` alone. Everything before the first `::instance-` marker is the base id.
fn strip_instance(conversation_id: &str) -> &str {
    match conversation_id.find("::instance-") {
        Some(pos) => &conversation_id[..pos],
        None => conversation_id,
    }
}

/// A single-turn `dag_jsonl` graph config with all per-record formats enabled
/// (`records: [jsonl, csv, parquet]`, `export_outputs_json`) and explicit raw capture,
/// pointed at `url`
/// and seeded so a 1-worker-group and a `--worker-groups N` run over the same trace produce the same
/// topology-independent record content. `--worker-groups` is supplied on the CLI (a runtime
/// axis), so this config is identical across the two arms.
///
/// CLI `--export-level` does not select CSV or Parquet, so the artifact formats
/// are configured through the YAML `records` list.
fn graph_artifact_config(url: &str, raw: bool) -> String {
    format!(
        "schemaVersion: \"2.0\"\n\
         \n\
         benchmark:\n\
        \x20 model: Qwen3-0.6B\n\
        \x20 endpoint:\n\
        \x20   url: {url}/v1/chat/completions\n\
        \x20   type: chat\n\
        \x20   streaming: true\n\
        \x20 dataset:\n\
        \x20   type: file\n\
        \x20   path: {FIXTURE}\n\
        \x20   format: dag_jsonl\n\
        \x20   randomSeed: 7\n\
        \x20 phases:\n\
        \x20   type: concurrency\n\
        \x20   concurrency: 3\n\
        \x20   sessions: 6\n\
        \x20 artifacts:\n\
        \x20   records:\n\
        \x20     - jsonl\n\
        \x20     - csv\n\
        \x20     - parquet\n\
        \x20   raw: {raw}\n\
        \x20   export_outputs_json: true\n",
    )
}

fn write_full_pass_graph_dataset(path: &std::path::Path) {
    let mut rows = Vec::new();
    for root in 1..=4 {
        rows.push(
            serde_json::json!({
                "session_id": format!("r{root}"),
                "turns": [{
                    "model": "test-chat-model",
                    "messages": [{"role": "user", "content": format!("r{root} root")}],
                    "max_tokens": 10,
                    "forks": [format!("c{root}a"), format!("c{root}b")],
                }],
            })
            .to_string(),
        );
        for child in ["a", "b"] {
            rows.push(
                serde_json::json!({
                    "session_id": format!("c{root}{child}"),
                    "turns": [{
                        "model": "test-chat-model",
                        "messages": [{"role": "user", "content": format!("c{root}{child}")}],
                        "max_tokens": 10,
                    }],
                })
                .to_string(),
            );
        }
    }
    std::fs::write(path, rows.join("\n") + "\n").expect("write full-pass graph dataset");
}

fn graph_record_has_prompt(record: &Value, prompt: &str) -> bool {
    record["payload"]["messages"]
        .as_array()
        .and_then(|messages| messages.last())
        .is_some_and(|message| message["content"].as_str() == Some(prompt))
}

/// A dataset-sized graph pass continues after warmup and replays every root
/// and DAG descendant once in both autonomous local and partitioned execution.
#[tokio::test]
async fn graph_full_pass_after_warmup_covers_roots_once_in_local_and_distributed_runs() {
    for sampling in ["sequential", "shuffle"] {
        for (worker_groups, dispatch) in [
            (1, "independent"),
            (3, "independent"),
            (3, "centralized"),
            (2, "centralized"),
        ] {
            let h = AIPerfHarness::new().await;
            let directory = tempfile::tempdir().unwrap();
            let dataset = directory.path().join("graph-full-pass.dag.jsonl");
            write_full_pass_graph_dataset(&dataset);
            let config = graph_artifact_config(&h.mock.url, true)
                .replace(
                    "type: concurrency\n    concurrency: 3\n    sessions: 6",
                    &format!("- name: warmup\n      kind: warmup\n      exclude_from_results: true\n      type: concurrency\n      concurrency: {worker_groups}\n      sessions: 1\n    - name: profiling\n      type: concurrency\n      concurrency: {worker_groups}\n      sessions: \"all\""),
                )
                .replace(
                    "format: dag_jsonl\n",
                    &format!("format: dag_jsonl\n    sampling: {sampling}\n"),
                )
                .replace(
                    &format!("path: {FIXTURE}"),
                    &format!("path: {}", dataset.display()),
                );
            let path = directory.path().join("graph-full-pass.yaml");
            std::fs::write(&path, config).unwrap();
            let result = h.run_timeout(
                &format!(
                    "--config {} --worker-groups {worker_groups} --workers-max 3 --dispatch {dispatch} --random-seed 7 --ui simple",
                    path.display()
                ),
                120,
            );
            assert!(
                result.success(),
                "{sampling} groups={worker_groups} failed: {}",
                result.output()
            );
            if worker_groups > 1 {
                assert!(
                    result
                        .artifacts
                        .find_file("**/distributed-heartbeat.json")
                        .is_some(),
                    "{sampling} must execute through the distributed controller"
                );
                assert_eq!(
                    result.artifacts.json()["input_config"]["runtime"]["dispatch"],
                    dispatch,
                    "the emitted run must preserve the requested dispatch mode"
                );
                let output = result.output();
                match dispatch {
                    "centralized" => assert!(
                        output.contains(
                            "controller-owned routing: this controller issues every credit",
                        ) && output.contains(
                            "graph phase executing controller-issued credits instead of its own trace partition",
                        ),
                        "centralized graph run lacks controller routing evidence: {output}"
                    ),
                    "independent" => assert!(
                        output.contains(
                            "graph phase executing worker-local autonomous trace partition",
                        ),
                        "independent graph run lacks worker-local partition evidence: {output}"
                    ),
                    _ => unreachable!(),
                }
            }
            let profiling = result
                .artifacts
                .raw_records()
                .into_iter()
                .filter(|record| record["metadata"]["benchmark_phase"] == "profiling")
                .collect::<Vec<_>>();
            assert_eq!(
                profiling.len(),
                12,
                "{sampling} groups={worker_groups} must export all four three-node roots: {profiling:#?}"
            );
            for root in 1..=4 {
                for prompt in [
                    format!("r{root} root"),
                    format!("c{root}a"),
                    format!("c{root}b"),
                ] {
                    assert_eq!(
                        profiling
                            .iter()
                            .filter(|record| graph_record_has_prompt(record, &prompt))
                            .count(),
                        1,
                        "{sampling} groups={worker_groups} lost or repeated {prompt}: {profiling:#?}"
                    );
                }
            }
            if sampling == "sequential" && worker_groups == 1 {
                assert!(
                    graph_record_has_prompt(&profiling[0], "r2 root"),
                    "sequential full pass must continue at the post-warmup cursor: {profiling:#?}"
                );
            }
        }
    }
}

/// Controller-owned full passes continue the warmup cursor instead of starting
/// a fresh epoch, in both sequential and shuffle sampling.
#[tokio::test]
async fn graph_centralized_full_pass_after_ordinary_warmup_covers_roots_once() {
    for (sampling, warmup_sessions) in [("sequential", 3), ("shuffle", 3), ("sequential", 5)] {
        let h = AIPerfHarness::new().await;
        let directory = tempfile::tempdir().unwrap();
        let dataset = directory.path().join("graph-full-pass.dag.jsonl");
        write_full_pass_graph_dataset(&dataset);
        let config = graph_artifact_config(&h.mock.url, true)
            .replace(
                "type: concurrency\n    concurrency: 3\n    sessions: 6",
                &format!("- name: warmup\n      kind: warmup\n      exclude_from_results: true\n      type: concurrency\n      concurrency: 1\n      sessions: {warmup_sessions}\n    - name: profiling\n      type: concurrency\n      concurrency: 2\n      sessions: \"all\""),
            )
            .replace(
                "format: dag_jsonl\n",
                &format!("format: dag_jsonl\n    sampling: {sampling}\n"),
            )
            .replace(&format!("path: {FIXTURE}"), &format!("path: {}", dataset.display()));
        let path = directory.path().join("graph-central-full-pass.yaml");
        std::fs::write(&path, config).unwrap();
        let result = h.run_timeout(
            &format!(
                "--config {} --worker-groups 2 --workers-max 4 --dispatch centralized --random-seed 7 --ui simple",
                path.display()
            ),
            120,
        );
        assert!(
            result.success(),
            "{sampling} centralized full pass failed: {}",
            result.output()
        );
        let output = result.output();
        assert!(
            output.contains("controller-owned routing: this controller issues every credit")
                && output.contains(
                    "graph phase executing controller-issued credits instead of its own trace partition",
                ),
            "the run must prove controller-owned execution, not only requested dispatch: {output}"
        );
        let profiling = result
            .artifacts
            .raw_records()
            .into_iter()
            .filter(|record| record["metadata"]["benchmark_phase"] == "profiling")
            .collect::<Vec<_>>();
        assert_eq!(
            profiling.len(),
            12,
            "{sampling} must execute every graph node once"
        );
        for root in 1..=4 {
            for prompt in [
                format!("r{root} root"),
                format!("c{root}a"),
                format!("c{root}b"),
            ] {
                assert_eq!(
                    profiling
                        .iter()
                        .filter(|record| graph_record_has_prompt(record, &prompt))
                        .count(),
                    1,
                    "{sampling} lost or repeated {prompt}"
                );
            }
        }
    }
}

#[tokio::test]
async fn local_graph_agentx_full_pass_projects_resolved_session_count() {
    let h = AIPerfHarness::new().await;
    let directory = tempfile::tempdir().unwrap();
    let dataset = directory.path().join("graph-full-pass.dag.jsonl");
    write_full_pass_graph_dataset(&dataset);
    let config = graph_artifact_config(&h.mock.url, true)
        .replace(
            "type: concurrency\n    concurrency: 3\n    sessions: 6",
            "- name: warmup\n      kind: warmup\n      exclude_from_results: true\n      type: concurrency\n      concurrency: 1\n      sessions: 1\n    - name: profiling\n      type: concurrency\n      concurrency: 1\n      sessions: \"all\"",
        )
        .replace("format: dag_jsonl\n", "format: dag_jsonl\n    sampling: sequential\n")
        .replace(&format!("path: {FIXTURE}"), &format!("path: {}", dataset.display()));
    let path = directory.path().join("local-graph-agentx-full-pass.yaml");
    std::fs::write(&path, config).unwrap();
    let result = h.run_timeout(
        &format!(
            "--config {} --worker-groups 1 --workers-max 1 --profile-artifact-contract agentx-1.0.12 --ui simple",
            path.display()
        ),
        120,
    );
    assert!(
        result.success(),
        "local graph AgentX failed: {}",
        result.output()
    );
    let selected = result.artifacts.json();
    assert_eq!(selected["schema_version"], "1.4");
    let phase = selected["input_config"]["phases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|phase| phase["name"] == "profiling")
        .unwrap();
    assert_eq!(phase["sessions"], 4);
    assert_eq!(
        selected["metadata"]["aiperf_native"]["input_config_residual"]["/phases/1/sessions"],
        "all"
    );
    if let Some(path) = std::env::var_os("AIPERF_TEST_SELECTED_FULL_PASS_OUT") {
        std::fs::write(path, serde_json::to_vec_pretty(&selected).unwrap()).unwrap();
    }
}

/// Full-pass phases retain their own replay maps across seeds and consecutive
/// full-pass phases, rather than sharing a later phase's epoch prematurely.
#[tokio::test]
async fn graph_consecutive_full_passes_realign_after_each_other_across_seeds() {
    for seed in [0, 1, 7, 42] {
        let h = AIPerfHarness::new().await;
        let directory = tempfile::tempdir().unwrap();
        let dataset = directory.path().join("graph-full-pass.dag.jsonl");
        write_full_pass_graph_dataset(&dataset);
        let config = graph_artifact_config(&h.mock.url, true)
            .replace(
                "type: concurrency\n    concurrency: 3\n    sessions: 6",
                "- name: warmup\n      kind: warmup\n      exclude_from_results: true\n      type: concurrency\n      concurrency: 1\n      sessions: 1\n    - name: first\n      kind: profiling\n      type: concurrency\n      concurrency: 2\n      sessions: \"all\"\n    - name: second\n      kind: profiling\n      type: concurrency\n      concurrency: 2\n      sessions: \"all\"",
            )
            .replace("format: dag_jsonl\n", "format: dag_jsonl\n    sampling: shuffle\n")
            .replace("randomSeed: 7", &format!("randomSeed: {seed}"))
            .replace(&format!("path: {FIXTURE}"), &format!("path: {}", dataset.display()));
        let path = directory.path().join("graph-consecutive-full-pass.yaml");
        std::fs::write(&path, config).unwrap();
        let result = h.run_timeout(
            &format!(
                "--config {} --worker-groups 2 --workers-max 4 --dispatch centralized --random-seed {seed} --ui simple",
                path.display()
            ),
            120,
        );
        assert!(
            result.success(),
            "seed {seed} consecutive full pass failed: {}",
            result.output()
        );
        for phase in ["first", "second"] {
            let records = result
                .artifacts
                .raw_records()
                .into_iter()
                .filter(|record| record["metadata"]["phase_name"] == phase)
                .collect::<Vec<_>>();
            assert_eq!(
                records.len(),
                12,
                "seed {seed} phase {phase} must cover all nodes"
            );
            for root in 1..=4 {
                for prompt in [
                    format!("r{root} root"),
                    format!("c{root}a"),
                    format!("c{root}b"),
                ] {
                    assert_eq!(
                        records
                            .iter()
                            .filter(|record| graph_record_has_prompt(record, &prompt))
                            .count(),
                        1,
                        "seed {seed} phase {phase} lost or repeated {prompt}"
                    );
                }
            }
        }
    }
}

/// Autonomous partitioned full passes fail closed after pressure/lane-prime
/// warmup rather than dropping a root primed by another worker group.
#[tokio::test]
async fn graph_autonomous_multi_group_pressure_full_pass_is_refused() {
    for directive in [
        "      agentic_cache_warmup_duration: 1\n",
        "      warmup_requests_per_lane: 1\n",
    ] {
        let h = AIPerfHarness::new().await;
        let directory = tempfile::tempdir().unwrap();
        let dataset = directory.path().join("graph-full-pass.dag.jsonl");
        write_full_pass_graph_dataset(&dataset);
        let phases = format!(
            "- name: cache-prime\n      kind: warmup\n      exclude_from_results: true\n      type: concurrency\n      concurrency: 2\n{directive}    - name: profiling\n      type: concurrency\n      concurrency: 2\n      sessions: \"all\""
        );
        let config = graph_artifact_config(&h.mock.url, true)
            .replace(
                "type: concurrency\n    concurrency: 3\n    sessions: 6",
                &phases,
            )
            .replace(
                &format!("path: {FIXTURE}"),
                &format!("path: {}", dataset.display()),
            );
        let path = directory.path().join("graph-pressure-full-pass.yaml");
        std::fs::write(&path, config).unwrap();
        let result = h.run_timeout(
            &format!(
                "--config {} --worker-groups 3 --workers-max 3 --dispatch independent --replay-engine graph --random-seed 7 --ui simple",
                path.display()
            ),
            120,
        );
        assert!(!result.success(), "pressure full pass unexpectedly ran");
        let output = result.output();
        assert!(
            output.contains("autonomous multi-group graph sessions: all")
                && output.contains("ordinary bounded warmup")
                && output.contains("single worker group"),
            "refusal must name only supported warmup/topology remedies: {output}"
        );
    }
}

/// Real native reports preserve admitted shape and prepared width even when
/// only one of the two root templates runs per phase. RETAIN and exact-fold
/// exercise both authenticated terminal arms, not a report JSON patch.
#[tokio::test]
async fn graph_prepared_width_and_static_facts_survive_retain_and_fold() {
    for folded in [false, true] {
        let h = AIPerfHarness::new_with(aiperf_mock_server::config::MockServerConfig {
            ttft: 5.0,
            itl: 0.0,
            ttft_jitter_cv: 0.0,
            itl_jitter_cv: 0.0,
            no_tokenizer: true,
            ..Default::default()
        })
        .await;
        // Concurrency admits all four workers before placement even though the
        // one-session budget leaves prepared lanes unused.
        let config = graph_artifact_config(&h.mock.url, true).replace(
            "type: concurrency\n    concurrency: 3\n    sessions: 6",
            "- name: warmup\n      kind: warmup\n      exclude_from_results: true\n      type: concurrency\n      concurrency: 4\n      sessions: 1\n    - name: profiling\n      type: concurrency\n      concurrency: 4\n      sessions: 1",
        );
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("graph-facts.yaml");
        std::fs::write(&path, config).unwrap();
        for groups in [1, 2] {
            let result = h.run_env(&format!("--config {} --worker-groups {groups} --max-workers 4 --random-seed 7 --ui simple", path.display()),
                &[("AIPERF_RUNTIME_EXACT_FOLD", if folded { "1" } else { "0" })]);
            assert!(
                result.success(),
                "groups={groups} folded={folded}: {}",
                result.stderr
            );
            let raw = result.artifacts.native_json();
            let graph = &raw["run"]["graph"];
            assert_eq!(graph["input_format"], "dag_jsonl");
            assert_eq!(graph["root_count"], 2);
            assert_eq!(graph["node_count"], 6);
            assert_eq!(graph["phase_count"], 2);
            // build_worker_group_run divides four requested workers into two
            // native ready rosters of two; eager phases do not double the width.
            assert_eq!(graph["worker_count"], 4);
            assert_eq!(raw["run"]["executed_workers"], 4);
            assert!(raw["run"].get("graph_facts_omission").is_none());
            assert_eq!(result.artifacts.request_count(), 3.0);
        }
    }
}

#[tokio::test]
async fn request_replay_reports_its_mode_and_keeps_recorded_bodies_locally_and_on_controller() {
    let h = AIPerfHarness::new().await;
    let dir = tempfile::tempdir().unwrap();
    let source = dir.path().join("hermes");
    std::fs::create_dir(&source).unwrap();
    for id in ["a", "b"] {
        let recording = serde_json::json!({
            "config": "fixture", "model": "fixture", "hardware": "fixture",
            "engine": "fixture", "harness": "fixture", "task_id": id, "trial": 1, "tools": [],
            "turns": [{"prompt_tokens": 3, "uncached_prompt_tokens": 3, "completion_tokens": 4,
                "input_messages": [{"role": "user", "content": "request"}],
                "output_message": {"role": "assistant", "content": "recorded"}, "prefill_s": 0.125, "decode_s": 0.25}],
            "totals": {"prompt_tokens_peak": 3, "uncached_prompt_tokens": 3, "completion_tokens": 4,
                "prefill_s": 0.125, "decode_s": 0.25, "total_s": 0.375}
        });
        std::fs::write(
            source.join(format!("{id}.json")),
            serde_json::to_vec(&recording).unwrap(),
        )
        .unwrap();
    }
    let config = serde_json::json!({
        "schemaVersion": "2.0", "randomSeed": 7,
        "benchmark": {
            "model": DEFAULT_MODEL, "tokenizer": {"name": default_tokenizer()},
            "endpoint": {"type": "chat", "url": h.mock.url, "streaming": true, "use_server_token_count": true},
            // The request-only source format lowers to one graph trace per
            // recorded call with fixed recorded history.
            "dataset": {"type": "file", "format": "agent_recording", "path": source,
                "graph": {"source_format": "hermes"}},
            "phases": {"type": "concurrency", "sessions": 2, "concurrency": 2},
            "artifacts": {"records": ["jsonl"], "raw": true}
        }
    });
    let path = dir.path().join("request-replay.json");
    std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
    for groups in [1, 2] {
        let mut replay_payloads = None;
        for with_server in [false, true] {
            let mut config = config.clone();
            if with_server {
                let content_dir = dir.path().join(format!("replay-content-{groups}"));
                std::fs::create_dir(&content_dir).unwrap();
                let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
                let port = listener.local_addr().unwrap().port();
                drop(listener);
                config["benchmark"]["contentServer"] = serde_json::json!({
                    "host": "127.0.0.1", "port": port, "contentDir": content_dir,
                });
            }
            std::fs::write(&path, serde_json::to_vec(&config).unwrap()).unwrap();
            let result = h.run_timeout(
                &format!(
                    "--config {} --worker-groups {groups} --max-workers 4 --ui simple",
                    path.display()
                ),
                120,
            );
            assert!(
                result.success(),
                "groups={groups} with_server={with_server} exit={}: stderr={} stdout_tail={}",
                result.exit_code,
                result.stderr,
                &result.stdout[result.stdout.len().saturating_sub(4000)..]
            );
            let raw = result.artifacts.native_json();
            // A request-only replay is a graph run that keeps its own report
            // mode locally; the distributed controller's merged report names
            // every run `online`, as it always has. Its graph facts describe
            // the per-call traces.
            assert_eq!(
                raw["run"]["mode"],
                if groups == 1 {
                    "request_replay"
                } else {
                    "online"
                }
            );
            assert_eq!(raw["run"]["graph"]["input_format"], "agent_recording");
            assert!(raw["run"].get("graph_facts_omission").is_none());
            assert!(result.artifacts.request_count() > 0.0);
            crate::media_metrics::assert_media_metrics(&raw, &[]);
            if with_server {
                assert_eq!(
                    raw["media_counters"],
                    serde_json::json!({"total_fetches":0,"completed_fetches":0,"incomplete_fetches":0,"unmatched":0,"negative_ttmf":0})
                );
            } else {
                assert!(raw.get("media_counters").is_none());
            }
            let mut payloads: Vec<_> = result
                .artifacts
                .raw_records()
                .into_iter()
                .map(|row| row["payload"].to_string())
                .collect();
            assert!(!payloads.is_empty());
            payloads.sort();
            if let Some(expected) = replay_payloads.as_ref() {
                assert_eq!(
                    &payloads, expected,
                    "content wiring must not tag or mutate recorded bodies"
                );
            } else {
                replay_payloads = Some(payloads);
            }
        }
    }
}

#[tokio::test]
async fn local_graph_adaptive_reduction_binds_raw_facts_to_prepared_width() {
    let h = AIPerfHarness::new().await;
    let config = graph_artifact_config(&h.mock.url, true).replace(
        "type: concurrency\n    concurrency: 3\n    sessions: 6",
        "type: concurrency\n    name: profiling\n    concurrency: 2\n    sessions: 100000\n    duration: 6\n    grace_period: 5\n    adaptive_scale:\n      enabled: true\n      control_variable: concurrency\n      min_concurrency: 1\n      maximum: 4\n      assessment_period: 1\n      min_completed_requests: 1\n      sustain_duration: 1\n      strategy:\n        type: ramp_until_fail\n        step_policy: sla_margin\n        base_step: 1\n        max_step_multiplier: 1\n    sla:\n      request_latency:\n        p95:\n          le: 10000",
    );
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("adaptive-width.yaml");
    // Preserve eight through generic concurrency capping before the adaptive
    // graph reduction pins the actual prepared placement to one.
    let config = format!("{config}runtime:\n  workers_min: 8\n");
    std::fs::write(&path, config).unwrap();
    let before = wall_epoch_ns();
    let result = h.run_timeout(&format!("--config {} --worker-groups 1 --max-workers 8 --dispatch centralized --allow-dataset-wrap --ui simple", path.display()), 120);
    let after = wall_epoch_ns();
    assert!(result.success(), "{}", result.stderr);
    assert_adaptive_wall_times_are_measured(&result, before, after);
    let raw = result.artifacts.native_json();
    assert_eq!(raw["run"]["requested_workers"], 8);
    assert_eq!(raw["run"]["executed_workers"], 1);
    assert_eq!(raw["run"]["graph"]["worker_count"], 1);
    assert!(
        raw["run"]["worker_reduction_reasons"]
            .as_array()
            .unwrap()
            .iter()
            .any(|reason| reason == "adaptive_scale")
    );
    assert!(raw["run"].get("graph_facts_omission").is_none());
}

/// Controller decisions must be driven by real graph-node samples from two
/// worker groups, while one controller owns the whole-session arrival/admission.
#[tokio::test]
async fn graph_centralized_adaptive_concurrency_and_rate_have_measured_windows() {
    for variable in ["concurrency", "request_rate", "prefill_concurrency"] {
        let h = AIPerfHarness::new_with(aiperf_mock_server::config::MockServerConfig {
            ttft: 15.0,
            itl: 0.0,
            ttft_jitter_cv: 0.0,
            itl_jitter_cv: 0.0,
            no_tokenizer: true,
            ..Default::default()
        })
        .await;
        let phase = match variable {
            "request_rate" => "type: constant\n    rate: 8\n    concurrency: 8",
            "prefill_concurrency" => {
                "type: concurrency\n    concurrency: 8\n    prefill_concurrency: 4"
            }
            _ => "type: concurrency\n    concurrency: 8",
        };
        let config = graph_artifact_config(&h.mock.url, true).replace(
            "type: concurrency\n    concurrency: 3\n    sessions: 6",
            &format!("{phase}\n    name: profiling\n    sessions: 100000\n    duration: 6\n    grace_period: 5\n    adaptive_scale:\n      enabled: true\n      control_variable: {variable}\n      min_concurrency: 1\n      maximum: 4\n      assessment_period: 1\n      min_completed_requests: 1\n      sustain_duration: 1\n      strategy:\n        type: ramp_until_fail\n        step_policy: sla_margin\n        base_step: 1\n        max_step_multiplier: 1\n    sla:\n      request_latency:\n        p95:\n          le: 10000"),
        );
        let dir = tempfile::TempDir::new().unwrap();
        let path = dir.path().join("graph-adaptive.yaml");
        std::fs::write(&path, config).unwrap();
        let before = wall_epoch_ns();
        let result = h.run_timeout(&format!(
            "--config {} --worker-groups 2 --max-workers 4 --dispatch centralized --allow-dataset-wrap",
            path.display(),
        ), 180);
        let after = wall_epoch_ns();
        assert!(
            result.success(),
            "graph {variable} adaptive run failed: stdout:\n{}\nstderr:\n{}",
            result.stdout,
            result.stderr
        );
        assert_adaptive_wall_times_are_measured(&result, before, after);
        let records = result.artifacts.jsonl();
        assert!(
            !records.is_empty(),
            "graph {variable} emitted no raw records"
        );
        assert!(!trace_instances(&result).is_empty());
        assert!(
            records
                .iter()
                .all(|record| record["metadata"]["conversation_id"]
                    .as_str()
                    .is_some_and(|id| id.contains("::instance-"))),
            "controller graph sessions must carry trace identities"
        );
        let path = result
            .artifacts
            .find_file("**/adaptive_scale_events.jsonl")
            .unwrap();
        let events: Vec<Value> = std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        assert!(
            events
                .iter()
                .any(|event| event["event"] == "adaptive_window"
                    && event["sample_count"]
                        .as_u64()
                        .is_some_and(|count| count > 0)),
            "graph {variable} controller received no measurements: {events:?}"
        );
        assert!(
            events
                .iter()
                .any(|event| event["event"] == "adaptive_decision"
                    && matches!((event["control_value_before"].as_f64(), event["control_value_after"].as_f64()),
                        (Some(before), Some(after)) if after > before)),
            "graph {variable} controller never raised its control actuator: {events:?}"
        );
        if variable == "prefill_concurrency" {
            let status_path = result
                .artifacts
                .find_file("**/graph_prefill_status-phase-0.json")
                .unwrap();
            let status: Value =
                serde_json::from_str(&std::fs::read_to_string(&status_path).unwrap()).unwrap();
            let generation = status["generation"].as_u64().unwrap();
            assert!(
                generation >= 2,
                "adaptive node target must change beyond its initial value"
            );
            let generation_path = status_path.parent().unwrap().join(format!(
                "graph_prefill_status-phase-0-generation-{generation}.json"
            ));
            let generation_status: Value =
                serde_json::from_str(&std::fs::read_to_string(generation_path).unwrap()).unwrap();
            assert_eq!(
                generation_status["capacity_scope"],
                "surviving_worker_groups_at_generation_acknowledgement"
            );
            assert_eq!(
                status["capacity_scope"],
                "surviving_worker_groups_at_phase_finalization"
            );
            for field in [
                "phase",
                "generation",
                "authored_target",
                "worker_group_limits",
                "policy",
                "exact_fleet_admission",
                "floor_witness",
            ] {
                assert_eq!(
                    generation_status[field], status[field],
                    "last applied target field {field}"
                );
            }
            assert_eq!(
                generation_status["evicted_worker_group_ids"],
                serde_json::json!([])
            );
            assert_eq!(status["evicted_worker_group_ids"], serde_json::json!([]));
            assert_eq!(
                generation_status["effective_configured_capacity"],
                status["effective_configured_capacity"],
                "without loss, both frontiers retain the same capacity"
            );
            assert_eq!(generation_status["floor_applied"], status["floor_applied"]);
            assert_eq!(status["exact_fleet_admission"], false);
            let limits = status["worker_group_limits"].as_array().unwrap();
            assert_eq!(limits.len(), 2);
            assert_eq!(
                status["effective_configured_capacity"].as_u64().unwrap(),
                limits
                    .iter()
                    .map(|limit| limit.as_u64().unwrap())
                    .sum::<u64>()
            );
            assert_eq!(status["floor_witness"]["authored_target"], 1);
            assert_eq!(
                status["floor_witness"]["worker_group_limits"],
                serde_json::json!([1, 1])
            );
            assert_eq!(status["floor_witness"]["effective_configured_capacity"], 2);
            assert_eq!(status["floor_witness"]["floor_applied"], true);
        }
    }
}

/// An autonomous multi-group graph run has no aggregate load observer: every
/// worker group would build its own adaptive controller over the phase's FULL
/// `[minimum, maximum]` bounds (adaptive bounds are run-global and are never
/// sliced per group) while its window sampler sees only its own trace
/// partition. Admission must refuse the shape on `independent` and name
/// `runtime.dispatch: centralized` — whose single controller issuer observes
/// merged window reports from every group — as the supported mode.
#[tokio::test]
async fn graph_autonomous_adaptive_is_refused_at_admission() {
    let h = AIPerfHarness::new().await;
    let config = graph_artifact_config(&h.mock.url, true).replace(
        "type: concurrency\n    concurrency: 3\n    sessions: 6",
        "type: concurrency\n    name: profiling\n    concurrency: 8\n    sessions: 100000\n    duration: 6\n    grace_period: 5\n    adaptive_scale:\n      enabled: true\n      control_variable: concurrency\n      min_concurrency: 1\n      maximum: 4\n      assessment_period: 1\n      min_completed_requests: 1\n      sustain_duration: 1\n      strategy:\n        type: ramp_until_fail\n        step_policy: sla_margin\n        base_step: 1\n        max_step_multiplier: 1\n    sla:\n      request_latency:\n        p95:\n          le: 10000",
    );
    let dir = tempfile::TempDir::new().unwrap();
    let path = dir.path().join("graph-autonomous-adaptive.yaml");
    std::fs::write(&path, config).unwrap();
    {
        let dispatch = "independent";
        // `--tokenizer builtin` keeps the refusal path offline-venue-proof:
        // the harness otherwise appends its default tokenizer, and the
        // controller resolves corpus facts (tokenizer included) before the
        // phase admission this test exercises.
        let result = h.run_timeout(
            &format!(
                "--config {} --worker-groups 2 --max-workers 4 --dispatch {dispatch} --allow-dataset-wrap --tokenizer builtin --ui simple",
                path.display()
            ),
            120,
        );
        assert!(
            !result.success(),
            "graph autonomous ({dispatch}) adaptive run must be refused at admission; stdout:\n{}\nstderr:\n{}",
            result.stdout,
            result.stderr
        );
        let output = format!("{}\n{}", result.stdout, result.stderr);
        assert!(
            output.contains("adaptive_scale") && output.contains("centralized"),
            "graph autonomous ({dispatch}) adaptive refusal must name the bound and the supported dispatch mode; stdout:\n{}\nstderr:\n{}",
            result.stdout,
            result.stderr
        );
    }
}

#[tokio::test]
async fn graph_centralized_warmup_directives_finalize_frontiers_without_credits() {
    for (label, directive, live_frontier) in [
        (
            "cache-pressure-spent",
            "      agentic_cache_warmup_duration: 1\n",
            false,
        ),
        (
            "cache-pressure",
            "      agentic_cache_warmup_duration: 1\n",
            true,
        ),
        ("lane-prime", "      warmup_requests_per_lane: 1\n", true),
        (
            "profiling-carried-lane-prime",
            "      warmup_requests_per_lane: 1\n",
            true,
        ),
        ("unbound", "", true),
    ] {
        let h = AIPerfHarness::new_with(aiperf_mock_server::config::MockServerConfig {
            ttft: 15.0,
            itl: 0.0,
            ttft_jitter_cv: 0.0,
            itl_jitter_cv: 0.0,
            no_tokenizer: true,
            ..Default::default()
        })
        .await;
        // Cache pressure and trajectory priming consume WEKA reconstruction;
        // direct authored DAGs deliberately refuse these reconstruction-only knobs.
        let (_trace_guard, trace_path) = write_weka_dir_fixture(8);
        if live_frontier {
            for entry in std::fs::read_dir(&trace_path).unwrap() {
                let path = entry.unwrap().path();
                let mut trace: Value =
                    serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
                let first = trace["requests"][0].clone();
                let mut second = first.clone();
                second["t"] = serde_json::json!(1.0);
                let mut third = first.clone();
                third["t"] = serde_json::json!(2.0);
                trace["requests"] = serde_json::json!([first, second, third]);
                std::fs::write(&path, serde_json::to_vec(&trace).unwrap()).unwrap();
            }
        }
        let format = if live_frontier {
            "format: weka_trace\n    synthesis:\n      trajectory_start_min_ratio: 0.5\n      trajectory_start_max_ratio: 0.5"
        } else {
            "format: weka_trace"
        };
        let phases = if label == "profiling-carried-lane-prime" {
            format!(
                "  phases:\n    - name: profiling\n      type: concurrency\n      concurrency: 4\n      sessions: 8\n{directive}"
            )
        } else {
            format!(
                "  phases:\n    - name: cache-prime\n      kind: warmup\n      exclude_from_results: true\n      type: concurrency\n      concurrency: 4\n{directive}    - name: profiling\n      type: concurrency\n      concurrency: 4\n      sessions: 8\n"
            )
        };
        let config = graph_artifact_config(&h.mock.url, true)
            .replace(FIXTURE, &trace_path)
            .replace("format: dag_jsonl", format)
            .replace(
                "  phases:\n    type: concurrency\n    concurrency: 3\n    sessions: 6\n",
                &phases,
            );
        let directory = tempfile::TempDir::new().unwrap();
        let path = directory.path().join("graph-directive.yaml");
        std::fs::write(&path, config).unwrap();
        let result = h.run_timeout(&format!("--config {} --worker-groups 2 --max-workers 4 --dispatch centralized --allow-dataset-wrap --replay-engine graph", path.display()), 180);
        assert!(
            result.success(),
            "{label} directive failed: stdout:\n{}\nstderr:\n{}",
            result.stdout,
            result.stderr
        );
        let records = result.artifacts.jsonl();
        let warmup: Vec<_> = records
            .iter()
            .filter(|record| record["metadata"]["phase_kind"] == "warmup")
            .collect();
        let profiling: Vec<_> = records
            .iter()
            .filter(|record| record["metadata"]["phase_kind"] == "profiling")
            .collect();
        assert!(!warmup.is_empty(), "{label} emitted no warmup records");
        assert!(
            !profiling.is_empty(),
            "{label} emitted no profiling records"
        );
        let status: Value = serde_json::from_str(
            &std::fs::read_to_string(
                result
                    .artifacts
                    .find_file("**/graph_warmup_directive-phase-0.json")
                    .unwrap(),
            )
            .unwrap(),
        )
        .unwrap();
        assert_eq!(status["work"], "autonomous_warmup_directive");
        assert_eq!(status["credits"], 0);
        assert_eq!(
            status["worker_group_session_caps"],
            serde_json::json!([2, 2])
        );
        assert_eq!(status["effective_configured_session_capacity"], 4);
        let output = format!("{}\n{}", result.stdout, result.stderr);
        assert!(
            output
                .contains("graph warmup directive finalized every surviving worker-group frontier"),
            "{output}"
        );
        let raw = result.artifacts.raw_records();
        for (kind, index) in [("warmup", 0), ("profiling", 1)] {
            let rows: Vec<_> = raw
                .iter()
                .filter(|record| record["metadata"]["phase_kind"] == kind)
                .collect();
            assert!(!rows.is_empty(), "{label} emitted no raw {kind} rows");
            assert!(
                rows.iter()
                    .all(|record| record["metadata"]["phase_index"] == index),
                "{label} controller/worker phase identities differ"
            );
        }
        if matches!(label, "lane-prime" | "profiling-carried-lane-prime") {
            let warmed: std::collections::HashSet<_> = warmup
                .iter()
                .filter_map(|record| record["metadata"]["conversation_id"].as_str())
                .collect();
            assert!(
                profiling
                    .iter()
                    .filter_map(|record| record["metadata"]["conversation_id"].as_str())
                    .any(|id| warmed.contains(id)),
                "profiling discarded its warmed instance/cache lineage"
            );
        }
    }
}

#[tokio::test]
async fn graph_centralized_full_pass_warmup_directives_are_refused() {
    for directive in [
        "      agentic_cache_warmup_duration: 1\n",
        "      warmup_requests_per_lane: 1\n",
    ] {
        let h = AIPerfHarness::new_with(aiperf_mock_server::config::MockServerConfig {
            ttft: 15.0,
            itl: 0.0,
            ttft_jitter_cv: 0.0,
            itl_jitter_cv: 0.0,
            no_tokenizer: true,
            ..Default::default()
        })
        .await;
        let (_trace_guard, trace_path) = write_weka_dir_fixture(8);
        let phases = format!(
            "  phases:\n    - name: cache-prime\n      kind: warmup\n      exclude_from_results: true\n      type: concurrency\n      concurrency: 2\n{directive}    - name: profiling\n      type: concurrency\n      concurrency: 2\n      sessions: \"all\"\n"
        );
        let config = graph_artifact_config(&h.mock.url, true)
            .replace(FIXTURE, &trace_path)
            .replace("format: dag_jsonl", "format: weka_trace")
            .replace(
                "  phases:\n    type: concurrency\n    concurrency: 3\n    sessions: 6\n",
                &phases,
            );
        let directory = tempfile::TempDir::new().unwrap();
        let path = directory.path().join("graph-full-pass-directive.yaml");
        std::fs::write(&path, config).unwrap();
        let result = h.run_timeout(&format!("--config {} --worker-groups 2 --max-workers 4 --dispatch centralized --allow-dataset-wrap --replay-engine graph", path.display()), 180);
        assert!(
            !result.success(),
            "central full-pass directive unexpectedly preserved an unsupported frontier"
        );
        let output = result.output();
        assert!(
            output.contains("centralized graph sessions: all")
                && output.contains("ordinary numeric-session warmup")
                && output.contains("single-group autonomous"),
            "refusal must name the supported warmup and single-group remedies: {output}"
        );
        assert!(
            result
                .artifacts
                .find_file("**/*profile_export_raw.jsonl")
                .is_none(),
            "admission refusal must stop before workers create a raw-record artifact"
        );
    }
}

/// Split one RFC4180 CSV line into fields, including quoted delimiters and quotes.
fn parse_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        if in_quotes {
            if c == '"' {
                if chars.peek() == Some(&'"') {
                    cur.push('"');
                    chars.next();
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(c);
            }
        } else if c == '"' {
            in_quotes = true;
        } else if c == ',' {
            fields.push(std::mem::take(&mut cur));
        } else {
            cur.push(c);
        }
    }
    fields.push(cur);
    fields
}

/// The dataset-deterministic, topology-independent records-CSV columns compared across
/// the two graph runs: the BASE conversation id (instance ordinal stripped), turn index,
/// phase, and the seeded ISL/OSL metrics (headers follow
/// `RecordMetricColumn::csv_display_name`). Excludes `session_num` / the instance-suffixed
/// `conversation_id` (topology-dependent dense renumbering) and every wall-clock/UUID/timing
/// column that legitimately differs between two online runs.
const CSV_DETERMINISTIC_COLUMNS: &[&str] = &[
    "conversation_id",
    "turn_index",
    "benchmark_phase",
    "Input Sequence Length (tokens)",
    "Output Sequence Length (tokens)",
];

/// Read the records CSV as (header line, sorted deterministic-column projection multiset).
/// `conversation_id` is projected through [`strip_instance`] so the SET is
/// topology-independent. Sorted `Vec` (not a set) so a divergent row MULTIPLICITY still
/// diverges the comparison.
fn read_graph_records_csv_projection(r: &RunResult) -> (String, Vec<String>) {
    let p = r
        .artifacts
        .find_file("**/profile_export_records.csv")
        .expect("records csv");
    let text = std::fs::read_to_string(&p).unwrap();
    let mut it = text.lines();
    let header_line = it.next().unwrap_or_default().to_string();
    let header = parse_csv_line(&header_line);
    let cid_idx = header
        .iter()
        .position(|c| c == "conversation_id")
        .expect("records CSV missing conversation_id");
    let col_idx: Vec<usize> = CSV_DETERMINISTIC_COLUMNS
        .iter()
        .map(|name| {
            header
                .iter()
                .position(|c| c == name)
                .unwrap_or_else(|| panic!("records CSV missing column {name}: {header:?}"))
        })
        .collect();

    let mut rows = Vec::new();
    for line in it {
        if line.trim().is_empty() {
            continue;
        }
        let fields = parse_csv_line(line);
        let projected: Vec<String> = col_idx
            .iter()
            .map(|&i| {
                let cell = fields.get(i).map(String::as_str).unwrap_or("");
                if i == cid_idx {
                    strip_instance(cell).to_string()
                } else {
                    cell.to_string()
                }
            })
            .collect();
        // ASCII unit separator: cannot appear in the projected cells, so the join is
        // collision-free.
        rows.push(projected.join("\u{1f}"));
    }
    rows.sort();
    (header_line, rows)
}

/// Read a graph `profile_export.parquet` as (schema column names, sorted
/// topology-independent projection multiset). The projection is the base conversation id
/// plus seeded ISL/OSL. Dense per-worker-group renumbering makes `session_num` and instance
/// ordinals topology-dependent.
fn read_graph_parquet_projection(path: &std::path::Path) -> (Vec<String>, Vec<String>) {
    let file = std::fs::File::open(path).expect("open parquet");
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("parquet reader builder");
    let reader = builder.build().expect("parquet reader");
    let batches: Vec<_> = reader.map(|b| b.expect("parquet batch")).collect();
    let schema = batches[0].schema();
    let names: Vec<String> = schema.fields().iter().map(|f| f.name().clone()).collect();

    let conv_idx = schema
        .index_of("conversation_id")
        .expect("conversation_id column");
    let isl_idx = schema
        .index_of("input_sequence_length")
        .expect("input_sequence_length column");
    let osl_idx = schema
        .index_of("output_sequence_length")
        .expect("output_sequence_length column");

    let opt_f64 = |a: &Float64Array, i: usize| -> String {
        if a.is_null(i) {
            "null".to_string()
        } else {
            a.value(i).to_string()
        }
    };

    let mut rows = Vec::new();
    for b in &batches {
        let conv = b
            .column(conv_idx)
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("conversation_id Utf8");
        let isl = b
            .column(isl_idx)
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("input_sequence_length Float64");
        let osl = b
            .column(osl_idx)
            .as_any()
            .downcast_ref::<Float64Array>()
            .expect("output_sequence_length Float64");
        for i in 0..b.num_rows() {
            let conv_cell = if conv.is_null(i) {
                "null".to_string()
            } else {
                strip_instance(conv.value(i)).to_string()
            };
            rows.push(format!(
                "{}|{}|{}",
                conv_cell,
                opt_f64(isl, i),
                opt_f64(osl, i),
            ));
        }
    }
    rows.sort();
    (names, rows)
}

/// The topology-independent `outputs.json` projection multiset: base conversation id +
/// turn index + the mock's deterministic generated text. Excludes `session_num` /
/// `x_request_id` and the timing block. This JSON-MERGE concat (`data`-array merge, not a
/// line append — `shard_artifacts.rs::concat_outputs_json`) is the highest-value graph
/// concatenation path to exercise end to end.
fn outputs_json_projection(r: &RunResult) -> Vec<String> {
    let p = r
        .artifacts
        .find_file("**/outputs.json")
        .expect("outputs.json");
    let doc: Value = serde_json::from_slice(&std::fs::read(&p).unwrap()).unwrap();
    assert!(
        !doc["schema_version"].is_null(),
        "merged outputs.json must carry schema_version; got {doc}"
    );
    let data = doc["data"].as_array().cloned().unwrap_or_default();
    let mut rows: Vec<String> = data
        .iter()
        .map(|row| {
            let cid = row["conversation_id"].as_str().unwrap_or("");
            serde_json::json!({
                "conversation_id": strip_instance(cid),
                "turn_index": row["turn_index"],
                "response_text": row["response_text"],
                "reasoning_text": row["reasoning_text"],
            })
            .to_string()
        })
        .collect();
    rows.sort();
    rows
}

/// Join actual provider requests to every persisted record format within one run.
async fn graph_all_format_report_joins(raw: bool) {
    for groups in [1, 3] {
        let h = AIPerfHarness::new_with(MockServerConfig {
            fast: true,
            workers: 8,
            no_tokenizer: true,
            request_capture_capacity: 128,
            ..MockServerConfig::default()
        })
        .await;
        let tmp = tempfile::TempDir::new().unwrap();
        let config = tmp.path().join("graph_artifact_joins.yaml");
        std::fs::write(&config, graph_artifact_config(&h.mock.url, raw)).unwrap();
        let result = h.run_timeout(
            &format!(
                "--config {} --worker-groups {groups} --use-server-token-count --ui simple",
                config.display()
            ),
            120,
        );
        assert!(
            result.success(),
            "graph artifacts raw={raw}, groups={groups}: {}",
            result.stderr
        );
        // Every DAG fixture turn overrides the configured Qwen3-0.6B fallback.
        let expected_model = "test-chat-model";
        let records = assert_trace_requests_received(&h, &result, 0, 18, expected_model);
        let by_id = records_by_request_id(&records, "JSONL");
        let canonical: std::collections::BTreeMap<_, _> = by_id
            .iter()
            .map(|(id, record)| {
                let input = record["metrics"]["input_sequence_length"]["value"]
                    .as_f64()
                    .unwrap();
                let output = record["metrics"]["output_sequence_length"]["value"]
                    .as_f64()
                    .unwrap();
                assert!(input.is_finite() && input > 0.0);
                assert!(output.is_finite() && output > 0.0);
                ((*id).to_owned(), (input, output))
            })
            .collect();
        assert_eq!(canonical.len(), 18);
        assert_eq!(result.artifacts.request_count(), 18.0);

        let csv = std::fs::read_to_string(
            result
                .artifacts
                .find_file("**/profile_export_records.csv")
                .unwrap(),
        )
        .unwrap();
        let mut lines = csv.lines();
        let header = parse_csv_line(lines.next().unwrap());
        let column = |name: &str| header.iter().position(|field| field == name).unwrap();
        let mut csv_counts = std::collections::BTreeMap::new();
        for line in lines.filter(|line| !line.trim().is_empty()) {
            let row = parse_csv_line(line);
            let id = row[column("x_request_id")].clone();
            let input = row[column("Input Sequence Length (tokens)")]
                .parse::<f64>()
                .unwrap();
            let output = row[column("Output Sequence Length (tokens)")]
                .parse::<f64>()
                .unwrap();
            assert!(
                csv_counts.insert(id, (input, output)).is_none(),
                "duplicate CSV UUID"
            );
        }
        assert_eq!(csv_counts, canonical, "CSV UUID/count join");

        let parquet = std::fs::File::open(
            result
                .artifacts
                .find_file("**/profile_export.parquet")
                .unwrap(),
        )
        .unwrap();
        let reader = ParquetRecordBatchReaderBuilder::try_new(parquet)
            .unwrap()
            .build()
            .unwrap();
        let mut parquet_counts = std::collections::BTreeMap::new();
        for batch in reader {
            let batch = batch.unwrap();
            let strings = |name| {
                batch
                    .column_by_name(name)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<StringArray>()
                    .unwrap()
            };
            let numbers = |name| {
                batch
                    .column_by_name(name)
                    .unwrap()
                    .as_any()
                    .downcast_ref::<Float64Array>()
                    .unwrap()
            };
            let ids = strings("x_request_id");
            let inputs = numbers("input_sequence_length");
            let outputs = numbers("output_sequence_length");
            for index in 0..batch.num_rows() {
                assert!(!ids.is_null(index) && !inputs.is_null(index) && !outputs.is_null(index));
                assert!(
                    parquet_counts
                        .insert(
                            ids.value(index).to_owned(),
                            (inputs.value(index), outputs.value(index)),
                        )
                        .is_none(),
                    "duplicate Parquet UUID"
                );
            }
        }
        assert_eq!(parquet_counts, canonical, "Parquet UUID/count join");

        let outputs = result.artifacts.read_json_file("**/outputs.json");
        assert!(outputs["warmup"].as_array().unwrap().is_empty());
        let output_rows = outputs["data"].as_array().unwrap();
        assert!(
            output_rows.windows(2).all(|pair| {
                (
                    pair[0]["session_num"].as_u64().unwrap(),
                    pair[0]["turn_index"].as_u64().unwrap(),
                ) <= (
                    pair[1]["session_num"].as_u64().unwrap(),
                    pair[1]["turn_index"].as_u64().unwrap(),
                )
            }),
            "graph outputs are not coordinate-sorted: {output_rows:?}"
        );
        assert!(
            output_rows.windows(2).any(|pair| {
                pair[0]["request_end_monotonic_ns"].as_i64().unwrap()
                    > pair[1]["request_end_monotonic_ns"].as_i64().unwrap()
            }),
            "fixture must prove sorting changed the actual completion order: {output_rows:?}"
        );
        let mut output_counts = std::collections::BTreeMap::new();
        for row in output_rows {
            let id = row["x_request_id"].as_str().unwrap();
            assert!(!row["response_text"].as_str().unwrap().is_empty());
            let input = row["metrics"]["input_sequence_length"].as_f64().unwrap();
            let output = row["metrics"]["output_sequence_length"].as_f64().unwrap();
            assert!(
                output_counts
                    .insert(id.to_owned(), (input, output))
                    .is_none(),
                "duplicate outputs UUID"
            );
            for field in ["request_start_monotonic_ns", "request_end_monotonic_ns"] {
                assert_eq!(row[field], by_id[id]["metadata"][field]);
            }
        }
        assert_eq!(output_counts, canonical, "outputs UUID/count join");

        assert_eq!(
            result
                .artifacts
                .find_file("**/profile_export_raw.jsonl")
                .is_some(),
            raw,
            "raw file presence must follow the requested capture policy"
        );
        if raw {
            let raw_records = result.artifacts.raw_records();
            let raw_by_id = records_by_request_id(&raw_records, "raw");
            assert!(raw_by_id.keys().eq(by_id.keys()), "raw UUID join");
            for (id, row) in raw_by_id {
                assert_eq!(row["status"], 200);
                assert!(row["error"].is_null());
                assert_eq!(row["payload"]["model"], expected_model);
                assert!(!row["payload"]["messages"].as_array().unwrap().is_empty());
                let responses = row["responses"].as_array().unwrap();
                assert!(
                    responses.iter().any(|response| {
                        response["packets"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .any(|packet| {
                                packet["value"]
                                    .as_str()
                                    .and_then(|value| serde_json::from_str::<Value>(value).ok())
                                    .is_some_and(|chunk| {
                                        chunk["choices"]
                                            .as_array()
                                            .is_some_and(|choices| !choices.is_empty())
                                    })
                            })
                    }),
                    "actual response frames must survive raw capture"
                );
                for field in [
                    "request_start_monotonic_ns",
                    "first_token_monotonic_ns",
                    "request_end_monotonic_ns",
                ] {
                    assert_eq!(row["metadata"][field], by_id[id]["metadata"][field]);
                }
            }
        }
        if groups == 3 {
            let heartbeat = result
                .artifacts
                .read_json_file("**/distributed-heartbeat.json");
            assert_eq!(heartbeat["counters"]["issued"], 18);
            assert_eq!(heartbeat["counters"]["completed"], 18);
            assert_eq!(heartbeat["counters"]["errored"], 0);
            assert_heartbeat_report_metrics(&result, &heartbeat);
        } else {
            assert!(
                result
                    .artifacts
                    .find_file("**/distributed-heartbeat.json")
                    .is_none()
            );
        }
    }
}

#[tokio::test]
async fn graph_all_formats_join_actual_requests_with_raw_off() {
    graph_all_format_report_joins(false).await;
}

#[tokio::test]
async fn graph_all_formats_join_actual_requests_with_raw_on() {
    graph_all_format_report_joins(true).await;
}

/// A `--worker-groups N` graph run with CSV, Parquet, and `outputs.json`
/// per-record artifacts enabled takes the exact-fold STREAMING LANE, and the controller
/// concatenates each lane's per-worker-group file into the run dir: header-once +
/// data-append CSV, row-group-concat Parquet,
/// and — the highest-value path — a `data`-array JSON MERGE for `outputs.json`
/// (`shard_artifacts.rs::concat_outputs_json`, not a line concat).
///
/// A 1-worker-group run over the same seeded trace takes the single-process lane path (no
/// controller sidecar) and writes each file directly. Each merged file must equal the
/// 1-worker-group run's as a topology-independent row SET — keyed on the base conversation id +
/// seeded ISL/OSL (+ deterministic generated text for outputs.json), because graph worker groups
/// renumber their instance slice densely (`session_num`/instance ordinals are
/// topology-dependent, exactly why `graph_record_isl_osl_multiset` keys on ISL/OSL alone).
#[tokio::test]
async fn test_graph_distributed_exact_fold_concats_csv_parquet_outputs() {
    // Flaky on macOS CI like the other artifact e2es; skip there.
    if cfg!(target_os = "macos") {
        return;
    }

    let run = |h: &AIPerfHarness, worker_groups: u32| -> RunResult {
        let tmp = tempfile::TempDir::new().unwrap();
        let cfg = tmp.path().join("graph_artifacts.yaml");
        std::fs::write(&cfg, graph_artifact_config(&h.mock.url, true)).unwrap();
        h.run_timeout(
            &format!(
                "--config {} --worker-groups {worker_groups} --ui simple",
                cfg.display()
            ),
            120,
        )
    };

    // The controller concatenates the three worker groups' streaming lanes.
    let h3 = AIPerfHarness::new().await;
    let distributed = run(&h3, 3);
    assert!(
        distributed.success(),
        "3-worker-group graph artifact run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        distributed.exit_code,
        distributed.stdout,
        distributed.stderr
    );

    // Only the controller emits the final report-equivalent heartbeat artifact.
    let heartbeat = distributed
        .artifacts
        .read_json_file("**/distributed-heartbeat.json");
    assert!(
        !heartbeat.is_null(),
        "graph --worker-groups 3 with artifacts must go through the controller (distributed-heartbeat.json)"
    );
    assert_eq!(heartbeat["counters"]["issued"], 18);
    assert_eq!(heartbeat["counters"]["completed"], 18);
    assert_eq!(heartbeat["counters"]["errored"], 0);
    assert_heartbeat_report_metrics(&distributed, &heartbeat);

    for glob in [
        "**/profile_export_records.csv",
        "**/profile_export.parquet",
        "**/outputs.json",
    ] {
        assert!(
            distributed.artifacts.find_file(glob).is_some(),
            "graph --worker-groups 3 must emit the merged {glob}"
        );
    }

    // 1-worker-group baseline over the same seeded trace: single-process lane, no controller.
    let h1 = AIPerfHarness::new().await;
    let baseline = run(&h1, 1);
    assert!(
        baseline.success(),
        "1-worker-group graph artifact run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        baseline.exit_code,
        baseline.stdout,
        baseline.stderr
    );
    assert!(
        baseline
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_none(),
        "a 1-worker-group graph run must take the single-process path (no controller sidecar)"
    );

    let (base_csv_header, base_csv) = read_graph_records_csv_projection(&baseline);
    let (worker_group_csv_header, worker_group_csv) =
        read_graph_records_csv_projection(&distributed);
    assert!(
        !base_csv.is_empty(),
        "1-worker-group graph baseline must emit records-CSV data rows"
    );
    assert_eq!(
        base_csv_header, worker_group_csv_header,
        "merged records-CSV header diverged from the 1-worker-group run"
    );
    assert_eq!(
        base_csv.len(),
        worker_group_csv.len(),
        "merged records-CSV row count diverged: 1-worker-group={} 3-worker-group={}",
        base_csv.len(),
        worker_group_csv.len()
    );
    assert_eq!(
        base_csv, worker_group_csv,
        "merged graph records-CSV topology-independent content SET (base cid + ISL/OSL) \
         diverged from the 1-worker-group run"
    );

    let base_out = outputs_json_projection(&baseline);
    let worker_group_out = outputs_json_projection(&distributed);
    assert!(
        !base_out.is_empty(),
        "1-worker-group graph baseline must emit outputs.json data rows"
    );
    assert_eq!(
        base_out.len(),
        worker_group_out.len(),
        "merged outputs.json row count diverged: 1-worker-group={} 3-worker-group={}",
        base_out.len(),
        worker_group_out.len()
    );
    assert_eq!(
        base_out, worker_group_out,
        "merged graph outputs.json topology-independent (base cid + generated text) SET \
         diverged from the 1-worker-group run — the data-array JSON-merge concat is broken"
    );

    let (base_pq_cols, base_pq) = read_graph_parquet_projection(
        &baseline
            .artifacts
            .find_file("**/profile_export.parquet")
            .expect("baseline parquet"),
    );
    let (worker_group_pq_cols, worker_group_pq) = read_graph_parquet_projection(
        &distributed
            .artifacts
            .find_file("**/profile_export.parquet")
            .expect("distributed parquet"),
    );
    assert_eq!(
        base_pq_cols, worker_group_pq_cols,
        "merged parquet schema (column names) diverged from the 1-worker-group run"
    );
    assert_eq!(
        base_pq.len(),
        worker_group_pq.len(),
        "merged parquet row count diverged: 1-worker-group={} 3-worker-group={}",
        base_pq.len(),
        worker_group_pq.len()
    );
    assert_eq!(
        base_pq, worker_group_pq,
        "merged graph parquet topology-independent projection SET (base cid + ISL/OSL) \
         diverged from the 1-worker-group run"
    );

    // Cross-artifact consistency: all three lanes carry the same number of records, and
    // it matches the merged summary's dispatched count.
    assert_eq!(
        worker_group_csv.len(),
        worker_group_out.len(),
        "merged CSV and outputs.json row counts must agree"
    );
    assert_eq!(
        worker_group_csv.len(),
        worker_group_pq.len(),
        "merged CSV and parquet row counts must agree"
    );
    assert_eq!(
        distributed.artifacts.request_count() as u64,
        baseline.artifacts.request_count() as u64,
        "3-worker-group graph run must dispatch the same total record count as 1-worker-group"
    );
}

/// Build a DIRECTORY multi-file `weka_trace` fixture: `count` sibling `.json`
/// files under a fresh temp dir, each a whole single-root WEKA trace document (the
/// shape the WEKA dir loader reads — every `.json` in the dir, non-recursive). The
/// roots differ only in id / hash / requested output length, so the compiled trace
/// set is deterministic per topology. Returns the `TempDir` (kept alive by the
/// caller) and the directory path string.
fn write_weka_dir_fixture(count: usize) -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().expect("weka fixture tempdir");
    for i in 0..count {
        // Vary the requested output length so OSL is a non-trivial distribution to
        // compare across topologies; keep input at one 16-token block per root.
        let out = 5 + (i % 5);
        let doc = serde_json::json!({
            "id": format!("root{i}"),
            "models": ["Qwen3-0.6B"],
            "block_size": 16,
            "hash_id_scope": "global",
            "requests": [{
                "t": 0,
                "type": "n",
                "model": "Qwen3-0.6B",
                "in": 16,
                "out": out,
                "hash_ids": [(i as i64) + 1]
            }]
        });
        std::fs::write(
            dir.path().join(format!("shard-{i:03}.json")),
            serde_json::to_vec(&doc).unwrap(),
        )
        .expect("write weka shard");
    }
    let path = dir.path().display().to_string();
    (dir, path)
}

/// A forced-HTTP `--worker-groups N` graph run over a
/// DIRECTORY multi-shard `weka_trace` must ship EVERY shard the loader reads over
/// the HTTP+zstd plane (one
/// `served dataset source over TLS/authenticated transfer` per shard), each worker group reconstructs
/// the whole directory from the manifest, and the merged record SET matches a 1-worker-group run over
/// the same directory.
///
/// The controller enumerates the shard set, serves it with a manifest, and worker groups
/// rebuild the directory tree through the force-HTTP loopback seam.
#[tokio::test]
async fn test_graph_distributed_directory_multi_file_dataset_shipping() {
    // Flaky on macOS CI like the other artifact e2es; skip there.
    if cfg!(target_os = "macos") {
        return;
    }

    const SHARDS: usize = 6;
    let (_fixture_guard, trace_dir) = write_weka_dir_fixture(SHARDS);
    // This covers graph directory shipping, not the default trajectory
    // engine (whose input schema intentionally rejects global hash scope).

    let h_base = AIPerfHarness::new().await;
    let baseline = h_base.run_timeout(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {trace_dir} \
             --custom-dataset-type weka_trace --replay-engine graph --num-conversations 6 --concurrency 3 --worker-groups 1 --random-seed 7 \
             --ui simple",
            h_base.mock.url
        ),
        120,
    );
    assert!(
        baseline.success(),
        "1-worker-group weka directory baseline failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        baseline.exit_code,
        baseline.stdout,
        baseline.stderr
    );
    let baseline_observables = dataset_serve_observables(&baseline)
        .unwrap_or_else(|error| panic!("single-worker-group baseline log artifact: {error}"));
    assert!(
        baseline_observables.is_empty(),
        "single-worker-group baseline must not serve any dataset over HTTP: {baseline_observables:?}"
    );
    assert!(
        baseline.artifacts.request_count() > 0.0,
        "1-worker-group weka directory baseline must dispatch records"
    );

    // Forced multi-process HTTP shipping: 3 worker groups fetch the manifest and every shard
    // of the directory trace from the controller's loopback server over zstd, then
    // each recompiles the reconstructed directory.
    let h_worker_group = AIPerfHarness::new().await;
    let distributed = h_worker_group.run_env(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {trace_dir} \
             --custom-dataset-type weka_trace --replay-engine graph --num-conversations 6 --concurrency 3 --worker-groups 3 --random-seed 7 \
             --ui simple",
            h_worker_group.mock.url
        ),
        &[
            // `aiperf=info` is required: the serve event fires in the `--execute` child and the
            // parent re-emits forwarded child lines under target `aiperf` into `logs/aiperf.log`;
            // the artifact target is explicitly raised to `debug` for this observable.
            ("AIPERF_LOG", "warn,aiperf=info,aiperf_distributed_artifact=debug"),
            ("AIPERF_DISTRIBUTED_ARTIFACT_HTTP_FORCE", "1"),
        ],
    );
    assert!(
        distributed.success(),
        "forced-HTTP 3-worker-group weka directory ship run failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        distributed.exit_code,
        distributed.stdout,
        distributed.stderr
    );

    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "weka directory --worker-groups 3 must go through the controller (distributed-heartbeat.json sidecar)"
    );

    // Every shard must be served over HTTP+zstd, and enough serves must cover the whole
    // shard set across worker groups (3 worker groups x 6 shards, minus any empty-slice worker groups). Assert
    // at least one serve per distinct shard name so no shard was under-shipped.
    let observables = dataset_serve_observables(&distributed)
        .unwrap_or_else(|error| panic!("forced-HTTP distributed log artifact: {error}"));
    assert!(
        !observables.is_empty(),
        "no dataset-serve observable — the directory trace did not go over HTTP. Log tail:\n{}",
        aiperf_log(&distributed)
            .unwrap_or_else(|error| panic!("forced-HTTP distributed log artifact: {error}"))
            .lines()
            .rev()
            .take(40)
            .collect::<Vec<_>>()
            .join("\n")
    );
    for line in &observables {
        assert!(
            line.contains("content_encoding=\"zstd\"") || line.contains("content_encoding=zstd"),
            "directory dataset-serve observable is not zstd-encoded: {line}"
        );
    }
    for i in 0..SHARDS {
        let shard = format!("shard-{i:03}.json");
        assert!(
            observables.iter().any(|l| l.contains(&shard)),
            "shard {shard} was never served over HTTP (shipped set != loader read set). Serves:\n{}",
            observables.join("\n")
        );
    }
    eprintln!(
        "multi-file HTTP+zstd weka directory shipping observed: {} serve(s):\n{}",
        observables.len(),
        observables.join("\n")
    );

    assert_eq!(
        distributed.artifacts.request_count() as u64,
        baseline.artifacts.request_count() as u64,
        "HTTP-shipped 3-worker-group weka directory run must dispatch the same total record count as 1-worker-group"
    );
    let worker_group_isl = &distributed.artifacts.json()["input_sequence_length"];
    let base_isl = &baseline.artifacts.json()["input_sequence_length"];
    assert!(
        !base_isl.is_null(),
        "baseline must report input_sequence_length"
    );
    assert_eq!(
        worker_group_isl, base_isl,
        "HTTP-shipped 3-worker-group weka directory run must reproduce the 1-worker-group input-token \
         distribution: 1-worker-group={base_isl} 3-worker-group={worker_group_isl}"
    );
    let base_osl = &baseline.artifacts.json()["output_sequence_length"];
    let worker_group_osl = &distributed.artifacts.json()["output_sequence_length"];
    assert_eq!(
        worker_group_osl, base_osl,
        "HTTP-shipped 3-worker-group weka directory run must reproduce the 1-worker-group output-token \
         distribution: 1-worker-group={base_osl} 3-worker-group={worker_group_osl}"
    );
}

#[test]
fn missing_distributed_log_cannot_satisfy_negative_assertion() {
    let temporary = tempfile::tempdir().expect("distributed log test directory");
    let missing = temporary.path().join("aiperf.log");

    let error = dataset_serve_observables_from_path(&missing).unwrap_err();
    assert!(error.contains(missing.to_string_lossy().as_ref()));

    let empty = temporary.path().join("empty-aiperf.log");
    std::fs::write(&empty, "").expect("empty distributed log");
    assert_eq!(
        dataset_serve_observables_from_path(&empty).expect("read empty distributed log"),
        Vec::<String>::new()
    );
}

// The native parent forwards child diagnostics under `aiperf`; the narrow
// partition target enables only terminal receipt events in the execute child.
const STORE_PARTITION_LOG_ENV: &[(&str, &str)] = &[(
    "AIPERF_LOG",
    "warn,aiperf=info,aiperf_distributed_partition=debug",
)];

/// Require the controller to have accepted a folded store from every worker.
/// Unlike the final report, this event identifies the actual runtime wire path.
fn assert_three_worker_group_stores_accepted(result: &RunResult) {
    let log = aiperf_log(result).unwrap_or_else(|error| panic!("store-shipping evidence: {error}"));
    let marker = "accepted terminal store partition from worker group ";
    let lines: Vec<_> = log.lines().filter(|line| line.contains(marker)).collect();
    assert_eq!(
        lines.len(),
        3,
        "expected three accepted stores, got {lines:?}"
    );
    for worker_group_id in 0..3 {
        let expected = format!("{marker}{worker_group_id}");
        assert_eq!(
            lines.iter().filter(|line| line.contains(&expected)).count(),
            1,
            "missing or repeated store for worker group {worker_group_id}: {lines:?}"
        );
    }
}

/// The full text of the run's required `logs/aiperf.log` artifact.
fn aiperf_log(r: &RunResult) -> Result<String, String> {
    let path = distributed_log_path(r)?;
    std::fs::read_to_string(&path).map_err(|error| {
        format!(
            "cannot read required distributed log {}: {error}",
            path.display()
        )
    })
}

/// The HTTP+zstd dataset-serve observable lines: one per served source, naming the
/// dataset and encoding.
fn dataset_serve_observables(r: &RunResult) -> Result<Vec<String>, String> {
    let path = distributed_log_path(r)?;
    dataset_serve_observables_from_path(&path)
}

fn distributed_log_path(r: &RunResult) -> Result<std::path::PathBuf, String> {
    r.artifacts
        .find_file("**/aiperf.log")
        .ok_or_else(|| "missing required distributed log artifact: **/aiperf.log".to_string())
}

fn dataset_serve_observables_from_path(path: &std::path::Path) -> Result<Vec<String>, String> {
    std::fs::read_to_string(path)
        .map_err(|error| {
            format!(
                "cannot read required distributed log {}: {error}",
                path.display()
            )
        })
        .map(|log| {
            log.lines()
                .filter(|l| l.contains("served dataset source over TLS/authenticated transfer"))
                .map(str::to_string)
                .collect()
        })
}

fn graph_rate_plateau_windows(has_series: bool, centralized: bool) -> Vec<(i64, i64, i64)> {
    if !has_series {
        return vec![(0, 10_000_000_000, 250_000_000)];
    }
    // Local graph arrival is immediate; the controller's renewal pacer draws
    // its first 250ms interval before issuing. The series clock starts before
    // that draw, not at the first observed request. Keep transition gaps out.
    let first_arrival_offset: i64 = if centralized { 250_000_000 } else { 0 };
    let initial_end = if centralized {
        900_000_000
    } else {
        1_100_000_000
    };
    [
        (0, initial_end, 250_000_000),
        (1_350_000_000, 1_990_000_000, 62_500_000),
        (2_300_000_000, 5_000_000_000, 250_000_000),
    ]
    .into_iter()
    .map(|(low, high, gap)| {
        (
            (low - first_arrival_offset).max(0),
            high - first_arrival_offset,
            gap,
        )
    })
    .collect()
}

#[test]
fn graph_rate_plateau_windows_exclude_controller_transition_gaps() {
    // Timestamp sequence exercising exclusion of a rate-transition gap.
    let starts = [
        0, 252113865, 499556401, 751034734, 910561475, 972921423, 1034234971, 1097999982,
        1159523673, 1223605165, 1284078607, 1347314013, 1411451208, 1474908070, 1535398897,
        1599332820, 1659395568, 1722389950, 1783598948, 1921517434, 2170092469, 2421535146,
        2670777723, 2921714642, 3170145227, 3421367517, 3670386320, 3921497195, 4170261273,
        4420696089, 4670269752, 4921396130,
    ];
    let gaps_in = |low, high| {
        let mut gaps: Vec<_> = starts
            .windows(2)
            .filter(|pair| pair[0] >= low && pair[1] <= high)
            .map(|pair| pair[1] - pair[0])
            .collect();
        gaps.sort_unstable();
        gaps
    };
    let mixed = gaps_in(0, 1_100_000_000);
    assert_eq!(mixed[mixed.len() / 2], 159_526_741);
    let windows = graph_rate_plateau_windows(true, true);
    assert_eq!(windows[0], (0, 650_000_000, 250_000_000));
    for (low, high, expected) in windows {
        let gaps = gaps_in(low, high);
        assert!(gaps.len() >= 2);
        assert!(
            gaps.iter()
                .all(|gap| (expected * 7 / 10..=expected * 13 / 10).contains(gap)),
            "{gaps:?}"
        );
    }
}

#[tokio::test]
#[cfg_attr(
    target_os = "macos",
    ignore = "existing macOS distributed graph e2e exclusion; platform proof pending"
)]
async fn graph_rate_series_paces_roots_and_preserves_raw_turns() {
    for (groups, dispatch, has_series) in [
        (1, "independent", false),
        (1, "independent", true),
        (2, "independent", true),
        (2, "centralized", true),
    ] {
        let h = AIPerfHarness::new_with(aiperf_mock_server::config::MockServerConfig {
            ttft: 1.0,
            itl: 0.0,
            ttft_jitter_cv: 0.0,
            itl_jitter_cv: 0.0,
            no_tokenizer: true,
            request_capture_capacity: 128,
            ..Default::default()
        })
        .await;
        let source = h.artifact_dir.path().join("two-turn-roots.jsonl");
        std::fs::write(
            &source,
            serde_json::json!({
                "session_id": "root", "turns": [
                    {"messages": [{"role": "user", "content": "root-first"}], "max_tokens": 1},
                    {"messages": [{"role": "user", "content": "root-second"}], "max_tokens": 1},
                ],
            })
            .to_string(),
        )
        .unwrap();
        let rate = if has_series {
            "rate_series: [[0, 4], [1, 4], [1.01, 16], [2, 16], [2.01, 4], [30, 4]]"
        } else {
            "rate: 4"
        };
        let config = graph_artifact_config(&h.mock.url, true)
            .replace(FIXTURE, source.to_str().unwrap())
            .replace(
                "type: concurrency\n    concurrency: 3\n    sessions: 6",
                &format!("type: constant\n    {rate}\n    concurrency: 8\n    sessions: 32"),
            )
            .replace("      - csv\n      - parquet\n", "");
        let path = h.artifact_dir.path().join("graph-series.yaml");
        std::fs::write(&path, config).unwrap();
        let result = h.run_timeout(
            &format!(
                "--config {} --worker-groups {groups} --max-workers 2 --dispatch {dispatch} \
             --tokenizer builtin --allow-dataset-wrap --random-seed 7 --ui simple",
                path.display(),
            ),
            120,
        );
        result.retain_proof(
            "e2e::test_graph_distributed::graph_rate_series_paces_roots_and_preserves_raw_turns",
            &format!("groups-{groups}-{dispatch}-series-{has_series}"),
            serde_json::json!({
                "worker_groups": groups,
                "dispatch": dispatch,
                "has_rate_series": has_series,
                "sessions": 32,
                "turns_per_session": 2,
                "random_seed": 7,
            }),
            &[("primary", h.mock.state.request_captures())],
        );
        assert!(
            result.success(),
            "{groups}/{dispatch}/{has_series}: exit={}\nstdout:\n{}\nstderr:\n{}",
            result.exit_code,
            result.stdout,
            result.stderr
        );
        let raw = result.artifacts.raw_records();
        assert_eq!(raw.len(), 64, "thirty-two complete two-turn roots");
        let mut roots = std::collections::BTreeMap::<u64, Vec<&Value>>::new();
        for record in &raw {
            assert!(record.get("error").is_none_or(Value::is_null), "{record:?}");
            roots
                .entry(record["metadata"]["session_num"].as_u64().unwrap())
                .or_default()
                .push(record);
        }
        assert_eq!(roots.len(), 32);
        if dispatch == "independent" {
            assert_eq!(
                roots.keys().copied().collect::<Vec<_>>(),
                (0..32).collect::<Vec<_>>()
            );
        }
        let mut root_lanes = std::collections::BTreeMap::new();
        for (ordinal, mut turns) in roots {
            turns.sort_by_key(|record| record["metadata"]["turn_index"].as_u64().unwrap());
            assert_eq!(turns.len(), 2);
            assert_eq!(turns[0]["metadata"]["turn_index"], 0);
            assert_eq!(turns[1]["metadata"]["turn_index"], 1);
            assert_eq!(
                turns[0]["metadata"]["conversation_id"],
                turns[1]["metadata"]["conversation_id"]
            );
            let first_end = turns[0]["metadata"]["request_end_monotonic_ns"]
                .as_i64()
                .unwrap();
            let second_start = turns[1]["metadata"]["request_start_monotonic_ns"]
                .as_i64()
                .unwrap();
            assert!(
                (0..200_000_000).contains(&(second_start - first_end)),
                "root pacing must not add an inter-turn wait: {turns:?}"
            );
            let lane = if dispatch == "independent" {
                ordinal % groups
            } else {
                0
            };
            let trace = turns[0]["metadata"]["conversation_id"].as_str().unwrap();
            assert!(root_lanes.insert(trace.to_owned(), lane).is_none());
        }
        // Raw monotonic fields are worker-run-relative and concatenated without
        // clock alignment. All offered starts must use one server capture clock.
        let captures: Vec<_> = h
            .mock
            .state
            .request_captures()
            .into_iter()
            .filter(|capture| capture.route == "/v1/chat/completions")
            .collect();
        assert_eq!(captures.len(), 64, "every raw node must reach the wire");
        let origin = captures
            .iter()
            .map(|capture| capture.received_at)
            .min()
            .unwrap();
        let mut wire_roots = std::collections::BTreeMap::<String, Vec<i64>>::new();
        for capture in captures {
            let trace = std::str::from_utf8(capture.header("x-correlation-id").unwrap())
                .unwrap()
                .to_owned();
            let elapsed =
                i64::try_from(capture.received_at.duration_since(origin).as_nanos()).unwrap();
            wire_roots.entry(trace).or_default().push(elapsed);
        }
        assert_eq!(wire_roots.len(), root_lanes.len());
        let mut starts = std::collections::BTreeMap::<u64, Vec<i64>>::new();
        for (trace, mut observed) in wire_roots {
            let lane = *root_lanes
                .get(&trace)
                .expect("wire root has matching raw records");
            assert_eq!(observed.len(), 2, "complete two-turn wire root {trace}");
            observed.sort_unstable();
            starts.entry(lane).or_default().push(observed[0]);
        }
        for mut times in starts.into_values() {
            times.sort_unstable();
            let origin = times[0];
            for time in &mut times {
                *time -= origin;
            }
            let divisor = if dispatch == "independent" {
                groups as i64
            } else {
                1
            };
            let windows = graph_rate_plateau_windows(has_series, dispatch == "centralized");
            for (low, high, gap) in windows {
                let mut gaps: Vec<_> = times
                    .windows(2)
                    .filter(|pair| pair[0] >= low && pair[1] <= high)
                    .map(|pair| pair[1] - pair[0])
                    .collect();
                assert!(
                    gaps.len() >= 2,
                    "{groups}/{dispatch}/{has_series}: missing window {low}..{high}: {times:?}"
                );
                gaps.sort_unstable();
                let expected = gap * divisor;
                let median = gaps[gaps.len() / 2];
                assert!(
                    (expected * 7 / 10..=expected * 13 / 10).contains(&median),
                    "{groups}/{dispatch}/{has_series}: gap {median} expected {expected}; {times:?}"
                );
            }
        }
    }
}
