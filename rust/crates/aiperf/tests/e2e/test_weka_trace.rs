// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! WEKA-trace replay: prefix-hash scoping, flattened-subagent prefix sharing, and
//! rerun invariance.
//!
//! `hash_id_scope` decides whether a trace's `hash_ids` name a per-trace namespace
//! or one shared across every trace in the set (`hash_scope` is `Some(trace.id)`
//! under `"local"` and `None` under `"global"`). That is invisible in
//! aggregates: it only shows up in the rendered prompt bytes, which is what
//! these tests read.
//!
//! Note the structural difference from the Python model this ports: the Rust loader
//! flattens `WekaEntry::Subagent` into its parent chain, so every node shares the
//! parent's conversation identity and emits no `parent_correlation_id`, while
//! `x_correlation_id` retains the flattened node identity.

use crate::common;
#[cfg(unix)]
use arrow::array::{Array, BooleanArray, Float64Array, Int64Array, StringArray};
use common::*;
#[cfg(unix)]
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
#[cfg(unix)]
use std::collections::BTreeMap;

use aiperf_engine::phase::execute::plan::NativeStaticAccuracyPlan;
use aiperf_engine::phase::precache::{
    ARCHIVE_DATASET_SNAPSHOT_MEMBER, RuntimePreparedInputSnapshot,
    UnreachableStaticAccuracyEvaluatorFactory,
};
use aiperf_workloads::plan::CanonicalDatasetPlan;
use aiperf_workloads::precache::PrecacheArchive;
use serde_json::{Value, json};

type NativeDatasetPlan = CanonicalDatasetPlan<NativeStaticAccuracyPlan>;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

/// One 64-token block, so `in` is an exact multiple of `hash_ids.len()`.
const BLOCK: u64 = 64;
/// The hash ids shared between the two traces in the scoping pair.
const SHARED_HASHES: [u64; 3] = [10, 11, 12];

/// A plain single-request WEKA turn over `hashes`, sized to one block per hash.
fn turn(hashes: &[u64], stop: &str) -> Value {
    json!({
        "t": 0.0,
        "type": "n",
        "model": "test-model",
        "in": BLOCK * hashes.len() as u64,
        "out": 8,
        "hash_ids": hashes,
        "input_types": ["text"],
        "output_types": ["text"],
        "stop": stop,
        "api_time": 0.05,
        "think_time": 0.0,
    })
}

/// A whole WEKA trace document.
fn trace(id: &str, scope: &str, requests: Vec<Value>) -> Value {
    json!({
        "id": id,
        "models": ["test-model"],
        "block_size": BLOCK,
        "hash_id_scope": scope,
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": requests,
    })
}

/// Write one `.json` document per trace into a fresh temp dir; the WEKA loader
/// reads every `.json` in a directory non-recursively.
fn write_trace_dir(traces: &[Value]) -> (tempfile::TempDir, String) {
    let dir = tempfile::tempdir().expect("weka fixture tempdir");
    for (i, t) in traces.iter().enumerate() {
        std::fs::write(
            dir.path().join(format!("trace-{i:03}.json")),
            serde_json::to_vec(t).expect("serialize weka trace"),
        )
        .expect("write weka trace");
    }
    let path = dir.path().display().to_string();
    (dir, path)
}

/// Replay `input` for `conversations` conversations and return the raw records.
fn replay(h: &AIPerfHarness, input: &str, conversations: u32) -> Vec<Value> {
    let r = h.run_timeout(
        &format!(
            "--model test-model --url {} --endpoint-type chat --input-file {input} \
             --custom-dataset-type weka_trace --replay-engine graph --num-conversations {conversations} \
             --concurrency 1 --export-level raw --ui simple",
            h.mock.url
        ),
        300,
    );
    assert!(r.success(), "weka replay failed: {}", r.stderr);
    let raw = r.artifacts.raw_records();
    assert!(!raw.is_empty(), "weka replay produced no records");
    raw
}

/// A WEKA trace with a subagent replays on its recorded fixed
/// schedule. The joined parent recorded at t=5s must fire at its absolute
/// recorded instant; a join armed relative to the previous response would fire
/// it 1s late against the 1s-TTFT endpoint and compress/stretch the trace.
#[tokio::test]
async fn test_fixed_schedule_subagent_replays_recorded_parent_times() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        ttft: 1000.0,
        itl: 5.0,
        ..Default::default()
    })
    .await;
    let doc = json!({
        "id": "demo_0001",
        "models": ["test-model"],
        "block_size": BLOCK,
        "hash_id_scope": "local",
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": [
            {"t": 0.0, "type": "n", "model": "test-model", "in": 256, "out": 16,
             "hash_ids": [1, 2, 3, 4], "stop": "end_turn"},
            {"t": 1.0, "type": "subagent", "agent_id": "agent_001",
             "subagent_type": "Explore", "status": "completed",
             "duration_ms": 2000, "total_tokens": 100, "tool_use_count": 0,
             "models": ["test-model"], "tool_tokens": 0, "system_tokens": 0,
             "requests": [
                {"t": 1.5, "type": "n", "model": "test-model", "in": 128, "out": 16,
                 "hash_ids": [101, 102], "stop": "end_turn"},
                {"t": 2.5, "type": "n", "model": "test-model", "in": 192, "out": 16,
                 "hash_ids": [101, 102, 103], "stop": "end_turn"}
             ]},
            {"t": 5.0, "type": "n", "model": "test-model", "in": 384, "out": 16,
             "hash_ids": [1, 2, 3, 4, 5, 6], "stop": "end_turn"},
            {"t": 8.0, "type": "n", "model": "test-model", "in": 512, "out": 16,
             "hash_ids": [1, 2, 3, 4, 5, 6, 7, 8], "stop": "end_turn"}
        ]
    });
    let (_dir, path) = write_trace_dir(&[doc]);
    let r = harness.run_timeout(
        &format!(
            "--model test-model --url {} --endpoint-type chat --input-file {path} \
             --custom-dataset-type weka_trace --fixed-schedule --export-level raw --ui simple",
            harness.mock.url
        ),
        300,
    );
    assert!(
        r.success(),
        "fixed-schedule WEKA replay failed: {}",
        r.stderr
    );
    let raw = r.artifacts.raw_records();
    assert_eq!(
        raw.len(),
        5,
        "expected exactly 5 request identities (no duplicated children, no dropped parents): {raw:#?}"
    );
    let mut starts: Vec<i64> = raw
        .iter()
        .map(|record| {
            record["metadata"]["request_start_monotonic_ns"]
                .as_i64()
                .expect("request start")
        })
        .collect();
    starts.sort_unstable();
    let base = starts[0];
    let offsets: Vec<f64> = starts
        .iter()
        .map(|start| (*start - base) as f64 / 1e9)
        .collect();
    // The parent turns are recorded at 0/5/8s; the two children sort before
    // the joined parent. A response-relative join fires the t=5 parent at ~6s
    // and the t=8 parent at ~9s against this 1s-TTFT endpoint.
    assert!(
        (offsets[3] - 5.0).abs() <= 0.75,
        "joined parent fired at t+{:.2}s, recorded t+5.0s: {offsets:?}",
        offsets[3]
    );
    assert!(
        (offsets[4] - 8.0).abs() <= 0.75,
        "final parent fired at t+{:.2}s, recorded t+8.0s: {offsets:?}",
        offsets[4]
    );
}

/// A fixed-schedule join hold is released at the phase's sending
/// cutoff. A parent recorded at t=20s under `--benchmark-duration 4` must not
/// hold the run open until t=20s; the three requests recorded inside the
/// window fire and the gated parent is truncated.
///
/// The wall-clock assertion compares against a positive control arm that runs
/// the same trace with a window wide enough for the recorded parent to fire.
/// Both arms pay the same process startup (config resolution, dataset lowering
/// and tokenizer load), so the difference between them isolates the join hold:
/// a hold that ignored the cutoff would take as long as the control, while a
/// released hold ends the run the recorded instant earlier. An absolute bound
/// alone measured startup as well as the hold, and a loaded workspace run
/// pushed that startup past the bound even though the hold had been released
/// at the cutoff. The offline `builtin` tokenizer keeps this timing check off
/// the Hugging Face Hub startup path; the trace's token counts are authored.
#[tokio::test]
async fn test_fixed_schedule_join_hold_releases_at_the_duration_cutoff() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        ..Default::default()
    })
    .await;
    let doc = json!({
        "id": "cutoff_0001",
        "models": ["test-model"],
        "block_size": BLOCK,
        "hash_id_scope": "local",
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": [
            {"t": 0.0, "type": "n", "model": "test-model", "in": 256, "out": 16,
             "hash_ids": [1, 2, 3, 4], "stop": "end_turn"},
            {"t": 1.0, "type": "subagent", "agent_id": "agent_001",
             "subagent_type": "Explore", "status": "completed",
             "duration_ms": 2000, "total_tokens": 100, "tool_use_count": 0,
             "models": ["test-model"], "tool_tokens": 0, "system_tokens": 0,
             "requests": [
                {"t": 1.5, "type": "n", "model": "test-model", "in": 128, "out": 16,
                 "hash_ids": [101, 102], "stop": "end_turn"},
                {"t": 2.5, "type": "n", "model": "test-model", "in": 192, "out": 16,
                 "hash_ids": [101, 102, 103], "stop": "end_turn"}
             ]},
            // Recorded well past the 4s window: the join hold must be released
            // at the cutoff rather than waiting out the recorded instant.
            {"t": 20.0, "type": "n", "model": "test-model", "in": 384, "out": 16,
             "hash_ids": [1, 2, 3, 4, 5, 6], "stop": "end_turn"}
        ]
    });
    let (_dir, path) = write_trace_dir(&[doc]);
    let replay = |duration: u32| {
        format!(
            "--model test-model --url {} --endpoint-type chat --input-file {path} \
             --custom-dataset-type weka_trace --fixed-schedule --benchmark-duration {duration} \
             --tokenizer builtin --export-level raw --ui simple",
            harness.mock.url
        )
    };

    // Positive control: the window reaches past the recorded instant, so the
    // t=20s parent genuinely fires. This pins the fixture as a real hold rather
    // than a trace that would have ended early anyway.
    let control_started = std::time::Instant::now();
    let control = harness.run_timeout(&replay(30), 300);
    let control_elapsed = control_started.elapsed();
    assert!(
        control.success(),
        "fixed-schedule control replay failed: {}",
        control.stderr
    );
    let control_raw = control.artifacts.raw_records();
    assert_eq!(
        control_raw.len(),
        4,
        "the control window must admit the recorded t=20s parent: {control_raw:#?}"
    );
    assert!(
        control_elapsed >= std::time::Duration::from_secs(15),
        "the control must actually wait out the recorded t=20s parent; it took {control_elapsed:?}"
    );

    // Cutoff: the same trace ends at the authored 4s sending cutoff.
    let started = std::time::Instant::now();
    let r = harness.run_timeout(&replay(4), 300);
    let elapsed = started.elapsed();
    assert!(
        r.success(),
        "fixed-schedule cutoff replay failed: {}",
        r.stderr
    );
    let raw = r.artifacts.raw_records();
    // The request count proves the three in-window requests fired and the
    // t=20s gated parent truncated. The wall-clock comparison is what proves
    // the hold was *released at the cutoff*: waiting it out (or waiting for
    // the return grace period) takes as long as the control.
    assert_eq!(
        raw.len(),
        3,
        "the three requests recorded inside the window must fire and the t=20s join must truncate: {raw:#?}"
    );
    // The recorded instant is 16s past the cutoff. Startup is common to both
    // arms, so a hold that ignored the cutoff erases that gap; the margin only
    // absorbs run-to-run startup noise and stays far below the recorded wait.
    assert!(
        elapsed + std::time::Duration::from_secs(8) <= control_elapsed,
        "the t=20s join hold must be released at the 4s duration cutoff, not waited out; \
         the cutoff run took {elapsed:?}, the control that waits out the recorded parent took {control_elapsed:?}"
    );
}

/// A `fixed_schedule` phase is admitted only for formats whose recorded node
/// starts are absolute offsets from the run origin (`weka_trace`, `tracelab`).
/// `dynamo_trace` carries `arrival_offset_us` but its executor anchors the
/// recorded floor to each node's ready instant, so admitting it would replay
/// the timeline at silently wrong times. It must keep failing closed.
#[tokio::test]
async fn test_fixed_schedule_is_refused_for_a_format_without_absolute_starts() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        ..Default::default()
    })
    .await;
    let directory = tempfile::tempdir().expect("dynamo fixture tempdir");
    let input = directory.path().join("trace.jsonl");
    let mut records = String::new();
    for offset_ms in [0_u64, 3000, 6000] {
        records.push_str(&format!(
            "{{\"timestamp\": {offset_ms}, \"event\": {{\"schema\":\"dynamo.request.trace.v1\",\
             \"event_type\":\"request_end\",\"event_time_unix_ms\":{},\
             \"agent_context\":{{\"session_id\":\"s\"}},\
             \"request\":{{\"request_id\":\"r{offset_ms}\",\"model\":\"test-model\",\
             \"input_tokens\":64,\"output_tokens\":8,\
             \"request_received_ms\":{},\"total_time_ms\":100}}}}}}\n",
            1_000_000 + offset_ms + 100,
            1_000_000 + offset_ms,
        ));
    }
    fs::write(&input, records).expect("write dynamo trace");
    let r = harness.run_timeout(
        &format!(
            "--model test-model --url {} --endpoint-type chat --input-file {} \
             --custom-dataset-type dynamo_trace --fixed-schedule --export-level raw --ui simple",
            harness.mock.url,
            input.display()
        ),
        120,
    );
    assert!(
        !r.success(),
        "dynamo_trace must refuse --fixed-schedule rather than replay it with wrong timing: {}",
        r.output()
    );
    assert!(
        r.output()
            .contains("fixed_schedule requires a format whose recorded starts are absolute"),
        "the refusal must name the format constraint: {}",
        r.output()
    );
}

/// `--ignore-trace-delays` is inert under a fixed-schedule profiling
/// phase. The recorded timestamps drive dispatch, so the parent turns must
/// still fire at their recorded 0/5/8s offsets instead of back-to-back.
#[tokio::test]
async fn test_fixed_schedule_ignore_trace_delays_is_inert() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        ..Default::default()
    })
    .await;
    let doc = json!({
        "id": "ignore_0001",
        "models": ["test-model"],
        "block_size": BLOCK,
        "hash_id_scope": "local",
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": [
            {"t": 0.0, "type": "n", "model": "test-model", "in": 256, "out": 16,
             "hash_ids": [1, 2, 3, 4], "stop": "end_turn"},
            {"t": 1.0, "type": "subagent", "agent_id": "agent_001",
             "subagent_type": "Explore", "status": "completed",
             "duration_ms": 2000, "total_tokens": 100, "tool_use_count": 0,
             "models": ["test-model"], "tool_tokens": 0, "system_tokens": 0,
             "requests": [
                {"t": 1.5, "type": "n", "model": "test-model", "in": 128, "out": 16,
                 "hash_ids": [101, 102], "stop": "end_turn"},
                {"t": 2.5, "type": "n", "model": "test-model", "in": 192, "out": 16,
                 "hash_ids": [101, 102, 103], "stop": "end_turn"}
             ]},
            {"t": 5.0, "type": "n", "model": "test-model", "in": 384, "out": 16,
             "hash_ids": [1, 2, 3, 4, 5, 6], "stop": "end_turn"},
            {"t": 8.0, "type": "n", "model": "test-model", "in": 512, "out": 16,
             "hash_ids": [1, 2, 3, 4, 5, 6, 7, 8], "stop": "end_turn"}
        ]
    });
    let (_dir, path) = write_trace_dir(&[doc]);
    let r = harness.run_timeout(
        &format!(
            "--model test-model --url {} --endpoint-type chat --input-file {path} \
             --custom-dataset-type weka_trace --fixed-schedule --ignore-trace-delays \
             --export-level raw --ui simple",
            harness.mock.url
        ),
        300,
    );
    assert!(
        r.success(),
        "fixed-schedule + --ignore-trace-delays replay failed: {}",
        r.stderr
    );
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 5, "expected exactly 5 requests: {raw:#?}");
    let mut starts: Vec<i64> = raw
        .iter()
        .map(|record| {
            record["metadata"]["request_start_monotonic_ns"]
                .as_i64()
                .expect("request start")
        })
        .collect();
    starts.sort_unstable();
    let base = starts[0];
    let offsets: Vec<f64> = starts
        .iter()
        .map(|start| (*start - base) as f64 / 1e9)
        .collect();
    // If the flag were effective every turn would fire back-to-back; the
    // recorded parents must still land at 5s and 8s.
    assert!(
        (offsets[3] - 5.0).abs() <= 0.75,
        "joined parent fired at t+{:.2}s under --ignore-trace-delays, recorded t+5.0s: {offsets:?}",
        offsets[3]
    );
    assert!(
        (offsets[4] - 8.0).abs() <= 0.75,
        "final parent fired at t+{:.2}s under --ignore-trace-delays, recorded t+8.0s: {offsets:?}",
        offsets[4]
    );
}

#[tokio::test]
async fn test_trajectory_timing_scalar_coercion_preserves_request_payloads() {
    use sha2::{Digest, Sha256};

    let mut payloads = Vec::new();
    let mut markers = Vec::new();
    for (label, coerced) in [("numeric", false), ("coerced", true)] {
        let harness = AIPerfHarness::new_with(MockServerConfig {
            fast: true,
            workers: 8,
            no_tokenizer: true,
            request_capture_capacity: 16,
            ..Default::default()
        })
        .await;
        let mut requests = vec![turn(&[1, 2], "end_turn"), turn(&[1, 2, 3], "end_turn")];
        requests[0]["t"] = json!(0.0);
        requests[0]["api_time"] = json!(3.139);
        requests[1]["t"] = json!(0.001);
        requests[1]["api_time"] = json!(1.0);
        for request in &mut requests {
            request["out"] = json!(1);
        }
        if coerced {
            requests[0]["t"] = json!(false);
            requests[0]["api_time"] = json!("3.139");
            requests[0]["think_time"] = json!(false);
            requests[1]["t"] = json!("1_e-3");
            requests[1]["api_time"] = json!(true);
            requests[1]["think_time"] = json!("0.0");
        }
        let (_directory, input) = write_trace_dir(&[trace("timing-admission", "local", requests)]);
        let result = harness.run_timeout(
            &format!(
                "--model test-model --url {} --endpoint-type chat --input-file {input} \
                 --custom-dataset-type weka_trace --replay-engine trajectory --dispatch centralized \
                 --num-conversations 1 --concurrency 1 --trajectory-start-min-ratio 0 \
                 --trajectory-start-max-ratio 0 --random-seed 42 --tokenizer builtin \
                 --export-level raw --ui none",
                harness.mock.url
            ),
            120,
        );
        assert!(result.success(), "{label}: {}", result.output());
        let mut records = result.artifacts.raw_records();
        records.retain(|record| record["metadata"]["phase_kind"] == "profiling");
        // The overlapping API intervals reconstruct as main/flat members, each
        // at turn zero. Source coordinates, not export order, identify the arms.
        records.sort_by_key(|record| meta_u64(record, "source_outer_idx"));
        assert_eq!(records.len(), 2, "{label}: {}", result.output());
        assert_eq!(
            records
                .iter()
                .map(|record| meta_u64(record, "source_outer_idx"))
                .collect::<Vec<_>>(),
            [0, 1],
            "{label}: source request identities"
        );
        let summary = result.artifacts.json();
        let benchmark_id = summary["benchmark_id"].as_str().expect("exported run ID");
        let digest = format!(
            "{:x}",
            Sha256::digest(format!("{benchmark_id}:0:0:timing-admission").as_bytes())
        );
        let marker = format!("[rid:{}]\n\n", &digest[..12]);
        for record in &records {
            assert_eq!(record["status"], 200, "{label}: {record}");
            assert!(record["error"].is_null(), "{label}: {record}");
            assert_eq!(record["payload"]["max_completion_tokens"], 1);
            assert_eq!(record["cache_bust_marker"], marker, "{label}: {record}");
            assert_eq!(record["cache_bust_target"], "first_turn_prefix");
            assert_eq!(record["payload"]["messages"][0]["role"], "user");
            let content = record["payload"]["messages"][0]["content"]
                .as_str()
                .expect("first user message");
            assert!(
                content.starts_with(&marker),
                "{label}: wrong marker binding"
            );
            assert_eq!(content.matches(&marker).count(), 1);
        }
        let actual_payloads = records
            .iter()
            .map(|record| record["payload"].clone())
            .collect::<Vec<_>>();
        let captures = harness.mock.state.request_captures();
        // Periodic scrapes yield to benchmark evidence at capacity; count only
        // the requests whose retention this fixture relies on.
        let non_scrape_captures = captures
            .iter()
            .filter(|capture| !capture.is_metrics_scrape())
            .count();
        assert!(non_scrape_captures < 16, "{label}: capture store filled");
        // Concurrent member arrival and raw-export order need not agree. Join
        // exact payloads by request ID without discarding duplicate captures.
        let mut wire_payloads = HashMap::new();
        for capture in captures
            .iter()
            .filter(|capture| capture.route.ends_with("/chat/completions"))
        {
            let request_id =
                std::str::from_utf8(capture.header("x-request-id").expect("wire request ID"))
                    .expect("UTF-8 request ID");
            let body = serde_json::from_slice::<Value>(&capture.body).expect("chat wire body");
            assert!(
                wire_payloads.insert(request_id, body).is_none(),
                "{label}: duplicate wire request ID {request_id}"
            );
        }
        assert_eq!(wire_payloads.len(), records.len(), "{label}: wire count");
        for record in &records {
            let request_id = record["metadata"]["x_request_id"]
                .as_str()
                .expect("raw request ID");
            let wire_payload = wire_payloads
                .remove(request_id)
                .expect("matching wire request");
            assert_eq!(
                wire_payload, record["payload"],
                "{label}: raw/wire mismatch"
            );
        }
        payloads.push(actual_payloads);
        markers.push(marker);
    }
    // Public profile runs mint fresh IDs independently of randomSeed. Rebind
    // only the verified first-turn marker; all other payload values and prompt
    // bytes remain part of the comparison.
    let mut expected = payloads[0].clone();
    for payload in &mut expected {
        let content = payload["messages"][0]["content"]
            .as_str()
            .expect("first user message");
        let suffix = content.strip_prefix(&markers[0]).expect("verified marker");
        payload["messages"][0]["content"] = json!(format!("{}{suffix}", markers[1]));
    }
    assert_eq!(expected, payloads[1]);
}

#[tokio::test]
async fn test_weka_archive_restores_programs_and_sends_http_without_source() {
    let harness = AIPerfHarness::new().await;
    let fixture = tempfile::tempdir().unwrap();
    let source = fixture.path().join("source.json");
    fs::write(
        &source,
        serde_json::to_vec(&trace(
            "archived-weka",
            "local",
            vec![
                turn_at(0.0, &[1, 2], 8),
                turn_at(0.001, &[1, 2, 3], 8),
                turn_at(0.002, &[9], 8),
            ],
        ))
        .unwrap(),
    )
    .unwrap();
    let config = fixture.path().join("benchmark.yaml");
    // Keep this archive fixture offline by default, unlike default_tokenizer().
    let tokenizer = std::env::var("AIPERF_E2E_TOKENIZER")
        .ok()
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| "builtin".into());
    let tokenizer_yaml = serde_json::to_string(&tokenizer).unwrap();
    fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nrandomSeed: 42\nbenchmark:\n  replay_engine: graph\n  model: test-model\n  tokenizer: {{name: {tokenizer_yaml}}}\n  endpoint: {{url: {}, type: chat, streaming: true}}\n  dataset:\n    type: file\n    path: {}\n    format: weka_trace\n  phases: {{type: concurrency, concurrency: 1, sessions: 1}}\n  artifacts: {{records: [jsonl], raw: true}}\n",
            harness.mock.url,
            source.display(),
        ),
    )
    .unwrap();
    let archive = fixture.path().join("prepared.tar.zst");
    let created = std::process::Command::new(exec_binary())
        .args(["cache", "create", "--config"])
        .arg(&config)
        .arg("--output")
        .arg(&archive)
        .output()
        .unwrap();
    assert!(
        created.status.success(),
        "cache create failed: {}\n{}",
        String::from_utf8_lossy(&created.stdout),
        String::from_utf8_lossy(&created.stderr)
    );
    fs::remove_file(&source).unwrap();
    let result = spawn_child_with_binary(
        Path::new(&exec_binary()),
        vec![
            "profile".into(),
            "--config".into(),
            config.display().to_string(),
            "--dataset-cache-archive".into(),
            archive.display().to_string(),
            "--tokenizer".into(),
            tokenizer,
            "--ui".into(),
            "none".into(),
            "--artifact-dir".into(),
            harness.artifact_path().display().to_string(),
        ],
        &[],
        &[],
        120,
        harness.artifact_path(),
        None,
    )
    .finish();
    assert!(result.success(), "{}", result.output());
    let mut records = result.artifacts.raw_records();
    assert_eq!(records.len(), 3, "{}", result.output());
    records.sort_by_key(|record| meta_u64(record, "turn_index"));
    for record in &records {
        assert_eq!(record["status"], 200, "{record}");
        assert!(record["error"].is_null(), "{record}");
        assert!(!record["responses"].as_array().unwrap().is_empty());
        assert_eq!(record["payload"]["model"], "test-model");
        assert_eq!(record["payload"]["max_completion_tokens"], 8);
        assert!(!record["payload"]["messages"].as_array().unwrap().is_empty());
    }
    assert!(!source.exists());
}

#[tokio::test]
async fn test_graph_profiling_carried_warmup_writes_raw_warmup_records() {
    let harness = AIPerfHarness::new().await;
    let requests = (0..3)
        .map(|index| {
            let mut request = turn(&[10, 11, 12], "end_turn");
            request["t"] = json!(index as f64);
            request
        })
        .collect();
    let (directory, input) = write_trace_dir(&[trace("warmup-intent", "local", requests)]);
    let config = directory.path().join("benchmark.yaml");
    fs::write(
        &config,
        serde_json::to_vec(&json!({
            "schemaVersion":"2.0",
            "benchmark":{
                "model":"test-model",
                "endpoint":{"url":harness.mock.url, "type":"chat", "streaming":true},
                "replay_engine":"graph",
                "trajectoryStartMinRatio":0.25,
                "trajectoryStartMaxRatio":0.25,
                "dataset":{"type":"file", "path":input, "format":"weka_trace"},
                "phases":[{"name":"profiling", "type":"concurrency", "concurrency":1,
                    "requests":1, "warmup_requests_per_lane":2,
                    "agentic_warmup_grace_period":30.0}],
                "artifacts":{"records":["jsonl"], "raw":true}
            }
        }))
        .unwrap(),
    )
    .unwrap();
    let result = harness.run_timeout(&format!(
        "--config {} --replay-engine graph --allow-dataset-wrap --random-seed 42 --export-level raw --ui none", config.display()
    ), 300);
    assert!(result.success(), "{}", phase_run_diagnostic(&result));
    let records = result.artifacts.raw_records();
    assert!(
        records
            .iter()
            .any(|record| record["metadata"]["phase_kind"] == "warmup"),
        "profiling-carried intent must execute a real warmup: {records:?}"
    );
    assert!(
        records
            .iter()
            .any(|record| record["metadata"]["phase_kind"] == "profiling"),
        "profiling must follow the warmup: {records:?}"
    );
}

/// Run two two-node recycled WEKA lanes through a bounded warmup and profile.
fn replay_with_warmup_budget(h: &AIPerfHarness) -> Vec<Value> {
    replay_with_warmup_budget_arm(h, "graph")
}

fn replay_with_warmup_budget_arm(h: &AIPerfHarness, semantics: &str) -> Vec<Value> {
    replay_with_warmup_case(h, semantics, 3, 3, 2)
}

fn replay_with_warmup_case(
    h: &AIPerfHarness,
    semantics: &str,
    warmup_per_lane: u32,
    turn_count: usize,
    profiling_requests: u64,
) -> Vec<Value> {
    replay_with_warmup_run(
        h,
        semantics,
        warmup_per_lane,
        turn_count,
        profiling_requests,
        None,
    )
    .artifacts
    .raw_records()
}

/// The warmup-budget replay, keeping the whole [`RunResult`] so artifact-level
/// witnesses can inspect what the run wrote (or deliberately did not write).
fn replay_with_warmup_run(
    h: &AIPerfHarness,
    semantics: &str,
    warmup_per_lane: u32,
    turn_count: usize,
    profiling_requests: u64,
    proof_selector: Option<&str>,
) -> RunResult {
    let fixture = tempfile::tempdir().expect("warmup budget fixture tempdir");
    let trace_dir = fixture.path().join("traces");
    fs::create_dir(&trace_dir).expect("create WEKA trace directory");
    for lane in ["lane-a", "lane-b"] {
        fs::write(
            trace_dir.join(format!("{lane}.json")),
            serde_json::to_vec(&trace(
                lane,
                "local",
                (0..turn_count)
                    .map(|index| {
                        let hashes = (1..=index as u64 + 1).collect::<Vec<_>>();
                        turn_at(index as f64, &hashes, 8)
                    })
                    .collect(),
            ))
            .expect("serialize warmup WEKA trace"),
        )
        .expect("write warmup WEKA trace");
    }
    let config = fixture.path().join("benchmark.yaml");
    fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: test-model\n\
             \x20 endpoint:\n\
             \x20   url: {}\n\
             \x20   type: chat\n\
             \x20   streaming: true\n\
             \x20 trajectoryStartMinRatio: 0.25\n\
             \x20 trajectoryStartMaxRatio: 0.25\n\
             \x20 dataset:\n\
             \x20   type: file\n\
             \x20   path: {}\n\
             \x20   format: weka_trace\n\
             \x20 phases:\n\
             \x20   - name: warmup\n\
             \x20     type: concurrency\n\
             \x20     concurrency: 2\n\
             \x20     warmup_requests_per_lane: {warmup_per_lane}\n\
             \x20   - name: profiling\n\
             \x20     type: concurrency\n\
             \x20     concurrency: 2\n\
             \x20     requests: {profiling_requests}\n\
             \x20 artifacts:\n\
             \x20   records: [jsonl]\n\
             \x20   raw: true\n",
            h.mock.url,
            trace_dir.display(),
        ),
    )
    .expect("write warmup budget config");

    let dispatch = if semantics.is_empty() || semantics == "trajectory" {
        "--dispatch centralized"
    } else {
        ""
    };
    let selector = if semantics.is_empty() {
        String::new()
    } else {
        format!("--replay-engine {semantics}")
    };
    let result = h.run_timeout(
        &format!(
            "--config {} {selector} {dispatch} --export-level raw --ui none",
            config.display()
        ),
        300,
    );
    if let Some(selector) = proof_selector {
        result.retain_proof(
            selector,
            "warmup-handoff",
            json!({"replay_engine": semantics, "warmup_per_lane": warmup_per_lane,
                "turn_count": turn_count, "profiling_requests": profiling_requests}),
            &[("primary", h.mock.state.request_captures())],
        );
    }
    assert!(
        result.success(),
        "warmup budget replay failed: {}",
        phase_run_diagnostic(&result)
    );
    result
}

fn phase_run_diagnostic(result: &RunResult) -> String {
    format!(
        "exit {}\nstdout:\n{}\nstderr:\n{}",
        result.exit_code, result.stdout, result.stderr
    )
}

// Native terminal failures and cancellations carry an error. Metadata also
// preserves cancellation observations from completed operations, independently.
fn record_has_terminal_error(row: &Value) -> bool {
    row.get("error").is_some_and(|error| !error.is_null())
}

fn assert_phase_error_metrics(phase_json: &Value, errors: usize) {
    if errors == 0 {
        assert!(
            phase_json.get("error_request_count").is_none(),
            "zero-error phases omit the counter: {phase_json}"
        );
        assert_eq!(
            phase_json["request_error_rate"]["avg"].as_f64(),
            Some(0.0),
            "{phase_json}"
        );
        assert_eq!(
            phase_json["error_summary"],
            serde_json::json!([]),
            "{phase_json}"
        );
    } else {
        assert_eq!(
            phase_json["error_request_count"]["avg"].as_f64(),
            Some(errors as f64),
            "{phase_json}"
        );
        let grouped = phase_json["error_summary"]
            .as_array()
            .expect("error groups");
        assert_eq!(
            grouped
                .iter()
                .map(|group| group["count"].as_u64().expect("error count"))
                .sum::<u64>(),
            errors as u64,
            "{phase_json}"
        );
    }
}

/// The graph path starts two concrete phases here (warmup + profiling WEKA
/// replay), so it writes the real per-phase bundle: `phases/<name>/` exports
/// plus a schema-1 `phase_manifest.json` whose lifecycle dates and per-phase
/// counts agree with the raw rows. The no-fabricated-placeholder rule lives
/// in the exporter's concreteness gate (a lone started phase writes nothing);
/// the graph entrypoint keeps the manifest prepass off
/// (`create_run_artifacts(.., false)`).
#[tokio::test]
async fn test_graph_warmup_profiling_writes_real_phase_bundle() {
    let harness = AIPerfHarness::new().await;
    let result = replay_with_warmup_run(&harness, "graph", 3, 3, 2, None);
    let manifest = result.artifacts.read_json_file("**/phase_manifest.json");
    assert_eq!(manifest["schema_version"], 1, "{manifest}");
    let phases = manifest["phases"].as_array().expect("phases array");
    assert_eq!(phases.len(), 2, "warmup + profiling entries: {manifest}");
    // Independently expected model-call population of this fixture: each of
    // the two lanes emits its mandatory warmup primer plus three warmup turns,
    // and the profiling phase is capped at two requests — root/session totals
    // must not stand in for these per-phase request counts.
    let expected = [("warmup", 0usize, 8u64), ("profiling", 1, 2)];
    // Raw rows carry the configured phase identity; per-phase manifest counts
    // must agree with them exactly.
    let raw = result.artifacts.raw_records();
    for (index, (name, phase_index, count)) in expected.iter().enumerate() {
        let rows: Vec<_> = raw
            .iter()
            .filter(|rec| rec["metadata"]["phase_name"].as_str() == Some(*name))
            .collect();
        assert_eq!(rows.len() as u64, *count, "raw {name} rows: {rows:?}");
        assert!(
            rows.iter().all(|rec| {
                rec["metadata"]["phase_index"].as_u64() == Some(*phase_index as u64)
                    && rec["metadata"]["phase_kind"].as_str() == Some(*name)
            }),
            "raw {name} rows must carry the configured phase index/kind"
        );
        let entry = &phases[index];
        assert_eq!(
            entry["phase_index"].as_u64(),
            Some(*phase_index as u64),
            "{entry}"
        );
        assert_eq!(entry["phase_name"].as_str(), Some(*name), "{entry}");
        assert_eq!(entry["phase_kind"].as_str(), Some(*name), "{entry}");
        assert_eq!(entry["was_cancelled"].as_bool(), Some(false), "{entry}");
        assert_eq!(entry["error_request_count"].as_u64(), Some(0), "{entry}");
        assert_eq!(
            entry["successful_request_count"].as_u64(),
            Some(*count),
            "phase {name} manifest count: {entry}"
        );
        let start_ns = entry["start_ns"].as_i64().expect("genuine lifecycle start");
        let end_ns = entry["end_ns"].as_i64().expect("genuine lifecycle end");
        assert!(end_ns >= start_ns, "phase {name} window ordering: {entry}");
        // Parse the referenced per-phase exports: the metric files must carry
        // the phase's own request/error counts, not just exist.
        let json_path = entry["metrics_json"]
            .as_str()
            .expect("metrics_json: {entry}");
        let phase_json = result.artifacts.read_json_file(json_path);
        assert_eq!(
            phase_json["request_count"]["avg"].as_f64(),
            Some(*count as f64),
            "{name} metrics json request_count: {phase_json}"
        );
        assert_phase_error_metrics(&phase_json, 0);
        assert!(
            rows.iter().all(|rec| !record_has_terminal_error(rec)),
            "{name} must contain only successful raw rows: {rows:?}"
        );
        assert!(
            phase_json["request_latency"]["avg"]
                .as_f64()
                .is_some_and(|v| v > 0.0),
            "{name} metrics json must carry a positive mean request latency: {phase_json}"
        );
        let csv_path = entry["metrics_csv"].as_str().expect("metrics_csv: {entry}");
        let csv = std::fs::read_to_string(result.artifacts.dir.join(csv_path))
            .expect("read phase metrics csv");
        let count_row = csv
            .lines()
            .find(|line| line.starts_with("Request Count"))
            .unwrap_or_else(|| panic!("Request Count row missing in {csv_path}: {csv}"));
        assert!(
            count_row
                .split(',')
                .any(|cell| cell.trim().parse::<f64>().ok() == Some(*count as f64)),
            "{name} csv Request Count row must carry {count}: {count_row}"
        );
    }
    assert_eq!(phases[0]["profiling_index"], Value::Null);
    assert_eq!(phases[1]["profiling_index"].as_u64(), Some(0));
}

/// The actual graph producer's manifest windows must come from the phase
/// lifecycle's RETURN-DRAIN bound, never issuance closure: with the mock's
/// flat 250 ms service time, a phase's manifest span must enclose its raw
/// records' span (the phase starts before its first send; the drain
/// completes no earlier than the last return). An issuance-closure window
/// would end the phase at its last send — a full service time before the
/// last return — falling well short of the records' span. And because spans
/// are origin-invariant, the rebase is pinned separately: every manifest date
/// must fall inside the run's wall-clock window (an omitted rebase lands a
/// full monotonic origin away; a double one clamps toward zero). The exact
/// rebase arithmetic and the summarization window are covered at the
/// producer seam in `compose_sidecars::tests`.
#[tokio::test]
async fn test_graph_phase_manifest_windows_enclose_records_via_return_drain() {
    let wall_start_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as i64;
    let harness = AIPerfHarness::new_with(tuned_mock_config(SLOW_MOCK_TTFT_MS, 0.0)).await;
    let result = replay_with_warmup_run(&harness, "graph", 3, 3, 2, None);
    let wall_end_ns = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .unwrap()
        .as_nanos() as i64;
    let manifest = result.artifacts.read_json_file("**/phase_manifest.json");
    let phases = manifest["phases"].as_array().expect("phases array");
    assert_eq!(phases.len(), 2, "{manifest}");
    let raw = result.artifacts.raw_records();
    for (entry, name) in [(&phases[0], "warmup"), (&phases[1], "profiling")] {
        let phase_start = entry["start_ns"].as_i64().expect("lifecycle start");
        let phase_end = entry["end_ns"].as_i64().expect("lifecycle end");
        let rows: Vec<&Value> = raw
            .iter()
            .filter(|rec| rec["metadata"]["phase_name"].as_str() == Some(name))
            .collect();
        assert!(!rows.is_empty(), "{name} rows missing: {raw:?}");
        let mut records_start = i64::MAX;
        let mut records_end = i64::MIN;
        for rec in &rows {
            records_start = records_start.min(
                rec["metadata"]["request_start_monotonic_ns"]
                    .as_i64()
                    .unwrap_or_else(|| panic!("request start missing: {rec}")),
            );
            records_end = records_end.max(
                rec["metadata"]["request_end_monotonic_ns"]
                    .as_i64()
                    .unwrap_or_else(|| panic!("request end missing: {rec}")),
            );
        }
        let phase_span = phase_end - phase_start;
        let records_span = records_end - records_start;
        assert!(
            phase_span >= records_span - 100_000_000,
            "{name}: lifecycle window span {phase_span}ns must enclose its \
             records' span {records_span}ns — issuance closure would fall a \
             full service time short"
        );
        // Spans are origin-invariant, so the rebase itself is pinned
        // separately: manifest dates are wall-clock epoch ns dated through
        // the run's UTC origin exactly once — an omitted rebase would land
        // them a full monotonic origin away and a double one would clamp
        // them toward zero, both far outside the run's wall-clock window.
        assert!(
            wall_start_ns <= phase_start && phase_end <= wall_end_ns,
            "{name}: manifest dates [{phase_start}, {phase_end}] must fall \
             within the run's wall-clock window [{wall_start_ns}, \
             {wall_end_ns}]"
        );
    }
    // Phase order on the shared origin: profiling cannot precede warmup.
    assert!(
        phases[1]["start_ns"].as_i64() >= phases[0]["start_ns"].as_i64(),
        "{manifest}"
    );
}

/// A profiling-only graph run starts a single concrete phase, and the
/// oracle's phase-results model has no entry for a lone phase — so neither
/// `phases/<name>/` exports nor `phase_manifest.json` may appear.
#[tokio::test]
async fn test_graph_single_started_phase_writes_no_phase_bundle() {
    let harness = AIPerfHarness::new().await;
    let fixture = tempfile::tempdir().expect("profiling-only fixture tempdir");
    let trace_dir = fixture.path().join("traces");
    fs::create_dir(&trace_dir).expect("create WEKA trace directory");
    fs::write(
        trace_dir.join("lane-a.json"),
        serde_json::to_vec(&trace("lane-a", "local", vec![turn_at(0.0, &[1], 8)]))
            .expect("serialize WEKA trace"),
    )
    .expect("write WEKA trace");
    let config = fixture.path().join("benchmark.yaml");
    fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: test-model\n\
             \x20 endpoint:\n\
             \x20   url: {}\n\
             \x20   type: chat\n\
             \x20   streaming: true\n\
             \x20 trajectoryStartMinRatio: 0.25\n\
             \x20 trajectoryStartMaxRatio: 0.25\n\
             \x20 dataset:\n\
             \x20   type: file\n\
             \x20   path: {}\n\
             \x20   format: weka_trace\n\
             \x20 phases:\n\
             \x20   - name: profiling\n\
             \x20     type: concurrency\n\
             \x20     concurrency: 1\n\
             \x20     requests: 2\n\
             \x20 artifacts:\n\
             \x20   records: [jsonl]\n\
             \x20   raw: true\n",
            harness.mock.url,
            trace_dir.display(),
        ),
    )
    .expect("write profiling-only config");
    let result = harness.run_timeout(
        &format!(
            "--config {} --replay-engine graph --export-level raw --ui none",
            config.display()
        ),
        300,
    );
    assert!(
        result.success(),
        "profiling-only replay failed: {}",
        phase_run_diagnostic(&result)
    );
    assert!(
        result
            .artifacts
            .find_file("**/phase_manifest.json")
            .is_none(),
        "a single concrete phase must not write phase_manifest.json: {:?}",
        result.artifacts.dir
    );
    assert!(
        result.artifacts.find_file("phases/**").is_none(),
        "a single concrete phase must not write per-phase exports: {:?}",
        result.artifacts.dir
    );
}

/// Write a WEKA graph replay fixture and config with an arbitrary phases
/// block, returning the live fixture dir (must outlive the run) and config.
fn write_weka_phases_fixture(
    mock_url: &str,
    turn_count: usize,
    phases_yaml: &str,
) -> (tempfile::TempDir, std::path::PathBuf) {
    let fixture = tempfile::tempdir().expect("phase-control fixture tempdir");
    let trace_dir = fixture.path().join("traces");
    fs::create_dir(&trace_dir).expect("create WEKA trace directory");
    for lane in ["lane-a", "lane-b"] {
        fs::write(
            trace_dir.join(format!("{lane}.json")),
            serde_json::to_vec(&trace(
                lane,
                "local",
                (0..turn_count)
                    .map(|index| {
                        let hashes = (1..=index as u64 + 1).collect::<Vec<_>>();
                        turn_at(index as f64, &hashes, 8)
                    })
                    .collect(),
            ))
            .expect("serialize WEKA trace"),
        )
        .expect("write WEKA trace");
    }
    let config = fixture.path().join("benchmark.yaml");
    fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: test-model\n\
             \x20 endpoint:\n\
             \x20   url: {mock_url}\n\
             \x20   type: chat\n\
             \x20   streaming: true\n\
             \x20 trajectoryStartMinRatio: 0.25\n\
             \x20 trajectoryStartMaxRatio: 0.25\n\
             \x20 dataset:\n\
             \x20   type: file\n\
             \x20   path: {}\n\
             \x20   format: weka_trace\n\
             \x20 phases:\n\
             {phases_yaml}\
             \x20 artifacts:\n\
             \x20   records: [jsonl]\n\
             \x20   raw: true\n",
            trace_dir.display(),
        ),
    )
    .expect("write phase-control config");
    (fixture, config)
}

/// Flat per-request service time for the slow-mock graph controls: long
/// enough that a phase's return drain is plainly distinguishable from its
/// issuance closure, short enough to keep the suite fast.
const SLOW_MOCK_TTFT_MS: f64 = 250.0;

/// Mock config for the SIGINT-gated graph phase controls: flat service time
/// for the fixture's small turns plus a per-token prefill model that makes
/// the cancellation fixture's ~25.6k-token hanging turn uncompletable within
/// any test window.
#[cfg(unix)]
fn cancellation_mock_config() -> MockServerConfig {
    let mut cfg = tuned_mock_config(SLOW_MOCK_TTFT_MS, 0.0);
    cfg.ttft_per_isl_token_ms = 4.0;
    cfg.request_capture_capacity = 16;
    cfg
}

/// Write the WEKA graph replay fixture for the SIGINT cancellation controls:
/// six turns per lane trace whose final turn carries a ~25.6k-token prompt, so
/// the mock's per-token prefill model holds that request's response for
/// ~100s — an order of magnitude past the gate helper's 20s hard deadline.
/// That makes the intended phase boundary STRUCTURAL rather than an assumed
/// signal-delivery latency: warmup completes (its primer and quota turns are
/// small), the first profiling request completes (the gate), but the second
/// profiling request cannot complete within the test's lifetime, so profiling
/// can never finish and the third configured phase can never start. A sender
/// stall inside the deadline changes nothing; a stall past it kills the child
/// and fails the test loudly rather than passing wrongly.
#[cfg(unix)]
fn write_weka_cancellation_fixture(
    mock_url: &str,
    phases_yaml: &str,
) -> (tempfile::TempDir, std::path::PathBuf) {
    /// Keep the ~100s prefill hold with 400 × 64 tokens at 4ms per token,
    /// without materializing a 102k-token prompt inside the 20s gate budget.
    const HANG_TURN_HASHES: u64 = 400;
    let fixture = tempfile::tempdir().expect("phase-control fixture tempdir");
    let trace_dir = fixture.path().join("traces");
    fs::create_dir(&trace_dir).expect("create WEKA trace directory");
    for lane in ["lane-a", "lane-b"] {
        let mut requests: Vec<Value> = (0..5)
            .map(|index| {
                let hashes = (1..=index as u64 + 1).collect::<Vec<_>>();
                turn_at(index as f64, &hashes, 8)
            })
            .collect();
        requests.push(turn_at(5.0, &(1..=HANG_TURN_HASHES).collect::<Vec<_>>(), 8));
        fs::write(
            trace_dir.join(format!("{lane}.json")),
            serde_json::to_vec(&trace(lane, "local", requests)).expect("serialize WEKA trace"),
        )
        .expect("write WEKA trace");
    }
    let config = fixture.path().join("benchmark.yaml");
    fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: test-model\n\
             \x20 endpoint:\n\
             \x20   url: {mock_url}\n\
             \x20   type: chat\n\
             \x20   streaming: true\n\
             \x20 trajectoryStartMinRatio: 0.25\n\
             \x20 trajectoryStartMaxRatio: 0.25\n\
             \x20 dataset:\n\
             \x20   type: file\n\
             \x20   path: {}\n\
             \x20   format: weka_trace\n\
             \x20 phases:\n\
             {phases_yaml}\
             \x20 artifacts:\n\
             \x20   records: [jsonl, csv, parquet]\n\
             \x20   export_outputs_json: true\n\
             \x20   raw: true\n",
            trace_dir.display(),
        ),
    )
    .expect("write phase-control config");
    (fixture, config)
}

/// The unique large request is admitted only after its predecessor returned
/// at concurrency one. Its response remains held beyond the test deadline,
/// so SIGINT cannot race with the preceding record's client-side completion.
/// Preserve the YAML's selected record formats and keep unrelated telemetry
/// scrapes from evicting inference requests from the bounded provider census.
#[cfg(unix)]
fn run_weka_graph_with_sigint(
    h: &AIPerfHarness,
    config: &Path,
    extra_env: &[(&str, &str)],
    on_shutdown_observed: impl FnOnce(&RunResult, Value, bool),
) -> RunResult {
    crate::e2e::test_ctrl_c_cancellation::run_with_shutdown_gate_when_observed(
        h,
        &format!(
            "--config {} --replay-engine graph --no-server-metrics --ui none",
            config.display()
        ),
        std::time::Duration::ZERO,
        1,
        0,
        false,
        crate::e2e::test_ctrl_c_cancellation::Shutdown::Interrupt,
        true,
        None,
        extra_env,
        || {
            h.mock.state.request_captures().iter().any(|capture| {
                capture.route == "/v1/chat/completions" && capture.body.len() > 64_000
            })
        },
        on_shutdown_observed,
    )
}

/// Warmup here runs ONE live lane: `warmup_requests_per_lane` bounds live
/// lanes to the phase concurrency (`build_pressure_recycle` sets
/// `session_limit = Some(concurrency)`), so concurrency 1 emits exactly one
/// lane's mandatory snapshot primer plus its two-request quota = 3 mock
/// responses. The fixture's hanging turn is profiling's SECOND request:
/// observing its admission proves the first profiling request returned.
/// Profiling can never complete and the third configured phase can never
/// start within the test's lifetime (the hold outlasts the helper's hard
/// deadline).
#[cfg(unix)]
fn run_cancelled_two_started_phases(
    h: &AIPerfHarness,
    extra_env: &[(&str, &str)],
    selector: &str,
    arm: &str,
    dimensions: Value,
) -> RunResult {
    let phases = "   - name: warmup\n     type: concurrency\n     concurrency: 1\n     warmup_requests_per_lane: 2\n   - name: profiling\n     type: concurrency\n     concurrency: 1\n     requests: 4\n   - name: profiling_b\n     kind: profiling\n     type: concurrency\n     concurrency: 1\n     requests: 50\n";
    let (_fixture, config) = write_weka_cancellation_fixture(&h.mock.url, phases);
    run_weka_graph_with_sigint(
        h,
        &config,
        extra_env,
        |result, shutdown, is_budget_exceeded| {
            result.retain_shutdown_proof(
                selector,
                arm,
                dimensions,
                &[("primary", h.mock.state.request_captures())],
                shutdown,
                is_budget_exceeded,
            );
        },
    )
}

/// Assert the cancelled two-of-three-phase bundle against the run's own raw
/// rows and per-phase metric exports, so the check holds in either retention
/// mode.
#[cfg(unix)]
fn assert_two_started_phase_bundle(result: &RunResult) {
    assert_eq!(
        result.exit_code,
        0,
        "cancelled run: {}",
        phase_run_diagnostic(result)
    );
    let manifest = result.artifacts.read_json_file("**/phase_manifest.json");
    let phases = manifest["phases"].as_array().expect("phases array");
    assert_eq!(
        phases.len(),
        2,
        "only actually started phases may appear: {manifest}"
    );
    let raw = result.artifacts.raw_records();
    let phase_rows = |name: &str| -> Vec<&Value> {
        raw.iter()
            .filter(|rec| rec["metadata"]["phase_name"].as_str() == Some(name))
            .collect()
    };
    // Whole-run cancellation is authoritative in the phase producer: once the
    // run-level latch is set, the orchestrator marks EVERY final phase
    // snapshot cancelled — including the warmup phase that completed before
    // the gate (`timing/src/phase/orchestrator.rs` run_all_entry). Asserting
    // `false` for the completed warmup would misstate that contract.
    let warmup = &phases[0];
    assert_eq!(warmup["phase_name"].as_str(), Some("warmup"), "{warmup}");
    assert_eq!(warmup["phase_index"].as_u64(), Some(0), "{warmup}");
    assert_eq!(warmup["was_cancelled"].as_bool(), Some(true), "{warmup}");
    assert_eq!(
        warmup["successful_request_count"].as_u64(),
        Some(3),
        "one live warmup lane emitted its primer plus two quota requests: {warmup}"
    );
    assert_eq!(phase_rows("warmup").len(), 3, "raw warmup rows");
    let profiling = &phases[1];
    assert_eq!(
        profiling["phase_name"].as_str(),
        Some("profiling"),
        "{profiling}"
    );
    assert_eq!(profiling["phase_index"].as_u64(), Some(1), "{profiling}");
    assert_eq!(
        profiling["was_cancelled"].as_bool(),
        Some(true),
        "the interrupted phase must report cancellation: {profiling}"
    );
    // Admission of the hanging second profiling request proves its predecessor
    // returned; only that predecessor can complete inside the test deadline.
    assert_eq!(
        profiling["successful_request_count"].as_u64(),
        Some(1),
        "exactly the gated first profiling response completed: {profiling}"
    );
    // Per-phase manifest counts and the referenced metric exports must agree
    // with the raw rows in either retention mode. Whether the signal
    // abandoned the hanging in-flight request before it produced a record is
    // a transport-timing detail, so the error split derives from this run's
    // own rows.
    for (entry, name) in [(warmup, "warmup"), (profiling, "profiling")] {
        let rows = phase_rows(name);
        let failed = rows
            .iter()
            .filter(|rec| record_has_terminal_error(rec))
            .count();
        let succeeded = rows.len() - failed;
        assert_eq!(
            entry["successful_request_count"].as_u64(),
            Some(succeeded as u64),
            "{name} manifest successes vs raw rows: {entry} vs {rows:?}"
        );
        assert_eq!(
            entry["error_request_count"].as_u64(),
            Some(failed as u64),
            "{name} manifest errors vs raw rows: {entry} vs {rows:?}"
        );
        let phase_json = result
            .artifacts
            .read_json_file(entry["metrics_json"].as_str().expect("metrics_json"));
        assert_eq!(
            phase_json["request_count"]["avg"].as_f64(),
            Some(succeeded as f64),
            "{name} metrics json request_count: {phase_json}"
        );
        assert_phase_error_metrics(&phase_json, failed);
        let csv = std::fs::read_to_string(
            result
                .artifacts
                .dir
                .join(entry["metrics_csv"].as_str().expect("metrics_csv")),
        )
        .expect("read phase metrics csv");
        let count_row = csv
            .lines()
            .find(|line| line.starts_with("Request Count"))
            .unwrap_or_else(|| panic!("Request Count row missing for {name}: {csv}"));
        assert!(
            count_row
                .split(',')
                .any(|cell| cell.trim().parse::<f64>().ok() == Some(succeeded as f64)),
            "{name} csv Request Count row must carry {succeeded}: {count_row}"
        );
    }
}

#[cfg(unix)]
fn cancellation_csv_fields(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut current = String::new();
    let mut quoted = false;
    let mut characters = line.chars().peekable();
    while let Some(character) = characters.next() {
        if quoted {
            if character == '"' {
                if characters.peek() == Some(&'"') {
                    current.push('"');
                    characters.next();
                } else {
                    quoted = false;
                }
            } else {
                current.push(character);
            }
        } else if character == '"' {
            quoted = true;
        } else if character == ',' {
            fields.push(std::mem::take(&mut current));
        } else {
            current.push(character);
        }
    }
    assert!(
        !quoted,
        "interrupted records CSV contains an incomplete row"
    );
    fields.push(current);
    fields
}

#[cfg(unix)]
#[derive(Clone, Debug, PartialEq)]
struct InterruptedArtifactRecord {
    phase_name: String,
    benchmark_phase: String,
    was_cancelled: bool,
    has_error: bool,
    input_length: Option<f64>,
    output_length: Option<f64>,
    start_ns: i64,
    end_ns: i64,
}

#[cfg(unix)]
fn interrupted_record_projection(
    metadata: &Value,
    input_length: Option<f64>,
    output_length: Option<f64>,
    has_error: bool,
) -> InterruptedArtifactRecord {
    InterruptedArtifactRecord {
        phase_name: metadata["phase_name"]
            .as_str()
            .expect("authored phase")
            .to_owned(),
        benchmark_phase: metadata["benchmark_phase"]
            .as_str()
            .expect("phase class")
            .to_owned(),
        was_cancelled: metadata["was_cancelled"]
            .as_bool()
            .expect("cancellation metadata"),
        has_error,
        input_length,
        output_length,
        start_ns: metadata["request_start_monotonic_ns"]
            .as_i64()
            .expect("original start"),
        end_ns: metadata["request_end_monotonic_ns"]
            .as_i64()
            .expect("original terminal"),
    }
}

#[test]
fn cancellation_observation_does_not_invent_terminal_failure() {
    let mut rows = Vec::new();
    for observed in [None, Some(0), Some(-7), Some(40)] {
        for terminal_error in [false, true] {
            let mut row = json!({
                "metadata": {
                    "phase_name": "profiling",
                    "benchmark_phase": "profiling",
                    "was_cancelled": observed.is_some(),
                    "cancellation_time_monotonic_ns": observed,
                    "request_start_monotonic_ns": 1,
                    "request_end_monotonic_ns": 2,
                },
                "status": 200,
            });
            if terminal_error {
                row["error"] = json!({"type": "NativeRequestError", "code": 500});
            }
            assert_eq!(record_has_terminal_error(&row), terminal_error);
            assert_eq!(
                row["metadata"]["cancellation_time_monotonic_ns"].as_i64(),
                observed
            );
            #[cfg(unix)]
            {
                let projection = interrupted_record_projection(
                    &row["metadata"],
                    None,
                    None,
                    record_has_terminal_error(&row),
                );
                assert_eq!(projection.was_cancelled, observed.is_some());
                assert_eq!(projection.has_error, terminal_error);
            }
            rows.push(row);
        }
    }
    assert_eq!(
        rows.iter()
            .filter(|row| record_has_terminal_error(row))
            .count(),
        4
    );
    assert_eq!(
        rows.iter()
            .filter(|row| row["metadata"]["was_cancelled"] == true)
            .count(),
        6,
        "cancellation observations are not the terminal-error population"
    );
    assert!(!record_has_terminal_error(&json!({
        "metadata": {"was_cancelled": true, "cancellation_time_monotonic_ns": 0},
        "error": null,
    })));
    assert!(record_has_terminal_error(&json!({
        "metadata": {"was_cancelled": true, "cancellation_time_monotonic_ns": 2},
        "error": {"type": "NativeRequestCancelled", "code": 499},
    })));
}

#[cfg(unix)]
#[test]
fn interrupted_artifact_projection_retains_terminal_error_presence() {
    let metadata = json!({
        "phase_name": "profiling", "benchmark_phase": "profiling", "was_cancelled": false,
        "request_start_monotonic_ns": 1, "request_end_monotonic_ns": 2,
    });
    let failed = interrupted_record_projection(&metadata, None, None, true);
    let succeeded = interrupted_record_projection(&metadata, None, None, false);
    assert!(!failed.was_cancelled);
    assert!(failed.has_error);
    assert_ne!(
        failed, succeeded,
        "a terminal error cannot be lost or added without changing the UUID projection"
    );
}

#[cfg(unix)]
fn assert_interrupted_record_artifacts(harness: &AIPerfHarness, result: &RunResult) {
    let captures = harness.mock.state.request_captures();
    let capture_census: Vec<_> = captures
        .iter()
        .map(|capture| {
            (
                capture.method.as_str(),
                capture.route.as_str(),
                capture.body.len(),
                capture
                    .header("x-request-id")
                    .and_then(|id| std::str::from_utf8(id).ok()),
            )
        })
        .collect();
    let raw = result.artifacts.raw_records();
    let raw_census: Vec<_> = raw
        .iter()
        .map(|row| {
            let metadata = &row["metadata"];
            (
                metadata["x_request_id"].as_str(),
                metadata["phase_name"].as_str(),
                metadata["benchmark_phase"].as_str(),
                metadata["is_prewarm"].as_bool(),
            )
        })
        .collect();
    let mut provider = BTreeMap::new();
    for capture in captures
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
    {
        let id = std::str::from_utf8(
            capture
                .header("x-request-id")
                .expect("actual provider UUID"),
        )
        .expect("provider UUID is UTF-8")
        .to_owned();
        assert!(!id.is_empty());
        assert!(
            provider.insert(id, capture.body.len() > 64_000).is_none(),
            "duplicate provider UUID"
        );
    }
    assert_eq!(
        provider.values().filter(|held| !**held).count(),
        4,
        "three warmup requests and the completed profiling predecessor; \
         capture (method, route, bytes, UUID) census: {capture_census:?}; \
         raw (UUID, authored phase, phase class, prewarm) census: {raw_census:?}"
    );
    assert_eq!(
        provider.values().filter(|held| **held).count(),
        1,
        "one held profiling request; \
         capture (method, route, bytes, UUID) census: {capture_census:?}; \
         raw (UUID, authored phase, phase class, prewarm) census: {raw_census:?}"
    );

    let raw_by_id = records_by_request_id(&raw, "interrupted raw");
    for id in raw_by_id.keys() {
        assert!(
            provider.contains_key(*id),
            "exported UUID was never received by the provider: {id}"
        );
    }
    for (id, held) in &provider {
        if *held {
            if let Some(row) = raw_by_id.get(id.as_str()) {
                assert!(
                    record_has_terminal_error(row),
                    "held request cannot become success: {row}"
                );
            }
        } else {
            let row = raw_by_id
                .get(id.as_str())
                .expect("every completed provider UUID reaches raw output");
            assert!(
                !record_has_terminal_error(row),
                "completed predecessor failed: {row}"
            );
        }
    }

    let outputs = result.artifacts.read_json_file("**/outputs.json");
    assert_eq!(outputs["schema_version"], "1.1");
    let mut canonical = BTreeMap::new();
    let mut displayed = BTreeMap::new();
    for (partition, phase) in [("warmup", "warmup"), ("data", "profiling")] {
        for row in outputs[partition]
            .as_array()
            .expect("finalized outputs array")
        {
            let id = row["x_request_id"].as_str().expect("outputs UUID");
            let raw = raw_by_id
                .get(id)
                .expect("outputs UUID joins original raw metadata");
            let projection = interrupted_record_projection(
                &raw["metadata"],
                row["metrics"]["input_sequence_length"].as_f64(),
                row["metrics"]["output_sequence_length"].as_f64(),
                record_has_terminal_error(raw),
            );
            assert_eq!(row["benchmark_phase"], phase);
            assert_eq!(projection.benchmark_phase, phase);
            assert_eq!(
                projection.phase_name, phase,
                "unstarted phases cannot acquire rows"
            );
            assert_eq!(
                row["request_start_monotonic_ns"].as_i64(),
                Some(projection.start_ns)
            );
            assert_eq!(
                row["request_end_monotonic_ns"].as_i64(),
                Some(projection.end_ns)
            );
            if !provider[id] && raw["metadata"]["is_prewarm"] != true {
                for length in [projection.input_length, projection.output_length] {
                    assert!(
                        length.is_some_and(|length| length.is_finite() && length > 0.0),
                        "completed UUID lacks finalized counts: {id}"
                    );
                }
                assert!(
                    !row["response_text"]
                        .as_str()
                        .expect("completed response")
                        .is_empty()
                );
            }
            // JSONL/CSV omit only metricless, error-free rows; outputs and Parquet
            // retain them. In particular a prewarm primer must not be invented
            // as a missing successful record or silently dropped from every plane.
            if !row["metrics"]
                .as_object()
                .expect("output metrics")
                .is_empty()
                || projection.has_error
            {
                assert!(
                    displayed
                        .insert(id.to_owned(), projection.clone())
                        .is_none(),
                    "duplicate display UUID"
                );
            } else {
                assert_eq!(
                    raw["metadata"]["is_prewarm"], true,
                    "only the fixture's metricless primer may be filtered"
                );
                assert_eq!(projection.input_length, None);
                assert_eq!(projection.output_length, None);
            }
            assert!(
                canonical.insert(id.to_owned(), projection).is_none(),
                "duplicate outputs UUID"
            );
        }
    }
    assert!(
        canonical
            .keys()
            .map(String::as_str)
            .eq(raw_by_id.keys().copied()),
        "outputs must retain the exact raw UUID population"
    );
    assert!(
        !displayed.is_empty(),
        "interruption proof cannot pass with zero records"
    );
    let jsonl = result.artifacts.jsonl();
    let mut jsonl_rows = BTreeMap::new();
    for (id, row) in records_by_request_id(&jsonl, "interrupted JSONL") {
        assert!(
            jsonl_rows
                .insert(
                    id.to_owned(),
                    interrupted_record_projection(
                        &row["metadata"],
                        row["metrics"]["input_sequence_length"]["value"].as_f64(),
                        row["metrics"]["output_sequence_length"]["value"].as_f64(),
                        !row["error"].is_null(),
                    )
                )
                .is_none()
        );
    }
    assert_eq!(
        jsonl_rows, displayed,
        "JSONL must finish the exact eligible UUID/count/status rows"
    );

    let csv = fs::read_to_string(
        result
            .artifacts
            .find_file("**/profile_export_records.csv")
            .expect("interrupted records CSV"),
    )
    .unwrap();
    let mut lines = csv.lines();
    let headers = cancellation_csv_fields(lines.next().expect("CSV header"));
    let column = |name: &str| {
        headers
            .iter()
            .position(|header| header == name)
            .expect("CSV column")
    };
    let mut csv_rows = BTreeMap::new();
    for line in lines.filter(|line| !line.is_empty()) {
        let row = cancellation_csv_fields(line);
        assert_eq!(row.len(), headers.len(), "complete CSV row");
        let number = |name| {
            let cell = &row[column(name)];
            (!cell.is_empty()).then(|| cell.parse::<f64>().expect("finite CSV length"))
        };
        let projection = InterruptedArtifactRecord {
            phase_name: row[column("phase_name")].clone(),
            benchmark_phase: row[column("benchmark_phase")].clone(),
            was_cancelled: row[column("was_cancelled")]
                .parse()
                .expect("CSV cancellation bool"),
            has_error: !row[column("error_type")].is_empty(),
            input_length: number("Input Sequence Length (tokens)"),
            output_length: number("Output Sequence Length (tokens)"),
            start_ns: row[column("request_start_monotonic_ns")].parse().unwrap(),
            end_ns: row[column("request_end_monotonic_ns")].parse().unwrap(),
        };
        assert!(
            csv_rows
                .insert(row[column("x_request_id")].clone(), projection)
                .is_none(),
            "duplicate CSV UUID"
        );
    }
    assert_eq!(csv_rows, displayed, "CSV UUID/count/status/terminal join");

    let parquet = fs::File::open(
        result
            .artifacts
            .find_file("**/profile_export.parquet")
            .expect("interrupted Parquet"),
    )
    .unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(parquet)
        .expect("finalized Parquet footer")
        .build()
        .unwrap();
    let mut parquet_rows = BTreeMap::new();
    for batch in reader {
        let batch = batch.expect("complete Parquet row group");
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
        let timestamps = |name| {
            batch
                .column_by_name(name)
                .unwrap()
                .as_any()
                .downcast_ref::<Int64Array>()
                .unwrap()
        };
        let ids = strings("x_request_id");
        let phases = strings("phase_name");
        let classes = strings("benchmark_phase");
        let cancelled = batch
            .column_by_name("was_cancelled")
            .unwrap()
            .as_any()
            .downcast_ref::<BooleanArray>()
            .unwrap();
        let errors = strings("error_type");
        let inputs = numbers("input_sequence_length");
        let outputs = numbers("output_sequence_length");
        let starts = timestamps("request_start_monotonic_ns");
        let ends = timestamps("request_end_monotonic_ns");
        for index in 0..batch.num_rows() {
            assert!(
                !ids.is_null(index)
                    && !phases.is_null(index)
                    && !classes.is_null(index)
                    && !cancelled.is_null(index)
                    && !starts.is_null(index)
                    && !ends.is_null(index)
            );
            let projection = InterruptedArtifactRecord {
                phase_name: phases.value(index).to_owned(),
                benchmark_phase: classes.value(index).to_owned(),
                was_cancelled: cancelled.value(index),
                has_error: !errors.is_null(index),
                input_length: (!inputs.is_null(index)).then(|| inputs.value(index)),
                output_length: (!outputs.is_null(index)).then(|| outputs.value(index)),
                start_ns: starts.value(index),
                end_ns: ends.value(index),
            };
            assert!(
                parquet_rows
                    .insert(ids.value(index).to_owned(), projection)
                    .is_none(),
                "duplicate Parquet UUID"
            );
        }
    }
    assert_eq!(
        parquet_rows, canonical,
        "Parquet must retain every original UUID and finalized count/status/terminal"
    );
}

/// A SIGINT during warmup means the profiling phase never starts: one
/// concrete phase, so no bundle and no manifest. The fixture's hanging turn
/// sits inside the warmup quota pass, so warmup can never complete and the
/// second phase can never start within the test's lifetime — the boundary is
/// structural, not an assumed delivery latency.
#[cfg(unix)]
#[tokio::test]
async fn test_graph_phase_bundle_cancel_before_second_phase_writes_no_bundle() {
    let harness = AIPerfHarness::new_with(cancellation_mock_config()).await;
    let phases = "   - name: warmup\n     type: concurrency\n     concurrency: 1\n     warmup_requests_per_lane: 4\n   - name: profiling\n     type: concurrency\n     concurrency: 1\n     requests: 4\n";
    let (_fixture, config) = write_weka_cancellation_fixture(&harness.mock.url, phases);
    let result = run_weka_graph_with_sigint(&harness, &config, &[], |_, _, _| {});
    // Zero completed profile records, so this is the documented exception to
    // the 130/143 cancellation codes: docs/rust/reference/cli-exit-codes.md keeps
    // exit 1 with the `No profile results to export` diagnostic when a
    // cancellation left no partial report to keep.
    assert_eq!(
        result.exit_code,
        1,
        "cancelled run: {}",
        phase_run_diagnostic(&result)
    );
    // Pin the reason, not just the code: other zero-record finalizations also
    // exit 1, so the code alone would not prove this took the documented
    // cancellation exception.
    assert!(
        phase_run_diagnostic(&result).contains("No profile results to export"),
        "expected the zero-record cancellation diagnostic: {}",
        phase_run_diagnostic(&result)
    );
    assert!(
        result
            .artifacts
            .find_file("**/phase_manifest.json")
            .is_none(),
        "one concrete phase writes no manifest: {:?}",
        result.artifacts.dir
    );
    assert!(
        result.artifacts.find_file("phases/**").is_none(),
        "one concrete phase writes no per-phase exports: {:?}",
        result.artifacts.dir
    );
    let raw = result.artifacts.raw_records();
    assert!(!raw.is_empty(), "warmup records still stream out");
    assert!(
        raw.iter()
            .all(|rec| rec["metadata"]["phase_name"].as_str() == Some("warmup")),
        "only warmup records may exist: {raw:?}"
    );
}

/// Cancellation after two phases start (third configured but unstarted):
/// the bundle covers exactly the started phases with truthful cancellation.
#[cfg(unix)]
#[tokio::test]
async fn test_graph_phase_bundle_cancel_after_two_started_phases() {
    let harness = AIPerfHarness::new_with(cancellation_mock_config()).await;
    let result = run_cancelled_two_started_phases(
        &harness,
        &[],
        "e2e::test_weka_trace::test_graph_phase_bundle_cancel_after_two_started_phases",
        "cancel-after-two",
        json!({"capture_capacity": 16, "expected_small": 4, "expected_held": 1}),
    );
    assert_two_started_phase_bundle(&result);
    assert_interrupted_record_artifacts(&harness, &result);
}

/// Exact-fold retains only terminal-error records while retain mode keeps
/// everything; the phase bundle reads the accumulator for counts and the
/// retained terminal errors for grouping, so both modes must agree with the
/// run's raw rows on the same cancelled scenario. Both modes are pinned
/// explicitly — `1` (also the default) and `0` — so the pair cannot drift
/// into exercising the ambient mode twice. The structural hold makes the
/// scenario deterministic (warmup 3/0, profiling exactly one success), so
/// the manifest content must be identical across modes modulo wall-clock
/// window dates. A held cancelled/error record may be retained. The artifact
/// oracle permits its absence but requires a terminal cancellation/error when
/// the held row is present. Phase counts and error groups are checked against
/// each run's actual raw rows. The separate writer-seam control
/// (`phase_export_error_groups_are_retention_mode_invariant`) additionally
/// verifies error-grouping retention equivalence.
#[cfg(unix)]
#[tokio::test]
async fn test_graph_phase_bundle_exact_fold_and_retain_agree() {
    let harness = AIPerfHarness::new_with(cancellation_mock_config()).await;
    let folded = run_cancelled_two_started_phases(
        &harness,
        &[("AIPERF_RUNTIME_EXACT_FOLD", "1")],
        "e2e::test_weka_trace::test_graph_phase_bundle_exact_fold_and_retain_agree",
        "exact-fold",
        json!({"exact_fold": "1", "capture_capacity": 16, "expected_small": 4, "expected_held": 1}),
    );
    assert_two_started_phase_bundle(&folded);
    assert_interrupted_record_artifacts(&harness, &folded);
    let harness = AIPerfHarness::new_with(cancellation_mock_config()).await;
    let retained = run_cancelled_two_started_phases(
        &harness,
        &[("AIPERF_RUNTIME_EXACT_FOLD", "0")],
        "e2e::test_weka_trace::test_graph_phase_bundle_exact_fold_and_retain_agree",
        "retain",
        json!({"exact_fold": "0", "capture_capacity": 16, "expected_small": 4, "expected_held": 1}),
    );
    assert_two_started_phase_bundle(&retained);
    assert_interrupted_record_artifacts(&harness, &retained);
    // Cross-mode: manifest content must be retention-mode invariant except
    // for the wall-clock window dates, which legitimately differ between
    // runs.
    let strip_dates = |manifest: &Value| -> Value {
        let mut phases = manifest["phases"].clone();
        for entry in phases.as_array_mut().expect("phases array") {
            let object = entry.as_object_mut().expect("phase entry object");
            object.remove("start_ns");
            object.remove("end_ns");
        }
        phases
    };
    assert_eq!(
        strip_dates(&folded.artifacts.read_json_file("**/phase_manifest.json")),
        strip_dates(&retained.artifacts.read_json_file("**/phase_manifest.json")),
        "phase manifest content must be retention-mode invariant"
    );
}

/// A blocked phase directory fails the run, but only after per-record
/// artifacts and the surviving sibling phase complete: the failed phase keeps
/// authoritative manifest counts without artifact paths, and the raw stream
/// stays complete. Both fold modes are pinned explicitly. The
/// `AIPERF_RUNTIME_EXACT_FOLD=0` arm is the non-vacuous deferral proof: on
/// the retain path the raw/records batch writer runs AFTER the phase writer
/// in the deferred tail (`execute_graph_native`), so those files exist only
/// because the saved phase error is re-raised after them. The default
/// exact-fold arm streams raw rows BEFORE the phase writer, so its raw
/// assertions would pass even without the deferral.
#[tokio::test]
async fn test_graph_phase_export_fault_defers_to_tail_and_fails_run() {
    for exact_fold in ["1", "0"] {
        let harness = AIPerfHarness::new().await;
        std::fs::create_dir(harness.artifact_path().join("phases")).expect("phases dir");
        std::fs::write(
            harness.artifact_path().join("phases/warmup"),
            "blocks export",
        )
        .expect("block the warmup phase directory");
        let phases = "   - name: warmup\n     type: concurrency\n     concurrency: 2\n     warmup_requests_per_lane: 3\n   - name: profiling\n     type: concurrency\n     concurrency: 2\n     requests: 2\n";
        let (_fixture, config) = write_weka_phases_fixture(&harness.mock.url, 3, phases);
        let result = harness.run_env(
            &format!(
                "--config {} --replay-engine graph --export-level raw --ui none",
                config.display()
            ),
            &[("AIPERF_RUNTIME_EXACT_FOLD", exact_fold)],
        );
        assert!(
            !result.success(),
            "exact_fold={exact_fold}: a phase export fault must fail the run: {}",
            phase_run_diagnostic(&result)
        );
        let output = format!("{}\n{}", result.stdout, result.stderr);
        assert!(
            output.contains("warmup"),
            "exact_fold={exact_fold}: the deferred phase fault names the failed phase: {}",
            phase_run_diagnostic(&result)
        );
        let manifest = result.artifacts.read_json_file("**/phase_manifest.json");
        let entries = manifest["phases"].as_array().expect("phases array");
        assert_eq!(entries.len(), 2, "exact_fold={exact_fold}: {manifest}");
        let warmup = &entries[0];
        assert_eq!(warmup["phase_name"].as_str(), Some("warmup"), "{warmup}");
        assert_eq!(
            warmup["successful_request_count"].as_u64(),
            Some(8),
            "exact_fold={exact_fold}: counts stay authoritative for the failed phase: {warmup}"
        );
        assert!(
            warmup.get("metrics_json").is_none() && warmup.get("metrics_csv").is_none(),
            "exact_fold={exact_fold}: failed writes never become manifest paths: {warmup}"
        );
        let profiling = &entries[1];
        let profiling_json = profiling["metrics_json"]
            .as_str()
            .expect("profiling metrics_json path");
        assert!(
            result.artifacts.dir.join(profiling_json).is_file(),
            "exact_fold={exact_fold}: the surviving sibling phase still writes: {profiling_json}"
        );
        // The per-record artifacts are complete before the saved fault
        // returns — on the retain arm this is what proves the deferral.
        assert_eq!(
            result.artifacts.jsonl().len(),
            10,
            "exact_fold={exact_fold}: records jsonl must be complete"
        );
        let raw = result.artifacts.raw_records();
        assert_eq!(
            raw.iter()
                .filter(|rec| rec["metadata"]["phase_name"].as_str() == Some("warmup"))
                .count(),
            8,
            "exact_fold={exact_fold}"
        );
        assert_eq!(
            raw.iter()
                .filter(|rec| rec["metadata"]["phase_name"].as_str() == Some("profiling"))
                .count(),
            2,
            "exact_fold={exact_fold}"
        );
    }
}

/// Under `first_turn_prefix`, a graph quota lane's post-`t*`
/// remainder continues the conversation its primer warmed, so its requests
/// go out under the primer's wire identity: the same `x-correlation-id`
/// header and a byte-identical first user message carrying the same
/// `[rid:...]` marker, with the primer's whole request a prefix of the
/// remainder's. A later recycle is a fresh root and must bust the cache with
/// its own identity and marker. Reads the raw request records, not unit-level
/// identity plumbing. A matching prefix is what a prefix-caching server needs
/// to hit; this run uses the mock and does not measure a KV hit.
#[tokio::test]
async fn test_graph_quota_continuation_reuses_the_primed_wire_identity() {
    let harness = AIPerfHarness::new().await;
    let fixture = tempfile::tempdir().expect("continuation fixture tempdir");
    let trace_dir = fixture.path().join("traces");
    fs::create_dir(&trace_dir).expect("create WEKA trace directory");
    for lane in ["lane-a", "lane-b"] {
        let requests = (0..4)
            .map(|index| {
                let hashes = (1..=index as u64 + 1).collect::<Vec<_>>();
                turn_at(index as f64, &hashes, 8)
            })
            .collect();
        fs::write(
            trace_dir.join(format!("{lane}.json")),
            serde_json::to_vec(&trace(lane, "local", requests)).expect("serialize WEKA trace"),
        )
        .expect("write WEKA trace");
    }
    let config = fixture.path().join("benchmark.yaml");
    fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\n\
             benchmark:\n\
             \x20 model: test-model\n\
             \x20 endpoint:\n\
             \x20   url: {}\n\
             \x20   type: chat\n\
             \x20   streaming: true\n\
             \x20 trajectoryStartMinRatio: 0.25\n\
             \x20 trajectoryStartMaxRatio: 0.25\n\
             \x20 dataset:\n\
             \x20   type: file\n\
             \x20   path: {}\n\
             \x20   format: weka_trace\n\
             \x20 phases:\n\
             \x20   - name: warmup\n\
             \x20     type: concurrency\n\
             \x20     concurrency: 1\n\
             \x20     warmup_requests_per_lane: 5\n\
             \x20   - name: profiling\n\
             \x20     type: concurrency\n\
             \x20     concurrency: 1\n\
             \x20     requests: 1\n\
             \x20 artifacts:\n\
             \x20   records: [jsonl]\n\
             \x20   raw: true\n",
            harness.mock.url,
            trace_dir.display(),
        ),
    )
    .expect("write continuation config");
    let result = harness.run_timeout(
        &format!(
            "--config {} --replay-engine graph --cache-bust first_turn_prefix --random-seed 42 \
             --tokenizer builtin --export-level raw --ui none",
            config.display()
        ),
        300,
    );
    assert!(result.success(), "{}", phase_run_diagnostic(&result));
    let mut warmup: Vec<Value> = result
        .artifacts
        .raw_records()
        .into_iter()
        .filter(|record| record["metadata"]["phase_kind"] == "warmup")
        .collect();
    // One sequential lane: primer, the three-turn remainder, then a fresh root.
    warmup.sort_by_key(|record| record["metadata"]["request_start_ns"].as_u64());
    assert_eq!(warmup.len(), 6, "{warmup:?}");
    let trace_of = |record: &Value| {
        record["metadata"]["conversation_id"]
            .as_str()
            .expect("trace id")
            .to_owned()
    };
    let wire_id = |record: &Value| {
        record["request_headers"]["x-correlation-id"]
            .as_str()
            .expect("x-correlation-id header")
            .to_owned()
    };
    let messages = |record: &Value| {
        record["payload"]["messages"]
            .as_array()
            .expect("chat messages")
            .clone()
    };
    let first_user = |record: &Value| {
        let first = messages(record)[0].clone();
        assert_eq!(first["role"], "user", "{record}");
        first["content"]
            .as_str()
            .expect("first user message")
            .to_owned()
    };
    let marker = |record: &Value| {
        let content = first_user(record);
        assert!(content.starts_with("[rid:"), "{content:?}");
        content[..content.find("]\n\n").expect("marker terminator") + 3].to_owned()
    };
    let primer = &warmup[0];
    let template = |record: &Value| trace_of(record).split("::").next().unwrap().to_owned();
    let remainder: Vec<&Value> = warmup[1..]
        .iter()
        .take_while(|record| template(record) == template(primer))
        .collect();
    assert_eq!(remainder.len(), 3, "{warmup:?}");
    assert_eq!(primer["metadata"]["turn_index"], 0);
    assert_eq!(wire_id(primer), trace_of(primer));
    for record in &remainder {
        // A distinct trace id for admission and reports ...
        assert_ne!(trace_of(record), trace_of(primer), "{record}");
        // ... sent under the primer's identity, marker and prompt prefix.
        assert_eq!(wire_id(record), wire_id(primer), "{record}");
        assert_eq!(marker(record), marker(primer), "{record}");
        assert_eq!(first_user(record), first_user(primer), "{record}");
    }
    let primer_messages = messages(primer);
    assert_eq!(
        messages(remainder[0])[..primer_messages.len()],
        primer_messages[..],
        "the primer's request must be a prefix of the continuation's"
    );
    let fresh = &warmup[1 + remainder.len()];
    assert_ne!(template(fresh), template(primer), "{warmup:?}");
    assert_eq!(wire_id(fresh), trace_of(fresh));
    assert_ne!(wire_id(fresh), wire_id(primer));
    assert_ne!(
        marker(fresh),
        marker(primer),
        "a fresh recycle must bust the cache"
    );
}

/// The per-lane warmup request quota is additive to each live lane's mandatory
/// snapshot primer and cannot consume the subsequent profiling request budget.
///
/// Both arms resume profiling at the same deferred turn: after its primed
/// remainder, a graph lane recycles onto a fresh full trajectory from turn 0,
/// as the oracle's `_dispatch_recycled_on_lane` does.
#[tokio::test]
async fn test_warmup_requests_per_lane_adds_to_primers_without_touching_profiling() {
    let harness = AIPerfHarness::new().await;
    assert_warmup_budget_records(replay_with_warmup_budget(&harness), 1, true);
}

#[tokio::test]
async fn test_default_replay_engine_uses_trajectory_warmup() {
    let harness = AIPerfHarness::new().await;
    assert_warmup_budget_records(replay_with_warmup_budget_arm(&harness, ""), 1, false);
}

#[tokio::test]
async fn test_warmup_requests_per_lane_trajectory_defers_mid_graph() {
    let harness = AIPerfHarness::new().await;
    assert_warmup_budget_records(
        replay_with_warmup_budget_arm(&harness, "trajectory"),
        1,
        false,
    );
}

#[tokio::test]
async fn test_trajectory_quota_preserves_live_history_after_deferred_turn() {
    let harness = AIPerfHarness::new().await;
    let raw = replay_with_warmup_case(&harness, "trajectory", 4, 4, 4);
    let warmup: Vec<_> = raw
        .iter()
        .filter(|record| record["metadata"]["phase_kind"] == "warmup")
        .collect();
    assert_eq!(warmup.len(), 10);
    assert!(
        warmup
            .iter()
            .all(|row| row["payload"]["max_completion_tokens"] == 1
                && row["metadata"].get("phase_name").is_none()
                && row["metadata"].get("phase_index").is_none())
    );
    let profiling = raw
        .iter()
        .filter(|record| record["metadata"]["phase_kind"] == "profiling")
        .collect::<Vec<_>>();
    assert_eq!(profiling.len(), 4);
    // Lane admission order is not a contract: the global request cap and the
    // independent per-lane deadlines let a lane recycle (new correlation id,
    // turn 0) before its sibling's delayed turn is admitted, so the profiling
    // set may span more than two correlation ids. Every continuation retains
    // its recorded source window, never live generated replies.
    let observed: Vec<(String, u64)> = profiling
        .iter()
        .map(|record| {
            (
                meta_str(record, "x_correlation_id"),
                meta_u64(record, "turn_index"),
            )
        })
        .collect();
    let mut lanes: HashMap<String, Vec<u64>> = HashMap::new();
    let mut carried_continuations = 0;
    for record in &profiling {
        assert_eq!(record["metadata"]["phase_name"], "profiling");
        assert_eq!(record["metadata"]["phase_index"], 1);
        assert_eq!(
            record["payload"]["max_completion_tokens"], 8,
            "profiling must restore the authored output cap; observed {observed:?}"
        );
        let turn = meta_u64(record, "turn_index");
        lanes
            .entry(meta_str(record, "x_correlation_id"))
            .or_default()
            .push(turn);
        let messages = record["payload"]["messages"].as_array().unwrap();
        // Each fixture turn appends one complete user block. The recorded
        // input program must not chain the mock's generated assistant replies.
        assert_eq!(messages.len() as u64, turn + 1, "{observed:?}");
        assert!(messages.iter().all(|message| message["role"] == "user"));
        for earlier in &raw {
            if earlier["metadata"]["x_correlation_id"] != record["metadata"]["x_correlation_id"] {
                continue;
            }
            let earlier_turn = meta_u64(earlier, "turn_index");
            if earlier["metadata"]["phase_kind"] == "warmup" {
                assert!(earlier_turn < turn, "warmup cursor replayed: {observed:?}");
                carried_continuations += 1;
            }
            if earlier_turn < turn {
                let prefix = earlier["payload"]["messages"].as_array().unwrap();
                assert!(
                    messages.starts_with(prefix),
                    "source history changed: {observed:?}"
                );
            }
        }
    }
    assert!(
        carried_continuations > 0,
        "no live tree crossed the phase boundary"
    );
    for (lane, turns) in &mut lanes {
        turns.sort_unstable();
        let unique = turns.len();
        turns.dedup();
        assert_eq!(
            turns.len(),
            unique,
            "lane {lane} repeated a turn; observed {observed:?}"
        );
    }
}

fn assert_warmup_budget_records(
    raw: Vec<Value>,
    deferred_turn_index: u64,
    has_authored_warmup: bool,
) {
    const LIVE_LANES: usize = 2;
    const WARMUP_REQUESTS_PER_LANE: usize = 3;
    const PROFILING_REQUESTS: usize = 2;
    // The trajectory engine's synthetic warmup intentionally has no authored phase name.
    let warmup: Vec<&Value> = raw
        .iter()
        .filter(|record| record["metadata"]["phase_kind"] == "warmup")
        .collect();
    let profiling: Vec<&Value> = raw
        .iter()
        .filter(|record| record["metadata"]["phase_kind"] == "profiling")
        .collect();

    assert_eq!(
        warmup.len(),
        LIVE_LANES * (1 + WARMUP_REQUESTS_PER_LANE),
        "each lane must emit its mandatory primer plus three turns, stopping mid-recycle"
    );
    assert_eq!(
        profiling.len(),
        PROFILING_REQUESTS,
        "the warmup quota must not consume profiling requests"
    );
    for record in &warmup {
        if has_authored_warmup {
            assert_eq!(record["metadata"]["phase_name"], "warmup");
            assert_eq!(record["metadata"]["phase_index"], 0);
        } else {
            assert!(record["metadata"].get("phase_name").is_none());
            assert!(record["metadata"].get("phase_index").is_none());
        }
    }
    assert!(
        profiling.iter().all(|record| {
            record["metadata"]["turn_index"].as_u64() == Some(deferred_turn_index)
        }),
        "profiling must begin with the quota-deferred turn on each lane; observed {:?}",
        profiling
            .iter()
            .map(|record| (
                &record["metadata"]["turn_index"],
                &record["metadata"]["x_correlation_id"]
            ))
            .collect::<Vec<_>>()
    );
    assert!(
        profiling
            .iter()
            .all(|record| record["payload"]["max_completion_tokens"] == 8),
        "deferred profiling turns must retain the authored output cap"
    );
    assert!(
        warmup.iter().all(|record| {
            record["metadata"]["phase_kind"] == "warmup"
                && (has_authored_warmup || record["payload"]["max_completion_tokens"] == 1)
        }),
        "warmup records must retain provenance and the trajectory primer cap"
    );
    assert!(
        profiling.iter().all(|record| {
            record["metadata"]["phase_kind"] == "profiling"
                && record["metadata"]["phase_name"] == "profiling"
                && record["metadata"]["phase_index"] == 1
        }),
        "profiling records must retain authored profiling provenance"
    );
}

fn graph_source_identity(correlation: &str) -> (String, u64) {
    let (stem, suffix) = correlation
        .rsplit_once("::instance-")
        .unwrap_or_else(|| panic!("missing source instance suffix: {correlation}"));
    let ordinal = suffix
        .split(':')
        .next()
        .and_then(|digits| digits.parse::<u64>().ok())
        .unwrap_or_else(|| panic!("invalid source instance ordinal: {correlation}"));
    (format!("{stem}::instance-{ordinal}"), ordinal)
}

/// Report admissions restart per phase while live resumes retain source/cache identity.
#[tokio::test]
async fn test_graph_path_report_numbers_restart_per_phase_without_changing_source_identity() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 8,
        no_tokenizer: true,
        request_capture_capacity: 128,
        ..Default::default()
    })
    .await;
    let result = replay_with_warmup_run(
        &harness,
        "graph",
        3,
        3,
        2,
        Some(
            "e2e::test_weka_trace::test_graph_path_report_numbers_restart_per_phase_without_changing_source_identity",
        ),
    );
    let raw = result.artifacts.raw_records();
    assert_warmup_budget_records(raw.clone(), 1, true);
    let mut source_ordinals = HashMap::new();
    let mut source_by_ordinal = HashMap::new();
    let mut report_by_admission = HashMap::new();
    let mut admission_by_report = HashMap::new();
    let mut phases = [
        std::collections::BTreeSet::new(),
        std::collections::BTreeSet::new(),
    ];
    for record in &raw {
        let (instance, source_ordinal) =
            graph_source_identity(&meta_str(record, "x_correlation_id"));
        if let Some(previous) = source_ordinals.insert(instance.clone(), source_ordinal) {
            assert_eq!(previous, source_ordinal);
        }
        if let Some(previous) = source_by_ordinal.insert(source_ordinal, instance.clone()) {
            assert_eq!(previous, instance, "source instances remain distinct");
        }
        let phase = meta_u64(record, "phase_index");
        assert!(phase < 2);
        let report = meta_u64(record, "session_num");
        let admission = (phase, instance.clone());
        if let Some(previous) = report_by_admission.insert(admission.clone(), report) {
            assert_eq!(
                previous, report,
                "all turns of one admission share its report number"
            );
        }
        if let Some(previous) = admission_by_report.insert((phase, report), admission.clone()) {
            assert_eq!(
                previous, admission,
                "report numbers identify one admission within their phase"
            );
        }
        phases[phase as usize].insert(instance);
    }
    assert_eq!(
        source_ordinals.len(),
        6,
        "the existing primer/recycle source population is unchanged"
    );
    assert_eq!(
        report_by_admission.len(),
        8,
        "six warmup admissions plus two live resumes"
    );
    let resumed: Vec<_> = phases[0].intersection(&phases[1]).collect();
    assert_eq!(resumed.len(), 2);
    for phase_index in 0..2 {
        let first_report = report_by_admission
            .iter()
            .filter(|((phase, _), _)| *phase == phase_index)
            .map(|(_, report)| *report)
            .min()
            .unwrap();
        assert_eq!(
            first_report, 0,
            "report numbering starts at zero within each phase"
        );
    }
}

#[tokio::test]
async fn graph_runwide_reports_preserve_multiphase_three_group_two_url_routes() {
    let server_config = || aiperf_mock_server::config::MockServerConfig {
        ttft: 1.0,
        itl: 0.0,
        ttft_jitter_cv: 0.0,
        itl_jitter_cv: 0.0,
        no_tokenizer: true,
        request_capture_capacity: 128,
        ..Default::default()
    };
    let harness = AIPerfHarness::new_with(server_config()).await;
    let second = AIPerfHarness::new_with(server_config()).await;
    let traces = harness.artifact_dir.path().join("report-source-traces");
    fs::create_dir(&traces).unwrap();
    for lane in 0..3 {
        fs::write(
            traces.join(format!("lane-{lane}.json")),
            serde_json::to_vec(&trace(
                &format!("lane-{lane}"),
                "local",
                (0..3)
                    .map(|turn| turn_at(turn as f64, &(1..=turn as u64 + 1).collect::<Vec<_>>(), 8))
                    .collect(),
            ))
            .unwrap(),
        )
        .unwrap();
    }
    let config = harness.artifact_dir.path().join("report-admissions.yaml");
    fs::write(
        &config,
        format!(
            r#"schemaVersion: "2.0"
benchmark:
  model: test-model
  endpoint:
    urls: ["{}", "{}"]
    type: chat
    streaming: true
  trajectoryStartMinRatio: 0.25
  trajectoryStartMaxRatio: 0.25
  dataset:
    type: file
    path: "{}"
    format: weka_trace
  phases:
    - name: warmup
      type: concurrency
      concurrency: 3
      warmup_requests_per_lane: 1
    - name: profiling
      type: concurrency
      concurrency: 3
      sessions: 6
  artifacts:
    records: [jsonl]
    raw: true
"#,
            harness.mock.url,
            second.mock.url,
            traces.display()
        ),
    )
    .unwrap();
    let result = harness.run_timeout(
        &format!(
            "--config {} --replay-engine graph --worker-groups 3 --max-workers 3 \
         --dispatch independent --tokenizer builtin --random-seed 7 --ui none",
            config.display(),
        ),
        180,
    );
    result.retain_proof(
        "e2e::test_weka_trace::graph_runwide_reports_preserve_multiphase_three_group_two_url_routes",
        "three-groups-two-urls",
        json!({"worker_groups": 3, "url_count": 2}),
        &[
            ("primary", harness.mock.state.request_captures()),
            ("secondary", second.mock.state.request_captures()),
        ],
    );
    assert!(result.success(), "{}", phase_run_diagnostic(&result));
    let raw = result.artifacts.raw_records();
    let records = result.artifacts.jsonl();
    assert_eq!(
        raw.len(),
        18,
        "three lanes each retain two warmup nodes, resume one continuation node, \
         and execute a fresh three-node trajectory"
    );
    assert_eq!(records.len(), raw.len());
    let raw_ids: HashSet<_> = raw
        .iter()
        .map(|row| meta_str(row, "x_request_id"))
        .collect();
    let record_ids: HashSet<_> = records
        .iter()
        .map(|row| meta_str(row, "x_request_id"))
        .collect();
    assert_eq!(raw_ids.len(), raw.len());
    assert_eq!(record_ids.len(), records.len());
    assert_eq!(raw_ids, record_ids);
    let processed_by_id: HashMap<_, _> = records
        .iter()
        .map(|row| (meta_str(row, "x_request_id"), row))
        .collect();
    for row in &raw {
        let id = meta_str(row, "x_request_id");
        let processed = processed_by_id[&id];
        for key in [
            "session_num",
            "phase_index",
            "phase_name",
            "phase_kind",
            "x_correlation_id",
            "conversation_id",
        ] {
            assert_eq!(
                processed["metadata"].get(key),
                row["metadata"].get(key),
                "matching {key} for {id}"
            );
        }
    }
    let mut wire = HashMap::new();
    let mut arrivals = [0, 0];
    for (url, server) in [&harness.mock, &second.mock].into_iter().enumerate() {
        for capture in server
            .state
            .request_captures()
            .into_iter()
            .filter(|capture| capture.route == "/v1/chat/completions")
        {
            let id = std::str::from_utf8(capture.header("x-request-id").unwrap())
                .unwrap()
                .to_owned();
            let correlation = std::str::from_utf8(capture.header("x-correlation-id").unwrap())
                .unwrap()
                .to_owned();
            assert!(wire.insert(id, (url, correlation)).is_none());
            arrivals[url] += 1;
        }
    }
    assert!(
        arrivals.iter().all(|count| *count > 0),
        "both URL routes must be exercised"
    );
    assert_eq!(wire.keys().cloned().collect::<HashSet<_>>(), raw_ids);
    let mut owner_by_report = HashMap::new();
    let mut report_by_owner = HashMap::new();
    let mut report_phases = HashMap::<u64, std::collections::BTreeSet<u64>>::new();
    let mut source_phases = HashMap::<String, std::collections::BTreeSet<u64>>::new();
    let mut group_phases = [[0, 0]; 3];
    let mut divergent_route = false;
    let mut profiling_routes = Vec::new();
    let mut continuations = 0;
    for row in &raw {
        assert!(row.get("error").is_none_or(Value::is_null), "{row:?}");
        let id = meta_str(row, "x_request_id");
        let correlation = meta_str(row, "x_correlation_id");
        let (source, source_ordinal) = graph_source_identity(&correlation);
        let (url, wire_correlation) = &wire[&id];
        // Raw correlation includes the flattened node of this trace's own
        // bookkeeping id. The HTTP header carries the trace's wire identity:
        // its own source instance, or, for a quota lane's post-`t*`
        // remainder, the primer instance whose session it continues
        // (`GraphTraceProgram::wire_identity`). A continuation stays
        // on its primer's lane template and worker group, under an earlier
        // instance ordinal.
        let (wire_source, wire_ordinal) = graph_source_identity(wire_correlation);
        if wire_source != source {
            let template = |identity: &str| identity.split("::").next().unwrap().to_owned();
            assert_eq!(
                template(&wire_source),
                template(&source),
                "a continuation keeps its primer's lane template"
            );
            assert!(
                wire_ordinal < source_ordinal && wire_ordinal % 3 == source_ordinal % 3,
                "a continuation reuses an earlier same-group primer identity: \
                 wire {wire_source} for trace {source}"
            );
            continuations += 1;
        }
        assert_eq!(
            *url as u64,
            wire_ordinal % 2,
            "routing uses the wire source identity, not report numbering"
        );
        let report = meta_u64(row, "session_num");
        let phase = meta_u64(row, "phase_index");
        assert!(phase < 2);
        let group = (source_ordinal % 3) as usize;
        assert_eq!(
            report % 3,
            group as u64,
            "worker-group report residues stay disjoint"
        );
        group_phases[group][phase as usize] += 1;
        source_phases
            .entry(source.clone())
            .or_default()
            .insert(phase);
        let owner = (phase, source);
        report_phases.entry(report).or_default().insert(phase);
        if let Some(previous) = owner_by_report.insert((phase, report), owner.clone()) {
            assert_eq!(
                previous, owner,
                "report numbers identify one admission within their phase"
            );
        }
        if let Some(previous) = report_by_owner.insert(owner, report) {
            assert_eq!(previous, report);
        }
        if phase == 1 {
            profiling_routes.push((report, source_ordinal, wire_ordinal, *url));
        }
        divergent_route |= phase == 1 && report % 2 != wire_ordinal % 2;
    }
    assert_eq!(group_phases, [[2, 4], [2, 4], [2, 4]]);
    assert_eq!(
        source_phases.len(),
        9,
        "six warmup admissions plus three fresh profiling instances"
    );
    assert_eq!(
        source_phases
            .values()
            .filter(|phases| phases.len() == 2)
            .count(),
        3
    );
    assert_eq!(
        report_by_owner.len(),
        12,
        "six warmup admissions plus six profiling admissions"
    );
    assert!(
        report_phases.values().any(|phases| phases.len() == 2),
        "fixture must exercise phase-local report-number reuse"
    );
    assert!(
        divergent_route,
        "fixture must distinguish source routing from report ordinal routing; \
         profiling (report, source, wire, url) tuples: {profiling_routes:?}"
    );
    assert!(
        continuations > 0,
        "fixture must exercise a quota-lane remainder sent under its primer's identity"
    );
}

/// The concatenated user text of a record's wire payload — the only place prefix
/// scoping is observable.
fn user_text(rec: &Value) -> String {
    rec["payload"]["messages"]
        .as_array()
        .expect("payload.messages array")
        .iter()
        .filter(|m| m["role"] == "user")
        .map(|m| match &m["content"] {
            Value::String(s) => s.clone(),
            Value::Array(parts) => parts
                .iter()
                .filter_map(|p| p["text"].as_str())
                .collect::<String>(),
            other => panic!("unexpected message content: {other}"),
        })
        .collect()
}

fn meta_str(rec: &Value, key: &str) -> String {
    rec["metadata"][key]
        .as_str()
        .unwrap_or_else(|| panic!("metadata.{key} missing/non-string: {}", rec["metadata"]))
        .to_string()
}

fn meta_u64(rec: &Value, key: &str) -> u64 {
    rec["metadata"][key]
        .as_u64()
        .unwrap_or_else(|| panic!("metadata.{key} missing/non-int: {}", rec["metadata"]))
}

/// Replay two traces whose `hash_ids` are identical and whose only difference is
/// `hash_id_scope`, and return the set of distinct rendered prompts for each.
///
/// This is the discriminating pair: under `"local"` the shared ids sit in two
/// separate per-trace namespaces and must render two different prompts; under
/// `"global"` they name the same blocks and must render one identical prompt. A
/// regression that collapses or ignores the scope fails exactly one half, so
/// neither half can pass for the wrong reason on its own.
fn distinct_prompts_for_scope(h: &AIPerfHarness, scope: &str) -> HashSet<String> {
    let (_guard, dir) = write_trace_dir(&[
        trace("trace_a", scope, vec![turn(&SHARED_HASHES, "end_turn")]),
        trace("trace_b", scope, vec![turn(&SHARED_HASHES, "end_turn")]),
    ]);
    let raw = replay(h, &dir, 2);
    assert_eq!(raw.len(), 2, "expected one record per trace: {}", raw.len());
    raw.iter().map(user_text).collect()
}

/// `hash_id_scope: "local"` keeps each trace's hash ids in its own namespace.
#[tokio::test]
async fn test_local_hash_scope_renders_distinct_prefixes_per_trace() {
    let h = AIPerfHarness::new().await;
    let prompts = distinct_prompts_for_scope(&h, "local");
    assert_eq!(
        prompts.len(),
        2,
        "two traces sharing hash_ids {SHARED_HASHES:?} under a local scope must render \
         different prefixes; got {} distinct prompt(s)",
        prompts.len()
    );
}

/// `hash_id_scope: "global"` puts every trace's hash ids in one namespace, so the
/// same ids must resolve to the same blocks.
#[tokio::test]
async fn test_global_hash_scope_shares_prefixes_across_traces() {
    let h = AIPerfHarness::new().await;
    let prompts = distinct_prompts_for_scope(&h, "global");
    assert_eq!(
        prompts.len(),
        1,
        "two traces sharing hash_ids {SHARED_HASHES:?} under a global scope must render \
         the same prefix; got {} distinct prompt(s)",
        prompts.len()
    );
}

/// Subagents flattened into the parent chain share the parent's hash namespace.
///
/// The parent turn and both sibling subagents reference the same `hash_ids`, so all
/// three must render byte-identical user text; the following turn extends that same
/// prefix rather than starting a new one. This is the property the Python
/// `test_weka_hash_id_scope` asserted through parent/child grouping, restated for
/// the flattened Rust shape.
#[tokio::test]
async fn test_flattened_subagents_share_the_parent_hash_scope() {
    fn subagent(agent_id: &str, t: f64) -> Value {
        json!({
            "t": t,
            "type": "subagent",
            "agent_id": agent_id,
            "subagent_type": "Explore",
            "duration_ms": 100,
            "total_tokens": 100,
            "tool_use_count": 1,
            "status": "completed",
            "models": ["test-model"],
            "tool_tokens": 0,
            "system_tokens": 0,
            "requests": [turn(&SHARED_HASHES, "end_turn")],
        })
    }

    let mut extended = SHARED_HASHES.to_vec();
    extended.push(13);
    let doc = trace(
        "scope_stress",
        "local",
        vec![
            turn(&SHARED_HASHES, "tool_use"),
            subagent("agent_001", 0.2),
            subagent("agent_002", 0.3),
            turn(&extended, "end_turn"),
        ],
    );

    let h = AIPerfHarness::new().await;
    let (_guard, dir) = write_trace_dir(&[doc]);
    let raw = replay(&h, &dir, 1);

    let mut by_turn: HashMap<u64, Vec<&Value>> = HashMap::new();
    for rec in &raw {
        by_turn
            .entry(meta_u64(rec, "turn_index"))
            .or_default()
            .push(rec);
    }

    let turn0 = by_turn.get(&0).expect("no turn_index 0 records");
    assert_eq!(
        turn0.len(),
        3,
        "the parent turn and both flattened subagents must land on turn_index 0; got {}",
        turn0.len()
    );
    let shared: HashSet<String> = turn0.iter().map(|r| user_text(r)).collect();
    assert_eq!(
        shared.len(),
        1,
        "the parent and both subagents reference hash_ids {SHARED_HASHES:?} in one scope, \
         so their prompts must be byte-identical; got {} distinct",
        shared.len()
    );
    let shared = shared.into_iter().next().expect("one shared prompt");

    let turn1 = by_turn.get(&1).expect("no turn_index 1 records");
    let extended_text = user_text(turn1[0]);
    assert!(
        extended_text.starts_with(&shared),
        "the extended turn must reuse the shared prefix verbatim, not re-render it"
    );
    assert!(
        extended_text.len() > shared.len(),
        "the extended turn adds a fourth block, so it must be longer than the prefix"
    );

    // Flattening retains distinct node records inside one parent conversation,
    // without introducing parent/child linkage.
    let root = "phase-0::scope_stress::instance-0";
    let corr: HashSet<String> = raw
        .iter()
        .map(|r| meta_str(r, "x_correlation_id"))
        .collect();
    assert_eq!(
        corr,
        HashSet::from([
            format!("{root}:scope_stress:0"),
            format!("{root}:agent_001:0"),
            format!("{root}:agent_002:0"),
            format!("{root}:scope_stress:1"),
        ]),
        "flattened records lost their node identities"
    );
    assert!(
        raw.iter().all(|record| {
            meta_str(record, "conversation_id") == root
                && record["request_headers"]["x-correlation-id"] == root
                && record["metadata"]["parent_correlation_id"].is_null()
        }),
        "flattened nodes escaped the parent conversation: {raw:#?}"
    );
}

/// Two runs of the same directory fixture must issue the same per-record input
/// sequence lengths.
///
/// Pin the materialization seed: an unauthored seed is freshly resolved per run,
/// and filler tokenization can vary in length as well as text. Compare the traced
/// block structure through `metrics.input_sequence_length`, keyed by
/// `(x_correlation_id, turn_index)`.
#[tokio::test]
async fn test_replay_input_lengths_are_identical_across_reruns() {
    const FIXTURE: &str = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../tests/fixtures/weka_traces_small"
    );
    assert!(Path::new(FIXTURE).exists(), "fixture missing: {FIXTURE}");

    /// `(x_correlation_id, turn_index) -> input_sequence_length` for one run.
    fn isl_by_turn(h: &AIPerfHarness) -> HashMap<(String, u64), u64> {
        let r = h.run_timeout(
            &format!(
                "--model test-model --url {} --endpoint-type chat --input-file {FIXTURE} \
                 --custom-dataset-type weka_trace --replay-engine graph --num-conversations 10 --concurrency 4 \
                 --random-seed 42 --ui simple",
                h.mock.url
            ),
            300,
        );
        assert!(r.success(), "weka replay failed: {}", r.stderr);
        let recs = r.artifacts.jsonl();
        assert!(!recs.is_empty(), "weka replay produced no records");
        recs.iter()
            .map(|rec| {
                let isl = rec["metrics"]["input_sequence_length"]["value"]
                    .as_f64()
                    .unwrap_or_else(|| {
                        panic!("metrics.input_sequence_length missing: {}", rec["metrics"])
                    });
                (
                    (
                        meta_str(rec, "x_correlation_id"),
                        meta_u64(rec, "turn_index"),
                    ),
                    isl as u64,
                )
            })
            .collect()
    }

    let h = AIPerfHarness::new().await;
    let first = isl_by_turn(&h);
    let second = isl_by_turn(&h);

    assert_eq!(
        first.keys().collect::<HashSet<_>>(),
        second.keys().collect::<HashSet<_>>(),
        "reruns must replay the same (conversation, turn) set"
    );
    let drift: Vec<_> = first
        .iter()
        .filter(|(k, v)| second.get(*k) != Some(*v))
        .collect();
    assert!(
        drift.is_empty(),
        "input sequence lengths drifted between identical reruns: {drift:?}"
    );
}

/// A normal WEKA turn over an explicit hash-id sequence, used to author a
/// divergent worker chain that `detect_and_split_flat_chains` should split
/// out of the main conversation.
fn turn_at(t: f64, hashes: &[u64], out: u64) -> Value {
    json!({
        "t": t,
        "type": "n",
        "model": "test-model",
        "in": BLOCK * hashes.len() as u64,
        "out": out,
        "hash_ids": hashes,
        "input_types": ["text"],
        "output_types": ["text"],
        "stop": "end_turn",
        "api_time": 0.05,
        "think_time": 0.0,
    })
}

/// `split_flattened_agents=true` (the `WekaConfig` default) splits a detected
/// flat worker chain out of the main conversation into its own `::fa:NNN`
/// session, ported from the oracle's flat-split end-to-end test.
///
/// This exercises `detect_and_split_flat_chains` end to end: turn 1 diverges
/// from turn 0's hash prefix and turn 2 extends that divergent branch (a
/// 2-request worker chain, so it cannot be classified `aux` under the default
/// `aux_max_requests: 1`), while turn 3 extends turn 0's original branch. The
/// unit test `flat_split_extracts_worker_chain` in the workloads crate's
/// agentx plan module covers the same detection at the plan-assembly layer; this covers it through a
/// full `aiperf profile` replay against raw wire records.
#[tokio::test]
async fn test_weka_flat_split_e2e() {
    let trace_id = "flat_split";
    let doc = trace(
        trace_id,
        "local",
        vec![
            turn_at(0.0, &[1, 2], 8),
            turn_at(1.0, &[1, 9], 8),
            turn_at(2.0, &[1, 9, 10], 8),
            turn_at(3.0, &[1, 2, 3], 8),
        ],
    );

    let h = AIPerfHarness::new().await;
    let (_guard, dir) = write_trace_dir(&[doc]);
    let raw = replay(&h, &dir, 1);
    assert_eq!(raw.len(), 4, "expected 4 raw records, got {}", raw.len());

    let flat_session = format!("{trace_id}::fa:000");
    let mut by_session: HashMap<String, Vec<&Value>> = HashMap::new();
    for rec in &raw {
        by_session
            .entry(meta_str(rec, "conversation_id"))
            .or_default()
            .push(rec);
    }

    let main = by_session
        .get(trace_id)
        .unwrap_or_else(|| panic!("no records on the main conversation {trace_id}: {raw:#?}"));
    assert_eq!(
        main.len(),
        2,
        "expected 2 records on the main conversation (turns 0 and 3)"
    );

    let flat = by_session
        .get(&flat_session)
        .unwrap_or_else(|| panic!("split_flattened_agents did not spawn {flat_session}: {raw:#?}"));
    assert_eq!(
        flat.len(),
        2,
        "expected 2 records on the split flat worker chain (turns 1 and 2)"
    );

    // The split chain is a genuinely separate session, not parent/child linked.
    for rec in flat.iter() {
        assert!(
            rec["metadata"]["parent_correlation_id"].is_null(),
            "a flat-split worker chain is a sibling session, not a linked child: {rec}"
        );
    }
}

/// The corpus-wide nested timestamp basis is observable
/// in RAW scheduled child times under graph: with the basis unset (`auto`),
/// the mixed corpus below resolves relative — `sa`'s children are shifted to
/// marker + inner (4.0s and 4.2s after the a-trace root) and `sb`'s child to
/// 4.5s after the b-trace root — and the engine logs the resolved basis. The
/// assertions key raw records by `x_correlation_id` and read `start_perf_ns`
/// deltas with floors just under the authored canonical offsets and generous
/// ceilings, per the real-clock pattern in `test_system_idle_gap_cap.rs`.
#[tokio::test]
async fn test_nested_timestamp_basis_auto_shifts_relative_children() {
    /// One subagent marker at `t` seconds wrapping `inner` nested requests.
    fn marker(t: f64, agent_id: &str, inner: Vec<Value>) -> Value {
        json!({
            "t": t,
            "type": "subagent",
            "agent_id": agent_id,
            "subagent_type": "Explore",
            "duration_ms": 100,
            "total_tokens": 100,
            "tool_use_count": 1,
            "status": "completed",
            "models": ["test-model"],
            "tool_tokens": 0,
            "system_tokens": 0,
            "requests": inner,
        })
    }

    // `sa`'s first inner request lands exactly on its marker (absolute-looking
    // anchor evidence); `sb`'s inner request precedes its marker (relative
    // evidence). The corpus-wide heuristic must resolve relative everywhere.
    let corpus = [
        trace(
            "a-trace",
            "local",
            vec![
                turn_at(0.0, &[1], 8),
                marker(
                    2.0,
                    "sa",
                    vec![turn_at(2.0, &[2], 8), turn_at(2.2, &[3], 8)],
                ),
            ],
        ),
        trace(
            "b-trace",
            "local",
            vec![
                turn_at(0.0, &[1], 8),
                marker(4.0, "sb", vec![turn_at(0.5, &[2], 8)]),
            ],
        ),
    ];

    let h = AIPerfHarness::new().await;
    let (_guard, dir) = write_trace_dir(&corpus);
    let r = h.run_timeout(
        &format!(
            "--model test-model --url {} --endpoint-type chat --input-file {dir} \
             --custom-dataset-type weka_trace --replay-engine graph \
             --num-conversations 2 --concurrency 2 --export-level raw --ui none",
            h.mock.url
        ),
        300,
    );
    assert!(r.success(), "nested-basis replay failed: {}", r.stderr);
    assert!(
        r.stdout.contains("Weka nested timestamp basis 'relative'"),
        "missing resolved-basis provenance on stdout:\n{}",
        r.stdout
    );

    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 5, "two roots plus three children: {raw:#?}");
    let start_ns = |node: &str| -> i64 {
        raw.iter()
            .find(|record| meta_str(record, "x_correlation_id") == node)
            .unwrap_or_else(|| panic!("no raw record for node {node}: {raw:#?}"))["start_perf_ns"]
            .as_i64()
            .expect("start_perf_ns")
    };
    // `b-trace` is the second conversation, so its records carry `instance-1`.
    let a_root = start_ns("phase-0::a-trace::instance-0:a-trace:0");
    let sa0 = start_ns("phase-0::a-trace::instance-0:sa:0");
    let sa1 = start_ns("phase-0::a-trace::instance-0:sa:1");
    let b_root = start_ns("phase-0::b-trace::instance-1:b-trace:0");
    let sb0 = start_ns("phase-0::b-trace::instance-1:sb:0");

    // Within-trace deltas are anchored at each trace's own root, so they hold
    // regardless of when the two conversations happen to interleave. The
    // compiler paces each request at the previous request's start plus its
    // real service time plus the authored gap minus the 50ms `api_time`, so
    // the floors sit a little under `canonical_gap - 50ms`.
    let cases = [
        (
            "sa:0 after a-trace root",
            sa0 - a_root,
            4000.0,
            3800.0,
            9000.0,
        ),
        ("sa:1 after sa:0", sa1 - sa0, 200.0, 140.0, 3000.0),
        (
            "sb:0 after b-trace root",
            sb0 - b_root,
            4500.0,
            4300.0,
            9000.0,
        ),
    ];
    for (label, delta_ns, authored, floor, ceiling) in cases {
        let delta_ms = delta_ns as f64 / 1e6;
        assert!(
            (floor..=ceiling).contains(&delta_ms),
            "{label}: delta {delta_ms:.1}ms outside [{floor}, {ceiling}] around authored \
             {authored}ms"
        );
    }
}

/// Two adjacent recorded hash ids above `u64::MAX` that share one f64 — the
/// collapse the exact-records authoring path must prevent. The
/// representation-level expand coverage lives in
/// `tests/integration/config_validate.rs`
/// (`expand_full_keeps_wide_record_ids_exact`); this module's witness is the
/// native CLI -> child-execution chain.
const WIDE_A: &str = "18446744073709551616";
const WIDE_B: &str = "18446744073709551617";

/// A schema-valid single-request WEKA trace document as exact JSON text:
/// string root id, declared models, one 64-token block per hash id.
fn wide_trace_json(hashes: &str) -> String {
    format!(
        "{{\"id\":\"root\",\"models\":[\"test-model\"],\"block_size\":{BLOCK},\"hash_id_scope\":\"global\",\"tool_tokens\":0,\"system_tokens\":0,\"requests\":[{{\"t\":0.0,\"type\":\"n\",\"model\":\"test-model\",\"in\":{input},\"out\":8,\"hash_ids\":[{hashes}],\"input_types\":[\"text\"],\"output_types\":[\"text\"],\"stop\":\"end\",\"api_time\":0.05,\"think_time\":0.0}}]}}",
        input = BLOCK * 2
    )
}

/// Author one Config-v2 benchmark around the given WEKA dataset members
/// (`records: [...]` inline or `path: ...` backed).
fn weka_wide_config(fixture: &Path, url: &str, name: &str, dataset_yaml: &str) -> PathBuf {
    weka_trace_config_with_requests(fixture, url, name, dataset_yaml, 1, Some("graph"))
}

fn weka_trace_config_with_requests(
    fixture: &Path,
    url: &str,
    name: &str,
    dataset_yaml: &str,
    request_count: usize,
    engine: Option<&str>,
) -> PathBuf {
    let config = fixture.join(name);
    let engine_line =
        engine.map_or_else(String::new, |engine| format!("  replay_engine: {engine}\n"));
    fs::write(
        &config,
        format!(
            "schemaVersion: \"2.0\"\nrandomSeed: 42\nbenchmark:\n{engine_line}  model: test-model\n  tokenizer: {{name: builtin}}\n  trajectoryStartMinRatio: 0.0\n  trajectoryStartMaxRatio: 0.0\n  endpoint: {{url: {url}, type: chat, streaming: true, use_server_token_count: true}}\n  dataset:\n    type: file\n    format: weka_trace\n    sampling: sequential\n    options: {{}}\n{dataset_yaml}  phases: {{type: concurrency, concurrency: 1, requests: {request_count}}}\n  artifacts: {{records: [jsonl], raw: true}}\nruntime:\n  workers: 1\n  ui: none\n",
        ),
    )
    .unwrap();
    config
}

/// Profile the config against the mock endpoint and return the dispatched
/// chat request's `messages` array, asserting the run and its raw record.
/// Each arm clears startup/earlier captures and checks the bounded store did
/// not fill before selecting chat requests (health/model probes count too).
fn run_wide_weka(h: &AIPerfHarness, config: &Path) -> Value {
    h.mock.state.clear_request_captures();
    let result = h.run_timeout(
        &format!(
            "--config {} --replay-engine graph --tokenizer builtin --export-level raw --ui none",
            config.display()
        ),
        300,
    );
    assert!(
        result.success(),
        "wide-records profile failed: {}",
        result.output()
    );
    let raw = result.artifacts.raw_records();
    assert_eq!(
        raw.len(),
        1,
        "one dispatched request for the single-trace dataset: {}",
        result.output()
    );
    assert_eq!(raw[0]["status"], 200, "{}", raw[0]);
    assert!(raw[0]["error"].is_null(), "{}", raw[0]);
    let captures = h.mock.state.request_captures();
    assert!(
        captures.len() < WIDE_CAPTURE_CAPACITY,
        "capture store filled; evidence may have been evicted"
    );
    let bodies: Vec<Value> = captures
        .iter()
        .filter(|capture| capture.route.ends_with("/chat/completions"))
        .map(|capture| serde_json::from_slice::<Value>(&capture.body).expect("chat body"))
        .collect();
    assert_eq!(bodies.len(), 1, "exactly one dispatched chat request");
    // The artifact's recorded payload IS the captured wire body.
    assert_eq!(raw[0]["payload"]["messages"], bodies[0]["messages"]);
    bodies[0]["messages"].clone()
}

fn create_prepared_weka_archive(config: &Path, engine: Option<&str>) -> PathBuf {
    let archive = config.with_extension(format!("{}.tar.zst", engine.unwrap_or("default")));
    let mut command = Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )));
    command
        .args(["cache", "create", "-f"])
        .arg(config)
        .arg("-o")
        .arg(&archive);
    let output = command.output().expect("spawn aiperf cache create");
    assert!(
        output.status.success(),
        "cache create failed for {}: {}\n{}",
        config.display(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    archive
}

fn restore_prepared_weka_archive(config: &Path, engine: Option<&str>) -> NativeDatasetPlan {
    let archive = create_prepared_weka_archive(config, engine);
    let archive = PrecacheArchive::read(&archive).expect("read prepared archive");
    let snapshot = RuntimePreparedInputSnapshot::decode(
        archive
            .file(ARCHIVE_DATASET_SNAPSHOT_MEMBER)
            .expect("dataset snapshot member"),
    )
    .expect("decode runtime prepared snapshot");
    snapshot
        .restore(Arc::new(UnreachableStaticAccuracyEvaluatorFactory))
        .expect("restore prepared WEKA plan")
}

fn assert_prepared_input_lengths(config: &Path, engine: Option<&str>, expected: &[u64]) {
    match (engine, restore_prepared_weka_archive(config, engine)) {
        (Some("graph"), NativeDatasetPlan::Graph(input)) => {
            let graph = &input.input.programs[0].profiling.graph;
            assert_eq!(graph.llm_node_count(), expected.len());
            let mut nodes = graph
                .nodes
                .values()
                .map(|node| node.as_llm().unwrap())
                .collect::<Vec<_>>();
            nodes.sort_by_key(|node| {
                node.metadata["arrival_offset_us"]
                    .as_u64()
                    .expect("recorded graph arrival offset")
            });
            for (index, (node, expected)) in nodes.into_iter().zip(expected).enumerate() {
                let actual = graph.programs.node(node.program).unwrap().counts.tokens;
                assert_eq!(
                    actual, *expected,
                    "compiled graph input length at request {index}"
                );
            }
        }
        (None, NativeDatasetPlan::PreparedLinear(input)) => {
            let conversations = input.dataset.conversations();
            assert_eq!(conversations.len(), 1);
            let turns = &conversations[0].turns;
            assert_eq!(turns.len(), expected.len());
            for (index, expected) in expected.iter().enumerate() {
                let program = turns[index]
                    .message_program
                    .expect("trajectory prepared message program");
                let actual = input
                    .dataset
                    .programs()
                    .node(program)
                    .unwrap()
                    .counts
                    .tokens;
                assert_eq!(
                    actual, *expected,
                    "compiled trajectory input length at turn {index}"
                );
            }
        }
        (Some("graph"), _) => panic!("expected graph prepared input"),
        (None, _) => panic!("expected trajectory prepared input"),
        (Some(other), _) => panic!("unexpected replay engine {other}"),
    }
}

fn token_range_trace_json(hashes: &str, input_tokens: u64) -> String {
    format!(
        "{{\"id\":\"root\",\"models\":[\"test-model\"],\"block_size\":{BLOCK},\"hash_id_scope\":\"global\",\"tool_tokens\":0,\"system_tokens\":0,\"requests\":[{{\"t\":0.0,\"type\":\"n\",\"model\":\"test-model\",\"in\":{input_tokens},\"out\":8,\"hash_ids\":[{hashes}],\"input_types\":[\"text\"],\"output_types\":[\"text\"],\"stop\":\"end\",\"api_time\":0.05,\"think_time\":0.0}}]}}"
    )
}

/// The graph engine must send the recorded input length for both a hashed
/// partial last block and positions whose hashes were not recorded.
#[tokio::test]
async fn weka_graph_partial_and_truncated_hashes_send_exact_input_lengths() {
    let mock = MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        request_capture_capacity: WIDE_CAPTURE_CAPACITY,
        ..Default::default()
    };
    let h = AIPerfHarness::new_with(mock).await;
    let fixture = tempfile::tempdir().unwrap();
    for (name, hashes, input_tokens) in [
        ("partial", "1,2,3", 2 * BLOCK + 2),
        ("truncated", "1,2", 4 * BLOCK + 12),
    ] {
        let config = weka_wide_config(
            fixture.path(),
            &h.mock.url,
            &format!("{name}.yaml"),
            &format!(
                "    records: [{}]\n",
                token_range_trace_json(hashes, input_tokens)
            ),
        );
        let result = h.run_timeout(
            &format!(
                "--config {} --replay-engine graph --tokenizer builtin --export-level raw --ui none",
                config.display()
            ),
            300,
        );
        assert!(
            result.success(),
            "{name} profile failed: {}",
            result.output()
        );
        let raw = result.artifacts.raw_records();
        assert_eq!(raw.len(), 1, "{name}: {}", result.output());
        assert_eq!(raw[0]["status"], 200, "{name}: {}", raw[0]);
        assert_prepared_input_lengths(&config, Some("graph"), &[input_tokens]);
    }
}

fn token_range_conversation_json(requests: &[(&str, u64)]) -> String {
    let requests = requests
        .iter()
        .enumerate()
        .map(|(index, (hashes, input_tokens))| {
            format!(
                "{{\"t\":{index}.0,\"type\":\"n\",\"model\":\"test-model\",\"in\":{input_tokens},\"out\":8,\"hash_ids\":[{hashes}],\"input_types\":[\"text\"],\"output_types\":[\"text\"],\"stop\":\"end\",\"api_time\":0.05,\"think_time\":0.0}}"
            )
        })
        .collect::<Vec<_>>()
        .join(",");
    format!(
        "{{\"id\":\"root\",\"models\":[\"test-model\"],\"block_size\":{BLOCK},\"hash_id_scope\":\"local\",\"tool_tokens\":0,\"system_tokens\":0,\"requests\":[{requests}]}}"
    )
}

const RUNTIME_RID_MARKER_LEN: usize = "[rid:0123456789ab]\n\n".len();

/// Remove the runtime cache-isolation transform from one request's first user
/// message, returning whether the exact marker was present.
fn strip_runtime_rid_marker(messages: &mut [Value]) -> bool {
    for message in messages
        .iter_mut()
        .filter(|message| message["role"] == "user")
        .take(1)
    {
        let Some(content) = message["content"].as_str() else {
            continue;
        };
        let bytes = content.as_bytes();
        if bytes.len() >= RUNTIME_RID_MARKER_LEN
            && &bytes[..5] == b"[rid:"
            && bytes[5..17]
                .iter()
                .all(|byte| matches!(byte, b'0'..=b'9' | b'a'..=b'f'))
            && &bytes[17..RUNTIME_RID_MARKER_LEN] == b"]\n\n"
        {
            message["content"] = json!(content[RUNTIME_RID_MARKER_LEN..]);
            return true;
        }
    }
    false
}

/// The default trajectory engine and graph engine must agree on source message
/// windows after partial-block reuse, a mid-segment reset, an unchanged retry,
/// and a cut-back into an assistant segment owned by a reset-created root.
#[tokio::test]
async fn weka_default_trajectory_and_graph_reuse_and_reset_windows_match() {
    let mock = MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        request_capture_capacity: WIDE_CAPTURE_CAPACITY,
        ..Default::default()
    };
    let h = AIPerfHarness::new_with(mock).await;
    let fixture = tempfile::tempdir().unwrap();
    let requests = [
        ("1,2,3", 2 * BLOCK + 2),
        ("1,2,3,4,5", 5 * BLOCK),
        ("1,2,99,100,101", 5 * BLOCK),
        ("1,2,99,100,101", 5 * BLOCK),
        ("1,2,99", 2 * BLOCK + 32),
    ];
    let mut engine_messages = Vec::new();
    for engine in ["trajectory", "graph"] {
        let config = weka_trace_config_with_requests(
            fixture.path(),
            &h.mock.url,
            &format!("reuse-reset-{engine}.yaml"),
            &format!(
                "    records: [{}]\n",
                token_range_conversation_json(&requests)
            ),
            requests.len(),
            (engine == "graph").then_some("graph"),
        );
        h.mock.state.clear_request_captures();
        let selector = if engine == "graph" {
            "--replay-engine graph "
        } else {
            ""
        };
        let result = h.run_timeout(
            &format!(
                "--config {} {selector}--tokenizer builtin --export-level raw --ui none",
                config.display()
            ),
            300,
        );
        assert!(
            result.success(),
            "{engine} reuse/reset profile failed: {}",
            result.output()
        );
        let all_raw = result.artifacts.raw_records();
        let bodies = h
            .mock
            .state
            .request_captures()
            .iter()
            .filter(|capture| capture.route.ends_with("/chat/completions"))
            .map(|capture| serde_json::from_slice::<Value>(&capture.body).expect("chat body"))
            .collect::<Vec<_>>();
        assert_eq!(
            all_raw.len(),
            bodies.len(),
            "{engine}: every dispatched chat must have a raw record"
        );
        let raw = all_raw
            .into_iter()
            .filter(|record| record["metadata"]["phase_kind"] == "profiling")
            .collect::<Vec<_>>();
        assert_eq!(raw.len(), requests.len(), "{engine}: {}", result.output());
        // Automatic warmup dispatches precede the authored profiling requests.
        let bodies = &bodies[bodies.len() - requests.len()..];
        let mut messages = Vec::new();
        for (index, _) in requests.iter().enumerate() {
            assert_eq!(raw[index]["status"], 200, "{engine}: {}", raw[index]);
            assert_eq!(raw[index]["payload"]["messages"], bodies[index]["messages"]);
            let mut window = bodies[index]["messages"].clone();
            let had_marker =
                strip_runtime_rid_marker(window.as_array_mut().expect("request message window"));
            assert_eq!(
                had_marker,
                engine == "trajectory",
                "{engine}: request {index} cache-isolation marker presence"
            );
            messages.push(window);
        }
        let expected = requests
            .iter()
            .map(|(_, tokens)| *tokens)
            .collect::<Vec<_>>();
        assert_prepared_input_lengths(&config, (engine == "graph").then_some("graph"), &expected);
        engine_messages.push(messages);
    }
    assert_eq!(
        engine_messages[0], engine_messages[1],
        "trajectory delta/reset assembly and graph full prompts must send identical source message windows"
    );
}

const WIDE_CAPTURE_CAPACITY: usize = 64;

/// Inline WEKA records carrying the adjacent >u64 hash ids
/// A=2^64 / B=2^64+1 execute exactly through public Config-v2 authoring and
/// the native child — the dispatched prompt payload distinguishes [A,A] from
/// [A,B] (non-vacuous), and each inline case has identical dispatched message
/// content to its path-backed twin and its JSON-authored twin.
#[tokio::test]
async fn weka_inline_wide_hash_ids_execute_exactly_like_the_path_source() {
    let mock = MockServerConfig {
        fast: true,
        workers: 8,
        no_tokenizer: true,
        request_capture_capacity: WIDE_CAPTURE_CAPACITY,
        ..Default::default()
    };
    let h = AIPerfHarness::new_with(mock).await;
    let fixture = tempfile::tempdir().unwrap();
    let adjacent = format!("{WIDE_A},{WIDE_B}");
    let doubled = format!("{WIDE_A},{WIDE_A}");

    // Inline YAML arms: the records array embeds the trace document verbatim.
    let inline_ab_config = weka_wide_config(
        fixture.path(),
        &h.mock.url,
        "inline-ab.yaml",
        &format!("    records: [{}]\n", wide_trace_json(&adjacent)),
    );
    let inline_aa_config = weka_wide_config(
        fixture.path(),
        &h.mock.url,
        "inline-aa.yaml",
        &format!("    records: [{}]\n", wide_trace_json(&doubled)),
    );
    // Path arms: the same documents read from `.json` sources.
    let source_ab = fixture.path().join("trace-ab.json");
    fs::write(&source_ab, format!("{}\n", wide_trace_json(&adjacent))).unwrap();
    let source_aa = fixture.path().join("trace-aa.json");
    fs::write(&source_aa, format!("{}\n", wide_trace_json(&doubled))).unwrap();
    let path_ab_config = weka_wide_config(
        fixture.path(),
        &h.mock.url,
        "path-ab.yaml",
        &format!("    path: {}\n", source_ab.display()),
    );
    let path_aa_config = weka_wide_config(
        fixture.path(),
        &h.mock.url,
        "path-aa.yaml",
        &format!("    path: {}\n", source_aa.display()),
    );
    // JSON-flow authoring (a YAML subset): the same payload through the other
    // authoring dialect.
    let json_ab_config = fixture.path().join("inline-ab.json");
    let json_aa_config = fixture.path().join("inline-aa.json");
    for (config, hashes) in [(&json_ab_config, &adjacent), (&json_aa_config, &doubled)] {
        fs::write(
        config,
        format!(
            "{{\"schemaVersion\":\"2.0\",\"randomSeed\":42,\"benchmark\":{{\"model\":\"test-model\",\"tokenizer\":{{\"name\":\"builtin\"}},\"endpoint\":{{\"url\":\"{}\",\"type\":\"chat\",\"streaming\":true}},\"dataset\":{{\"type\":\"file\",\"format\":\"weka_trace\",\"sampling\":\"sequential\",\"options\":{{}},\"records\":[{}]}},\"phases\":{{\"type\":\"concurrency\",\"concurrency\":1,\"requests\":1}},\"artifacts\":{{\"records\":[\"jsonl\"],\"raw\":true}}}},\"runtime\":{{\"workers\":1,\"ui\":\"none\"}}}}",
            h.mock.url,
            wide_trace_json(hashes)
        ),
    )
    .unwrap();
    }

    // The expand artifact keeps the bare authored lexemes (raw text
    // inspection, never a `Value` reparse).
    let out = std::process::Command::new(exec_binary())
        .args(["config", "expand"])
        .arg(&inline_ab_config)
        .args(["--full", "--format", "json"])
        .output()
        .expect("run aiperf config expand");
    assert!(out.status.success(), "config expand failed: {out:?}");
    let expanded = String::from_utf8_lossy(&out.stdout);
    assert!(
        expanded.contains(WIDE_A) && expanded.contains(WIDE_B),
        "expand output carries both exact lexemes: {expanded}"
    );
    assert!(
        !expanded.contains(&format!("\"{WIDE_A}\"")),
        "no quoted lexeme in expand output: {expanded}"
    );

    let inline_ab = run_wide_weka(&h, &inline_ab_config);
    let inline_aa = run_wide_weka(&h, &inline_aa_config);
    let path_ab = run_wide_weka(&h, &path_ab_config);
    let path_aa = run_wide_weka(&h, &path_aa_config);
    let json_ab = run_wide_weka(&h, &json_ab_config);
    let json_aa = run_wide_weka(&h, &json_aa_config);

    // Inline authoring executes exactly like the path-backed source, and the
    // JSON dialect authors the same payload.
    assert_eq!(
        inline_ab, path_ab,
        "inline [A,B] == path [A,B] dispatched payload"
    );
    assert_eq!(
        inline_aa, path_aa,
        "inline [A,A] == path [A,A] dispatched payload"
    );
    assert_eq!(inline_ab, json_ab, "YAML inline [A,B] == JSON inline [A,B]");
    assert_eq!(inline_aa, json_aa, "YAML inline [A,A] == JSON inline [A,A]");
    // Non-vacuity: adjacent wide ids must not collapse through f64.
    assert_ne!(
        inline_ab, inline_aa,
        "[A,B] and [A,A] must dispatch distinguishable payloads"
    );
}

/// Two WEKA traces whose per-trace strict prefix chains produce
/// `(0, 2)` then `(2, 3)` for trace A and `(0, 3)`, `(3, 4)`, `(4, 5)` for
/// trace B: 9 hit blocks over 17 total. The traces use disjoint hash ranges
/// (1..3 and 11..15), so the aggregate proves cross-conversation summation
/// rather than a shared-hash coincidence.
fn prefix_chain_corpus() -> Vec<Value> {
    vec![
        trace(
            "prefix-a",
            "local",
            vec![turn_at(0.0, &[1, 2], 8), turn_at(0.1, &[1, 2, 3], 8)],
        ),
        trace(
            "prefix-b",
            "local",
            vec![
                turn_at(0.0, &[11, 12, 13], 8),
                turn_at(0.1, &[11, 12, 13, 14], 8),
                turn_at(0.2, &[11, 12, 13, 14, 15], 8),
            ],
        ),
    ]
}

/// Assert the pinned oracle's block-accumulator shape for the 9/17 corpus.
fn assert_prefix_cache_metric(report: &Value) {
    let metric = &report["theoretical_prefix_cache_hit"];
    assert_eq!(metric["unit"], "%", "{report:#?}");
    assert_eq!(metric["count"].as_i64(), Some(17), "{report:#?}");
    assert_eq!(metric["sum"].as_i64(), Some(9), "{report:#?}");
    assert_eq!(
        metric["avg"].as_f64(),
        Some(100.0 * 9.0 / 17.0),
        "{report:#?}"
    );
    for key in ["min", "max", "std", "p50", "p99", "current"] {
        assert!(
            metric.get(key).is_none(),
            "the block-accumulator ratio must not fake a {key}: {report:#?}"
        );
    }
}

/// A recorded WEKA graph replay's report, CSV and console carry the
/// theoretical prefix-cache metric with the pinned oracle's shape.
///
/// The WEKA loader stamps `theoretical_prefix_cache_hit_blocks` /
/// `_total_blocks` on every node whose request reuses a block hash (the shared
/// `graph-recorded-trace-core` trie lowering; see `trie.rs`), and each
/// completed node accumulates them. The static-graph terminal supplement that
/// feeds the report's accumulator is emitted for `weka_trace` and
/// `generated_agent`. `prefix_chain_corpus` sums both traces to
/// 9 hit blocks over 17 total, the pinned oracle's 52.94%.
#[tokio::test]
async fn weka_graph_replay_report_carries_the_theoretical_prefix_cache_metric() {
    let (_directory, input) = write_trace_dir(&prefix_chain_corpus());
    let h = AIPerfHarness::new_with(MockServerConfig {
        no_tokenizer: true,
        ..MockServerConfig::default()
    })
    .await;
    let result = h.run_without_tokenizer(&format!(
        "--model test-model --url {} --endpoint-type chat --input-file {input} \
         --custom-dataset-type weka_trace --replay-engine graph --tokenizer builtin \
         --num-conversations 2 --concurrency 1 --export-level raw --ui simple",
        h.mock.url
    ));
    assert!(
        result.success(),
        "weka graph replay failed: {}",
        result.output()
    );
    // The replay really ran the graph: its records exist, so the metric below is
    // measured output, not an empty run.
    assert!(
        !result.artifacts.raw_records().is_empty(),
        "the weka graph replay produced no records"
    );

    assert_prefix_cache_metric(&result.artifacts.json());

    let csv = result.artifacts.csv();
    assert!(
        csv.contains("Theoretical Prefix Cache Hit (%),52.94"),
        "missing CSV projection: {csv}"
    );
    let output = result.output();
    let row = output
        .lines()
        .find(|line| line.contains("Theoretical Prefix Cache Hit"))
        .unwrap_or_else(|| panic!("missing console row: {output}"));
    assert!(
        row.contains("52.94"),
        "the console row for the metric must carry the ratio: {row}"
    );
}

/// `--worker-groups 2` exercises the controller's block-weighted fold on the
/// newly opened emission gate; `--worker-groups 1` is the single-process
/// control (the local launcher runs it in-process, not through the controller).
/// The strict recorded-replay assignment fold must not receive these groups
/// (their `expected_traces` is empty), which the run's success proves.
#[tokio::test]
async fn weka_graph_replay_distributed_report_carries_the_prefix_cache_metric() {
    let (_directory, input) = write_trace_dir(&prefix_chain_corpus());
    for (groups, extra) in [(1_u32, ""), (2_u32, "--concurrency 2")] {
        let h = AIPerfHarness::new_with(MockServerConfig {
            no_tokenizer: true,
            ..MockServerConfig::default()
        })
        .await;
        let result = h.run_without_tokenizer(&format!(
            "--model test-model --url {} --endpoint-type chat --input-file {input} \
             --custom-dataset-type weka_trace --replay-engine graph --tokenizer builtin \
             --num-conversations 2 --worker-groups {groups} --export-level raw --ui simple {extra}",
            h.mock.url
        ));
        assert!(
            result.success(),
            "worker-groups={groups}: {}",
            result.output()
        );
        // The merged controller report is the distributed artifact surface; its
        // counts prove both groups' blocks were folded (the local test covers
        // raw records, CSV and console).
        assert_prefix_cache_metric(&result.artifacts.json());
    }
}
