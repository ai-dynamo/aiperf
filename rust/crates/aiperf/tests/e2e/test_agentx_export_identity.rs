// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trajectory-engine WEKA export identity proof (authored phase exports,
//! source coordinates), driven end to end through `aiperf profile`
//! into raw records and per-phase artifacts.
//!
//! The trajectory engine's agentic lowering UNCONDITIONALLY synthesizes one warmup barrier
//! phase with no authored ordinal (`online_execution.rs`), drops authored
//! warmup-role phases, and keeps each retained profiling phase's ORIGINAL
//! authored index. These tests pin that contract where it is observable:
//! `profile_export_raw.jsonl` metadata (`phase_index` / `phase_name` /
//! `profiling_index` / `phase_kind` / `was_cancelled` /
//! `source_trace_id` / `source_outer_idx` / `source_inner_idx`),
//! `phase_manifest.json`, and the per-phase `phases/<name>/` exports.
//!
//! Harness shapes are copied from the owning suites: config-driven WEKA
//! replay (`test_weka_trace.rs::replay_with_warmup_run`), phase-bundle
//! assertions (`test_graph_warmup_profiling_writes_real_phase_bundle`),
//! SIGINT gating (`test_ctrl_c_cancellation.rs::run_with_shutdown_gate_when`
//! via `test_weka_trace.rs::run_weka_graph_with_sigint`), and trajectory
//! DAG-identity flags (`test_agentx_dag_identity.rs`).

use crate::common;
use common::*;

use serde_json::{Value, json};
use std::fs;

/// One 64-token block, so `in` is an exact multiple of `hash_ids.len()`.
const BLOCK: u64 = 64;

/// A plain single-request WEKA turn over `hashes` (owning-suite shape).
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

/// A subagent marker wrapping one inner request: the entry the trajectory
/// reconstruction splits into a linked `<trace>::sa:<agent_id>` child.
fn subagent_marker(t: f64, agent_id: &str, hashes: &[u64]) -> Value {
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
        "requests": [turn_at(0.0, hashes, 8)],
    })
}

/// A whole WEKA trace document (owning-suite shape).
fn trace(id: &str, requests: Vec<Value>) -> Value {
    json!({
        "id": id,
        "models": ["test-model"],
        "block_size": BLOCK,
        "hash_id_scope": "local",
        "tool_tokens": 0,
        "system_tokens": 0,
        "requests": requests,
    })
}

/// Write one `.json` document per trace into a fresh temp dir; the WEKA
/// loader reads every `.json` in a directory non-recursively.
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

/// Config v2 document for a file-format WEKA run with authored phases.
/// `phases` is nested under `benchmark` (the only supported location).
fn weka_config(mock_url: &str, trace_dir: &str, ratio: f64, phases: Value) -> Value {
    json!({
        "schemaVersion": "2.0",
        "randomSeed": 7,
        "benchmark": {
            "model": "test-model",
            "endpoint": {"url": mock_url, "type": "chat", "streaming": true},
            "trajectoryStartMinRatio": ratio,
            "trajectoryStartMaxRatio": ratio,
            "dataset": {"type": "file", "path": trace_dir, "format": "weka_trace"},
            "phases": phases,
            "artifacts": {"records": ["jsonl"], "raw": true},
        }
    })
}

/// Run a trajectory-engine config-driven WEKA profile to completion.
fn run_trajectory(h: &AIPerfHarness, config: &std::path::Path) -> RunResult {
    h.run_timeout(
        &format!(
            "--config {} --replay-engine trajectory --dispatch centralized \
             --export-level raw --ui none",
            config.display()
        ),
        300,
    )
}

/// Raw rows belonging to one exported phase name.
fn phase_rows<'a>(raw: &'a [Value], phase_name: &str) -> Vec<&'a Value> {
    raw.iter()
        .filter(|rec| rec["metadata"]["phase_name"].as_str() == Some(phase_name))
        .collect()
}

/// The request payload's output cap: the chat endpoint selects exactly one of
/// `max_tokens` / `max_completion_tokens`. A payload carrying BOTH keys with
/// different values is a contradiction and must fail, never be masked.
fn output_cap(row: &Value) -> u64 {
    let payload = &row["payload"];
    match (
        payload.get("max_tokens"),
        payload.get("max_completion_tokens"),
    ) {
        (Some(max_tokens), Some(max_completion_tokens)) => {
            assert_eq!(
                max_tokens, max_completion_tokens,
                "contradictory output cap keys in payload: {row:#?}"
            );
            max_tokens.as_u64().expect("output cap integer")
        }
        (Some(only), None) | (None, Some(only)) => only.as_u64().expect("output cap integer"),
        (None, None) => panic!("payload carries no output cap key: {row:#?}"),
    }
}

/// Assert every raw row's identity fields are mirrored EXACTLY — value or
/// key-absence alike (serde skip-on-None on both writers) — by its per-record
/// metric row in `profile_export.jsonl`, joined by `x_request_id`, never by
/// array order (acceptance spans both export surfaces).
fn assert_metric_rows_mirror_raw_identity(result: &RunResult, raw: &[Value]) {
    const IDENTITY_KEYS: [&str; 17] = [
        "phase_index",
        "phase_name",
        "phase_kind",
        "profiling_index",
        "was_cancelled",
        "source_trace_id",
        "source_outer_idx",
        "source_inner_idx",
        "source_kind",
        "session_num",
        "x_correlation_id",
        "conversation_id",
        "turn_index",
        "agent_depth",
        "parent_correlation_id",
        "root_correlation_id",
        "benchmark_phase",
    ];
    let metric_rows = result.artifacts.jsonl();
    // Bijection, order-independent: same row count (no missing/extra metric
    // rows), no duplicate join keys on either side (a BTreeMap collect would
    // silently overwrite them).
    assert_eq!(
        metric_rows.len(),
        raw.len(),
        "metric/raw row counts differ: {metric_rows:#?} vs {raw:#?}"
    );
    let by_request_id: std::collections::BTreeMap<&str, &Value> = metric_rows
        .iter()
        .map(|row| {
            (
                row["metadata"]["x_request_id"]
                    .as_str()
                    .expect("metric row x_request_id"),
                row,
            )
        })
        .collect();
    assert_eq!(
        by_request_id.len(),
        metric_rows.len(),
        "duplicate metric x_request_id keys would be silently overwritten"
    );
    let raw_ids: std::collections::BTreeSet<&str> = raw
        .iter()
        .map(|row| {
            row["metadata"]["x_request_id"]
                .as_str()
                .expect("raw row x_request_id")
        })
        .collect();
    assert_eq!(
        raw_ids.len(),
        raw.len(),
        "duplicate raw x_request_id keys would mask a join"
    );
    for raw_row in raw {
        let metadata = &raw_row["metadata"];
        let request_id = metadata["x_request_id"]
            .as_str()
            .expect("raw row x_request_id");
        let metric_row = by_request_id
            .get(request_id)
            .copied()
            .unwrap_or_else(|| panic!("no metric row for {request_id}: {metric_rows:#?}"));
        let metric_metadata = &metric_row["metadata"];
        for key in IDENTITY_KEYS {
            assert_eq!(
                metric_metadata.get(key),
                metadata.get(key),
                "metric/raw identity mismatch at {key} for {request_id}: {raw_row:#?}"
            );
        }
    }
}

#[tokio::test]
async fn trajectory_default_affinity_respects_explicit_environment_overrides() {
    const AFFINITY: &str = "AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID";
    for explicit in [None, Some("true"), Some("false")] {
        let h = AIPerfHarness::new().await;
        let requests = (0..3)
            .map(|index| turn_at(index as f64, &[index + 1], 8))
            .collect();
        let (_fixture, trace_dir) = write_trace_dir(&[trace("lane-a", requests)]);
        let fixture = tempfile::tempdir().expect("config tempdir");
        let config = fixture.path().join("benchmark.json");
        fs::write(
            &config,
            serde_json::to_vec(&weka_config(
                &h.mock.url,
                &trace_dir,
                0.0,
                json!([{"name": "profiling", "type": "concurrency", "concurrency": 1,
                        "requests": 2}]),
            ))
            .expect("serialize config"),
        )
        .expect("write config");
        let environment: Vec<_> = explicit
            .map(|value| (AFFINITY, value))
            .into_iter()
            .collect();
        // No scenario or engine selector: the typed trajectory phase, not a CLI
        // name, selects the v1.0.12 harness's default header policy.
        let result = h.run_env_without(
            &format!(
                "--config {} --dispatch centralized --export-level raw --ui none",
                config.display()
            ),
            &environment,
            &[AFFINITY],
        );
        assert!(result.success(), "{}", result.stderr);
        let raw = result.artifacts.raw_records();
        assert_eq!(raw.len(), 2, "{raw:#?}");
        for row in &raw {
            let headers = row["request_headers"]
                .as_object()
                .expect("raw request headers");
            let present = headers
                .keys()
                .any(|name| name.eq_ignore_ascii_case("x-session-affinity"));
            assert_eq!(
                present,
                explicit == Some("true"),
                "explicit={explicit:?}: {headers:?}"
            );
        }
        assert_metric_rows_mirror_raw_identity(&result, &raw);
    }
}

/// With NO authored warmup item, the trajectory lowering's
/// synthesized warmup barrier still executes (a mid-trace t* fires the
/// mandatory snapshot primer) but exports NO authored identity — and because
/// the AUTHORED concrete phase set is a singleton, the oracle's suppression
/// (`compose_sidecars.rs`: `concrete_count <= 1` removes the setup-time
/// manifest and writes no per-phase bundle; regression
/// `synthetic_warmup_does_not_lift_the_singleton_suppression`) means this run
/// produces NO `phase_manifest.json` and NO `phases/` directory at all.
#[tokio::test]
async fn trajectory_synthetic_warmup_exports_no_authored_identity() {
    let h = AIPerfHarness::new().await;
    // Five turns; ratio 0.5 pins t* at 2.0 so the lane resumes at turn 2 and
    // exactly one warmup primer (turn 1) fires. No warmup quota is authored,
    // so the barrier dispatches primers only.
    let requests: Vec<Value> = (0..5)
        .map(|index| turn_at(index as f64, &(1..=index as u64 + 1).collect::<Vec<_>>(), 8))
        .collect();
    let (_fixture, trace_dir) = write_trace_dir(&[trace("lane-a", requests)]);
    let fixture = tempfile::tempdir().expect("config tempdir");
    let config = fixture.path().join("benchmark.json");
    fs::write(
        &config,
        serde_json::to_vec_pretty(&weka_config(
            &h.mock.url,
            &trace_dir,
            0.5,
            json!([{"name": "profiling", "type": "concurrency", "concurrency": 1,
                    "requests": 2}]),
        ))
        .expect("serialize config"),
    )
    .expect("write config");

    let result = run_trajectory(&h, &config);
    assert!(
        result.success(),
        "trajectory warmup replay failed: {}",
        result.stderr
    );

    let raw = result.artifacts.raw_records();
    // Warmup rows: the synthesized barrier is observable ONLY through
    // `phase_kind`/`benchmark_phase`; authored identity fields are absent
    // (serde skip-on-None) because the barrier has no authored ordinal.
    let warmup_rows: Vec<_> = raw
        .iter()
        .filter(|rec| rec["metadata"]["phase_kind"].as_str() == Some("warmup"))
        .collect();
    assert_eq!(
        warmup_rows.len(),
        1,
        "exactly the mandatory primer should warm: {raw:#?}"
    );
    assert_eq!(warmup_rows[0]["metadata"]["turn_index"], 1, "{raw:#?}");
    for row in &warmup_rows {
        let metadata = &row["metadata"];
        assert!(
            metadata.get("phase_index").is_none()
                && metadata.get("phase_name").is_none()
                && metadata.get("profiling_index").is_none(),
            "synthesized warmup must carry no authored identity: {row}"
        );
        // Wire cap, proven on the body across the CLI boundary: the
        // primer dispatches with output capped at 1.
        assert_eq!(output_cap(row), 1, "warmup primer output cap: {row:#?}");
    }
    // Profiling rows: authored index 0, dense profiling index 0, authored
    // name — and the authored output cap (fixture turns carry `out: 8`),
    // proving the cap lift is phase-scoped, not global.
    let profiling_rows = phase_rows(&raw, "profiling");
    assert_eq!(profiling_rows.len(), 2, "{raw:#?}");
    for row in &profiling_rows {
        let metadata = &row["metadata"];
        assert_eq!(metadata["phase_index"], 0, "{row}");
        assert_eq!(metadata["profiling_index"], 0, "{row}");
        assert_eq!(metadata["phase_kind"], "profiling", "{row}");
        assert_eq!(metadata["was_cancelled"], false, "{row}");
        assert_eq!(output_cap(row), 8, "profiling keeps authored cap: {row:#?}");
    }
    // Singleton suppression: with exactly one AUTHORED concrete phase, the
    // setup-time phase manifest is removed and no per-phase bundle exists —
    // the synthesized warmup barrier must not lift the count. Phase-level
    // identity evidence for this run shape lives on the raw rows above and
    // the top-level aggregate, not on per-phase artifacts.
    assert!(
        result
            .artifacts
            .find_file("**/phase_manifest.json")
            .is_none(),
        "singleton authored phase set must not leave a phase manifest"
    );
    assert!(
        !result.artifacts.dir.join("phases").exists(),
        "singleton authored phase set must not leave per-phase exports"
    );
    // Aggregate export still counts exactly the two profiling requests (the
    // barrier excludes itself from results).
    let aggregate = result.artifacts.json();
    assert_eq!(
        aggregate["request_count"]["avg"].as_f64(),
        Some(2.0),
        "top-level aggregate counts profiling only: {aggregate}"
    );
    // Per-record metric export mirrors the raw identity exactly, including
    // the primer row's absent authored keys (phase_kind stays "warmup").
    assert_metric_rows_mirror_raw_identity(&result, &raw);
}

/// An AUTHORED warmup-role phase is dropped by the trajectory
/// lowering (the synthesized barrier replaces it), and the two authored
/// profiling phases keep their ORIGINAL authored indices 1 and 2 on every
/// export surface while `profiling_index` stays dense (0, 1).
#[tokio::test]
async fn trajectory_dropped_authored_warmup_keeps_nondense_authored_indices() {
    let h = AIPerfHarness::new().await;
    // Four turns; ratio 0.0 pins t* at the trace start so no primer fires and
    // the run is exactly two requests per profiling phase.
    let requests: Vec<Value> = (0..4)
        .map(|index| turn_at(index as f64, &(1..=index as u64 + 1).collect::<Vec<_>>(), 8))
        .collect();
    let (_fixture, trace_dir) = write_trace_dir(&[trace("lane-a", requests)]);
    let fixture = tempfile::tempdir().expect("config tempdir");
    let config = fixture.path().join("benchmark.json");
    fs::write(
        &config,
        serde_json::to_vec_pretty(&weka_config(
            &h.mock.url,
            &trace_dir,
            0.0,
            // Custom phase names need explicit kind: role inference only
            // recognizes the reserved names "warmup"/"profiling"
            // (config/model/phase.rs; validate.rs rejects a
            // phases list with no profiling-kind phase).
            json!([
                {"name": "warmup", "kind": "warmup", "type": "concurrency",
                 "concurrency": 1, "requests": 1, "exclude_from_results": true},
                {"name": "profile-a", "kind": "profiling", "type": "concurrency",
                 "concurrency": 1, "requests": 2},
                {"name": "profile-b", "kind": "profiling", "type": "concurrency",
                 "concurrency": 1, "requests": 2},
            ]),
        ))
        .expect("serialize config"),
    )
    .expect("write config");

    let result = run_trajectory(&h, &config);
    assert!(
        result.success(),
        "trajectory two-phase replay failed: {}",
        result.stderr
    );

    let raw = result.artifacts.raw_records();
    assert_eq!(raw.len(), 4, "two requests per profiling phase: {raw:#?}");
    // No exported row may carry authored index 0: that slot was the dropped
    // authored warmup.
    assert!(
        raw.iter()
            .all(|rec| rec["metadata"]["phase_index"].as_u64() != Some(0)),
        "dropped authored warmup must not leave phase_index 0 rows: {raw:#?}"
    );
    // NOTE: only the warmup→profiling cursor handoff is established oracle
    // contract; cross-PROFILING-phase cursor continuation is not yet pinned,
    // so this test asserts per-phase identity and counts, never turn indices.
    for (name, authored, profiling) in [("profile-a", 1u64, 0u64), ("profile-b", 2, 1)] {
        let rows = phase_rows(&raw, name);
        assert_eq!(rows.len(), 2, "{name} rows: {raw:#?}");
        for row in &rows {
            let metadata = &row["metadata"];
            assert_eq!(metadata["phase_index"], authored, "{row}");
            assert_eq!(metadata["profiling_index"], profiling, "{row}");
            assert_eq!(metadata["phase_kind"], "profiling", "{row}");
            assert_eq!(metadata["was_cancelled"], false, "{row}");
        }
    }
    // Manifest: exactly the two authored profiling phases, authored indices
    // preserved (1, 2 — non-dense against the dropped authored warmup slot).
    let manifest = result.artifacts.read_json_file("**/phase_manifest.json");
    let phases = manifest["phases"].as_array().expect("phases array");
    assert_eq!(phases.len(), 2, "no warmup entry may remain: {manifest}");
    for (entry, (name, authored, profiling)) in phases
        .iter()
        .zip([("profile-a", 1u64, 0u64), ("profile-b", 2, 1)])
    {
        assert_eq!(entry["phase_index"], authored, "{entry}");
        assert_eq!(entry["profiling_index"], profiling, "{entry}");
        assert_eq!(entry["phase_name"], name, "{entry}");
        assert_eq!(entry["was_cancelled"], false, "{entry}");
        assert_eq!(entry["successful_request_count"], 2, "{entry}");
        let metrics_rel = entry["metrics_json"].as_str().expect("metrics_json");
        let phase_json = result.artifacts.read_json_file(metrics_rel);
        assert_eq!(phase_json["request_count"]["avg"].as_f64(), Some(2.0));
    }
    assert!(
        result
            .artifacts
            .find_file("**/phases/warmup/profile_export_aiperf.json")
            .is_none(),
        "dropped authored warmup gets no per-phase export directory"
    );
    // Per-record metric export mirrors the raw identity exactly (authored 1/2,
    // dense profiling 0/1) for every row.
    assert_metric_rows_mirror_raw_identity(&result, &raw);
}

/// Authored phase exports under cancellation: interrupt the first authored profiling
/// phase before the second starts. Its completed turn retains its identity;
/// the request abandoned before a response has no raw or metric row, matching
/// the phase-wide cancellation contract. Per-request cancellation
/// policy is different: it returns a record instead of abandoning the credit.
///
/// Match surviving records to actual wire IDs and exclude the abandoned ID.
/// Only one authored concrete phase ran, so the shared phase-bundle renderer
/// suppresses the manifest and per-phase bundle without inventing a later phase.
///
/// Machinery mirrors the owning graph cancel suite: the fixture's second
/// turn carries ~102k prompt tokens so the mock's per-token prefill model
/// holds that response ~100s — the phase boundary is STRUCTURAL, not a
/// signal-latency assumption — and the child runs in its own process under
/// `run_with_shutdown_gate_when` (spawn, causal gate on the mock-side
/// capture of the hanging request, SIGINT, hard-kill past the deadline).
#[cfg(unix)]
#[tokio::test]
async fn trajectory_cancel_before_second_phase_preserves_authored_identity() {
    use crate::e2e::test_ctrl_c_cancellation::{Shutdown, run_with_shutdown_gate_when};

    let mut mock_config = tuned_mock_config(250.0, 0.0);
    mock_config.ttft_per_isl_token_ms = 1.0;
    mock_config.request_capture_capacity = 16;
    let h = AIPerfHarness::new_with(mock_config).await;

    // Turn 0 is small and completes; turn 1 hangs the mock (~102k tokens of
    // prompt), so profile-a (requests: 50) can never complete and profile-b
    // can never start within the test's lifetime.
    let mut requests: Vec<Value> = vec![turn_at(0.0, &[1], 8)];
    requests.push(turn_at(1.0, &(1..=1_600u64).collect::<Vec<_>>(), 8));
    requests.extend(
        (2..5).map(|index| turn_at(index as f64, &(1..=index as u64 + 1).collect::<Vec<_>>(), 8)),
    );
    let (_fixture, trace_dir) = write_trace_dir(&[trace("lane-a", requests)]);
    let fixture = tempfile::tempdir().expect("config tempdir");
    let config = fixture.path().join("benchmark.json");
    fs::write(
        &config,
        serde_json::to_vec_pretty(&weka_config(
            &h.mock.url,
            &trace_dir,
            0.0,
            json!([
                {"name": "profile-a", "kind": "profiling", "type": "concurrency",
                 "concurrency": 1, "requests": 50},
                {"name": "profile-b", "kind": "profiling", "type": "concurrency",
                 "concurrency": 1, "requests": 50},
            ]),
        ))
        .expect("serialize config"),
    )
    .expect("write config");

    // Gate: the hanging turn is profile-a's second request, admitted only
    // after its first (small) request returned at concurrency one — so the
    // capture proves profile-a is mid-flight and profile-b has not started.
    let result = run_with_shutdown_gate_when(
        &h,
        &format!(
            "--config {} --replay-engine trajectory --dispatch centralized \
             --export-level raw --ui none",
            config.display()
        ),
        std::time::Duration::ZERO,
        1,
        0,
        false,
        Shutdown::Interrupt,
        true,
        None,
        &[],
        || {
            h.mock.state.request_captures().iter().any(|capture| {
                capture.route == "/v1/chat/completions" && capture.body.len() > 64_000
            })
        },
    );

    // A single-run cancelled run exits its clean partial-export outcome (0)
    // with partial artifacts.
    assert_eq!(result.exit_code, 0, "cancelled run: {}", result.stderr);

    // Wire proof: exactly two chat requests reached the mock — the completed
    // small turn and the hanging large turn — with distinct nonempty
    // x-request-id headers (header access per mock-server RequestCapture).
    let captures = h.mock.state.request_captures();
    let chat: Vec<_> = captures
        .iter()
        .filter(|capture| capture.route == "/v1/chat/completions")
        .collect();
    assert_eq!(chat.len(), 2, "completed turn + hanging turn: {chat:?}");
    let wire_ids: Vec<&str> = chat
        .iter()
        .map(|capture| {
            std::str::from_utf8(
                capture
                    .header("x-request-id")
                    .expect("the client puts x-request-id on the wire"),
            )
            .expect("x-request-id is utf8")
        })
        .collect();
    assert!(
        wire_ids.iter().all(|id| !id.is_empty()) && wire_ids[0] != wire_ids[1],
        "wire request ids must be distinct and nonempty: {wire_ids:?}"
    );
    assert!(
        chat[1].body.len() > 64_000,
        "the second wire request must be the hanging large turn"
    );

    // Raw export: exactly ONE row — the completed first turn — carrying the
    // authored identity and mapped to the FIRST wire id; the hanging second
    // wire id leaves no record at all (no cancel ghost).
    let raw = result.artifacts.raw_records();
    assert_eq!(
        raw.len(),
        1,
        "only the completed turn is recorded: {raw:#?}"
    );
    let metadata = &raw[0]["metadata"];
    assert_eq!(metadata["x_request_id"], wire_ids[0], "{raw:#?}");
    assert_eq!(metadata["conversation_id"], "lane-a", "{raw:#?}");
    assert_eq!(metadata["turn_index"], 0, "{raw:#?}");
    assert_eq!(metadata["phase_index"], 0, "{raw:#?}");
    assert_eq!(metadata["profiling_index"], 0, "{raw:#?}");
    assert_eq!(metadata["phase_name"], "profile-a", "{raw:#?}");
    assert_eq!(metadata["phase_kind"], "profiling", "{raw:#?}");
    assert_eq!(metadata["was_cancelled"], false, "{raw:#?}");
    assert_eq!(metadata["source_trace_id"], "lane-a", "{raw:#?}");
    assert_eq!(metadata["source_outer_idx"], 0, "{raw:#?}");
    assert!(
        metadata.get("source_inner_idx").is_none(),
        "a main-chain turn carries no inner index: {raw:#?}"
    );
    assert!(
        raw.iter()
            .all(|row| row["metadata"]["x_request_id"] != wire_ids[1]),
        "the abandoned hanging request must not appear in raw records"
    );
    assert!(
        phase_rows(&raw, "profile-b").is_empty(),
        "a phase that never started must not appear in raw records: {raw:#?}"
    );

    // Singleton cleanup after cancellation: only one authored concrete phase
    // ran, so the setup-time manifest is removed and no per-phase bundle or
    // phantom profile-b export exists.
    assert!(
        result
            .artifacts
            .find_file("**/phase_manifest.json")
            .is_none(),
        "single concrete phase after cancel must not leave a phase manifest"
    );
    assert!(
        !result.artifacts.dir.join("phases").exists(),
        "single concrete phase after cancel must not leave per-phase exports"
    );

    // Per-record metric export: the duplicate-safe x_request_id bijection is
    // unchanged (one raw row mirrors one metric row, identity fields exact),
    // and the hanging wire id is absent there too.
    assert_metric_rows_mirror_raw_identity(&result, &raw);
    let metric_rows = result.artifacts.jsonl();
    assert!(
        metric_rows
            .iter()
            .all(|row| row["metadata"]["x_request_id"] != wire_ids[1]),
        "the abandoned hanging request must not appear in metric records"
    );
    assert!(
        metric_rows
            .iter()
            .all(|row| row["metadata"]["phase_name"].as_str() != Some("profile-b")),
        "a phase that never started must not appear in metric records either"
    );
}

/// WEKA reconstruction coordinates survive to raw export rows
/// — `source_outer_idx` names the original top-level request position (which
/// diverges from `turn_index` once a subagent marker splits the trace) and
/// child rows carry `source_inner_idx` = Some.
///
/// Flags are copied from the owning trajectory DAG-identity suite, including its
/// exit-code contract: the scenario's profile-metric-coverage gate can fail a
/// healthy fast-mock run AFTER exports, so assertions target the records.
#[tokio::test]
async fn trajectory_weka_source_coordinates_reach_raw_records() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        request_capture_capacity: 64,
        ..MockServerConfig::default()
    })
    .await;
    // Outer 1 is a subagent marker, so the root's second normal turn is outer
    // index 2 while its conversation turn index is 1.
    let trace_doc = trace(
        "coord-trace",
        vec![
            turn_at(0.0, &[1], 8),
            subagent_marker(0.5, "agent_001", &[2]),
            turn_at(1.0, &[3], 8),
        ],
    );
    let trace_path = write_text(
        h.artifact_path(),
        "weka-coords.jsonl",
        &format!("{trace_doc}\n"),
    );
    let result = h.run_env_without(
        &format!(
            "--model test-model --url {} --endpoint-type chat \
             --tokenizer cl100k_base \
             --input-file {} --custom-dataset-type weka_trace \
             --scenario inferencex-agentx-mvp --replay-engine trajectory --unsafe-override \
             --trajectory-start-min-ratio 0.0 --trajectory-start-max-ratio 0.0 \
             --dispatch centralized \
             --random-seed 7 --request-count 3 --concurrency 1 --workers-max 1 \
             --export-level raw --ui simple",
            h.mock.url,
            trace_path.display(),
        ),
        &[],
        &["AIPERF_HTTP_X_SESSION_AFFINITY_FROM_CORRELATION_ID"],
    );
    let raw = result.artifacts.raw_records();
    assert_eq!(
        raw.len(),
        3,
        "two root turns plus one child turn within --request-count 3: {raw:#?}"
    );

    let row_for = |conversation: &str, turn_index: u64| -> &Value {
        raw.iter()
            .find(|rec| {
                rec["metadata"]["conversation_id"] == conversation
                    && rec["metadata"]["turn_index"] == turn_index
            })
            .unwrap_or_else(|| {
                panic!("no raw record for {conversation} turn {turn_index}: {raw:#?}")
            })
    };

    // Root turn 0: outer == turn at the head of the trace; no inner index.
    let root0 = &row_for("coord-trace", 0)["metadata"];
    assert_eq!(root0["source_trace_id"], "coord-trace", "{root0}");
    assert_eq!(root0["source_outer_idx"], 0, "{root0}");
    assert!(
        root0.get("source_inner_idx").is_none(),
        "root turns carry no inner index: {root0}"
    );
    // Root turn 1: the marker consumed outer index 1, so outer (2) diverges
    // from the conversation turn index (1); still no inner index.
    let root1 = &row_for("coord-trace", 1)["metadata"];
    assert_eq!(root1["source_trace_id"], "coord-trace", "{root1}");
    assert_eq!(root1["source_outer_idx"], 2, "{root1}");
    assert!(
        root1.get("source_inner_idx").is_none(),
        "root turns carry no inner index: {root1}"
    );
    // Child turn 0: linked conversation, outer = marker position, inner Some(0).
    let child0 = &row_for("coord-trace::sa:agent_001", 0)["metadata"];
    assert_eq!(child0["source_trace_id"], "coord-trace", "{child0}");
    assert_eq!(child0["source_outer_idx"], 1, "{child0}");
    assert_eq!(child0["source_inner_idx"], 0, "{child0}");
    assert_eq!(child0["agent_depth"], 1, "{child0}");
    // The per-record metric export carries the same coordinates and phase
    // identity for every row (joined by x_request_id inside the helper), so
    // the identity holds on both export surfaces.
    assert_metric_rows_mirror_raw_identity(&result, &raw);
    // The named AgentX scenario keeps the v1.0.12 harness's
    // off default: correlated requests carry no derived `X-Session-Affinity`.
    let wire = chat_session_affinity_on_wire(&h.mock.state.request_captures());
    assert_eq!(wire.len(), raw.len(), "{wire:?}");
    for (correlation, affinity) in &wire {
        assert!(correlation.is_some(), "{wire:?}");
        assert_eq!(affinity, &None, "{wire:?}");
    }
}

/// A SPLIT flat worker chain keeps its ORIGINAL source
/// coordinates on exported rows. `detect_and_split_flat_chains`
/// (`agentx/src/plan.rs`) lifts the divergent branch (original outers 1 and
/// 2) into the sibling `::fa:000` session while the main conversation keeps
/// outers 0 and 3, so after the split every non-head row's original
/// `source_outer_idx` diverges from its dense conversation `turn_index`.
/// `test_weka_trace.rs::test_weka_flat_split_e2e` owns the split's
/// conversation membership; this pins the exported `source_outer_idx` /
/// `source_kind` / `source_trace_id` (and the absence of `source_inner_idx`)
/// on the raw surface, mirrored to the per-record metric surface by the
/// bijection helper.
#[tokio::test]
async fn trajectory_weka_flat_chain_split_keeps_original_source_coordinates() {
    let h = AIPerfHarness::new().await;
    // Turn 1 diverges from turn 0's hash prefix and turn 2 extends that
    // divergent branch — a 2-request worker chain, not `aux` under the
    // default `aux_max_requests: 1` — while turn 3 extends turn 0's branch.
    // Ratio 0.0 pins t* at the trace start, so no warmup primer fires and
    // the run is exactly the four authored requests.
    let requests = vec![
        turn_at(0.0, &[1, 2], 8),
        turn_at(1.0, &[1, 9], 8),
        turn_at(2.0, &[1, 9, 10], 8),
        turn_at(3.0, &[1, 2, 3], 8),
    ];
    let (_fixture, trace_dir) = write_trace_dir(&[trace("flat-split", requests)]);
    let fixture = tempfile::tempdir().expect("config tempdir");
    let config = fixture.path().join("benchmark.json");
    fs::write(
        &config,
        serde_json::to_vec_pretty(&weka_config(
            &h.mock.url,
            &trace_dir,
            0.0,
            json!([{"name": "profiling", "type": "concurrency", "concurrency": 1,
                    "requests": 4}]),
        ))
        .expect("serialize config"),
    )
    .expect("write config");

    let result = run_trajectory(&h, &config);
    assert!(
        result.success(),
        "trajectory flat-split replay failed: {}",
        result.stderr
    );

    let raw = result.artifacts.raw_records();
    assert_eq!(
        raw.len(),
        4,
        "two main turns plus two split flat turns: {raw:#?}"
    );

    let row_for = |conversation: &str, turn_index: u64| -> &Value {
        raw.iter()
            .find(|rec| {
                rec["metadata"]["conversation_id"] == conversation
                    && rec["metadata"]["turn_index"] == turn_index
            })
            .unwrap_or_else(|| {
                panic!("no raw record for {conversation} turn {turn_index}: {raw:#?}")
            })
    };
    // Every row names the ORIGINAL trace and runs under the authored
    // profiling phase; no row carries an inner index (neither the main chain
    // nor a flat worker chain has a nested request list — only
    // `weka_subagent` children do).
    for row in &raw {
        let metadata = &row["metadata"];
        assert_eq!(metadata["source_trace_id"], "flat-split", "{row}");
        assert_eq!(metadata["phase_index"], 0, "{row}");
        assert_eq!(metadata["profiling_index"], 0, "{row}");
        assert_eq!(metadata["phase_name"], "profiling", "{row}");
        assert_eq!(metadata["phase_kind"], "profiling", "{row}");
        assert_eq!(metadata["was_cancelled"], false, "{row}");
        assert!(
            metadata.get("source_inner_idx").is_none(),
            "main/flat turns carry no inner index: {row}"
        );
    }

    // Main conversation head turn: outer == turn (no divergence is possible
    // at the trace head).
    let main0 = &row_for("flat-split", 0)["metadata"];
    assert_eq!(main0["source_kind"], "weka_main", "{main0}");
    assert_eq!(main0["source_outer_idx"], 0, "{main0}");
    // Main conversation turn ordinal 1 is the ORIGINAL outer 3: the split
    // consumed outers 1-2, so the dense ordinal and the source coordinate
    // diverge.
    let main1 = &row_for("flat-split", 1)["metadata"];
    assert_eq!(main1["source_kind"], "weka_main", "{main1}");
    assert_eq!(main1["source_outer_idx"], 3, "{main1}");
    assert_ne!(
        main1["source_outer_idx"], main1["turn_index"],
        "post-split main rows must keep the original outer index: {main1}"
    );

    // Split flat worker chain: dense turn ordinals 0/1 over ORIGINAL outers
    // 1/2, tagged `weka_flat` — every row's source coordinate diverges from
    // its conversation turn ordinal.
    let flat0 = &row_for("flat-split::fa:000", 0)["metadata"];
    assert_eq!(flat0["source_kind"], "weka_flat", "{flat0}");
    assert_eq!(flat0["source_outer_idx"], 1, "{flat0}");
    assert_ne!(
        flat0["source_outer_idx"], flat0["turn_index"],
        "flat chain rows must keep the original outer index: {flat0}"
    );
    let flat1 = &row_for("flat-split::fa:000", 1)["metadata"];
    assert_eq!(flat1["source_kind"], "weka_flat", "{flat1}");
    assert_eq!(flat1["source_outer_idx"], 2, "{flat1}");
    assert_ne!(
        flat1["source_outer_idx"], flat1["turn_index"],
        "flat chain rows must keep the original outer index: {flat1}"
    );

    // The per-record metric export carries the same coordinates and phase
    // identity for every row (joined by x_request_id inside the helper), so
    // the flat-chain leg of the identity holds on both export surfaces.
    assert_metric_rows_mirror_raw_identity(&result, &raw);
}

fn prefix_cache_worker_fixture() -> Vec<Value> {
    let lane_a: [&[u64]; 5] = [&[1], &[1, 2], &[1, 2, 3], &[1, 2, 3, 4], &[1, 2, 3, 4, 5]];
    let lane_b: [&[u64]; 5] = [
        &[101],
        &[101, 102, 103],
        &[101, 102, 103, 104, 105],
        &[101, 102, 103, 104, 105, 106],
        &[101, 102, 103, 104, 105, 106, 107],
    ];
    [
        trace(
            "prefix-a",
            lane_a
                .iter()
                .enumerate()
                .map(|(index, hashes)| {
                    turn_at(index as f64, hashes, if index == 3 { 9 } else { 8 })
                })
                .collect(),
        ),
        trace(
            "prefix-b",
            lane_b
                .iter()
                .enumerate()
                .map(|(index, hashes)| {
                    turn_at(index as f64, hashes, if index == 3 { 9 } else { 8 })
                })
                .collect(),
        ),
    ]
    .into()
}

fn assert_prefix_cache_ratio(metric: &Value, hits: i64, total: i64) {
    assert_eq!(metric["unit"], "%", "{metric:#?}");
    assert_eq!(metric["sum"].as_i64(), Some(hits), "{metric:#?}");
    assert_eq!(metric["count"].as_i64(), Some(total), "{metric:#?}");
    let expected = 100.0 * hits as f64 / total as f64;
    assert_eq!(metric["avg"].as_f64(), Some(expected), "{metric:#?}");
    for key in ["min", "max", "std", "p50", "p99", "current"] {
        assert!(metric.get(key).is_none(), "unexpected {key}: {metric:#?}");
    }
}

fn assert_prefix_cache_csv(csv: &str, hits: i64, total: i64) {
    let rows: Vec<_> = csv
        .lines()
        .filter_map(|line| line.strip_prefix("Theoretical Prefix Cache Hit (%),"))
        .collect();
    assert_eq!(rows.len(), 1, "{csv}");
    let expected = format!("{:.2}", 100.0 * hits as f64 / total as f64);
    assert_eq!(rows[0].split(',').next(), Some(expected.as_str()), "{csv}");
}

#[tokio::test]
async fn trajectory_two_http_workers_export_weighted_prefix_totals() {
    for exact_fold in ["1", "0"] {
        let mut mock_config = tuned_mock_config(5.0, 0.0);
        mock_config.request_capture_capacity = 16;
        let h = AIPerfHarness::new_with(mock_config).await;
        let (_traces, trace_dir) = write_trace_dir(&prefix_cache_worker_fixture());
        let config_dir = tempfile::tempdir().expect("prefix config dir");
        let config_path = config_dir.path().join("benchmark.json");
        let mut config = weka_config(
            &h.mock.url,
            &trace_dir,
            0.5,
            json!([{"name": "profiling", "kind": "profiling", "type": "concurrency",
                    "concurrency": 2, "requests": 4}]),
        );
        config["benchmark"]["endpoint"]["useServerTokenCount"] = json!(true);
        fs::write(&config_path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
        let result = h.run_env_timeout_in_artifact_dir(
            &format!(
                "--config {} --replay-engine trajectory --dispatch centralized \
                 --workers-max 2 --export-level raw --no-server-metrics \
                 --no-gpu-telemetry --ui none",
                config_path.display(),
            ),
            &[("AIPERF_RUNTIME_EXACT_FOLD", exact_fold)],
            300,
            h.artifact_path(),
        );
        assert!(result.success(), "fold={exact_fold}: {}", result.stderr);
        let native = result.artifacts.native_json();
        assert_eq!(native["run"]["requested_workers"], 2, "{native:#?}");
        assert_eq!(native["run"]["executed_workers"], 2, "{native:#?}");
        let captures = h.mock.state.request_captures();
        let chat: Vec<_> = captures
            .iter()
            .filter(|capture| capture.route == "/v1/chat/completions")
            .collect();
        assert_eq!(chat.len(), 6, "actual HTTP requests: {chat:?}");
        let raw = result.artifacts.raw_records();
        assert_eq!(raw.len(), 6, "{raw:#?}");
        let workers: std::collections::BTreeSet<_> = raw
            .iter()
            .map(|row| {
                row["metadata"]["worker_id"]
                    .as_str()
                    .expect("executing worker id")
            })
            .collect();
        assert_eq!(
            workers,
            std::collections::BTreeSet::from(["rust-0", "rust-1"]),
            "both worker placement identities must be observed: {raw:#?}"
        );
        for id in ["prefix-a", "prefix-b"] {
            let warmup: Vec<_> = raw
                .iter()
                .filter(|row| {
                    row["metadata"]["source_trace_id"] == id
                        && row["metadata"]["phase_kind"] == "warmup"
                })
                .collect();
            assert_eq!(warmup.len(), 1, "{raw:#?}");
            assert_eq!(warmup[0]["metadata"]["turn_index"], 1, "{raw:#?}");
            assert_eq!(output_cap(warmup[0]), 1, "{raw:#?}");
            let profiling: Vec<_> = raw
                .iter()
                .filter(|row| {
                    row["metadata"]["source_trace_id"] == id
                        && row["metadata"]["phase_kind"] == "profiling"
                })
                .collect();
            assert_eq!(profiling.len(), 2, "{raw:#?}");
            let turns: std::collections::BTreeSet<_> = profiling
                .iter()
                .map(|row| {
                    row["metadata"]["turn_index"]
                        .as_u64()
                        .expect("original turn index")
                })
                .collect();
            assert_eq!(turns, std::collections::BTreeSet::from([2, 3]), "{raw:#?}");
            assert!(
                profiling
                    .iter()
                    .all(|row| row.get("error").is_none_or(Value::is_null)),
                "success producer expected: {raw:#?}"
            );
        }
        let summary = result.artifacts.json();
        // Source-derived table: original1 primers 1/2+1/3;
        // original2,3 profiling 2/3+3/4+3/5+5/6. Never average per-row ratios.
        assert_prefix_cache_ratio(&summary["theoretical_prefix_cache_hit"], 13, 18);
        assert_prefix_cache_ratio(
            &summary["warmup_metrics"]["theoretical_prefix_cache_hit"],
            2,
            5,
        );
        assert!(summary.get("theoretical_prefix_cache_hit_rate").is_none());
        assert_prefix_cache_csv(&result.artifacts.csv(), 13, 18);
        assert_metric_rows_mirror_raw_identity(&result, &raw);
        assert!(
            !result.artifacts.dir.join("phases").exists(),
            "one authored profile plus synthetic warmup remains a singleton"
        );
    }
}

#[derive(Clone, Copy, Debug)]
enum PrefixHttpProducerCase {
    Content,
    EmptyBody,
    DoneOnly,
    UsageOnly,
    ServerError,
    ShortContent,
}

impl PrefixHttpProducerCase {
    fn excludes_turn_three(self) -> bool {
        matches!(
            self,
            Self::EmptyBody | Self::DoneOnly | Self::UsageOnly | Self::ServerError
        )
    }
}

fn prefix_http_content_sse(output_tokens: u64) -> String {
    let content = json!({
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {"content": "ok"}, "finish_reason": null}],
    });
    let terminal = json!({
        "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 8, "completion_tokens": output_tokens,
                  "total_tokens": 8 + output_tokens},
    });
    format!("data: {content}\n\ndata: {terminal}\n\ndata: [DONE]\n\n")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn trajectory_two_http_workers_prefix_eligibility_uses_actual_content_and_errors() {
    use axum::{
        Router,
        http::{StatusCode, header},
        routing::post,
    };
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };

    for producer in [
        PrefixHttpProducerCase::Content,
        PrefixHttpProducerCase::EmptyBody,
        PrefixHttpProducerCase::DoneOnly,
        PrefixHttpProducerCase::UsageOnly,
        PrefixHttpProducerCase::ServerError,
        PrefixHttpProducerCase::ShortContent,
    ] {
        for exact_fold in ["1", "0"] {
            let requests = Arc::new(AtomicUsize::new(0));
            let seen = requests.clone();
            let app = Router::new().route("/v1/chat/completions", post(
                move |axum::Json(body): axum::Json<Value>| {
                    let seen = seen.clone();
                    async move {
                        seen.fetch_add(1, Ordering::SeqCst);
                        let cap = match (body.get("max_tokens"), body.get("max_completion_tokens")) {
                            (Some(left), Some(right)) => {
                                assert_eq!(left, right, "contradictory wire caps: {body}");
                                left.as_u64().expect("output cap integer")
                            }
                            (Some(only), None) | (None, Some(only)) => only.as_u64().unwrap(),
                            (None, None) => panic!("missing output cap: {body}"),
                        };
                        assert!([1, 8, 9].contains(&cap), "unexpected request: {body}");
                        // cap1 is the mandatory primer; cap8 is original turn2.
                        // Always keep those healthy. Only original turn3 (cap9)
                        // selects the producer under test, independent of HTTP order.
                        if cap != 9 {
                            return (StatusCode::OK, [(header::CONTENT_TYPE, "text/event-stream")],
                                    prefix_http_content_sse(cap));
                        }
                        match producer {
                            PrefixHttpProducerCase::Content => (
                                StatusCode::OK, [(header::CONTENT_TYPE, "text/event-stream")],
                                prefix_http_content_sse(cap),
                            ),
                            PrefixHttpProducerCase::ShortContent => (
                                StatusCode::OK, [(header::CONTENT_TYPE, "text/event-stream")],
                                prefix_http_content_sse(1),
                            ),
                            PrefixHttpProducerCase::EmptyBody => (
                                StatusCode::OK, [(header::CONTENT_TYPE, "text/event-stream")], String::new(),
                            ),
                            PrefixHttpProducerCase::DoneOnly => (
                                StatusCode::OK, [(header::CONTENT_TYPE, "text/event-stream")],
                                "data: [DONE]\n\n".to_owned(),
                            ),
                            PrefixHttpProducerCase::UsageOnly => {
                                let event = json!({
                                    "object": "chat.completion.chunk",
                                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                                    "usage": {"prompt_tokens": 8, "completion_tokens": 9, "total_tokens": 17},
                                });
                                (StatusCode::OK, [(header::CONTENT_TYPE, "text/event-stream")],
                                 format!("data: {event}\n\ndata: [DONE]\n\n"))
                            }
                            PrefixHttpProducerCase::ServerError => (
                                StatusCode::INTERNAL_SERVER_ERROR,
                                [(header::CONTENT_TYPE, "application/json")],
                                json!({"error": {"message": "fixture failure",
                                    "type": "server_error", "code": "fixture_error"}}).to_string(),
                            ),
                        }
                    }
                },
            ));
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let url = format!("http://{}", listener.local_addr().unwrap());
            let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });

            let h = AIPerfHarness::new().await;
            let (_traces, trace_dir) = write_trace_dir(&prefix_cache_worker_fixture());
            let config_dir = tempfile::tempdir().unwrap();
            let config_path = config_dir.path().join("benchmark.json");
            let mut config = weka_config(
                &url,
                &trace_dir,
                0.5,
                json!([
                    {"name": "profiling", "kind": "profiling", "type": "concurrency",
                     "concurrency": 2, "requests": 4}
                ]),
            );
            config["benchmark"]["endpoint"]["useServerTokenCount"] = json!(true);
            config["benchmark"]["endpoint"]["waitForModelTimeout"] = json!(0.0);
            fs::write(&config_path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
            let result = h.run_env_timeout_in_artifact_dir(
                &format!(
                    "--config {} --replay-engine trajectory --dispatch centralized \
                    --workers-max 2 --export-level raw --no-server-metrics \
                    --no-gpu-telemetry --ui none",
                    config_path.display()
                ),
                &[("AIPERF_RUNTIME_EXACT_FOLD", exact_fold)],
                300,
                h.artifact_path(),
            );
            server.abort();
            assert!(
                result.success(),
                "{producer:?}, fold={exact_fold}: {}",
                result.stderr
            );
            assert_eq!(
                requests.load(Ordering::SeqCst),
                6,
                "{producer:?}: {}",
                result.stderr
            );
            let topology = result.artifacts.native_json();
            assert_eq!(topology["run"]["executed_workers"], 2, "{topology:#?}");
            let raw = result.artifacts.raw_records();
            assert_eq!(raw.len(), 6, "{producer:?}: {raw:#?}");
            assert_metric_rows_mirror_raw_identity(&result, &raw);
            let metric_rows = result.artifacts.jsonl();
            let metric_by_id: std::collections::BTreeMap<_, _> = metric_rows
                .iter()
                .map(|row| (row["metadata"]["x_request_id"].as_str().unwrap(), row))
                .collect();
            for id in ["prefix-a", "prefix-b"] {
                let profile: Vec<_> = raw
                    .iter()
                    .filter(|row| {
                        row["metadata"]["source_trace_id"] == id
                            && row["metadata"]["phase_kind"] == "profiling"
                    })
                    .collect();
                assert_eq!(profile.len(), 2, "{raw:#?}");
                let turns: std::collections::BTreeSet<_> = profile
                    .iter()
                    .map(|row| row["metadata"]["turn_index"].as_u64().unwrap())
                    .collect();
                assert_eq!(turns, std::collections::BTreeSet::from([2, 3]), "{raw:#?}");
                let good = profile
                    .iter()
                    .find(|row| row["metadata"]["turn_index"] == 2)
                    .unwrap();
                assert!(good.get("error").is_none_or(Value::is_null), "{good:#?}");
                assert!(
                    !good["responses"].as_array().unwrap().is_empty(),
                    "{good:#?}"
                );
                let good_metric = metric_by_id[good["metadata"]["x_request_id"].as_str().unwrap()];
                assert!(
                    good_metric["metrics"].get("request_latency").is_some(),
                    "{good_metric:#?}"
                );
                let selected = profile
                    .iter()
                    .find(|row| row["metadata"]["turn_index"] == 3)
                    .unwrap();
                let selected_metric =
                    metric_by_id[selected["metadata"]["x_request_id"].as_str().unwrap()];
                if producer.excludes_turn_three() {
                    assert!(
                        selected.get("error").is_some_and(|error| !error.is_null()),
                        "{selected:#?}"
                    );
                    assert!(
                        selected_metric["metrics"]
                            .get("time_to_first_token")
                            .is_none(),
                        "{selected:#?}"
                    );
                    assert!(
                        selected_metric["metrics"].get("request_latency").is_none(),
                        "{selected:#?}"
                    );
                    if matches!(producer, PrefixHttpProducerCase::ServerError) {
                        assert_eq!(selected["status"], 500, "{selected:#?}");
                        let expected_message = json!({"error": {
                            "message": "fixture failure",
                            "type": "server_error",
                            "code": "fixture_error",
                        }})
                        .to_string();
                        let responses = selected["responses"].as_array().unwrap();
                        // This fixture selects no artifact contract: Native
                        // retains bodies. Explicit AgentX omission is covered by
                        // test_selected_profile_artifacts with its admitted recipe.
                        assert_eq!(responses.len(), 1, "{selected:#?}");
                        assert_eq!(responses[0]["text"], expected_message, "{selected:#?}");
                        assert_eq!(responses[0]["content_type"], "application/json");
                        for row in [*selected, selected_metric] {
                            assert_eq!(row["error"]["type"], "Internal Server Error", "{row:#?}");
                            assert_eq!(row["error"]["code"], 500, "{row:#?}");
                            assert_eq!(row["error"]["message"], expected_message, "{row:#?}");
                        }
                    } else {
                        assert_eq!(selected["status"], 200, "{selected:#?}");
                        assert_eq!(
                            selected["error"]["type"], "InvalidInferenceResultError",
                            "{selected:#?}"
                        );
                    }
                } else {
                    assert!(
                        selected.get("error").is_none_or(Value::is_null),
                        "{selected:#?}"
                    );
                    assert!(
                        selected_metric["metrics"].get("request_latency").is_some(),
                        "{selected:#?}"
                    );
                }
                if matches!(producer, PrefixHttpProducerCase::UsageOnly) {
                    assert!(
                        selected["responses"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .flat_map(|response| response["packets"]
                                .as_array()
                                .expect("raw SSE packets"))
                            .filter(|packet| packet["name"] == "data")
                            .filter_map(|packet| serde_json::from_str::<Value>(
                                packet["value"].as_str().expect("SSE data text")
                            )
                            .ok())
                            .any(|event| event["usage"]["completion_tokens"] == 9),
                        "positive usage trap must be present on actual wire: {selected:#?}"
                    );
                }
            }
            let (hits, total, successes) = if producer.excludes_turn_three() {
                (5, 8, 2.0)
            } else {
                (13, 18, 4.0)
            };
            let summary = result.artifacts.json();
            assert_prefix_cache_ratio(&summary["theoretical_prefix_cache_hit"], hits, total);
            assert_prefix_cache_ratio(
                &summary["warmup_metrics"]["theoretical_prefix_cache_hit"],
                2,
                5,
            );
            assert_eq!(
                summary["request_count"]["avg"].as_f64(),
                Some(successes),
                "{summary:#?}"
            );
            if producer.excludes_turn_three() {
                assert_eq!(
                    summary["error_request_count"]["avg"].as_f64(),
                    Some(2.0),
                    "{summary:#?}"
                );
            }
            assert_prefix_cache_csv(&result.artifacts.csv(), hits, total);
        }
    }
}

mod prefix_cancellation_http {
    //! Public CLI cancellation boundaries for original-turn prefix-cache operands.
    use super::*;
    use axum::{
        Router,
        http::{HeaderMap, StatusCode, header},
        routing::post,
    };
    use std::collections::{BTreeMap, BTreeSet};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicBool, Ordering},
    };

    #[derive(Clone, Debug)]
    struct WireRequest {
        id: String,
        cap: u64,
    }

    struct PrefixServer {
        url: String,
        requests: Arc<Mutex<Vec<WireRequest>>>,
        held_pair_ready: Arc<AtomicBool>,
        release: tokio::sync::watch::Sender<bool>,
        task: tokio::task::JoinHandle<()>,
    }

    impl Drop for PrefixServer {
        fn drop(&mut self) {
            self.release.send_replace(true);
            self.task.abort();
        }
    }

    async fn prefix_server(hold_turn_three: bool) -> PrefixServer {
        let requests = Arc::new(Mutex::new(Vec::with_capacity(6)));
        let held_pair_ready = Arc::new(AtomicBool::new(false));
        let pair = Arc::new(tokio::sync::Barrier::new(2));
        let (release, _) = tokio::sync::watch::channel(false);
        let release_handler = release.clone();
        let seen = requests.clone();
        let ready = held_pair_ready.clone();
        let app = Router::new().route(
            "/v1/chat/completions",
            post(
                move |headers: HeaderMap, axum::Json(body): axum::Json<Value>| {
                    let seen = seen.clone();
                    let ready = ready.clone();
                    let pair = pair.clone();
                    let mut release = release_handler.subscribe();
                    async move {
                        let id = headers
                            .get("x-request-id")
                            .expect("native request id header")
                            .to_str()
                            .unwrap()
                            .to_owned();
                        uuid::Uuid::parse_str(&id).expect("actual wire UUID");
                        let cap = output_cap(&json!({"payload": body}));
                        assert!([1, 8, 9].contains(&cap), "unexpected output cap {cap}");
                        {
                            let mut seen = seen.lock().unwrap();
                            assert!(seen.len() < 6, "unexpected extra HTTP request: {seen:?}");
                            seen.push(WireRequest { id, cap });
                        }
                        if hold_turn_three && cap == 9 {
                            // Both selected request bodies have reached real handlers.
                            // No response headers or SSE bytes are sent: the native
                            // policy timer or public SIGINT must end these requests.
                            if !*release.borrow() {
                                tokio::select! {
                                    _ = pair.wait() => ready.store(true, Ordering::SeqCst),
                                    _ = release.changed() => {}
                                }
                            }
                            if !*release.borrow() {
                                let _ = release.changed().await;
                            }
                        }
                        (
                            StatusCode::OK,
                            [(header::CONTENT_TYPE, "text/event-stream")],
                            prefix_http_content_sse(cap),
                        )
                    }
                },
            ),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let task = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        PrefixServer {
            url,
            requests,
            held_pair_ready,
            release,
            task,
        }
    }

    fn config_file(
        server: &PrefixServer,
        trace_dir: &str,
        dir: &std::path::Path,
    ) -> std::path::PathBuf {
        let path = dir.join("benchmark.json");
        let mut config = weka_config(
            &server.url,
            trace_dir,
            0.5,
            json!([
                {"name": "profiling", "kind": "profiling", "type": "concurrency",
                 "concurrency": 2, "requests": 4}
            ]),
        );
        config["benchmark"]["endpoint"]["useServerTokenCount"] = json!(true);
        config["benchmark"]["endpoint"]["waitForModelTimeout"] = json!(0.0);
        fs::write(&path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
        path
    }

    fn cli_args(config: &std::path::Path) -> String {
        format!(
            "--config {} --replay-engine trajectory --dispatch centralized \
                 --workers-max 2 --export-level raw --no-server-metrics \
                 --no-gpu-telemetry --ui none",
            config.display()
        )
    }

    fn wire_requests(server: &PrefixServer) -> Vec<WireRequest> {
        let requests = server.requests.lock().unwrap().clone();
        assert_eq!(requests.len(), 6, "{requests:?}");
        let ids: BTreeSet<_> = requests.iter().map(|request| request.id.as_str()).collect();
        assert_eq!(ids.len(), 6, "duplicate wire UUIDs: {requests:?}");
        for cap in [1, 8, 9] {
            assert_eq!(
                requests.iter().filter(|request| request.cap == cap).count(),
                2,
                "{requests:?}"
            );
        }
        requests
    }

    fn assert_surviving_population(
        result: &RunResult,
        raw: &[Value],
        wire: &[WireRequest],
        turn_three_recorded: bool,
    ) {
        assert_metric_rows_mirror_raw_identity(result, raw);
        let metric_rows = result.artifacts.jsonl();
        let metric_by_id: BTreeMap<_, _> = metric_rows
            .iter()
            .map(|row| (row["metadata"]["x_request_id"].as_str().unwrap(), row))
            .collect();
        let wire_by_id: BTreeMap<_, _> = wire
            .iter()
            .map(|request| (request.id.as_str(), request.cap))
            .collect();
        assert_eq!(
            raw.len(),
            if turn_three_recorded { 6 } else { 4 },
            "{raw:#?}"
        );
        let topology = result.artifacts.native_json();
        assert_eq!(topology["run"]["requested_workers"], 2, "{topology:#?}");
        assert_eq!(topology["run"]["executed_workers"], 2, "{topology:#?}");
        let workers: BTreeSet<_> = raw
            .iter()
            .map(|row| row["metadata"]["worker_id"].as_str().unwrap())
            .collect();
        assert_eq!(workers, BTreeSet::from(["rust-0", "rust-1"]), "{raw:#?}");
        for row in raw {
            let id = row["metadata"]["x_request_id"].as_str().unwrap();
            assert_eq!(
                wire_by_id.get(id).copied(),
                Some(output_cap(row)),
                "{row:#?}"
            );
        }
        for source in ["prefix-a", "prefix-b"] {
            let rows: Vec<_> = raw
                .iter()
                .filter(|row| row["metadata"]["source_trace_id"] == source)
                .collect();
            assert_eq!(
                rows.len(),
                if turn_three_recorded { 3 } else { 2 },
                "{raw:#?}"
            );
            for (index, cap, phase) in [(1, 1, "warmup"), (2, 8, "profiling")] {
                let row = rows
                    .iter()
                    .find(|row| row["metadata"]["turn_index"] == index)
                    .expect("completed original turn");
                assert_eq!(row["metadata"]["source_outer_idx"], index, "{row:#?}");
                assert_eq!(row["metadata"]["phase_kind"], phase, "{row:#?}");
                assert_eq!(row["metadata"]["was_cancelled"], false, "{row:#?}");
                assert_eq!(output_cap(row), cap, "{row:#?}");
                assert!(row.get("error").is_none_or(Value::is_null), "{row:#?}");
                let metric = metric_by_id[row["metadata"]["x_request_id"].as_str().unwrap()];
                assert!(
                    metric.get("error").is_none_or(Value::is_null),
                    "{metric:#?}"
                );
                assert!(
                    metric["metrics"].get("request_latency").is_some(),
                    "{metric:#?}"
                );
            }
            let selected: Vec<_> = rows
                .iter()
                .filter(|row| row["metadata"]["turn_index"] == 3)
                .collect();
            assert_eq!(selected.len(), usize::from(turn_three_recorded), "{raw:#?}");
            assert!(
                rows.iter()
                    .all(|row| row["metadata"]["turn_index"] != 0
                        && row["metadata"]["turn_index"] != 4),
                "{raw:#?}"
            );
        }
    }

    /// A 100% policy arms every profiling request, but healthy responses win
    /// before its post-send deadline. Only cap9 handlers remain unanswered.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn trajectory_http_policy_499_is_recorded_but_adds_no_prefix_blocks() {
        for exact_fold in ["1", "0"] {
            for hold_turn_three in [false, true] {
                let server = prefix_server(hold_turn_three).await;
                let h = AIPerfHarness::new().await;
                let (_traces, trace_dir) = write_trace_dir(&prefix_cache_worker_fixture());
                let dir = tempfile::tempdir().unwrap();
                let config = config_file(&server, &trace_dir, dir.path());
                let result = h.run_env_timeout_in_artifact_dir(
                    &format!(
                        "{} --request-cancellation-rate 100 --request-cancellation-delay 2",
                        cli_args(&config)
                    ),
                    &[("AIPERF_RUNTIME_EXACT_FOLD", exact_fold)],
                    60,
                    h.artifact_path(),
                );
                assert!(
                    result.success(),
                    "hold={hold_turn_three}, fold={exact_fold}: {}",
                    result.stderr
                );
                assert_eq!(
                    server.held_pair_ready.load(Ordering::SeqCst),
                    hold_turn_three,
                    "both selected HTTP handlers must enter before the held case ends"
                );
                let wire = wire_requests(&server);
                let raw = result.artifacts.raw_records();
                assert_surviving_population(&result, &raw, &wire, true);
                let metric_rows = result.artifacts.jsonl();
                let metric_by_id: BTreeMap<_, _> = metric_rows
                    .iter()
                    .map(|row| (row["metadata"]["x_request_id"].as_str().unwrap(), row))
                    .collect();
                for request in wire.iter().filter(|request| request.cap == 9) {
                    let row = raw
                        .iter()
                        .find(|row| row["metadata"]["x_request_id"] == request.id)
                        .expect("policy return has a raw row for its actual wire UUID");
                    let metric = metric_by_id[request.id.as_str()];
                    assert_eq!(row["metadata"]["turn_index"], 3, "{row:#?}");
                    assert_eq!(row["metadata"]["source_outer_idx"], 3, "{row:#?}");
                    assert_eq!(row["metadata"]["phase_kind"], "profiling", "{row:#?}");
                    assert_eq!(
                        row["metadata"]["was_cancelled"], hold_turn_three,
                        "{row:#?}"
                    );
                    if hold_turn_three {
                        for record in [row, metric] {
                            assert_eq!(record["error"]["code"], 499, "{record:#?}");
                            assert_eq!(
                                record["error"]["type"], "RequestCancellationError",
                                "{record:#?}"
                            );
                        }
                        for name in [
                            "request_latency",
                            "time_to_first_token",
                            "output_sequence_length",
                        ] {
                            assert!(metric["metrics"].get(name).is_none(), "{metric:#?}");
                        }
                    } else {
                        assert!(row.get("error").is_none_or(Value::is_null), "{row:#?}");
                        assert!(
                            metric["metrics"].get("request_latency").is_some(),
                            "{metric:#?}"
                        );
                    }
                }
                let (hits, total, successes) = if hold_turn_three {
                    (5, 8, 2.0)
                } else {
                    (13, 18, 4.0)
                };
                let summary = result.artifacts.json();
                assert_eq!(
                    summary["was_cancelled"], false,
                    "request policy is not phase abandonment: {summary:#?}"
                );
                assert_eq!(
                    summary["request_count"]["avg"].as_f64(),
                    Some(successes),
                    "{summary:#?}"
                );
                if hold_turn_three {
                    assert_eq!(
                        summary["error_request_count"]["avg"].as_f64(),
                        Some(2.0),
                        "{summary:#?}"
                    );
                } else {
                    assert!(summary["error_request_count"].is_null(), "{summary:#?}");
                }
                assert_prefix_cache_ratio(&summary["theoretical_prefix_cache_hit"], hits, total);
                assert_prefix_cache_ratio(
                    &summary["warmup_metrics"]["theoretical_prefix_cache_hit"],
                    2,
                    5,
                );
                assert_prefix_cache_csv(&result.artifacts.csv(), hits, total);
            }
        }
    }

    /// SIGINT is gated on the actual two cap9 handlers, not elapsed time or
    /// a start log. Both original2 completions and the primers already returned.
    #[cfg(unix)]
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn trajectory_http_sigint_discards_held_uuid_records_and_prefix_blocks() {
        use crate::e2e::test_ctrl_c_cancellation::{Shutdown, run_with_shutdown_gate_when};
        use std::time::Duration;

        for exact_fold in ["1", "0"] {
            for hold_turn_three in [false, true] {
                let server = prefix_server(hold_turn_three).await;
                let h = AIPerfHarness::new().await;
                let (_traces, trace_dir) = write_trace_dir(&prefix_cache_worker_fixture());
                let dir = tempfile::tempdir().unwrap();
                let config = config_file(&server, &trace_dir, dir.path());
                let result = if hold_turn_three {
                    run_with_shutdown_gate_when(
                        &h,
                        &cli_args(&config),
                        Duration::ZERO,
                        1,
                        0,
                        false,
                        Shutdown::Interrupt,
                        true,
                        Some(Duration::from_secs(10)),
                        &[("AIPERF_RUNTIME_EXACT_FOLD", exact_fold)],
                        || server.held_pair_ready.load(Ordering::SeqCst),
                    )
                } else {
                    h.run_env_timeout_in_artifact_dir(
                        &cli_args(&config),
                        &[("AIPERF_RUNTIME_EXACT_FOLD", exact_fold)],
                        60,
                        h.artifact_path(),
                    )
                };
                assert_eq!(
                    result.exit_code,
                    0, // A clean single-run SIGINT partial export keeps its reporting outcome.
                    "hold={hold_turn_three}, fold={exact_fold}: {}",
                    result.stderr
                );
                assert_eq!(
                    server.held_pair_ready.load(Ordering::SeqCst),
                    hold_turn_three
                );
                let wire = wire_requests(&server);
                let raw = result.artifacts.raw_records();
                assert_surviving_population(&result, &raw, &wire, !hold_turn_three);
                let metric_rows = result.artifacts.jsonl();
                for request in wire.iter().filter(|request| request.cap == 9) {
                    let raw_count = raw
                        .iter()
                        .filter(|row| row["metadata"]["x_request_id"] == request.id)
                        .count();
                    let metric_count = metric_rows
                        .iter()
                        .filter(|row| row["metadata"]["x_request_id"] == request.id)
                        .count();
                    let expected = usize::from(!hold_turn_three);
                    assert_eq!(
                        raw_count, expected,
                        "abandoned wire UUID {}: {raw:#?}",
                        request.id
                    );
                    assert_eq!(
                        metric_count, expected,
                        "abandoned wire UUID {}: {metric_rows:#?}",
                        request.id
                    );
                }
                assert!(
                    raw.iter()
                        .chain(metric_rows.iter())
                        .all(|row| row.get("error").is_none_or(Value::is_null)),
                    "phase abandonment must not synthesize a499 row: {raw:#?}"
                );
                let (hits, total, successes) = if hold_turn_three {
                    (5, 8, 2.0)
                } else {
                    (13, 18, 4.0)
                };
                let summary = result.artifacts.json();
                assert_eq!(summary["was_cancelled"], hold_turn_three, "{summary:#?}");
                assert_eq!(
                    summary["request_count"]["avg"].as_f64(),
                    Some(successes),
                    "{summary:#?}"
                );
                assert!(summary["error_request_count"].is_null(), "{summary:#?}");
                assert_prefix_cache_ratio(&summary["theoretical_prefix_cache_hit"], hits, total);
                assert_prefix_cache_ratio(
                    &summary["warmup_metrics"]["theoretical_prefix_cache_hit"],
                    2,
                    5,
                );
                assert_prefix_cache_csv(&result.artifacts.csv(), hits, total);
            }
        }
    }
}

/// Native-only columnar/CSV projection hygiene; the pinned Python oracle's
/// records formats are JSONL only.
fn assert_native_format_identity(result: &RunResult, raw: &[Value]) {
    use arrow::array::{Array, BooleanArray, Int64Array, StringArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::collections::{BTreeMap, BTreeSet};

    let metric_rows = result.artifacts.jsonl();
    let by_id: BTreeMap<_, _> = metric_rows
        .iter()
        .map(|row| {
            (
                row["metadata"]["x_request_id"].as_str().unwrap(),
                &row["metadata"],
            )
        })
        .collect();
    assert_eq!(by_id.len(), metric_rows.len(), "duplicate JSONL UUID");
    assert_eq!(metric_rows.len(), raw.len());
    let parquet_path = result
        .artifacts
        .find_file("**/profile_export.parquet")
        .expect("requested Parquet artifact, not a feature-off skip");
    let reader = ParquetRecordBatchReaderBuilder::try_new(fs::File::open(parquet_path).unwrap())
        .unwrap()
        .build()
        .unwrap();
    let mut seen = BTreeSet::new();
    for batch in reader {
        let batch = batch.unwrap();
        let schema = batch.schema();
        let ids = batch
            .column(schema.index_of("x_request_id").unwrap())
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for index in 0..batch.num_rows() {
            let id = ids.value(index);
            assert!(seen.insert(id.to_owned()), "duplicate Parquet UUID {id}");
            let metadata = by_id.get(id).expect("Parquet UUID exists in JSONL");
            for key in [
                "session_num",
                "x_correlation_id",
                "conversation_id",
                "turn_index",
                "agent_depth",
                "parent_correlation_id",
                "root_correlation_id",
                "source_trace_id",
                "source_outer_idx",
                "source_inner_idx",
                "source_kind",
                "phase_index",
                "profiling_index",
                "phase_name",
                "phase_kind",
                "benchmark_phase",
                "was_cancelled",
            ] {
                let column = batch.column(schema.index_of(key).unwrap());
                let expected = metadata.get(key);
                assert_eq!(column.is_null(index), expected.is_none(), "{id}: {key}");
                if let Some(expected) = expected {
                    assert!(
                        !expected.is_null(),
                        "JSONL must omit None, not emit null: {key}"
                    );
                    if let Some(strings) = column.as_any().downcast_ref::<StringArray>() {
                        assert_eq!(Some(strings.value(index)), expected.as_str(), "{id}: {key}");
                    } else if let Some(integers) = column.as_any().downcast_ref::<Int64Array>() {
                        assert_eq!(
                            Some(integers.value(index)),
                            expected.as_i64(),
                            "{id}: {key}"
                        );
                    } else if let Some(bools) = column.as_any().downcast_ref::<BooleanArray>() {
                        assert_eq!(Some(bools.value(index)), expected.as_bool(), "{id}: {key}");
                    } else {
                        panic!("identity column must retain integer/string/bool kind: {key}");
                    }
                }
            }
        }
    }
    assert_eq!(seen.len(), by_id.len(), "Parquet/JSONL UUID bijection");

    let csv_path = result
        .artifacts
        .find_file("**/profile_export_records.csv")
        .unwrap();
    let csv = fs::read_to_string(csv_path).unwrap();
    // All inspected fixture cells are ASCII identifiers or integer/bool values.
    // Only the fixed metadata prefix is split here; quoted metric/error tails
    // are not parsed and this is not a general CSV-quoting witness.
    let mut lines = csv.lines();
    let header: Vec<_> = lines.next().unwrap().split(',').collect();
    let id_column = header
        .iter()
        .position(|key| *key == "x_request_id")
        .unwrap();
    let mut csv_seen = BTreeSet::new();
    for line in lines {
        let cells: Vec<_> = line.split(',').collect();
        let id = cells[id_column];
        assert!(csv_seen.insert(id), "duplicate CSV UUID {id}");
        let metadata = by_id.get(id).expect("CSV UUID exists in JSONL");
        for key in [
            "session_num",
            "x_correlation_id",
            "conversation_id",
            "turn_index",
            "source_trace_id",
            "source_outer_idx",
            "source_inner_idx",
            "source_kind",
            "phase_index",
            "profiling_index",
            "phase_name",
            "phase_kind",
            "benchmark_phase",
            "was_cancelled",
        ] {
            let column = header.iter().position(|name| *name == key).unwrap();
            let expected = match metadata.get(key) {
                None => String::new(),
                Some(Value::String(value)) => value.clone(),
                Some(value) => value.to_string(),
            };
            assert!(!expected.contains([',', '"', '\n', '\r']));
            assert_eq!(cells[column], expected, "{id}: {key}");
        }
    }
    assert_eq!(csv_seen.len(), by_id.len(), "CSV/JSONL UUID bijection");
}

/// Expectations for phase identity derive from the authored input positions,
/// independently of the record serializer: optional authored warmup consumes
/// ordinal zero, synthetic warmup consumes no authored ordinal, and profiling
/// ordinals remain dense. Exercise both actual writer implementations.
#[tokio::test]
async fn trajectory_authored_phase_identity_reaches_jsonl_csv_and_parquet() {
    for exact_fold in ["1", "0"] {
        for skipped_authored_warmup in [false, true] {
            let h = AIPerfHarness::new().await;
            let requests = (0..5)
                .map(|index| turn_at(index as f64, &(1..=index as u64 + 1).collect::<Vec<_>>(), 8))
                .collect();
            let (_traces, trace_dir) = write_trace_dir(&[trace("format-trace", requests)]);
            let mut phases = vec![];
            if skipped_authored_warmup {
                phases.push(
                    json!({"name":"warmup", "kind":"warmup", "type":"concurrency",
                    "concurrency":1, "requests":1, "exclude_from_results":true}),
                );
            }
            for name in ["profile-a", "profile-b"] {
                phases.push(
                    json!({"name":name, "kind":"profiling", "type":"concurrency",
                    "concurrency":1, "requests":2}),
                );
            }
            let mut config = weka_config(&h.mock.url, &trace_dir, 0.5, json!(phases));
            config["benchmark"]["artifacts"]["records"] = json!(["jsonl", "csv", "parquet"]);
            let dir = tempfile::tempdir().unwrap();
            let config_path = dir.path().join("benchmark.json");
            fs::write(&config_path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
            // The config authors raw records and all three formats. An export-level
            // override would replace that selection and drop CSV and Parquet.
            let result = h.run_env_timeout_in_artifact_dir(
                &format!(
                    "--config {} --replay-engine trajectory --dispatch centralized --ui none \
                    --server-metrics-formats json jsonl --server-metrics {}/metrics",
                    config_path.display(),
                    h.mock.url
                ),
                &[("AIPERF_RUNTIME_EXACT_FOLD", exact_fold)],
                300,
                h.artifact_path(),
            );
            assert!(
                result.success(),
                "fold={exact_fold}, skip={skipped_authored_warmup}: {}",
                result.stderr
            );
            let raw = result.artifacts.raw_records();
            let warmup: Vec<_> = raw
                .iter()
                .filter(|row| row["metadata"]["phase_kind"] == "warmup")
                .collect();
            assert_eq!(warmup.len(), 1, "one original-turn-1 primer");
            assert_eq!(warmup[0]["metadata"]["turn_index"], 1);
            for key in [
                "phase_index",
                "phase_name",
                "profiling_index",
                "source_inner_idx",
                "parent_correlation_id",
            ] {
                assert!(
                    warmup[0]["metadata"].get(key).is_none(),
                    "absent, not null: {key}"
                );
            }
            for row in &raw {
                let metadata = &row["metadata"];
                let correlation = metadata["x_correlation_id"].as_str().unwrap();
                uuid::Uuid::parse_str(correlation)
                    .expect("runtime session UUID, never template id");
                assert_eq!(metadata["conversation_id"], "format-trace");
                assert_ne!(correlation, "format-trace");
                assert_eq!(metadata["root_correlation_id"], correlation);
                assert!(metadata.get("parent_correlation_id").is_none());
                assert_eq!(metadata["source_outer_idx"], metadata["turn_index"]);
                assert_eq!(metadata["source_trace_id"], "format-trace");
            }
            let first_authored = usize::from(skipped_authored_warmup);
            let manifest = result.artifacts.read_json_file("**/phase_manifest.json");
            let entries = manifest["phases"].as_array().unwrap();
            assert_eq!(entries.len(), 2);
            for (profiling, name) in ["profile-a", "profile-b"].into_iter().enumerate() {
                let rows = phase_rows(&raw, name);
                assert_eq!(rows.len(), 2);
                for row in rows {
                    assert_eq!(row["metadata"]["phase_index"], first_authored + profiling);
                    assert_eq!(row["metadata"]["profiling_index"], profiling);
                }
                assert_eq!(
                    entries[profiling]["phase_index"],
                    first_authored + profiling
                );
                assert_eq!(entries[profiling]["profiling_index"], profiling);
                for artifact in ["metrics_json", "metrics_csv", "server_metrics_json"] {
                    let relative = entries[profiling][artifact].as_str().unwrap();
                    assert!(
                        result.artifacts.dir.join(relative).is_file(),
                        "{artifact}: {relative}"
                    );
                }
                let server = result
                    .artifacts
                    .read_json_file(entries[profiling]["server_metrics_json"].as_str().unwrap());
                assert_eq!(server["phase"]["phase_index"], first_authored + profiling);
                assert_eq!(server["phase"]["profiling_index"], profiling);
                assert_eq!(server["phase"]["phase_name"], name);
                assert_eq!(server["phase"]["phase_kind"], "profiling");
                assert_eq!(server["phase"]["was_cancelled"], false);
                assert!(server["phase"].get("start_ns").is_some());
                assert!(server["phase"].get("end_ns").is_some());
            }
            assert_metric_rows_mirror_raw_identity(&result, &raw);
            assert_native_format_identity(&result, &raw);
        }
    }
}

/// The 11 `BranchStats` keys in oracle field order (AgentX 1.1
/// `common/models/branch_stats.py:14-24` at `0ed3616cc`).
const BRANCH_STATS_KEYS: [&str; 11] = [
    "children_spawned",
    "children_completed",
    "children_errored",
    "children_truncated",
    "children_delayed",
    "parents_suspended",
    "parents_resumed",
    "parents_failed_due_to_child_error",
    "joins_suppressed",
    "graphs_admitted",
    "graphs_completed_to_end",
];

/// One summary's `branch_stats` as ordered counters, asserting the exact key set.
fn branch_counters(summary: &Value, scope: &str) -> Vec<u64> {
    let stats = summary["branch_stats"]
        .as_object()
        .unwrap_or_else(|| panic!("{scope}: branch_stats object missing: {summary:#}"));
    assert_eq!(
        stats.keys().map(String::as_str).collect::<Vec<_>>(),
        BRANCH_STATS_KEYS,
        "{scope}: oracle field set and order"
    );
    BRANCH_STATS_KEYS
        .iter()
        .map(|key| stats[*key].as_u64().expect("integer counter"))
        .collect()
}

/// Against AgentX 1.1: every
/// concrete phase summary carries its own phase-local `branch_stats`
/// (`records/records_manager.py:2556`, `exporters/exporter_manager.py:322`),
/// and the run-level object is the SUM of every profiling instance
/// (`records_manager.py:1683-1692,1730-1747`), not the latest one.
#[tokio::test]
async fn trajectory_branch_stats_sum_profiling_phases_and_reach_phase_summaries() {
    let h = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        no_tokenizer: true,
        random_seed: Some(7),
        ..MockServerConfig::default()
    })
    .await;
    let trace_doc = trace(
        "branch-trace",
        vec![
            turn_at(0.0, &[1], 8),
            subagent_marker(0.5, "agent_001", &[2]),
            turn_at(1.0, &[1, 3], 8),
        ],
    );
    let (_traces, trace_dir) = write_trace_dir(&[trace_doc]);
    let phases = json!([
        {"name":"profile-a", "kind":"profiling", "type":"concurrency",
         "concurrency":1, "requests":3},
        {"name":"profile-b", "kind":"profiling", "type":"concurrency",
         "concurrency":1, "requests":3},
    ]);
    let config = weka_config(&h.mock.url, &trace_dir, 0.0, phases);
    let dir = tempfile::tempdir().unwrap();
    let config_path = dir.path().join("benchmark.json");
    fs::write(&config_path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();
    let result = run_trajectory(&h, &config_path);
    assert!(result.success(), "{}", result.stderr);

    let manifest = result.artifacts.read_json_file("**/phase_manifest.json");
    let entries = manifest["phases"].as_array().unwrap();
    assert_eq!(entries.len(), 2, "{manifest:#}");
    let mut per_phase = Vec::new();
    for (entry, name) in entries.iter().zip(["profile-a", "profile-b"]) {
        assert_eq!(entry["phase_name"], name);
        let summary = result
            .artifacts
            .read_json_file(entry["metrics_json"].as_str().unwrap());
        per_phase.push(branch_counters(&summary, name));
    }
    let run_level = branch_counters(&result.artifacts.json(), "run-level");
    let summed: Vec<u64> = (0..BRANCH_STATS_KEYS.len())
        .map(|index| per_phase.iter().map(|counters| counters[index]).sum())
        .collect();
    assert_eq!(run_level, summed, "per-phase: {per_phase:?}");
    // Non-vacuous: both phases actually spawned the subagent, so the sum is
    // distinguishable from a latest-phase-only selection.
    for (counters, name) in per_phase.iter().zip(["profile-a", "profile-b"]) {
        assert!(counters[0] > 0, "{name} spawned no child: {counters:?}");
    }
    assert_ne!(run_level, per_phase[1], "run level must not be latest-only");
}
