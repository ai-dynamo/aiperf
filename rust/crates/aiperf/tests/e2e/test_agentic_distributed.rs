// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(unix)]

//! Distributed (centralized) trajectory-engine WEKA `agentic_replay` across worker groups.
//!
//! The controller runs the agentic driver and routes every turn as one
//! node-level credit; worker groups rebuild each node from their own compiled
//! dataset and own its record. The acceptance bar is that the records a
//! distributed run produces are the records a single-process run produces.
//!
//! # What "the same records" means here
//!
//! Two single-process runs of the same seeded agentic replay already differ in
//! fields that are not functions of the workload: wall/monotonic timestamps and
//! latencies, and the v4 UUIDs the driver mints for tree, session and request
//! identities. [`canonical_records`] therefore drops timing and replaces every
//! minted identity by its *relation* — each record is grouped under its tree
//! instance root, and a child carries its parent session's conversation id —
//! and everything the records export (phase identity, conversation, turn,
//! depth, source coordinates, cancellation, error, and the full request
//! payload sent to the server) is compared byte for byte. The SPAWN flag is
//! not exported on records, so it is carried on the node and stamped on the
//! worker's turn but is **not** compared here. The control test proves the
//! projection is deterministic by comparing two single-process runs; the
//! distributed tests compare 1 and 3 worker groups against a single-process run.
//!
//! Byte parity needs a workload whose executed node set does not depend on
//! return timing, so those runs use finite replay ([`Shape::Finite`]). Finite
//! replay starts every root at its first turn and never recycles, so it
//! exercises no warmup primers, no warmup handoff and no recycling: those
//! paths across worker groups are covered **only by counts** (the budgeted
//! mid-trajectory run: execution, exact budget spend and warmup-record count),
//! never by byte parity. Under a request budget with recycling, which turns
//! fit inside the budget depends on when replies return — a distributed run's
//! extra controller round trip can legitimately select different turns, as a
//! slower single-process host could. Phase-deadline cancellation is covered
//! by the grace-expiry run.

use crate::common;
use common::*;
use serde_json::{Map, Value, json};
use std::collections::BTreeMap;
use std::path::Path;

/// One 64-token block, so `in` is an exact multiple of `hash_ids.len()`.
const BLOCK: u64 = 64;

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
        "requests": [turn_at(0.0, hashes, 8), turn_at(0.05, &[hashes[0], 90], 8)],
    })
}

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

/// A small corpus with plain multi-turn roots and a subagent (DAG child), with
/// distinct recorded offsets so no two dispatches tie on the issue clock.
pub(crate) fn write_agentic_corpus() -> tempfile::TempDir {
    let dir = tempfile::tempdir().expect("weka fixture tempdir");
    let traces = [
        trace(
            "alpha",
            vec![
                turn_at(0.0, &[1], 8),
                turn_at(0.13, &[1, 2], 8),
                turn_at(0.29, &[1, 2, 3], 8),
                turn_at(0.47, &[1, 2, 3, 4], 8),
            ],
        ),
        trace(
            "beta",
            vec![
                turn_at(0.0, &[11], 8),
                subagent_marker(0.07, "agent-1", &[11, 12]),
                turn_at(0.37, &[11, 13], 8),
                turn_at(0.61, &[11, 13, 14], 8),
            ],
        ),
        trace(
            "gamma",
            vec![turn_at(0.0, &[21], 8), turn_at(0.19, &[21, 22], 8)],
        ),
    ];
    for (index, document) in traces.iter().enumerate() {
        std::fs::write(
            dir.path().join(format!("trace-{index:03}.json")),
            serde_json::to_vec(document).expect("serialize weka trace"),
        )
        .expect("write weka trace");
    }
    dir
}

/// The small local tokenizer every topology loads, so no run depends on a
/// model-sized vocabulary or a network cache.
fn local_tokenizer() -> std::path::PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/random_range_tokenizer_zero_special")
}

/// How a fixture run selects and bounds its agentic work.
#[derive(Clone, Copy)]
pub(crate) enum Shape {
    /// `finiteReplay`: every distinct root replays once from its recorded turn
    /// 0, subagents included, with no recycling, and the phase ends when every
    /// tree drains. The executed node set is a function of the workload alone,
    /// which is what a byte-for-byte record comparison needs.
    Finite,
    /// Lanes start mid-trajectory (warmup primes the preceding turn as routed
    /// nodes, then hands the instances to profiling), recycle, and stop at a
    /// request budget. Which turns land inside the budget depends on return
    /// timing, so this shape proves execution and accounting, not byte parity.
    BudgetedMidTrajectory,
    /// A one-second profiling phase with no grace period over a server that
    /// answers 600 ms after each request: each lane's first turns complete
    /// well inside the deadline, and the turns released after them are still
    /// in flight at it. A single process cancels those at the deadline and
    /// records them as cancelled, so the distributed run must cancel them on
    /// their worker groups too rather than let them complete.
    GraceExpiry,
}

/// One config for every topology: only `worker_groups` and the shape vary.
pub(crate) fn agentic_config(
    mock_url: &str,
    trace_dir: &Path,
    worker_groups: u32,
    shape: Shape,
) -> String {
    let tokenizer = local_tokenizer();
    let (ratio, finite, phase) = match shape {
        Shape::Finite => (
            0.0,
            true,
            json!({"name": "profiling", "type": "concurrency", "concurrency": 2}),
        ),
        Shape::BudgetedMidTrajectory => (
            0.5,
            false,
            json!({"name": "profiling", "type": "concurrency", "concurrency": 2,
                   "requests": 9}),
        ),
        Shape::GraceExpiry => (
            0.0,
            false,
            json!({"name": "profiling", "type": "concurrency", "concurrency": 2,
                   "duration": 1.0, "grace_period": 0.0}),
        ),
    };
    json!({
        "schemaVersion": "2.0",
        "randomSeed": 7,
        "benchmark": {
            "model": "test-model",
            "tokenizer": {"name": tokenizer},
            "endpoint": {"url": mock_url, "type": "chat", "streaming": true,
                          "use_server_token_count": true},
            "trajectoryStartMinRatio": ratio,
            "trajectoryStartMaxRatio": ratio,
            "finiteReplay": finite,
            "dataset": {"type": "file", "path": trace_dir, "format": "weka_trace"},
            "phases": [phase],
            "artifacts": {"records": ["jsonl"], "raw": true},
        },
        "runtime": {"worker_groups": worker_groups, "dispatch": "centralized", "ui": "none"},
    })
    .to_string()
}

/// Metadata fields that are pure functions of the workload and its schedule.
const IDENTITY_FIELDS: [&str; 15] = [
    "benchmark_phase",
    "phase_index",
    "phase_name",
    "phase_kind",
    "profiling_index",
    "conversation_id",
    "turn_index",
    "agent_depth",
    "was_cancelled",
    "source_trace_id",
    "source_outer_idx",
    "source_inner_idx",
    "source_kind",
    "cache_bust_target",
    "error",
];

/// Cache-bust markers embed the run's benchmark id; normalize only their
/// 12-hex digest so the marker's placement and shape are still compared.
fn normalize_markers(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(start) = rest.find("[rid:") {
        let (head, tail) = rest.split_at(start + "[rid:".len());
        out.push_str(head);
        let digest_len = tail
            .bytes()
            .take(12)
            .take_while(u8::is_ascii_hexdigit)
            .count();
        if digest_len == 12 {
            out.push_str("<digest>");
            rest = &tail[12..];
        } else {
            rest = tail;
        }
    }
    out.push_str(rest);
    out
}

fn normalize_value(value: &Value) -> Value {
    match value {
        Value::String(text) => Value::String(normalize_markers(text)),
        Value::Array(items) => Value::Array(items.iter().map(normalize_value).collect()),
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(key, value)| (key.clone(), normalize_value(value)))
                .collect(),
        ),
        other => other.clone(),
    }
}

/// The topology- and run-instance-independent content of a run's raw records,
/// as canonical bytes. See the module documentation for exactly what is kept.
pub(crate) fn canonical_records(raw: &[Value]) -> Vec<u8> {
    // Session id -> conversation id, to express parent links structurally.
    let conversation_of: BTreeMap<&str, &str> = raw
        .iter()
        .filter_map(|row| {
            Some((
                row["metadata"]["x_correlation_id"].as_str()?,
                row["metadata"]["conversation_id"].as_str()?,
            ))
        })
        .collect();
    let mut trees: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    for row in raw {
        let metadata = &row["metadata"];
        let mut projected = Map::new();
        for field in IDENTITY_FIELDS {
            if let Some(value) = metadata.get(field) {
                projected.insert(field.to_owned(), normalize_value(value));
            }
        }
        if let Some(marker) = metadata.get("cache_bust_marker") {
            projected.insert("cache_bust_marker".into(), normalize_value(marker));
        }
        projected.insert(
            "parent_conversation".into(),
            metadata["parent_correlation_id"]
                .as_str()
                .map_or(Value::Null, |parent| {
                    conversation_of
                        .get(parent)
                        .map_or_else(|| json!("<unrecorded parent>"), |id| json!(id))
                }),
        );
        projected.insert(
            "payload".into(),
            normalize_value(row.get("payload").unwrap_or(&Value::Null)),
        );
        trees
            .entry(
                metadata["root_correlation_id"]
                    .as_str()
                    .unwrap_or("<rootless>"),
            )
            .or_default()
            .push(serde_json::to_string(&Value::Object(projected)).expect("encode row"));
    }
    // One signature per tree instance, its rows sorted; then the multiset of
    // instances sorted. Instance identities themselves are minted v4 ids.
    let mut instances: Vec<Vec<String>> = trees
        .into_values()
        .map(|mut rows| {
            rows.sort();
            rows
        })
        .collect();
    instances.sort();
    serde_json::to_vec_pretty(&instances).expect("encode canonical records")
}

/// Every minted identity must still be internally consistent: a child's parent
/// session must belong to the same tree instance, and every session belongs to
/// exactly one tree instance.
pub(crate) fn assert_identity_relations(label: &str, raw: &[Value]) {
    let mut root_of: BTreeMap<&str, &str> = BTreeMap::new();
    for row in raw {
        let metadata = &row["metadata"];
        let (Some(session), Some(root)) = (
            metadata["x_correlation_id"].as_str(),
            metadata["root_correlation_id"].as_str(),
        ) else {
            panic!("{label}: agentic record lacks session or root identity: {row:#}");
        };
        let previous = root_of.insert(session, root);
        assert!(
            previous.is_none_or(|previous| previous == root),
            "{label}: session {session} appears under two tree instances"
        );
    }
    for row in raw {
        let metadata = &row["metadata"];
        if let Some(parent) = metadata["parent_correlation_id"].as_str()
            && let Some(parent_root) = root_of.get(parent)
        {
            assert_eq!(
                Some(*parent_root),
                metadata["root_correlation_id"].as_str(),
                "{label}: a child's parent session belongs to another tree instance"
            );
        }
    }
}

fn walk_files(root: &Path) -> Vec<String> {
    let mut files = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(&directory) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
            } else {
                files.push(path.display().to_string());
            }
        }
    }
    files.sort();
    files
}

/// The fixture must exercise what the proof claims: profiling records (the
/// synthesized warmup barrier exports none), multi-turn roots, a subagent
/// child linked to its parent, and real request payloads on every record.
fn assert_projection_is_substantive(raw: &[Value]) {
    let phases: std::collections::BTreeSet<&str> = raw
        .iter()
        .filter_map(|row| row["metadata"]["phase_name"].as_str())
        .collect();
    assert!(
        phases.contains("profiling"),
        "the profiling phase must produce records: {phases:?}"
    );
    assert!(
        raw.iter()
            .any(|row| row["metadata"]["turn_index"].as_u64() >= Some(1)),
        "a continuation turn must be replayed"
    );
    assert!(
        raw.iter().any(|row| {
            row["metadata"]["agent_depth"].as_u64() >= Some(1)
                && row["metadata"]["parent_correlation_id"].is_string()
        }),
        "a subagent child linked to its parent must be replayed"
    );
    assert!(
        raw.iter().all(|row| row["payload"]["messages"]
            .as_array()
            .is_some_and(|m| !m.is_empty())),
        "every record must carry its request payload"
    );
}

/// Assert a run succeeded and hand back its raw records.
pub(crate) fn successful_raw(label: &str, result: &RunResult) -> Vec<Value> {
    assert!(
        result.success(),
        "{label} failed (exit {}):\nstdout:\n{}\nstderr:\n{}",
        result.exit_code,
        result.stdout,
        result.stderr
    );
    if result
        .artifacts
        .find_file("**/*profile_export_raw.jsonl")
        .is_none()
    {
        let files: Vec<String> = walk_files(&result.artifacts.dir);
        panic!(
            "{label} wrote no raw records; artifacts: {files:#?}\nstdout:\n{}\nstderr:\n{}",
            result.stdout, result.stderr
        );
    }
    let raw = result.artifacts.raw_records();
    assert!(!raw.is_empty(), "{label} produced no raw records");
    assert_identity_relations(label, &raw);
    raw
}

/// The controller's `distributed-run.json`, rewritten when the report commits.
fn distributed_run_shape(result: &RunResult) -> Value {
    let path = result
        .artifacts
        .find_file("**/distributed-run.json")
        .expect("a run behind the controller writes distributed-run.json");
    serde_json::from_slice(&std::fs::read(path).expect("read distributed-run.json"))
        .expect("distributed-run.json decodes")
}

/// A worker group that cannot rebuild a node byte-identically
/// refuses it, and the controller fails the run with that worker group's cause
/// as its primary failure text, not a liveness eviction or a bare exit status.
/// The debug-only `AIPERF_TEST_AGENTIC_NODE_DIGEST_SKEW` hook makes every
/// worker group's expected digest differ, exactly as a tokenizer or corpus
/// mismatch would.
#[tokio::test]
async fn agentic_node_refusal_fails_the_run_with_the_worker_groups_cause() {
    let corpus = write_agentic_corpus();
    let harness = AIPerfHarness::new().await;
    let directory = tempfile::tempdir().expect("config tempdir");
    let config = directory.path().join("agentic.json");
    std::fs::write(
        &config,
        agentic_config(&harness.mock.url, corpus.path(), 3, Shape::Finite),
    )
    .expect("write config");
    let result = harness.run_env_timeout_in_artifact_dir(
        &format!(
            "--config {} --replay-engine trajectory --export-level raw --ui none --tokenizer {}",
            config.display(),
            local_tokenizer().display()
        ),
        &[("AIPERF_TEST_AGENTIC_NODE_DIGEST_SKEW", "1")],
        300,
        harness.artifact_path(),
    );
    let output = format!("stdout:\n{}\nstderr:\n{}", result.stdout, result.stderr);
    assert!(
        !result.success(),
        "a refused node must fail the run\n{output}"
    );
    assert!(
        output.contains("refused agentic replay node credit")
            && output.contains("different request body content than the controller built"),
        "the run's failure must name the worker group's refusal cause\n{output}"
    );
    assert!(
        !output.contains("liveness eviction"),
        "a refusal must not be reported as a liveness eviction\n{output}"
    );
    if let Some(path) = result.artifacts.find_file("**/distributed-run.json") {
        let shape: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        assert_ne!(
            shape["outcome"], "completed",
            "a failed run must not be labelled completed: {shape}"
        );
    }
}

/// Run on the local launcher: one worker group takes the direct single-process
/// path; more than one runs behind the controller.
///
/// The harness owns the artifact directory, so it is returned alongside the
/// result and must outlive every read of it.
pub(crate) async fn run_local(
    worker_groups: u32,
    trace_dir: &Path,
    shape: Shape,
) -> (AIPerfHarness, RunResult) {
    let harness = match shape {
        // First turns finish by ~0.6 s; their continuations are abandoned.
        Shape::GraceExpiry => {
            AIPerfHarness::new_with(aiperf_mock_server::config::MockServerConfig {
                ttft: 600.0,
                itl: 0.0,
                ttft_jitter_cv: 0.0,
                itl_jitter_cv: 0.0,
                no_tokenizer: true,
                ..Default::default()
            })
            .await
        }
        Shape::Finite | Shape::BudgetedMidTrajectory => AIPerfHarness::new().await,
    };
    let directory = tempfile::tempdir().expect("config tempdir");
    let config = directory.path().join("agentic.json");
    std::fs::write(
        &config,
        agentic_config(&harness.mock.url, trace_dir, worker_groups, shape),
    )
    .expect("write config");
    let result = harness.run_timeout(
        &format!(
            "--config {} --replay-engine trajectory --export-level raw --ui none --tokenizer {}",
            config.display(),
            local_tokenizer().display()
        ),
        300,
    );
    (harness, result)
}

/// The canonical projection is a deterministic function of the workload: two
/// single-process runs agree on it. Without this control a distributed match
/// could be an artifact of a projection that hides real differences.
#[tokio::test]
async fn agentic_finite_replay_single_process_canonical_records_are_deterministic() {
    let corpus = write_agentic_corpus();
    let (_first_harness, first) = run_local(1, corpus.path(), Shape::Finite).await;
    let (_second_harness, second) = run_local(1, corpus.path(), Shape::Finite).await;
    for result in [&first, &second] {
        assert!(
            result
                .artifacts
                .find_file("**/distributed-heartbeat.json")
                .is_none(),
            "a 1-worker-group run on the local launcher takes the single-process path"
        );
    }
    let first = successful_raw("single-process run 1", &first);
    let second = successful_raw("single-process run 2", &second);
    assert_projection_is_substantive(&first);
    // Sensitivity control: the projection must see a one-byte payload change
    // and a moved parent link, or an equality below would prove nothing.
    let mut perturbed = first.clone();
    let payload = perturbed[0]["payload"]
        .to_string()
        .replacen('{', "{\"x\":0,", 1);
    perturbed[0]["payload"] = serde_json::from_str(&payload).unwrap();
    assert_ne!(canonical_records(&perturbed), canonical_records(&first));
    let mut relinked = first.clone();
    let child = relinked
        .iter()
        .position(|row| row["metadata"]["parent_correlation_id"].is_string())
        .expect("a child record");
    relinked[child]["metadata"]["parent_correlation_id"] =
        relinked[child]["metadata"]["x_correlation_id"].clone();
    assert_ne!(canonical_records(&relinked), canonical_records(&first));
    assert_eq!(
        String::from_utf8(canonical_records(&first)).unwrap(),
        String::from_utf8(canonical_records(&second)).unwrap(),
        "two single-process agentic runs disagree on the canonical record projection"
    );
}

/// Three worker groups behind the controller produce exactly the canonical
/// records of a single-process run, and the work genuinely spread across groups.
#[tokio::test]
async fn agentic_finite_replay_three_worker_groups_match_single_process_records() {
    let corpus = write_agentic_corpus();
    let (_baseline_harness, baseline) = run_local(1, corpus.path(), Shape::Finite).await;
    let baseline = successful_raw("single-process baseline", &baseline);
    let (_distributed_harness, distributed) = run_local(3, corpus.path(), Shape::Finite).await;
    let distributed_raw = successful_raw("3-worker-group run", &distributed);
    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "--worker-groups 3 must run behind the controller:\nstdout:\n{}\nstderr:\n{}",
        distributed.stdout,
        distributed.stderr
    );
    assert_eq!(
        String::from_utf8(canonical_records(&distributed_raw)).unwrap(),
        String::from_utf8(canonical_records(&baseline)).unwrap(),
        "3-worker-group agentic records differ from the single-process run"
    );
    let shape = distributed_run_shape(&distributed);
    assert_eq!(
        shape["routing"], "controller_owned_agentic_nodes",
        "{shape}"
    );
    assert_eq!(shape["outcome"], "completed", "{shape}");
    assert_eq!(
        shape["single_process_parity"]["class"], "record_equivalent",
        "{shape}"
    );
    let executing_groups: std::collections::BTreeSet<String> = distributed_raw
        .iter()
        .filter_map(|row| row["metadata"]["worker_id"].as_str())
        .map(|worker| worker.split('-').take(2).collect::<Vec<_>>().join("-"))
        .collect();
    assert!(
        executing_groups.len() > 1,
        "agentic nodes must spread across worker groups, saw only {executing_groups:?}"
    );
}

/// A WEKA run that authors no `randomSeed`, an explicit `cache_bust` block and
/// the `builtin` tokenizer, on three local worker groups, must rebuild every
/// node exactly (no `input_length` drift) and spend the same budget as a
/// single process.
#[tokio::test]
async fn agentic_seedless_cache_bust_builtin_tokenizer_three_worker_groups_match_single_process() {
    let corpus = write_agentic_corpus();
    let run = |worker_groups: u32| {
        let corpus = corpus.path().to_owned();
        async move {
            let harness = AIPerfHarness::new().await;
            let mut config: Value = serde_json::from_str(&agentic_config(
                &harness.mock.url,
                &corpus,
                worker_groups,
                Shape::BudgetedMidTrajectory,
            ))
            .unwrap();
            // Seedless, as the cluster run was: the controller must lower the
            // corpus with the same derived seed every worker group carries.
            config.as_object_mut().unwrap().remove("randomSeed");
            config["benchmark"]["tokenizer"] = json!({"name": "builtin"});
            config["benchmark"]["dataset"]["cache_bust"] = json!({"target": "first_turn_prefix"});
            config["benchmark"]["dataset"]["synthesis"] =
                json!({"allow_dataset_wrap": true, "speedup_ratio": 1000});
            let directory = tempfile::tempdir().expect("config tempdir");
            let path = directory.path().join("agentic.json");
            std::fs::write(&path, config.to_string()).expect("write config");
            let result = harness.run_timeout(
                &format!(
                    "--config {} --replay-engine trajectory --export-level raw --ui none --tokenizer builtin",
                    path.display()
                ),
                300,
            );
            (harness, directory, result)
        }
    };
    let (_single_harness, _single_dir, single) = run(1).await;
    let single = successful_raw("single-process explicit cache-bust run", &single);
    let (_routed_harness, _routed_dir, routed) = run(3).await;
    let routed_raw = successful_raw("3-worker-group explicit cache-bust run", &routed);
    assert!(
        routed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "--worker-groups 3 must run behind the controller"
    );
    let profiling = |raw: &[Value]| {
        raw.iter()
            .filter(|row| row["metadata"]["phase_name"].as_str() == Some("profiling"))
            .count()
    };
    assert_eq!(profiling(&routed_raw), profiling(&single));
}

/// One worker group behind a real controller (the cross-host deployment
/// fixture: the controller and the worker group are separate processes over
/// the authenticated credit lane) produces exactly the canonical records of a
/// single-process run. The local launcher takes the direct path at one group,
/// so this is the only way to put a lone worker group behind the controller.
#[cfg_attr(
    target_os = "macos",
    ignore = "deployment listener/scratch custody fixture requires Linux"
)]
#[tokio::test]
async fn agentic_finite_replay_one_worker_group_behind_the_controller_matches_single_process_records()
 {
    use super::test_distributed_imported_session_shipping::{
        CrossHostDistributedFixture, distributed_process_fixture_lock,
    };
    let corpus = write_agentic_corpus();
    let (_baseline_harness, baseline) = run_local(1, corpus.path(), Shape::Finite).await;
    let baseline = successful_raw("single-process baseline", &baseline);

    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture.worker_group_count = 1;
    let config = agentic_config(&fixture.harness.mock.url, corpus.path(), 1, Shape::Finite);
    // The trajectory engine is the `weka_trace` default; nothing selects it.
    fixture.spawn_controller_with_config(false, &[], &config);
    let roles = std::fs::read_to_string(fixture.temporary.path().join("roles")).unwrap();
    for (id, role) in roles.lines().enumerate() {
        fixture.spawn_one_worker_group_with_env(id, Path::new(role), &[]);
    }
    // Agentic replay honours recorded trace timing (a warmup barrier, then
    // the profiling replay), and the debug-build controller lowers the corpus
    // and ships it before START, which outlasts the fixture's default budget.
    let distributed = fixture
        .wait_for_success_within(false, std::time::Duration::from_secs(120))
        .await;
    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "the lone worker group must run behind the controller"
    );
    let distributed_raw = successful_raw("1-worker-group controller run", &distributed);
    assert_eq!(
        String::from_utf8(canonical_records(&distributed_raw)).unwrap(),
        String::from_utf8(canonical_records(&baseline)).unwrap(),
        "1-worker-group agentic records behind the controller differ from the single-process run"
    );
}

/// A budgeted, recycling, mid-trajectory agentic run behind the controller
/// routes its warmup primers and profiling nodes across three worker groups
/// and spends exactly the authored request budget, like a single-process run.
/// The selected turns are return-timing dependent (see [`Shape`]), so records
/// are compared by count and structure here, not byte for byte.
#[tokio::test]
async fn agentic_budgeted_mid_trajectory_run_spends_its_budget_across_worker_groups_counts_only() {
    let corpus = write_agentic_corpus();
    let (_baseline_harness, baseline) =
        run_local(1, corpus.path(), Shape::BudgetedMidTrajectory).await;
    let baseline = successful_raw("single-process budgeted baseline", &baseline);
    let (_distributed_harness, distributed) =
        run_local(3, corpus.path(), Shape::BudgetedMidTrajectory).await;
    let distributed_raw = successful_raw("3-worker-group budgeted run", &distributed);
    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "--worker-groups 3 must run behind the controller"
    );
    let profiling = |raw: &[Value]| {
        raw.iter()
            .filter(|row| row["metadata"]["phase_name"].as_str() == Some("profiling"))
            .count()
    };
    let warmup = |raw: &[Value]| {
        raw.iter()
            .filter(|row| row["metadata"]["phase_name"].as_str() != Some("profiling"))
            .count()
    };
    assert_eq!(
        profiling(&baseline),
        9,
        "the single-process run spends its budget"
    );
    assert_eq!(
        profiling(&distributed_raw),
        9,
        "the distributed run spends exactly the authored request budget"
    );
    assert!(warmup(&baseline) > 0, "the fixture primes lanes in warmup");
    let shape = distributed_run_shape(&distributed);
    assert_eq!(shape["outcome"], "completed", "{shape}");
    assert_eq!(
        shape["single_process_parity"]["class"], "not_comparable",
        "a budgeted agentic run makes no record-level parity claim: {shape}"
    );
    assert_eq!(
        warmup(&distributed_raw),
        warmup(&baseline),
        "warmup primers are routed and recorded exactly as in a single process"
    );
}

/// A phase deadline with no grace reaches every routed node. The
/// runtime abandons in-flight turns through their per-credit tokens; the
/// controller must cancel each node on its worker group so it ends exactly as
/// a single process's would — cancelled at the deadline — rather than run to
/// completion and be recorded as a success. Replies take 600 ms, so the first
/// turns complete inside the one-second phase and the turns released after
/// them are in flight at its end: a dropped cancellation shows up as those
/// turns recorded as completed instead of cancelled.
#[tokio::test]
async fn agentic_phase_deadline_cancels_routed_nodes_like_a_single_process() {
    let corpus = write_agentic_corpus();
    let (_baseline_harness, baseline) = run_local(1, corpus.path(), Shape::GraceExpiry).await;
    let single = successful_raw("single-process grace-expiry run", &baseline);
    let (_distributed_harness, distributed) = run_local(3, corpus.path(), Shape::GraceExpiry).await;
    let routed = successful_raw("3-worker-group grace-expiry run", &distributed);
    assert!(
        distributed
            .artifacts
            .find_file("**/distributed-heartbeat.json")
            .is_some(),
        "--worker-groups 3 must run behind the controller"
    );
    // (conversation, turn, cancelled) for every profiling record.
    let profiling = |raw: &[Value]| -> Vec<(String, u64, bool)> {
        let mut rows: Vec<(String, u64, bool)> = raw
            .iter()
            .filter(|row| row["metadata"]["phase_name"].as_str() == Some("profiling"))
            .map(|row| {
                (
                    row["metadata"]["conversation_id"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned(),
                    row["metadata"]["turn_index"].as_u64().unwrap_or_default(),
                    row["metadata"]["was_cancelled"].as_bool().unwrap_or(false),
                )
            })
            .collect();
        rows.sort();
        rows
    };
    // Turns cut at the deadline are recorded as cancelled or dropped depending
    // on which side of the cancel their capture lands, in a single process
    // too, so only the COMPLETED set is a deterministic function of the
    // workload: the first turns (done at ~0.6 s). The turns released after
    // them are issued at ~0.7 s and cannot finish before the 1 s deadline
    // unless their cancellation never reaches the worker group.
    let completed = |rows: &[(String, u64, bool)]| -> Vec<(String, u64)> {
        rows.iter()
            .filter(|(_, _, cancelled)| !cancelled)
            .map(|(conversation, turn, _)| (conversation.clone(), *turn))
            .collect()
    };
    let routed_rows = profiling(&routed);
    let single = completed(&profiling(&single));
    let routed = completed(&routed_rows);
    // The cancellation must actually have happened on the routed side: at
    // least one node recorded as cancelled, none of them a node that also
    // completed, and every one a turn released after the first turns (a later
    // turn of a root conversation, or a subagent spawned by one).
    let routed_cancelled: Vec<(String, u64)> = routed_rows
        .iter()
        .filter(|(_, _, cancelled)| *cancelled)
        .map(|(conversation, turn, _)| (conversation.clone(), *turn))
        .collect();
    assert!(
        !routed_cancelled.is_empty(),
        "the routed run must record the deadline-cut nodes as cancelled: {routed_rows:?}"
    );
    assert!(
        routed_cancelled
            .iter()
            .all(|node| !routed.contains(node) && (node.1 > 0 || node.0.contains("::sa:"))),
        "only nodes released after the first turns may be cut at the deadline: \
         cancelled {routed_cancelled:?}, completed {routed:?}"
    );
    assert!(
        !single.is_empty() && single.iter().all(|(_, turn)| *turn == 0),
        "the fixture completes exactly the first turns inside the deadline: {single:?}"
    );
    assert_eq!(
        routed, single,
        "routed agentic nodes in flight at the phase deadline must be cancelled on their \
         worker groups, as in a single process, not run to completion"
    );
}
