// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
use crate::common;
use common::*;

// Full two-branch DAG topology coverage.

use serde_json::Value;

const FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/dag/full.dag.jsonl"
);

const ROOT_SYS: &str = "root system prompt";
const ROOT_USER: &str = "root user prompt";

const A0_USER_A: &str = "branch-a turn-0 user message A";
const A0_USER_B: &str = "branch-a turn-0 user message B";

const A1_USER_A: &str = "branch-a turn-1 user message A";
const A1_USER_B: &str = "branch-a turn-1 user message B";

const B0_USER: &str = "branch-b turn-0 user message";
const B1_USER: &str = "branch-b turn-1 user message";

/// Extract a string representation of a message content.
fn text_of(msg: &Value) -> Option<String> {
    match msg.get("content") {
        Some(Value::String(s)) => Some(s.clone()),
        Some(Value::Array(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(Value::as_str) {
                    out.push_str(t);
                } else if let Value::String(s) = p {
                    out.push_str(s);
                }
            }
            if out.is_empty() { None } else { Some(out) }
        }
        _ => None,
    }
}

/// Map a message list to (role, text) pairs.
fn roles_contents(messages: &Value) -> Vec<(Option<String>, Option<String>)> {
    messages
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|m| {
                    (
                        m.get("role").and_then(Value::as_str).map(String::from),
                        text_of(m),
                    )
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Identify a request by matching a unique literal from its payload.
fn classify(record: &Value) -> String {
    let msgs = &record["payload"]["messages"];
    let joined = msgs
        .as_array()
        .map(|arr| {
            arr.iter()
                .map(|m| text_of(m).unwrap_or_default())
                .collect::<Vec<_>>()
                .join(" || ")
        })
        .unwrap_or_default();

    if joined.contains(A1_USER_A) {
        return "branch-a-turn-1".into();
    }
    if joined.contains(A0_USER_A) {
        return "branch-a-turn-0".into();
    }
    if joined.contains(B1_USER) {
        return "branch-b-turn-1".into();
    }
    if joined.contains(B0_USER) {
        return "branch-b-turn-0".into();
    }
    if joined.contains(ROOT_USER) && !joined.contains(A0_USER_A) && !joined.contains(B0_USER) {
        return "root".into();
    }
    panic!("Unclassifiable record payload: {joined:?}");
}

/// Assert a record's wire-payload messages match the expected (role, content) sequence.
/// `None` expected content means "assistant content must be non-empty".
fn assert_messages(rec: &Value, expected: &[(&str, Option<&str>)], label: &str) {
    let got = roles_contents(&rec["payload"]["messages"]);
    assert_eq!(
        got.len(),
        expected.len(),
        "{label}: expected {} messages, got {}: {got:?}",
        expected.len(),
        got.len()
    );
    for (i, ((exp_role, exp_content), (g_role, g_content))) in
        expected.iter().zip(got.iter()).enumerate()
    {
        assert_eq!(
            g_role.as_deref(),
            Some(*exp_role),
            "{label}[{i}] role: expected {exp_role:?}, got {g_role:?}"
        );
        match exp_content {
            None => {
                assert!(
                    g_content.as_ref().map(|s| !s.is_empty()).unwrap_or(false),
                    "{label}[{i}]: assistant content must be non-empty"
                );
            }
            Some(exp) => {
                assert_eq!(
                    g_content.as_deref(),
                    Some(*exp),
                    "{label}[{i}] content: expected {exp:?}, got {g_content:?}"
                );
            }
        }
    }
}

fn ns(meta: &Value, key: &str) -> i64 {
    meta[key]
        .as_i64()
        .unwrap_or_else(|| panic!("metadata.{key} missing/non-int: {meta:?}"))
}

#[tokio::test]
async fn test_full_dag_payload_merge_and_stats() {
    assert!(
        std::path::Path::new(FIXTURE).exists(),
        "fixture missing: {FIXTURE}"
    );

    let h = AIPerfHarness::new().await;
    let r = h.run_timeout(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXTURE} \
             --custom-dataset-type dag_jsonl --num-conversations 1 --concurrency 1 \
             --workers-max 2 --export-level raw --ui simple",
            h.mock.url
        ),
        300,
    );

    assert!(r.success(), "run failed: {}", r.stderr);

    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 5, "Expected 5 raw records, got {}", raw.len());

    let mut by_kind: std::collections::HashMap<String, Vec<&Value>> =
        std::collections::HashMap::new();
    for rec in &raw {
        by_kind.entry(classify(rec)).or_default().push(rec);
    }

    let kinds: std::collections::HashSet<String> = by_kind.keys().cloned().collect();
    let expected_kinds: std::collections::HashSet<String> = [
        "root",
        "branch-a-turn-0",
        "branch-a-turn-1",
        "branch-b-turn-0",
        "branch-b-turn-1",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    assert_eq!(kinds, expected_kinds, "Unexpected record kinds: {kinds:?}");

    let root_rec = by_kind["root"][0];
    let a0 = by_kind["branch-a-turn-0"][0];
    let a1 = by_kind["branch-a-turn-1"][0];
    let b0 = by_kind["branch-b-turn-0"][0];
    let b1 = by_kind["branch-b-turn-1"][0];

    let root_corr = &root_rec["metadata"]["x_correlation_id"];
    let branch_a_corr = &a0["metadata"]["x_correlation_id"];
    let branch_b_corr = &b0["metadata"]["x_correlation_id"];

    assert!(!root_corr.is_null());
    assert!(!branch_a_corr.is_null());
    assert!(!branch_b_corr.is_null());

    let corr_set: std::collections::HashSet<String> = [root_corr, branch_a_corr, branch_b_corr]
        .iter()
        .map(|v| v.to_string())
        .collect();
    assert_eq!(corr_set.len(), 3);

    assert_eq!(&a1["metadata"]["x_correlation_id"], branch_a_corr);
    assert_eq!(&b1["metadata"]["x_correlation_id"], branch_b_corr);

    // The oracle omits None fields (`exclude_none`; native
    // `skip_serializing_if = "Option::is_none"` on the raw-record metadata), so
    // the root's parent_correlation_id must be ABSENT — `is_null()` on an
    // indexed key cannot distinguish omission from an explicit JSON null.
    assert!(
        root_rec["metadata"].get("parent_correlation_id").is_none(),
        "root record must omit parent_correlation_id (oracle exclude_none), got: {}",
        root_rec["metadata"]["parent_correlation_id"]
    );
    for rec in [a0, a1, b0, b1] {
        assert_eq!(&rec["metadata"]["parent_correlation_id"], root_corr);
    }

    assert_eq!(root_rec["metadata"]["agent_depth"], 0);
    for rec in [a0, a1, b0, b1] {
        assert_eq!(rec["metadata"]["agent_depth"], 1);
    }

    assert!(
        ns(&root_rec["metadata"], "request_end_monotonic_ns")
            <= ns(&a0["metadata"], "request_start_monotonic_ns")
    );
    assert!(
        ns(&root_rec["metadata"], "request_end_monotonic_ns")
            <= ns(&b0["metadata"], "request_start_monotonic_ns")
    );
    assert!(
        ns(&a0["metadata"], "request_end_monotonic_ns")
            <= ns(&a1["metadata"], "request_start_monotonic_ns")
    );
    assert!(
        ns(&b0["metadata"], "request_end_monotonic_ns")
            <= ns(&b1["metadata"], "request_start_monotonic_ns")
    );

    let sibling_skew_ns = (ns(&a0["metadata"], "request_start_monotonic_ns")
        - ns(&b0["metadata"], "request_start_monotonic_ns"))
    .abs();
    assert!(sibling_skew_ns < 2_000_000_000);

    assert_messages(
        root_rec,
        &[("system", Some(ROOT_SYS)), ("user", Some(ROOT_USER))],
        "root",
    );

    assert_messages(
        a0,
        &[
            ("system", Some(ROOT_SYS)),
            ("user", Some(ROOT_USER)),
            ("assistant", None),
            ("user", Some(A0_USER_A)),
            ("user", Some(A0_USER_B)),
        ],
        "branch-a turn 0",
    );

    assert_messages(
        a1,
        &[
            ("system", Some(ROOT_SYS)),
            ("user", Some(ROOT_USER)),
            ("assistant", None),
            ("user", Some(A0_USER_A)),
            ("user", Some(A0_USER_B)),
            ("assistant", None),
            ("user", Some(A1_USER_A)),
            ("user", Some(A1_USER_B)),
        ],
        "branch-a turn 1",
    );

    assert_messages(
        b0,
        &[
            ("system", Some(ROOT_SYS)),
            ("user", Some(ROOT_USER)),
            ("assistant", None),
            ("user", Some(B0_USER)),
        ],
        "branch-b turn 0",
    );

    assert_messages(
        b1,
        &[
            ("system", Some(ROOT_SYS)),
            ("user", Some(ROOT_USER)),
            ("assistant", None),
            ("user", Some(B0_USER)),
            ("assistant", None),
            ("user", Some(B1_USER)),
        ],
        "branch-b turn 1",
    );

    let json = r.artifacts.json();
    let branch_stats = &json["branch_stats"];
    assert!(!branch_stats.is_null(), "branch_stats must exist");
    assert_eq!(branch_stats["children_spawned"], 2);
    assert_eq!(branch_stats["children_completed"], 2);
    assert_eq!(branch_stats["children_errored"], 0);
    // Request-free orchestrator instances own these counters. This ordinary
    // request-bearing DAG has one root trace but no orchestrator instances.
    assert_eq!(branch_stats["graphs_admitted"], 0);
    assert_eq!(branch_stats["graphs_completed_to_end"], 0);

    let worker_ids: std::collections::HashSet<String> = raw
        .iter()
        .map(|rec| rec["metadata"]["worker_id"].to_string())
        .collect();
    assert_eq!(
        worker_ids.len(),
        1,
        "All 5 DAG requests must route to the same worker via sticky routing; saw workers {worker_ids:?}"
    );
}

const FIXED_SCHEDULE_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../tests/fixtures/dag/fixed_schedule.dag.jsonl"
);

/// A timestamped `dag_jsonl` corpus replays a recorded fixed schedule: every
/// turn dispatches at its absolute recorded instant from the run origin.
/// The fixture records `early` at 0/2 s and `late` at 1/3 s; a
/// delay anchored at each node's firable instant would instead dispatch
/// `late`'s second turn one second after its first.
#[tokio::test]
async fn test_dag_jsonl_fixed_schedule_replays_absolute_timestamps() {
    assert!(
        std::path::Path::new(FIXED_SCHEDULE_FIXTURE).exists(),
        "fixture missing: {FIXED_SCHEDULE_FIXTURE}"
    );

    let h = AIPerfHarness::new().await;
    let r = h.run_timeout(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXED_SCHEDULE_FIXTURE} \
             --custom-dataset-type dag_jsonl --fixed-schedule --num-conversations 2 \
             --export-level raw --ui simple",
            h.mock.url
        ),
        300,
    );
    assert!(r.success(), "run failed: {}", r.stderr);

    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 4, "expected 4 raw records, got {}", raw.len());
    // The native report counts every recorded turn, not one per conversation
    // line: the fixed-schedule request autofill must not cap a DAG replay.
    assert_eq!(r.artifacts.request_count(), 4.0, "report request_count");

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
    for (observed, recorded) in offsets.iter().zip([0.0, 1.0, 2.0, 3.0]) {
        assert!(
            (observed - recorded).abs() <= 0.5,
            "turn fired at t+{observed:.2}s, recorded t+{recorded:.1}s: {offsets:?}"
        );
    }
}

/// The same replay without `--custom-dataset-type`: the format resolver
/// detects the corpus as `dag_jsonl`, so the fixed-schedule request autofill
/// must not cap it at its two conversation lines either.
#[tokio::test]
async fn test_dag_jsonl_fixed_schedule_detected_format_replays_every_turn() {
    let h = AIPerfHarness::new().await;
    let r = h.run_timeout(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXED_SCHEDULE_FIXTURE} \
             --fixed-schedule --export-level raw --ui simple",
            h.mock.url
        ),
        300,
    );
    assert!(r.success(), "run failed: {}", r.stderr);
    assert_eq!(
        r.artifacts.raw_records().len(),
        4,
        "every recorded turn replays"
    );
    assert_eq!(r.artifacts.request_count(), 4.0, "report request_count");
}

/// A request-free orchestrator is also detected as `dag_jsonl` without an
/// explicit format flag. Its timestamped children supply timing, and autofill
/// replays both child turns instead of capping at the orchestrator row.
#[tokio::test]
async fn test_dag_jsonl_detected_orchestrator_replays_timestamped_children() {
    let directory = tempfile::tempdir().unwrap();
    let dataset = directory.path().join("orchestrator.dag.jsonl");
    std::fs::write(
        &dataset,
        concat!(
            "{\"session_id\":\"root\",\"orchestrator\":true,\"rounds\":1,\"spawns\":[\"left\",\"right\"]}\n",
            "{\"session_id\":\"left\",\"turns\":[{\"messages\":[{\"role\":\"user\",\"content\":\"l0\"}],\"timestamp\":0,\"max_tokens\":4}]}\n",
            "{\"session_id\":\"right\",\"turns\":[{\"messages\":[{\"role\":\"user\",\"content\":\"r0\"}],\"timestamp\":1000,\"max_tokens\":4}]}\n",
        ),
    )
    .unwrap();
    let h = AIPerfHarness::new().await;
    let r = h.run_timeout(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {} \
             --fixed-schedule --export-level raw --ui simple",
            h.mock.url,
            dataset.display()
        ),
        300,
    );
    let log = std::fs::read_to_string(h.artifact_path().join("logs/aiperf.log"))
        .unwrap_or_else(|error| format!("<no aiperf log: {error}>"));
    assert!(r.success(), "run failed: {}\n{log}", r.stderr);
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 2, "both spawned children replay");
    assert_eq!(r.artifacts.request_count(), 2.0, "no two-row cap");
    let mut starts: Vec<i64> = raw
        .iter()
        .map(|record| {
            record["metadata"]["request_start_monotonic_ns"]
                .as_i64()
                .expect("request start")
        })
        .collect();
    starts.sort_unstable();
    let gap = (starts[1] - starts[0]) as f64 / 1e9;
    assert!(
        (gap - 1.0).abs() <= 0.5,
        "recorded child spacing: {gap:.2}s"
    );
}

/// Inline records use the same omitted-format orchestrator detection and replay
/// path as the file-backed corpus, without a dispatch override.
#[tokio::test]
async fn test_dag_jsonl_inline_orchestrator_replays_timestamped_children() {
    let directory = tempfile::tempdir().unwrap();
    let config_path = directory.path().join("inline.yaml");
    let mut config = serde_json::json!({
        "schemaVersion": "2.0",
        "runtime": {"ui": "none"},
        "benchmark": {
            "model": "Qwen3-0.6B", "tokenizer": {"name": "builtin"},
            "endpoint": {"type": "chat", "url": "http://127.0.0.1:1"},
            "dataset": {"type": "file", "records": [
                {"session_id":"root", "orchestrator":true, "rounds":1, "spawns":["left","right"]},
                {"session_id":"left", "turns":[{"messages":[{"role":"user","content":"l0"}], "timestamp":0, "max_tokens":4}]},
                {"session_id":"right", "turns":[{"messages":[{"role":"user","content":"r0"}], "timestamp":1000, "max_tokens":4}]}
            ]},
            "phases": [{"name": "profiling", "type": "fixed_schedule"}],
            "artifacts": {"raw": true, "records": ["jsonl"]}
        }
    });
    let h = AIPerfHarness::new().await;
    config["benchmark"]["endpoint"]["url"] = serde_json::json!(h.mock.url);
    std::fs::write(&config_path, serde_yaml::to_string(&config).unwrap()).unwrap();
    let r = h.run_timeout(&format!("--config {}", config_path.display()), 300);
    assert!(r.success(), "run failed: {}", r.stderr);
    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 2, "both inline spawned children replay");
    assert_eq!(r.artifacts.request_count(), 2.0, "no inline two-row cap");
    // This process-boundary check proves the recorded children reach raw
    // artifacts. Exact replay floors belong to injected-clock controls: under
    // host load, an overdue child is correctly dispatched without a fresh gap.
    let mut children = raw
        .iter()
        .map(|record| {
            let messages = record["payload"]["messages"].as_array().expect("messages");
            let child = messages.last().and_then(text_of).expect("child payload");
            let start = ns(&record["metadata"], "request_start_monotonic_ns");
            let end = ns(&record["metadata"], "request_end_monotonic_ns");
            assert!(end >= start, "request ends after it starts");
            child
        })
        .collect::<Vec<_>>();
    children.sort();
    assert_eq!(children, ["l0", "r0"]);
}

/// Control for the uncapped replay above: skipping the fixed-schedule request
/// autofill for `dag_jsonl` must not drop an explicit cap. The same corpus with
/// `--request-count 2` dispatches exactly the two earliest recorded turns
/// (`early` at 0 s, `late` at 1 s) and its report counts two, where the
/// uncapped run replays and counts all four.
#[tokio::test]
async fn test_dag_jsonl_fixed_schedule_honours_an_explicit_request_cap() {
    let h = AIPerfHarness::new().await;
    let r = h.run_timeout(
        &format!(
            "--model Qwen3-0.6B --url {} --endpoint-type chat --input-file {FIXED_SCHEDULE_FIXTURE} \
             --custom-dataset-type dag_jsonl --fixed-schedule --request-count 2 \
             --export-level raw --ui simple",
            h.mock.url
        ),
        300,
    );
    assert!(r.success(), "run failed: {}", r.stderr);

    let raw = r.artifacts.raw_records();
    assert_eq!(raw.len(), 2, "expected 2 raw records, got {}", raw.len());
    assert_eq!(r.artifacts.request_count(), 2.0, "report request_count");
    let mut starts: Vec<i64> = raw
        .iter()
        .map(|record| {
            record["metadata"]["request_start_monotonic_ns"]
                .as_i64()
                .expect("request start")
        })
        .collect();
    starts.sort_unstable();
    let gap = (starts[1] - starts[0]) as f64 / 1e9;
    assert!(
        (gap - 1.0).abs() <= 0.5,
        "the cap keeps the first two recorded instants (0 s and 1 s), got a {gap:.2}s gap"
    );
}

/// Sorted request starts, in seconds on the monotonic clock, of one phase's rows.
fn phase_starts(rows: &[Value], phase: &str) -> Vec<f64> {
    let mut starts: Vec<f64> = rows
        .iter()
        .filter(|row| row["metadata"]["phase_name"] == phase)
        .map(|row| {
            row["metadata"]["request_start_monotonic_ns"]
                .as_i64()
                .expect("request start") as f64
                / 1e9
        })
        .collect();
    starts.sort_unstable_by(f64::total_cmp);
    starts
}

/// The recorded timeline belongs to the `fixed_schedule` phase alone. One run
/// replays the same timestamped corpus first in an ordinary concurrency phase
/// (the control: its timestamps are inert, so every turn fires as soon as it is
/// ready) and then in a profiling fixed schedule, which floors each turn at its
/// recorded instant. The corpus is recorded at 5/6/7/8 s, so default
/// `auto_offset` makes the earliest first turn schedule zero and the fixed
/// phase replays at 0/1/2/3 s rather than idling five seconds first.
#[tokio::test]
async fn test_dag_jsonl_fixed_schedule_timeline_is_scoped_to_its_phase() {
    let dir = tempfile::tempdir().unwrap();
    let dataset = dir.path().join("shifted.dag.jsonl");
    let shifted: String = std::fs::read_to_string(FIXED_SCHEDULE_FIXTURE)
        .expect("fixture")
        .lines()
        .map(|line| {
            let mut record: Value = serde_json::from_str(line).expect("fixture record");
            for turn in record["turns"].as_array_mut().expect("turns") {
                let timestamp = turn["timestamp"].as_u64().expect("timestamp");
                turn["timestamp"] = (timestamp + 5_000).into();
            }
            format!("{record}\n")
        })
        .collect();
    std::fs::write(&dataset, shifted).unwrap();

    let h = AIPerfHarness::new().await;
    let config_path = dir.path().join("phases.json");
    let config = serde_json::json!({
        "schemaVersion": "2.0",
        "runtime": {"ui": "none"},
        "benchmark": {
            "model": "Qwen3-0.6B", "tokenizer": {"name": "builtin"},
            "endpoint": {"type": "chat", "url": h.mock.url},
            "dataset": {"type": "file", "format": "dag_jsonl", "path": dataset},
            "phases": [
                {"name": "ordinary", "kind": "profiling", "type": "concurrency", "concurrency": 2, "requests": 4},
                {"name": "recorded", "kind": "profiling", "type": "fixed_schedule"}
            ],
            "artifacts": {"raw": true, "records": ["jsonl"]}
        }
    });
    std::fs::write(&config_path, config.to_string()).unwrap();
    let r = h.run_timeout(
        &format!(
            "--config {} --no-gpu-telemetry --no-server-metrics --no-auto-plot",
            config_path.display()
        ),
        300,
    );
    assert!(r.success(), "run failed: {}", r.stderr);
    let rows = r.artifacts.jsonl();
    assert_eq!(rows.len(), 8, "both phases replay all four turns");

    let ordinary = phase_starts(&rows, "ordinary");
    assert_eq!(ordinary.len(), 4, "{ordinary:?}");
    assert!(
        ordinary[3] - ordinary[0] < 1.0,
        "an ordinary phase must not wait for recorded timestamps: {ordinary:?}"
    );

    let recorded = phase_starts(&rows, "recorded");
    assert_eq!(recorded.len(), 4, "{recorded:?}");
    // Schedule zero is the earliest recorded first turn, not the 5 s epoch.
    assert!(
        recorded[0] - ordinary[3] < 2.0,
        "auto_offset must start the replay at the earliest recorded turn: \
         ordinary {ordinary:?}, recorded {recorded:?}"
    );
    for (observed, expected) in recorded.iter().zip([0.0, 1.0, 2.0, 3.0]) {
        let observed = observed - recorded[0];
        assert!(
            (observed - expected).abs() <= 0.5,
            "turn fired at t+{observed:.2}s, recorded t+{expected:.1}s: {recorded:?}"
        );
    }
}

/// A lone worker group behind the real cross-host controller replays the same
/// timestamped DAG fixed schedule; the local launcher normally bypasses this seam.
#[cfg(unix)]
#[cfg_attr(
    target_os = "macos",
    ignore = "deployment listener/scratch custody fixture requires Linux"
)]
#[tokio::test]
async fn test_dag_jsonl_fixed_schedule_one_worker_group_behind_controller_replays_raw_records() {
    use super::test_distributed_imported_session_shipping::{
        CrossHostDistributedFixture, distributed_process_fixture_lock,
    };

    let _fixture_lock = distributed_process_fixture_lock().await;
    let mut fixture = CrossHostDistributedFixture::new().await;
    fixture.worker_group_count = 1;
    let config = serde_json::json!({
        "schemaVersion": "2.0",
        "runtime": {"worker_groups": 1, "ui": "none", "dispatch": "independent"},
        "benchmark": {
            "model": "Qwen3-0.6B", "tokenizer": {"name": "builtin"},
            "endpoint": {"type": "chat", "url": fixture.harness.mock.url},
            "dataset": {
                "type": "file", "format": "dag_jsonl", "path": FIXED_SCHEDULE_FIXTURE
            },
            "phases": [{"name": "profiling", "type": "fixed_schedule"}],
            "artifacts": {"raw": true, "records": ["jsonl"]}
        }
    });
    let config = serde_yaml::to_string(&config).unwrap();
    fixture.spawn_controller_with_config(false, &[], &config);
    let roles = std::fs::read_to_string(fixture.temporary.path().join("roles")).unwrap();
    for (id, role) in roles.lines().enumerate() {
        fixture.spawn_one_worker_group_with_env(id, std::path::Path::new(role), &[]);
    }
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
    let raw = distributed.artifacts.raw_records();
    assert_eq!(raw.len(), 4, "every recorded turn crosses the controller");
    assert_eq!(distributed.artifacts.request_count(), 4.0);
    // Assert identities and causal order across the real controller without a
    // host-load-sensitive tolerance on the recorded request-start gaps.
    let mut turns = std::collections::BTreeMap::new();
    for record in &raw {
        let messages = record["payload"]["messages"].as_array().expect("messages");
        let turn = messages
            .iter()
            .rev()
            .find(|message| message["role"] == "user")
            .and_then(text_of)
            .expect("recorded user turn");
        assert!(
            turns.insert(turn, record).is_none(),
            "each turn replays once"
        );
    }
    assert_eq!(
        turns.keys().map(String::as_str).collect::<Vec<_>>(),
        ["fs-early-0", "fs-early-1", "fs-late-0", "fs-late-1"]
    );
    for root in ["early", "late"] {
        let first = turns[&format!("fs-{root}-0")];
        let next = turns[&format!("fs-{root}-1")];
        assert_eq!(
            first["metadata"]["x_correlation_id"],
            next["metadata"]["x_correlation_id"]
        );
        assert!(!first["metadata"]["x_correlation_id"].is_null());
        assert!(
            ns(&first["metadata"], "request_end_monotonic_ns")
                <= ns(&next["metadata"], "request_start_monotonic_ns")
        );
    }
}
