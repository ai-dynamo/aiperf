// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Trajectory-engine WEKA parent-return-relative child timing through the native process,
//! loader, scheduler, dry-run virtual clock, and per-request artifact boundary.
//! Graph WEKA instead preserves origin-anchored canonical offsets; merely
//! accepting this corpus or reporting workload `graph` cannot prove this arm.

use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

use crate::common;

const BLOCK: u64 = 16;
const SERVICE_NS: i64 = 50_000_000;

fn leaf(t: f64, hashes: &[u64]) -> Value {
    json!({
        "t": t, "type": "n", "model": "m",
        "in": BLOCK * hashes.len() as u64, "out": 4, "hash_ids": hashes,
        "input_types": ["text"], "output_types": ["text"], "stop": "end_turn",
        "api_time": 0.05, "think_time": 0.0
    })
}

fn marker(t: f64, agent_id: &str, inner: Value) -> Value {
    json!({
        "t": t, "type": "subagent", "agent_id": agent_id,
        "subagent_type": "Explore", "duration_ms": 100, "total_tokens": 100,
        "tool_use_count": 1, "status": "completed", "models": ["m"],
        "tool_tokens": 0, "system_tokens": 0, "requests": [inner]
    })
}

fn trace(id: &str, requests: Vec<Value>) -> Value {
    json!({
        "id": id, "models": ["m"], "block_size": BLOCK, "hash_id_scope": "local",
        "tool_tokens": 0, "system_tokens": 0, "requests": requests
    })
}

fn corpus(is_absolute: bool) -> Vec<Value> {
    vec![
        trace(
            "a-trace",
            vec![leaf(0.0, &[1]), marker(2.0, "sa", leaf(2.0, &[2, 3]))],
        ),
        trace(
            "b-trace",
            vec![
                leaf(0.0, &[1]),
                marker(
                    4.0,
                    "sb",
                    leaf(if is_absolute { 4.5 } else { 0.5 }, &[4, 5, 6]),
                ),
            ],
        ),
    ]
}

fn request(dir: &Path, is_absolute: bool, concurrency: u64) -> Value {
    let source = dir.join("nested-corpus.jsonl");
    let body: String = corpus(is_absolute)
        .iter()
        .map(|trace| format!("{}\n", serde_json::to_string(trace).unwrap()))
        .collect();
    std::fs::write(&source, body).unwrap();
    let mut dataset = json!({
        "type": "file", "path": source, "format": "weka_trace",
        "sampling": "sequential", "options": {}
    });
    if is_absolute {
        dataset["weka_nested_timestamp_basis"] = json!("absolute");
    }
    common::direct_request(json!({
        "protocol_version": 2,
        "run": {
            "benchmark_id": "trajectory-weka-timing", "random_seed": 0,
            "artifact_dir": dir.join("artifacts"),
            "cfg": {
                "models": {"strategy": "round_robin", "items": [{"name": "m"}]},
                "endpoint": {
                    "type": "chat", "urls": ["http://127.0.0.1:9"],
                    "streaming": false, "use_server_token_count": false
                },
                "transport": {
                    "type": "dry_run", "clock": "sim", "latency_model": "linear",
                    "ttft_ms": 50.0, "itl_ms": 0.0,
                    "ttft_jitter_cv": 0.0, "itl_jitter_cv": 0.0, "seed": 0
                },
                "datasets": [dataset],
                "tokenizer": {
                    "name": "builtin", "revision": "main", "trust_remote_code": false,
                    "apply_chat_template": false
                },
                "phases": [{
                    "type": "concurrency", "name": "profiling", "concurrency": concurrency,
                    "requests": 4, "exclude_from_results": false
                }],
                "replay_engine": "trajectory",
                "trajectory_start_min_ratio": 0.0, "trajectory_start_max_ratio": 0.0,
                "runtime": {"workers": 1, "dispatch": "centralized"},
                "artifacts": {
                    "trace": false, "inputs_path": "inputs.json",
                    "records_path": "records.jsonl", "raw_path": "raw.jsonl"
                }
            }
        }
    }))
}

struct ReapedChild(Child);

impl Drop for ReapedChild {
    fn drop(&mut self) {
        let _ = self.0.kill();
        let _ = self.0.wait();
    }
}

/// Keep the protocol's supervision channel open through the terminal event.
/// Drain both output pipes concurrently and bound hangs with a wall watchdog;
/// all behavioral timing assertions below use only the injected virtual clock.
fn run_child(request: &Value) -> (Value, String) {
    run_child_with_clock(request, "sim")
}

fn run_child_with_clock(request: &Value, expected_clock: &str) -> (Value, String) {
    let deadline = Instant::now() + Duration::from_secs(90);
    let remaining = || deadline.saturating_duration_since(Instant::now());
    let mut child = ReapedChild(
        Command::new(crate::native_executable::binary(env!(
            "CARGO_BIN_EXE_aiperf"
        )))
        .arg("--execute-v2")
        .env("HF_HUB_OFFLINE", "1")
        .env("TRANSFORMERS_OFFLINE", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap(),
    );
    let stderr = child.0.stderr.take().unwrap();
    let (stderr_send, stderr_receive) = std::sync::mpsc::channel();
    let stderr = std::thread::spawn(move || {
        let mut text = String::new();
        BufReader::new(stderr).read_to_string(&mut text).unwrap();
        let _ = stderr_send.send(text);
    });
    let stdout = child.0.stdout.take().unwrap();
    let (send, receive) = std::sync::mpsc::channel();
    let reader = std::thread::spawn(move || {
        let mut captured = String::new();
        for line in BufReader::new(stdout).lines() {
            let line = line.unwrap();
            captured.push_str(&line);
            captured.push('\n');
            if let Ok(event) = serde_json::from_str::<Value>(&line)
                && event["event"] == "run_terminal"
            {
                send.send((Some(event), captured)).unwrap();
                return;
            }
        }
        send.send((None, captured)).unwrap();
    });
    let stdin = child.0.stdin.as_mut().unwrap();
    serde_json::to_writer(&mut *stdin, request).unwrap();
    stdin.write_all(b"\n").unwrap();
    stdin.flush().unwrap();
    let (terminal, stdout) = receive
        .recv_timeout(remaining())
        .expect("trajectory replay engine must finish rather than hang on a parked child");
    drop(child.0.stdin.take());
    let status = loop {
        if let Some(status) = child.0.try_wait().unwrap() {
            break status;
        }
        assert!(
            !remaining().is_zero(),
            "engine stalled after its terminal event"
        );
        std::thread::sleep(remaining().min(Duration::from_millis(10)));
    };
    let captured_stderr = stderr_receive
        .recv_timeout(remaining())
        .expect("engine stderr must drain before the supervision deadline");
    // Both threads have delivered their complete output; neither performs I/O
    // after its send. The deadline therefore covers all blocking pipe reads.
    reader.join().unwrap();
    stderr.join().unwrap();
    let stderr = captured_stderr;
    let terminal = terminal.unwrap_or_else(|| panic!("no terminal event: {stdout}\n{stderr}"));
    assert!(status.success(), "{status}: {stdout}\n{stderr}");
    assert_eq!(terminal["success"], true, "{terminal}\n{stderr}");
    assert_eq!(
        terminal["run_metadata"]["transport"], "dry_run",
        "{terminal}"
    );
    assert_eq!(
        terminal["run_metadata"]["clock"], expected_clock,
        "{terminal}"
    );
    (terminal, stderr)
}

#[derive(Debug)]
struct Record {
    input: u64,
    start_ns: i64,
    end_ns: i64,
}

fn records(dir: &Path) -> Vec<Record> {
    let body = std::fs::read_to_string(dir.join("artifacts/records.jsonl")).unwrap();
    let mut records: Vec<Record> = body
        .lines()
        .map(|line| {
            let row: Value = serde_json::from_str(line).unwrap();
            assert!(
                row["error"].is_null(),
                "every accepted request must complete: {row}"
            );
            let input = row["metrics"]["input_sequence_length"]["value"]
                .as_f64()
                .unwrap();
            assert!(
                input.is_finite() && input >= 0.0 && input.fract() == 0.0,
                "{row}"
            );
            let record = Record {
                input: input as u64,
                start_ns: row["metadata"]["request_start_monotonic_ns"]
                    .as_i64()
                    .unwrap(),
                end_ns: row["metadata"]["request_end_monotonic_ns"]
                    .as_i64()
                    .unwrap(),
            };
            // Nonzero parent service makes parent-return-relative and origin-anchored
            // schedules observably different, with no wall-time tolerance involved.
            assert_eq!(record.end_ns - record.start_ns, SERVICE_NS, "{row}");
            record
        })
        .collect();
    records.sort_by_key(|record| record.start_ns);
    assert_eq!(records.len(), 4, "the global wire cap is four: {records:?}");
    let raw = std::fs::read_to_string(dir.join("artifacts/raw.jsonl")).unwrap();
    assert_eq!(
        raw.lines().count(),
        4,
        "raw capture must see the same four requests"
    );
    records
}

fn by_input(records: &[Record], input: u64) -> Vec<&Record> {
    records
        .iter()
        .filter(|record| record.input == input)
        .collect()
}

fn serialized_witness(records: &[Record], sa_offset_ns: i64) {
    let roots = by_input(records, BLOCK);
    let sa = by_input(records, 2 * BLOCK);
    let sb = by_input(records, 3 * BLOCK);
    assert_eq!(
        (roots.len(), sa.len(), sb.len()),
        (2, 1, 1),
        "a recycled root must not masquerade as a missing child: {records:?}"
    );
    assert_eq!(roots[0].start_ns, 0, "first root starts at phase zero");
    assert_eq!(
        sa[0].start_ns - roots[0].end_ns,
        sa_offset_ns,
        "{records:?}"
    );
    assert_eq!(sb[0].start_ns - roots[1].end_ns, 500_000_000, "{records:?}");
}

#[test]
fn trajectory_auto_basis_shifts_relative_children_corpus_wide() {
    let dir = tempfile::tempdir().unwrap();
    let (_, stderr) = run_child(&request(dir.path(), false, 1));
    serialized_witness(&records(dir.path()), 2_000_000_000);
    assert!(
        stderr.contains("Weka nested timestamp basis 'relative'"),
        "{stderr}"
    );
    assert!(stderr.contains("Auto-selected relative Weka timestamps while also finding absolute-looking anchor evidence"), "{stderr}");
}

#[test]
fn trajectory_explicit_absolute_basis_preserves_absolute_children() {
    let dir = tempfile::tempdir().unwrap();
    let (_, stderr) = run_child(&request(dir.path(), true, 1));
    serialized_witness(&records(dir.path()), 0);
    assert!(
        stderr.contains("Weka nested timestamp basis 'absolute' (basis was explicitly configured)"),
        "{stderr}"
    );
}

#[test]
fn trajectory_two_lane_recycle_cuts_off_the_parked_delayed_sibling() {
    let dir = tempfile::tempdir().unwrap();
    let (_, stderr) = run_child(&request(dir.path(), false, 2));
    let records = records(dir.path());
    let roots = by_input(&records, BLOCK);
    let sa = by_input(&records, 2 * BLOCK);
    let sb = by_input(&records, 3 * BLOCK);
    assert_eq!(
        (roots.len(), sa.len(), sb.len()),
        (3, 0, 1),
        "two authored roots plus one recycled root consume the cap before sa: {records:?}"
    );
    assert_eq!(roots[0].start_ns, 0, "{records:?}");
    assert_eq!(roots[1].start_ns, 0, "{records:?}");
    assert!(
        roots[..2]
            .iter()
            .any(|root| sb[0].start_ns - root.end_ns == 500_000_000),
        "sb fires 500ms after one authored parent's return: {records:?}"
    );
    assert!(
        roots[2].start_ns >= sb[0].end_ns,
        "recycle waits for the whole b-tree to drain, not just child dispatch: {records:?}"
    );
    let earliest_return = roots[..2].iter().map(|root| root.end_ns).min().unwrap();
    assert!(
        roots[2].start_ns < earliest_return + 2_000_000_000,
        "recycle wins the final wire slot before even the earliest sa timer: {records:?}"
    );
    assert!(
        stderr.contains("Weka nested timestamp basis 'relative'"),
        "{stderr}"
    );
    // Absence proves sa never reached the wire, not why its ledger was closed.
    // Branch-ledger accounting remains separately owned by the phase tests.
}

/// The shared native metadata path labels a real clock as well as virtual time.
#[test]
fn dry_run_real_clock_is_named_in_terminal_metadata() {
    let dir = tempfile::tempdir().unwrap();
    let mut request = request(dir.path(), false, 1);
    request["run"]["cfg"]["transport"]["clock"] = json!("real");
    request["run"]["cfg"]["phases"][0]["requests"] = json!(1);
    run_child_with_clock(&request, "real");
}
