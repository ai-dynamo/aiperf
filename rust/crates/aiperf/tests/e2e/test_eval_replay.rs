// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Whole-system recorded-agent replay e2e: `aiperf eval replay`.
//!
//! The fast lane covers pass-through sources (a native trajectory trial
//! directory written through the production trajectory writer) and the
//! binding's fail-closed refusals. The Docker lane (`#[ignore]`) covers
//! the whole-system replay journeys: a synthesized
//! eval run directory replayed with tools executed in Docker, containment of
//! a trial-local container failure, and a shell-shaped ATIF trajectory.

#![allow(clippy::await_holding_lock)] // Serializes the ignored Docker journeys.

use std::fs;
use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};
use std::path::{Path, PathBuf};
use std::process::Command;

use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::limits::AgentLimits;
use aiperf_core::model::agent::limits::AgentTimeLedger;
use aiperf_core::model::agent::limits::ChildLimits;
use aiperf_core::model::agent::limits::TokenLimits;
use aiperf_core::model::agent::spec::TrajectoryMode;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
use aiperf_core::model::agent::trajectory::ModelCallCompletedEvent;
use aiperf_core::model::agent::trajectory::ModelCallIndex;
use aiperf_core::model::agent::trajectory::ModelCallPlannedEvent;
use aiperf_core::model::agent::trajectory::StartedEvent;
use aiperf_core::model::agent::trajectory::StoppedEvent;
use aiperf_core::model::agent::trajectory::ToolCallCompletedEvent;
use aiperf_core::model::agent::trajectory::ToolCallHeader;
use aiperf_core::model::agent::trajectory::ToolCallPlannedEvent;
use aiperf_core::model::agent::trajectory::TrajectoryEvent;
use aiperf_core::model::agent::trajectory::TrajectoryRecord;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
use aiperf_workloads::agent::trajectory::TrajectorySink;
use bytes::Bytes;
use serde_json::{Value, json};
use uuid::Uuid;

use crate::common::AIPerfHarness;

/// Compare fixtures need no server or container: they exercise artifact reads
/// through the native command, including its output and exit-code boundary.
fn compare_run_fixture(root: &Path, name: &str) -> PathBuf {
    let dir = root.join(name);
    fs::create_dir_all(&dir).unwrap();
    fs::write(
        dir.join("topology.json"),
        serde_json::to_vec(&json!({
            "schema": "aiperf.replay-topology/1",
            "hardware": "h100",
            "endpoint": {"authority": "http://127.0.0.1:8000"},
            "docker": {"daemon": "local", "platform": "linux/amd64"},
            "host": {"cpus": 64},
            "images": {"recorded": ["image"], "executed": ["image"]},
            "concurrency": 1,
            "cache_isolation": "fresh",
            "client": {"os": "linux"},
            "co_location": {"status": "proven"},
        }))
        .unwrap(),
    )
    .unwrap();
    dir
}

fn replay_compare_command(a: &Path, b: &Path) -> Command {
    let mut command = Command::new(crate::common::exec_binary());
    command.args(["eval", "replay-compare"]).arg(a).arg(b);
    command
}

#[test]
fn replay_compare_empty_runs_exit_one_with_actionable_diagnostics() {
    let root = tempfile::tempdir().unwrap();
    let b = compare_run_fixture(root.path(), "measured");
    fs::write(
        b.join("profile_export_graph_tool_time.json"),
        r#"{"total_s":4.0}"#,
    )
    .unwrap();
    for (name, export) in [("failed-run", None), ("noop-resume", Some("{}"))] {
        let a = compare_run_fixture(root.path(), name);
        if let Some(export) = export {
            fs::write(a.join("profile_export_aiperf.json"), export).unwrap();
        }
        let output = replay_compare_command(&a, &b).output().unwrap();
        assert_eq!(output.status.code(), Some(1), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.starts_with(&format!(
                "aiperf: {}: no replay metrics at the top level",
                a.display()
            )),
            "{stderr}"
        );
        assert!(
            stderr.contains("A failed run may not have produced measurements"),
            "{stderr}"
        );
        assert!(stderr.contains("cannot be compared directly"), "{stderr}");
        assert!(
            stderr.contains("rerun into a new output directory"),
            "{stderr}"
        );
        assert!(!stderr.contains("No such file or directory"), "{stderr}");
        assert!(
            !stderr.contains("point replay-compare at that segment directory"),
            "{stderr}"
        );
    }
}

#[test]
fn replay_compare_accepts_tool_evidence_without_a_model_export() {
    let root = tempfile::tempdir().unwrap();
    let a = compare_run_fixture(root.path(), "tool-only");
    let b = compare_run_fixture(root.path(), "complete");
    for dir in [&a, &b] {
        fs::write(
            dir.join("profile_export_graph_tool_time.json"),
            r#"{"total_s":4.0}"#,
        )
        .unwrap();
    }
    fs::write(
        b.join("profile_export_aiperf.json"),
        r#"{"time_to_first_token":{"avg":100.0}}"#,
    )
    .unwrap();
    let output = replay_compare_command(&a, &b).output().unwrap();
    assert_eq!(output.status.code(), Some(0), "{output:?}");
    assert!(output.stderr.is_empty(), "{output:?}");
    let report: Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["schema"], "aiperf.replay_compare/1");
    assert_eq!(
        report["families"]["model_side"]["annotations"],
        json!(["metric_coverage_partial"])
    );
    assert_eq!(
        report["families"]["model_side"]["metrics"],
        json!([{"metric": "ttft_ms", "a": null, "b": 100.0}])
    );
    assert_eq!(report["families"]["tool_e2e"]["metrics"][0]["delta"], 0.0);
}

#[test]
fn replay_compare_labels_empty_model_families_in_written_reports() {
    let root = tempfile::tempdir().unwrap();
    let a = compare_run_fixture(root.path(), "a");
    let b = compare_run_fixture(root.path(), "b");
    for dir in [&a, &b] {
        fs::write(
            dir.join("profile_export_graph_tool_time.json"),
            r#"{"total_s":4.0}"#,
        )
        .unwrap();
    }
    for format in ["json", "csv", "markdown"] {
        let path = root.path().join(format!("comparison.{format}"));
        let output = replay_compare_command(&a, &b)
            .args(["--format", format, "--output"])
            .arg(&path)
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(0), "{output:?}");
        assert!(output.stderr.is_empty(), "{output:?}");
        assert!(output.stdout.is_empty(), "{output:?}");
        let written = fs::read_to_string(path).unwrap();
        match format {
            "json" => {
                let report: Value = serde_json::from_str(&written).unwrap();
                assert_eq!(
                    report["families"]["model_side"]["annotations"],
                    json!(["no_measurements"])
                );
                assert_eq!(report["families"]["model_side"]["metrics"], json!([]));
                assert_eq!(report["families"]["tool_e2e"]["metrics"][0]["a"], 4.0);
            }
            "csv" => assert!(
                written.contains("model_side,,,,,,comparable,no_measurements\n"),
                "{written}"
            ),
            "markdown" => {
                assert!(
                    written.contains("annotations: no_measurements"),
                    "{written}"
                );
                assert!(
                    written.contains("No measurements available to this comparison in either run."),
                    "{written}"
                );
            }
            _ => unreachable!(),
        }
    }
}

/// A producer-shaped `metrics.json` object (`{ trace_count, aggregate, traces }`)
/// is not consumed by the comparison's inherited top-level-array reader, so the
/// model family carries `no_measurements` even though the runs recorded
/// per-trace timings. The trace summary supplies `e2e_total_s`, so this paired
/// input survives the empty-top-level refusal and reaches the family projection.
/// The label and the Markdown sentence must therefore describe measurements
/// available to the comparison, not measurements recorded by the runs.
#[test]
fn replay_compare_object_metrics_shape_reports_no_measurements_available() {
    let root = tempfile::tempdir().unwrap();
    let a = compare_run_fixture(root.path(), "a");
    let b = compare_run_fixture(root.path(), "b");
    for dir in [&a, &b] {
        fs::write(
            dir.join("metrics.json"),
            serde_json::to_vec(&json!({
                "trace_count": 1,
                "aggregate": {
                    "normalized_end_to_end_ms": 12.5,
                    "normalized_inference_ms": 10.0,
                    "normalized_generation_ms": 8.0,
                    "ttft_ms": 2.5,
                    "isl_delta": 4,
                },
                "traces": [{
                    "trace_id": "trace-1",
                    "calls": [],
                    "normalized_end_to_end_ms": 12.5,
                    "normalized_inference_ms": 10.0,
                    "normalized_generation_ms": 8.0,
                    "ttft_ms": 2.5,
                    "isl_delta": 4,
                }],
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            dir.join("profile_export_graph_trace_summary.json"),
            r#"{"aggregate":{"total_s":4.0}}"#,
        )
        .unwrap();
    }
    let json_path = root.path().join("comparison.json");
    let json_output = replay_compare_command(&a, &b)
        .args(["--format", "json", "--output"])
        .arg(&json_path)
        .output()
        .unwrap();
    assert_eq!(json_output.status.code(), Some(0), "{json_output:?}");
    assert!(json_output.stderr.is_empty(), "{json_output:?}");
    let report: Value = serde_json::from_str(&fs::read_to_string(&json_path).unwrap()).unwrap();
    // No model-side metric is read from the object, so the family is empty and
    // carries the qualified label.
    assert_eq!(report["families"]["model_side"]["metrics"], json!([]));
    assert_eq!(
        report["families"]["model_side"]["annotations"],
        json!(["no_measurements"])
    );
    // The trace summary is read, so the tool/e2e family is not empty.
    assert_eq!(
        report["families"]["tool_e2e"]["metrics"],
        json!([{
            "metric": "e2e_total_s",
            "a": 4.0,
            "b": 4.0,
            "delta": 0.0,
            "delta_pct": 0.0,
        }])
    );

    let markdown_path = root.path().join("comparison.md");
    let markdown_output = replay_compare_command(&a, &b)
        .args(["--format", "markdown", "--output"])
        .arg(&markdown_path)
        .output()
        .unwrap();
    assert_eq!(
        markdown_output.status.code(),
        Some(0),
        "{markdown_output:?}"
    );
    let markdown = fs::read_to_string(markdown_path).unwrap();
    let model_section = markdown
        .split("## model_side")
        .nth(1)
        .unwrap()
        .split("## tool_e2e")
        .next()
        .unwrap();
    assert!(
        model_section.contains("No measurements available to this comparison in either run."),
        "{markdown}"
    );
    assert!(!markdown.contains("No measurements recorded"), "{markdown}");
}

#[test]
fn replay_compare_corrupt_measurement_artifacts_name_the_failing_arm_and_file() {
    for name in [
        "profile_export_aiperf.json",
        "metrics.json",
        "profile_export_graph_tool_time.json",
        "profile_export_graph_trace_summary.json",
    ] {
        let root = tempfile::tempdir().unwrap();
        let a = compare_run_fixture(root.path(), "healthy");
        let b = compare_run_fixture(root.path(), "corrupt");
        fs::write(
            a.join("profile_export_graph_tool_time.json"),
            r#"{"total_s":4.0}"#,
        )
        .unwrap();
        let artifact = b.join(name);
        fs::write(&artifact, b"{not json").unwrap();
        let output = replay_compare_command(&a, &b).output().unwrap();
        assert_eq!(output.status.code(), Some(1), "{name}: {output:?}");
        assert!(output.stdout.is_empty(), "{name}: {output:?}");
        let stderr = String::from_utf8(output.stderr).unwrap();
        assert!(
            stderr.starts_with(&format!("aiperf: parsing {}:", artifact.display())),
            "{stderr}"
        );
        assert!(
            !stderr.contains("no replay metrics at the top level"),
            "{stderr}"
        );
    }
}

const ASSISTANT_SUBMIT_WIRE: &[u8] = br#"{"role":"assistant","content":null,"tool_calls":[{"id":"c1.0","type":"function","function":{"name":"submit","arguments":"{}"}}]}"#;
const TOOLS_WIRE: &[u8] = br#"[{"function":{"description":"run a shell command","name":"bash","parameters":{"type":"object","properties":{"command":{"type":"string"}},"required":["command"]}},"type":"function"},{"function":{"description":"submit the solution","name":"submit","parameters":{"type":"object"}},"type":"function"}]"#;
const SAMPLING_WIRE: &[u8] = br#"{"max_tokens":4096}"#;

/// One recorded exchange's wires, in the SWE-bench-verified one-command
/// style: a task statement, the assistant's single `find` tool call, and its
/// observation.
struct FixtureExchange {
    user_wire: Vec<u8>,
    assistant_tool_wire: Vec<u8>,
    tool_result_wire: Vec<u8>,
    command: String,
    tool_output: String,
}

/// Build the exchange over one seeded workspace file, mirroring the recorded
/// SWE-bench-verified runs (`find <dir> -type f | head -20`, then submit).
fn fixture_exchange(workdir: &Path, filename: &str, contents: &str) -> FixtureExchange {
    fs::create_dir_all(workdir).expect("seed workspace");
    fs::write(workdir.join(filename), contents).expect("seed workspace file");
    let command = format!("find {} -type f | head -20", workdir.display());
    let tool_output = format!("{}/{filename}\n", workdir.display());
    let user = json!({
        "role": "user",
        "content": "Inspect the workspace and identify the seeded file, then submit."
    });
    let assistant = json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{
            "id": "c0.0",
            "type": "function",
            "function": {
                "name": "bash",
                "arguments": json!({"command": command}).to_string(),
            },
        }],
    });
    let result = json!({
        "role": "tool",
        "tool_call_id": "c0.0",
        "content": tool_output,
    });
    FixtureExchange {
        user_wire: serde_json::to_vec(&user).expect("user wire"),
        assistant_tool_wire: serde_json::to_vec(&assistant).expect("assistant wire"),
        tool_result_wire: serde_json::to_vec(&result).expect("tool wire"),
        command,
        tool_output,
    }
}

fn fixture_limits() -> AgentLimits {
    AgentLimits {
        max_parallel_tool_calls: std::num::NonZeroU8::MIN,
        model_calls: NonZeroU32::new(8).expect("nonzero"),
        tool_calls: None,
        max_tool_calls_per_turn: Some(NonZeroU32::new(32).expect("nonzero")),
        command_timeout_ns: NonZeroU64::new(60_000_000_000).expect("nonzero"),
        tokens: TokenLimits::default(),
        context_tokens: None,
        enable_summarize: false,
        proactive_summarization_threshold: None,
        wall_time_ns: None,
        working_time_ns: None,
        history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).expect("nonzero")),
        max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).expect("nonzero"),
        consecutive_format_errors: Some(NonZeroU8::new(3).expect("nonzero")),
        children: ChildLimits::default(),
    }
}

fn program_digest() -> AgentDefinitionDigest {
    AgentDefinitionDigest::new("b".repeat(64)).expect("valid digest shape")
}

fn started_record(seq: u64, at_ns: i64, session_id: &str) -> TrajectoryRecord {
    TrajectoryRecord {
        persistence: None,
        seq,
        path: aiperf_core::model::agent::trajectory::AgentPath::root(),
        at_ns,
        event: TrajectoryEvent::Started(Box::new(StartedEvent {
            program: program_digest(),
            limits: fixture_limits(),
            parent_call: None,
            session_id: session_id.to_owned(),
        })),
    }
}

fn planned_record(
    seq: u64,
    at_ns: i64,
    call: u32,
    sink: &TrajectorySink,
    appended: &[&[u8]],
) -> TrajectoryRecord {
    TrajectoryRecord {
        persistence: None,
        seq,
        path: aiperf_core::model::agent::trajectory::AgentPath::root(),
        at_ns,
        event: TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
            call: ModelCallIndex::new(call),
            appended: appended
                .iter()
                .map(|wire| sink.blob(Bytes::copy_from_slice(wire)).expect("blob"))
                .collect(),
            policy_records: Vec::new(),
            tools: Some(sink.blob(Bytes::from_static(TOOLS_WIRE)).expect("blob")),
            sampling: sink.blob(Bytes::from_static(SAMPLING_WIRE)).expect("blob"),
            max_output_tokens: Some(4096),
        }),
    }
}

fn completed_record(
    seq: u64,
    at_ns: i64,
    call: u32,
    sink: &TrajectorySink,
    message: &[u8],
    tool_calls: Vec<ToolCallHeader>,
    completion_tokens: u32,
) -> TrajectoryRecord {
    let finish = if tool_calls.is_empty() {
        FinishReason::Stop
    } else {
        FinishReason::ToolCalls
    };
    TrajectoryRecord {
        persistence: None,
        seq,
        path: aiperf_core::model::agent::trajectory::AgentPath::root(),
        at_ns,
        event: TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
            call: ModelCallIndex::new(call),
            message: sink.blob(Bytes::copy_from_slice(message)).expect("blob"),
            tool_calls,
            finish,
            usage: Usage {
                prompt_tokens: 7,
                cached_prompt_tokens: 0,
                completion_tokens,
            },
            record_uuid: Uuid::new_v4(),
        }),
    }
}

fn tool_planned_record(
    seq: u64,
    at_ns: i64,
    sink: &TrajectorySink,
    call_id: &str,
    tool: &str,
    args: &[u8],
) -> TrajectoryRecord {
    TrajectoryRecord {
        persistence: None,
        seq,
        path: aiperf_core::model::agent::trajectory::AgentPath::root(),
        at_ns,
        event: TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
            call_id: aiperf_core::model::exchange::wire::ToolCallId::new(call_id)
                .expect("valid call id"),
            tool: tool.to_owned(),
            args: sink.blob(Bytes::copy_from_slice(args)).expect("blob"),
        }),
    }
}

fn tool_completed_record(
    seq: u64,
    at_ns: i64,
    sink: &TrajectorySink,
    call_id: &str,
    output: &[u8],
) -> TrajectoryRecord {
    tool_terminal_record(
        seq,
        at_ns,
        sink,
        call_id,
        ToolTermination::Exited { code: 0 },
        output,
    )
}

fn tool_terminal_record(
    seq: u64,
    at_ns: i64,
    sink: &TrajectorySink,
    call_id: &str,
    termination: ToolTermination,
    output: &[u8],
) -> TrajectoryRecord {
    TrajectoryRecord {
        persistence: None,
        seq,
        path: aiperf_core::model::agent::trajectory::AgentPath::root(),
        at_ns,
        event: TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
            call_id: aiperf_core::model::exchange::wire::ToolCallId::new(call_id)
                .expect("valid call id"),
            termination,
            output: sink.blob(Bytes::copy_from_slice(output)).expect("blob"),
            raw_output_bytes: output.len() as u64,
            duration_ns: 400_000_000,
        }),
    }
}

fn stopped_record(seq: u64, at_ns: i64) -> TrajectoryRecord {
    stopped_with_reason(seq, at_ns, AgentStopReason::Submitted)
}

fn stopped_with_reason(seq: u64, at_ns: i64, stop: AgentStopReason) -> TrajectoryRecord {
    TrajectoryRecord {
        persistence: None,
        seq,
        path: aiperf_core::model::agent::trajectory::AgentPath::root(),
        at_ns,
        event: TrajectoryEvent::Stopped(Box::new(StoppedEvent {
            stop,
            ledger: AgentTimeLedger::default(),
            counters: AgentCounters::default(),
        })),
    }
}

/// The canonical three-call fixture trajectory: plan, complete with one bash
/// tool call, tool plan/complete, plan again, complete with the submit, tool
/// plan/complete, stop. Written through the production trajectory sink so the
/// trial directory is canonical (blob store, index, digests).
fn shell_submit_records(
    sink: &TrajectorySink,
    session_id: &str,
    exchange: &FixtureExchange,
) -> Vec<TrajectoryRecord> {
    let base = 1_000_000_000_i64;
    let args = serde_json::to_vec(&json!({"command": exchange.command})).expect("args wire");
    vec![
        started_record(0, base, session_id),
        planned_record(1, base + 1_000, 0, sink, &[&exchange.user_wire]),
        completed_record(
            2,
            base + 2_000_000_000,
            0,
            sink,
            &exchange.assistant_tool_wire,
            vec![ToolCallHeader {
                call_id: aiperf_core::model::exchange::wire::ToolCallId::new("c0.0")
                    .expect("valid call id"),
                name: "bash".to_owned(),
                args: sink.blob(Bytes::copy_from_slice(&args)).expect("blob"),
            }],
            11,
        ),
        tool_planned_record(3, base + 2_000_100_000, sink, "c0.0", "bash", &args),
        tool_completed_record(
            4,
            base + 2_500_000_000,
            sink,
            "c0.0",
            exchange.tool_output.as_bytes(),
        ),
        planned_record(
            5,
            base + 3_000_000_000,
            1,
            sink,
            &[&exchange.assistant_tool_wire, &exchange.tool_result_wire],
        ),
        completed_record(
            6,
            base + 4_000_000_000,
            1,
            sink,
            ASSISTANT_SUBMIT_WIRE,
            vec![ToolCallHeader {
                call_id: aiperf_core::model::exchange::wire::ToolCallId::new("c1.0")
                    .expect("valid call id"),
                name: "submit".to_owned(),
                args: sink.blob(Bytes::from_static(br#"{}"#)).expect("blob"),
            }],
            5,
        ),
        tool_planned_record(7, base + 4_000_100_000, sink, "c1.0", "submit", br#"{}"#),
        tool_completed_record(8, base + 4_100_000_000, sink, "c1.0", b"submitted"),
        stopped_record(9, base + 4_100_000_100),
    ]
}

/// One recorded tool action in a fixture trajectory: the assistant declares
/// the call, the plan repeats it, and the completion settles it.
struct FixtureToolCall {
    call_id: &'static str,
    tool: &'static str,
    args: Value,
    termination: ToolTermination,
    output: &'static str,
}

impl FixtureToolCall {
    fn exited(
        call_id: &'static str,
        tool: &'static str,
        args: Value,
        output: &'static str,
    ) -> Self {
        Self {
            call_id,
            tool,
            args,
            termination: ToolTermination::Exited { code: 0 },
            output,
        }
    }
}

/// One model call with one declared tool call and its settled action.
struct FixtureModelCall {
    tool: FixtureToolCall,
}

/// Build a trajectory from model calls that each declare one tool call, in
/// the SWE-bench-verified agentic shape (assistant tool call, observation,
/// next call). The user instruction opens the history; every later call
/// appends the previous assistant message and its observation.
fn disposition_records(
    sink: &TrajectorySink,
    session_id: &str,
    user_content: &str,
    calls: &[FixtureModelCall],
    stop: AgentStopReason,
) -> Vec<TrajectoryRecord> {
    let base = 1_000_000_000_i64;
    let user_wire =
        serde_json::to_vec(&json!({"role": "user", "content": user_content})).expect("user wire");
    let mut records = vec![
        started_record(0, base, session_id),
        planned_record(1, base + 1_000, 0, sink, &[&user_wire]),
    ];
    let mut seq = 2_u64;
    let mut at = base + 1_000_i64;
    for (index, call) in calls.iter().enumerate() {
        let call_id = call.tool.call_id.to_string();
        let args = serde_json::to_vec(&call.tool.args).expect("args wire");
        let assistant_wire = serde_json::to_vec(&json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {
                    "name": call.tool.tool,
                    "arguments": call.tool.args.to_string(),
                },
            }],
        }))
        .expect("assistant wire");
        let observation_wire = serde_json::to_vec(&json!({
            "role": "tool",
            "tool_call_id": call_id,
            "content": call.tool.output,
        }))
        .expect("observation wire");
        records.push(completed_record(
            seq,
            at + 1_000_000_000,
            index as u32,
            sink,
            &assistant_wire,
            vec![ToolCallHeader {
                call_id: aiperf_core::model::exchange::wire::ToolCallId::new(&call_id)
                    .expect("valid call id"),
                name: call.tool.tool.to_owned(),
                args: sink.blob(Bytes::copy_from_slice(&args)).expect("blob"),
            }],
            11,
        ));
        seq += 1;
        records.push(tool_planned_record(
            seq,
            at + 1_100_000_000,
            sink,
            &call_id,
            call.tool.tool,
            &args,
        ));
        seq += 1;
        records.push(tool_terminal_record(
            seq,
            at + 1_500_000_000,
            sink,
            &call_id,
            call.tool.termination,
            call.tool.output.as_bytes(),
        ));
        seq += 1;
        at += 1_500_000_000;
        let is_last = index + 1 == calls.len();
        if !is_last {
            records.push(planned_record(
                seq,
                at + 1_000,
                index as u32 + 1,
                sink,
                &[&assistant_wire, &observation_wire],
            ));
            seq += 1;
        }
    }
    records.push(stopped_with_reason(seq, at + 1_600_000_000, stop));
    records
}

/// Write a canonical trajectory trial directory through the production sink.
async fn write_attempt_dir(root: &Path, session_id: &str, exchange: &FixtureExchange) -> PathBuf {
    let attempt = root.join("trial-0");
    fs::create_dir_all(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for record in shell_submit_records(&sink, session_id, exchange) {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    attempt
}

/// Run `aiperf eval replay` against the harness mock; returns the process
/// output and the replay output directory.
fn run_eval_replay(
    harness: &AIPerfHarness,
    source: &Path,
    output: &Path,
    extra_args: &[&str],
) -> std::process::Output {
    run_eval_replay_against(&harness.mock.url, source, output, extra_args)
}

/// [`run_eval_replay`] against an explicit `--model-runtime` URL.
fn run_eval_replay_against(
    model_runtime: &str,
    source: &Path,
    output: &Path,
    extra_args: &[&str],
) -> std::process::Output {
    let mut command = std::process::Command::new(crate::common::exec_binary());
    command
        .args(["eval", "replay"])
        .arg(source)
        .arg("--model-runtime")
        .arg(model_runtime)
        .arg("--hardware")
        .arg("test-fixture")
        .arg("--model")
        .arg("mock-model")
        .arg("--output")
        .arg(output)
        .args(extra_args);
    if let Ok(level) = std::env::var("AIPERF_E2E_REPLAY_RUST_LOG") {
        command.env("RUST_LOG", level);
    }
    command.output().expect("run aiperf eval replay")
}

/// Run `aiperf eval replay` with the temporary directory moved somewhere the
/// Docker daemon can bind-mount from. A daemon running with a private `/tmp`
/// cannot see the workspace materialization root (tempfile honors `TMPDIR`),
/// and `docker create --mount` fails closed with "bind source path does not
/// exist"; the workspace restoration contract requires the daemon to see the
/// provisioned root. Returns the output and the scratch root (kept alive for
/// the daemon's bind validation, removed on drop by the caller).
#[cfg(target_os = "linux")]
fn run_eval_replay_daemon_visible_tmp(
    harness: &AIPerfHarness,
    source: &Path,
    output: &Path,
    extra_args: &[&str],
) -> (std::process::Output, PathBuf) {
    let model_runtime = harness.mock.url.clone();
    run_eval_replay_daemon_visible_tmp_with_runtime(
        harness,
        source,
        output,
        extra_args,
        &model_runtime,
    )
}

/// [`run_eval_replay_daemon_visible_tmp`] against an explicit endpoint URL:
/// the credential-redaction journey invokes a userinfo-bearing authority.
#[cfg(target_os = "linux")]
fn run_eval_replay_daemon_visible_tmp_with_runtime(
    harness: &AIPerfHarness,
    source: &Path,
    output: &Path,
    extra_args: &[&str],
    model_runtime: &str,
) -> (std::process::Output, PathBuf) {
    let scratch = std::env::var("AIPERF_E2E_DOCKER_TMP")
        .map(PathBuf::from)
        .unwrap_or_else(|_| {
            PathBuf::from(std::env::var("HOME").expect("HOME")).join(".cache/aiperf-e2e-docker-tmp")
        });
    let scratch = scratch.join(format!(
        "replay-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos()
    ));
    fs::create_dir_all(&scratch).expect("create daemon-visible scratch");
    let mut command = std::process::Command::new(crate::common::exec_binary());
    command
        .args(["eval", "replay"])
        .arg(source)
        .arg("--model-runtime")
        .arg(model_runtime)
        .arg("--hardware")
        .arg("test-fixture")
        .arg("--model")
        .arg("mock-model")
        .arg("--output")
        .arg(output)
        .args(extra_args)
        .env("TMPDIR", &scratch);
    let _ = harness;
    (command.output().expect("run aiperf eval replay"), scratch)
}

fn read_jsonl(path: &Path) -> Vec<Value> {
    fs::read_to_string(path)
        .unwrap_or_else(|error| panic!("read {}: {error}", path.display()))
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| serde_json::from_str(line).expect("jsonl row parses"))
        .collect()
}

/// Strip the declared first-message-prefix transform: the `[rid:<hex>]\n\n`
/// marker prepended to the first user message under cache isolation `fresh`.
fn strip_rid_transform(request: &mut Value) {
    let Some(messages) = request.get_mut("messages").and_then(Value::as_array_mut) else {
        return;
    };
    for message in messages.iter_mut() {
        let Some(object) = message.as_object_mut() else {
            continue;
        };
        if object.get("role").and_then(Value::as_str) != Some("user") {
            continue;
        }
        if let Some(Value::String(content)) = object.get_mut("content")
            && content.starts_with("[rid:")
            && let Some(end) = content.find("]\n\n")
        {
            *content = content[end + 3..].to_owned();
        }
        return;
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn trajectory_pass_through_replays_submitted_with_transform_aware_wires() {
    let harness = AIPerfHarness::new().await;
    let root = tempfile::tempdir().expect("temporary fixture root");
    let exchange = fixture_exchange(
        &root.path().join("testbed"),
        "input.txt",
        "fixture marker\n",
    );
    let attempt = write_attempt_dir(root.path(), "session-fixture-1", &exchange).await;
    let output = root.path().join("out");
    let result = run_eval_replay(&harness, &attempt, &output, &["--allow-host-tools"]);
    assert!(
        result.status.success(),
        "eval replay failed (exit {:?}):\nstdout:\n{}\nstderr:\n{}",
        result.status.code(),
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    // The checkpoint classifies the single trajectory: submitted and verified.
    let checkpoint: Value = serde_json::from_slice(
        &fs::read(output.join("replay-checkpoint.json")).expect("checkpoint exists"),
    )
    .expect("checkpoint parses");
    let completed = checkpoint["completed"].as_array().expect("completed list");
    assert_eq!(completed.len(), 1, "checkpoint={checkpoint}");
    assert_eq!(completed[0]["completed"]["classification"], "successful");
    assert_eq!(completed[0]["completed"]["terminal_reason"], "submitted");
    assert_eq!(completed[0]["completed"]["successful_call_count"], 2);

    // failures.tsv is header-only; the trace summary decomposes the wall.
    // trace_count is also the no-recycling pin: the replay config declares
    // no stop and the runtime bounds the phase at the corpus — a recycled
    // trajectory would appear as a second trace.
    let failures = fs::read_to_string(output.join("failures.tsv")).expect("failures.tsv exists");
    assert_eq!(failures, "adapter\ttask_id\tclassification\tcause\n");
    let summary: Value = serde_json::from_slice(
        &fs::read(output.join("profile_export_graph_trace_summary.json"))
            .expect("trace summary exists"),
    )
    .expect("trace summary parses");
    assert_eq!(summary["trace_count"], 1);

    // The tool time artifact carries per-command fidelity rows: the executed
    // bash command and the submit control operation.
    let tool_time: Value = serde_json::from_slice(
        &fs::read(output.join("profile_export_graph_tool_time.json")).expect("tool time exists"),
    )
    .expect("tool time parses");
    assert_eq!(tool_time["command_count"], 2, "tool_time={tool_time}");
    let commands = tool_time["commands"].as_array().expect("commands rows");
    assert_eq!(commands.len(), 2, "tool_time={tool_time}");
    assert_eq!(commands[0]["disposition"], "execute");
    assert_eq!(commands[0]["diverged"], false);
    assert_eq!(commands[1]["disposition"], "submit");

    // Provenance records the applied transform identity (fresh default).
    let provenance: Value = serde_json::from_slice(
        &fs::read(output.join("replay-provenance.json")).expect("provenance exists"),
    )
    .expect("provenance parses");
    assert_eq!(provenance["cache_isolation_mode"], "first_message_prefix");

    // Gate 5: the dispatched bodies are byte-equal to the recorded
    // `model_call_planned` blobs after removing the declared transform.
    let raw = read_jsonl(&output.join("profile_export_raw.jsonl"));
    assert_eq!(raw.len(), 2, "two model calls dispatched: {raw:?}");
    let expected_first: Value = serde_json::from_slice(&exchange.user_wire).expect("user wire");
    let first_messages = raw[0]["payload"]["messages"].as_array().expect("messages");
    let mut first_request = raw[0]["payload"].clone();
    strip_rid_transform(&mut first_request);
    let normalized_first = &first_request["messages"];
    assert_eq!(normalized_first.as_array().unwrap().len(), 1);
    assert_eq!(normalized_first[0], expected_first);
    assert!(
        raw[0]["payload"]["messages"] != Value::from(vec![expected_first.clone()]),
        "the fresh transform must actually mark the wire"
    );
    let second_messages = raw[1]["payload"]["messages"].as_array().expect("messages");
    assert_eq!(
        second_messages.len(),
        3,
        "second call carries the full recorded history"
    );
    assert!(
        first_messages[0]["content"]
            .as_str()
            .expect("content")
            .starts_with("[rid:"),
        "first request carries the cache-isolation marker: {}",
        first_messages[0]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn pass_through_refuses_warm_cache_isolation_without_a_recorded_namespace() {
    let harness = AIPerfHarness::new().await;
    let root = tempfile::tempdir().expect("temporary fixture root");
    let exchange = fixture_exchange(
        &root.path().join("testbed"),
        "input.txt",
        "fixture marker\n",
    );
    let attempt = write_attempt_dir(root.path(), "session-fixture-2", &exchange).await;
    let output = root.path().join("out");
    // The host-tools opt-in keeps the host gate out of the way: the warm
    // cache-isolation refusal is the check under test.
    let result = run_eval_replay(
        &harness,
        &attempt,
        &output,
        &["--cache-isolation", "warm", "--allow-host-tools"],
    );
    assert!(
        !result.status.success(),
        "warm cache isolation must be refused: {}",
        String::from_utf8_lossy(&result.stdout)
    );
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("records no cache namespace"),
        "refusal names the missing recorded namespace: {stderr}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn every_declared_disposition_replays_with_its_evidence() {
    let harness = AIPerfHarness::new().await;
    let root = tempfile::tempdir().expect("temporary fixture root");
    let workdir = root.path().join("testbed");
    fs::create_dir_all(&workdir).expect("seed workspace");
    fs::write(workdir.join("input.txt"), "fixture marker\n").expect("seed file");
    let find_output = format!("{}/input.txt\n", workdir.display());
    let find_output: &'static str = Box::leak(find_output.into_boxed_str());
    let find_command = format!("find {} -type f | head -20", workdir.display());
    let calls = vec![
        // Executed and measured live.
        FixtureModelCall {
            tool: FixtureToolCall::exited(
                "c0.0",
                "bash",
                json!({"command": find_command}),
                find_output,
            ),
        },
        // A long command recorded mid-flight replays serialized: it executes
        // once, live, in one interval.
        FixtureModelCall {
            tool: FixtureToolCall {
                call_id: "c1.0",
                tool: "bash",
                args: json!({"command": "sleep 0.2"}),
                termination: ToolTermination::Running {
                    after_ns: 100_000_000,
                },
                output: "",
            },
        },
        // A poll replays as recorded control flow only — never executed.
        FixtureModelCall {
            tool: FixtureToolCall::exited(
                "c2.0",
                "bash_poll",
                json!({"command": "sleep 0.2"}),
                "0",
            ),
        },
        // A recorded policy refusal replays as evidence, never executed.
        FixtureModelCall {
            tool: FixtureToolCall {
                call_id: "c3.0",
                tool: "bash",
                args: json!({"command": "rm -rf /"}),
                termination: ToolTermination::Denied {
                    reason: aiperf_core::model::agent::tool::DenyReason::CommandActive,
                },
                output: "",
            },
        },
        // An installer command is a policy-synthetic observation at replay:
        // visible but never measured CPU work.
        FixtureModelCall {
            tool: FixtureToolCall::exited(
                "c4.0",
                "bash",
                json!({"command": "pip install requests"}),
                "Requirement already satisfied: requests",
            ),
        },
        // The terminal control operation.
        FixtureModelCall {
            tool: FixtureToolCall::exited("c5.0", "submit", json!({}), "submitted"),
        },
    ];
    let attempt = root.path().join("trial-0");
    fs::create_dir_all(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for record in disposition_records(
        &sink,
        "session-dispositions",
        "Inspect the workspace, wait out the build, install the dependency, then submit.",
        &calls,
        AgentStopReason::Submitted,
    ) {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    let output = root.path().join("out");
    let result = run_eval_replay(&harness, &attempt, &output, &["--allow-host-tools"]);
    assert!(
        result.status.success(),
        "disposition replay failed (exit {:?}):\nstdout:\n{}\nstderr:\n{}",
        result.status.code(),
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    // Gate 2: every declared disposition lands its evidence. The trajectory
    // submits; the serialized async narrowing is labelled.
    let checkpoint: Value = serde_json::from_slice(
        &fs::read(output.join("replay-checkpoint.json")).expect("checkpoint exists"),
    )
    .expect("checkpoint parses");
    let completed = checkpoint["completed"].as_array().expect("completed list");
    assert_eq!(completed.len(), 1, "checkpoint={checkpoint}");
    assert_eq!(completed[0]["completed"]["classification"], "successful");
    assert_eq!(completed[0]["completed"]["terminal_reason"], "submitted");
    assert_eq!(completed[0]["completed"]["successful_call_count"], 6);
    assert_eq!(
        completed[0]["completed"]["fidelity_annotations"],
        json!(["serialized_async"])
    );

    let tool_time: Value = serde_json::from_slice(
        &fs::read(output.join("profile_export_graph_tool_time.json")).expect("tool time exists"),
    )
    .expect("tool time parses");
    let commands = tool_time["commands"].as_array().expect("commands rows");
    assert_eq!(commands.len(), 6, "tool_time={tool_time}");
    let dispositions: Vec<&str> = commands
        .iter()
        .map(|row| row["disposition"].as_str().expect("disposition"))
        .collect();
    assert_eq!(
        dispositions,
        [
            "execute",
            "execute",
            "poll",
            "recorded_denied",
            "execute",
            "submit"
        ],
        "tool_time={tool_time}"
    );
    // Polls and recorded denials are never executed: no measured interval,
    // and absent means absent — never a measured zero.
    assert!(commands[2]["duration_s"].is_null());
    assert!(commands[3]["duration_s"].is_null());
    // The installer is a policy-synthetic observation: visible, never
    // measured CPU work.
    assert_eq!(commands[4]["is_synthetic_observation"], true);
    assert!(commands[4]["duration_s"].is_null());
    // Executed commands are measured.
    assert!(commands[0]["duration_s"].as_f64().expect("duration") > 0.0);
    assert!(commands[1]["duration_s"].as_f64().expect("duration") >= 0.19);
    // Aggregates admit only the two live-measured commands: control-flow
    // calls and synthetic observations never dilute tool time.
    assert_eq!(tool_time["command_count"], 6);
    assert_eq!(tool_time["measured_command_count"], 2);
    let total_s = tool_time["total_s"].as_f64().expect("total_s");
    let mean_s = tool_time["mean_s"].as_f64().expect("mean_s");
    assert!(
        (total_s / 2.0 - mean_s).abs() < 0.01,
        "tool_time={tool_time}"
    );
    let failures = fs::read_to_string(output.join("failures.tsv")).expect("failures.tsv exists");
    assert_eq!(failures, "adapter\ttask_id\tclassification\tcause\n");
}

#[tokio::test(flavor = "multi_thread")]
async fn an_interrupted_recorded_call_retains_partial_evidence() {
    let harness = AIPerfHarness::new().await;
    let root = tempfile::tempdir().expect("temporary fixture root");
    let calls = vec![FixtureModelCall {
        tool: FixtureToolCall {
            call_id: "c0.0",
            tool: "bash",
            args: json!({"command": "sleep 30"}),
            termination: ToolTermination::Interrupted,
            output: "",
        },
    }];
    let attempt = root.path().join("trial-0");
    fs::create_dir_all(&attempt).expect("create attempt dir");
    let store = TrajectoryStore::new();
    let sink = store
        .open(&attempt, TrajectoryMode::Full, Default::default(), None)
        .await
        .expect("open trajectory sink");
    for record in disposition_records(
        &sink,
        "session-interrupted",
        "Run the migration and submit.",
        &calls,
        AgentStopReason::Cancelled {
            source: aiperf_core::model::agent::cancel::CancelSource::Operator,
        },
    ) {
        sink.submit(record).await.expect("submit record");
    }
    sink.close().await.expect("close trajectory sink");
    let output = root.path().join("out");
    let result = run_eval_replay(&harness, &attempt, &output, &["--allow-host-tools"]);
    assert!(
        result.status.success(),
        "interrupted replay failed (exit {:?}):\nstdout:\n{}\nstderr:\n{}",
        result.status.code(),
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    // Gate 2 (interrupted): the recorded call did not complete; the
    // trajectory stops as recorded with its partial evidence retained.
    let checkpoint: Value = serde_json::from_slice(
        &fs::read(output.join("replay-checkpoint.json")).expect("checkpoint exists"),
    )
    .expect("checkpoint parses");
    let completed = checkpoint["completed"].as_array().expect("completed list");
    assert_eq!(completed.len(), 1, "checkpoint={checkpoint}");
    assert_eq!(completed[0]["completed"]["classification"], "partial");
    let tool_time: Value = serde_json::from_slice(
        &fs::read(output.join("profile_export_graph_tool_time.json")).expect("tool time exists"),
    )
    .expect("tool time parses");
    let commands = tool_time["commands"].as_array().expect("commands rows");
    assert_eq!(commands.len(), 1, "tool_time={tool_time}");
    assert_eq!(commands[0]["disposition"], "interrupted");
    assert!(commands[0]["duration_s"].is_null());
    assert_eq!(tool_time["measured_command_count"], 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn eval_run_source_missing_eval_yaml_refuses_before_attempt_reads() {
    let harness = AIPerfHarness::new().await;
    let root = tempfile::tempdir().expect("temporary fixture root");
    let run_dir = root.path().join("run");
    fs::create_dir_all(&run_dir).expect("create run dir");
    // A plan + journal pair without the unconditional eval.yaml: binding
    // refuses before any trial read.
    fs::write(run_dir.join("plan.json"), "{}").expect("write plan stub");
    fs::write(run_dir.join("journal.jsonl"), "").expect("write journal stub");
    let output = root.path().join("out");
    let result = run_eval_replay(&harness, &run_dir, &output, &[]);
    assert!(
        !result.status.success(),
        "a run directory without eval.yaml must be refused"
    );
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("eval.yaml") || stderr.contains("plan"),
        "refusal names the config path: {stderr}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn imported_source_without_an_image_or_host_tools_opt_in_refuses() {
    let harness = AIPerfHarness::new().await;
    let root = tempfile::tempdir().expect("temporary fixture root");
    let exchange = fixture_exchange(
        &root.path().join("testbed"),
        "input.txt",
        "fixture marker\n",
    );
    let attempt = write_attempt_dir(root.path(), "session-fixture-h1", &exchange).await;
    let output = root.path().join("out");
    // Recorded commands are untrusted input: without --image (a Docker
    // sandbox) or the explicit --allow-host-tools opt-in, the replay refuses
    // rather than executing them on the host.
    let result = run_eval_replay(&harness, &attempt, &output, &[]);
    assert!(
        !result.status.success(),
        "tools-on imported replay without an image or the host-tools opt-in must refuse"
    );
    let stderr = String::from_utf8_lossy(&result.stderr);
    assert!(
        stderr.contains("allow_host_tools") || stderr.contains("allow-host-tools"),
        "refusal names the opt-in: {stderr}"
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn atif_source_defaults_the_model_from_the_recording() {
    let harness = AIPerfHarness::new().await;
    let root = tempfile::tempdir().expect("temporary fixture root");
    let atif = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../workloads/tests/input/fixtures/recorded_agent_session_import/atif/v1.8-shell-tools.json")
        .canonicalize()
        .expect("ATIF fixture resolves");
    let output = root.path().join("out");
    // No --model: the ATIF document's recorded agent model is the replay's
    // default served id.
    let mut command = std::process::Command::new(crate::common::exec_binary());
    command
        .args(["eval", "replay"])
        .arg(&atif)
        .arg("--model-runtime")
        .arg(&harness.mock.url)
        .arg("--hardware")
        .arg("test-fixture")
        .arg("--allow-host-tools")
        .arg("--output")
        .arg(&output);
    let result = command.output().expect("run aiperf eval replay");
    let config: Value = serde_yaml::from_str(
        &fs::read_to_string(output.join("replay-config.yaml")).expect("replay config exists"),
    )
    .expect("replay config parses");
    assert_eq!(
        config["benchmark"]["model"],
        json!("fixture-model"),
        "config={config}"
    );
    assert!(
        result.status.success(),
        "ATIF replay with the recorded model default failed (exit {:?}):\nstderr:\n{}",
        result.status.code(),
        String::from_utf8_lossy(&result.stderr)
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn completed_host_replay_resume_reports_prepared_width_without_work() {
    const CAPTURE_CAPACITY: usize = 4096;
    let harness = AIPerfHarness::new_with(crate::common::MockServerConfig {
        fast: true,
        no_tokenizer: true,
        request_capture_capacity: CAPTURE_CAPACITY,
        ..Default::default()
    })
    .await;
    let root = tempfile::tempdir().expect("temporary fixture root");
    let exchange = fixture_exchange(
        &root.path().join("testbed"),
        "input.txt",
        "fixture marker\n",
    );
    let attempt = write_attempt_dir(root.path(), "session-completed-host", &exchange).await;
    let output = root.path().join("out");
    let first = run_eval_replay(
        &harness,
        &attempt,
        &output,
        &["--allow-host-tools", "--concurrency", "1"],
    );
    assert!(first.status.success(), "{first:?}");
    let checkpoint_path = output.join("replay-checkpoint.json");
    let checkpoint = fs::read(&checkpoint_path).expect("checkpoint exists");
    let requests = harness.mock.state.request_captures();
    assert!(requests.iter().any(|request| request.method == "POST"));
    // Capture includes preparation probes and the replay's timing warmup,
    // not just the recorded exchange. Start a fresh window for the no-op.
    harness.mock.state.clear_request_captures();

    let resumed = run_eval_replay(
        &harness,
        &attempt,
        &output,
        &["--allow-host-tools", "--concurrency", "1", "--resume"],
    );
    assert!(resumed.status.success(), "{resumed:?}");
    assert_eq!(fs::read(&checkpoint_path).unwrap(), checkpoint);
    let resumed_requests = harness.mock.state.request_captures();
    assert!(
        resumed_requests.len() < CAPTURE_CAPACITY,
        "resume capture window overflowed"
    );
    assert!(
        resumed_requests
            .iter()
            .all(|request| request.method != "POST"),
        "completed resume sent an inference request"
    );
    let report = crate::common::ArtifactReader { dir: output }.native_json();
    assert_eq!(report["run"]["mode"], "graph");
    assert_eq!(report["run"]["executed_workers"], 1);
    assert_eq!(report["run"]["graph"]["worker_count"], 1);
    assert_eq!(report["summary"]["was_cancelled"], false);
    assert!(report["summary"].get("start_time").is_none());
    assert!(report["summary"].get("end_time").is_none());
    // The no-op classification is runtime-only, not a native-v2 field.
    assert!(report["summary"].get("admitted_zero_traces").is_none());
}

/// A loopback forwarder in front of the harness mock that damages the replay's
/// backend-metadata sidecar at the one point the command path leaves
/// reachable between the producer's write and the replay's merge.
///
/// `eval replay` runs the profile (whose artifact writer produces
/// `backend-metadata.json`), then probes the endpoint's `/metrics` for the end
/// Prometheus snapshot, then merges the endpoint section into the sidecar. The
/// first `/metrics` request that arrives once the sidecar exists is therefore
/// strictly after the producer's write and strictly before the merge, so
/// replacing the file there is deterministic and needs no production hook.
/// Everything else is forwarded byte for byte, so the profile run itself is
/// served by the real mock. Plain threads keep the forwarder independent of
/// the test's async runtime while the test blocks on the child process.
fn spawn_sidecar_damaging_proxy(
    upstream_url: &str,
    sidecar: PathBuf,
    damaged: &'static [u8],
) -> String {
    let upstream = upstream_url
        .strip_prefix("http://")
        .expect("the mock serves plain http")
        .trim_end_matches('/')
        .to_owned();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind sidecar proxy");
    let url = format!("http://{}", listener.local_addr().expect("proxy address"));
    std::thread::spawn(move || {
        for client in listener.incoming() {
            let Ok(client) = client else { continue };
            let upstream = upstream.clone();
            let sidecar = sidecar.clone();
            std::thread::spawn(move || {
                forward_damaging_sidecar(client, &upstream, &sidecar, damaged);
            });
        }
    });
    url
}

/// Forward one connection to `upstream`, first damaging `sidecar` when the
/// connection opens with a `/metrics` GET and the sidecar already exists.
fn forward_damaging_sidecar(
    client: std::net::TcpStream,
    upstream: &str,
    sidecar: &Path,
    damaged: &[u8],
) {
    let mut head = [0u8; 128];
    let seen = client.peek(&mut head).unwrap_or(0);
    let head = &head[..seen];
    if head.starts_with(b"GET ")
        && head
            .windows(b"/metrics".len())
            .any(|window| window == b"/metrics")
        && sidecar.exists()
    {
        fs::write(sidecar, damaged).expect("damage the backend-metadata sidecar");
    }
    let Ok(server) = std::net::TcpStream::connect(upstream) else {
        return;
    };
    let (Ok(mut client_read), Ok(mut server_write)) = (client.try_clone(), server.try_clone())
    else {
        return;
    };
    std::thread::spawn(move || {
        let _ = std::io::copy(&mut client_read, &mut server_write);
        let _ = server_write.shutdown(std::net::Shutdown::Write);
    });
    let (mut server_read, mut client_write) = (server, client);
    let _ = std::io::copy(&mut server_read, &mut client_write);
    let _ = client_write.shutdown(std::net::Shutdown::Write);
}

#[tokio::test(flavor = "multi_thread")]
async fn damaged_backend_metadata_sidecar_is_preserved_and_warned_without_failing_the_replay() {
    let harness = AIPerfHarness::new_with(crate::common::MockServerConfig {
        fast: true,
        no_tokenizer: true,
        ..Default::default()
    })
    .await;
    // (label, damaged sidecar bytes, fragment the warning must carry)
    let cases: [(&str, &'static [u8], &str); 4] = [
        (
            "truncated",
            &br#"{"schema_version":1,"backend":"#[..],
            "parsing",
        ),
        ("array", &b"[]"[..], "is not a JSON object"),
        ("null", &b"null"[..], "is not a JSON object"),
        ("scalar", &b"1"[..], "is not a JSON object"),
    ];
    for (label, damaged, fragment) in cases {
        let root = tempfile::tempdir().expect("temporary fixture root");
        let exchange = fixture_exchange(
            &root.path().join("testbed"),
            "input.txt",
            "fixture marker\n",
        );
        let attempt = write_attempt_dir(root.path(), "session-damaged-sidecar", &exchange).await;
        let output = root.path().join("out");
        let sidecar = output.join("backend-metadata.json");
        let proxy = spawn_sidecar_damaging_proxy(&harness.mock.url, sidecar.clone(), damaged);

        let result = run_eval_replay_against(
            &proxy,
            &attempt,
            &output,
            &["--allow-host-tools", "--concurrency", "1"],
        );

        let stderr = String::from_utf8_lossy(&result.stderr);
        // The sidecar merge is best-effort: the profile result stands.
        assert!(result.status.success(), "{label}: {result:?}\n{stderr}");
        assert!(
            output.join("replay-checkpoint.json").is_file(),
            "{label}: the run's own evidence must survive the failed merge"
        );
        // The damaged bytes are exactly what the proxy planted: the merge
        // refused to replace them (and proves the seam fired between the
        // producer's write and the merge).
        assert_eq!(
            fs::read(&sidecar).expect("sidecar remains"),
            damaged,
            "{label}: a failed merge must leave the damaged sidecar unchanged\n{stderr}"
        );
        assert!(
            stderr.contains("backend metadata sidecar merge failed"),
            "{label}: missing sidecar warning\n{stderr}"
        );
        assert!(
            stderr.contains("backend-metadata.json") && stderr.contains(fragment),
            "{label}: the warning must name the artifact and the failure ({fragment})\n{stderr}"
        );
    }
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires Docker and the canonical aiperf-recorded-agent-pinchbench:v1 image"]
async fn resume_into_the_same_output_replays_only_unfinished_attempts() {
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let harness = AIPerfHarness::new().await;
    let root = tempfile::tempdir().expect("temporary fixture root");
    let run_dir = synthesize_eval_run(root.path(), &["session-fixture-c0"]).await;
    let output = root.path().join("out");
    let (first, scratch) =
        run_eval_replay_daemon_visible_tmp(&harness, &run_dir, &output, &["--concurrency", "1"]);
    let _ = fs::remove_dir_all(&scratch);
    assert!(
        first.status.success(),
        "initial replay failed (exit {:?}):\nstderr:\n{}",
        first.status.code(),
        String::from_utf8_lossy(&first.stderr)
    );
    // A resume into the same output replaces the generated artifacts
    // (create-new would fail EEXIST), and every admitted trial holds a
    // verified-success checkpoint row: the run exits 0 with nothing to do.
    let checkpoint_path = output.join("replay-checkpoint.json");
    let checkpoint_before = fs::read(&checkpoint_path).expect("checkpoint exists");
    let (resumed, scratch) = run_eval_replay_daemon_visible_tmp(
        &harness,
        &run_dir,
        &output,
        &["--concurrency", "1", "--resume"],
    );
    let _ = fs::remove_dir_all(&scratch);
    assert!(
        resumed.status.success(),
        "resume replay failed (exit {:?}):\nstdout:\n{}\nstderr:\n{}",
        resumed.status.code(),
        String::from_utf8_lossy(&resumed.stdout),
        String::from_utf8_lossy(&resumed.stderr)
    );
    // The checkpoint still classifies exactly the one recorded trial: no
    // duplicate or recycled evidence joined the run.
    let checkpoint: Value = serde_json::from_slice(
        &fs::read(output.join("replay-checkpoint.json")).expect("checkpoint exists"),
    )
    .expect("checkpoint parses");
    let completed = checkpoint["completed"].as_array().expect("completed list");
    assert_eq!(
        completed.len(),
        1,
        "resume must not duplicate completed trials: {checkpoint}"
    );
    assert_eq!(completed[0]["completed"]["classification"], "successful");
    // The no-op resume must not rewrite the first run's checkpoint (the
    // measured evidence) at all.
    let checkpoint_after = fs::read(&checkpoint_path).expect("checkpoint exists");
    assert_eq!(
        checkpoint_before, checkpoint_after,
        "the no-op resume must keep the first run's checkpoint byte-identical"
    );

    // A resume with changed topology facts is refused before the run begins,
    // and the refusal never overwrites the prior run's CLI-owned evidence:
    // the generated config is staged beside the real path and promoted only
    // after the engine accepts the join.
    let config_before = fs::read(output.join("replay-config.yaml")).expect("config exists");
    let topology_before = fs::read(output.join("topology.json")).expect("topology exists");
    let binding_before = fs::read(output.join("replay-binding.json")).expect("binding exists");
    let (refused, scratch) = run_eval_replay_daemon_visible_tmp(
        &harness,
        &run_dir,
        &output,
        &["--concurrency", "2", "--resume"],
    );
    let _ = fs::remove_dir_all(&scratch);
    assert!(
        !refused.status.success(),
        "a changed-facts resume must refuse the join:\nstdout:\n{}",
        String::from_utf8_lossy(&refused.stdout)
    );
    for (name, before) in [
        ("replay-config.yaml", &config_before),
        ("topology.json", &topology_before),
        ("replay-binding.json", &binding_before),
    ] {
        let after = fs::read(output.join(name)).expect("prior evidence still exists");
        assert_eq!(
            &after, before,
            "a refused resume never overwrites the prior run's {name}"
        );
    }
    assert!(
        !output.join("replay-config.staged.yaml").exists(),
        "the staged config is removed when the join is refused"
    );
    assert_eq!(
        fs::read(&checkpoint_path).expect("checkpoint exists"),
        checkpoint_before,
        "a refused resume never rewrites the checkpoint"
    );
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires Docker and the canonical aiperf-recorded-agent-pinchbench:v1 image"]
async fn attempts_exceeding_concurrency_all_replay_in_one_pass() {
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let harness = AIPerfHarness::new().await;
    let root = tempfile::tempdir().expect("temporary fixture root");
    let run_dir =
        synthesize_eval_run(root.path(), &["session-fixture-c0", "session-fixture-c1"]).await;
    let output = root.path().join("out");
    // Two admitted trials at --concurrency 1: a `sessions` bound would
    // replay one and fail the other as absent; one-pass replays both.
    let (result, scratch) =
        run_eval_replay_daemon_visible_tmp(&harness, &run_dir, &output, &["--concurrency", "1"]);
    let _ = fs::remove_dir_all(&scratch);
    assert!(
        result.status.success(),
        "two trials at --concurrency 1 must both replay (exit {:?}):\nstderr:\n{}",
        result.status.code(),
        String::from_utf8_lossy(&result.stderr)
    );
    let binding: Value = serde_json::from_slice(
        &fs::read(output.join("replay-binding.json")).expect("binding exists"),
    )
    .expect("binding parses");
    assert_eq!(
        binding["denominators"],
        json!({"selected": 2, "admitted": 2, "excluded": 0, "completed": 2, "failed": 0}),
        "binding={binding}"
    );
}

// ---------------------------------------------------------------------------
// Docker lane: the whole-system replay journeys.
// These require a running Docker daemon and the canonical
// `aiperf-recorded-agent-pinchbench:v1` image.
// ---------------------------------------------------------------------------

#[cfg(target_os = "linux")]
use super::test_eval_run_harbor::DOCKER_E2E_LOCK;

/// The overlay fixture backing the synthesized eval run's dataset.
#[cfg(target_os = "linux")]
fn overlay_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/openlab_overlay")
}

/// Copy a directory tree (small fixture trees only).
#[cfg(target_os = "linux")]
fn copy_tree(source: &Path, destination: &Path) {
    fs::create_dir_all(destination).expect("create copy destination");
    for entry in fs::read_dir(source).expect("read copy source") {
        let entry = entry.expect("read dir entry");
        let target = destination.join(entry.file_name());
        if entry.file_type().expect("file type").is_dir() {
            copy_tree(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), &target).expect("copy file");
        }
    }
}

/// The local canonical pinch image's digest-pinned identity, as the replay's
/// environment restoration requires.
#[cfg(target_os = "linux")]
fn pinch_image_id() -> String {
    let inspect = std::process::Command::new("docker")
        .args([
            "image",
            "inspect",
            "aiperf-recorded-agent-pinchbench:v1",
            "--format",
            "{{.Id}}",
        ])
        .output()
        .expect("docker image inspect runs");
    assert!(
        inspect.status.success(),
        "the canonical pinch image must exist locally: {}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    String::from_utf8_lossy(&inspect.stdout).trim().to_owned()
}

/// The exchange recorded into each synthesized trial: one deterministic
/// `echo` over the image's own content, then submit. Image-native
/// restoration (no staged overlay workspace) means the recorded command must
/// not depend on a staged `/testbed` file — the live run stages nothing.
#[cfg(target_os = "linux")]
fn docker_exchange() -> FixtureExchange {
    let command = "echo seeded-input".to_owned();
    let tool_output = "seeded-input\n".to_owned();
    let user = json!({
        "role": "user",
        "content": "Inspect the workspace and identify the seeded file, then submit."
    });
    let assistant = json!({
        "role": "assistant",
        "content": null,
        "tool_calls": [{
            "id": "c0.0",
            "type": "function",
            "function": {
                "name": "bash",
                "arguments": json!({"command": command}).to_string(),
            },
        }],
    });
    let result = json!({
        "role": "tool",
        "tool_call_id": "c0.0",
        "content": tool_output,
    });
    FixtureExchange {
        user_wire: serde_json::to_vec(&user).expect("user wire"),
        assistant_tool_wire: serde_json::to_vec(&assistant).expect("assistant wire"),
        tool_result_wire: serde_json::to_vec(&result).expect("tool wire"),
        command,
        tool_output,
    }
}

/// Synthesize a complete eval run directory over the overlay fixture:
/// `eval.yaml`, `plan.json` (config equality on the absolutized paths),
/// `journal.jsonl` (opened/started/sealed/finished/closed), and one
/// canonical trajectory trial per `sessions` entry. Returns the run dir.
/// The trajectory seal and plan binding are computed from the written bytes.
#[cfg(target_os = "linux")]
async fn synthesize_eval_run(root: &Path, sessions: &[&str]) -> PathBuf {
    let run_dir = root.join("run");
    // Copy the overlay fixture with its cache-isolation policy neutralized:
    // the replay binder refuses an overlay that immutably demands a cache
    // transform, because the replay declares its own policy at replay time.
    let overlay = root.join("overlay");
    copy_tree(&overlay_root(), &overlay);
    let descriptor = fs::read_to_string(overlay.join("overlay.toml")).expect("read overlay.toml");
    let descriptor = descriptor
        .replace(
            "cache_isolation = \"fixed_shape_first_message\"",
            "cache_isolation = \"disabled\"",
        )
        .replace(
            "first_message_prefix_digits = 32",
            "first_message_prefix_digits = 0",
        );
    fs::write(overlay.join("overlay.toml"), descriptor).expect("write overlay.toml");
    // The replay binder admits only ordinary standard task directories: the
    // recorded-replay package's native-graph program has no standing here
    // (the recorded trajectory drives the replay), so the copied manifest is
    // rewritten to the ordinary shape.
    fs::write(
        overlay.join("tasks/replay/task.toml"),
        concat!(
            "schema_version = \"1.0\"\n",
            "artifacts = []\n\n",
            "[task]\n",
            "name = \"openlab/fixture-recorded-replay\"\n\n",
            "[environment]\n",
            "workdir = \"/testbed\"\n",
            "network = \"no-network\"\n\n",
            "[agent]\n",
            "network = \"no-network\"\n",
        ),
    )
    .expect("write ordinary task.toml");
    let overlay_str = overlay.to_string_lossy().into_owned();
    let config_value = json!({
        "schema": "aiperf.eval/1",
        "dataset": {
            "kind": "openlab",
            "overlay": overlay_str,
            "tasks": ["recorded-replay"],
        },
        "endpoint_profiles": {
            "default": {
                "type": "chat",
                "urls": ["http://127.0.0.1:1/v1"],
                "model": "mock-model",
                "streaming": true,
            },
        },
        "agent": {
            "kind": "native",
            "preset": "aiperf-shell-v1",
            "limits": {"model_calls": null, "wall_time_seconds": null},
            "sampling": {"temperature": null, "max_output_tokens": null},
        },
        "sandbox": {},
    });
    fs::create_dir_all(&run_dir).expect("create run dir");
    fs::write(
        run_dir.join("eval.yaml"),
        serde_yaml::to_string(&config_value).expect("eval.yaml serializes"),
    )
    .expect("write eval.yaml");

    // Bind the overlay for the plan's member identities.
    let config: aiperf_eval::capture::run_config::EvalRunConfig =
        serde_json::from_value(config_value.clone()).expect("typed eval config");
    let bound = aiperf_eval::execution::task::openlab::bind(&config, Path::new("/"))
        .expect("overlay fixture binds");
    let tasks: Vec<Value> = bound
        .tasks
        .iter()
        .map(|task| {
            json!({
                "name": task.manifest.name,
                "ordinal": task.manifest.ordinal,
                "harbor_sha256": task.manifest.harbor_sha256,
                "source_digest": task.manifest.source_digest.as_str(),
                "normalized_package_digest": task.manifest.normalized_package_digest.as_str(),
            })
        })
        .collect();
    // The plan's lock/selection identities must match what the binder
    // recomputes from the overlay (the binder's validate_lock re-acquires
    // the retained overlay and compares byte-identically) — a fake digest
    // now refuses.
    let plan_value = json!({
        "schema": "aiperf.eval/1",
        "kind": "scheduled",
        "config": config_value,
        "lock_sha256": bound.tasks[0].manifest.lock_sha256,
        "selection_sha256": bound.tasks[0].manifest.selection_sha256,
        "tasks": tasks,
        "agent_definition_digest": "b".repeat(64),
        "aiperf": env!("CARGO_PKG_VERSION"),
        "image_ledger_sha256": null,
        "comparability_key": "2".repeat(64),
        "report_hash_key": "3".repeat(64),
    });
    let plan_bytes = serde_json::to_vec_pretty(&plan_value).expect("plan serializes");
    fs::write(run_dir.join("plan.json"), &plan_bytes).expect("write plan.json");
    // Mint the journal's opened plan digest exactly as the binder recomputes
    // it: SHA-256 over the domain tag and the typed document's canonical
    // serialization — never over the bytes as formatted on disk.
    let plan_digest = {
        let document: aiperf_eval::runs::scheduler::plan::EvalRunPlanDocument =
            serde_json::from_slice(&plan_bytes).expect("plan parses as the typed document");
        document.digest().expect("plan digest serializes")
    };

    // The trials and the journal that seals them. The recorded image
    // identity is digest-pinned, as the replay's restoration requires.
    let image_id = pinch_image_id();
    let exchange = docker_exchange();
    let mut journal: Vec<Value> = vec![json!({
        "seq": 0,
        "at_ns": 1,
        "event": {
            "kind": "opened",
            "schema": "aiperf.eval.journal/1",
            "generation": 0,
            "plan_digest": plan_digest,
            "comparability_key": "2".repeat(64),
            "aiperf": env!("CARGO_PKG_VERSION"),
        },
    })];
    let mut seq = 1_u64;
    for (index, session_id) in sessions.iter().enumerate() {
        let key = json!({
            "repetition": {
                "endpoint_profile_id": "default",
                "task_id": "recorded-replay",
                "repetition_index": 0,
            },
            "trial_index": index,
        });
        let relative_dir = format!("trials/default/recorded-replay/rep-0/trial-{index}");
        let trial_dir = run_dir.join(&relative_dir);
        fs::create_dir_all(&trial_dir).expect("create attempt dir");
        let store = TrajectoryStore::new();
        let sink = store
            .open(&trial_dir, TrajectoryMode::Full, Default::default(), None)
            .await
            .expect("open trajectory sink");
        for record in shell_submit_records(&sink, session_id, &exchange) {
            sink.submit(record).await.expect("submit record");
        }
        sink.close().await.expect("close trajectory sink");
        let trajectory_bytes =
            fs::read(trial_dir.join("trajectory.jsonl")).expect("read trajectory");
        let trajectory_sha256 = {
            use sha2::{Digest, Sha256};
            format!("{:x}", Sha256::digest(&trajectory_bytes))
        };
        fs::write(
            trial_dir.join("trial.json"),
            serde_json::to_vec_pretty(&json!({
                "schema": "aiperf.eval.trial/1",
                "key": key,
                "image_id": image_id,
            }))
            .expect("attempt doc serializes"),
        )
        .expect("write trial.json");
        journal.push(json!({
            "seq": seq,
            "at_ns": seq as i64 + 1,
            "event": {"kind": "trial_started", "key": key, "verify_only": false},
        }));
        seq += 1;
        journal.push(json!({
            "seq": seq,
            "at_ns": seq as i64 + 1,
            "event": {
                "kind": "agent_stage_sealed",
                "key": key,
                "trajectory_sha256": trajectory_sha256,
            },
        }));
        seq += 1;
        journal.push(json!({
            "seq": seq,
            "at_ns": seq as i64 + 1,
            "event": {
                "kind": "trial_finished",
                "key": key,
                "classification": {"kind": "scored", "passed": true, "authority": "aiperf_verified"},
                "reward": 1.0,
                "record": format!("{relative_dir}/verify-0/verification.json"),
                "trajectory_sha256": trajectory_sha256,
                "stop": null,
                "frozen_patch": false,
                "session_retire_errors": 0,
            },
        }));
        seq += 1;
    }
    journal.push(json!({
        "seq": seq,
        "at_ns": seq as i64 + 1,
        "event": {"kind": "closed", "complete": true},
    }));
    let journal_text = journal
        .iter()
        .map(|record| serde_json::to_string(record).expect("journal record serializes"))
        .collect::<Vec<_>>()
        .join("\n")
        + "\n";
    fs::write(run_dir.join("journal.jsonl"), journal_text).expect("write journal.jsonl");
    run_dir
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires Docker and the canonical aiperf-recorded-agent-pinchbench:v1 image"]
async fn eval_run_trial_replays_end_to_end_in_docker() {
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let harness = AIPerfHarness::new().await;
    let root = tempfile::tempdir().expect("temporary fixture root");
    let run_dir = synthesize_eval_run(root.path(), &["session-fixture-d0"]).await;
    let output = root.path().join("out");
    // The replay is invoked with a userinfo-credentialed endpoint: the
    // credential reaches the endpoint on the wire (the mock answers the
    // Basic-auth request) but must never persist into any recorded artifact.
    let credentialed_runtime =
        harness
            .mock
            .url
            .replacen("http://", "http://replay-user:REPLAY-E2E-SECRET@", 1);
    let redacted_runtime = aiperf_core::model::exchange::redact::redact_url(&credentialed_runtime);
    assert_eq!(
        redacted_runtime,
        harness
            .mock
            .url
            .replacen("http://", "http://<redacted>@", 1)
    );
    let (result, scratch) = run_eval_replay_daemon_visible_tmp_with_runtime(
        &harness,
        &run_dir,
        &output,
        &[],
        &credentialed_runtime,
    );
    let scratch_gone = fs::remove_dir_all(&scratch);
    let _ = scratch_gone;
    if !result.status.success() {
        eprintln!("KEPT fixture: {}", root.path().display());
        std::mem::forget(root);
    }
    let evidence = |name: &str| {
        fs::read_to_string(output.join(name)).unwrap_or_else(|_| format!("<{name} unreadable>"))
    };
    assert!(
        result.status.success(),
        "eval run replay failed (exit {:?}):\nstdout:\n{}\nstderr:\n{}\ncheckpoint:\n{}\nfailures.tsv:\n{}\nlog tail:\n{}",
        result.status.code(),
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr),
        evidence("replay-checkpoint.json"),
        evidence("failures.tsv"),
        evidence("logs/aiperf.log")
            .lines()
            .rev()
            .take(40)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect::<Vec<_>>()
            .join("\n"),
    );

    // Gate 7(a): the fixture eval run's trial replays with the recorded
    // image restored and tools executed and measured in Docker.
    let checkpoint: Value = serde_json::from_slice(
        &fs::read(output.join("replay-checkpoint.json")).expect("checkpoint exists"),
    )
    .expect("checkpoint parses");
    let completed = checkpoint["completed"].as_array().expect("completed list");
    assert_eq!(completed.len(), 1, "checkpoint={checkpoint}");
    assert_eq!(completed[0]["completed"]["classification"], "successful");
    assert_eq!(completed[0]["completed"]["terminal_reason"], "submitted");
    assert_eq!(completed[0]["completed"]["successful_call_count"], 2);

    // The binding evidence carries every denominator and the image identity.
    let image_id = pinch_image_id();
    let binding: Value = serde_json::from_slice(
        &fs::read(output.join("replay-binding.json")).expect("binding exists"),
    )
    .expect("binding parses");
    assert_eq!(
        binding["denominators"],
        json!({"selected": 1, "admitted": 1, "excluded": 0, "completed": 1, "failed": 0}),
        "binding={binding}"
    );
    assert_eq!(
        binding["binding"]["trials"][0]["recorded_image"],
        json!(image_id)
    );
    // The bind-time observed topology facts join the resume identity — with
    // the endpoint authority credential-redacted, never raw.
    assert_eq!(
        binding["binding"]["topology"]["endpoint_authority"],
        json!(redacted_runtime)
    );
    assert_eq!(binding["binding"]["topology"]["concurrency"], json!(1));
    assert_eq!(binding["fidelity_annotations"], json!([]));

    // Tools executed in the recorded image: one measured bash command plus
    // the submit control operation.
    let tool_time: Value = serde_json::from_slice(
        &fs::read(output.join("profile_export_graph_tool_time.json")).expect("tool time exists"),
    )
    .expect("tool time parses");
    assert_eq!(tool_time["command_count"], 2, "tool_time={tool_time}");
    let commands = tool_time["commands"].as_array().expect("commands rows");
    assert_eq!(commands[0]["disposition"], "execute");
    assert_eq!(commands[0]["diverged"], false);
    assert!(
        commands[0]["duration_s"].as_f64().expect("duration") > 0.0,
        "the bash interval is measured live in the container: {tool_time}"
    );
    assert!(
        tool_time["backend"]
            .as_str()
            .expect("backend")
            .starts_with("docker:"),
        "tool backend is the restored image: {tool_time}"
    );

    // Provenance labels the applied cache transform; topology records the
    // declared policy.
    let provenance: Value = serde_json::from_slice(
        &fs::read(output.join("replay-provenance.json")).expect("provenance exists"),
    )
    .expect("provenance parses");
    assert_eq!(provenance["cache_isolation_mode"], "first_message_prefix");
    let topology: Value =
        serde_json::from_slice(&fs::read(output.join("topology.json")).expect("topology exists"))
            .expect("topology parses");
    assert_eq!(topology["cache_isolation"], "fresh");
    assert_eq!(topology["images"]["recorded"], json!([image_id]));
    assert_eq!(
        topology["endpoint"]["authority"],
        json!(redacted_runtime),
        "topology.json records the redacted authority: {topology}"
    );
    // The checkpoint's resume identity carries the same redacted authority.
    assert_eq!(
        checkpoint["topology_facts"]["endpoint_authority"],
        json!(redacted_runtime),
        "the checkpoint never persists credentials: {checkpoint}"
    );

    // The whole-tree pin: the planted credential appears in NO file the run
    // wrote — config, evidence documents, exports, or logs.
    let mut offenders = Vec::new();
    let mut stack = vec![output.clone()];
    while let Some(dir) = stack.pop() {
        for entry in fs::read_dir(&dir).expect("read output dir") {
            let entry = entry.expect("dir entry");
            let path = entry.path();
            let file_type = entry.file_type().expect("file type");
            if file_type.is_symlink() {
                continue;
            }
            if file_type.is_dir() {
                stack.push(path);
            } else if let Ok(bytes) = fs::read(&path)
                && bytes
                    .windows("REPLAY-E2E-SECRET".len())
                    .any(|window| window == b"REPLAY-E2E-SECRET")
            {
                offenders.push(path);
            }
        }
    }
    assert!(
        offenders.is_empty(),
        "the endpoint credential persisted into replay artifacts: {offenders:?}"
    );
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires Docker and the canonical aiperf-recorded-agent-pinchbench:v1 image"]
async fn eval_run_containment_reports_both_denominators_on_container_failure() {
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let harness = AIPerfHarness::new().await;
    let root = tempfile::tempdir().expect("temporary fixture root");
    let run_dir =
        synthesize_eval_run(root.path(), &["session-fixture-c0", "session-fixture-c1"]).await;
    // Force the second trial's container create to fail: pre-create every
    // name the driver could assign its trace — the invocation prefix, the
    // sanitized `phase-0::<session>::instance-<N>` slug, and the container sequence —
    // so the create conflicts regardless of admission order and counter race.
    let mut blockers = Vec::new();
    for instance in 0..2 {
        for sequence in 0..2 {
            let name = format!(
                "aiperf-native-graph-agent-phase-0-session-fixture-c1-instance-{instance}-{sequence:x}"
            );
            let created = std::process::Command::new("docker")
                .args([
                    "create",
                    "--name",
                    &name,
                    "aiperf-recorded-agent-pinchbench:v1",
                    "true",
                ])
                .output()
                .expect("docker create runs");
            assert!(
                created.status.success(),
                "blocker container {name} must create: {}",
                String::from_utf8_lossy(&created.stderr)
            );
            blockers.push(name);
        }
    }
    let output = root.path().join("out");
    let (result, scratch) =
        run_eval_replay_daemon_visible_tmp(&harness, &run_dir, &output, &["--concurrency", "2"]);
    for name in &blockers {
        let _ = std::process::Command::new("docker")
            .args(["rm", "-f", name])
            .output();
    }
    let _ = fs::remove_dir_all(&scratch);
    assert!(
        result.status.success(),
        "contained failure must not fail the run (exit {:?}):\nstdout:\n{}\nstderr:\n{}",
        result.status.code(),
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    // Gate 4: the neighbor completes, the failed trial is classified with
    // its bounded cause, and the run reports both denominators.
    let binding: Value = serde_json::from_slice(
        &fs::read(output.join("replay-binding.json")).expect("binding exists"),
    )
    .expect("binding parses");
    assert_eq!(
        binding["denominators"],
        json!({"selected": 2, "admitted": 2, "excluded": 0, "completed": 1, "failed": 1}),
        "binding={binding}"
    );
    let failures = fs::read_to_string(output.join("failures.tsv")).expect("failures.tsv exists");
    let rows: Vec<&str> = failures.lines().collect();
    assert_eq!(rows.len(), 2, "one failure row plus the header: {failures}");
    assert_eq!(rows[0], "adapter\ttask_id\tclassification\tcause");
    assert!(
        rows[1].ends_with("\tFailed\ttool_environment_start"),
        "failure row carries the bounded start-stage cause: {failures}"
    );
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires Docker and the canonical aiperf-recorded-agent-pinchbench:v1 image"]
async fn mini_swe_recording_replays_with_docker_tools() {
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let harness = AIPerfHarness::new().await;
    let root = tempfile::tempdir().expect("temporary fixture root");
    let recording = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures/recorded_agent_replay/pinch_task_pack/recording.json.zst");
    let output = root.path().join("out");
    let (result, scratch) = run_eval_replay_daemon_visible_tmp(
        &harness,
        &recording,
        &output,
        &["--image", "aiperf-recorded-agent-pinchbench:v1"],
    );
    let _ = fs::remove_dir_all(&scratch);
    assert!(
        result.status.success(),
        "Mini-SWE replay failed (exit {:?}):\nstdout:\n{}\nstderr:\n{}",
        result.status.code(),
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    // Gate 7(b): the Mini-SWE recording replays with tools executed and
    // measured in the retargeted image, and the trajectory submits.
    let checkpoint: Value = serde_json::from_slice(
        &fs::read(output.join("replay-checkpoint.json")).expect("checkpoint exists"),
    )
    .expect("checkpoint parses");
    let completed = checkpoint["completed"].as_array().expect("completed list");
    assert_eq!(completed.len(), 1, "checkpoint={checkpoint}");
    assert_eq!(completed[0]["completed"]["classification"], "successful");
    assert_eq!(completed[0]["completed"]["terminal_reason"], "submitted");
    assert_eq!(completed[0]["completed"]["successful_call_count"], 5);
    let tool_time: Value = serde_json::from_slice(
        &fs::read(output.join("profile_export_graph_tool_time.json")).expect("tool time exists"),
    )
    .expect("tool time parses");
    assert_eq!(tool_time["command_count"], 5, "tool_time={tool_time}");
    assert!(
        tool_time["backend"]
            .as_str()
            .expect("backend")
            .starts_with("docker:"),
        "tools measured in docker: {tool_time}"
    );
    let failures = fs::read_to_string(output.join("failures.tsv")).expect("failures.tsv exists");
    assert_eq!(failures, "adapter\ttask_id\tclassification\tcause\n");
}

#[cfg(target_os = "linux")]
#[tokio::test(flavor = "multi_thread")]
#[ignore = "requires Docker and the canonical aiperf-recorded-agent-pinchbench:v1 image"]
async fn atif_shell_trajectory_replays_with_docker_tools() {
    let _docker = DOCKER_E2E_LOCK
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let harness = AIPerfHarness::new().await;
    let root = tempfile::tempdir().expect("temporary fixture root");
    let atif = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../workloads/tests/input/fixtures/recorded_agent_session_import/atif/v1.8-shell-tools.json")
        .canonicalize()
        .expect("ATIF fixture resolves");
    let output = root.path().join("out");
    let result = run_eval_replay(
        &harness,
        &atif,
        &output,
        &["--image", "aiperf-recorded-agent-pinchbench:v1"],
    );
    assert!(
        result.status.success(),
        "ATIF replay failed (exit {:?}):\nstdout:\n{}\nstderr:\n{}",
        result.status.code(),
        String::from_utf8_lossy(&result.stdout),
        String::from_utf8_lossy(&result.stderr)
    );

    // Gate 7(c): the shell-shaped ATIF replays with tools executed and
    // measured in the retargeted image, and the trajectory submits.
    let checkpoint: Value = serde_json::from_slice(
        &fs::read(output.join("replay-checkpoint.json")).expect("checkpoint exists"),
    )
    .expect("checkpoint parses");
    let completed = checkpoint["completed"].as_array().expect("completed list");
    assert_eq!(completed.len(), 1, "checkpoint={checkpoint}");
    assert_eq!(completed[0]["completed"]["classification"], "successful");
    assert_eq!(completed[0]["completed"]["terminal_reason"], "submitted");
    assert_eq!(completed[0]["completed"]["successful_call_count"], 3);
    let tool_time: Value = serde_json::from_slice(
        &fs::read(output.join("profile_export_graph_tool_time.json")).expect("tool time exists"),
    )
    .expect("tool time parses");
    assert_eq!(tool_time["command_count"], 2, "tool_time={tool_time}");
    assert!(
        tool_time["backend"]
            .as_str()
            .expect("backend")
            .starts_with("docker:"),
        "tools measured in docker: {tool_time}"
    );
}
