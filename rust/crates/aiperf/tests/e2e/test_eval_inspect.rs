// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval inspect`.
//!
//! Two fixture families:
//!
//! - A hand-built `aiperf.trajectory/1` trial written by the production
//!   trajectory writer under fixed timestamps, so the text/JSON/HTML renders
//!   are byte-exact raw-stdout goldens (claim 1) and the canary seeded across
//!   a prompt, a message, a tool argument, a tool result, the session id, and
//!   the tool name proves the redaction contract (claim 7): `--redact` never
//!   renders it in any format, every payload shows as elided with its length,
//!   and the header says "redacted", while the same trial without
//!   `--redact` renders in full with the "sensitive" header.
//! - A real mock-backed echo `eval run`, proving the command over a genuine
//!   eval run directory (auto-selected single trial, sealed), and the
//!   keyed-pseudonym arm of `--redact` through the run's Protected plan key.
//!
//! The malformed-input firings (corrupt payload, broken seal, truncated or
//! non-dense log) exit 2 with nothing on stdout: validation fails closed
//! before any rendering.

#![cfg(unix)]

use std::num::{NonZeroU8, NonZeroU32, NonZeroU64};
use std::path::Path;

use aiperf_core::model::agent::limits::AgentCounters;
use aiperf_core::model::agent::limits::AgentLimits;
use aiperf_core::model::agent::limits::AgentTimeLedger;
use aiperf_core::model::agent::limits::ChildLimits;
use aiperf_core::model::agent::limits::TokenLimits;
use aiperf_core::model::agent::spec::TrajectoryMode;
use aiperf_core::model::agent::stop::AgentStopReason;
use aiperf_core::model::agent::tool::ToolTermination;
use aiperf_core::model::agent::trajectory::AgentDefinitionDigest;
use aiperf_core::model::agent::trajectory::AgentPath;
use aiperf_core::model::agent::trajectory::Blob;
use aiperf_core::model::agent::trajectory::BudgetRefusedEvent;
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
use aiperf_core::model::exchange::wire::ToolCallId;
use aiperf_engine::kernel::agent::trajectory::TrajectoryStore;
use aiperf_eval::model::core::TRIAL_SCHEMA;
use aiperf_eval::model::wire::trial::identity::RepetitionKey;
use aiperf_eval::model::wire::trial::identity::TrialKey;
use aiperf_eval::model::wire::trial::record::agent::{AgentOutcomeDocument, TrajectoryDocument};
use aiperf_eval::runs::scheduler::trial_worker::TrialDocument;
use aiperf_mock_server::MockServerConfig;
use bytes::Bytes;
use serde_json::{Value, json};

use crate::common::AIPerfHarness;

/// The canary family: one shared marker substring covers every seeded
/// location, so a single `contains` assertion proves absence.
const CANARY_PROMPT: &str = "CANARYPROMPT-7f6e5d4c-never-share";
const CANARY_MESSAGE: &str = "CANARYMESSAGE-1a2b3c4d-never-share";
const CANARY_ARG: &str = "CANARYARG-5e6f7081-never-share";
const CANARY_RESULT: &str = "CANARYRESULT-92a3b4c5-never-share";
const CANARY_SESSION: &str = "CANARYSESSION-d6e7f809-never-share";
const CANARY_TOOL: &str = "CANARYTOOL-a1b2c3d4-never-share";
const FIXTURE_CALL_ID: &str = "call-fixture-1";
const FIXTURE_UUID: &str = "12345678-1234-1234-1234-123456789abc";

/// Run the CLI with an exact argument vector and capture its exit code and
/// output. Inspect performs no network I/O, so no mock or environment
/// preparation is needed.
fn run_aiperf(args: &[String]) -> (i32, String, String) {
    let output = std::process::Command::new(crate::native_executable::binary(env!(
        "CARGO_BIN_EXE_aiperf"
    )))
    .args(args)
    .output()
    .expect("spawn aiperf");
    (
        output.status.code().unwrap_or(-1),
        String::from_utf8(output.stdout).expect("stdout is UTF-8"),
        String::from_utf8(output.stderr).expect("stderr is UTF-8"),
    )
}

/// Invoke `eval inspect <dir>` with extra flags.
fn inspect(dir: &Path, extra: &[&str]) -> (i32, String, String) {
    let mut args = vec![
        "eval".to_owned(),
        "inspect".to_owned(),
        dir.display().to_string(),
    ];
    args.extend(extra.iter().map(|flag| flag.to_string()));
    run_aiperf(&args)
}

/// Collect every object key in a JSON document, recursively.
fn collect_keys(value: &Value, keys: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, child) in map {
                keys.push(key.clone());
                collect_keys(child, keys);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_keys(item, keys);
            }
        }
        _ => {}
    }
}

fn fixture_limits() -> AgentLimits {
    AgentLimits {
        max_parallel_tool_calls: std::num::NonZeroU8::MIN,
        model_calls: NonZeroU32::new(4).expect("nonzero"),
        tool_calls: None,
        max_tool_calls_per_turn: Some(NonZeroU32::new(32).expect("nonzero")),
        command_timeout_ns: NonZeroU64::new(60_000_000_000).expect("nonzero"),
        tokens: TokenLimits {
            uncached_input: None,
            cached_input: None,
            output: None,
            total: None,
        },
        context_tokens: None,
        enable_summarize: false,
        proactive_summarization_threshold: None,
        wall_time_ns: None,
        working_time_ns: None,
        history_bytes: Some(NonZeroU32::new(8 * 1024 * 1024).expect("nonzero")),
        max_response_bytes: NonZeroU32::new(8 * 1024 * 1024).expect("nonzero"),
        consecutive_format_errors: Some(NonZeroU8::new(3).expect("nonzero")),
        children: ChildLimits {
            max_live: 0,
            max_total: 0,
            max_depth: 0,
        },
    }
}

/// The fixture's six records with fixed timestamps and dense, unique blob
/// sequence numbers (0-5 in allocation order).
fn fixture_records() -> Vec<TrajectoryRecord> {
    let root = AgentPath::root();
    vec![
        TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: root.clone(),
            at_ns: 1_000,
            event: TrajectoryEvent::Started(Box::new(StartedEvent {
                program: AgentDefinitionDigest::new("a".repeat(64)).expect("valid digest"),
                limits: fixture_limits(),
                parent_call: None,
                session_id: CANARY_SESSION.to_owned(),
            })),
        },
        TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: root.clone(),
            at_ns: 2_000,
            event: TrajectoryEvent::ModelCallPlanned(ModelCallPlannedEvent {
                call: ModelCallIndex::new(0),
                appended: vec![Blob::stored(
                    0,
                    Bytes::from(format!("user prompt: {CANARY_PROMPT}")),
                )],
                policy_records: Vec::new(),
                tools: None,
                sampling: Blob::stored(1, Bytes::from_static(b"{\"temperature\":0.7}")),
                max_output_tokens: Some(16),
            }),
        },
        TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: root.clone(),
            at_ns: 3_000,
            event: TrajectoryEvent::ModelCallCompleted(ModelCallCompletedEvent {
                call: ModelCallIndex::new(0),
                message: Blob::stored(2, Bytes::from(format!("assistant reply: {CANARY_MESSAGE}"))),
                tool_calls: vec![ToolCallHeader {
                    call_id: ToolCallId::new(FIXTURE_CALL_ID).expect("valid call id"),
                    name: CANARY_TOOL.to_owned(),
                    args: Blob::stored(3, Bytes::from(format!("{{\"text\":\"{CANARY_ARG}\"}}"))),
                }],
                finish: FinishReason::ToolCalls,
                usage: Usage {
                    prompt_tokens: 10,
                    cached_prompt_tokens: 4,
                    completion_tokens: 5,
                },
                record_uuid: uuid::Uuid::parse_str(FIXTURE_UUID).expect("valid uuid"),
            }),
        },
        TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: root.clone(),
            at_ns: 4_000,
            event: TrajectoryEvent::ToolCallPlanned(ToolCallPlannedEvent {
                call_id: ToolCallId::new(FIXTURE_CALL_ID).expect("valid call id"),
                tool: CANARY_TOOL.to_owned(),
                // The same argument bytes under a new sequence number: the
                // writer's digest dedup shares one file for both references.
                args: Blob::stored(4, Bytes::from(format!("{{\"text\":\"{CANARY_ARG}\"}}"))),
            }),
        },
        TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: root.clone(),
            at_ns: 5_000,
            event: TrajectoryEvent::ToolCallCompleted(ToolCallCompletedEvent {
                call_id: ToolCallId::new(FIXTURE_CALL_ID).expect("valid call id"),
                termination: ToolTermination::Exited { code: 0 },
                output: Blob::stored(5, Bytes::from(format!("tool output: {CANARY_RESULT}"))),
                raw_output_bytes: 20,
                duration_ns: 1_000,
            }),
        },
        TrajectoryRecord {
            persistence: None,
            seq: 0,
            path: root,
            at_ns: 6_000,
            event: TrajectoryEvent::Stopped(Box::new(StoppedEvent {
                stop: AgentStopReason::Submitted,
                ledger: AgentTimeLedger {
                    wall_time_ns: 5_000,
                    queue_ns: 100,
                    provision_ns: 200,
                    backoff_ns: 0,
                    sink_ns: 0,
                },
                counters: AgentCounters {
                    model_calls: 1,
                    tool_calls: 1,
                    uncached_input_tokens: 6,
                    cached_input_tokens: 4,
                    output_tokens: 5,
                    format_errors: 0,
                },
            })),
        },
    ]
}

/// Write the fixture trial through the production writer (create-new,
/// no-follow, digest-indexed), so the inspected bytes are the real format.
/// The trial directory may already exist (the run-layout caller pre-creates
/// the nested tree); the writer creates its files create-new inside it.
fn write_fixture_attempt(attempt: &Path) {
    std::fs::create_dir_all(attempt).expect("create the fixture attempt directory");
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let store = TrajectoryStore::new();
        let sink = store
            .open(attempt, TrajectoryMode::Full, Default::default(), None)
            .await
            .expect("open sink");
        for record in fixture_records() {
            sink.submit(record).await.expect("submit record");
        }
        sink.close().await.expect("close");
    });
}

/// One fixture trial under a run directory's eval layout, with the run's
/// Protected `plan.json` carrying a fixed report hash key.
fn write_fixture_run(root: &Path) -> std::path::PathBuf {
    let run = root.join("run");
    let attempt = run
        .join("trials")
        .join("echo")
        .join("instruction")
        .join("rep-0")
        .join("trial-0");
    std::fs::create_dir_all(&attempt).expect("create the attempt tree");
    write_fixture_attempt(&attempt);
    std::fs::write(
        run.join("plan.json"),
        "{\"schema\":\"aiperf.eval/1\",\"report_hash_key\":\"000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f\"}",
    )
    .expect("write plan.json");
    run
}

/// Seal the fixture: the digest and count computed from the exact log bytes,
/// as the writer's close acknowledgment reports them.
fn write_seal(attempt: &Path) {
    use sha2::{Digest, Sha256};
    let log = std::fs::read(attempt.join("trajectory.jsonl")).expect("read log");
    let sha256 = format!("{:x}", Sha256::digest(&log));
    let records = log.iter().filter(|byte| **byte == b'\n').count();
    std::fs::write(
        attempt.join("trial.json"),
        serde_json::to_string_pretty(&json!({
            "task_id": "instruction",
            "repetition_index": 0,
            "trial_index": 0,
            "trajectory": { "sha256": sha256, "records": records },
        }))
        .expect("seal serializes"),
    )
    .expect("write trial.json");
}

/// Seal the fixture through the suite's own serializer
/// (`aiperf.eval.trial/1`): the seal lives at `agent.trajectory` inside the
/// agent outcome. Building the typed document (rather than hand-writing its
/// JSON) keeps this fixture honest against suite schema changes.
fn write_suite_seal(attempt: &Path) {
    use sha2::{Digest, Sha256};
    let log = std::fs::read(attempt.join("trajectory.jsonl")).expect("read log");
    let sha256 = format!("{:x}", Sha256::digest(&log));
    let records = log.iter().filter(|byte| **byte == b'\n').count() as u64;
    let document = trial_document(Some(TrajectoryDocument { sha256, records }));
    std::fs::write(
        attempt.join("trial.json"),
        serde_json::to_vec_pretty(&document).expect("seal serializes"),
    )
    .expect("write trial.json");
}

/// The eval run trial document with the given trajectory seal arm (None = an
/// agent outcome claiming the agent ran with no seal; omit the arm entirely
/// for the never-ran posture).
fn trial_document(trajectory: Option<TrajectoryDocument>) -> TrialDocument {
    TrialDocument {
        verification_authority: None,
        schema: TRIAL_SCHEMA.to_owned(),
        key: TrialKey {
            repetition: RepetitionKey {
                endpoint_profile_id: "echo".to_owned(),
                task_id: "instruction".to_owned(),
                repetition_index: 0,
            },
            trial_index: 0,
        },
        image_id: None,
        image_emulation: None,
        effective_workdir: None,
        selected_verifier_image_id: None,
        verifier_image_id: None,
        artifacts: None,
        base_commit: None,
        base_tree: None,
        agent: Some(AgentOutcomeDocument {
            stop: AgentStopReason::Submitted,
            counters: AgentCounters {
                model_calls: 1,
                tool_calls: 1,
                uncached_input_tokens: 6,
                cached_input_tokens: 4,
                output_tokens: 5,
                format_errors: 0,
            },
            ledger: AgentTimeLedger {
                wall_time_ns: 5_000,
                queue_ns: 100,
                provision_ns: 200,
                backoff_ns: 0,
                sink_ns: 0,
            },
            trajectory,
            submit_call: None,
            child_fault: None,
        }),
        external_agent: None,
        provider_setup: None,
        patch: None,
        token_source: None,
        client_capture: None,
        clock: None,
    }
}

// ---------------------------------------------------------------------------
// Claim 1: each format renders a validated trajectory; the HTML is
// self-contained. Goldens are the raw stdout bytes, regenerated only by the
// ignored `regenerate_goldens` test below and reviewed like any other diff.
// ---------------------------------------------------------------------------

#[test]
fn inspect_text_matches_the_golden() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    let (code, stdout, stderr) = inspect(&attempt, &[]);
    assert!(code == 0, "inspect failed: {stderr}");
    assert_eq!(stdout, include_str!("goldens/eval_inspect/text.txt"));
}

#[test]
fn inspect_json_matches_the_golden() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    let (code, stdout, stderr) = inspect(&attempt, &["--format", "json"]);
    assert!(code == 0, "inspect failed: {stderr}");
    assert_eq!(stdout, include_str!("goldens/eval_inspect/json.json"));
}

#[test]
fn inspect_html_matches_the_golden_and_is_self_contained() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    let (code, stdout, stderr) = inspect(&attempt, &["--format", "html"]);
    assert!(code == 0, "inspect failed: {stderr}");
    assert_eq!(stdout, include_str!("goldens/eval_inspect/html.html"));
    assert_self_contained(&stdout);
}

#[test]
fn inspect_budget_refusal_redacts_labels_but_keeps_diagnostics_in_all_formats() {
    let root = tempfile::tempdir().expect("tempdir");
    let cause = "CANARY-private-budget-cause";
    let unit = "CANARY-private-budget-unit";
    let records = [
        fixture_records().remove(0),
        TrajectoryRecord {
            persistence: None,
            seq: 1,
            path: AgentPath::root(),
            at_ns: 2_000,
            event: TrajectoryEvent::BudgetRefused(BudgetRefusedEvent {
                cause: cause.to_owned(),
                unit: unit.to_owned(),
                requested: 4_096,
                committed: 12_000,
                limit: Some(16_384),
                remaining: Some(4_384),
            }),
        },
    ];
    let log: String = records
        .iter()
        .map(|record| format!("{}\n", serde_json::to_string(record).expect("serialize")))
        .collect();
    std::fs::write(root.path().join("trajectory.jsonl"), log).expect("write trajectory");

    for format in ["text", "json", "html"] {
        let (code, full, stderr) = inspect(root.path(), &["--format", format]);
        assert_eq!(code, 0, "full {format}: {stderr}");
        assert!(
            full.contains(cause) && full.contains(unit),
            "{format}: {full}"
        );
        let (code, redacted, stderr) = inspect(root.path(), &["--format", format, "--redact"]);
        assert_eq!(code, 0, "redacted {format}: {stderr}");
        assert!(!redacted.contains("CANARY"), "{format}: {redacted}");
        assert!(redacted.contains("redacted"), "{format}: {redacted}");
        assert!(redacted.contains("hmac-sha256:"), "{format}: {redacted}");
        for output in [&full, &redacted] {
            assert!(
                output.contains("requested 4096, committed 12000, limit 16384, remaining 4384"),
                "{format}: {output}"
            );
        }
    }
}

#[test]
fn inspect_timing_provenance_and_redaction_across_all_formats() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    let log_path = attempt.join("trajectory.jsonl");
    let text = std::fs::read_to_string(&log_path).expect("read log");
    let mut records: Vec<Value> = text
        .lines()
        .map(|line| serde_json::from_str(line).expect("record"))
        .collect();
    records.insert(
        2,
        json!({"seq":2, "path":[], "at_ns":2950,
        "event":{"model_call_first_token":{"call":0}}}),
    );
    let mut log = String::new();
    for (seq, record) in records.iter_mut().enumerate() {
        record["seq"] = json!(seq);
        log.push_str(&serde_json::to_string(record).expect("serialize"));
        log.push('\n');
    }
    std::fs::write(log_path, log).expect("write log");
    write_seal(&attempt);
    let path = attempt.join("trial.json");
    let mut document: Value =
        serde_json::from_slice(&std::fs::read(&path).expect("read seal")).expect("document");
    document["client_capture"] = json!({
        "plane": "client", "raw_bytes": "absent", "CANARY-private-key": "CANARY-private-value",
        "raw": {"path": "CANARY-private-raw-path", "digest": "sha256:CANARY-private-digest",
            "rows": 3, "rows_skipped": 1, "status": "partial",
            "partial_reasons": ["payload_missing", "CANARY-private-reason", "directory_sync_failed",
                "exchange_incomplete", "reconciliation_mismatch"]},
        "in_container_model_calls": "not_observed",
        "reconciliation": {"status": "mismatched", "model_calls": 5, "records": 4,
            "raw_rows": 3, "rows_skipped": 1, "request_only_rows": 1, "completed_calls": 3,
            "reasons": ["model_call_count", "usage_unavailable", "CANARY-private-reason"],
            "CANARY-private-key": "CANARY-private-value"}
    });
    std::fs::write(path, serde_json::to_vec(&document).expect("serialize"))
        .expect("write document");
    for format in ["text", "json", "html"] {
        let (code, stdout, stderr) = inspect(&attempt, &["--format", format, "--redact"]);
        assert_eq!(code, 0, "{format}: {stderr}");
        assert!(!stdout.contains("CANARY"), "{format}: {stdout}");
        assert!(stdout.contains("client_capture"), "{format}: {stdout}");
        for label in [
            "reconciliation",
            "not_observed",
            "usage_unavailable",
            "exchange_incomplete",
        ] {
            assert!(stdout.contains(label), "{format}: {stdout}");
        }
        assert!(stdout.contains("trajectory_clock"), "{format}: {stdout}");
        assert!(
            stdout.contains("first token observed (at_ns is the client-observed arrival)"),
            "{format}: {stdout}"
        );
        assert!(!stdout.contains("ttft_ns"), "{format}: {stdout}");
        assert!(stdout.contains("event_settlement_ns"), "{format}: {stdout}");
        if format == "json" {
            let value: Value = serde_json::from_str(&stdout).expect("json");
            assert!(value["model_call_timing"][0].get("ttft_ns").is_none());
            assert!(value["model_call_timing"][0].get("latency_ns").is_none());
            assert_eq!(
                value["model_call_timing"][0]["fidelity"],
                "event_settlement_not_request_latency"
            );
            assert_eq!(value["model_call_timing"][0]["event_settlement_ns"], 1000);
            assert_eq!(
                value["client_capture"],
                json!({
                    "plane": "client", "raw_bytes": "absent",
                    "raw": {"rows": 3, "rows_skipped": 1, "status": "partial",
                        "partial_reasons": ["payload_missing", "directory_sync_failed",
                            "exchange_incomplete", "reconciliation_mismatch"]},
                    "in_container_model_calls": "not_observed",
                    "reconciliation": {"status": "mismatched", "model_calls": 5, "records": 4,
                        "raw_rows": 3, "rows_skipped": 1, "request_only_rows": 1, "completed_calls": 3,
                        "reasons": ["model_call_count", "usage_unavailable"]}
                })
            );
        }
    }
}

/// The run-layout goldens: a sealed trial under a run directory renders
/// with the structured identity and `sealed: yes` in every format.
#[test]
fn inspect_of_a_sealed_run_matches_the_goldens() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_fixture_run(root.path());
    let attempt = run.join("trials/echo/instruction/rep-0/trial-0");
    write_seal(&attempt);
    for (format, golden) in [
        ("text", include_str!("goldens/eval_inspect/run_text.txt")),
        ("json", include_str!("goldens/eval_inspect/run_json.json")),
        ("html", include_str!("goldens/eval_inspect/run_html.html")),
    ] {
        let (code, stdout, stderr) = inspect(&run, &["--format", format]);
        assert!(code == 0, "inspect {format} failed: {stderr}");
        assert_eq!(stdout, golden, "the sealed run {format} render");
    }
    let (_, html, _) = inspect(&run, &["--format", "html"]);
    assert_self_contained(&html);
}

fn assert_self_contained(html: &str) {
    for forbidden in ["http://", "https://", "src=", "href=", "@import", "url("] {
        assert!(
            !html.contains(forbidden),
            "the self-contained page must not reference {forbidden:?}"
        );
    }
}

/// Regenerate the goldens from the production binary. Ignored by default;
/// run explicitly with `--ignored` after a deliberate output change and
/// review the golden diff like any other change.
#[test]
#[ignore = "regenerates the checked-in goldens"]
fn regenerate_goldens() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    let out_dir =
        std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/e2e/goldens/eval_inspect");
    std::fs::create_dir_all(&out_dir).expect("create golden directory");
    for (format, file) in [
        ("text", "text.txt"),
        ("json", "json.json"),
        ("html", "html.html"),
    ] {
        let (code, stdout, stderr) = inspect(&attempt, &["--format", format]);
        assert!(code == 0, "inspect {format} failed: {stderr}");
        std::fs::write(out_dir.join(file), &stdout).expect("write golden");
    }

    // The sealed run-layout set: the same fixture under a run directory with
    // its seal written, exercising the structured identity and sealed header.
    let run = write_fixture_run(root.path());
    let sealed_attempt = run.join("trials/echo/instruction/rep-0/trial-0");
    write_seal(&sealed_attempt);
    for (format, file) in [
        ("text", "run_text.txt"),
        ("json", "run_json.json"),
        ("html", "run_html.html"),
    ] {
        let (code, stdout, stderr) = inspect(&run, &["--format", format]);
        assert!(code == 0, "inspect run {format} failed: {stderr}");
        std::fs::write(out_dir.join(file), &stdout).expect("write golden");
    }
}

// ---------------------------------------------------------------------------
// Claim 7: the canary never renders under --redact, in any format; the same
// trial without --redact renders in full (the vacuity guard).
// ---------------------------------------------------------------------------

#[test]
fn redact_never_renders_the_canary_and_full_always_does() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    for format in ["text", "json", "html"] {
        let (code, full, stderr) = inspect(&attempt, &["--format", format]);
        assert!(code == 0, "full {format} failed: {stderr}");
        assert!(
            full.contains("sensitive"),
            "full {format} header says sensitive"
        );
        for canary in [CANARY_PROMPT, CANARY_MESSAGE, CANARY_ARG, CANARY_RESULT] {
            assert!(
                full.contains(canary),
                "full {format} render shows the payload canary (the redact proof is not vacuous)"
            );
        }
        assert!(
            full.contains(CANARY_SESSION) && full.contains(CANARY_TOOL),
            "full {format} render shows the label canaries (the redact proof is not vacuous)"
        );

        let (code, redacted, stderr) = inspect(&attempt, &["--format", format, "--redact"]);
        assert!(code == 0, "redacted {format} failed: {stderr}");
        assert!(
            redacted.contains("redacted"),
            "redacted {format} header says redacted"
        );
        // Non-vacuous elision evidence per format: the text/HTML renders say
        // ": elided (N bytes)" (the bare word "elided" would match the HTML
        // page's own CSS class); the JSON view carries the variant key.
        if format == "json" {
            assert!(
                redacted.contains("\"elided\""),
                "redacted json marks payloads with the elided variant"
            );
        } else {
            assert!(
                redacted.contains(": elided ("),
                "redacted {format} shows payloads as elided with their lengths"
            );
        }
        assert!(
            !redacted.contains("CANARY"),
            "no canary family member appears in redacted {format} output"
        );
        assert!(
            !redacted.contains(CANARY_SESSION),
            "the session id is pseudonymized in redacted {format}"
        );
        assert!(
            !redacted.contains(CANARY_TOOL),
            "the tool name is pseudonymized in redacted {format}"
        );
    }

    // Payload parity, proven field by field: every payload the full JSON
    // render shows in full appears in the redacted JSON render as the elided
    // variant carrying the same byte length.
    let (code, full, _) = inspect(&attempt, &["--format", "json"]);
    assert!(code == 0);
    let (code, redacted, _) = inspect(&attempt, &["--format", "json", "--redact"]);
    assert!(code == 0);
    let full: Value = serde_json::from_str(&full).expect("full json parses");
    let redacted: Value = serde_json::from_str(&redacted).expect("redacted json parses");
    let rows = full["rows"].as_array().expect("rows");
    let redacted_rows = redacted["rows"].as_array().expect("rows");
    assert_eq!(rows.len(), redacted_rows.len());
    let mut payloads = 0;
    for (row, redacted_row) in rows.iter().zip(redacted_rows) {
        let row_payloads = row["payloads"].as_array().expect("payloads");
        let redacted_payloads = redacted_row["payloads"].as_array().expect("payloads");
        assert_eq!(row_payloads.len(), redacted_payloads.len());
        for (slot, redacted_slot) in row_payloads.iter().zip(redacted_payloads) {
            assert_eq!(slot["role"], redacted_slot["role"]);
            let full_payload = &slot["payload"];
            let redacted_payload = &redacted_slot["payload"];
            assert!(
                redacted_payload.get("full").is_none()
                    && redacted_payload.get("not_retained").is_none(),
                "the redacted render never carries a full payload: {redacted_payload}"
            );
            assert_eq!(
                full_payload["full"]["bytes"], redacted_payload["elided"]["bytes"],
                "the elided projection keeps the exact byte length"
            );
            payloads += 1;
        }
    }
    assert!(payloads > 0, "the fixture carries payloads to compare");
}

/// A bare trial directory holds no run key: the redactor runs under a
/// per-invocation ephemeral key — labels and provider-minted call ids
/// pseudonymize (joins survive within one render), nothing prints raw, and
/// two invocations share no pseudonym material.
#[test]
fn redact_over_a_bare_attempt_dir_pseudonymizes_ephemerally() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    let (code, first, stderr) = inspect(&attempt, &["--redact"]);
    assert!(code == 0, "redact failed: {stderr}");
    assert!(
        first.contains("hmac-sha256:"),
        "ephemeral pseudonyms, not raw labels: {first}"
    );
    assert!(!first.contains("CANARY"), "no canary leaks");
    assert!(
        !first.contains(FIXTURE_CALL_ID),
        "the provider-minted call id pseudonymizes too"
    );
    let (code, second, stderr) = inspect(&attempt, &["--redact"]);
    assert!(code == 0, "second redact failed: {stderr}");
    assert_ne!(
        first, second,
        "ephemeral keys differ per invocation, so the pseudonyms differ"
    );
}

/// Run-layout redaction without a readable run key fails closed — no silent
/// downgrade to weaker redaction.
#[test]
fn redact_without_a_readable_run_key_fails_closed() {
    for defect in ["missing", "not-hex"] {
        let root = tempfile::tempdir().expect("tempdir");
        let run = write_fixture_run(root.path());
        match defect {
            "missing" => std::fs::remove_file(run.join("plan.json")).expect("remove plan"),
            _ => std::fs::write(run.join("plan.json"), r#"{"report_hash_key":"not-hex"}"#)
                .expect("write bad plan"),
        }
        let (code, stdout, stderr) = inspect(&run, &["--redact"]);
        assert_eq!(code, 2, "{defect} plan.json exits 2");
        assert!(stdout.is_empty());
        assert!(
            stderr.contains("cannot read the run's plan.json report hash key"),
            "{defect} diagnostic: {stderr}"
        );
    }
}

/// Within a run directory the redactor is keyed by the Protected plan key:
/// labels and provider-minted call ids become stable keyed pseudonyms.
#[test]
fn redact_within_a_run_dir_uses_the_run_key() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_fixture_run(root.path());
    let (code, stdout, stderr) = inspect(&run, &["--redact"]);
    assert!(code == 0, "redact failed: {stderr}");
    assert!(stdout.contains("hmac-sha256:"));
    assert!(!stdout.contains("CANARY"));
    assert!(!stdout.contains(CANARY_SESSION));
    assert!(
        !stdout.contains(FIXTURE_CALL_ID),
        "keyed redaction pseudonymizes the provider-minted call id"
    );
    // The redacted header pseudonymizes the task segment and keeps the
    // shareable profile id and structural segments.
    assert!(
        stdout.contains("trial: echo/hmac-sha256:"),
        "the run-layout identity keeps the profile id and pseudonymizes the task: {stdout}"
    );
    assert!(stdout.contains("/rep-0/trial-0"));
}

// ---------------------------------------------------------------------------
// The seal and the selector.
// ---------------------------------------------------------------------------

#[test]
fn a_verified_seal_marks_the_header_sealed() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    write_seal(&attempt);
    let (code, stdout, stderr) = inspect(&attempt, &[]);
    assert!(code == 0, "inspect failed: {stderr}");
    assert!(stdout.contains("sealed: yes"), "header: {stdout}");
}

/// The suite writer's document shape (`aiperf.eval.trial/1`, seal at
/// `agent.trajectory`) verifies identically to the flat writer's.
#[test]
fn a_suite_shaped_seal_verifies() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    write_suite_seal(&attempt);
    let (code, stdout, stderr) = inspect(&attempt, &[]);
    assert!(code == 0, "suite-shaped inspect failed: {stderr}");
    assert!(stdout.contains("sealed: yes"), "header: {stdout}");
}

/// Suite-shaped failures: a tampered digest, a wrong record count, and an
/// agent arm that claims the agent ran but carries no seal all fail closed.
#[test]
fn a_suite_shaped_seal_fails_closed_on_mismatch_or_absence() {
    for tamper in ["digest", "count", "absent"] {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        write_fixture_attempt(&attempt);
        write_suite_seal(&attempt);
        let seal_path = attempt.join("trial.json");
        let mut seal: Value =
            serde_json::from_slice(&std::fs::read(&seal_path).expect("read")).expect("seal parses");
        match tamper {
            "digest" => seal["agent"]["trajectory"]["sha256"] = json!("0".repeat(64)),
            "count" => {
                let records = seal["agent"]["trajectory"]["records"]
                    .as_u64()
                    .expect("count");
                seal["agent"]["trajectory"]["records"] = json!(records + 1);
            }
            _ => seal["agent"]["trajectory"] = Value::Null,
        }
        std::fs::write(&seal_path, serde_json::to_vec(&seal).expect("serialize")).expect("write");
        let (code, stdout, stderr) = inspect(&attempt, &[]);
        assert_eq!(code, 2, "suite-shaped {tamper} exits 2");
        assert!(stdout.is_empty(), "{tamper} renders nothing");
        let expected = if tamper == "absent" {
            "records no trajectory seal"
        } else {
            "seal mismatch"
        };
        assert!(stderr.contains(expected), "{tamper} diagnostic: {stderr}");
    }
}

/// A suite document whose agent arm is null (the agent never ran, or the
/// trial was interrupted before the outcome) renders honestly unsealed —
/// the same posture as an absent trial.json.
#[test]
fn a_suite_document_without_an_agent_arm_renders_unsealed() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    let mut document = trial_document(None);
    document.agent = None;
    std::fs::write(
        attempt.join("trial.json"),
        serde_json::to_vec_pretty(&document).expect("serializes"),
    )
    .expect("write trial.json");
    let (code, stdout, stderr) = inspect(&attempt, &[]);
    assert!(code == 0, "unsealed suite document failed: {stderr}");
    assert!(stdout.contains("sealed: unsealed"), "header: {stdout}");
}

#[test]
fn the_selector_reaches_the_attempt_and_defaults_its_index() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_fixture_run(root.path());
    for selector in ["echo/instruction/rep-0", "echo/instruction/rep-0/trial-0"] {
        let (code, stdout, stderr) = inspect(&run, &["--trial", selector]);
        assert!(code == 0, "selector {selector}: {stderr}");
        assert!(
            stdout.contains("trial: echo/instruction/rep-0/trial-0"),
            "the identity names the selected trial: {stdout}"
        );
    }
}

#[test]
fn selection_failures_exit_2_before_rendering() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_fixture_run(root.path());
    let (code, stdout, stderr) = inspect(&run, &["--trial", "echo/instruction/rep-9"]);
    assert_eq!(code, 2, "a missing trial exits 2");
    assert!(stdout.is_empty(), "nothing renders on a rejection");
    assert!(
        stderr.contains("no trial echo/instruction/rep-9/trial-0 under the run directory; available: echo/instruction/rep-0/trial-0"),
        "the missing-trial diagnostic names the selector and an available trial: {stderr}"
    );
    for selector in ["echo/instruction", "../.."] {
        let (code, stdout, stderr) = inspect(&run, &["--trial", selector]);
        assert_eq!(code, 2, "selector {selector} exits 2");
        assert!(stdout.is_empty(), "nothing renders on a rejection");
        assert!(
            stderr.contains("invalid --trial selector"),
            "the malformed-selector diagnostic: {stderr}"
        );
    }
    // Traversal segments with a valid segment count fire the dot-guard
    // itself (a bare `../..` trips the count check first).
    for selector in [
        "../instruction/rep-0",
        "echo/../rep-0",
        "./instruction/rep-0",
    ] {
        let (code, stdout, stderr) = inspect(&run, &["--trial", selector]);
        assert_eq!(code, 2, "selector {selector} exits 2");
        assert!(stdout.is_empty());
        assert!(
            stderr.contains("invalid --trial selector"),
            "{selector} diagnostic: {stderr}"
        );
    }
    let attempt = run
        .join("trials")
        .join("echo")
        .join("instruction")
        .join("rep-0")
        .join("trial-0");
    let (code, _, _) = inspect(&attempt, &["--trial", "echo/instruction/rep-0"]);
    assert_eq!(code, 2, "--trial on a trial dir exits 2");
    let empty = root.path().join("empty");
    std::fs::create_dir(&empty).expect("mkdir");
    let (code, stdout, _) = inspect(&empty, &[]);
    assert_eq!(code, 2, "an uninspectable directory exits 2");
    assert!(stdout.is_empty());
}

/// Usage errors take clap's conventional codes: `--help` prints to stdout
/// and exits 0; an unknown flag prints to stderr and exits 2 with nothing on
/// stdout.
#[test]
fn usage_errors_exit_with_clap_codes() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    let (code, stdout, _) = inspect(&attempt, &["--help"]);
    assert_eq!(code, 0, "--help exits 0");
    assert!(stdout.contains("--redact"), "help renders to stdout");
    let (code, stdout, stderr) = inspect(&attempt, &["--bogus-flag"]);
    assert_eq!(code, 2, "an unknown flag exits 2");
    assert!(stdout.is_empty(), "no stdout on a usage error");
    assert!(stderr.contains("unexpected argument"), "{stderr}");
}

/// Several trials with no selector, and a run with none, each fail
/// closed with their own diagnostic (the example hint is sanitized).
#[test]
fn multiple_or_no_attempts_fail_closed() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_fixture_run(root.path());
    // A second trial under the same profile/task: rep-1/trial-0.
    write_fixture_attempt(&run.join("trials/echo/instruction/rep-1/trial-0"));
    let (code, stdout, stderr) = inspect(&run, &[]);
    assert_eq!(code, 2, "two trials with no selector exits 2");
    assert!(stdout.is_empty());
    assert!(
        stderr.contains("select one with --trial"),
        "the multi-trial diagnostic: {stderr}"
    );
    assert!(
        stderr.contains("for example echo/instruction/rep-0/trial-0"),
        "the example hint names a real trial: {stderr}"
    );

    let empty_run = root.path().join("empty-run");
    std::fs::create_dir_all(empty_run.join("trials")).expect("mkdir trials");
    let (code, stdout, stderr) = inspect(&empty_run, &[]);
    assert_eq!(code, 2, "no trials exits 2");
    assert!(stdout.is_empty());
    assert!(
        stderr.contains("no trials with a trajectory"),
        "the no-trials diagnostic: {stderr}"
    );
}

/// Under --redact the error hints never print a raw task id: the same
/// two-trial run redacts the example hint's task segment.
#[test]
fn redact_pseudonymizes_error_hints() {
    let root = tempfile::tempdir().expect("tempdir");
    let run = write_fixture_run(root.path());
    write_fixture_attempt(&run.join("trials/echo/instruction/rep-1/trial-0"));
    let (code, _, stderr) = inspect(&run, &["--redact"]);
    assert_eq!(code, 2);
    assert!(
        !stderr.contains("instruction/rep"),
        "no raw task id in the hint: {stderr}"
    );
    assert!(stderr.contains("hmac-sha256:"), "pseudonymized: {stderr}");
}

// ---------------------------------------------------------------------------
// Error diagnostics never carry a raw terminal escape, on any channel
// (a hostile profile segment in a redacted hint; a hostile
// bare-trial name in a metadata error; a hostile unknown key in the
// strict seal object).
// ---------------------------------------------------------------------------

#[test]
fn error_diagnostics_never_carry_raw_control_characters() {
    let esc = '\u{1b}';
    let root = tempfile::tempdir().expect("tempdir");

    // A hostile profile directory in the multi-trial hint, redacted.
    let run = root.path().join("run");
    let hostile_profile = format!("evil{esc}[31m");
    for rep in [0, 1] {
        write_fixture_attempt(
            &run.join("trials")
                .join(&hostile_profile)
                .join("instruction")
                .join(format!("rep-{rep}"))
                .join("trial-0"),
        );
    }
    std::fs::write(
        run.join("plan.json"),
        "{\"schema\":\"aiperf.eval/1\",\"report_hash_key\":\"000102030405060708090a0b0c0d0e0f101112131415161718191a1b1c1d1e1f\"}",
    )
    .expect("write plan.json");
    let (code, _, stderr) = inspect(&run, &["--redact"]);
    assert_eq!(code, 2, "two trials with no selector exits 2");
    assert!(
        !stderr.contains(esc),
        "no raw ESC reaches stderr through the hint: {stderr:?}"
    );
    assert!(
        stderr.contains("\\u{1b}"),
        "the hostile name renders escaped: {stderr:?}"
    );

    // A hostile bare-trial directory name inside a metadata error's
    // path.
    let attempt = root.path().join(format!("attempt{esc}[31m"));
    write_fixture_attempt(&attempt);
    std::fs::write(attempt.join("trial.json"), "{not json").expect("write bad metadata");
    let (code, _, stderr) = inspect(&attempt, &[]);
    assert_eq!(code, 2);
    assert!(
        !stderr.contains(esc),
        "no raw ESC reaches stderr through the path: {stderr:?}"
    );

    // A hostile unknown key in the strict seal object — serde's
    // unknown_field message names the key.
    let attempt = root.path().join("attempt3");
    write_fixture_attempt(&attempt);
    write_seal(&attempt);
    let seal_path = attempt.join("trial.json");
    let mut seal: Value =
        serde_json::from_slice(&std::fs::read(&seal_path).expect("read")).expect("seal parses");
    let arm = seal["trajectory"].as_object_mut().expect("seal object");
    arm.remove("sha256");
    arm.insert(format!("sha256{esc}"), json!("0".repeat(64)));
    std::fs::write(&seal_path, serde_json::to_vec(&seal).expect("serialize")).expect("write");
    let (code, _, stderr) = inspect(&attempt, &[]);
    assert_eq!(code, 2);
    assert!(
        !stderr.contains(esc),
        "no raw ESC reaches stderr through the serde message: {stderr:?}"
    );
}

// ---------------------------------------------------------------------------
// No-follow: nothing on the inspected path may be a symlink.
// ---------------------------------------------------------------------------

#[test]
fn a_symlinked_target_or_component_fails_closed() {
    let root = tempfile::tempdir().expect("tempdir");

    // A symlinked bare trial directory is refused as the target.
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    let link = root.path().join("linked-attempt");
    std::os::unix::fs::symlink(&attempt, &link).expect("symlink");
    let (code, stdout, stderr) = inspect(&link, &[]);
    assert_eq!(code, 2, "a symlinked target exits 2");
    assert!(stdout.is_empty());
    assert!(stderr.contains("symlink"), "names the refusal: {stderr}");
    // The trailing-slash form (shell tab-completion produces it) must refuse
    // identically — lstat follows a trailing slash, so the check normalizes
    // the components first.
    let slashed = std::path::PathBuf::from(format!("{}/", link.display()));
    let (code, stdout, _) = inspect(&slashed, &[]);
    assert_eq!(code, 2, "a symlinked target with a trailing slash exits 2");
    assert!(stdout.is_empty());

    // A symlinked trials/ directory under a run directory is refused on
    // the auto-select path.
    let run = root.path().join("run");
    let outside = root.path().join("outside");
    std::fs::create_dir_all(&outside).expect("mkdir");
    write_fixture_attempt(&outside.join("x"));
    std::fs::create_dir(&run).expect("mkdir run");
    std::os::unix::fs::symlink(&outside, run.join("trials")).expect("symlink trials");
    let (code, stdout, _) = inspect(&run, &[]);
    assert_eq!(code, 2, "a symlinked trials/ exits 2");
    assert!(stdout.is_empty());

    // A symlinked profile component is refused on the selector path.
    let run2 = root.path().join("run2");
    std::fs::create_dir_all(run2.join("trials")).expect("mkdir trials");
    std::os::unix::fs::symlink(&outside, run2.join("trials").join("echo")).expect("symlink echo");
    let (code, stdout, _) = inspect(&run2, &["--trial", "echo/x/rep-0"]);
    assert_eq!(code, 2, "a symlinked profile component exits 2");
    assert!(stdout.is_empty());
}

// ---------------------------------------------------------------------------
// Security core: validation fails closed before any rendering. Each firing
// also pins the specific diagnostic, so a failure mode cannot pass by
// failing some other way.
// ---------------------------------------------------------------------------

#[test]
fn a_corrupt_payload_digest_fails_closed() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    let target = std::fs::read_dir(attempt.join("blobs"))
        .expect("list blobs")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .find(|path| {
            std::fs::read(path)
                .map(|bytes| {
                    bytes
                        .windows(CANARY_RESULT.len())
                        .any(|window| window == CANARY_RESULT.as_bytes())
                })
                .unwrap_or(false)
        })
        .expect("the result payload exists");
    let mut bytes = std::fs::read(&target).expect("read payload");
    bytes[0] ^= 0x01;
    std::fs::write(&target, bytes).expect("tamper payload");
    for format in ["text", "json", "html"] {
        let (code, stdout, stderr) = inspect(&attempt, &["--format", format]);
        assert_eq!(code, 2, "corrupt payload exits 2 ({format})");
        assert!(stdout.is_empty(), "nothing renders ({format})");
        assert!(
            stderr.contains("validation failed"),
            "the failure names validation ({format})"
        );
        assert!(
            stderr.contains("is missing or fails its indexed length or digest"),
            "the digest diagnostic fires ({format}): {stderr}"
        );
    }
}

/// A payload file deleted with its index row intact fails the same closed
/// path as a corrupt one.
#[test]
fn a_missing_payload_file_fails_closed() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    let target = std::fs::read_dir(attempt.join("blobs"))
        .expect("list blobs")
        .filter_map(|entry| entry.ok())
        .map(|entry| entry.path())
        .next()
        .expect("a payload file exists");
    std::fs::remove_file(&target).expect("remove payload");
    let (code, stdout, stderr) = inspect(&attempt, &[]);
    assert_eq!(code, 2, "a missing payload exits 2");
    assert!(stdout.is_empty());
    assert!(
        stderr.contains("is missing or fails its indexed length or digest"),
        "{stderr}"
    );
}

#[test]
fn a_broken_seal_fails_closed() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    write_seal(&attempt);
    // A well-formed but wrong digest: the log does not match the seal.
    let seal_path = attempt.join("trial.json");
    let seal: Value = serde_json::from_slice(&std::fs::read(&seal_path).expect("read seal"))
        .expect("seal parses");
    let mut tampered = seal;
    tampered["trajectory"]["sha256"] = json!("0".repeat(64));
    std::fs::write(
        &seal_path,
        serde_json::to_vec(&tampered).expect("serialize"),
    )
    .expect("write");
    let (code, stdout, stderr) = inspect(&attempt, &[]);
    assert_eq!(code, 2, "a broken seal exits 2");
    assert!(stdout.is_empty(), "nothing renders");
    assert!(
        stderr.contains("seal mismatch"),
        "the seal diagnostic: {stderr}"
    );
}

/// The record-count arm of the seal: a valid digest with a wrong count still
/// fails closed.
#[test]
fn a_seal_with_a_wrong_record_count_fails_closed() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    write_seal(&attempt);
    let seal_path = attempt.join("trial.json");
    let mut seal: Value = serde_json::from_slice(&std::fs::read(&seal_path).expect("read seal"))
        .expect("seal parses");
    let records = seal["trajectory"]["records"].as_u64().expect("count");
    seal["trajectory"]["records"] = json!(records + 1);
    std::fs::write(&seal_path, serde_json::to_vec(&seal).expect("serialize")).expect("write");
    let (code, stdout, stderr) = inspect(&attempt, &[]);
    assert_eq!(code, 2, "a wrong count exits 2");
    assert!(stdout.is_empty());
    assert!(stderr.contains("seal mismatch"), "{stderr}");
}

/// A malformed seal digest (not lowercase hex) is an invalid metadata
/// document, not a mere mismatch.
#[test]
fn a_malformed_seal_digest_fails_closed() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    write_seal(&attempt);
    let seal_path = attempt.join("trial.json");
    let mut seal: Value = serde_json::from_slice(&std::fs::read(&seal_path).expect("read seal"))
        .expect("seal parses");
    seal["trajectory"]["sha256"] = json!("ZZ".repeat(32));
    std::fs::write(&seal_path, serde_json::to_vec(&seal).expect("serialize")).expect("write");
    let (code, stdout, stderr) = inspect(&attempt, &[]);
    assert_eq!(code, 2, "a malformed digest exits 2");
    assert!(stdout.is_empty());
    assert!(stderr.contains("not a lowercase hex SHA-256"), "{stderr}");
}

/// A present trial.json whose trajectory arm is null while the log exists
/// is inconsistent and fails closed (an absent trial.json stays unsealed).
#[test]
fn a_null_seal_arm_with_a_present_log_fails_closed() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    std::fs::write(
        attempt.join("trial.json"),
        "{\"task_id\": \"instruction\", \"trajectory\": null}",
    )
    .expect("write null-seal trial.json");
    let (code, stdout, stderr) = inspect(&attempt, &[]);
    assert_eq!(code, 2, "a null seal arm exits 2");
    assert!(stdout.is_empty());
    assert!(
        stderr.contains("no trajectory seal was recorded"),
        "{stderr}"
    );
}

#[test]
fn a_truncated_or_non_dense_log_fails_closed() {
    for tamper in ["truncate", "non-dense"] {
        let root = tempfile::tempdir().expect("tempdir");
        let attempt = root.path().join("attempt");
        write_fixture_attempt(&attempt);
        let log = attempt.join("trajectory.jsonl");
        let bytes = std::fs::read(&log).expect("read log");
        match tamper {
            "truncate" => {
                std::fs::write(&log, &bytes[..bytes.len() - 1]).expect("truncate");
            }
            _ => {
                let text = String::from_utf8(bytes).expect("utf8");
                let mut last: Value =
                    serde_json::from_str(text.lines().last().expect("a line")).expect("parse");
                last["seq"] = json!(0);
                let mut out = text;
                out.push_str(&serde_json::to_string(&last).expect("serialize"));
                out.push('\n');
                std::fs::write(&log, out).expect("write non-dense log");
            }
        }
        let (code, stdout, stderr) = inspect(&attempt, &[]);
        assert_eq!(code, 2, "{tamper} exits 2");
        assert!(stdout.is_empty(), "{tamper} renders nothing");
        let expected = if tamper == "truncate" {
            "not newline-terminated"
        } else {
            "carries sequence"
        };
        assert!(stderr.contains(expected), "{tamper} diagnostic: {stderr}");
    }
}

/// A producer-elided log claims `redacted` in the header; the redactor then
/// runs even without `--redact`, so raw labels never print under a Protected
/// header. The log is hand-built.
#[test]
fn a_producer_elided_log_redacts_labels_automatically() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    std::fs::create_dir(&attempt).expect("mkdir");
    let started = serde_json::to_string(&fixture_records()[0]).expect("serialize started");
    let planned = json!({
        "seq": 1,
        "path": [],
        "at_ns": 2000,
        "event": {"model_call_planned": {"call": 0, "appended": [{"elided": {"len": 46}}], "sampling": {"elided": {"len": 19}}, "max_output_tokens": 16}}
    });
    let mut log = started;
    log.push('\n');
    log.push_str(&serde_json::to_string(&planned).expect("serialize"));
    log.push('\n');
    std::fs::write(attempt.join("trajectory.jsonl"), log).expect("write log");
    let (code, stdout, stderr) = inspect(&attempt, &[]);
    assert!(
        code == 0,
        "inspect of a producer-elided log failed: {stderr}"
    );
    assert!(
        stdout.contains("sensitivity: redacted"),
        "the header reports redacted: {stdout}"
    );
    assert!(
        !stdout.contains(CANARY_SESSION),
        "the raw session id never prints under a redacted header"
    );
    assert!(
        stdout.contains("hmac-sha256:"),
        "labels pseudonymize under the ephemeral key: {stdout}"
    );
}

#[test]
fn selectively_elided_records_remain_sensitive_until_explicit_redaction() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    let path = attempt.join("trajectory.jsonl");
    let log = std::fs::read_to_string(&path).expect("read log");
    let mut records: Vec<serde_json::Value> = log
        .lines()
        .map(|line| serde_json::from_str(line).expect("record"))
        .collect();
    records[1]["persistence"] = json!("env_sourced_redacted");
    records[1]["event"]["model_call_planned"]["tools"] = json!({"elided": {"len": 17}});
    let log = records
        .iter()
        .map(|record| serde_json::to_string(record).expect("serialize") + "\n")
        .collect::<String>();
    std::fs::write(path, log).expect("write selective log");
    write_seal(&attempt);
    let (code, stdout, stderr) = inspect(&attempt, &["--format", "json"]);
    assert_eq!(code, 0, "selective inspect failed: {stderr}");
    let view: serde_json::Value = serde_json::from_str(&stdout).expect("inspect JSON");
    assert_eq!(
        view["header"]["sensitivity"],
        "env_sourced_redacted_non_byte_exact_sensitive"
    );
    assert!(
        stdout.contains(CANARY_SESSION),
        "selective storage is not blanket protection"
    );
    assert_eq!(view["header"]["sealed"], true);
    assert_eq!(view["header"]["record_count"], 6);
    let payloads = view["rows"][1]["payloads"].as_array().expect("payloads");
    let payload = |role: &str| {
        &payloads
            .iter()
            .find(|payload| payload["role"] == role)
            .expect("payload role")["payload"]
    };
    assert_eq!(
        payload("appended[0]")["full"]["text"],
        format!("user prompt: {CANARY_PROMPT}")
    );
    assert_eq!(payload("tools")["elided"]["bytes"], 17);
    assert_eq!(payload("sampling")["full"]["text"], "{\"temperature\":0.7}");
    let (code, redacted, stderr) = inspect(&attempt, &["--format", "json", "--redact"]);
    assert_eq!(code, 0, "explicit redaction failed: {stderr}");
    let view: serde_json::Value = serde_json::from_str(&redacted).expect("redacted JSON");
    assert_eq!(view["header"]["sensitivity"], "redacted");
    assert!(!redacted.contains(CANARY_SESSION));
    assert!(!redacted.contains(CANARY_PROMPT));
    assert!(redacted.contains("hmac-sha256:"));
}

/// Unmarked mixed elision cannot be labelled as blanket redaction.
#[test]
fn a_mixed_redaction_state_fails_closed() {
    let root = tempfile::tempdir().expect("tempdir");
    let attempt = root.path().join("attempt");
    write_fixture_attempt(&attempt);
    let log = attempt.join("trajectory.jsonl");
    let text = std::fs::read_to_string(&log).expect("read log");
    // One more planned record whose sampling reference is elided while the
    // rest of the log is stored: the mix is the failure.
    let mixed = json!({
        "seq": 6,
        "path": [],
        "at_ns": 7000,
        "event": {"model_call_planned": {"call": 1, "appended": [{"elided": {"len": 3}}], "sampling": {"elided": {"len": 2}}, "max_output_tokens": 16}}
    });
    let mut out = text;
    out.push_str(&serde_json::to_string(&mixed).expect("serialize"));
    out.push('\n');
    std::fs::write(&log, out).expect("write mixed log");
    let (code, stdout, stderr) = inspect(&attempt, &[]);
    assert_eq!(code, 2, "a mixed log exits 2");
    assert!(stdout.is_empty());
    assert!(
        stderr.contains("mixes stored and elided payload references"),
        "{stderr}"
    );
}

// ---------------------------------------------------------------------------
// The real echo run (mock server): inspect a genuine eval run directory in
// every format, with the canary instruction seeded through the echo loop.
// ---------------------------------------------------------------------------

#[tokio::test]
async fn inspect_over_a_real_echo_run() {
    let harness = AIPerfHarness::new_with(MockServerConfig {
        fast: true,
        workers: 2,
        no_tokenizer: true,
        chat_echo_script: true,
        request_capture_capacity: 8,
        ..MockServerConfig::default()
    })
    .await;
    let root = tempfile::tempdir().unwrap();
    let config = root.path().join("echo.yaml");
    std::fs::write(
        &config,
        format!(
            r#"schema: aiperf.eval/1
dataset: {{ kind: instruction, instruction: "Call echo twice with {CANARY_PROMPT}, then submit." }}
endpoint_profiles:
  echo: {{ urls: ["{}/v1"], model: "echo-model", streaming: true }}
agent:
  kind: native
  preset: echo
  limits: {{ model_calls: 4 }}
  sampling: {{ temperature: 0.7, max_output_tokens: 128 }}
"#,
            harness.mock.url
        ),
    )
    .unwrap();
    let run_dir = root.path().join("run");
    let (code, _, stderr) = run_aiperf(&[
        "eval".to_owned(),
        "run".to_owned(),
        config.display().to_string(),
        "-o".to_owned(),
        run_dir.display().to_string(),
    ]);
    assert!(code == 0, "eval run failed: {stderr}");

    // Full render, each format: sealed, sensitive, the canary instruction and
    // its echo are visible, and the endpoint URL never is (it lives in the
    // Protected plan, not the trajectory).
    for format in ["text", "json", "html"] {
        let (code, stdout, stderr) = inspect(&run_dir, &["--format", format]);
        assert!(code == 0, "inspect {format} failed: {stderr}");
        assert!(
            stdout.contains("sensitive"),
            "full {format} header says sensitive"
        );
        assert!(
            stdout.contains(CANARY_PROMPT),
            "full {format} renders the seeded prompt"
        );
        assert!(
            !stdout.contains(&harness.mock.url),
            "the endpoint URL never renders ({format})"
        );
    }

    // The bundle-era canary carriers (working directory, git branch,
    // Authorization / HTTP headers) have no slot in the aiperf.trajectory/1
    // vocabulary — prove the absence on the real run's full JSON render by
    // walking every object key the view can emit.
    let (code, json_out, _) = inspect(&run_dir, &["--format", "json"]);
    assert!(code == 0);
    let document: Value = serde_json::from_str(&json_out).expect("json parses");
    let mut keys = Vec::new();
    collect_keys(&document, &mut keys);
    for carrier in [
        "authorization",
        "headers",
        "cwd",
        "workdir",
        "working_directory",
        "git_branch",
    ] {
        assert!(
            !keys.iter().any(|key| key == carrier),
            "the trajectory vocabulary has no {carrier:?} carrier"
        );
    }
    let (code, text, _) = inspect(&run_dir, &[]);
    assert!(code == 0);
    assert!(
        text.contains("sealed: yes"),
        "the echo attempt is sealed: {text}"
    );
    assert!(text.contains("trial: echo/instruction/rep-0/trial-0"));
    assert!(
        text.contains("model_calls: 3 completed, 0 failed, 0 format errors"),
        "the echo loop's three calls: {text}"
    );

    // --redact over the run dir: keyed pseudonyms, no canary, Protected header.
    for format in ["text", "json", "html"] {
        let (code, stdout, stderr) = inspect(&run_dir, &["--format", format, "--redact"]);
        assert!(code == 0, "redact {format} failed: {stderr}");
        assert!(!stdout.contains("CANARY"), "no canary in redacted {format}");
        assert!(
            stdout.contains("hmac-sha256:"),
            "keyed pseudonyms in redacted {format}"
        );
        assert!(
            stdout.contains("redacted"),
            "redacted {format} header says redacted"
        );
    }
}
