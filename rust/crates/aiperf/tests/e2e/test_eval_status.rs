// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval status` end-to-end at the compiled binary: the
//! read-only journal projection, the asserted `--format text|json` fields
//! (six JSON fields and the two text lines), sanitized plan-attributed refusals
//! on unreadable or non-suite directories, and the help/usage exit codes. The
//! in-crate pins (the eval `status` module) cover the renderer and the
//! in-process dispatch; this module is the linked native-binary proof for the
//! same contract, and it asserts the command never leaks task/endpoint/model
//! values and never modifies the run directory.

#![cfg(unix)]

use std::fs;
use std::path::Path;

use aiperf_eval::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
use aiperf_eval::model::wire::trial::identity::RepetitionKey;
use aiperf_eval::model::wire::trial::identity::TrialKey;
use aiperf_eval::runs::journal::EvalJournal;
use aiperf_eval::runs::scheduler::plan::{EvalRunPlanDocument, PlannedTask};

use crate::common::AIPerfHarness;

/// The canaries: the fixture plan's model name, endpoint URL and task ids
/// must never surface in either status format ("neither format exposes task,
/// endpoint or model values", the eval `status` module). The task
/// id is deliberately long so a contains-check cannot pass vacuously.
const CANARIES: [&str; 3] = [
    "status-canary-model-xq42",
    "status-canary-endpoint-xq42.internal.example",
    "status-canary-task-xq42",
];

/// Writes a minimal live suite run directory (`plan.json` + `journal.jsonl`
/// with one open trial) and returns the directory plus the byte contents
/// of both files at creation time.
fn write_live_suite_dir(parent: &Path) -> (std::path::PathBuf, Vec<u8>, Vec<u8>) {
    let dir = parent.join("suite-live");
    fs::create_dir_all(&dir).unwrap();
    let config = serde_json::from_value(serde_json::json!({
        "schema": "aiperf.eval/1",
        "dataset": { "kind": "harbor", "lock": "/unused/lock.json", "max_source_bytes": 1048576, "max_source_entries": 100, "tasks": ["status-canary-task-xq42", "b"] },
        "endpoint_profiles": { "p": { "urls": ["http://status-canary-endpoint-xq42.internal.example:9/v1"], "model": CANARIES[0], "streaming": true } },
        "agent": { "kind": "native", "preset": "aiperf-shell-v1", "limits": { "model_calls": 8, "wall_time_seconds": 600.0 }, "sampling": { "temperature": 0.0, "max_output_tokens": 64 } },
        "sandbox": { "verifier_egress": "none" }, "run": {}
    }))
    .unwrap();
    let plan = EvalRunPlanDocument {
        schema: "aiperf.eval/1".into(),
        kind: aiperf_eval::runs::run_plan::classification::SCHEDULED_PLAN_KIND.into(),
        config,
        lock_sha256: "1".repeat(64),
        selection_sha256: "2".repeat(64),
        tasks: ["status-canary-task-xq42", "b"]
            .iter()
            .enumerate()
            .map(|(ordinal, name)| PlannedTask {
                name: (*name).into(),
                ordinal: ordinal as u32,
                harbor_sha256: "3".repeat(64),
                source_digest: "4".repeat(64),
                normalized_package_digest: "5".repeat(64),
            })
            .collect(),
        agent_definition_digest: "6".repeat(64),
        aiperf: "fixture".into(),
        image_ledger_sha256: None,
        verifier_version: None,
        comparability_key: "7".repeat(64),
        token_source: None,
        timing_comparability_key: None,
        environment: None,
        report_hash_key: "8".repeat(64),
        eligibility_task_timing: None,
        eligibility_program_timing: None,
    };
    let plan_path = dir.join("plan.json");
    fs::write(&plan_path, serde_json::to_vec(&plan).unwrap()).unwrap();
    let journal_path = dir.join("journal.jsonl");
    let mut journal = EvalJournal::create(
        &journal_path,
        std::rc::Rc::new(aiperf_core::clock::SimClock::new()),
        EvalJournalEvent::Opened {
            schema: JOURNAL_SCHEMA.into(),
            generation: 0,
            plan_digest: plan.digest().unwrap(),
            comparability_key: plan.comparability_key.clone(),
            aiperf: "fixture".into(),
        },
    )
    .unwrap();
    journal
        .append(EvalJournalEvent::TrialStarted {
            key: TrialKey {
                repetition: RepetitionKey {
                    endpoint_profile_id: "p".into(),
                    task_id: "status-canary-task-xq42".into(),
                    repetition_index: 0,
                },
                trial_index: 0,
            },
            verify_only: false,
        })
        .unwrap();
    drop(journal);
    (
        dir.clone(),
        fs::read(&plan_path).unwrap(),
        fs::read(&journal_path).unwrap(),
    )
}

/// Live journal, text and JSON: exit 0, the documented projection bytes, no
/// canary, and the directory byte-identical afterwards.
#[tokio::test]
async fn status_reads_a_live_journal_without_modifying_it() {
    let harness = AIPerfHarness::new().await;
    let temp = tempfile::tempdir().unwrap();
    let (dir, plan_before, journal_before) = write_live_suite_dir(temp.path());

    let json = harness.run_no_server(&format!("eval status '{}' --format json", dir.display()));
    assert!(
        json.success(),
        "eval status --format json failed: {}",
        json.stderr
    );
    let printed: serde_json::Value = serde_json::from_str(json.stdout.trim()).unwrap();
    assert_eq!(printed["schema_version"], "aiperf.eval.status/1");
    assert_eq!(printed["generation"], 0);
    assert_eq!(printed["progress"]["counts"]["repetitions"], 2);
    assert_eq!(printed["progress"]["pending_repetitions"], 1);
    assert_eq!(printed["progress"]["active_trials"], 1);
    assert_eq!(printed["progress"]["finished_repetitions"], 0);
    assert_eq!(printed["progress"]["retry_trials"], 0);
    assert_eq!(printed["progress"]["complete"], serde_json::Value::Null);
    for canary in CANARIES {
        assert!(
            !json.stdout.contains(canary),
            "status json leaks {canary:?}: {}",
            json.stdout
        );
    }

    let text = harness.run_no_server(&format!("eval status '{}'", dir.display()));
    assert!(text.success(), "eval status text failed: {}", text.stderr);
    assert!(
        text.stdout.contains("generation 0 · journal through seq 1"),
        "text headline: {}",
        text.stdout
    );
    assert!(
        text.stdout.contains(
            "2 planned repetitions · 1 pending repetitions · 1 active trials (journaled; may be interrupted) · 0 finished repetitions"
        ),
        "text populations: {}",
        text.stdout
    );
    assert!(text.stdout.contains("0 retry trials"));
    assert!(
        text.stdout.contains(
            "open journal (liveness is not established; resume reruns interrupted trials)"
        ),
        "text open-journal line: {}",
        text.stdout
    );
    for canary in CANARIES {
        assert!(
            !text.stdout.contains(canary),
            "status text leaks {canary:?}: {}",
            text.stdout
        );
    }

    assert_eq!(fs::read(dir.join("plan.json")).unwrap(), plan_before);
    assert_eq!(fs::read(dir.join("journal.jsonl")).unwrap(), journal_before);
    assert_eq!(fs::read_dir(&dir).unwrap().count(), 2);
}

/// Every refusal names the run directory it could not read and exits non-zero.
///
/// The diagnostic is directory-qualified and reports the reader's own reason;
/// a journal's parse detail stays unquoted, while a plan fault carries the
/// cause this release can name safely.
#[tokio::test]
async fn status_refuses_an_invalid_or_non_suite_directory() {
    let harness = AIPerfHarness::new().await;
    let temp = tempfile::tempdir().unwrap();

    for (name, path) in [
        ("missing", temp.path().join("does-not-exist")),
        ("empty", {
            let dir = temp.path().join("empty");
            fs::create_dir_all(&dir).unwrap();
            dir
        }),
        ("non-suite", {
            let (dir, bytes, _) = write_live_suite_dir(temp.path());
            let mut plan: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
            plan["kind"] = serde_json::json!("single_trial");
            fs::write(dir.join("plan.json"), serde_json::to_vec(&plan).unwrap()).unwrap();
            dir
        }),
    ] {
        let result = harness.run_no_server(&format!("eval status '{}'", path.display()));
        assert_eq!(
            result.exit_code, 1,
            "{name}: exit code {} (stderr: {})",
            result.exit_code, result.stderr
        );
        // A directory with no readable plan is an I/O refusal whose text
        // already carries the `<run-dir>/plan.json` path, so the run directory
        // is named once — never `<dir>: <dir>/plan.json` (the rule `eval
        // resume` and `eval regrade` pin too).
        let doubled = format!("{}: {}", path.display(), path.join("plan.json").display());
        assert!(
            result.stderr.contains("cannot read eval run status"),
            "{name}: the refusal names the operation it failed: {}",
            result.stderr
        );
        assert!(
            result.stderr.contains(&path.display().to_string()),
            "{name}: diagnostic must name the run directory: {}",
            result.stderr
        );
        let reason = if name == "non-suite" {
            "plan.json carries schema \"aiperf.eval/1\" with kind \"single_trial\"; this build reads"
        } else {
            "plan.json"
        };
        assert!(result.stderr.contains(reason), "{name}: {}", result.stderr);
        assert!(
            !result.stderr.contains("invalid eval run status journal"),
            "{name}: {}",
            result.stderr
        );
        assert_eq!(
            result.stderr.matches(&path.display().to_string()).count(),
            1,
            "directory is named only by the CLI wrapper: {}",
            result.stderr
        );
        assert!(
            !result.stderr.contains(&doubled),
            "{name}: the run directory is named once: {}",
            result.stderr
        );
        for canary in CANARIES {
            assert!(!result.stderr.contains(canary), "{}", result.stderr);
        }
    }
}

/// The refusal reports the plan fault the reader actually found.
///
/// A corrupt routed plan, a single-trial plan and a plan naming a schema this
/// build does not read each report their own cause, not one shared "missing,
/// unreadable, or not a scheduled eval run plan" sentence, so the operator is not sent to the wrong artifact.
#[tokio::test]
async fn status_names_the_plan_fault_it_found() {
    let harness = AIPerfHarness::new().await;
    let temp = tempfile::tempdir().unwrap();

    let foreign = temp.path().join("foreign-schema");
    fs::create_dir_all(&foreign).unwrap();
    fs::write(
        foreign.join("plan.json"),
        br#"{"schema":"aiperf.eval/99","kind":"scheduled"}"#,
    )
    .unwrap();

    // Routed, but the body is truncated: the write was interrupted or the copy
    // is partial, and the decode — not the routing header — is what failed.
    let corrupt = temp.path().join("corrupt-plan");
    fs::create_dir_all(&corrupt).unwrap();
    fs::write(
        corrupt.join("plan.json"),
        br#"{"schema":"aiperf.eval/1","kind":"scheduled""#,
    )
    .unwrap();

    // A plan that reads fine and is simply not a suite plan.
    let single_trial = temp.path().join("single-trial");
    fs::create_dir_all(&single_trial).unwrap();
    fs::write(
        single_trial.join("plan.json"),
        br#"{"schema":"aiperf.eval/1"}"#,
    )
    .unwrap();

    for (dir, reason) in [
        (
            &foreign,
            "plan.json carries schema \"aiperf.eval/99\" with kind \"scheduled\"; this build reads",
        ),
        (
            &corrupt,
            "plan.json does not parse as JSON (an incomplete or truncated document",
        ),
        (
            &single_trial,
            "plan.json is not an aiperf.eval/1 or /2 scheduled eval run plan",
        ),
    ] {
        let result = harness.run_no_server(&format!("eval status '{}'", dir.display()));
        assert_eq!(
            result.exit_code,
            1,
            "{}: exit code {} (stderr: {})",
            dir.display(),
            result.exit_code,
            result.stderr
        );
        let expected = format!("cannot read eval run status {}: {reason}", dir.display());
        assert!(
            result.stderr.contains(&expected),
            "{}: expected {expected:?} in {}",
            dir.display(),
            result.stderr
        );
        assert!(
            !result.stderr.contains("missing, unreadable"),
            "{}: the disjunction is gone: {}",
            dir.display(),
            result.stderr
        );
        assert!(
            result.stdout.is_empty(),
            "{}: a refusal writes no status document: {}",
            dir.display(),
            result.stdout
        );
    }
}

#[tokio::test]
async fn status_attributes_trial_order_failure_to_plan_without_leaking_task_ids() {
    let harness = AIPerfHarness::new().await;
    let temp = tempfile::tempdir().unwrap();
    let (dir, bytes, journal_before) = write_live_suite_dir(temp.path());
    let mut plan: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    plan["tasks"][1]["ordinal"] = serde_json::json!(0);
    let plan_before = serde_json::to_vec(&plan).unwrap();
    fs::write(dir.join("plan.json"), &plan_before).unwrap();
    let result = harness.run_no_server(&format!("eval status '{}'", dir.display()));
    assert_eq!(result.exit_code, 1, "{}", result.stderr);
    assert!(
        result
            .stderr
            .contains("plan.json: cannot derive the trial schedule"),
        "{}",
        result.stderr
    );
    assert!(!result.stderr.contains("journal"), "{}", result.stderr);
    for canary in CANARIES {
        assert!(!result.stderr.contains(canary), "{}", result.stderr);
    }
    assert_eq!(fs::read(dir.join("plan.json")).unwrap(), plan_before);
    assert_eq!(fs::read(dir.join("journal.jsonl")).unwrap(), journal_before);
}

/// Help and usage exit codes at the binary: `--help` exits 0, a missing
/// directory operand and a bogus `--format` are usage errors (exit 2).
#[tokio::test]
async fn status_help_and_usage_exit_codes() {
    let harness = AIPerfHarness::new().await;

    let help = harness.run_no_server("eval status --help");
    assert_eq!(help.exit_code, 0, "--help: {}", help.stdout);
    assert!(
        help.stdout.contains("Usage: aiperf eval status"),
        "help text: {}",
        help.stdout
    );

    let missing = harness.run_no_server("eval status");
    assert_eq!(
        missing.exit_code, 2,
        "missing dir: exit {} (stderr: {})",
        missing.exit_code, missing.stderr
    );

    let bogus = harness.run_no_server("eval status /tmp --format html");
    assert_eq!(
        bogus.exit_code, 2,
        "bogus format: exit {} (stderr: {})",
        bogus.exit_code, bogus.stderr
    );
}
