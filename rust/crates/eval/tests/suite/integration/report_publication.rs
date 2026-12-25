// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public immutable publication over the real suite scheduler and accepted journal.

use super::*;
use crate::model::report::generation::PublicMember;
use crate::runs::reporting::generation::{publish_report, read_current};

async fn completed() -> (Fixture, PathBuf) {
    let fixture = Fixture::new(config(&["a"], &["p"], serde_json::json!({})));
    let tasks = fixture.tasks();
    let plan = fixture.plan(&tasks);
    let run = fixture.run_dir("publication");
    let state = FakeContainerState::new(FakeScript::default());
    let services = services(
        &state,
        &sessions(&[("a", GOLD)]),
        EvalRunHooks::default(),
        policy(),
    );
    let outcome = local(run_eval_run(&run, plan, tasks, services))
        .await
        .unwrap();
    assert!(outcome.complete);
    (fixture, run)
}

fn report(run: &Path) -> crate::model::report::run_report::RunReport {
    let published = read_current(run).unwrap();
    let member = &published.manifest.projection.members[&PublicMember::ReportJson];
    serde_json::from_slice(&std::fs::read(run.join("public/blobs").join(&member.sha256)).unwrap())
        .unwrap()
}

#[tokio::test]
async fn immutable_publication_rebuilds_stale_or_missing_results_from_the_same_journal() {
    let (_fixture, run) = completed().await;
    let journal = std::fs::read(run.join("journal.jsonl")).unwrap();
    let first = publish_report(&run).unwrap();
    assert_eq!(report(&run).profiles["p"].passed, 1);
    let mut rows: Vec<Value> = std::fs::read_to_string(run.join("results.jsonl"))
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    rows[0]["reward"] = serde_json::json!(0.0);
    std::fs::write(
        run.join("results.jsonl"),
        format!("{}\n", serde_json::to_string(&rows[0]).unwrap()),
    )
    .unwrap();
    let repaired = publish_report(&run).unwrap();
    assert_eq!(first.pointer, repaired.pointer);
    assert_eq!(report(&run).profiles["p"].passed, 1);
    std::fs::remove_file(run.join("results.jsonl")).unwrap();
    assert_eq!(publish_report(&run).unwrap().pointer, first.pointer);
    assert_eq!(std::fs::read(run.join("journal.jsonl")).unwrap(), journal);
}

#[tokio::test]
async fn published_report_v2_preserves_v1_readback_without_rewriting_blobs() {
    use crate::model::report::run_report::{RunCompletion, RunReport};

    let (_fixture, run) = completed().await;
    publish_report(&run).unwrap();
    let published = read_current(&run).unwrap();
    let member = &published.manifest.projection.members[&PublicMember::ReportJson];
    let path = run.join("public/blobs").join(&member.sha256);
    let bytes = std::fs::read(&path).unwrap();
    let current: RunReport = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(current.schema, "aiperf.eval.report/2");
    assert_eq!(current.profiles["p"].completion, RunCompletion::Complete);

    // Model the accepted `aiperf.eval.report/1` shape, not a second handwritten report.
    let mut report_v1: Value = serde_json::from_slice(&bytes).unwrap();
    report_v1["schema"] = serde_json::json!("aiperf.eval.report/1");
    for profile in report_v1["profiles"].as_object_mut().unwrap().values_mut() {
        profile.as_object_mut().unwrap().remove("completion");
    }
    let decoded: RunReport = serde_json::from_value(report_v1).unwrap();
    assert_eq!(decoded, current);
    assert_eq!(std::fs::read(&path).unwrap(), bytes);
    assert_eq!(read_current(&run).unwrap().pointer, published.pointer);
}

#[tokio::test]
async fn unaccepted_higher_attempt_artifacts_do_not_change_the_public_projection() {
    let (_fixture, run) = completed().await;
    let first = publish_report(&run).unwrap();
    let orphan = run.join("trials/p/a/rep-0/trial-99");
    std::fs::create_dir_all(&orphan).unwrap();
    std::fs::write(orphan.join("trial.json"), b"not accepted metadata").unwrap();
    assert_eq!(publish_report(&run).unwrap().pointer, first.pointer);
}

#[tokio::test]
async fn malformed_complete_journal_line_cannot_advance_public_current() {
    use std::io::Write;
    let (_fixture, run) = completed().await;
    let first = publish_report(&run).unwrap();
    std::fs::OpenOptions::new()
        .append(true)
        .open(run.join("journal.jsonl"))
        .unwrap()
        .write_all(b"{bad complete record}\n")
        .unwrap();
    assert!(publish_report(&run).is_err());
    assert_eq!(read_current(&run).unwrap().pointer, first.pointer);
}

#[tokio::test]
async fn interrupted_prefix_is_projected_without_closing_or_repairing_the_outcome_journal() {
    let (_fixture, run) = completed().await;
    let bytes = std::fs::read_to_string(run.join("journal.jsonl")).unwrap();
    let mut prefix = Vec::new();
    for line in bytes.lines() {
        let record: journal::EvalJournalRecord = serde_json::from_str(line).unwrap();
        prefix.extend_from_slice(line.as_bytes());
        prefix.push(b'\n');
        if matches!(record.event, EvalJournalEvent::TrialStarted { .. }) {
            break;
        }
    }
    prefix.extend_from_slice(b"{torn");
    std::fs::write(run.join("journal.jsonl"), &prefix).unwrap();
    let published = publish_report(&run).unwrap();
    let observed = &published.manifest.projection.journal_prefixes[0].content;
    assert_eq!(observed.bytes, prefix.len() as u64 - 5);
    assert_eq!(report(&run).profiles["p"].passed, 0);
    assert!(!report(&run).profiles["p"].complete);
    assert_eq!(std::fs::read(run.join("journal.jsonl")).unwrap(), prefix);
}
