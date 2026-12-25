// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read-only `aiperf eval status DIR`; never constructs report denominators.

use aiperf_eval::runs::scheduler::EvalRunError;
use aiperf_eval::runs::scheduler::progress::{EvalRunStatus, read_status};
use clap::{Parser, ValueEnum};
use std::path::{Path, PathBuf};

#[derive(Clone, Copy, Debug, ValueEnum)]
enum Format {
    Text,
    Json,
}

#[derive(Debug, Parser)]
#[command(
    name = "status",
    about = "Read a live or interrupted eval run journal without modifying it",
    after_help = "Example: aiperf eval status jobs/my-run --format json",
    disable_help_subcommand = true
)]
struct Flags {
    /// Eval run directory, not a single-trial run directory.
    dir: PathBuf,
    /// Status rendering; neither format exposes task, endpoint or model values.
    #[arg(long, value_enum, default_value = "text")]
    format: Format,
}

/// The `eval status` clap command for shell-completion generation.
pub(super) fn cli_command() -> clap::Command {
    <Flags as clap::CommandFactory>::command()
}

pub fn run(args: &[String]) -> anyhow::Result<i32> {
    run_with_sink(args, aiperf_core::terminal::output::emit)
}

fn run_with_sink(
    args: &[String],
    sink: impl FnOnce(&str) -> std::io::Result<()>,
) -> anyhow::Result<i32> {
    let flags = match Flags::try_parse_from(crate::common::clap_output::invocation_argv(
        "aiperf eval status",
        args,
    )) {
        Ok(flags) => flags,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    // Name the run directory and keep the reader's own reason. `read_status`
    // echoes every plan fault whose own text is safe — the classifier's
    // schema/kind finding, the fixed artifact-shape sentences, and the
    // `plan.json` I/O error — and collapses only the plan's
    // `config.validate()` detail, which is the one arm that can name a task,
    // endpoint or model. Journal discovery and I/O faults retain their bounded
    // reasons. The operator supplies the directory, so the whole diagnostic is
    // escaped before it reaches stderr.
    let status =
        read_status(&flags.dir).map_err(|error| name_status_refusal(&flags.dir, &error))?;
    let rendered = match flags.format {
        Format::Json => format!("{}\n", serde_json::to_string(&status)?),
        Format::Text => format!("{}\n", render_text(&status)),
    };
    sink(&rendered)?;
    Ok(0)
}

/// The `eval status` refusal, with the run directory named exactly once.
///
/// The plan reader's I/O refusal already formats the `<run-dir>/plan.json`
/// path it failed on, so prefixing the directory again would print it twice —
/// `eval resume` and `eval regrade` apply the same rule. The plan-shape arms
/// are path-free, so the directory is named here.
fn name_status_refusal(run_dir: &Path, error: &EvalRunError) -> anyhow::Error {
    let message = match error {
        // `read_status` makes this reason relative to the run directory. Other
        // I/O readers retain their full plan path, which needs no second prefix.
        EvalRunError::Io(reason) if reason.starts_with("plan.json") => {
            format!("cannot read eval run status {}: {error}", run_dir.display())
        }
        EvalRunError::Io(_) => format!("cannot read eval run status: {error}"),
        _ => format!("cannot read eval run status {}: {error}", run_dir.display()),
    };
    anyhow::anyhow!(aiperf_core::fsio::text::terminal_safe(&message))
}

fn render_text(status: &EvalRunStatus) -> String {
    let p = &status.progress;
    let c = p.counts;
    format!(
        "generation {} · journal through seq {}{}\n{} planned repetitions · {} pending repetitions · {} active trials (journaled; may be interrupted) · {} finished repetitions\n{} scored · {} passed · {} excluded · {} unscored · {} infra · {} harness · {} not run · {} retry trials\n{}",
        status.generation,
        status.last_seq,
        if status.ignored_partial_tail {
            " (partial tail ignored; no repair)"
        } else {
            ""
        },
        c.repetitions,
        p.pending_repetitions,
        p.active_trials,
        p.finished_repetitions,
        c.scored,
        c.passed,
        c.excluded,
        c.unscored,
        c.infrastructure_failed,
        c.harness_fault,
        c.not_run,
        p.retry_trials,
        match p.complete {
            None => "open journal (liveness is not established; resume reruns interrupted trials)",
            Some(true) => "closed: complete",
            Some(false) => "closed: incomplete",
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_eval::runs::scheduler::EvalRunCounts;
    use aiperf_eval::runs::scheduler::progress::ProgressSnapshot;

    #[test]
    fn live_status_text_and_json_golden() {
        let status = EvalRunStatus {
            schema_version: "aiperf.eval.status/1",
            generation: 0,
            last_seq: 1,
            ignored_partial_tail: true,
            progress: ProgressSnapshot {
                counts: EvalRunCounts {
                    repetitions: 3,
                    ..EvalRunCounts::default()
                },
                pending_repetitions: 2,
                active_trials: 1,
                ..ProgressSnapshot::default()
            },
        };
        assert_eq!(
            render_text(&status),
            "generation 0 · journal through seq 1 (partial tail ignored; no repair)\n3 planned repetitions · 2 pending repetitions · 1 active trials (journaled; may be interrupted) · 0 finished repetitions\n0 scored · 0 passed · 0 excluded · 0 unscored · 0 infra · 0 harness · 0 not run · 0 retry trials\nopen journal (liveness is not established; resume reruns interrupted trials)"
        );
        assert_eq!(
            serde_json::to_value(&status).unwrap(),
            serde_json::json!({
                "schema_version": "aiperf.eval.status/1", "generation": 0, "last_seq": 1, "ignored_partial_tail": true,
                "progress": { "counts": { "repetitions": 3, "scored": 0, "passed": 0, "excluded": 0, "unscored": 0, "infrastructure_failed": 0, "harness_fault": 0, "not_run": 0 },
                    "pending_repetitions": 2, "active_trials": 1, "finished_repetitions": 0, "retry_trials": 0, "complete": null }
            })
        );
    }

    /// A minimal valid scheduled plan for a two-task, one-profile suite.
    fn scheduled_plan() -> aiperf_eval::runs::scheduler::plan::EvalRunPlanDocument {
        use aiperf_eval::runs::scheduler::plan::{EvalRunPlanDocument, PlannedTask};
        let config = serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": { "kind": "harbor", "lock": "/unused/lock.json", "max_source_bytes": 1048576, "max_source_entries": 100, "tasks": ["a", "b"] },
            "endpoint_profiles": { "p": { "urls": ["http://127.0.0.1:9/v1"], "model": "secret_canary", "streaming": true } },
            "agent": { "kind": "native", "preset": "aiperf-shell-v1", "limits": { "model_calls": 8, "wall_time_seconds": 600.0 }, "sampling": { "temperature": 0.0, "max_output_tokens": 64 } },
            "sandbox": { "verifier_egress": "none" }, "run": {}
        })).unwrap();
        EvalRunPlanDocument {
            schema: "aiperf.eval/1".into(),
            kind: aiperf_eval::runs::run_plan::classification::SCHEDULED_PLAN_KIND.into(),
            config,
            lock_sha256: "1".repeat(64),
            selection_sha256: "2".repeat(64),
            tasks: ["a", "b"]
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
        }
    }

    /// A journal history with a missing generation must say which generation
    /// is missing. The single "invalid, unavailable or non-eval-run journal"
    /// sentence told the operator nothing about a run whose `journal.2.jsonl`
    /// exists but `journal.1.jsonl` does not.
    #[test]
    fn status_names_the_missing_journal_generation() {
        let dir = tempfile::tempdir().unwrap();
        let plan = scheduled_plan();
        std::fs::write(
            dir.path().join("plan.json"),
            serde_json::to_vec(&plan).unwrap(),
        )
        .unwrap();
        std::fs::write(dir.path().join("journal.jsonl"), b"{\"seq\":0}\n").unwrap();
        std::fs::write(dir.path().join("journal.2.jsonl"), b"{\"seq\":0}\n").unwrap();
        let args = ["status".into(), dir.path().display().to_string()];
        let error = super::run_with_sink(&args[1..], |_| Ok(()))
            .expect_err("a generation gap is not a readable status");
        let message = error.to_string();
        assert!(
            message.contains("missing generation 1"),
            "diagnostic must name the missing generation: {message}"
        );
        assert!(
            message.contains(&dir.path().display().to_string()),
            "diagnostic must name the run directory: {message}"
        );
    }

    /// The run directory is operator-supplied text, so a control sequence in
    /// it must render as its escape-debug form rather than reaching the
    /// terminal raw. The path never has to exist: the diagnostic is built from
    /// the argument, and a missing directory is one of the faults it reports.
    #[test]
    fn status_diagnostic_escapes_terminal_controls_in_the_run_directory() {
        let hostile = std::path::PathBuf::from("hostile-\u{1b}[31m-dir");
        let args = ["status".into(), hostile.display().to_string()];
        let error = super::run_with_sink(&args[1..], |_| Ok(()))
            .expect_err("a missing directory is not a readable status");
        let message = error.to_string();
        assert!(
            message.contains("cannot read eval run status hostile-"),
            "diagnostic must name the run directory: {message}"
        );
        assert!(
            !message.contains('\u{1b}'),
            "raw terminal control reached the diagnostic: {message:?}"
        );
        assert!(
            message.contains("\\u{1b}"),
            "the control must render as its escape-debug form: {message:?}"
        );
    }

    #[test]
    fn status_command_dispatch_reads_a_live_fixture_without_modifying_it() {
        use aiperf_core::clock::SimClock;
        use aiperf_eval::model::wire::journal::{EvalJournalEvent, JOURNAL_SCHEMA};
        use aiperf_eval::model::wire::trial::identity::RepetitionKey;
        use aiperf_eval::model::wire::trial::identity::TrialKey;
        use aiperf_eval::runs::journal::EvalJournal;
        use aiperf_eval::runs::scheduler::plan::{EvalRunPlanDocument, PlannedTask};
        use std::rc::Rc;
        let dir = tempfile::tempdir().unwrap();
        let config = serde_json::from_value(serde_json::json!({
            "schema": "aiperf.eval/1",
            "dataset": { "kind": "harbor", "lock": "/unused/lock.json", "max_source_bytes": 1048576, "max_source_entries": 100, "tasks": ["a", "b"] },
            "endpoint_profiles": { "p": { "urls": ["http://127.0.0.1:9/v1"], "model": "secret_canary", "streaming": true } },
            "agent": { "kind": "native", "preset": "aiperf-shell-v1", "limits": { "model_calls": 8, "wall_time_seconds": 600.0 }, "sampling": { "temperature": 0.0, "max_output_tokens": 64 } },
            "sandbox": { "verifier_egress": "none" }, "run": {}
        })).unwrap();
        let plan = EvalRunPlanDocument {
            schema: "aiperf.eval/1".into(),
            kind: aiperf_eval::runs::run_plan::classification::SCHEDULED_PLAN_KIND.into(),
            config,
            lock_sha256: "1".repeat(64),
            selection_sha256: "2".repeat(64),
            tasks: ["a", "b"]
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
        let plan_path = dir.path().join("plan.json");
        std::fs::write(&plan_path, serde_json::to_vec(&plan).unwrap()).unwrap();
        let journal_path = dir.path().join("journal.jsonl");
        let mut journal = EvalJournal::create(
            &journal_path,
            Rc::new(SimClock::new()),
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
                        task_id: "a".into(),
                        repetition_index: 0,
                    },
                    trial_index: 0,
                },
                verify_only: false,
            })
            .unwrap();
        let before_plan = std::fs::read(&plan_path).unwrap();
        let before_journal = std::fs::read(&journal_path).unwrap();
        let args = [
            "status".into(),
            dir.path().display().to_string(),
            "--format".into(),
            "json".into(),
        ];
        let mut output = Vec::new();
        assert_eq!(
            super::run_with_sink(&args[1..], |text| {
                output.extend_from_slice(text.as_bytes());
                Ok(())
            })
            .unwrap(),
            0
        );
        assert_eq!(output, b"{\"schema_version\":\"aiperf.eval.status/1\",\"generation\":0,\"last_seq\":1,\"ignored_partial_tail\":false,\"progress\":{\"counts\":{\"repetitions\":2,\"scored\":0,\"passed\":0,\"excluded\":0,\"unscored\":0,\"infrastructure_failed\":0,\"harness_fault\":0,\"not_run\":0},\"pending_repetitions\":1,\"active_trials\":1,\"finished_repetitions\":0,\"retry_trials\":0,\"complete\":null}}\n");
        let printed: serde_json::Value = serde_json::from_slice(&output).unwrap();
        assert_eq!(printed["progress"]["pending_repetitions"], 1);
        assert_eq!(printed["progress"]["active_trials"], 1);
        assert_eq!(printed["progress"]["counts"]["infrastructure_failed"], 0);
        assert!(!String::from_utf8(output).unwrap().contains("secret_canary"));
        assert_eq!(std::fs::read(&plan_path).unwrap(), before_plan);
        assert_eq!(std::fs::read(&journal_path).unwrap(), before_journal);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 2);
    }

    #[test]
    fn status_help_and_usage_codes() {
        let error = Flags::try_parse_from(["status", "--help"]).unwrap_err();
        assert_eq!(error.exit_code(), 0);
        assert_eq!(
            Flags::try_parse_from(["status"]).unwrap_err().exit_code(),
            2
        );
        assert_eq!(
            Flags::try_parse_from(["status", "x", "--format", "html"])
                .unwrap_err()
                .exit_code(),
            2
        );
    }
}
