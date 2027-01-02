// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval upload <DIR>` — the batch idempotent Harbor Hub upload
//! sweep for one Harbor job directory. Per-trial progress
//! goes to stderr; the terminal `aiperf.eval.upload/1` document goes to stdout.
//! Exit codes: 0 complete,
//! 1 any trial failed / auth / transport / changed-content refusal, 2 usage.

use std::path::PathBuf;

use aiperf_eval::runs::export::upload::{
    self, ChangedContent, EvalUploadError, UploadOptions, UploadOutcome, Visibility,
};
use aiperf_eval::source::hub::HubClient;
use aiperf_eval::source::hub::authentication::AuthError;
use aiperf_eval::source::hub::config::HubConfig;
use aiperf_eval::source::hub::upload::UploadError;
use clap::Parser;

/// Upload one Harbor job directory to the Harbor Hub.
#[derive(Debug, Parser)]
#[command(
    name = "upload",
    about = "Upload one Harbor job directory to the Harbor Hub (the idempotent sweep: \
             reserves trial rows, streams archives, publishes paths last, resumes any \
             interruption). Progress prints to stderr; the result document prints to stdout.",
    disable_help_subcommand = true
)]
struct EvalUploadFlags {
    /// One Harbor job directory (an `eval export --format harbor` job dir).
    dir: PathBuf,
    /// Make the job public (updates an existing row's visibility).
    #[arg(long, conflicts_with = "private")]
    public: bool,
    /// Make the job private (the default for new rows).
    #[arg(long)]
    private: bool,
    /// Own the job with this organization (name or display name).
    #[arg(long)]
    org: Option<String>,
    /// Per-trial upload concurrency.
    #[arg(short = 'c', long, default_value_t = 10)]
    concurrency: usize,
    /// Re-download every remotely-finalized archive and compare member-wise
    /// (costs the job's full byte-volume per re-upload).
    #[arg(long)]
    verify_archives: bool,
}

/// The `eval upload` clap command for shell-completion generation.
pub(super) fn cli_command() -> clap::Command {
    <EvalUploadFlags as clap::CommandFactory>::command()
}

/// The stdout document's coverage label (always metadata-level, because agent
/// token/cost counters live only in the archived result.json) and the
/// uncovered set it names.
fn coverage() -> (&'static str, Vec<&'static str>) {
    (
        "hub-record",
        vec![
            "agent token/cost counters live only in the archived result.json (no trial_model row without model_info)",
            "archive-only members (agent/, artifacts/, ...) are not evidenced by Hub columns; --verify-archives compares them byte-wise",
        ],
    )
}

/// The document fields shared by the success and refusal documents.
fn document(outcome: Option<&UploadOutcome>, extra: serde_json::Value) -> serde_json::Value {
    let (content_coverage, uncovered) = coverage();
    let mut document = serde_json::json!({
        "schema_version": "aiperf.eval.upload/1",
        "content_coverage": content_coverage,
        "content_uncovered": uncovered,
    });
    if let Some(outcome) = outcome {
        document["job_id"] = outcome.job_id.clone().into();
        document["job_name"] = outcome.job_name.clone().into();
        document["visibility"] = outcome.visibility.clone().into();
        document["owner_org"] = outcome
            .owner_org
            .clone()
            .map_or(serde_json::Value::Null, Into::into);
        document["job_already_existed"] = outcome.already_existed.into();
        document["uploaded"] = outcome.uploaded().into();
        document["skipped"] = outcome.skipped().into();
        document["failed"] = outcome.failed().into();
        document["finalized"] = outcome.finalized.into();
    }
    for (key, value) in extra.as_object().into_iter().flatten() {
        document[key] = value.clone();
    }
    document
}

/// The per-trial stderr lines (the oracle's table): uploaded with size,
/// skipped, and the error class.
fn print_trial_lines(outcome: &UploadOutcome) {
    for trial in &outcome.trials {
        let line = match &trial.status {
            upload::HarborTrialUploadStatus::Uploaded { bytes } => {
                format!("uploaded  {} ({bytes} B)", trial.trial_name)
            }
            upload::HarborTrialUploadStatus::Skipped => format!("skipped   {}", trial.trial_name),
            upload::HarborTrialUploadStatus::Failed { message, .. } => {
                format!("error     {} ({message})", trial.trial_name)
            }
        };
        let _ = aiperf_core::terminal::output::emit_err(&format!("{line}\n"));
    }
}

/// The ChangedContent kind as a stable document label.
fn refusal_label(kind: &ChangedContent) -> &'static str {
    match kind {
        ChangedContent::JobRecord => "job_record",
        ChangedContent::TrialRecords(_) => "trial_records",
        ChangedContent::RemoteOnlyTrials(_) => "remote_only_trials",
        ChangedContent::MissingRemoteOnFinalizedJob(_) => "missing_remote_on_finalized_job",
        ChangedContent::LockUnavailable(_) => "lock_unavailable",
        ChangedContent::ArchiveDivergence(_) => "archive_divergence",
    }
}

/// The trials a ChangedContent kind names, when it names any.
fn refusal_trials(kind: &ChangedContent) -> Vec<String> {
    match kind {
        ChangedContent::TrialRecords(names)
        | ChangedContent::RemoteOnlyTrials(names)
        | ChangedContent::MissingRemoteOnFinalizedJob(names)
        | ChangedContent::LockUnavailable(names)
        | ChangedContent::ArchiveDivergence(names) => names.clone(),
        ChangedContent::JobRecord => Vec::new(),
    }
}

/// Dispatch the `eval upload` subcommand.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let flags = match EvalUploadFlags::try_parse_from(crate::common::clap_output::invocation_argv(
        "aiperf eval upload",
        args,
    )) {
        Ok(flags) => flags,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    let visibility = if flags.public {
        Some(Visibility::Public)
    } else if flags.private {
        Some(Visibility::Private)
    } else {
        None
    };
    let options = UploadOptions {
        visibility,
        org: flags.org.clone(),
        concurrency: flags.concurrency,
        verify_archives: flags.verify_archives,
        finished_at_fallback: chrono::Utc::now()
            .to_rfc3339_opts(chrono::SecondsFormat::Micros, false),
    };
    let website_url = HubConfig::from_env()
        .map(|config| config.website_url)
        .unwrap_or_else(|_| {
            aiperf_eval::source::hub::config::DEFAULT_REGISTRY_WEBSITE_URL.to_owned()
        });
    let client = match HubClient::from_env() {
        Ok(client) => client,
        Err(error) => return Err(anyhow::anyhow!("{error}")),
    };
    match upload::upload_job(&client, &flags.dir, &options) {
        Ok(outcome) => {
            print_trial_lines(&outcome);
            let viewer_url = format!(
                "{}/jobs/{}",
                website_url.trim_end_matches('/'),
                outcome.job_id
            );
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "job {} — {} uploaded, {} skipped, {} failed\n{viewer_url}\n",
                outcome.job_id,
                outcome.uploaded(),
                outcome.skipped(),
                outcome.failed(),
            ));
            let document = document(
                Some(&outcome),
                serde_json::json!({"viewer_url": viewer_url}),
            );
            aiperf_core::terminal::output::emit(&format!(
                "{}\n",
                serde_json::to_string(&document)?
            ))?;
            Ok((outcome.failed() > 0) as i32)
        }
        Err(EvalUploadError::ChangedContent(kind)) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf: eval upload refused: {kind}\n"
            ));
            let document = document(
                None,
                serde_json::json!({
                    "refusal": {
                        "kind": refusal_label(&kind),
                        "trials": refusal_trials(&kind),
                    },
                    "job_id": serde_json::Value::Null,
                }),
            );
            aiperf_core::terminal::output::emit(&format!(
                "{}\n",
                serde_json::to_string(&document)?
            ))?;
            Ok(1)
        }
        Err(EvalUploadError::Hub(UploadError::Auth(
            auth @ (AuthError::NotAuthenticated | AuthError::Rejected(_)),
        ))) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "aiperf: eval upload: {auth} — log in with `harbor auth login` \
                 or set HARBOR_API_KEY\n"
            ));
            Ok(1)
        }
        Err(error @ EvalUploadError::Tree(_)) => {
            let _ =
                aiperf_core::terminal::output::emit_err(&format!("aiperf: eval upload: {error}\n"));
            Ok(1)
        }
        Err(error) => Err(anyhow::anyhow!("{error}")),
    }
}
