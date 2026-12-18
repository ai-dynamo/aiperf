// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Eval run completion presentation on stderr; the run's stdout JSON and exit
//! codes remain owned by `run`. The display is a native rich console document
//! (banner, per-profile result tables, task breakdowns, caveats, artifact
//! paths) rendered with the live terminal's width and color system — a pipe
//! gets the plain box-drawn tables, a TTY under rich's `NO_COLOR` keeps
//! rich's own semantics (color codes stripped, bold/dim attributes kept) —
//! and saved as the fixed-width `eval_export_console.txt` artifact, the eval
//! sibling of the profile recording: the plain render a piped console sees
//! equals the artifact bytes. Shortcut orchestration may opt into Harbor
//! export. The run completion path calls this after eval run completion; quiet mode still prints
//! the final summary. Harbor export is create-new: reruns must use a fresh
//! destination through the explicit exporter or leave this option disabled;
//! an existing export is never replaced. The console artifact, like the
//! report, is a derived view and is refreshed on every pass that writes the
//! report — including `aiperf eval report`.

mod document;

use std::collections::BTreeMap;
use std::io::Read as _;
use std::path::Path;

use aiperf_eval::model::report::run_report::RunReport;
use aiperf_eval::runs::scheduler::EvalRunOutcome;
use aiperf_results::rich::document::RenderTarget;
use serde_json::Value;

/// The console artifact's filename, mirroring the profile's
/// `profile_export_console.txt`.
const CONSOLE_TXT_FILENAME: &str = "eval_export_console.txt";

/// Writes the shareable report, renders the completion display on stderr,
/// saves its fixed-width plain recording beside the report, and optionally
/// calls the existing public Harbor projection. Presentation failures are
/// warnings, so a broken display never hides a requested Harbor export or
/// changes the exit status. Dataset aggregate failures are returned after
/// presentation and export, retaining the completed trial evidence.
pub(super) fn finish_eval_run(outcome: &EvalRunOutcome, export_harbor: bool) -> anyhow::Result<()> {
    let dataset_metrics = super::dataset_metrics::write(&outcome.run_dir);
    let report = aiperf_eval::runs::reporting::write_report(&outcome.run_dir)?;
    // A metrics problem is a warning, the same as in `eval report`: the
    // display carries honest unknowns and the Harbor export still runs.
    let metrics = read_profile_metrics(&outcome.run_dir, &report.report).unwrap_or_else(|error| {
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "warning: eval run metrics unreadable; timing and usage unknown: {error}\n"
        ));
        BTreeMap::new()
    });
    present(&outcome.run_dir, &report.report, &metrics);
    if export_harbor {
        let exported = aiperf_eval::runs::export::harbor::export_harbor(&outcome.run_dir, None)?;
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "harbor export: {}\n",
            exported.output_path.display()
        ));
    }
    dataset_metrics
}

/// Refresh only the console recording for a freshly written report. Used by
/// `aiperf eval report`, which owns its own stdout output and must not
/// print the display: the artifact, not stderr, is what it owes. Failures
/// warn; the display is presentation and must not fail the command.
pub(super) fn refresh_console_export(
    run_dir: &Path,
    report: &RunReport,
    metrics: &BTreeMap<String, Value>,
) {
    let document = document::run_summary_document(run_dir, report, metrics);
    if let Some(plain) = render_plain(&document) {
        write_console_artifact(run_dir, &plain);
    }
}

/// Read the per-profile suite metrics under `run_dir`, warning once per
/// profile when a usable artifact is missing (timing and usage stay
/// honestly unknown in the display). An unsafe profile name refuses, as
/// the metrics path join is only as trustworthy as the report's profiles.
pub(super) fn read_profile_metrics(
    run_dir: &Path,
    report: &RunReport,
) -> anyhow::Result<BTreeMap<String, Value>> {
    let mut metrics = BTreeMap::new();
    for profile in report.profiles.keys() {
        if profile.contains('/')
            || aiperf_eval::model::wire::trial::identity::RunRelativePath::new(profile).is_err()
        {
            anyhow::bail!("a summary profile is not a safe path segment");
        }
        let path = run_dir.join("metrics").join(format!("{profile}.json"));
        match read_metrics(&path) {
            Ok(Some(value)) => {
                metrics.insert(profile.clone(), value);
            }
            Ok(None) => {}
            Err(error) => {
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "warning: eval run metrics unavailable for profile {profile}; timing and usage unknown: {error}\n"
                ));
            }
        }
    }
    Ok(metrics)
}

/// Build the display, save its fixed-width plain recording (the artifact,
/// and the whole of a piped console's display, from one render), and print
/// stderr for a live terminal. Every failure is a warning.
fn present(run_dir: &Path, report: &RunReport, metrics: &BTreeMap<String, Value>) {
    let document = document::run_summary_document(run_dir, report, metrics);
    let Some(plain) = render_plain(&document) else {
        return;
    };
    write_console_artifact(run_dir, &plain);
    let summary = match stderr_display_target() {
        Some(target) => match document.render(&target) {
            Ok(summary) => summary,
            Err(error) => {
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "warning: eval run display unavailable; scored outcome and exit status retained: {error}\n"
                ));
                return;
            }
        },
        // A pipe replays the recording exactly.
        None => plain,
    };
    let _ = aiperf_core::terminal::output::emit_err(&summary);
}

/// The display's fixed-width plain render — the bytes the artifact and a
/// piped console share. `None` (with a warning) when the document does not
/// render.
fn render_plain(document: &aiperf_results::rich::document::Document) -> Option<String> {
    let export_width = aiperf_core::config::model::export::console_export_width() as usize;
    document
        .render(&RenderTarget {
            width: export_width,
            color_system: None,
            no_color: false,
            is_terminal: false,
        })
        .map_err(|error| {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "warning: eval run display unavailable; scored outcome and exit status retained: {error}\n"
            ));
        })
        .ok()
}

/// Write the console artifact with the report writer's own durability:
/// create-new no-follow temporary, fsync, atomic rename.
fn write_console_artifact(run_dir: &Path, plain: &str) {
    if let Err(error) = aiperf_eval::runs::reporting::write_atomic_replace(
        run_dir,
        CONSOLE_TXT_FILENAME,
        plain.as_bytes(),
    ) {
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "warning: eval run console export unavailable; scored outcome and exit status retained: {error}\n"
        ));
    }
}

/// The stderr rendering target for a live terminal: Rich's own environment
/// rules probed once against stderr (the display's stream), at the
/// terminal's responsive width. `None` when stderr is a pipe — the
/// recording already holds what it should print.
fn stderr_display_target() -> Option<RenderTarget> {
    let env = crate::summary::detect_stderr_environment();
    if !env.is_terminal() {
        return None;
    }
    Some(RenderTarget {
        width: crate::summary::terminal_width(&env),
        color_system: env.color_system(),
        no_color: env.no_color(),
        is_terminal: env.is_terminal(),
    })
}

fn read_metrics(path: &Path) -> anyhow::Result<Option<Value>> {
    let parent = path
        .parent()
        .ok_or_else(|| anyhow::anyhow!("metrics has no parent"))?;
    match std::fs::symlink_metadata(parent) {
        Ok(metadata) => anyhow::ensure!(
            metadata.is_dir() && !metadata.file_type().is_symlink(),
            "metrics parent is not a real directory"
        ),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    }
    let mut options = std::fs::OpenOptions::new();
    options.read(true);
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(libc::O_NOFOLLOW | libc::O_CLOEXEC | libc::O_NONBLOCK);
    }
    let file = match options.open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(error.into()),
    };
    anyhow::ensure!(
        file.metadata()?.is_file(),
        "metrics artifact is not a regular file"
    );
    const LIMIT: u64 = 16 << 20;
    let mut bytes = Vec::new();
    file.take(LIMIT + 1).read_to_end(&mut bytes)?;
    anyhow::ensure!(
        bytes.len() as u64 <= LIMIT,
        "metrics artifact exceeds its bound"
    );
    Ok(Some(serde_json::from_slice(&bytes)?))
}

fn number(value: Option<f64>) -> String {
    value
        .filter(|value| value.is_finite())
        .map_or_else(|| "unknown".to_owned(), |value| format!("{value:.3}"))
}

fn metric(value: &Value, tag: &str, stat: &str) -> String {
    let number = number(value[tag][stat].as_f64());
    if number == "unknown" {
        return number;
    }
    match value[tag]["unit"].as_str() {
        Some(unit @ ("ms" | "s" | "tokens")) => format!("{number}{unit}"),
        _ => "unknown".to_owned(),
    }
}

/// The `eval run --upload` pre-run auth/ownership preflight (the oracle's
/// Harbor Hub preflight): a definitive login or ownership
/// failure stops the run before any trial — never a silent downgrade to a
/// batch upload that would hit the same wall at the end. Any other Hub
/// failure degrades to the end-of-run batch upload with the oracle's own
/// warning, since the end sweep runs regardless.
pub(super) fn upload_preflight(
    request: &crate::eval::harbor_style::UploadRequest,
) -> anyhow::Result<()> {
    use aiperf_eval::source::hub::authentication::AuthError;
    use aiperf_eval::source::hub::upload::UploadError;

    let client = aiperf_eval::source::hub::HubClient::from_env()?;
    match client.user_id() {
        Ok(_) => {}
        Err(error @ (AuthError::NotAuthenticated | AuthError::Rejected(_))) => {
            return Err(anyhow::anyhow!(
                "{error} — log in with `harbor auth login` or set HARBOR_API_KEY"
            ));
        }
        Err(error) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "warning: could not reach Harbor Hub at start: {error}. Will batch-upload at end.\n"
            ));
            return Ok(());
        }
    }
    match client.resolve_owner_org(request.org.as_deref()) {
        Ok(_) => Ok(()),
        Err(UploadError::OwnerOrg(message)) => Err(anyhow::anyhow!("{message}")),
        Err(UploadError::Auth(error)) => Err(anyhow::anyhow!(
            "{error} — log in with `harbor auth login` or set HARBOR_API_KEY"
        )),
        Err(error) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "warning: could not reach Harbor Hub at start: {error}. Will batch-upload at end.\n"
            ));
            Ok(())
        }
    }
}

/// The end-of-run batch upload (the oracle's own documented fallback):
/// one idempotent sweep per exported profile,
/// with per-trial lines and the viewer/owner summary on stderr. A failure
/// warns with the `eval upload` retry hint and never changes the suite's
/// exit code, mirroring the oracle's `on_job_end`.
pub(super) fn run_uploads(run_dir: &Path, request: &crate::eval::harbor_style::UploadRequest) {
    use aiperf_eval::runs::export::upload::{
        EvalUploadError, HarborTrialUploadStatus, UploadOptions,
    };
    use aiperf_eval::source::hub::upload::UploadError;

    let website_url = aiperf_eval::source::hub::config::HubConfig::from_env()
        .map(|config| config.website_url)
        .unwrap_or_else(|_| {
            aiperf_eval::source::hub::config::DEFAULT_REGISTRY_WEBSITE_URL.to_owned()
        });
    let client = match aiperf_eval::source::hub::HubClient::from_env() {
        Ok(client) => client,
        Err(error) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "warning: job completed but upload failed: {error}\n"
            ));
            return;
        }
    };
    let exports = run_dir.join("exports").join("harbor");
    let mut dirs: Vec<std::path::PathBuf> = match std::fs::read_dir(&exports) {
        Ok(entries) => entries
            .filter_map(|entry| match entry {
                Ok(entry) => Some(entry),
                Err(error) => {
                    let _ = aiperf_core::terminal::output::emit_err(&format!(
                        "warning: failed to read a Harbor projection entry beneath {}: {error}\n",
                        exports.display()
                    ));
                    None
                }
            })
            .map(|entry| entry.path())
            .filter(|path| path.is_dir() && path.join("result.json").exists())
            .collect(),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Vec::new(),
        Err(error) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "warning: failed to list Harbor projections beneath {}: {error}\n",
                exports.display()
            ));
            Vec::new()
        }
    };
    if dirs.is_empty() {
        let _ = aiperf_core::terminal::output::emit_err(&format!(
            "warning: --upload found no Harbor projection beneath {}\n",
            exports.display()
        ));
        return;
    }
    dirs.sort_unstable();
    for dir in dirs {
        let options = UploadOptions {
            visibility: request.visibility,
            org: request.org.clone(),
            concurrency: 10,
            verify_archives: false,
            finished_at_fallback: chrono::Utc::now()
                .to_rfc3339_opts(chrono::SecondsFormat::Micros, false),
        };
        match aiperf_eval::runs::export::upload::upload_job(&client, &dir, &options) {
            Ok(outcome) => {
                for trial in &outcome.trials {
                    let line = match &trial.status {
                        HarborTrialUploadStatus::Uploaded { bytes } => {
                            format!("uploaded  {} ({bytes} B)", trial.trial_name)
                        }
                        HarborTrialUploadStatus::Skipped => {
                            format!("skipped   {}", trial.trial_name)
                        }
                        HarborTrialUploadStatus::Failed { message, .. } => {
                            format!("error     {} ({message})", trial.trial_name)
                        }
                    };
                    let _ = aiperf_core::terminal::output::emit_err(&format!("{line}\n"));
                }
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "Uploaded to Harbor Hub: {}/jobs/{} (visibility: {})\n",
                    website_url.trim_end_matches('/'),
                    outcome.job_id,
                    outcome.visibility
                ));
                if let Some(owner) = &outcome.owner_org {
                    let _ = aiperf_core::terminal::output::emit_err(&format!("Owner: {owner}\n"));
                }
                if outcome.failed() > 0 {
                    let _ = aiperf_core::terminal::output::emit_err(&format!(
                        "warning: {} trial(s) failed to upload. Retry with `aiperf eval upload {}`\n",
                        outcome.failed(),
                        dir.display()
                    ));
                }
            }
            Err(EvalUploadError::Hub(UploadError::OwnerOrg(message))) => {
                let _ = aiperf_core::terminal::output::emit_err(&format!("error: {message}\n"));
            }
            Err(error) => {
                let _ = aiperf_core::terminal::output::emit_err(&format!(
                    "warning: job completed but upload failed: {error}\n\
                     Retry with `aiperf eval upload {}`\n",
                    dir.display()
                ));
            }
        }
    }
}
