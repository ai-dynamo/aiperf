// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval report <DIR>` — read an eval run directory and write its
//! shareable `report.json` / `report.md`.

use std::path::PathBuf;

use clap::Parser;

/// Write the run report for one eval run directory.
#[derive(Debug, Parser)]
#[command(
    name = "report",
    about = "Read an eval run directory and write its shareable report.json and report.md",
    after_help = "Example: aiperf eval report jobs/my-run",
    disable_help_subcommand = true
)]
struct EvalReportFlags {
    /// The eval run directory written by `aiperf eval run`.
    dir: PathBuf,
}

/// The `eval report` clap command for shell-completion generation.
pub(super) fn cli_command() -> clap::Command {
    <EvalReportFlags as clap::CommandFactory>::command()
}

/// Dispatch the `eval report` subcommand. Exit 0 on success; errors take the
/// ordinary error path (1); clap usage errors exit 2.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let flags = match EvalReportFlags::try_parse_from(crate::common::clap_output::invocation_argv(
        "aiperf eval report",
        args,
    )) {
        Ok(flags) => flags,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    let dataset_metrics = super::dataset_metrics::write(&flags.dir);
    let outcome = aiperf_eval::runs::reporting::write_report(&flags.dir)
        .map_err(|error| anyhow::anyhow!("{error}"))?;
    // The console recording is a derived view of the report; refresh it so
    // it never disagrees with what was just written. A metrics problem is a
    // warning (the display carries honest unknowns), not a report failure.
    let metrics = match super::summary::read_profile_metrics(&flags.dir, &outcome.report) {
        Ok(metrics) => metrics,
        Err(error) => {
            // A broken stderr pipe after a written report is a warning,
            // never a failed command.
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "warning: eval run metrics unreadable; timing and usage unknown: {error}\n"
            ));
            Default::default()
        }
    };
    super::summary::refresh_console_export(&flags.dir, &outcome.report, &metrics);
    let mut out = format!(
        "report: wrote {} and {}\n",
        outcome.json_path.display(),
        outcome.markdown_path.display()
    );
    for (profile, report) in &outcome.report.profiles {
        out.push_str(&format!(
            "profile {profile}: {} passed / {} eligible, {} excluded, {} unscored, {} infrastructure-failed, {} harness-faulted — {}\n",
            report.passed,
            report.eligible,
            report.excluded,
            report.unscored,
            report.infrastructure_failed,
            report.harness_faults,
            report.completion.label(),
        ));
    }
    aiperf_core::terminal::output::emit(&out)?;
    dataset_metrics?;
    Ok(0)
}
