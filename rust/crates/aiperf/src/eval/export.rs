// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval export <DIR> --format atif|harbor [-o PATH]` — export
//! projections of an eval run directory.
//!
//! The ATIF projection is **Sensitive by default**: without `-o` the file is
//! written to `<DIR>/exports/atif.json` inside the protected run directory
//! and nothing is written to the caller's working directory; every write is
//! create-new and no-follow, so an existing file or a symlinked target fails
//! without writing. The command prints the Sensitive label on stderr.
//!
//! The Harbor projection is the **public** report projection: without `-o`
//! the job tree is written to `<DIR>/exports/harbor/` (one job directory per
//! endpoint profile, in Harbor's own layout). It derives from the report
//! rows under a field allowlist, carries verified rewards only and no
//! trajectory, and refuses the whole export — before writing anything — when
//! the run holds a private task identity.

use std::path::PathBuf;

use clap::{Parser, ValueEnum};

/// The export format vocabulary. An unrecognized spelling is a usage error
/// naming the supported values.
#[derive(Debug, Clone, Copy, ValueEnum)]
enum ExportFormatFlag {
    /// Lossy, labelled ATIF v1.8 projection of the trial trajectory.
    Atif,
    /// The public Harbor-format projection of the run's report rows.
    Harbor,
}

/// The stable exit code for the Harbor projection's private-identity refusal
/// (distinct from the ordinary error path, so pipelines can detect it).
const EXIT_PRIVATE_IDENTITY: i32 = 5;

/// Export one eval run directory.
#[derive(Debug, Parser)]
#[command(
    name = "export",
    about = "Export an eval run directory: `--format atif` writes the labelled ATIF trajectory \
             projection (Sensitive); `--format harbor` writes the public Harbor-format report \
             projection",
    disable_help_subcommand = true
)]
struct EvalExportFlags {
    /// The eval run directory written by `aiperf eval run` (the atif
    /// projection exports a single-trial run).
    dir: PathBuf,
    /// The export format.
    #[arg(long, value_enum)]
    format: ExportFormatFlag,
    /// Destination (default `<DIR>/exports/atif.json` for atif,
    /// `<DIR>/exports/harbor/` for harbor). The write is create-new and
    /// no-follow: an existing path or a symlink fails without writing, and
    /// the parent directory must already exist.
    #[arg(short = 'o')]
    output: Option<PathBuf>,
}

/// The `eval export` clap command for shell-completion generation.
pub(super) fn cli_command() -> clap::Command {
    <EvalExportFlags as clap::CommandFactory>::command()
}

/// Dispatch the `eval export` subcommand. Exit 0 on success; errors take the
/// ordinary error path (1); usage errors exit 2 (clap's own code, printed by
/// clap — including `--help` to stdout with exit 0); the harbor projection's
/// private-identity refusal exits 5 (the stable [`EXIT_PRIVATE_IDENTITY`]).
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let flags = match EvalExportFlags::try_parse_from(crate::common::clap_output::invocation_argv(
        "aiperf eval export",
        args,
    )) {
        Ok(flags) => flags,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    match flags.format {
        ExportFormatFlag::Atif => {
            let summary =
                aiperf_eval::runs::export::atif::export_atif(&flags.dir, flags.output.as_deref())?;
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "Sensitive: {} holds raw prompts, model outputs and tool output; \
                 share the run's report, never this file.\n",
                summary.output_path.display()
            ));
            let document = serde_json::json!({
                "schema_version": "aiperf.eval.export/1",
                "format": "atif",
                "output": summary.output_path,
                "steps": summary.steps,
                "model_calls": summary.model_calls,
                "tool_calls": summary.tool_calls,
                "bytes": summary.bytes,
                "exceeds_import_budgets": summary.exceeds_import_budgets,
            });
            aiperf_core::terminal::output::emit(&format!(
                "{}\n",
                serde_json::to_string(&document)?
            ))?;
            Ok(0)
        }
        ExportFormatFlag::Harbor => {
            match aiperf_eval::runs::export::harbor::export_harbor(
                &flags.dir,
                flags.output.as_deref(),
            ) {
                Ok(summary) => {
                    let _ = aiperf_core::terminal::output::emit_err(&format!(
                        "Public: {} holds the shareable Harbor projection (allowlisted fields, \
                         verified rewards only, no trajectory); it is a projection, never an \
                         authority.\n",
                        summary.output_path.display()
                    ));
                    // A run that executed nothing still exports (the command
                    // projects a directory); the warning keeps the one
                    // user-facing signal honest instead of letting the
                    // planned total read as work done.
                    if summary.completed_trials == 0 {
                        let _ = aiperf_core::terminal::output::emit_err(&format!(
                            "aiperf: eval export --format harbor: no trial executed (0 of {} \
                             planned); no trial directory is written and every trial is reported \
                             pending\n",
                            summary.trials
                        ));
                    }
                    let document = serde_json::json!({
                        "schema_version": "aiperf.eval.export/1",
                        "format": "harbor",
                        "output": summary.output_path,
                        "jobs": summary.jobs,
                        "trials": summary.trials,
                        "completed_trials": summary.completed_trials,
                        "pending_trials": summary.pending_trials,
                        "errored_trials": summary.errored_trials,
                        "bytes": summary.bytes,
                    });
                    aiperf_core::terminal::output::emit(&format!(
                        "{}\n",
                        serde_json::to_string(&document)?
                    ))?;
                    Ok(0)
                }
                Err(
                    error
                    @ aiperf_eval::runs::export::harbor::HarborExportError::PrivateIdentity(_),
                ) => {
                    let _ = aiperf_core::terminal::output::emit_err(&format!(
                        "aiperf: eval export --format harbor refused: {error}\n"
                    ));
                    Ok(EXIT_PRIVATE_IDENTITY)
                }
                Err(error) => Err(anyhow::anyhow!("{error}")),
            }
        }
    }
}
