// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval compare <DIR_A> [DIR_B]` — the paired A/B comparison of two
//! endpoint-profile arms with a comparison verdict.

use std::path::PathBuf;

use clap::{Parser, ValueEnum};

/// Compare two endpoint-profile arms of one or two eval run directories.
#[derive(Debug, Parser)]
#[command(
    name = "compare",
    about = "Compare two endpoint-profile arms of one or two eval run directories (verdict within/outside/inconclusive against the tolerance)",
    after_help = "Example: aiperf eval compare jobs/baseline jobs/candidate",
    disable_help_subcommand = true
)]
struct EvalCompareFlags {
    /// Arm A's run directory (or the only directory, for a one-run
    /// profile-vs-profile comparison).
    dir_a: PathBuf,
    /// Arm B's run directory.
    dir_b: Option<PathBuf>,
    /// Arm A's endpoint profile id (optional when the run holds exactly
    /// one).
    #[arg(long)]
    endpoint_profile_a: Option<String>,
    /// Arm B's endpoint profile id.
    #[arg(long)]
    endpoint_profile_b: Option<String>,
    /// Evaluate this one comparison against D instead of d0 (records
    /// tolerance_source: cli; d0 is still printed).
    #[arg(long)]
    tolerance: Option<f64>,
    /// Waive one comparability field (repeatable); without it, a
    /// comparability-key mismatch refuses the comparison and prints the
    /// differing field.
    #[arg(long = "allow-diff")]
    allow_diff: Vec<String>,
    /// The stdout form.
    #[arg(long, value_enum, default_value = "text")]
    format: FormatFlag,
}

/// The stdout form.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum FormatFlag {
    /// The text form (default).
    Text,
    /// The `aiperf.eval.compare/1` JSON document.
    Json,
}

/// The `eval compare` clap command for shell-completion generation.
pub(super) fn cli_command() -> clap::Command {
    <EvalCompareFlags as clap::CommandFactory>::command()
}

/// Dispatch the `eval compare` subcommand. The verdict maps to its fixed
/// exit code (0 within, 3 outside, 4 inconclusive); comparability and
/// execution errors exit 1; usage errors exit 2.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let flags = match EvalCompareFlags::try_parse_from(crate::common::clap_output::invocation_argv(
        "aiperf eval compare",
        args,
    )) {
        Ok(flags) => flags,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    if let Some(tolerance) = flags.tolerance
        && !(tolerance.is_finite() && tolerance > 0.0)
    {
        let _ = aiperf_core::terminal::output::emit_err(
            "usage: --tolerance must be a positive finite pass-rate value\n",
        );
        return Ok(2);
    }
    let arguments = aiperf_eval::runs::reporting::CompareArgs {
        dir_a: flags.dir_a,
        dir_b: flags.dir_b,
        profile_a: flags.endpoint_profile_a,
        profile_b: flags.endpoint_profile_b,
        tolerance: flags.tolerance,
        allow_diff: flags.allow_diff,
    };
    let document = match aiperf_eval::runs::reporting::compare_runs(&arguments) {
        Ok(document) => document,
        Err(aiperf_eval::runs::reporting::ReportError::Usage(message)) => {
            let _ = aiperf_core::terminal::output::emit_err(&format!("usage: {message}\n"));
            return Ok(2);
        }
        Err(error) => return Err(anyhow::anyhow!("{error}")),
    };
    // The verdict decides the exit code independently of the report write, so
    // the code is decided first and a failed stdout delivery must not replace
    // it with the runtime-failure 1. A would-be-success 0 still
    // becomes 1 on a genuine write failure, because the comparison document is
    // the machine artifact and an undelivered one is not success.
    let code = document.exit_code();
    match flags.format {
        FormatFlag::Text => {
            let delivered = aiperf_core::terminal::output::emit(
                &aiperf_eval::model::report::compare::render_text(&document),
            );
            Ok(crate::common::clap_output::outcome_for_print(
                code, delivered,
            ))
        }
        FormatFlag::Json => {
            let mut text = serde_json::to_string_pretty(&document)
                .map_err(|error| anyhow::anyhow!("serializing the comparison: {error}"))?;
            text.push('\n');
            let delivered = aiperf_core::terminal::output::emit(&text);
            Ok(crate::common::clap_output::outcome_for_print(
                code, delivered,
            ))
        }
    }
}
