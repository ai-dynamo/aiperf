// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! `aiperf eval inspect <DIR>` — validate and render one trial's
//! `aiperf.trajectory/1` to stdout as text, JSON, or self-contained HTML.
//!
//! Validation always runs first (strict decode, `blobs.idx` digests, the
//! trial seal's trajectory SHA-256 and record count) and any failure exits
//! non-zero before anything renders — the successor of
//! `playback verify`. Output goes to stdout only; nothing is written.
//! An eval trial's trajectory is Sensitive; `--redact` renders the
//! Protected projection (payloads elided with their lengths, user-derived
//! labels pseudonymized or omitted) and says "redacted" in its header.

use std::path::PathBuf;

use clap::{Parser, ValueEnum};

/// Validate and render one eval trial's trajectory.
#[derive(Debug, Parser)]
#[command(
    name = "inspect",
    about = "Validate and render one trial's trajectory (text summary + timeline, canonical JSON, or a self-contained HTML page) from an eval run directory or a bare trial directory",
    after_help = "Validation always runs first: a malformed log, a payload digest mismatch, or a broken trial seal exits 2 before anything renders. Without --redact the output is Sensitive (raw prompts and tool output); --redact renders the Protected projection.\n\nExample: aiperf eval inspect jobs/my-run --trial default/TASK/rep-0 --redact",
    disable_help_subcommand = true
)]
struct EvalInspectFlags {
    /// An eval run directory (select a trial with --trial) or a bare
    /// trial directory holding trajectory.jsonl.
    dir: PathBuf,
    /// Select one trial within a run directory: PROFILE/TASK[/ord-N]/rep-N[/trial-M]
    /// (the trial index defaults to trial-0).
    #[arg(long, value_name = "PROFILE/TASK[/ord-N]/rep-N[/trial-M]")]
    trial: Option<String>,
    /// Output format.
    #[arg(long, value_enum, default_value = "text")]
    format: InspectFormat,
    /// Render the redacted projection: payloads elided with their lengths,
    /// user-derived labels pseudonymized (Protected output).
    #[arg(long)]
    redact: bool,
}

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum InspectFormat {
    /// Summary header plus the full timeline (default).
    #[default]
    Text,
    /// The canonical JSON view document.
    Json,
    /// One self-contained HTML page (no external fetches).
    Html,
}

/// The `eval inspect` clap command for shell-completion generation.
pub(super) fn cli_command() -> clap::Command {
    <EvalInspectFlags as clap::CommandFactory>::command()
}

/// Dispatch the `eval inspect` subcommand.
pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let flags = match EvalInspectFlags::try_parse_from(crate::common::clap_output::invocation_argv(
        "aiperf eval inspect",
        args,
    )) {
        Ok(flags) => flags,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    let request = aiperf_eval::runs::inspect::InspectRequest {
        target: flags.dir,
        trial: flags.trial,
        redact: flags.redact,
    };
    let view = match aiperf_eval::runs::inspect::inspect(&request) {
        Ok(view) => view,
        Err(error) => {
            // The one place a validation diagnostic reaches a terminal:
            // sanitize the whole message — untrusted directory and entry
            // names can carry terminal control sequences.
            let _ = aiperf_core::terminal::output::emit_err(&format!(
                "eval inspect: validation failed: {}\n",
                aiperf_core::fsio::text::terminal_safe(&error.to_string())
            ));
            return Ok(2);
        }
    };
    match flags.format {
        InspectFormat::Text => {
            aiperf_core::terminal::output::emit(&aiperf_eval::runs::inspect::render_text(&view))?;
        }
        InspectFormat::Json => {
            aiperf_core::terminal::output::emit(&serde_json::to_string_pretty(&view)?)?;
            aiperf_core::terminal::output::emit("\n")?;
        }
        InspectFormat::Html => {
            aiperf_core::terminal::output::emit(&aiperf_eval::runs::inspect::render_html(&view))?;
        }
    }
    Ok(0)
}
