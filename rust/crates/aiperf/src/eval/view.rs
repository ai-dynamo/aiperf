// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Read-only `aiperf eval view RUN_DIR`: serve one validated retained run —
//! an eval run or a single-trial terminal run — in the local web viewer
//! until the operator interrupts.
//!
//! RUN_DIR is an explicit operator-chosen directory — the viewer never takes
//! a filesystem path from the browser. The server validates the retained run
//! (bounded, no-follow reads of its plan and, for an eval run, its journal
//! generations) before it binds, replays the committed lifecycle into the
//! observation projection, and labels offline/final state honestly. A
//! terminal run directory holds no journal: its validated plan seeds the
//! membership and its typed closure projects the single trial's terminal
//! (the single-trial presenter adapter). The viewer owns no run
//! resources: closing the tab — or interrupting this process — never
//! modifies the retained run.

use clap::Parser;
use std::path::PathBuf;

#[derive(Debug, Parser)]
#[command(
    name = "view",
    about = "Serve a retained evaluation run in the local web viewer",
    long_about = "Serve one retained eval run in the local web viewer: a multi-trial eval run (its plan.json + journal.jsonl directory) replays its committed lifecycle into the observation projection, and a single-trial terminal run projects its validated closure with honestly reduced capabilities. Offline/final state is labelled as such. The viewer binds loopback by default and is read-only.",
    after_help = "Example: aiperf eval view jobs/my-run\nThe viewer URL is logged on stderr; Ctrl-C stops the viewer. The run directory is opened read-only and is never modified.",
    disable_help_subcommand = true
)]
struct Flags {
    /// The run directory (a multi-trial eval run's `plan.json` + `journal.jsonl`, or a
    /// terminal run's `plan.json` + `trials/` tree).
    run_dir: PathBuf,
    /// Host the viewer binds; loopback by default. Any other host exposes the
    /// run's evidence on that interface — the viewer has no TLS,
    /// authentication, or tenant isolation. A wildcard address (0.0.0.0)
    /// answers on every interface: the viewer then admits any literal address
    /// as its Host, never a name.
    #[arg(
        long = "web-host",
        value_name = "HOST",
        default_value = crate::common::web_bind::DEFAULT_HOST
    )]
    web_host: String,
    /// Port the viewer binds; 0 (the default) asks the OS for an ephemeral
    /// port. A port already in use refuses the viewer.
    #[arg(long = "web-port", value_name = "PORT", default_value_t = 0)]
    web_port: u16,
}

/// The `eval view` clap command for shell-completion generation.
pub(super) fn cli_command() -> clap::Command {
    <Flags as clap::CommandFactory>::command()
}

pub fn run(args: &[String]) -> anyhow::Result<i32> {
    let flags = match Flags::try_parse_from(crate::common::clap_output::invocation_argv(
        "aiperf eval view",
        args,
    )) {
        Ok(flags) => flags,
        Err(error) => return Ok(crate::common::clap_output::clap_outcome(error)),
    };
    // The server validates the retained run directory before binding the
    // listener, so an invalid directory fails here before any port opens. It
    // serves on its own runtime thread until the handle drops. The admission
    // router classifies the run's plan: a direct-terminal plan takes the
    // single-trial presenter adapter (its validated closure, not a
    // journal), everything else the suite's retained arm.
    let server = super::web::EvalWebServer::for_view_run(
        crate::common::web_bind::WebBind {
            host: flags.web_host.clone(),
            port: flags.web_port,
        },
        &flags.run_dir,
    )
    .map_err(|error| anyhow::anyhow!("cannot view {}: {error:#}", flags.run_dir.display()))?;
    // A log line, not a raw stderr write, so the notice cannot land on a
    // full-screen view's screen (see `logging::console::forward_console_bytes`);
    // the shape stays the same wherever it is read.
    tracing::info!(
        "eval web viewer: {} (read-only; offline/final state is labelled as such; Ctrl-C stops \
         the viewer)",
        server.url()
    );
    // Serve until the operator interrupts. The viewer owns no run resources,
    // so an interrupt is a clean exit, not a cancellation to report.
    let interrupted =
        super::run::block_on_local(super::shutdown::cancel_on_shutdown(std::future::pending::<
            anyhow::Result<()>,
        >()))?;
    drop(server);
    match interrupted {
        // The pending wait never completes; the viewer owns no run resources,
        // so an operator interrupt is a clean exit, not a cancellation to
        // report.
        Ok(()) => Ok(0),
        Err(error)
            if error
                .downcast_ref::<super::shutdown::OperatorShutdown>()
                .is_some() =>
        {
            let _ = aiperf_core::terminal::output::emit_err("viewer stopped\n");
            Ok(0)
        }
        Err(error) => Err(error),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn view_help_and_usage_codes() {
        let error = super::Flags::try_parse_from(["view", "--help"]).unwrap_err();
        assert_eq!(error.exit_code(), 0);
        assert_eq!(
            super::Flags::try_parse_from(["view"])
                .unwrap_err()
                .exit_code(),
            2
        );
        assert_eq!(
            super::Flags::try_parse_from(["view", "x", "--bogus"])
                .unwrap_err()
                .exit_code(),
            2
        );
        assert_eq!(
            super::Flags::try_parse_from(["view", "one", "two"])
                .unwrap_err()
                .exit_code(),
            2
        );
    }
}
