// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! End-of-run console summary: the oracle's `ExporterManager.export_console`
//! followed by `SystemController._print_post_benchmark_info_and_metrics`.
//!
//! The child ships its console exporters' print calls as a width-independent
//! document in frame-sized `console_summary` parts ([`ConsoleSummaryAssembler`]
//! rebuilds it); this module decides how the user's
//! terminal sees them ([`SummaryLayout`], from rich's own environment rules)
//! and appends the lines the parent owns ([`PostInfo`]).

pub(crate) mod cli_command;
pub(crate) mod exit_errors;
mod post_info;
mod responsive;
mod terminal;
mod textwrap;
mod tokenizer_guidance;
mod transport;

use std::io::Write;

use aiperf_results::rich::color::ColorSystem;
use aiperf_results::rich::console::{ConsoleConfig, PlainTextEncoder};
use aiperf_results::rich::document::{Document, RenderTarget};
use aiperf_results::rich::environment::ConsoleEnvironment;
use anyhow::{Context, Result};

pub(crate) use post_info::{BenchmarkDuration, PostInfo};
#[cfg(feature = "eval")]
pub(crate) use responsive::terminal_width;
pub(crate) use terminal::{detect_environment, detect_stderr_environment};
pub(crate) use transport::{ConsoleSummary, ConsoleSummaryAssembler};

/// The controller widens a narrower console to 100 columns before printing
/// (`if console.width < 100: console.width = 100`).
const MIN_SUMMARY_WIDTH: usize = 100;

/// How the exporter document reaches the user (`export_console`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExporterOutput {
    /// A styled terminal: a fresh render at the live width on a forced
    /// `TERM=xterm` console, i.e. standard colors regardless of the terminal.
    Styled { width: usize },
    /// A terminal without styles (`NO_COLOR`, dumb): the plain re-render at
    /// the live width.
    Plain { width: usize },
    /// Not a terminal: the fixed-width recording, i.e. the `.txt` artifact.
    Recording { width: usize },
}

/// Where each part of the summary renders.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SummaryLayout {
    /// The console exporters' tables, panels, and warnings.
    pub exporters: ExporterOutput,
    /// The post-info lines, printed on the controller's own `Console()`.
    pub post_info: RenderTarget,
}

impl SummaryLayout {
    /// Resolve terminal geometry independently of the fixed-width artifact.
    pub(crate) fn resolve(env: &ConsoleEnvironment, export_width: usize) -> Self {
        let is_terminal = env.is_terminal();
        // Terminal presentation is native-first below 100 columns. COLUMNS
        // alone must work, including on dumb terminals; never widen a small
        // terminal beyond its physical size. Pipes retain the oracle recording.
        let width = if is_terminal {
            responsive::terminal_width(env)
        } else {
            env.width().max(MIN_SUMMARY_WIDTH)
        };
        let trailer_width = width;
        let color_system = env.color_system();
        let styles_enabled = is_terminal && !env.no_color() && color_system.is_some();
        let exporters = match (is_terminal, styles_enabled) {
            (true, true) => ExporterOutput::Styled { width },
            (true, false) => ExporterOutput::Plain { width },
            (false, _) => ExporterOutput::Recording {
                width: export_width,
            },
        };
        Self {
            exporters,
            post_info: RenderTarget {
                width: trailer_width,
                color_system,
                no_color: env.no_color(),
                is_terminal,
            },
        }
    }
}

/// The oracle's failed-run trailer (`_print_exit_errors_and_log_file`): the
/// exit-errors panel and the log file, on the controller's own `Console()`,
/// which is not widened to 100 columns.
///
/// `service` names the service for errors the oracle's own controller raises
/// (`system_controller`); otherwise the failure stage stands in for it.
pub(crate) fn render_exit_errors(
    env: &ConsoleEnvironment,
    stage: Option<aiperf_core::protocol::runner_v2::FailureStageV2>,
    service: Option<&str>,
    diagnostics: &[aiperf_core::protocol::runner_v2::DiagnosticV2],
    log_file: &std::path::Path,
) -> Result<String> {
    let width = env.width();
    exit_errors::exit_errors_document(stage, service, diagnostics, width, log_file)
        .render(&RenderTarget {
            width,
            color_system: env.color_system(),
            no_color: env.no_color(),
            is_terminal: env.is_terminal(),
        })
        .context("render the exit errors")
}

/// Everything the end-of-run summary prints.
pub(crate) struct ExitSummary<'a> {
    /// The child's exporter output; absent when its exporters never ran.
    pub console: Option<&'a ConsoleSummary>,
    /// The parent-owned trailer.
    pub post_info: PostInfo,
}

impl ExitSummary<'_> {
    /// Render the summary for `layout`.
    pub(crate) fn render(&self, layout: &SummaryLayout) -> Result<String> {
        let mut out = String::new();
        if let Some(console) = self.console {
            out.push_str(&render_exporters(&console.document, layout.exporters)?);
        }
        out.push_str(
            &self
                .post_info
                .document()
                .render(&layout.post_info)
                .context("render the end-of-run summary trailer")?,
        );
        Ok(out)
    }

    /// Render for `layout` and write to `out` in one piece.
    pub(crate) fn write(&self, layout: &SummaryLayout, out: &mut dyn Write) -> Result<()> {
        out.write_all(self.render(layout)?.as_bytes())?;
        out.flush()?;
        Ok(())
    }
}

fn render_exporters(document: &Document, output: ExporterOutput) -> Result<String> {
    let document = match output {
        ExporterOutput::Styled { width } | ExporterOutput::Plain { width } => {
            responsive::document(document, width)
        }
        ExporterOutput::Recording { .. } => std::borrow::Cow::Borrowed(document),
    };
    let rendered = match output {
        ExporterOutput::Styled { width } => {
            // `_fixed_width_console(..., force_terminal=True)` writes to the
            // live file with `_environ={"TERM": "xterm"}`.
            return document
                .render(&RenderTarget {
                    width,
                    color_system: Some(ColorSystem::Standard),
                    no_color: false,
                    is_terminal: true,
                })
                .context("render the console summary");
        }
        ExporterOutput::Plain { width } | ExporterOutput::Recording { width } => document
            .render_with(
                ConsoleConfig::new(width),
                &PlainTextEncoder,
                0..document.prints.len(),
            )
            .context("render the console summary")?,
    };
    // `export_text` output is written only when it has visible content.
    Ok(if rendered.trim().is_empty() {
        String::new()
    } else {
        rendered
    })
}
