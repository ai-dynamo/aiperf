// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The oracle's developer-mode banner (`print_developer_mode_warning`,
//! in the oracle's CLI utilities module): a yellow `AIPerf Developer Mode` panel printed to
//! stderr when the run is in developer mode.
//!
//! The oracle prints it twice, both times from
//! `SystemController` (in the oracle's controller module): once in
//! the constructor, before the run starts, and once during shutdown after
//! `_report_post_shutdown_results_and_errors` (the summary and any exit-errors
//! panel). The trigger is `Environment.DEV.MODE`, i.e. `AIPERF_DEV_MODE`, which
//! the native parent resolves into `BenchmarkRun.cfg.export.visibility.dev_mode`
//! (see `docs/rust/environment-variables.md`).
//!
//! It is a console print on a `Console(stderr=True)`, not a log record: it
//! never appears in `logs/aiperf.log` and is not part of the child's console
//! summary document. The panel renders at the stderr console's own width and
//! color system, so a pipe sees the plain 80-column (or `COLUMNS`) rendering.
//! When it is diverted to a full-screen view's console pane it is laid out at
//! the pane's content width (not the terminal width) and displayed there as
//! plain pane lines — the pane strips styling and treats each line as a display
//! record; that is presentation, not a log event.
//!
//! Scope: the two `aiperf profile` seams ([`print_warning`] is called from
//! `run_native_request` and `present_run_end`), which is the CLI surface the
//! oracle's `SystemController` serves for a profile run. The distributed
//! controller / worker-group roles and the in-cluster Kubernetes
//! roles run the engine directly and do not pass through these seams, so they
//! do not print it.

use aiperf_results::rich::align::AlignMethod;
use aiperf_results::rich::document::{
    DocPanel, DocRenderable, DocText, Document, PrintCall, RenderTarget,
};

/// `Panel(title="AIPerf Developer Mode")`.
pub(crate) const TITLE: &str = "AIPerf Developer Mode";
/// The panel body text.
pub(crate) const MESSAGE: &str =
    "Developer Mode is active. This is a developer-only feature. Use at your own risk.";

/// The oracle's `print_developer_mode_warning` panel as a print document.
pub(crate) fn warning_document() -> Document {
    let mut body = DocText::new(MESSAGE);
    body.style = Some("yellow".to_string());
    let mut panel = DocPanel::new(DocRenderable::Text(body));
    panel.border_style = Some("bold yellow".to_string());
    panel.title = Some(Box::new(DocRenderable::markup(TITLE)));
    panel.title_align = AlignMethod::Left;
    let mut document = Document::new();
    document.push(PrintCall::new(vec![DocRenderable::Panel(panel)]));
    document
}

/// Whether this run is in developer mode.
///
/// The oracle reads the `AIPERF_DEV_MODE` settings variable; the native parent
/// resolves it into the run's metric-visibility policy, which is also what
/// gates the internal and experimental metric classes.
pub(crate) fn is_enabled(run: &aiperf_core::config::model::BenchmarkRun) -> bool {
    run.cfg
        .export
        .as_ref()
        .is_some_and(|export| export.visibility.dev_mode)
}

/// Print the banner on stderr, like the oracle's `Console(stderr=True)`.
///
/// While a full-screen view owns the terminal and stderr is that same
/// terminal, a raw fd-2 write would land on the alternate screen and corrupt
/// it, so the banner goes to the view's console pane instead — the same
/// routing the pre-handoff log echo uses. A sweep dashboard outlives each run,
/// so both seams are diverted there; the pane still shows the banner, which is
/// what the oracle promises. Presentation only: a failed render or write is a
/// warning and never changes the run outcome.
pub(crate) fn print_warning() {
    let divert = crate::logging::console::stderr_write_corrupts_view();
    let env = crate::summary::detect_stderr_environment();
    // The full-screen view's log pane wraps records at its panel content width
    // (the terminal minus the pane's padding and scrollbar gutter), so a panel
    // laid out at the terminal width would wrap and break its own box. Render at
    // the pane's content width whenever the banner is going there.
    let width = if divert {
        crate::tui::panels::logs::log_content_width(env.width())
    } else {
        env.width()
    };
    let rendered = warning_document().render(&RenderTarget {
        width,
        color_system: env.color_system(),
        no_color: env.no_color(),
        is_terminal: env.is_terminal(),
    });
    let rendered = match rendered {
        Ok(rendered) => rendered,
        Err(error) => {
            tracing::warn!(%error, "could not render the developer mode warning");
            return;
        }
    };
    if divert {
        if let Err(error) = crate::logging::console::forward_console_bytes(rendered.as_bytes()) {
            tracing::warn!(%error, "could not display the developer mode warning");
        }
        return;
    }
    if let Err(error) = aiperf_core::terminal::output::emit_err(&rendered) {
        tracing::warn!(%error, "could not display the developer mode warning");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_results::rich::color::ColorSystem;

    fn target(color_system: Option<ColorSystem>, is_terminal: bool, width: usize) -> RenderTarget {
        RenderTarget {
            width,
            color_system,
            no_color: false,
            is_terminal,
        }
    }

    /// The oracle's exact bytes for a piped stderr at the default 80 columns
    /// (`Console(stderr=True)` with no terminal reports 80). Captured by
    /// running the oracle's own `print_developer_mode_warning` against rich.
    #[test]
    fn piped_render_matches_the_oracle_at_80_columns() {
        let rendered = warning_document()
            .render(&target(None, false, 80))
            .expect("render");
        assert_eq!(rendered, ORACLE_80);
    }

    /// `COLUMNS=100` on a piped stderr: one body line.
    #[test]
    fn piped_render_matches_the_oracle_at_100_columns() {
        let rendered = warning_document()
            .render(&target(None, false, 100))
            .expect("render");
        assert_eq!(rendered, ORACLE_100);
    }

    /// A styled terminal (`TERM=xterm`, standard color system) at 80 columns:
    /// bold-yellow border and title, yellow body.
    #[test]
    fn styled_render_matches_the_oracle_at_80_columns() {
        let rendered = warning_document()
            .render(&target(Some(ColorSystem::Standard), true, 80))
            .expect("render");
        assert_eq!(rendered, ORACLE_80_STYLED);
    }

    const ORACLE_80: &str = "╭─ AIPerf Developer Mode ──────────────────────────────────────────────────────╮\n\
│ Developer Mode is active. This is a developer-only feature. Use at your own  │\n\
│ risk.                                                                        │\n\
╰──────────────────────────────────────────────────────────────────────────────╯\n";

    const ORACLE_100: &str = "╭─ AIPerf Developer Mode ──────────────────────────────────────────────────────────────────────────╮\n\
│ Developer Mode is active. This is a developer-only feature. Use at your own risk.                │\n\
╰──────────────────────────────────────────────────────────────────────────────────────────────────╯\n";

    const ORACLE_80_STYLED: &str = "\u{1b}[1;33m╭─\u{1b}[0m\u{1b}[1;33m AIPerf Developer Mode \u{1b}[0m\u{1b}[1;33m─────────────────────────────────────────────────────\u{1b}[0m\u{1b}[1;33m─╮\u{1b}[0m\n\
\u{1b}[1;33m│\u{1b}[0m \u{1b}[33mDeveloper Mode is active. This is a developer-only feature. Use at your own \u{1b}[0m \u{1b}[1;33m│\u{1b}[0m\n\
\u{1b}[1;33m│\u{1b}[0m \u{1b}[33mrisk.\u{1b}[0m                                                                        \u{1b}[1;33m│\u{1b}[0m\n\
\u{1b}[1;33m╰──────────────────────────────────────────────────────────────────────────────╯\u{1b}[0m\n";
}
