// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! The oracle's pre-handoff stderr echo for `aiperf profile`.
//!
//! The oracle's pre-flight step installs `logging.basicConfig` — a
//! root stderr handler formatted `%(asctime)s - %(name)s - %(levelname)s -
//! %(message)s` — before `setup_rich_logging` adds the stdout console handler,
//! and only the system controller's `setup_child_process_logging` (right after
//! the controller is constructed) removes it. Every record logged in between
//! also reaches stderr: `Starting AIPerf System`, the resolver chain's
//! tokenizer lines, and the controller constructor's warnings, each under its
//! Python logger name.
//!
//! [`BootstrapWindow`] is that phase. The parent opens it before its first run
//! line ([`open`]). It hands off at the first oracle line that the oracle logs
//! after its handoff — from the execution child, whose transport marks oracle
//! lines and their phase ([`super::format::OracleLine`]), or from the parent —
//! or during post-drain terminal presentation: the rendered summary and any
//! single failure ERROR precede [`handoff`], then the exit-errors panel follows.
//! A still-open window echoes that failure; a closed window is never reopened.
//! Invalid outcomes hand off after drain without a terminal failure record.
//! Lines the oracle's controller constructor logs are deferred to the handoff
//! ([`defer_to_handoff`]), or flushed before the summary if no enabled line has
//! triggered handoff yet ([`flush_deferred`]). Flushing keeps the echo open for
//! terminal failure publication. While open, [`BootstrapLayer`] echoes the
//! parent's own events and [`observe_child_line`] the child's.
//! Planner-time placeholder substitution warnings also echo before the window,
//! preserving their earlier native placement without dropping the stderr record.
//! Echoed oracle lines name the oracle's Python logger; a native-only line in
//! the window (one the oracle does not log) names its native callsite file
//! stem, as `logs/aiperf.log` does, rather than an invented Python module.
//! Records on [`super::MANDATORY_TARGET`] are never echoed: they already reach
//! the console and `logs/aiperf.log` at every level, and echoing them would
//! add a non-oracle record to every run's pre-handoff stderr.
//! While a full-screen view owns the terminal **and stderr is that same
//! terminal** the echo is suppressed rather than redirected ([`echo_stderr`]):
//! the record already reaches that view's log pane through the console layer and
//! `logs/aiperf.log` through the file layer, both in full, and a raw fd-2 write
//! there would land on the alternate screen at the cursor and corrupt the view.
//! A piped stderr — or one on a different pty — corrupts nothing and keeps the
//! echo.

use aiperf_core::config::logging::TOKENIZER_SUBSTITUTION_TARGET;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use tracing::{Event, Subscriber};
use tracing_subscriber::layer::Context;

use super::format::{ConsoleLine, EventText, OracleLine, logger_name};

/// The `%(asctime)s` format: `logging.Formatter`'s default date format with
/// comma-separated milliseconds.
const ASCTIME_DATE_FORMAT: &str = "%Y-%m-%d";
/// See [`ASCTIME_DATE_FORMAT`].
const ASCTIME_FORMAT: &str = "%Y-%m-%d %H:%M:%S,%3f";
/// The logger name of a child line without a callsite (`logs/aiperf.log`'s
/// fallback).
const FALLBACK_LOGGER: &str = "aiperf";

type Deferred = Box<dyn FnOnce() + Send>;

enum Phase {
    /// Not opened in this process.
    Idle,
    /// Echoing; holds the lines deferred to the handoff.
    Open(Vec<Deferred>),
    /// Running deferred lines outside the lock, still echoing. A reentrant
    /// handoff closes the window after this drain rather than reopening it.
    Draining { close_after: bool },
    /// Handed off: nothing more is echoed.
    Closed,
}

/// What [`BootstrapWindow::route_child_line`] decided for a child line.
#[derive(Debug, PartialEq, Eq)]
enum ChildRoute<'a> {
    /// Echo under this logger name.
    Echo(&'a str),
    /// The child passed its handoff: hand off before forwarding the line.
    Handoff,
    /// The window is not open.
    Ignore,
}

/// The pre-handoff phase of one process.
pub(crate) struct BootstrapWindow {
    phase: Mutex<Phase>,
}

impl BootstrapWindow {
    const fn new() -> Self {
        Self {
            phase: Mutex::new(Phase::Idle),
        }
    }

    fn open(&self) {
        let mut phase = self.phase.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(*phase, Phase::Idle) {
            *phase = Phase::Open(Vec::new());
        }
    }

    fn is_echoing(&self) -> bool {
        matches!(
            *self.phase.lock().unwrap_or_else(PoisonError::into_inner),
            Phase::Open(_) | Phase::Draining { .. }
        )
    }

    fn defer(&self, deferred: Deferred) {
        let mut phase = self.phase.lock().unwrap_or_else(PoisonError::into_inner);
        if let Phase::Open(pending) = &mut *phase {
            pending.push(deferred);
            return;
        }
        drop(phase);
        deferred();
    }

    fn flush_deferred(&self) {
        self.drain_deferred(false);
    }

    fn handoff(&self) {
        self.drain_deferred(true);
    }

    fn drain_deferred(&self, close: bool) {
        let pending = {
            let mut phase = self.phase.lock().unwrap_or_else(PoisonError::into_inner);
            if let Phase::Draining { close_after } = &mut *phase {
                *close_after |= close;
                return;
            }
            match std::mem::replace(&mut *phase, Phase::Draining { close_after: close }) {
                Phase::Open(pending) => pending,
                previous => {
                    *phase = previous;
                    return;
                }
            }
        };
        // Logging and reentrant deferrals read the phase, so invoke callbacks
        // without the lock. A handoff during a flush must not be undone below.
        for deferred in pending {
            deferred();
        }
        let mut phase = self.phase.lock().unwrap_or_else(PoisonError::into_inner);
        if let Phase::Draining { close_after } = &*phase {
            *phase = if *close_after {
                Phase::Closed
            } else {
                Phase::Open(Vec::new())
            };
        }
    }

    fn route_child_line<'a>(&self, line: &ConsoleLine<'a>) -> ChildRoute<'a> {
        if !self.is_echoing() {
            return ChildRoute::Ignore;
        }
        match line.oracle {
            Some(OracleLine::PreHandoff(logger)) => ChildRoute::Echo(logger),
            Some(OracleLine::PostHandoff) => ChildRoute::Handoff,
            None => ChildRoute::Echo(logger_name(line.file, FALLBACK_LOGGER)),
        }
    }
}

static WINDOW: BootstrapWindow = BootstrapWindow::new();

/// Open the window (once per process) before the run's first line.
pub(crate) fn open() {
    WINDOW.open();
}

/// Log `line` at the handoff, like the oracle's controller constructor; at
/// once when the window is not open.
pub(crate) fn defer_to_handoff(line: impl FnOnce() + Send + 'static) {
    WINDOW.defer(Box::new(line));
}

/// Flush deferred diagnostics before the summary without closing an open echo
/// window. Closed windows are never reopened; callbacks run without the lock.
pub fn flush_deferred() {
    WINDOW.flush_deferred();
}

/// Hand off now if the window is still open: log any remaining deferred lines,
/// then stop echoing.
pub(crate) fn handoff() {
    WINDOW.handoff();
}

/// Route one parsed execution-child log line: echo it to stderr when
/// `echo` and the window is open, or hand off first when the child has passed
/// its handoff. The caller then forwards the line to the console.
pub(crate) fn observe_child_line(line: &ConsoleLine<'_>, echo: bool) {
    match WINDOW.route_child_line(line) {
        ChildRoute::Echo(logger) if echo && super::child_level_enabled(line.level) => {
            let date = chrono::Local::now().format(ASCTIME_DATE_FORMAT);
            let asctime = format!("{date} {}", line.time.replacen('.', ",", 1));
            echo_stderr(&render_record(&asctime, logger, line.level, line.message));
        }
        ChildRoute::Handoff => WINDOW.handoff(),
        ChildRoute::Echo(_) | ChildRoute::Ignore => {}
    }
}

/// Emit one bare stderr warning, once per process, outside the console and file
/// sinks. The oracle logs its `--ui dashboard` fallback during CLI-to-config
/// conversion, before `_preflight` installs `basicConfig` or the stdout Rich
/// handler, so only Python's `logging.lastResort` stderr handler receives the
/// message: unformatted, once, and never on stdout or in `logs/aiperf.log`.
pub(crate) fn last_resort_warning(message: &str) {
    static EMITTED: AtomicBool = AtomicBool::new(false);
    emit_once(&EMITTED, message, write_stderr);
}

fn emit_once(emitted: &AtomicBool, message: &str, write: impl FnOnce(&str)) {
    if !emitted.swap(true, Ordering::SeqCst) {
        write(&format!("{message}\n"));
    }
}

/// One `basicConfig` stderr record.
fn render_record(asctime: &str, logger: &str, level: &str, message: &str) -> String {
    format!("{asctime} - {logger} - {level} - {message}\n")
}

fn write_stderr(record: &str) {
    super::console::write_stderr_bounded(record);
}

/// Echo one `basicConfig` stderr record, unless it would land on the screen a
/// full-screen view owns.
///
/// The echo reproduces the oracle's *pre-handoff stderr placement*. A view owns
/// the alternate screen on the same terminal stderr writes to, so an echo while
/// one is up lands at the cursor and corrupts it: the view repaints only the
/// cells it believes changed, so the damage is permanent. There the record is
/// already delivered in full — to the view's log pane through the console layer,
/// and to `logs/aiperf.log` through the file layer — so the echo is dropped.
///
/// A **piped** stderr, or one on a different pty, is not that terminal: nothing
/// is corrupted, and the echo is the record's only path to a reader that asked
/// for stderr. It is kept ([`super::console::stderr_is_the_view_terminal`]).
///
/// [`last_resort_warning`] deliberately keeps the raw sink: nothing else
/// delivers that message, and it is emitted during CLI-to-config conversion,
/// before any view exists.
fn echo_stderr(record: &str) {
    if super::console::stderr_write_corrupts_view() {
        return;
    }
    write_stderr(record);
}

/// Echoes parent events in the window and planner-time placeholder warnings.
pub(crate) struct BootstrapLayer;

impl<S: Subscriber> tracing_subscriber::Layer<S> for BootstrapLayer {
    fn on_event(&self, event: &Event<'_>, _ctx: Context<'_, S>) {
        let metadata = event.metadata();
        let is_substitution = metadata.target() == TOKENIZER_SUBSTITUTION_TARGET;
        if metadata.target() == aiperf_core::config::logging::FILE_ONLY_TARGET
            || metadata.target() == super::MANDATORY_TARGET
            || (!is_substitution && !WINDOW.is_echoing())
        {
            return;
        }
        let text = EventText::of(event);
        let logger = if is_substitution {
            aiperf_core::model::report::oracle_log::python_logger::RESOLVERS
        } else {
            match text.oracle() {
                Some(OracleLine::PreHandoff(logger)) => logger,
                Some(OracleLine::PostHandoff) => {
                    // The deferred lines log (and echo) before this line reaches
                    // the console layer, which runs after this one.
                    WINDOW.handoff();
                    return;
                }
                None => logger_name(metadata.file(), metadata.target()),
            }
        };
        let asctime = chrono::Local::now().format(ASCTIME_FORMAT).to_string();
        echo_stderr(&render_record(
            &asctime,
            logger,
            text.level(*metadata.level()).name(),
            &text.console_body(metadata.target(), *metadata.level()),
        ));
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::*;

    fn line<'a>(level: &'a str, oracle: Option<OracleLine<'a>>) -> ConsoleLine<'a> {
        ConsoleLine {
            time: "23:15:49.761",
            level,
            message: "m",
            file: Some("online_execution.rs"),
            line: Some(1),
            oracle,
        }
    }

    #[test]
    fn records_use_the_basic_config_format() {
        assert_eq!(
            render_record(
                "2026-10-12 23:15:49,761",
                "aiperf.cli_runner._single_run",
                "INFO",
                "Starting AIPerf System"
            ),
            "2026-10-12 23:15:49,761 - aiperf.cli_runner._single_run - INFO - Starting AIPerf System\n"
        );
        let now = chrono::Local::now().format(ASCTIME_FORMAT).to_string();
        assert!(
            regex::Regex::new(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d{3}$")
                .unwrap()
                .is_match(&now),
            "{now}"
        );
    }

    #[test]
    fn bootstrap_sdk_warning_is_redacted_and_console_escaped() {
        use tracing_subscriber::layer::SubscriberExt as _;

        if let Some(output) = aiperf_test_support::isolation::captured_child_output(
            concat!(
                module_path!(),
                "::bootstrap_sdk_warning_is_redacted_and_console_escaped"
            ),
            &[("NO_COLOR", Some("1")), ("TERM", Some("dumb"))],
        ) {
            let stderr = String::from_utf8(output.stderr).unwrap();
            assert!(stderr.contains("gateway-bootstrap-control"), "{stderr:?}");
            assert!(stderr.contains("<redacted>"), "{stderr:?}");
            assert!(!stderr.contains("bootstrap-secret-canary"), "{stderr:?}");
            assert!(
                !stderr.contains(['\x1b', '\u{202e}', '\u{2028}', '\r']),
                "{stderr:?}"
            );
            assert!(!stderr.contains("bootstrap-debug-secret"), "{stderr:?}");
            assert!(!stderr.contains("bootstrap-trace-secret"), "{stderr:?}");
            assert_eq!(
                stderr.matches("SDK diagnostic payload omitted").count(),
                2,
                "{stderr:?}"
            );
            assert_eq!(stderr.matches('\n').count(), 3, "{stderr:?}");
            return;
        }
        WINDOW.open();
        let subscriber = tracing_subscriber::registry().with(BootstrapLayer);
        tracing::subscriber::with_default(subscriber, || {
            tracing::warn!(target: "kube_client::client", "gateway-bootstrap-control \x1b[2J\u{202e}\u{2028}\napi_key=bootstrap-secret-canary");
            tracing::debug!(target: "kube_client::client", "{:?}", "gateway\napi_key=bootstrap-debug-secret");
            tracing::trace!(target: "kube_client::client", "{:?}", "gateway\napi_key=bootstrap-trace-secret");
        });
    }

    #[test]
    fn last_resort_warning_is_bare_and_emitted_once() {
        let emitted = AtomicBool::new(false);
        let mut written = Vec::new();
        for _ in 0..2 {
            emit_once(&emitted, "fallback notice", |text| {
                written.push(text.to_owned());
            });
        }
        assert_eq!(written, ["fallback notice\n"]);
    }

    #[test]
    fn closed_until_opened_and_after_handoff() {
        let window = BootstrapWindow::new();
        let bootstrap = line(
            "INFO",
            Some(OracleLine::PreHandoff("aiperf.config.resolution.resolvers")),
        );
        assert_eq!(window.route_child_line(&bootstrap), ChildRoute::Ignore);
        window.open();
        assert_eq!(
            window.route_child_line(&bootstrap),
            ChildRoute::Echo("aiperf.config.resolution.resolvers")
        );
        window.handoff();
        assert_eq!(window.route_child_line(&bootstrap), ChildRoute::Ignore);
        // One-shot: a later trial does not reopen it.
        window.open();
        assert!(!window.is_echoing());
    }

    #[test]
    fn only_a_post_handoff_oracle_line_hands_off() {
        let window = BootstrapWindow::new();
        window.open();
        for level in ["DEBUG", "INFO", "WARNING"] {
            assert_eq!(
                window.route_child_line(&line(level, None)),
                ChildRoute::Echo("online_execution"),
                "a native-only line stays in the window"
            );
        }
        assert_eq!(
            window.route_child_line(&line("NOTICE", Some(OracleLine::PostHandoff))),
            ChildRoute::Handoff
        );
    }

    #[test]
    fn deferred_post_handoff_warning_closes_the_window_without_an_echo() {
        let window = Arc::new(BootstrapWindow::new());
        let emitted = Arc::new(AtomicUsize::new(0));
        window.open();
        let (inner, count) = (window.clone(), emitted.clone());
        window.defer(Box::new(move || {
            // This is the route of a typed event with no bootstrap logger,
            // even when it logs reentrantly while deferred callbacks drain.
            assert!(matches!(
                inner.route_child_line(&line("WARNING", Some(OracleLine::PostHandoff))),
                ChildRoute::Handoff
            ));
            inner.handoff();
            count.fetch_add(1, Ordering::SeqCst);
        }));
        assert_eq!(emitted.load(Ordering::SeqCst), 0);
        window.flush_deferred();
        window.handoff();
        window.flush_deferred();
        assert_eq!(emitted.load(Ordering::SeqCst), 1);
        assert!(!window.is_echoing());
    }

    #[test]
    fn deferred_flush_runs_once_without_closing_the_echo_window() {
        let window = Arc::new(BootstrapWindow::new());
        let ran = Arc::new(AtomicUsize::new(0));
        window.flush_deferred();
        assert!(!window.is_echoing());
        window.open();
        let (inner, count) = (window.clone(), ran.clone());
        window.defer(Box::new(move || {
            assert!(inner.is_echoing());
            count.fetch_add(1, Ordering::SeqCst);
            let nested = inner.clone();
            inner.defer(Box::new(move || {
                assert!(nested.is_echoing());
                count.fetch_add(1, Ordering::SeqCst);
            }));
        }));
        window.flush_deferred();
        window.flush_deferred();
        assert_eq!(ran.load(Ordering::SeqCst), 2);
        assert!(window.is_echoing());
        window.handoff();
        window.flush_deferred();
        window.open();
        assert_eq!(ran.load(Ordering::SeqCst), 2);
        assert!(!window.is_echoing());
    }

    #[test]
    fn reentrant_handoff_during_flush_does_not_reopen_the_window() {
        let window = Arc::new(BootstrapWindow::new());
        window.open();
        let ran = Arc::new(AtomicUsize::new(0));
        let inner = window.clone();
        window.defer(Box::new(move || {
            inner.handoff();
            inner.flush_deferred();
            assert!(inner.is_echoing());
        }));
        let (inner, count) = (window.clone(), ran.clone());
        window.defer(Box::new(move || {
            assert!(inner.is_echoing());
            count.fetch_add(1, Ordering::SeqCst);
        }));
        window.flush_deferred();
        assert!(!window.is_echoing());
        window.handoff();
        assert_eq!(ran.load(Ordering::SeqCst), 1);
        assert!(!window.is_echoing());
    }

    #[test]
    fn deferred_lines_run_once_at_the_handoff_while_still_echoing() {
        let window = Arc::new(BootstrapWindow::new());
        window.open();
        let ran = Arc::new(AtomicUsize::new(0));
        let echoing_when_run = Arc::new(AtomicUsize::new(0));
        {
            let (ran, echoing, inner) = (ran.clone(), echoing_when_run.clone(), window.clone());
            window.defer(Box::new(move || {
                ran.fetch_add(1, Ordering::SeqCst);
                if inner.is_echoing() {
                    echoing.fetch_add(1, Ordering::SeqCst);
                }
            }));
        }
        assert_eq!(ran.load(Ordering::SeqCst), 0);
        window.handoff();
        window.handoff();
        assert_eq!(ran.load(Ordering::SeqCst), 1);
        assert_eq!(echoing_when_run.load(Ordering::SeqCst), 1);
        assert!(!window.is_echoing());
        // Deferring after the handoff logs at once.
        let late = ran.clone();
        window.defer(Box::new(move || {
            late.fetch_add(1, Ordering::SeqCst);
        }));
        assert_eq!(ran.load(Ordering::SeqCst), 2);
    }
}
