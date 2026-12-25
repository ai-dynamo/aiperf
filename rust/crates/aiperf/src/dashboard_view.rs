// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The `--ui dashboard` live view: protocol-v2 events into the `crate::tui` model.
//!
//! The view owns the interactive terminal for the run. Protocol readers only
//! write the TUI's coalescing inbox, so a blocked terminal never stalls event
//! drainage. Parent console logs are diverted into the log pane while the
//! dashboard owns the screen, and the child is asked for `file:line` locations
//! so log suffixes match the oracle's `(file:line)`.

use std::collections::{BTreeSet, VecDeque};
use std::io::Write as _;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use crate::tui::adaptive::model::MeasurementWindow;
use crate::tui::model::{
    GpuBlock, GpuMetricRow, LogRecord, MemoryAvailability, MemoryCoverage, MemoryFrame,
    MemoryInventoryClass, MemoryInventoryPoint, MemoryReport, MetricRow, OsMemorySample, PhaseKind,
    PhaseStats, RetainedBasis, RetainedComponentRow, RetainedMemoryReport, WorkerRow, WorkerStatus,
    metric_label,
};
use crate::tui::terminal::inbox::Inbox;
use crate::tui::terminal::{DashboardRuntime, HostRequest, RuntimeConfig};
use aiperf_core::host_probe::memory_footprint::MemoryBasis;
use aiperf_core::host_probe::memory_footprint::MemorySnapshotDiagnostic;
use aiperf_core::host_probe::memory_footprint::MemorySnapshotScope;
use aiperf_core::host_probe::memory_footprint::ProcessMemoryAvailability;
use aiperf_core::host_probe::process_memory::ScopedMemorySample;
use aiperf_core::model::metrics::capabilities::{Capabilities, MetricSource, Producer};
use aiperf_core::model::metrics::catalog::{MetricFlags, spec_for};
use aiperf_core::model::report::console_group::MetricConsoleGroup;
use aiperf_core::model::report::export_config::MetricVisibility;
use aiperf_core::model::report::export_sdk::helpers::normalize_endpoint_display;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::protocol::runner_v2::control::{
    ControlCommandV2, ControlOutcomeV2, ControlRejectReasonV2,
};
use aiperf_core::protocol::runner_v2::event::{
    AdaptiveControllerPhaseV2, AdaptiveOutcomeV2, AdaptiveSlaOpV2, AdaptiveVerdictV2,
    AdaptiveWindowV2, ControlResultV2, GpuTelemetryV2, LiveMetricV2, LiveMetricsV2,
    MemoryInventoryClassV2, MemoryInventoryPointV2, MemoryInventoryV2, MetricsSnapshotV2,
    PhaseKindV2, PhaseProgressStatsV2, PhaseProgressV2, PhaseStateV2, SnapshotScopeV2,
    WorkerHealthV2, WorkerStatusV2,
};

use crate::live::view::LiveView;
use crate::logging::console::ConsoleDivert;

/// The oracle app title.
const TITLE: &str = "NVIDIA AIPerf";

/// Sees every console record the dashboard's log pane receives.
pub(crate) type LogTap = Arc<dyn Fn(&LogRecord) + Send + Sync>;

/// Longest unterminated stderr line kept before it is shown as is.
const STDERR_TAIL_LIMIT: usize = 64 * 1024;

/// The terminal-owning half of the dashboard: one per screen session (a
/// single run, or a whole sweep), shared by each run's [`DashboardView`].
pub(crate) struct DashboardSession {
    runtime: Mutex<Option<DashboardRuntime>>,
    inbox: Arc<Inbox>,
    divert: ConsoleDivert,
    controls: Arc<Mutex<VecDeque<ControlCommandV2>>>,
    is_released: AtomicBool,
    /// Lines a run left for the console while the session still drew (each
    /// adaptive phase's outcome), printed once the session releases.
    console_lines: Mutex<Vec<String>>,
}

impl DashboardSession {
    /// Take over the terminal, saving `ctrl+s` screenshots under `screenshot_dir`.
    pub(crate) fn start(
        screenshot_dir: PathBuf,
        is_realtime_dashboard_mode: bool,
    ) -> std::io::Result<Self> {
        // The profile signal owner is the sole SIGINT/SIGTERM consumer via
        // `sigwait`; every other thread must keep them blocked. The render
        // thread inherits this mask, so a delivered SIGINT can never take its
        // default action there.
        #[cfg(unix)]
        crate::signals::block_shutdown_signals();
        let controls: Arc<Mutex<VecDeque<ControlCommandV2>>> = Arc::default();
        let queue = Arc::clone(&controls);
        Self::start_with(
            screenshot_dir,
            is_realtime_dashboard_mode,
            controls,
            Arc::new(move |request| on_host_request(request, &queue)),
            None,
        )
    }

    /// Take over the terminal with the caller's host-request handler. The
    /// caller owns shutdown-signal disposition (`aiperf eval run` keeps its
    /// own signal streams instead of the profile `sigwait` owner). `on_log`
    /// also sees every console record the log pane receives.
    pub(crate) fn start_with(
        screenshot_dir: PathBuf,
        is_realtime_dashboard_mode: bool,
        controls: Arc<Mutex<VecDeque<ControlCommandV2>>>,
        on_request: Arc<dyn Fn(HostRequest) + Send + Sync>,
        on_log: Option<LogTap>,
    ) -> std::io::Result<Self> {
        let runtime = DashboardRuntime::start(RuntimeConfig {
            title: TITLE.to_owned(),
            screenshot_dir: Some(screenshot_dir),
            // Default dashboard runs ask the child on key `5`; collection-enabled
            // authored realtime-dashboard runs start already active like the oracle.
            is_realtime_dashboard_mode,
            on_request,
        })?;
        let inbox = runtime.inbox();
        let sink = Arc::clone(&inbox);
        let divert: ConsoleDivert = Arc::new(move |bytes: &[u8]| {
            if sink.is_closed() {
                // The render thread is gone: keep the line visible.
                let _ = std::io::stderr().write_all(bytes);
                return;
            }
            for record in parse_log_lines(&String::from_utf8_lossy(bytes)) {
                if let Some(on_log) = &on_log {
                    on_log(&record);
                }
                sink.log(record);
            }
        });
        crate::logging::console::set_console_divert(Some(Arc::clone(&divert)));
        Ok(Self {
            runtime: Mutex::new(Some(runtime)),
            inbox,
            divert,
            controls,
            is_released: AtomicBool::new(false),
            console_lines: Mutex::new(Vec::new()),
        })
    }

    /// Lines to print on the console after release, in arrival order.
    pub(crate) fn take_console_lines(&self) -> Vec<String> {
        std::mem::take(
            &mut *self
                .console_lines
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        )
    }

    /// The inbox the render thread drains.
    pub(crate) fn inbox(&self) -> &Inbox {
        &self.inbox
    }

    /// Whether the session still draws (not released, render thread alive).
    pub(crate) fn is_rendering(&self) -> bool {
        !self.is_released.load(Ordering::Acquire) && !self.inbox.is_closed()
    }

    /// Hand the terminal back, then stop diverting console logs (this
    /// session's redirect only). Idempotent.
    pub(crate) fn release(&self) {
        if self.is_released.swap(true, Ordering::AcqRel) {
            return;
        }
        let runtime = self
            .runtime
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(runtime) = runtime
            && let Err(error) = runtime.shutdown()
        {
            tracing::warn!(%error, "dashboard terminal restore failed");
        }
        crate::logging::console::clear_console_divert_if(&self.divert);
    }
}

impl Drop for DashboardSession {
    fn drop(&mut self) {
        self.release();
    }
}

/// Emit a summary block after a dashboard session has released the terminal.
/// A degraded restore (the bounded shutdown could not prove restoration)
/// leaves the shared stdout possibly wedged — a detached renderer can still
/// hold its lock in a blocked write — and the screen state unproven, so the
/// text goes to the file-only log target instead of re-blocking the
/// completing run on the console.
pub(crate) fn emit_post_release(text: &str) {
    if crate::tui::terminal::restore_was_degraded() {
        tracing::info!(target: aiperf_core::config::logging::FILE_ONLY_TARGET, "{text}");
    } else {
        let _ = aiperf_core::terminal::output::emit(text);
    }
}

/// The `--ui dashboard` live view for one run: owns its session for a single
/// run, or attaches to a sweep's session and leaves the terminal up after it.
pub(crate) struct DashboardView {
    session: Arc<DashboardSession>,
    owns_session: bool,
    visibility: MetricVisibility,
    artifact_dir: Option<PathBuf>,
    is_released: AtomicBool,
    /// Serializes release against mutation: a callback holds the gate across
    /// its is_released check AND its inbox write, so a late presentation task
    /// can never write a finished trial's state into the shared session the
    /// next trial draws from (the entry-guard alone is check-then-act).
    write_gate: Mutex<()>,
    /// Fires when the claiming release_terminal run finishes restoring. A
    /// second caller must wait for it (bounded) rather than reading the claim
    /// as proof of restoration.
    release_done: (Mutex<bool>, std::sync::Condvar),
    stderr_tail: Mutex<Vec<u8>>,
    warmup_phases: Mutex<BTreeSet<u32>>,
    /// Each adaptive phase's outcome line, left on the console once the
    /// screen closes (the page shows it only for the run's last instant).
    adaptive_outcomes: Mutex<Vec<String>>,
}

impl DashboardView {
    /// Take over the terminal for a single run writing artifacts to `artifact_dir`.
    pub(crate) fn start(
        artifact_dir: &Path,
        visibility: MetricVisibility,
        is_realtime_dashboard_mode: bool,
    ) -> std::io::Result<Self> {
        let session =
            DashboardSession::start(artifact_dir.join("screenshots"), is_realtime_dashboard_mode)?;
        let mut view = Self::new(Arc::new(session), true, visibility);
        view.artifact_dir = Some(artifact_dir.to_path_buf());
        Ok(view)
    }

    /// Show one run of a sweep on the sweep's session.
    pub(crate) fn attach(session: Arc<DashboardSession>, visibility: MetricVisibility) -> Self {
        // A control queued for the previous run has no child to go to.
        session
            .controls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clear();
        Self::new(session, false, visibility)
    }

    fn new(
        session: Arc<DashboardSession>,
        owns_session: bool,
        visibility: MetricVisibility,
    ) -> Self {
        Self {
            session,
            owns_session,
            visibility,
            artifact_dir: None,
            is_released: AtomicBool::new(false),
            write_gate: Mutex::new(()),
            release_done: (Mutex::new(false), std::sync::Condvar::new()),
            stderr_tail: Mutex::new(Vec::new()),
            warmup_phases: Mutex::new(BTreeSet::new()),
            adaptive_outcomes: Mutex::new(Vec::new()),
        }
    }

    /// End this run's view: release an owned session, then show any
    /// unterminated child stderr (in the log pane while a sweep session still
    /// draws, else on the console). Idempotent.
    fn release_terminal(&self) {
        // The gate covers only the claim, so a callback's check-and-write is
        // atomic with it: a write either precedes the claim or is fenced by
        // it. The potentially blocking session restore runs AFTER the gate is
        // released — a wedged renderer must not hold the gate, because the
        // parent's fallback release path takes it too.
        {
            let _gate = self
                .write_gate
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            if self.is_released.swap(true, Ordering::AcqRel) {
                // Another caller claimed the release: wait (bounded) for its
                // restoration to actually complete — the claim alone proves
                // nothing about the screen state. The predicate loop reads
                // the completion flag: an already-finished release returns
                // immediately, and a spurious wakeup re-waits.
                let (lock, cvar) = &self.release_done;
                let guard = lock.lock().unwrap_or_else(PoisonError::into_inner);
                let (guard, _timeout) = cvar
                    .wait_timeout_while(guard, std::time::Duration::from_secs(2), |done| !*done)
                    .unwrap_or_else(PoisonError::into_inner);
                if !*guard {
                    // The claimant is still mid-release (a wedged renderer's
                    // bounded restore has not finished): the screen state is
                    // unproven, so the caller's summary must take the degraded
                    // path instead of printing onto a possibly live alternate
                    // screen.
                    crate::tui::terminal::mark_restore_unproven();
                }
                return;
            }
        }
        if self.owns_session {
            self.session.release();
        }
        // After a degraded restore the terminal sink may be wedged: the
        // console/stderr fallbacks below must not re-block on it, so the
        // diagnostics go to the file log instead of the screen.
        let degraded = crate::tui::terminal::restore_was_degraded();
        let outcomes = std::mem::take(
            &mut *self
                .adaptive_outcomes
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        if !outcomes.is_empty() {
            if self.session.is_rendering() {
                // Kept for the console too: the log pane closes with the screen.
                self.session
                    .console_lines
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .extend(outcomes.iter().cloned());
                for line in &outcomes {
                    self.session.inbox.log(LogRecord {
                        timestamp: chrono::Local::now().format("%H:%M:%S%.3f").to_string(),
                        level: "INFO".to_owned(),
                        message: line.clone(),
                        filename: None,
                        lineno: None,
                    });
                }
            } else if degraded {
                tracing::info!(target: aiperf_core::config::logging::FILE_ONLY_TARGET, "{}", outcomes.join("\n"));
            } else {
                let _ = aiperf_core::terminal::output::emit(&format!("{}\n", outcomes.join("\n")));
            }
        }
        let tail = std::mem::take(
            &mut *self
                .stderr_tail
                .lock()
                .unwrap_or_else(PoisonError::into_inner),
        );
        if !tail.is_empty() {
            if self.session.is_rendering() {
                for record in parse_log_lines(&String::from_utf8_lossy(&tail)) {
                    self.session.inbox.log(record);
                }
            } else if degraded {
                tracing::info!(target: aiperf_core::config::logging::FILE_ONLY_TARGET, "{}", String::from_utf8_lossy(&tail));
            } else {
                let _ = std::io::stderr().write_all(&tail);
            }
        }
        // Mark restoration complete for any caller waiting on the claim.
        let (lock, cvar) = &self.release_done;
        *lock.lock().unwrap_or_else(PoisonError::into_inner) = true;
        cvar.notify_all();
    }
}

impl Drop for DashboardView {
    fn drop(&mut self) {
        self.release_terminal();
    }
}

/// Dashboard keys reuse the profile signal owner: the first SIGINT cancels
/// gracefully and a repeated one forces, exactly like ctrl+c without the TUI.
/// Live GPU telemetry requests queue a control for the writer to send.
fn on_host_request(request: HostRequest, controls: &Mutex<VecDeque<ControlCommandV2>>) {
    match request {
        HostRequest::Cancel | HostRequest::ForceQuit => {
            // Process-directed, so the owner's `sigwait` receives it; a
            // thread-directed `raise` would pend on the blocked render thread.
            #[cfg(unix)]
            {
                let _ = nix::sys::signal::kill(
                    nix::unistd::Pid::this(),
                    nix::sys::signal::Signal::SIGINT,
                );
            }
        }
        HostRequest::EnableLiveGpuTelemetry => controls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push_back(ControlCommandV2::EnableLiveGpuTelemetry),
    }
}

/// The TUI's view of one adaptive measurement window.
fn measurement_window(event: &AdaptiveWindowV2) -> MeasurementWindow {
    use crate::tui::adaptive::model::{ControllerPhase, Outcome, SlaObservation, Verdict};
    #[allow(clippy::cast_precision_loss)]
    let duration_s = (event.window_end_ns - event.window_start_ns).max(0) as f64 / 1e9;
    MeasurementWindow {
        phase_name: event.phase_name.clone(),
        iteration: event.iteration,
        controller_phase: match event.controller_phase {
            AdaptiveControllerPhaseV2::Discover => ControllerPhase::Discover,
            AdaptiveControllerPhaseV2::Sustain => ControllerPhase::Sustain,
            AdaptiveControllerPhaseV2::Complete => ControllerPhase::Complete,
        },
        elapsed_s: event.elapsed_s,
        duration_s,
        control_variable: event.control_variable.clone(),
        control_value: event.control_value,
        next_control_value: event.next_control_value,
        verdict: match event.verdict {
            AdaptiveVerdictV2::Pass => Verdict::Pass,
            AdaptiveVerdictV2::Fail => Verdict::Fail,
            AdaptiveVerdictV2::Inconclusive => Verdict::Inconclusive,
        },
        rejection_reason: event.rejection_reason.clone(),
        slas: event
            .slas
            .iter()
            .map(|sla| SlaObservation {
                key: sla.key.clone(),
                metric: sla.metric.clone(),
                stat: sla.stat.clone(),
                is_upper_bound: sla.op.is_upper_bound(),
                is_strict: matches!(sla.op, AdaptiveSlaOpV2::Lt | AdaptiveSlaOpV2::Gt),
                threshold: sla.threshold,
                observed: sla.observed,
            })
            .collect(),
        binding_sla: event.binding_sla.clone(),
        completed: event.completed,
        errors: event.errors,
        cancelled: event.cancelled,
        throughput_rps: event.throughput_rps,
        latency_p95_ms: event.latency_p95_ms,
        ttft_p95_ms: event.ttft_p95_ms,
        itl_p95_ms: event.itl_p95_ms,
        last_passing_value: event.last_passing_value,
        first_failing_value: event.first_failing_value,
        outcome: event.outcome.map(|outcome| {
            let outcome = match outcome {
                AdaptiveOutcomeV2::Completed => Outcome::Completed,
                AdaptiveOutcomeV2::Incomplete => Outcome::Incomplete,
                AdaptiveOutcomeV2::Failed => Outcome::Failed,
            };
            (outcome, event.outcome_reason.clone().unwrap_or_default())
        }),
    }
}

/// Why live GPU telemetry could not be enabled, in user terms.
fn telemetry_unavailable_reason(reason: Option<ControlRejectReasonV2>) -> String {
    match reason {
        Some(ControlRejectReasonV2::GpuTelemetryUnavailable) => {
            "no GPU telemetry source is collecting for this run".to_owned()
        }
        Some(ControlRejectReasonV2::TerminalStarted) => "the run is finishing".to_owned(),
        Some(other) => serde_json::to_value(other)
            .ok()
            .and_then(|value| value.as_str().map(str::to_owned))
            .unwrap_or_else(|| "rejected".to_owned()),
        None => "rejected".to_owned(),
    }
}

/// The native console's endpoint display: an ordinary redacted path without
/// the scheme, or the origin-only `#gpu-source-N` fallback.
fn endpoint_display(endpoint: &str) -> String {
    let (base, fragment) = endpoint
        .split_once('#')
        .map_or((endpoint, None), |(base, fragment)| (base, Some(fragment)));
    let mut display = normalize_endpoint_display(base);
    if let Some(fragment) = fragment {
        display.push('#');
        display.push_str(fragment);
    }
    display
}

/// `Adaptive scale (profiling): Completed · sustained · last pass concurrency
/// 13 · first fail 15` for the window that ended its phase.
fn adaptive_outcome_line(event: &AdaptiveWindowV2) -> Option<String> {
    let outcome = event.outcome?;
    let value = |v: f64| {
        if !v.is_finite() {
            "—".to_owned()
        } else if v.fract() == 0.0 {
            format!("{v:.0}")
        } else {
            format!("{v}")
        }
    };
    let mut line = format!(
        "Adaptive scale ({}): {}",
        event.phase_name,
        match outcome {
            AdaptiveOutcomeV2::Completed => "Completed",
            AdaptiveOutcomeV2::Incomplete => "Incomplete",
            AdaptiveOutcomeV2::Failed => "Failed",
        }
    );
    if let Some(reason) = &event.outcome_reason {
        line.push_str(&format!(" · {}", reason.replace('_', " ")));
    }
    line.push_str(&format!(
        " · last pass {} {}",
        event.control_variable,
        event
            .last_passing_value
            .map_or_else(|| "—".to_owned(), value)
    ));
    if let Some(fail) = event.first_failing_value {
        line.push_str(&format!(" · first fail {}", value(fail)));
    }
    Some(line)
}

fn phase_stats(stats: &PhaseProgressStatsV2) -> PhaseStats {
    PhaseStats {
        start_ns: stats.start_ns,
        sent_end_ns: stats.sent_end_ns,
        requests_end_ns: stats.requests_end_ns,
        records_end_ns: stats.records_end_ns,
        requests_sent: stats.requests_sent,
        requests_completed: stats.requests_completed,
        requests_cancelled: stats.requests_cancelled,
        request_errors: stats.request_errors,
        sent_sessions: stats.sent_sessions,
        completed_sessions: stats.completed_sessions,
        cancelled_sessions: stats.cancelled_sessions,
        total_expected_requests: stats.total_expected_requests,
        expected_num_sessions: stats.expected_num_sessions,
        expected_duration_sec: stats.expected_duration_sec,
        expected_grace_period_sec: stats.expected_grace_period_sec,
        timeout_triggered: stats.timeout_triggered,
        success_records: stats.success_records,
        error_records: stats.error_records,
        final_requests_completed: stats.final_requests_completed,
        requests_per_second: stats.requests_per_second,
        records_per_second: stats.records_per_second,
        requests_eta_sec: stats.requests_eta_sec,
        records_eta_sec: stats.records_eta_sec,
    }
}

/// Resolve one live metric like the oracle table: catalog display header and
/// order; error-only rows stay hidden and developer rows follow the summary's
/// resolved visibility policy.
fn metric_row(metric: &LiveMetricV2, visibility: MetricVisibility) -> Option<MetricRow> {
    let unit = (!metric.unit.is_empty()).then_some(metric.unit.as_str());
    let values = [
        metric.avg, metric.min, metric.max, metric.p99, metric.p90, metric.p50, metric.std,
    ];
    let Some(tag) = MetricTagId::resolve(&metric.tag) else {
        // Unregistered (plugin) metrics keep their own header and sort last.
        return Some(MetricRow {
            tag: metric.tag.clone(),
            label: metric_label(&metric.header, None, unit, false),
            display_order: None,
            values,
        });
    };
    let spec = spec_for(tag);
    if is_oracle_unregistered(&metric.tag, spec.source) {
        // The oracle has no registry entry for the sweep-line family, so its
        // table shows `header (unit)` and sorts them last in arrival order.
        return Some(MetricRow {
            tag: metric.tag.clone(),
            label: metric_label(spec.header(), None, unit, false),
            display_order: None,
            values,
        });
    }
    if spec.applies.contains(Capabilities::UNSUCCESSFUL)
        || ((spec.console_group == MetricConsoleGroup::None
            || spec.flags.contains(MetricFlags::INTERNAL))
            && !visibility.allows_internal())
        || (spec.flags.contains(MetricFlags::EXPERIMENTAL) && !visibility.allows_experimental())
    {
        return None;
    }
    Some(MetricRow {
        tag: metric.tag.clone(),
        label: metric_label(
            spec.header(),
            spec.short_header(),
            unit,
            spec.short_header_hide_unit(),
        ),
        display_order: spec.display_order().map(i64::from),
        values,
    })
}

/// Metrics the oracle produces outside its `MetricRegistry`
/// (the oracle's sweep-line analysis): every sweep-line-injected metric plus the two
/// computed latencies that live beside them there.
fn is_oracle_unregistered(tag: &str, source: MetricSource) -> bool {
    matches!(source, MetricSource::Injected(Producer::SweepLine))
        || matches!(tag, "effective_latency" | "credit_to_start_latency")
}

const fn worker_status(status: WorkerHealthV2) -> WorkerStatus {
    match status {
        WorkerHealthV2::Healthy => WorkerStatus::Healthy,
        WorkerHealthV2::HighLoad => WorkerStatus::HighLoad,
        WorkerHealthV2::Error => WorkerStatus::Error,
        WorkerHealthV2::Idle => WorkerStatus::Idle,
        WorkerHealthV2::Stale => WorkerStatus::Stale,
    }
}

/// Remove terminal control sequences and control characters: CSI (`ESC [`
/// and C1 `0x9b`), OSC/DCS/SOS/PM/APC strings (terminated by BEL or ST, or
/// dropped to the end when unterminated), two-byte `ESC` sequences (including
/// charset designations like `ESC ( B`), remaining C0/C1 controls, and the
/// terminal format set (Cf/Zl/Zp — the bidi overrides and line separators that
/// `char::is_control` does not cover).
fn strip_ansi(text: &str) -> String {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum State {
        Text,
        Escape,
        Designation,
        Csi,
        String,
        StringEscape,
    }
    let mut out = String::with_capacity(text.len());
    let mut state = State::Text;
    for ch in text.chars() {
        state = match (state, ch) {
            (State::Text, '\u{1b}') => State::Escape,
            (State::Text, '\u{9b}') => State::Csi,
            (State::Text, '\u{90}' | '\u{98}' | '\u{9d}' | '\u{9e}' | '\u{9f}') => State::String,
            (State::Text, '\t') => {
                out.push(' ');
                State::Text
            }
            (State::Text, c) if c.is_control() => State::Text,
            (State::Text, c) if aiperf_core::fsio::text::is_terminal_format_character(c) => {
                State::Text
            }
            (State::Text, c) => {
                out.push(c);
                State::Text
            }
            (State::Escape, '[') => State::Csi,
            (State::Escape, ']' | 'P' | 'X' | '^' | '_') => State::String,
            (State::Escape, '(' | ')' | '*' | '+' | '-' | '.' | '/' | '#' | '%') => {
                State::Designation
            }
            (State::Escape | State::Designation, _) => State::Text,
            (State::Csi, c) if ('@'..='~').contains(&c) => State::Text,
            (State::Csi, _) => State::Csi,
            (State::String, '\u{7}' | '\u{9c}') => State::Text,
            (State::String, '\u{1b}') => State::StringEscape,
            (State::String, _) => State::String,
            (State::StringEscape, '\\') => State::Text,
            (State::StringEscape, _) => State::String,
        };
    }
    out
}

/// Parse tracing console lines into log records; other lines keep their text.
fn parse_log_lines(text: &str) -> Vec<LogRecord> {
    let mut records = Vec::new();
    for raw in text.lines() {
        // In-place progress lines redraw with `\r`; keep what a terminal would show.
        let raw = raw
            .rsplit('\r')
            .find(|segment| !segment.trim().is_empty())
            .unwrap_or("");
        let line = strip_ansi(raw);
        if line.trim().is_empty() {
            continue;
        }
        let record = match crate::logging::format::parse_console_line(&line) {
            Some(parsed) => LogRecord {
                timestamp: parsed.time.to_owned(),
                level: parsed.level.to_owned(),
                message: parsed.message.to_owned(),
                filename: parsed.file.map(str::to_owned),
                lineno: parsed.line,
            },
            None => LogRecord {
                timestamp: chrono::Local::now().format("%H:%M:%S%.3f").to_string(),
                level: "INFO".to_owned(),
                message: line,
                filename: None,
                lineno: None,
            },
        };
        records.push(record);
    }
    records
}

fn memory_class(class: MemoryInventoryClassV2) -> MemoryInventoryClass {
    match class {
        MemoryInventoryClassV2::PlansArenas => MemoryInventoryClass::PlansArenas,
        MemoryInventoryClassV2::SharedStore => MemoryInventoryClass::SharedStore,
        MemoryInventoryClassV2::WorkerStatics => MemoryInventoryClass::WorkerStatics,
        MemoryInventoryClassV2::Pins => MemoryInventoryClass::Pins,
        MemoryInventoryClassV2::ActiveSinks => MemoryInventoryClass::ActiveSinks,
    }
}

fn kib_to_bytes(value: Option<u64>) -> Option<u64> {
    value.and_then(|kib| kib.checked_mul(1024))
}

fn scoped_os_sample(sample: &ScopedMemorySample, sampled_at_ns: i64) -> OsMemorySample {
    // An incomplete producer sample may not publish even a partial total.
    let field = |value| {
        if sample.complete {
            kib_to_bytes(value)
        } else {
            None
        }
    };
    let scan_error = (!sample.complete).then(|| {
        let first = sample.errors.first().map_or_else(
            || "incomplete membership scan".to_owned(),
            |error| format!("pid {}: {}", error.pid, error.error),
        );
        format!(
            "{first}; {} retained member errors; {} membership scan errors",
            sample.errors.len(),
            sample.membership_scan_errors
        )
    });
    OsMemorySample {
        scope: sample.scope.to_string(),
        sampled_at_ns,
        rss_bytes: field(sample.totals.rss_kib),
        pss_bytes: field(sample.totals.pss_kib),
        pss_anon_bytes: field(sample.totals.pss_anon_kib),
        pss_file_bytes: field(sample.totals.pss_file_kib),
        pss_shmem_bytes: field(sample.totals.pss_shmem_kib),
        private_clean_bytes: field(sample.totals.private_clean_kib),
        private_dirty_bytes: field(sample.totals.private_dirty_kib),
        peak_rss_bytes: None,
        is_complete: sample.complete,
        scan_error,
    }
}

fn memory_report(diagnostic: &MemorySnapshotDiagnostic, group: Option<u32>) -> MemoryReport {
    let (key, subject) = match &diagnostic.scope {
        MemorySnapshotScope::Root => (
            "root".to_owned(),
            "Coordinator retained census (not total-tree RAM)".to_owned(),
        ),
        MemorySnapshotScope::Process { pid } => {
            (format!("process:{pid}"), format!("Process {pid}"))
        }
        MemorySnapshotScope::Worker { worker_id } => {
            (format!("worker:{worker_id}"), format!("Worker {worker_id}"))
        }
        MemorySnapshotScope::OwnedTree { pid, start_ticks } => (
            format!("owned_tree:{pid}:{start_ticks}"),
            format!("Owned tree rooted at pid {pid} (start {start_ticks})"),
        ),
    };
    let (key, subject) = match group {
        Some(group) => (
            format!("group:{group}:{key}"),
            format!("Worker group {group} — {subject}"),
        ),
        None => (key, subject),
    };
    let process_label = match &diagnostic.scope {
        MemorySnapshotScope::Process { pid } => format!("process {pid}"),
        _ => "single process (PID not supplied; not an owned-tree sample)".to_owned(),
    };
    let retained = diagnostic.footprint.as_ref().map_or_else(
        || MemoryAvailability::Unavailable("no retained census ran for this scope".to_owned()),
        |footprint| {
            MemoryAvailability::Available(RetainedMemoryReport {
                captured_at_ns: diagnostic.sampled_at_unix_ns,
                components: footprint
                    .components
                    .iter()
                    .map(|row| RetainedComponentRow {
                        name: row.name.clone(),
                        element_bytes: row.element_bytes,
                        elements: row.elements,
                        capacity: row.capacity,
                        live_bytes: row.live_bytes,
                        accounted_bytes: row.accounted_bytes,
                        basis: match row.basis {
                            MemoryBasis::InlineLayout => RetainedBasis::InlineLayout,
                            MemoryBasis::RequestedCapacity => RetainedBasis::RequestedCapacity,
                            MemoryBasis::TableCapacityLowerBound => {
                                RetainedBasis::TableCapacityLowerBound
                            }
                            MemoryBasis::SharedVisibleLowerBound => {
                                RetainedBasis::SharedVisibleLowerBound
                            }
                        },
                    })
                    .collect(),
                omitted_components: diagnostic.omitted_components,
                accounted_bytes: footprint.accounted_bytes,
                untracked_owners: footprint.untracked_owners.clone(),
                shared_objects: footprint.shared_objects as u64,
                overflowed: footprint.overflowed,
                allocator_overhead_included: footprint.allocator_overhead_included,
                diagnostic_allocations_included: footprint.diagnostic_allocations_included,
            })
        },
    );
    let os = diagnostic
        .process
        .as_ref()
        .map(|availability| match availability {
            ProcessMemoryAvailability::Unsupported => MemoryAvailability::Unsupported,
            ProcessMemoryAvailability::ReadFailed { reason } => {
                MemoryAvailability::Unavailable(reason.clone())
            }
            ProcessMemoryAvailability::Sampled { snapshot } => {
                MemoryAvailability::Available(OsMemorySample {
                    scope: process_label,
                    sampled_at_ns: diagnostic.sampled_at_unix_ns,
                    rss_bytes: kib_to_bytes(snapshot.rss_kib),
                    pss_bytes: kib_to_bytes(snapshot.pss_kib),
                    pss_anon_bytes: kib_to_bytes(snapshot.pss_anon_kib),
                    pss_file_bytes: kib_to_bytes(snapshot.pss_file_kib),
                    pss_shmem_bytes: kib_to_bytes(snapshot.pss_shmem_kib),
                    private_clean_bytes: kib_to_bytes(snapshot.private_clean_kib),
                    private_dirty_bytes: kib_to_bytes(snapshot.private_dirty_kib),
                    peak_rss_bytes: kib_to_bytes(snapshot.peak_rss_kib),
                    is_complete: true,
                    scan_error: None,
                })
            }
            ProcessMemoryAvailability::SampledSession { sample }
            | ProcessMemoryAvailability::SampledOwnedTree { sample } => {
                MemoryAvailability::Available(scoped_os_sample(
                    sample,
                    diagnostic.sampled_at_unix_ns,
                ))
            }
        });
    MemoryReport {
        key,
        subject,
        retained,
        os,
    }
}

fn memory_frame(event: &MemoryInventoryV2, artifact_dir: Option<&Path>) -> MemoryFrame {
    let point = match event.point {
        MemoryInventoryPointV2::Admission => MemoryInventoryPoint::Admission,
        MemoryInventoryPointV2::Final => MemoryInventoryPoint::Final,
        MemoryInventoryPointV2::OnDemand => MemoryInventoryPoint::OnDemand,
    };
    // Forwarded groups publish under their remote artifact root, not this
    // process's directory. Do not invent a local path for those artifacts.
    let detail_artifact = if event.worker_group_id.is_some() {
        None
    } else {
        // On-demand artifacts are revision-stamped by the producer;
        // admission/final publish exactly once under their fixed names.
        let name = match event.point {
            MemoryInventoryPointV2::OnDemand => {
                format!("memory_inventory_on_demand_{}.json", event.revision)
            }
            _ => format!("memory_inventory_{}.json", point.label()),
        };
        Some(artifact_dir.map_or_else(|| name.clone(), |dir| dir.join(&name).display().to_string()))
    };
    MemoryFrame {
        worker_group_id: event.worker_group_id,
        revision: event.revision,
        point,
        observed_at_ns: event.observed_at_ns,
        coverage: MemoryCoverage {
            classes_present: event
                .coverage
                .classes_present
                .iter()
                .copied()
                .map(memory_class)
                .collect(),
            classes_absent: event
                .coverage
                .classes_absent
                .iter()
                .copied()
                .map(memory_class)
                .collect(),
            workers_expected: u64::from(event.coverage.workers_expected),
            workers_observed: u64::from(event.coverage.workers_observed),
            workers_unavailable: event.coverage.workers_unavailable.clone(),
            residency_note: event.coverage.residency_note.clone(),
        },
        subjects: event
            .scopes
            .iter()
            .map(|scope| memory_report(scope, event.worker_group_id))
            .collect(),
        omitted_scopes: u64::from(event.omitted_scopes),
        detail_artifact,
    }
}

impl LiveView for DashboardView {
    fn is_rendering(&self) -> bool {
        // After release (or if the render thread died) callers forward child
        // stderr to the plain console again.
        !self.is_released.load(Ordering::Acquire) && self.session.is_rendering()
    }

    fn diverts_logs(&self) -> bool {
        self.is_rendering()
    }

    fn keeps_screen(&self) -> bool {
        !self.owns_session && self.session.is_rendering()
    }

    fn on_phase_state(&self, event: &PhaseStateV2) {
        // The gate makes the release check atomic with the inbox writes
        // below: a callback descheduled after the check cannot resume into a
        // released session, because release itself holds this gate.
        let _gate = self
            .write_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !self.is_rendering() {
            return;
        }
        if matches!(event.phase_kind, PhaseKindV2::Warmup) {
            self.warmup_phases
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .insert(event.phase_index);
        }
    }

    fn on_phase_progress(&self, event: &PhaseProgressV2) {
        // The gate makes the release check atomic with the inbox writes
        // below: a callback descheduled after the check cannot resume into a
        // released session, because release itself holds this gate.
        let _gate = self
            .write_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !self.is_rendering() {
            return;
        }
        let now = crate::tui::model::now_ns();
        let stats = phase_stats(&event.stats);
        match event.phase_kind {
            PhaseKindV2::Warmup => {
                self.warmup_phases
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .insert(event.phase_index);
                self.session.inbox.phase(PhaseKind::Warmup, stats, now);
            }
            PhaseKindV2::Profiling => {
                // Native records accumulate inline: profiling progress also carries records.
                self.session.inbox.records(stats, now);
                self.session.inbox.phase(PhaseKind::Profiling, stats, now);
            }
        }
    }

    fn on_metrics_snapshot(&self, _event: &MetricsSnapshotV2) {
        // The dashboard shows the full-statistics `live_metrics` table instead.
    }

    fn on_live_metrics(&self, event: &LiveMetricsV2) {
        // The gate makes the release check atomic with the inbox writes
        // below: a callback descheduled after the check cannot resume into a
        // released session, because release itself holds this gate.
        let _gate = self
            .write_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !self.is_rendering() {
            return;
        }
        // The oracle table shows the profiling phase; skip warmup-scoped tables.
        if let SnapshotScopeV2::Phase { phase_index, .. } = &event.scope
            && self
                .warmup_phases
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .contains(phase_index)
        {
            return;
        }
        self.session.inbox.metrics(
            event
                .metrics
                .iter()
                .filter_map(|metric| metric_row(metric, self.visibility))
                .collect(),
        );
    }

    fn on_worker_status(&self, event: &WorkerStatusV2) {
        // The gate makes the release check atomic with the inbox writes
        // below: a callback descheduled after the check cannot resume into a
        // released session, because release itself holds this gate.
        let _gate = self
            .write_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !self.is_rendering() {
            return;
        }
        let rows = event
            .workers
            .iter()
            .map(|w| WorkerRow {
                worker_id: w.worker_id.clone(),
                status: worker_status(w.status),
                in_flight: w
                    .tasks_total
                    .saturating_sub(w.tasks_completed)
                    .saturating_sub(w.tasks_failed),
                completed: w.tasks_completed,
                failed: w.tasks_failed,
                cpu_percent: w.cpu_percent,
                memory_bytes: w.rss_bytes,
                read_bytes: w.read_chars,
                write_bytes: w.write_chars,
            })
            .collect();
        let summary = event
            .workers
            .iter()
            .map(|w| worker_status(w.status))
            .collect();
        self.session.inbox.workers(rows, summary);
    }

    fn on_gpu_telemetry(&self, event: &GpuTelemetryV2) {
        // The gate makes the release check atomic with the inbox writes
        // below: a callback descheduled after the check cannot resume into a
        // released session, because release itself holds this gate.
        let _gate = self
            .write_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !self.is_rendering() {
            return;
        }
        let blocks = event
            .gpus
            .iter()
            .map(|gpu| GpuBlock {
                key: format!("{}|{}", gpu.endpoint, gpu.gpu_uuid),
                endpoint: endpoint_display(&gpu.endpoint),
                gpu_index: gpu.gpu_index,
                model: gpu.model.clone(),
                rows: gpu
                    .metrics
                    .iter()
                    .map(|m| GpuMetricRow {
                        tag: m.tag.clone(),
                        label: format!("{} ({})", m.name, m.unit),
                        values: [m.current, m.avg, m.min, m.max, m.p99, m.p90, m.p50, m.std],
                    })
                    .collect(),
            })
            .collect();
        self.session.inbox.telemetry(blocks);
    }

    fn on_memory_inventory(&self, event: &MemoryInventoryV2) {
        // The gate makes the release check atomic with the inbox writes
        // below: a callback descheduled after the check cannot resume into a
        // released session, because release itself holds this gate.
        let _gate = self
            .write_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !self.is_rendering() {
            return;
        }
        self.session
            .inbox
            .memory_inventory(memory_frame(event, self.artifact_dir.as_deref()));
    }

    fn on_adaptive_window(&self, event: &AdaptiveWindowV2) {
        // The gate makes the release check atomic with the inbox writes
        // below: a callback descheduled after the check cannot resume into a
        // released session, because release itself holds this gate.
        let _gate = self
            .write_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !self.is_rendering() {
            return;
        }
        if let Some(line) = adaptive_outcome_line(event) {
            self.adaptive_outcomes
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(line);
        }
        self.session
            .inbox
            .adaptive_window(measurement_window(event));
    }

    fn on_control_result(&self, event: &ControlResultV2) {
        // The gate makes the release check atomic with the inbox writes
        // below: a callback descheduled after the check cannot resume into a
        // released session, because release itself holds this gate.
        let _gate = self
            .write_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !self.is_rendering() {
            return;
        }
        if matches!(event.command, ControlCommandV2::EnableLiveGpuTelemetry)
            && matches!(event.outcome, ControlOutcomeV2::Rejected)
        {
            self.session
                .inbox
                .telemetry_unavailable(telemetry_unavailable_reason(event.reason));
        }
    }

    fn on_cancel_pending(&self) {
        // The gate makes the release check atomic with the inbox writes
        // below: a callback descheduled after the check cannot resume into a
        // released session, because release itself holds this gate.
        let _gate = self
            .write_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !self.is_rendering() {
            return;
        }
        self.session.inbox.cancel_requested();
    }

    fn on_force(&self) {}

    fn on_stderr(&self, bytes: &[u8]) {
        // The gate makes the release check atomic with the inbox writes
        // below: a callback descheduled after the check cannot resume into a
        // released session, because release itself holds this gate.
        let _gate = self
            .write_gate
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !self.is_rendering() {
            return;
        }
        let mut tail = self
            .stderr_tail
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        tail.extend_from_slice(bytes);
        let complete: Vec<u8> = match tail.iter().rposition(|b| *b == b'\n') {
            Some(last_newline) => tail.drain(..=last_newline).collect(),
            // A runaway unterminated line is shown as is rather than buffered forever.
            None if tail.len() > STDERR_TAIL_LIMIT => std::mem::take(&mut *tail),
            None => return,
        };
        drop(tail);
        for record in parse_log_lines(&String::from_utf8_lossy(&complete)) {
            self.session.inbox.log(record);
        }
    }

    fn finish(&self, _success: bool) {
        self.session.inbox.run_finished();
        self.release_terminal();
    }

    fn release(&self) {
        self.release_terminal();
    }

    fn take_control_command(&self) -> Option<ControlCommandV2> {
        self.session
            .controls
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop_front()
    }
}

#[cfg(test)]
mod tests {
    use super::{adaptive_outcome_line, endpoint_display, strip_ansi};
    use aiperf_core::protocol::runner_v2::event::{
        AdaptiveControllerPhaseV2, AdaptiveOutcomeV2, AdaptiveVerdictV2, AdaptiveWindowV2,
        RunEventKindV2,
    };

    fn terminal_adaptive_window() -> AdaptiveWindowV2 {
        AdaptiveWindowV2 {
            protocol_version: 2,
            event: RunEventKindV2::AdaptiveWindow,
            sequence: 0,
            benchmark_id: "benchmark".to_owned(),
            phase_index: Some(0),
            phase_name: "profiling".to_owned(),
            iteration: 0,
            controller_phase: AdaptiveControllerPhaseV2::Complete,
            window_start_ns: 0,
            window_end_ns: 1,
            elapsed_s: 1.0,
            control_variable: "concurrency".to_owned(),
            control_value: 13.0,
            next_control_value: None,
            verdict: AdaptiveVerdictV2::Pass,
            rejection_reason: None,
            slas: Vec::new(),
            binding_sla: None,
            completed: 1,
            errors: 0,
            cancelled: 0,
            throughput_rps: None,
            latency_p50_ms: None,
            latency_p95_ms: None,
            latency_p99_ms: None,
            ttft_p95_ms: None,
            itl_p95_ms: None,
            last_passing_value: Some(f64::NAN),
            first_failing_value: Some(f64::INFINITY),
            outcome: Some(AdaptiveOutcomeV2::Completed),
            outcome_reason: Some("sustained".to_owned()),
        }
    }

    /// A child's stderr can carry the terminal format set as well as C0/C1
    /// controls. `char::is_control` is Cc only, so a Cc-only drop arm would
    /// leave a bidi override (Cf) reordering the dashboard line and
    /// U+2028/U+2029 (Zl/Zp) splitting it.
    #[test]
    fn strip_ansi_drops_the_terminal_format_set() {
        assert_eq!(strip_ansi("plain"), "plain");
        assert_eq!(strip_ansi("a\u{1b}[31mred\u{1b}[0mb"), "aredb");
        for character in ['\u{202e}', '\u{2028}', '\u{2029}', '\u{2066}', '\u{200b}'] {
            assert_eq!(
                strip_ansi(&format!("a{character}b")),
                "ab",
                "U+{:04X} must not survive the dashboard strip",
                character as u32
            );
        }
    }

    #[test]
    fn endpoint_display_matches_console_ordinary_and_fallback_identities() {
        assert_eq!(
            endpoint_display("http://<redacted>@node-a:9401/dcgm1/metrics?token=<redacted>"),
            "<redacted>@node-a:9401/dcgm1"
        );
        assert_eq!(
            endpoint_display("http://127.0.0.1:18431#gpu-source-2"),
            "127.0.0.1:18431#gpu-source-2"
        );
    }

    #[test]
    fn adaptive_outcome_uses_placeholders_for_non_finite_boundaries() {
        assert_eq!(
            adaptive_outcome_line(&terminal_adaptive_window()).as_deref(),
            Some(
                "Adaptive scale (profiling): Completed · sustained · last pass concurrency — · first fail —"
            )
        );
    }

    #[test]
    fn adaptive_outcome_preserves_finite_boundary_formatting() {
        let event = AdaptiveWindowV2 {
            last_passing_value: Some(13.0),
            first_failing_value: Some(15.5),
            ..terminal_adaptive_window()
        };
        assert_eq!(
            adaptive_outcome_line(&event).as_deref(),
            Some(
                "Adaptive scale (profiling): Completed · sustained · last pass concurrency 13 · first fail 15.5"
            )
        );
    }
}
