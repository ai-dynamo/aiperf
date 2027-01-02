// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The dashboard shell: panel registry, layout, view state, and input dispatch.
//!
//! Ports `AIPerfTextualApp`: it forwards live data to the owning panel and
//! chrome, maps keys through [`aiperf::tui::keymap`], and lays panels out with
//! Textual's `fr` arithmetic. Panel behavior lives in [`aiperf::tui::panels`].
//! Time is injected:
//! `now_ns` is wall-clock UNIX nanoseconds and `mono` is monotonic seconds.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;

use crate::tui::chrome::footer;
use crate::tui::chrome::header::Header;
use crate::tui::chrome::toast::{Severity, Toasts};
use crate::tui::format::grouped_int;
use crate::tui::keymap::{Action, BINDINGS, Binding, Key, action_for, page_switch};
use crate::tui::layout::{Dim, resolve};
use crate::tui::model::{
    GpuBlock, LogRecord, MemoryFrame, MetricRow, PhaseKind, PhaseStats, WorkerRow, WorkerStatus,
};
use crate::tui::panels::logs::LogsPanel;
use crate::tui::panels::memory::MemoryPanel;
use crate::tui::panels::metrics::MetricsPanel;
use crate::tui::panels::progress::ProgressPanel;
use crate::tui::panels::telemetry::TelemetryPanel;
use crate::tui::panels::workers::WorkersPanel;
use crate::tui::panels::{Panel, PanelId, RenderContext};
use crate::tui::style::BACKGROUND;
use crate::tui::text::Painter;
use crate::tui::widgets::frame::frame;

/// Something the host must do in response to input.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Effect {
    /// Request graceful cancellation of the benchmark.
    Cancel,
    /// Force-stop after a second Ctrl+C.
    ForceQuit,
    /// Switch GPU telemetry to live publication.
    EnableLiveGpuTelemetry,
    /// Copy text to the system clipboard (OSC 52).
    CopyToClipboard(String),
    /// Save a screenshot of the current screen.
    Screenshot,
    /// Switch between the run and sweep pages (handled by the shell).
    SwitchPage,
}

/// Overview layout: the dashboard row (`3fr`, min 14) above the logs (`2fr`, max 16).
const DASHBOARD_ROW: Dim = Dim::Fr {
    weight: 3,
    min: Some(14),
    max: None,
};
const LOGS_ROW: Dim = Dim::Fr {
    weight: 2,
    min: None,
    max: Some(16),
};

/// Full dashboard state.
#[derive(Debug)]
pub struct Dashboard {
    header: Header,
    progress: ProgressPanel,
    metrics: MetricsPanel,
    workers: WorkersPanel,
    telemetry: TelemetryPanel,
    memory: MemoryPanel,
    has_memory_announced: bool,
    logs: LogsPanel,
    toasts: Toasts,
    maximized: Option<PanelId>,
    is_logs_hidden: bool,
    has_result_data: bool,
    is_cancel_requested: bool,
    bindings: Vec<Binding>,
}

impl Dashboard {
    /// A new dashboard with the log viewer maximized until data arrives.
    #[must_use]
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            header: Header::new(title),
            progress: ProgressPanel::default(),
            metrics: MetricsPanel::default(),
            workers: WorkersPanel::default(),
            telemetry: TelemetryPanel::default(),
            memory: MemoryPanel::default(),
            has_memory_announced: false,
            logs: LogsPanel::default(),
            toasts: Toasts::default(),
            maximized: Some(PanelId::Logs),
            is_logs_hidden: false,
            has_result_data: false,
            is_cancel_requested: false,
            bindings: BINDINGS.to_vec(),
        }
    }

    /// Add (or rename) the `tab` binding to the page named `next_page`.
    pub fn set_next_page(&mut self, next_page: &'static str) {
        self.bindings.retain(|b| b.action != Action::SwitchPage);
        self.bindings.push(page_switch(next_page));
    }

    /// Retitle the header (a sweep's cooldown between runs).
    pub fn set_title(&mut self, title: impl Into<String>) {
        self.header.set_title(title);
    }

    /// Start over for the next run of a sweep under `title`, keeping the logs,
    /// toasts, cancel state, and bindings that span runs.
    pub fn reset_for_next_run(&mut self, title: impl Into<String>) {
        let mut next = Self::new(title);
        std::mem::swap(&mut next.logs, &mut self.logs);
        std::mem::swap(&mut next.toasts, &mut self.toasts);
        std::mem::swap(&mut next.bindings, &mut self.bindings);
        if self.is_cancel_requested {
            next.is_cancel_requested = true;
            next.progress.set_cancelling(true);
        }
        *self = next;
    }

    fn panel_mut(&mut self, id: PanelId) -> &mut dyn Panel {
        match id {
            PanelId::Progress => &mut self.progress,
            PanelId::Metrics => &mut self.metrics,
            PanelId::Workers => &mut self.workers,
            PanelId::Telemetry => &mut self.telemetry,
            PanelId::Logs => &mut self.logs,
            PanelId::Memory => &mut self.memory,
        }
    }

    // ---- live data -------------------------------------------------------

    fn on_first_result_data(&mut self) {
        if !self.has_result_data {
            self.has_result_data = true;
            self.maximized = None;
            self.logs.follow();
        }
    }

    /// Phase progress for warmup or profiling.
    pub fn on_phase_progress(&mut self, kind: PhaseKind, stats: PhaseStats, now_ns: i64) {
        self.on_first_result_data();
        match kind {
            PhaseKind::Warmup => {
                self.header.on_warmup_progress(&stats, now_ns);
                self.progress.on_warmup_progress(stats, now_ns);
            }
            PhaseKind::Profiling => {
                self.header.on_profiling_progress(&stats, now_ns);
                self.progress.on_profiling_progress(stats, now_ns);
            }
        }
    }

    /// Records progress.
    pub fn on_records_progress(&mut self, stats: PhaseStats, now_ns: i64) {
        self.header
            .on_records_progress(stats.records_progress_percent(), self.progress.profiling());
        self.progress.on_records_progress(stats, now_ns);
    }

    /// Replace the real-time metric rows (already filtered by the caller).
    pub fn on_realtime_metrics(&mut self, rows: Vec<MetricRow>) {
        self.metrics.on_realtime_metrics(rows);
    }

    /// Upsert one worker row.
    pub fn on_worker_update(&mut self, worker: WorkerRow) {
        self.workers.on_worker_update(worker);
    }

    /// Replace the per-status worker counts.
    pub fn on_worker_status_summary(&mut self, statuses: impl IntoIterator<Item = WorkerStatus>) {
        self.workers.on_worker_status_summary(statuses);
    }

    /// Live GPU telemetry blocks.
    pub fn on_gpu_telemetry(&mut self, blocks: Vec<GpuBlock>) {
        self.telemetry.on_gpu_telemetry(blocks);
    }

    /// Replace the inventory without merging scopes or changing the current view.
    pub fn on_memory_inventory(&mut self, frame: MemoryFrame, mono: f64) {
        self.memory.on_memory_inventory(frame);
        if !self.has_memory_announced {
            self.has_memory_announced = true;
            self.notify(
                None,
                "Memory diagnostics are arriving — press 7 to view",
                Severity::Information,
                mono,
            );
        }
    }

    /// Retain explicit notice when the bounded inbox could not accept a group.
    pub fn on_memory_reports_dropped(&mut self, count: u64) {
        self.memory.on_reports_dropped(count);
    }

    /// Live telemetry could not be enabled.
    pub fn on_gpu_telemetry_unavailable(&mut self, reason: &str) {
        self.telemetry.on_gpu_telemetry_unavailable(reason);
    }

    /// Set whether this run started in preconfigured realtime-dashboard mode.
    pub fn set_live_telemetry_active(&mut self, is_active: bool) {
        self.telemetry.set_live_telemetry_active(is_active);
    }

    /// Append one log record.
    pub fn on_log(&mut self, record: LogRecord) {
        self.logs.on_log(record);
    }

    /// A cancel arrived from outside the dashboard (SIGINT, signal forwarding):
    /// show it like the first ctrl+c so the next press forces.
    pub fn on_cancel_requested(&mut self, mono: f64) {
        if !self.is_cancel_requested {
            let _ = self.on_quit(mono);
        }
    }

    /// The run finished (cancelled or complete); settle cancelling and telemetry state.
    pub fn on_run_finished(&mut self) {
        self.progress.set_cancelling(false);
        self.telemetry.on_run_finished();
    }

    /// Show a toast.
    pub fn notify(
        &mut self,
        title: Option<&str>,
        message: impl Into<String>,
        severity: Severity,
        mono: f64,
    ) {
        self.toasts.notify(title, message, severity, mono);
    }

    // ---- input -----------------------------------------------------------

    /// Handle a key press.
    pub fn on_key(&mut self, key: Key, mono: f64) -> Vec<Effect> {
        action_for(&self.bindings, key).map_or_else(Vec::new, |action| self.run(action, mono))
    }

    /// Handle a left click at `(x, y)` on a screen of `area`: footer entries
    /// run their binding on every click; a double click on a panel toggles it.
    pub fn on_click(
        &mut self,
        area: Rect,
        x: u16,
        y: u16,
        is_chained: bool,
        mono: f64,
    ) -> Vec<Effect> {
        if area.height >= 3 && y == area.bottom() - 1 {
            let row = Rect::new(area.x, y, area.width, 1);
            return footer::action_at(row, x, &self.bindings)
                .map_or_else(Vec::new, |a| self.run(a, mono));
        }
        match self.panel_at(area, x, y) {
            Some(panel) if is_chained => {
                self.toggle(panel);
                Vec::new()
            }
            _ => Vec::new(),
        }
    }

    /// Perform a bound action (key press or footer click).
    pub fn run(&mut self, action: Action, mono: f64) -> Vec<Effect> {
        match action {
            Action::Quit => self.on_quit(mono),
            Action::Overview => {
                self.maximized = None;
                Vec::new()
            }
            Action::ToggleMaximize(panel) => {
                self.toggle(panel);
                Vec::new()
            }
            Action::ToggleTelemetry => {
                let mut effects = Vec::new();
                if self.telemetry.request_live() {
                    effects.push(Effect::EnableLiveGpuTelemetry);
                }
                self.toggle(PanelId::Telemetry);
                effects
            }
            Action::Restore => {
                self.maximized = None;
                self.is_logs_hidden = false;
                Vec::new()
            }
            Action::Screenshot => vec![Effect::Screenshot],
            Action::ToggleLogs => {
                self.is_logs_hidden = !self.is_logs_hidden;
                Vec::new()
            }
            Action::CopyLogs => self.copy_logs(mono),
            Action::SwitchPage => vec![Effect::SwitchPage],
            Action::CycleLatency | Action::CycleSla | Action::MaximizeEval(_) => Vec::new(),
        }
    }

    /// Toggle a panel's maximized state (keys and double-click).
    pub fn toggle(&mut self, panel: PanelId) {
        self.maximized = if self.maximized == Some(panel) {
            None
        } else {
            Some(panel)
        };
    }

    fn on_quit(&mut self, mono: f64) -> Vec<Effect> {
        // The first press cancels gracefully and keeps the dashboard up.
        if self.is_cancel_requested {
            return vec![Effect::ForceQuit];
        }
        self.is_cancel_requested = true;
        self.progress.set_cancelling(true);
        self.toasts.notify(
            Some("Cancelling Benchmark"),
            "Waiting for in-flight requests to finish. Press ctrl+c again to force quit.",
            Severity::Warning,
            mono,
        );
        vec![Effect::Cancel]
    }

    fn copy_logs(&mut self, mono: f64) -> Vec<Effect> {
        let text = self.logs.plain_text();
        if text.is_empty() {
            self.toasts
                .notify(None, "No logs to copy", Severity::Warning, mono);
            return Vec::new();
        }
        let count = grouped_int(text.chars().count() as u64);
        self.toasts.notify(
            Some("Logs Copied"),
            format!("Copied {count} characters to clipboard"),
            Severity::Information,
            mono,
        );
        vec![Effect::CopyToClipboard(text)]
    }

    /// Scroll one panel by `dx` columns and `dy` rows.
    pub fn scroll_panel(&mut self, panel: PanelId, dx: isize, dy: isize) {
        self.panel_mut(panel).scroll(dx, dy);
    }

    /// Scroll the panel under `(x, y)` on a screen of `area` (mouse wheel).
    pub fn scroll_at(&mut self, area: Rect, x: u16, y: u16, dx: isize, dy: isize) {
        if let Some(panel) = self.panel_at(area, x, y) {
            self.scroll_panel(panel, dx, dy);
        }
    }

    /// Currently maximized panel.
    #[must_use]
    pub const fn maximized(&self) -> Option<PanelId> {
        self.maximized
    }

    /// The panel under `(x, y)` for a screen of `area` (double-click target).
    #[must_use]
    pub fn panel_at(&self, area: Rect, x: u16, y: u16) -> Option<PanelId> {
        self.panel_rects(area)
            .into_iter()
            .find(|(_, r)| r.contains(ratatui::layout::Position { x, y }))
            .map(|(id, _)| id)
    }

    // ---- layout & drawing --------------------------------------------------

    /// Visible panels and their rectangles for a screen of `area`.
    #[must_use]
    pub fn panel_rects(&self, area: Rect) -> Vec<(PanelId, Rect)> {
        if area.height < 3 {
            return Vec::new();
        }
        let body = Rect::new(area.x, area.y + 1, area.width, area.height - 2);
        if let Some(panel) = self.maximized {
            return vec![(panel, body)];
        }
        let mut dims = vec![DASHBOARD_ROW];
        if !self.is_logs_hidden {
            dims.push(LOGS_ROW);
        }
        let rows = resolve(body.height, &dims);
        let dashboard = Rect::new(body.x, body.y + rows[0].0, body.width, rows[0].1);
        let cols = resolve(dashboard.width, &[Dim::fr(1), Dim::fr(2)]);
        let mut rects = vec![
            (
                PanelId::Progress,
                Rect::new(
                    dashboard.x + cols[0].0,
                    dashboard.y,
                    cols[0].1,
                    dashboard.height,
                ),
            ),
            (
                PanelId::Metrics,
                Rect::new(
                    dashboard.x + cols[1].0,
                    dashboard.y,
                    cols[1].1,
                    dashboard.height,
                ),
            ),
        ];
        if let Some(&(offset, height)) = rows.get(1) {
            rects.push((
                PanelId::Logs,
                Rect::new(body.x, body.y + offset, body.width, height),
            ));
        }
        rects
    }

    /// Draw the full screen into `buf` over `area`.
    pub fn render(&mut self, area: Rect, buf: &mut Buffer, now_ns: i64, mono: f64) {
        self.toasts.tick(mono);
        let mut painter = Painter::new(buf, area);
        painter.fill(area, None, BACKGROUND);
        if area.height < 3 || area.width < 4 {
            return;
        }
        self.header
            .render(&mut painter, Rect::new(area.x, area.y, area.width, 1));
        footer::render(
            &mut painter,
            Rect::new(area.x, area.bottom() - 1, area.width, 1),
            &self.bindings,
        );
        for (id, rect) in self.panel_rects(area) {
            if rect.width < 2 || rect.height < 2 {
                continue;
            }
            let inner = frame(&mut painter, rect, id.title());
            let mut cx = RenderContext {
                painter: &mut painter,
                now_ns,
                mono,
            };
            self.panel_mut(id).render(&mut cx, rect, inner);
        }
        self.toasts.render(&mut painter, area);
    }

    /// Draw only the toast rack (pages drawn by others share these toasts).
    pub fn render_toasts(&mut self, area: Rect, buf: &mut Buffer, mono: f64) {
        self.toasts.tick(mono);
        let mut painter = Painter::new(buf, area);
        self.toasts.render(&mut painter, area);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AREA: Rect = Rect::new(0, 0, 200, 50);

    #[test]
    fn memory_is_hidden_until_requested_and_only_the_first_report_announces_it() {
        let mut dashboard = Dashboard::new("t");
        assert!(!dashboard.has_memory_announced);
        assert!(
            dashboard
                .bindings
                .iter()
                .filter(|binding| binding.is_shown)
                .all(|binding| binding.key != Key::Char('7'))
        );
        dashboard.on_key(Key::Char('7'), 0.0);
        assert_eq!(dashboard.maximized(), Some(PanelId::Memory));
        let frame = MemoryFrame {
            worker_group_id: None,
            revision: 1,
            point: crate::tui::model::MemoryInventoryPoint::Admission,
            observed_at_ns: 1_000_000_000,
            coverage: crate::tui::model::MemoryCoverage::default(),
            subjects: vec![],
            omitted_scopes: 0,
            detail_artifact: None,
        };
        dashboard.on_memory_inventory(frame.clone(), 0.0);
        let mut buf = Buffer::empty(AREA);
        dashboard.render(AREA, &mut buf, 1_000_000_000, 0.0);
        let text = |buf: &Buffer| {
            (0..AREA.height)
                .map(|y| {
                    (0..AREA.width)
                        .map(|x| buf[(x, y)].symbol())
                        .collect::<String>()
                })
                .collect::<Vec<_>>()
                .join("\n")
        };
        assert!(text(&buf).contains("press 7 to view"));
        dashboard.on_memory_inventory(frame, 6.0);
        dashboard.render(AREA, &mut buf, 7_000_000_000, 6.0);
        assert!(!text(&buf).contains("press 7 to view"));
        assert_eq!(dashboard.maximized(), Some(PanelId::Memory));
        dashboard.reset_for_next_run("next");
        assert!(!dashboard.has_memory_announced);
    }

    /// Column of `label` on the rendered footer row.
    fn footer_x(dashboard: &mut Dashboard, label: &str) -> u16 {
        let mut buf = Buffer::empty(AREA);
        dashboard.render(AREA, &mut buf, 0, 0.0);
        let y = AREA.bottom() - 1;
        let row: String = (0..AREA.width).map(|x| buf[(x, y)].symbol()).collect();
        let byte = row.find(label).expect("label on the footer");
        row[..byte].chars().count() as u16
    }

    #[test]
    fn footer_click_runs_the_binding_like_its_key() {
        let mut dashboard = Dashboard::new("t");
        let y = AREA.bottom() - 1;
        let x = footer_x(&mut dashboard, "Metrics");
        assert!(dashboard.on_click(AREA, x, y, false, 0.0).is_empty());
        assert_eq!(dashboard.maximized(), Some(PanelId::Metrics));
        let x = footer_x(&mut dashboard, " 3 ");
        dashboard.on_click(AREA, x, y, false, 0.0);
        assert_eq!(dashboard.maximized(), None);

        let x = footer_x(&mut dashboard, "GPU Telemetry");
        assert_eq!(
            dashboard.on_click(AREA, x, y, false, 0.0),
            vec![Effect::EnableLiveGpuTelemetry]
        );
        assert_eq!(dashboard.maximized(), Some(PanelId::Telemetry));
        let x = footer_x(&mut dashboard, "Overview");
        dashboard.on_click(AREA, x, y, false, 0.0);
        assert_eq!(dashboard.maximized(), None);
        // Past the last entry.
        assert!(
            dashboard
                .on_click(AREA, AREA.width - 1, y, false, 0.0)
                .is_empty()
        );
    }

    #[test]
    fn panels_toggle_only_on_double_click() {
        let mut dashboard = Dashboard::new("t");
        dashboard.toggle(PanelId::Logs);
        let (id, rect) = dashboard.panel_rects(AREA)[0];
        dashboard.on_click(AREA, rect.x + 1, rect.y + 1, false, 0.0);
        assert_eq!(dashboard.maximized(), None);
        dashboard.on_click(AREA, rect.x + 1, rect.y + 1, true, 0.0);
        assert_eq!(dashboard.maximized(), Some(id));
    }
}
