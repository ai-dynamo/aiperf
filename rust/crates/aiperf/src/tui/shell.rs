// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The screen owner: the run page ([`Dashboard`]), the sweep page
//! ([`SweepPage`]) during a sweep or multi-run, and the adaptive page
//! ([`AdaptivePage`]) once an adaptive phase reports a measurement window,
//! with input routed to whichever is shown. `tab` cycles the pages that exist.
//!
//! An evaluation (`aiperf eval run`) shows only the evaluation page
//! ([`EvalPage`]), created by its first event; it has no run page.
//!
//! One shell lives for the whole terminal session. Each sweep run resets the
//! run page (logs, toasts, and cancel state carry over); sweep results
//! accumulate in the sweep page's state and measurement windows in the
//! adaptive page's, so no page loses its history between runs.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;

use crate::tui::adaptive::model::MeasurementWindow;
use crate::tui::adaptive::page::AdaptivePage;
use crate::tui::app::{Dashboard, Effect};
use crate::tui::chrome::footer;
use crate::tui::chrome::toast::Severity;
use crate::tui::eval::model::EvalEvent;
use crate::tui::eval::page::{EvalPage, QuitStep};
use crate::tui::format::grouped_int;
use crate::tui::keymap::{Action, Key};
use crate::tui::model::LogRecord;
use crate::tui::sweep::model::SweepEvent;
use crate::tui::sweep::page::SweepPage;
use crate::tui::sweep::state::SweepState;

/// Which page is shown.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PageId {
    /// The current run's dashboard.
    Run,
    /// The sweep overview.
    Sweep,
    /// The adaptive-scale measurement windows.
    Adaptive,
    /// An evaluation suite.
    Eval,
}

impl PageId {
    /// Footer name for `tab` to this page.
    const fn label(self) -> &'static str {
        match self {
            Self::Run => "Run Details",
            Self::Sweep => "Sweep",
            Self::Adaptive => "Adaptive",
            Self::Eval => "Evaluation",
        }
    }
}

/// Screen state across pages.
#[derive(Debug)]
pub struct Shell {
    title: String,
    run: Dashboard,
    sweep: Option<SweepPage>,
    adaptive: Option<AdaptivePage>,
    eval: Option<EvalPage>,
    page: PageId,
    /// The sweep run in progress (`Run 3 · concurrency=8`), which scopes its
    /// adaptive windows.
    run_scope: Option<String>,
}

impl Shell {
    /// A single-run screen titled `title`.
    #[must_use]
    pub fn new(title: impl Into<String>) -> Self {
        let title = title.into();
        Self {
            run: Dashboard::new(title.clone()),
            title,
            sweep: None,
            adaptive: None,
            eval: None,
            page: PageId::Run,
            run_scope: None,
        }
    }

    /// The adaptive page, once a window arrived.
    #[must_use]
    pub const fn adaptive(&self) -> Option<&AdaptivePage> {
        self.adaptive.as_ref()
    }

    /// Pages that exist, in `tab` order.
    fn pages(&self) -> Vec<PageId> {
        if self.eval.is_some() {
            return vec![PageId::Eval];
        }
        let mut pages = vec![PageId::Run];
        if self.sweep.is_some() {
            pages.push(PageId::Sweep);
        }
        if self.adaptive.is_some() {
            pages.push(PageId::Adaptive);
        }
        pages
    }

    /// The page after `page` in `tab` order.
    fn next_page(&self, page: PageId) -> PageId {
        let pages = self.pages();
        let index = pages.iter().position(|p| *p == page).unwrap_or(0);
        pages[(index + 1) % pages.len()]
    }

    /// Name each page's `tab` target after the set of pages changed.
    fn refresh_page_switches(&mut self) {
        let label = |shell: &Self, page| shell.next_page(page).label();
        let (run, sweep, adaptive) = (
            label(self, PageId::Run),
            label(self, PageId::Sweep),
            label(self, PageId::Adaptive),
        );
        self.run.set_next_page(run);
        if let Some(page) = self.sweep.as_mut() {
            page.set_next_page(sweep);
        }
        if let Some(page) = self.adaptive.as_mut() {
            page.set_next_page(adaptive);
        }
    }

    /// Record a completed adaptive measurement window. The first one opens
    /// the adaptive page from the run page; the sweep page keeps focus (its
    /// footer names the new page).
    pub fn on_adaptive_window(&mut self, window: MeasurementWindow) {
        if self.adaptive.is_none() {
            self.adaptive = Some(AdaptivePage::new(self.title.clone(), PageId::Run.label()));
            self.refresh_page_switches();
            if self.page == PageId::Run {
                self.page = PageId::Adaptive;
            }
        }
        if let Some(page) = self.adaptive.as_mut() {
            page.push(self.run_scope.as_deref(), window);
        }
    }

    /// The evaluation page, once an evaluation event arrived.
    #[must_use]
    pub const fn eval(&self) -> Option<&EvalPage> {
        self.eval.as_ref()
    }

    /// Apply an evaluation event observed at monotonic `mono`; the first one
    /// opens the evaluation page and shows it.
    pub fn on_eval_event(&mut self, event: EvalEvent, mono: f64) {
        if self.eval.is_none() {
            self.eval = Some(EvalPage::new(self.title.clone(), mono));
            self.page = PageId::Eval;
        }
        if let Some(page) = self.eval.as_mut() {
            page.apply(event, mono);
        }
    }

    /// Append one log record to the page that shows logs.
    pub fn on_log(&mut self, record: LogRecord) {
        match self.eval.as_mut() {
            Some(page) => page.on_log(record),
            None => self.run.on_log(record),
        }
    }

    /// A cancel arrived from outside the dashboard (SIGINT, signal forwarding):
    /// show it like the first ctrl+c so the next press forces.
    pub fn on_cancel_requested(&mut self, mono: f64) {
        if self.eval.as_ref().is_some_and(|page| !page.is_cancelling()) {
            let _ = self.eval_quit(mono);
        } else if self.eval.is_none() {
            self.run.on_cancel_requested(mono);
        }
    }

    /// The evaluation page's quit: the first cancels gracefully (interrupted
    /// trials are retired and resumable), a repeat stops at once.
    fn eval_quit(&mut self, mono: f64) -> Vec<Effect> {
        let Some(page) = self.eval.as_mut() else {
            return Vec::new();
        };
        match page.quit() {
            QuitStep::Cancel => {
                self.run.notify(
                    Some("Cancelling Evaluation"),
                    "Retiring live trials and their containers; finished trials are kept \
                     and the run resumes with aiperf eval resume. Press ctrl+c again to stop \
                     now (containers may be left for the next run's sweep).",
                    Severity::Warning,
                    mono,
                );
                vec![Effect::Cancel]
            }
            QuitStep::Force => vec![Effect::ForceQuit],
        }
    }

    /// Run an evaluation-page action.
    fn eval_action(&mut self, action: Action, mono: f64) -> Vec<Effect> {
        match action {
            Action::Quit => self.eval_quit(mono),
            Action::CopyLogs => {
                let text = self
                    .eval
                    .as_ref()
                    .map(EvalPage::logs_text)
                    .unwrap_or_default();
                if text.is_empty() {
                    self.run
                        .notify(None, "No logs to copy", Severity::Warning, mono);
                    return Vec::new();
                }
                let count = grouped_int(text.chars().count() as u64);
                self.run.notify(
                    Some("Logs Copied"),
                    format!("Copied {count} characters to clipboard"),
                    Severity::Information,
                    mono,
                );
                vec![Effect::CopyToClipboard(text)]
            }
            Action::Screenshot => vec![Effect::Screenshot],
            Action::SwitchPage => vec![Effect::SwitchPage],
            action => {
                if let Some(page) = self.eval.as_mut() {
                    page.layout_action(action);
                }
                Vec::new()
            }
        }
    }

    /// The run page.
    pub fn run_mut(&mut self) -> &mut Dashboard {
        &mut self.run
    }

    /// The sweep page, once a plan arrived.
    #[must_use]
    pub const fn sweep(&self) -> Option<&SweepPage> {
        self.sweep.as_ref()
    }

    /// The page shown.
    #[must_use]
    pub const fn page(&self) -> PageId {
        self.page
    }

    /// Show a toast on whichever page is shown.
    pub fn notify(
        &mut self,
        title: Option<&str>,
        message: impl Into<String>,
        severity: Severity,
        mono: f64,
    ) {
        self.run.notify(title, message, severity, mono);
    }

    /// Apply a sweep lifecycle event observed at monotonic `mono`.
    pub fn on_sweep_event(&mut self, event: SweepEvent, mono: f64) {
        match event {
            SweepEvent::Plan(plan) => {
                self.sweep = Some(SweepPage::new(
                    self.title.clone(),
                    SweepState::new(plan, mono),
                ));
                self.refresh_page_switches();
                self.page = PageId::Sweep;
            }
            SweepEvent::RunStarted(start) => {
                let Some(sweep) = self.sweep.as_mut() else {
                    return;
                };
                sweep.apply(SweepEvent::RunStarted(start), mono);
                let state = sweep.state();
                let label = state
                    .plan
                    .cells
                    .get(start.cell)
                    .map_or("", |c| c.label.as_str());
                let mut title = format!(
                    "{} · Run {} of {} · {label}",
                    self.title,
                    state.completed_runs() + 1,
                    state.total_label()
                );
                if state.plan.trials > 1 {
                    title.push_str(&format!(" · trial {}", start.trial + 1));
                }
                let mut scope = format!("Run {} · {label}", state.completed_runs() + 1);
                if state.plan.trials > 1 {
                    scope.push_str(&format!(" · trial {}", start.trial + 1));
                }
                self.run_scope = Some(scope);
                self.run.reset_for_next_run(title);
                self.run
                    .set_live_telemetry_active(start.is_realtime_dashboard_mode);
            }
            SweepEvent::Cooldown(seconds) => {
                let Some(sweep) = self.sweep.as_mut() else {
                    return;
                };
                sweep.apply(SweepEvent::Cooldown(seconds), mono);
                // The run page still shows the finished run; say what is next.
                let state = sweep.state();
                self.run.set_title(format!(
                    "{} · Cooldown {seconds:.0}s before run {} of {}",
                    self.title,
                    state.completed_runs() + 1,
                    state.total_label()
                ));
            }
            event => {
                if let Some(sweep) = self.sweep.as_mut() {
                    sweep.apply(event, mono);
                }
            }
        }
    }

    fn switch_page(&mut self) {
        self.page = self.next_page(self.page);
    }

    /// Run a sweep- or adaptive-page action.
    fn page_action(&mut self, action: Action, mono: f64) -> Vec<Effect> {
        match action {
            Action::CycleLatency => {
                if let Some(sweep) = self.sweep.as_mut() {
                    sweep.cycle_latency();
                }
                Vec::new()
            }
            Action::CycleSla => {
                if let Some(adaptive) = self.adaptive.as_mut() {
                    adaptive.cycle_sla();
                }
                Vec::new()
            }
            // Quit and screenshots behave the same on every page.
            action => self.run.run(action, mono),
        }
    }

    /// Keep host effects; perform page switches here.
    fn route(&mut self, effects: Vec<Effect>) -> Vec<Effect> {
        effects
            .into_iter()
            .filter(|effect| {
                if *effect == Effect::SwitchPage {
                    self.switch_page();
                    false
                } else {
                    true
                }
            })
            .collect::<Vec<_>>()
    }

    /// Handle a key press.
    pub fn on_key(&mut self, key: Key, mono: f64) -> Vec<Effect> {
        if self.page == PageId::Eval {
            let action = self.eval.as_ref().and_then(|page| page.action_for(key));
            let effects = action.map_or_else(Vec::new, |action| self.eval_action(action, mono));
            return self.route(effects);
        }
        let action = match self.page {
            PageId::Sweep => self.sweep.as_ref().map(|page| page.action_for(key)),
            PageId::Adaptive => self.adaptive.as_ref().map(|page| page.action_for(key)),
            PageId::Run | PageId::Eval => None,
        };
        let effects = match action {
            Some(Some(action)) => self.page_action(action, mono),
            Some(None) => Vec::new(),
            None => self.run.on_key(key, mono),
        };
        self.route(effects)
    }

    /// Handle a left click on a screen of `area`.
    pub fn on_click(
        &mut self,
        area: Rect,
        x: u16,
        y: u16,
        is_chained: bool,
        mono: f64,
    ) -> Vec<Effect> {
        let is_footer = area.height >= 3 && y == area.bottom() - 1;
        let footer_row = Rect::new(area.x, y, area.width, 1);
        if let (PageId::Eval, Some(page)) = (self.page, self.eval.as_mut()) {
            let action = if is_footer {
                footer::action_at(footer_row, x, page.bindings())
            } else {
                if is_chained && let Some(panel) = page.panel_at(area, x, y) {
                    page.toggle(panel);
                }
                None
            };
            let effects = action.map_or_else(Vec::new, |action| self.eval_action(action, mono));
            return self.route(effects);
        }
        let footer_action = match (self.page, &self.sweep, &self.adaptive) {
            (PageId::Sweep, Some(page), _) => {
                Some(footer::action_at(footer_row, x, page.bindings()))
            }
            (PageId::Adaptive, _, Some(page)) => {
                Some(footer::action_at(footer_row, x, page.bindings()))
            }
            _ => None,
        };
        let effects = match footer_action {
            None => self.run.on_click(area, x, y, is_chained, mono),
            Some(action) if is_footer => {
                action.map_or_else(Vec::new, |action| self.page_action(action, mono))
            }
            Some(_) => {
                if is_chained {
                    match (self.page, self.sweep.as_mut(), self.adaptive.as_mut()) {
                        (PageId::Sweep, Some(page), _) => {
                            if let Some(panel) = page.panel_at(area, x, y) {
                                page.toggle(panel);
                            }
                        }
                        (PageId::Adaptive, _, Some(page)) => {
                            if let Some(panel) = page.panel_at(area, x, y) {
                                page.toggle(panel);
                            }
                        }
                        _ => {}
                    }
                }
                Vec::new()
            }
        };
        self.route(effects)
    }

    /// Scroll the panel under `(x, y)` on the shown page.
    pub fn scroll_at(&mut self, area: Rect, x: u16, y: u16, dx: isize, dy: isize) {
        if let (PageId::Eval, Some(page)) = (self.page, self.eval.as_mut()) {
            page.scroll_at(area, x, y, dx, dy);
            return;
        }
        match (self.page, self.sweep.as_mut(), self.adaptive.as_mut()) {
            (PageId::Sweep, Some(page), _) => page.scroll_at(area, x, y, dx, dy),
            (PageId::Adaptive, _, Some(page)) => page.scroll_at(area, x, y, dx, dy),
            _ => self.run.scroll_at(area, x, y, dx, dy),
        }
    }

    /// Draw the shown page into `buf` over `area`.
    pub fn render(&mut self, area: Rect, buf: &mut Buffer, now_ns: i64, mono: f64) {
        if let (PageId::Eval, Some(page)) = (self.page, self.eval.as_mut()) {
            page.render(area, buf, mono);
            self.run.render_toasts(area, buf, mono);
            return;
        }
        match (self.page, self.sweep.as_mut(), self.adaptive.as_mut()) {
            (PageId::Sweep, Some(page), _) => {
                page.render(area, buf, mono);
                self.run.render_toasts(area, buf, mono);
            }
            (PageId::Adaptive, _, Some(page)) => {
                page.render(area, buf, mono);
                self.run.render_toasts(area, buf, mono);
            }
            _ => self.run.render(area, buf, now_ns, mono),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::sweep::model::RunStart;
    use crate::tui::sweep::state::tests::plan;

    const AREA: Rect = Rect::new(0, 0, 200, 50);

    fn screen(shell: &mut Shell) -> Vec<String> {
        let mut buf = Buffer::empty(AREA);
        shell.render(AREA, &mut buf, 0, 0.0);
        (0..AREA.height)
            .map(|y| (0..AREA.width).map(|x| buf[(x, y)].symbol()).collect())
            .collect()
    }

    #[test]
    fn the_first_window_opens_the_adaptive_page_and_tab_cycles_every_page() {
        use crate::tui::adaptive::model::Verdict;
        use crate::tui::adaptive::state::tests::window;
        let mut shell = Shell::new("NVIDIA AIPerf");
        shell.on_adaptive_window(window(0, 1.0, Verdict::Pass, 40.0));
        assert_eq!(shell.page(), PageId::Adaptive);
        let footer = screen(&mut shell)[AREA.height as usize - 1].clone();
        assert!(
            footer.contains("tab Run Details") && footer.contains("s Next SLA"),
            "{footer}"
        );
        shell.on_key(Key::Tab, 0.0);
        assert_eq!(shell.page(), PageId::Run);
        assert!(screen(&mut shell)[AREA.height as usize - 1].contains("tab Adaptive"));
        // A sweep joins the cycle: Run -> Sweep -> Adaptive -> Run.
        shell.on_sweep_event(SweepEvent::Plan(plan(2, 1)), 0.0);
        // Windows arriving while the sweep page is shown leave it in focus.
        shell.on_adaptive_window(window(2, 4.0, Verdict::Pass, 40.0));
        assert_eq!(shell.page(), PageId::Sweep);
        assert!(screen(&mut shell)[AREA.height as usize - 1].contains("tab Adaptive"));
        shell.on_key(Key::Tab, 0.0);
        assert_eq!(shell.page(), PageId::Adaptive);
        shell.on_key(Key::Tab, 0.0);
        assert_eq!(shell.page(), PageId::Run);
        assert!(screen(&mut shell)[AREA.height as usize - 1].contains("tab Sweep"));
        // Later windows land on the existing page without stealing focus.
        shell.on_adaptive_window(window(1, 4.0, Verdict::Fail, 140.0));
        assert_eq!(shell.page(), PageId::Run);
        assert_eq!(
            shell
                .adaptive()
                .and_then(|a| a.state().current())
                .map(|p| p.windows.len()),
            Some(3)
        );
        // A sweep run scopes its own windows: they never join the earlier run's.
        shell.on_sweep_event(
            SweepEvent::RunStarted(RunStart {
                cell: 1,
                trial: 0,
                is_realtime_dashboard_mode: false,
            }),
            1.0,
        );
        shell.on_adaptive_window(window(0, 1.0, Verdict::Pass, 40.0));
        let current = shell
            .adaptive()
            .and_then(|a| a.state().current())
            .expect("a phase");
        assert_eq!(current.windows.len(), 1);
        assert_eq!(current.title(), "Run 1 · concurrency=2 · profiling");
    }

    #[test]
    fn a_plan_opens_the_sweep_page_and_tab_switches_pages() {
        let mut shell = Shell::new("NVIDIA AIPerf");
        assert_eq!(shell.page(), PageId::Run);
        // Without a sweep, tab does nothing.
        assert!(shell.on_key(Key::Tab, 0.0).is_empty());
        assert_eq!(shell.page(), PageId::Run);
        shell.on_sweep_event(SweepEvent::Plan(plan(3, 2)), 0.0);
        assert_eq!(shell.page(), PageId::Sweep);
        assert!(screen(&mut shell)[AREA.height as usize - 1].contains("Run Details"));
        assert!(shell.on_key(Key::Tab, 0.0).is_empty());
        assert_eq!(shell.page(), PageId::Run);
        assert!(screen(&mut shell)[AREA.height as usize - 1].contains("tab Sweep"));
        shell.on_key(Key::Tab, 0.0);
        assert_eq!(shell.page(), PageId::Sweep);
    }

    #[test]
    fn each_run_resets_the_run_page_under_a_run_title() {
        let mut shell = Shell::new("NVIDIA AIPerf");
        shell.on_sweep_event(SweepEvent::Plan(plan(3, 2)), 0.0);
        shell.on_sweep_event(
            SweepEvent::RunStarted(RunStart {
                cell: 1,
                trial: 0,
                is_realtime_dashboard_mode: false,
            }),
            1.0,
        );
        shell.on_key(Key::Tab, 1.0);
        let top = screen(&mut shell)[0].clone();
        assert!(
            top.contains("Run 1 of 6 · concurrency=2 · trial 1"),
            "{top}"
        );
    }

    #[test]
    fn a_cooldown_retitles_the_run_page_with_the_next_run() {
        let mut shell = Shell::new("NVIDIA AIPerf");
        shell.on_sweep_event(SweepEvent::Plan(plan(3, 1)), 0.0);
        shell.on_sweep_event(
            SweepEvent::RunStarted(RunStart {
                cell: 0,
                trial: 0,
                is_realtime_dashboard_mode: false,
            }),
            1.0,
        );
        shell.on_sweep_event(SweepEvent::Cooldown(5.0), 2.0);
        shell.on_key(Key::Tab, 2.0);
        let top = screen(&mut shell)[0].clone();
        assert!(top.contains("Cooldown 5s before run"), "{top}");
    }

    #[test]
    fn quit_on_the_sweep_page_cancels_like_the_run_page() {
        let mut shell = Shell::new("t");
        shell.on_sweep_event(SweepEvent::Plan(plan(2, 1)), 0.0);
        assert_eq!(shell.on_key(Key::CtrlC, 0.0), vec![Effect::Cancel]);
        assert_eq!(shell.on_key(Key::CtrlC, 0.1), vec![Effect::ForceQuit]);
        assert_eq!(shell.on_key(Key::CtrlS, 0.2), vec![Effect::Screenshot]);
    }

    #[test]
    fn sweep_footer_clicks_run_their_binding() {
        let mut shell = Shell::new("t");
        shell.on_sweep_event(SweepEvent::Plan(plan(2, 1)), 0.0);
        let footer = screen(&mut shell)[AREA.height as usize - 1].clone();
        let byte = footer.find("Latency Axis").expect("binding shown");
        let x = u16::try_from(footer[..byte].chars().count()).expect("fits");
        shell.on_click(AREA, x, AREA.bottom() - 1, false, 0.0);
        assert_eq!(shell.sweep().map(|s| s.view().latency), Some(2));
        let byte = footer.find("Run Details").expect("binding shown");
        let x = u16::try_from(footer[..byte].chars().count()).expect("fits");
        shell.on_click(AREA, x, AREA.bottom() - 1, false, 0.0);
        assert_eq!(shell.page(), PageId::Run);
    }
}
