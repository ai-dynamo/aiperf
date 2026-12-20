// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The sweep page: header, panels, and footer.
//!
//! Layout: progress, best configurations, and run history stacked on the left
//! (`2fr`), the chart on the right (`3fr`), and the results table across the
//! bottom, sized to its rows. A double click maximizes a panel, like the run
//! page.

use ratatui::buffer::Buffer;
use ratatui::layout::{Position, Rect};

use super::model::SweepEvent;
use super::panels::best::BestPanel;
use super::panels::chart::ChartPanel;
use super::panels::history::HistoryPanel;
use super::panels::progress::ProgressPanel;
use super::panels::results::ResultsPanel;
use super::state::SweepState;
use super::{SweepContext, SweepPanel, SweepPanelId, SweepView};
use crate::tui::chrome::footer;
use crate::tui::chrome::header::{Header, HeaderProgress};
use crate::tui::keymap::{Action, Binding, Key, action_for, sweep_bindings};
use crate::tui::layout::{Dim, resolve};
use crate::tui::style::BACKGROUND;
use crate::tui::text::Painter;
use crate::tui::widgets::frame::frame;

/// Rows the Best Configurations panel needs: one per headline, the frontier, borders.
const BEST_HEIGHT: u16 = 8;

/// Fewest rows left for the results table (border, header, and three rows).
const MIN_RESULTS_HEIGHT: u16 = 6;

/// Fewest rows worth giving Run History (border, header, and three runs).
const MIN_HISTORY_HEIGHT: u16 = 6;

/// Sweep Progress rows before its trial strip: borders and the stats grid.
const PROGRESS_GRID_HEIGHT: u16 = 9;

/// Sweep page state.
#[derive(Debug)]
pub struct SweepPage {
    state: SweepState,
    view: SweepView,
    header: Header,
    bindings: Vec<Binding>,
    progress: ProgressPanel,
    best: BestPanel,
    chart: ChartPanel,
    history: HistoryPanel,
    results: ResultsPanel,
    maximized: Option<SweepPanelId>,
}

impl SweepPage {
    /// A page for `state` titled `title`.
    #[must_use]
    pub fn new(title: impl Into<String>, state: SweepState) -> Self {
        Self {
            state,
            view: SweepView::default(),
            header: Header::new(title),
            bindings: sweep_bindings("Run Details"),
            progress: ProgressPanel,
            best: BestPanel,
            chart: ChartPanel,
            history: HistoryPanel::default(),
            results: ResultsPanel::default(),
            maximized: None,
        }
    }

    /// The sweep state.
    #[must_use]
    pub const fn state(&self) -> &SweepState {
        &self.state
    }

    /// Apply a sweep event observed at monotonic `mono`.
    pub fn apply(&mut self, event: SweepEvent, mono: f64) {
        self.state.apply(event, mono);
    }

    /// Name the page `tab` switches to.
    pub fn set_next_page(&mut self, next_page: &'static str) {
        self.bindings = sweep_bindings(next_page);
    }

    /// The page's key bindings (also its footer).
    #[must_use]
    pub fn bindings(&self) -> &[Binding] {
        &self.bindings
    }

    /// The action `key` triggers on this page.
    #[must_use]
    pub fn action_for(&self, key: Key) -> Option<Action> {
        action_for(self.bindings(), key)
    }

    /// Cycle the chart's latency axis.
    pub fn cycle_latency(&mut self) {
        self.view.cycle_latency();
    }

    /// Current view choices.
    #[must_use]
    pub const fn view(&self) -> SweepView {
        self.view
    }

    /// Currently maximized panel.
    #[must_use]
    pub const fn maximized(&self) -> Option<SweepPanelId> {
        self.maximized
    }

    /// Toggle a panel's maximized state.
    pub fn toggle(&mut self, panel: SweepPanelId) {
        self.maximized = if self.maximized == Some(panel) {
            None
        } else {
            Some(panel)
        };
    }

    fn panel_mut(&mut self, id: SweepPanelId) -> &mut dyn SweepPanel {
        match id {
            SweepPanelId::Progress => &mut self.progress,
            SweepPanelId::Best => &mut self.best,
            SweepPanelId::Chart => &mut self.chart,
            SweepPanelId::History => &mut self.history,
            SweepPanelId::Results => &mut self.results,
        }
    }

    /// Panel rectangles for a screen of `area`.
    #[must_use]
    pub fn panel_rects(&self, area: Rect) -> Vec<(SweepPanelId, Rect)> {
        if area.height < 3 {
            return Vec::new();
        }
        let body = Rect::new(area.x, area.y + 1, area.width, area.height - 2);
        if let Some(panel) = self.maximized {
            return vec![(panel, body)];
        }
        // Results fit their rows (border + header + one per cell) up to half
        // the body; the chart row takes the rest.
        let cells = u16::try_from(self.state.cells.len()).unwrap_or(u16::MAX);
        let results_h = cells.saturating_add(3).clamp(
            MIN_RESULTS_HEIGHT,
            (body.height / 2).max(MIN_RESULTS_HEIGHT),
        );
        let top = body
            .height
            .saturating_sub(results_h)
            .max((BEST_HEIGHT + PROGRESS_GRID_HEIGHT).min(body.height));
        let cols = resolve(body.width, &[Dim::fr(2), Dim::fr(3)]);
        let left = Rect::new(body.x + cols[0].0, body.y, cols[0].1, top);
        // Progress fits its grid, a gap, and the trial strip; Best is fixed;
        // Run History takes what remains (none on short screens).
        let best_h = BEST_HEIGHT.min(top / 2);
        let progress_h = PROGRESS_GRID_HEIGHT
            .saturating_add(1)
            .saturating_add(cells)
            .min(top - best_h);
        let history_h = top - best_h - progress_h;
        let history_h = if history_h < MIN_HISTORY_HEIGHT {
            0
        } else {
            history_h
        };
        let progress_h = top - best_h - history_h;
        let mut rects = vec![
            (
                SweepPanelId::Progress,
                Rect::new(left.x, left.y, left.width, progress_h),
            ),
            (
                SweepPanelId::Best,
                Rect::new(left.x, left.y + progress_h, left.width, best_h),
            ),
        ];
        if history_h > 0 {
            rects.push((
                SweepPanelId::History,
                Rect::new(left.x, left.y + progress_h + best_h, left.width, history_h),
            ));
        }
        rects.extend([
            (
                SweepPanelId::Chart,
                Rect::new(body.x + cols[1].0, body.y, cols[1].1, top),
            ),
            (
                SweepPanelId::Results,
                Rect::new(body.x, body.y + top, body.width, body.height - top),
            ),
        ]);
        rects
    }

    /// The panel under `(x, y)`.
    #[must_use]
    pub fn panel_at(&self, area: Rect, x: u16, y: u16) -> Option<SweepPanelId> {
        self.panel_rects(area)
            .into_iter()
            .find(|(_, r)| r.contains(Position { x, y }))
            .map(|(id, _)| id)
    }

    /// Scroll the panel under `(x, y)`.
    pub fn scroll_at(&mut self, area: Rect, x: u16, y: u16, dx: isize, dy: isize) {
        if let Some(panel) = self.panel_at(area, x, y) {
            self.panel_mut(panel).scroll(dx, dy);
        }
    }

    /// Draw the page into `buf` over `area`.
    pub fn render(&mut self, area: Rect, buf: &mut Buffer, mono: f64) {
        let mut painter = Painter::new(buf, area);
        painter.fill(area, None, BACKGROUND);
        if area.height < 3 || area.width < 4 {
            return;
        }
        self.header.set_progress(Some(HeaderProgress {
            name: "Sweep",
            percent: self.state.fraction() * 100.0,
        }));
        self.header
            .render(&mut painter, Rect::new(area.x, area.y, area.width, 1));
        footer::render(
            &mut painter,
            Rect::new(area.x, area.bottom() - 1, area.width, 1),
            &self.bindings,
        );
        let (state, view) = (&self.state, self.view);
        let cx = SweepContext { state, view, mono };
        for (id, rect) in self.panel_rects(area) {
            if rect.width < 2 || rect.height < 2 {
                continue;
            }
            let panel: &mut dyn SweepPanel = match id {
                SweepPanelId::Progress => &mut self.progress,
                SweepPanelId::Best => &mut self.best,
                SweepPanelId::Chart => &mut self.chart,
                SweepPanelId::History => &mut self.history,
                SweepPanelId::Results => &mut self.results,
            };
            let inner = frame(&mut painter, rect, &panel.title(&cx));
            panel.render(&cx, &mut painter.sub(inner), inner);
        }
    }
}
