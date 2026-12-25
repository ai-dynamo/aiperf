// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The adaptive page: header, panels, and footer.
//!
//! Layout: status above the control-value summary on the left (`2fr`), the
//! measurement-interval chart on the right (`5fr`), and the windows table
//! across the bottom. A double click maximizes a panel.

use ratatui::buffer::Buffer;
use ratatui::layout::{Position, Rect};

use super::model::MeasurementWindow;
use super::panels::chart::ChartPanel;
use super::panels::status::StatusPanel;
use super::panels::values::ValuesPanel;
use super::panels::windows::WindowsPanel;
use super::state::AdaptiveState;
use super::{AdaptiveContext, AdaptivePanel, AdaptivePanelId, AdaptiveView};
use crate::tui::chrome::footer;
use crate::tui::chrome::header::Header;
use crate::tui::keymap::{Action, Binding, Key, action_for, adaptive_bindings};
use crate::tui::layout::{Dim, resolve};
use crate::tui::style::BACKGROUND;
use crate::tui::text::Painter;
use crate::tui::widgets::frame::{center_message, frame};

/// Rows the status panel needs: borders, nine grid rows, and one wrap.
const STATUS_HEIGHT: u16 = 12;

/// Fewest rows for the windows table (border, header, and three windows).
const MIN_WINDOWS_HEIGHT: u16 = 6;

/// Adaptive page state.
#[derive(Debug)]
pub struct AdaptivePage {
    state: AdaptiveState,
    view: AdaptiveView,
    header: Header,
    bindings: Vec<Binding>,
    status: StatusPanel,
    values: ValuesPanel,
    chart: ChartPanel,
    windows: WindowsPanel,
    maximized: Option<AdaptivePanelId>,
}

impl AdaptivePage {
    /// An empty page titled `title`; `tab` names `next_page`.
    #[must_use]
    pub fn new(title: impl Into<String>, next_page: &'static str) -> Self {
        Self {
            state: AdaptiveState::default(),
            view: AdaptiveView::default(),
            header: Header::new(title),
            bindings: adaptive_bindings(next_page),
            status: StatusPanel,
            values: ValuesPanel::default(),
            chart: ChartPanel::default(),
            windows: WindowsPanel::default(),
            maximized: None,
        }
    }

    /// The windows received so far.
    #[must_use]
    pub const fn state(&self) -> &AdaptiveState {
        &self.state
    }

    /// Record a completed window of `run` (`None` for a single run).
    pub fn push(&mut self, run: Option<&str>, window: MeasurementWindow) {
        self.state.push(run, window);
    }

    /// Name the page `tab` switches to.
    pub fn set_next_page(&mut self, next_page: &'static str) {
        self.bindings = adaptive_bindings(next_page);
    }

    /// The page's key bindings (also its footer).
    #[must_use]
    pub fn bindings(&self) -> &[Binding] {
        &self.bindings
    }

    /// The action `key` triggers on this page.
    #[must_use]
    pub fn action_for(&self, key: Key) -> Option<Action> {
        action_for(&self.bindings, key)
    }

    /// Show the next SLA in the chart and table.
    pub fn cycle_sla(&mut self) {
        let Some(latest) = self.state.current().and_then(|p| p.latest()) else {
            return;
        };
        let count = latest.slas.len();
        if count > 0 {
            let shown = self
                .view
                .sla_index(&latest.slas, latest.binding_sla.as_deref());
            self.view.sla = Some((shown + 1) % count);
        }
    }

    /// Current view choices.
    #[must_use]
    pub const fn view(&self) -> AdaptiveView {
        self.view
    }

    /// Toggle a panel's maximized state.
    pub fn toggle(&mut self, panel: AdaptivePanelId) {
        self.maximized = if self.maximized == Some(panel) {
            None
        } else {
            Some(panel)
        };
    }

    fn panel_mut(&mut self, id: AdaptivePanelId) -> &mut dyn AdaptivePanel {
        match id {
            AdaptivePanelId::Status => &mut self.status,
            AdaptivePanelId::Values => &mut self.values,
            AdaptivePanelId::Chart => &mut self.chart,
            AdaptivePanelId::Windows => &mut self.windows,
        }
    }

    /// Panel rectangles for a screen of `area`.
    #[must_use]
    pub fn panel_rects(&self, area: Rect) -> Vec<(AdaptivePanelId, Rect)> {
        if area.height < 3 {
            return Vec::new();
        }
        let body = Rect::new(area.x, area.y + 1, area.width, area.height - 2);
        if let Some(panel) = self.maximized {
            return vec![(panel, body)];
        }
        let top = (body.height * 3 / 5)
            .max(20)
            .min(body.height.saturating_sub(MIN_WINDOWS_HEIGHT));
        let cols = resolve(body.width, &[Dim::fr(2), Dim::fr(5)]);
        // Status fits its grid (borders, nine rows, one wrap); the value
        // summary takes the rest of the left column.
        let status_h = STATUS_HEIGHT.min(top);
        vec![
            (
                AdaptivePanelId::Status,
                Rect::new(body.x + cols[0].0, body.y, cols[0].1, status_h),
            ),
            (
                AdaptivePanelId::Values,
                Rect::new(
                    body.x + cols[0].0,
                    body.y + status_h,
                    cols[0].1,
                    top - status_h,
                ),
            ),
            (
                AdaptivePanelId::Chart,
                Rect::new(body.x + cols[1].0, body.y, cols[1].1, top),
            ),
            (
                AdaptivePanelId::Windows,
                Rect::new(body.x, body.y + top, body.width, body.height - top),
            ),
        ]
    }

    /// The panel under `(x, y)`.
    #[must_use]
    pub fn panel_at(&self, area: Rect, x: u16, y: u16) -> Option<AdaptivePanelId> {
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
        self.header
            .render(&mut painter, Rect::new(area.x, area.y, area.width, 1));
        footer::render(
            &mut painter,
            Rect::new(area.x, area.bottom() - 1, area.width, 1),
            &self.bindings,
        );
        let Some(phase) = self.state.current() else {
            let body = Rect::new(area.x, area.y + 1, area.width, area.height - 2);
            center_message(
                &mut painter,
                body,
                "Waiting for the first measurement window...",
            );
            return;
        };
        let cx = AdaptiveContext {
            phase,
            view: self.view,
            mono,
        };
        let rects = self.panel_rects(area);
        for (id, rect) in rects {
            if rect.width < 2 || rect.height < 2 {
                continue;
            }
            let panel: &mut dyn AdaptivePanel = match id {
                AdaptivePanelId::Status => &mut self.status,
                AdaptivePanelId::Values => &mut self.values,
                AdaptivePanelId::Chart => &mut self.chart,
                AdaptivePanelId::Windows => &mut self.windows,
            };
            let inner = frame(&mut painter, rect, &panel.title(&cx));
            panel.render(&cx, &mut painter.sub(inner), inner);
        }
    }
}
