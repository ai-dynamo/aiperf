// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The evaluation page: header, panels, and footer.
//!
//! Layout: status, outcomes, and the timeline across the top (`5fr | 3fr |
//! 4fr`, sized to the status grid); active trials beside the repetition map
//! (`3fr | 2fr`); finished trials beside the logs (`3fr | 2fr`, the logs
//! hideable with `l`). Below 120 columns the overview stacks status, active
//! trials, and finished trials at full width; the other panels stay one
//! key away. `1` restores the overview, `2`..`7` and a double click maximize
//! a panel.

use ratatui::buffer::Buffer;
use ratatui::layout::{Position, Rect};

use super::model::EvalEvent;
use super::panels::active::ActivePanel;
use super::panels::history::HistoryPanel;
use super::panels::logs::EvalLogsPanel;
use super::panels::outcomes::OutcomesPanel;
use super::panels::status::StatusPanel;
use super::panels::timeline::TimelinePanel;
use super::panels::trials::RepetitionsPanel;
use super::state::EvalState;
use super::{EvalContext, EvalPanel, EvalPanelId};
use crate::tui::chrome::footer;
use crate::tui::chrome::header::Header;
use crate::tui::keymap::{Action, Binding, Key, action_for, eval_bindings};
use crate::tui::layout::{Dim, resolve};
use crate::tui::model::LogRecord;
use crate::tui::style::BACKGROUND;
use crate::tui::text::Painter;
use crate::tui::widgets::frame::frame;

/// Fewest rows the top band takes (borders and twelve status rows), so the
/// outcome bars and timeline keep a usable height.
const MIN_TOP_HEIGHT: u16 = 14;

/// Narrower screens stack the essential panels at full width.
const NARROW_WIDTH: u16 = 120;

/// What a quit request means given the cancellation so far.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuitStep {
    /// The first request: cancel gracefully.
    Cancel,
    /// A repeated request: stop now.
    Force,
}

/// Evaluation page state.
#[derive(Debug)]
pub struct EvalPage {
    state: EvalState,
    header: Header,
    title: String,
    bindings: Vec<Binding>,
    status: StatusPanel,
    outcomes: OutcomesPanel,
    timeline: TimelinePanel,
    active: ActivePanel,
    trials: RepetitionsPanel,
    history: HistoryPanel,
    logs: EvalLogsPanel,
    maximized: Option<EvalPanelId>,
    is_logs_hidden: bool,
}

impl EvalPage {
    /// An empty page titled `title`, opened at monotonic `mono`.
    #[must_use]
    pub fn new(title: impl Into<String>, mono: f64) -> Self {
        let title = title.into();
        Self {
            state: EvalState::new(mono),
            header: Header::new(title.clone()),
            title,
            bindings: eval_bindings(),
            status: StatusPanel,
            outcomes: OutcomesPanel,
            timeline: TimelinePanel,
            active: ActivePanel::default(),
            trials: RepetitionsPanel::default(),
            history: HistoryPanel::default(),
            logs: EvalLogsPanel::default(),
            maximized: None,
            is_logs_hidden: false,
        }
    }

    /// The derived state.
    #[must_use]
    pub const fn state(&self) -> &EvalState {
        &self.state
    }

    /// Apply one event observed at monotonic `mono`.
    pub fn apply(&mut self, event: EvalEvent, mono: f64) {
        if let EvalEvent::Subtitle(subtitle) = &event {
            self.header
                .set_title(format!("{} · {subtitle}", self.title));
        }
        self.state.apply(event, mono);
    }

    /// Append one log record.
    pub fn on_log(&mut self, record: LogRecord) {
        self.logs.on_log(record);
    }

    /// Every log record as plain text, for copying.
    #[must_use]
    pub fn logs_text(&self) -> String {
        self.logs.plain_text()
    }

    /// Record a quit request: the first cancels, a repeat forces.
    pub fn quit(&mut self) -> QuitStep {
        if self.state.is_cancelling {
            QuitStep::Force
        } else {
            self.state.is_cancelling = true;
            QuitStep::Cancel
        }
    }

    /// Whether a cancel is already in progress.
    #[must_use]
    pub const fn is_cancelling(&self) -> bool {
        self.state.is_cancelling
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

    /// Run a layout action; returns whether it applied.
    pub fn layout_action(&mut self, action: Action) -> bool {
        match action {
            Action::Overview => self.maximized = None,
            Action::MaximizeEval(panel) => self.toggle(panel),
            Action::Restore => {
                self.maximized = None;
                self.is_logs_hidden = false;
            }
            Action::ToggleLogs => self.is_logs_hidden = !self.is_logs_hidden,
            _ => return false,
        }
        true
    }

    /// Toggle a panel's maximized state.
    pub fn toggle(&mut self, panel: EvalPanelId) {
        self.maximized = if self.maximized == Some(panel) {
            None
        } else {
            Some(panel)
        };
    }

    /// The maximized panel.
    #[must_use]
    pub const fn maximized(&self) -> Option<EvalPanelId> {
        self.maximized
    }

    fn panel_mut(&mut self, id: EvalPanelId) -> &mut dyn EvalPanel {
        match id {
            EvalPanelId::Status => &mut self.status,
            EvalPanelId::Outcomes => &mut self.outcomes,
            EvalPanelId::Timeline => &mut self.timeline,
            EvalPanelId::Active => &mut self.active,
            EvalPanelId::Trials => &mut self.trials,
            EvalPanelId::History => &mut self.history,
            EvalPanelId::Logs => &mut self.logs,
        }
    }

    /// Panel rectangles for a screen of `area`.
    #[must_use]
    pub fn panel_rects(&self, area: Rect) -> Vec<(EvalPanelId, Rect)> {
        if area.height < 3 {
            return Vec::new();
        }
        let body = Rect::new(area.x, area.y + 1, area.width, area.height - 2);
        if let Some(panel) = self.maximized {
            return vec![(panel, body)];
        }
        let cols = resolve(body.width, &[Dim::fr(5), Dim::fr(3), Dim::fr(4)]);
        let status_width = if body.width < NARROW_WIDTH {
            body.width
        } else {
            cols[0].1
        };
        // The band fits the whole status grid (timing and ETA included) up to
        // three fifths of the body, so live trials keep room below.
        let top = StatusPanel::height(&self.state, status_width)
            .max(MIN_TOP_HEIGHT)
            .min(body.height * 3 / 5)
            .max(body.height.min(3));
        if body.width < NARROW_WIDTH {
            return Self::narrow_rects(body, top);
        }
        let mut rects: Vec<(EvalPanelId, Rect)> = [
            EvalPanelId::Status,
            EvalPanelId::Outcomes,
            EvalPanelId::Timeline,
        ]
        .into_iter()
        .zip(&cols)
        .map(|(id, (x, w))| (id, Rect::new(body.x + x, body.y, *w, top)))
        .collect();
        let rest = body.height - top;
        if rest == 0 {
            return rects;
        }
        let middle = rest / 2 + rest % 2;
        let split = resolve(body.width, &[Dim::fr(3), Dim::fr(2)]);
        let y = body.y + top;
        rects.push((
            EvalPanelId::Active,
            Rect::new(body.x + split[0].0, y, split[0].1, middle),
        ));
        rects.push((
            EvalPanelId::Trials,
            Rect::new(body.x + split[1].0, y, split[1].1, middle),
        ));
        let bottom = rest - middle;
        if bottom > 0 {
            let y = y + middle;
            if self.is_logs_hidden {
                rects.push((
                    EvalPanelId::History,
                    Rect::new(body.x, y, body.width, bottom),
                ));
            } else {
                rects.push((
                    EvalPanelId::History,
                    Rect::new(body.x + split[0].0, y, split[0].1, bottom),
                ));
                rects.push((
                    EvalPanelId::Logs,
                    Rect::new(body.x + split[1].0, y, split[1].1, bottom),
                ));
            }
        }
        rects
    }

    /// Status, active trials, and finished trials stacked at full width.
    fn narrow_rects(body: Rect, top: u16) -> Vec<(EvalPanelId, Rect)> {
        let mut rects = vec![(
            EvalPanelId::Status,
            Rect::new(body.x, body.y, body.width, top),
        )];
        let rest = body.height - top;
        let active = rest / 2 + rest % 2;
        if active > 0 {
            rects.push((
                EvalPanelId::Active,
                Rect::new(body.x, body.y + top, body.width, active),
            ));
        }
        if rest > active {
            rects.push((
                EvalPanelId::History,
                Rect::new(body.x, body.y + top + active, body.width, rest - active),
            ));
        }
        rects
    }

    /// The panel under `(x, y)`.
    #[must_use]
    pub fn panel_at(&self, area: Rect, x: u16, y: u16) -> Option<EvalPanelId> {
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
        let rects = self.panel_rects(area);
        let cx = EvalContext {
            state: &self.state,
            mono,
        };
        for (id, rect) in rects {
            if rect.width < 2 || rect.height < 2 {
                continue;
            }
            let panel: &mut dyn EvalPanel = match id {
                EvalPanelId::Status => &mut self.status,
                EvalPanelId::Outcomes => &mut self.outcomes,
                EvalPanelId::Timeline => &mut self.timeline,
                EvalPanelId::Active => &mut self.active,
                EvalPanelId::Trials => &mut self.trials,
                EvalPanelId::History => &mut self.history,
                EvalPanelId::Logs => &mut self.logs,
            };
            let inner = frame(&mut painter, rect, &panel.title(&cx));
            panel.render(&cx, &mut painter.sub(inner), inner);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const AREA: Rect = Rect::new(0, 0, 200, 50);

    #[test]
    fn the_overview_tiles_the_body_and_logs_hide_into_history() {
        let mut page = EvalPage::new("NVIDIA AIPerf", 0.0);
        let rects = page.panel_rects(AREA);
        assert_eq!(rects.len(), 7);
        let covered: u32 = rects
            .iter()
            .map(|(_, r)| u32::from(r.width) * u32::from(r.height))
            .sum();
        assert_eq!(covered, u32::from(AREA.width) * u32::from(AREA.height - 2));
        assert!(page.layout_action(Action::ToggleLogs));
        let rects = page.panel_rects(AREA);
        assert_eq!(rects.len(), 6);
        let history = rects
            .iter()
            .find(|(id, _)| *id == EvalPanelId::History)
            .map(|(_, r)| *r);
        assert_eq!(history.map(|r| r.width), Some(AREA.width));
        assert!(page.layout_action(Action::MaximizeEval(EvalPanelId::Trials)));
        assert_eq!(page.panel_rects(AREA).len(), 1);
        assert!(page.layout_action(Action::Restore));
        assert_eq!(page.panel_rects(AREA).len(), 7);
        assert!(!page.layout_action(Action::Screenshot));
    }

    #[test]
    fn a_narrow_screen_stacks_the_essential_panels_at_full_width() {
        let page = EvalPage::new("t", 0.0);
        let area = Rect::new(0, 0, 80, 24);
        let rects = page.panel_rects(area);
        let ids: Vec<EvalPanelId> = rects.iter().map(|(id, _)| *id).collect();
        assert_eq!(
            ids,
            vec![
                EvalPanelId::Status,
                EvalPanelId::Active,
                EvalPanelId::History
            ]
        );
        assert!(rects.iter().all(|(_, r)| r.width == 80));
        let covered: u16 = rects.iter().map(|(_, r)| r.height).sum();
        assert_eq!(covered, 22);
    }

    #[test]
    fn quit_cancels_first_then_forces() {
        let mut page = EvalPage::new("t", 0.0);
        assert_eq!(page.quit(), QuitStep::Cancel);
        assert!(page.is_cancelling());
        assert_eq!(page.quit(), QuitStep::Force);
    }
}
