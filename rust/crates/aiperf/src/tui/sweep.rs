// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The sweep / multi-run page: progress across runs, a throughput-vs-latency
//! chart, and the per-cell results table.
//!
//! Hosts send [`model::SweepEvent`]s; [`state::SweepState`] derives every
//! number the page shows; [`page::SweepPage`] lays out panels that each
//! implement [`SweepPanel`]. Adding a panel means a module under `panels/`, a
//! [`SweepPanelId`] variant, and its placement in `page`.

pub mod model;
pub mod page;
pub mod panels;
pub mod state;

use std::borrow::Cow;

use ratatui::layout::Rect;

use crate::tui::sweep::model::HEADLINES;
use crate::tui::sweep::state::SweepState;
use crate::tui::text::Painter;

/// Identity of a sweep page panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SweepPanelId {
    /// Sweep Progress.
    Progress,
    /// Best Configurations.
    Best,
    /// Run History.
    History,
    /// Throughput vs Latency.
    Chart,
    /// Sweep Results.
    Results,
}

/// View choices shared by the sweep panels.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SweepView {
    /// The latency headline (index into [`HEADLINES`]) on the chart's y axis.
    pub latency: usize,
}

impl Default for SweepView {
    fn default() -> Self {
        Self { latency: 1 }
    }
}

impl SweepView {
    /// Advance the chart's latency axis through the latency headlines.
    pub fn cycle_latency(&mut self) {
        self.latency = self.latency % (HEADLINES.len() - 1) + 1;
    }
}

/// What a sweep panel reads while drawing one frame.
pub struct SweepContext<'a> {
    /// Derived sweep state.
    pub state: &'a SweepState,
    /// Shared view choices.
    pub view: SweepView,
    /// Monotonic seconds (animations, cooldown countdown).
    pub mono: f64,
}

/// A bordered panel on the sweep page.
pub trait SweepPanel {
    /// Border title.
    fn title(&self, cx: &SweepContext<'_>) -> Cow<'static, str>;

    /// Draw the body inside the border.
    fn render(&mut self, cx: &SweepContext<'_>, p: &mut Painter<'_>, inner: Rect);

    /// Scroll by `dx` columns and `dy` rows; panels that do not scroll ignore it.
    fn scroll(&mut self, _dx: isize, _dy: isize) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn latency_axis_cycles_through_latency_headlines_only() {
        let mut view = SweepView::default();
        let seen: Vec<usize> = (0..4)
            .map(|_| {
                view.cycle_latency();
                view.latency
            })
            .collect();
        assert_eq!(seen, vec![2, 3, 1, 2]);
    }
}
