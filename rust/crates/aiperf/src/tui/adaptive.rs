// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The adaptive-scale page: a same-run adaptive phase's measurement windows
//! plotted as they complete.
//!
//! Hosts send [`model::MeasurementWindow`]s; [`state::AdaptiveState`] keeps
//! them per phase; [`page::AdaptivePage`] lays out panels that each implement
//! [`AdaptivePanel`]. Adding a panel means a module under `panels/`, an
//! [`AdaptivePanelId`] variant, and its placement in `page`.

pub mod model;
pub mod page;
pub mod panels;
pub mod state;

use std::borrow::Cow;

use ratatui::layout::Rect;

use crate::tui::adaptive::model::SlaObservation;
use crate::tui::adaptive::state::PhaseWindows;
use crate::tui::text::Painter;

/// Identity of an adaptive page panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AdaptivePanelId {
    /// Adaptive Scale status.
    Status,
    /// Control Values summary.
    Values,
    /// Measurement Intervals chart.
    Chart,
    /// Measurement Windows table.
    Windows,
}

/// View choices shared by the adaptive panels.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AdaptiveView {
    /// The SLA (index into a window's SLAs) the chart and table show; `None`
    /// follows the latest window's binding SLA, the one that decides it.
    pub sla: Option<usize>,
}

/// What an adaptive panel reads while drawing one frame.
pub struct AdaptiveContext<'a> {
    /// The phase shown.
    pub phase: &'a PhaseWindows,
    /// Shared view choices.
    pub view: AdaptiveView,
    /// Monotonic seconds.
    pub mono: f64,
}

impl AdaptiveView {
    /// The SLA index shown for a window whose SLAs are `slas` and whose
    /// binding SLA key is `binding`.
    #[must_use]
    pub fn sla_index(&self, slas: &[SlaObservation], binding: Option<&str>) -> usize {
        self.sla
            .filter(|index| *index < slas.len())
            .or_else(|| slas.iter().position(|s| Some(s.key.as_str()) == binding))
            .unwrap_or(0)
    }
}

impl AdaptiveContext<'_> {
    /// The index of the SLA shown, as of the latest window.
    #[must_use]
    pub fn sla_index(&self) -> usize {
        self.phase.latest().map_or(0, |w| {
            self.view.sla_index(&w.slas, w.binding_sla.as_deref())
        })
    }

    /// The SLA shown, as of the latest window.
    #[must_use]
    pub fn selected_sla(&self) -> Option<&SlaObservation> {
        self.phase.latest()?.slas.get(self.sla_index())
    }
}

/// A bordered panel on the adaptive page.
pub trait AdaptivePanel {
    /// Border title.
    fn title(&self, cx: &AdaptiveContext<'_>) -> Cow<'static, str>;

    /// Draw the body inside the border.
    fn render(&mut self, cx: &AdaptiveContext<'_>, p: &mut Painter<'_>, inner: Rect);

    /// Scroll by `dx` columns and `dy` rows; panels that do not scroll ignore it.
    fn scroll(&mut self, _dx: isize, _dy: isize) {}
}
