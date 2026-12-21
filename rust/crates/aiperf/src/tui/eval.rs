// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The evaluation page: an `aiperf eval run` suite's preparation, live
//! trials, outcomes, and logs.
//!
//! Hosts send [`model::EvalEvent`]s; [`state::EvalState`] composes the
//! trackers every panel reads; [`page::EvalPage`] lays out panels that each
//! implement [`EvalPanel`]. Adding a panel means a module under `panels/`, an
//! [`EvalPanelId`] variant with its title and key, and its placement in
//! `page`.

pub mod model;
pub mod page;
pub mod panels;
pub mod state;

use std::borrow::Cow;

use ratatui::layout::Rect;

use crate::tui::eval::state::EvalState;
use crate::tui::text::Painter;

/// Identity of an evaluation page panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum EvalPanelId {
    /// Evaluation status and counts.
    Status,
    /// Outcome, reward, and stop distributions.
    Outcomes,
    /// Completions and passes over time.
    Timeline,
    /// Trials executing now.
    Active,
    /// Every repetition's latest status.
    Trials,
    /// Finished trials.
    History,
    /// Application logs.
    Logs,
}

impl EvalPanelId {
    /// Every panel, in maximize-key order (`1`..`7`).
    pub const ALL: [Self; 7] = [
        Self::Status,
        Self::Outcomes,
        Self::Timeline,
        Self::Active,
        Self::Trials,
        Self::History,
        Self::Logs,
    ];

    /// Footer description of its maximize key.
    #[must_use]
    pub const fn label(self) -> &'static str {
        match self {
            Self::Status => "Status",
            Self::Outcomes => "Outcomes",
            Self::Timeline => "Timeline",
            Self::Active => "Active",
            Self::Trials => "Repetitions",
            Self::History => "History",
            Self::Logs => "Logs",
        }
    }
}

/// What an evaluation panel reads while drawing one frame.
pub struct EvalContext<'a> {
    /// The derived state.
    pub state: &'a EvalState,
    /// Monotonic seconds (spinners, elapsed time).
    pub mono: f64,
}

/// A bordered panel on the evaluation page.
pub trait EvalPanel {
    /// Border title.
    fn title(&self, cx: &EvalContext<'_>) -> Cow<'static, str>;

    /// Draw the body inside the border.
    fn render(&mut self, cx: &EvalContext<'_>, p: &mut Painter<'_>, inner: Rect);

    /// Scroll by `dx` columns and `dy` rows; panels that do not scroll ignore it.
    fn scroll(&mut self, _dx: isize, _dy: isize) {}
}
