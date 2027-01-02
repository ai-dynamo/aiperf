// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bordered dashboard panels.
//!
//! Each panel owns its state, its event handlers, and its drawing. The app
//! shell draws the border and title (from [`PanelId::title`]) and hands the
//! inner area to [`Panel::render`]; [`Panel::scroll`] receives wheel input over
//! it. Adding a panel means a module here, a [`PanelId`] variant, its field,
//! `panel_mut` arm, and layout placement in `app`, a binding in `keymap`, and
//! data plumbing through `terminal::inbox` and the host's live view.

pub mod logs;
pub mod memory;
pub mod metrics;
pub mod progress;
pub mod telemetry;
pub mod workers;

use ratatui::layout::Rect;

use crate::tui::text::Painter;

/// Identity of a maximizable dashboard panel.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PanelId {
    /// Profile Progress.
    Progress,
    /// Real-Time Metrics.
    Metrics,
    /// Worker Status.
    Workers,
    /// Real-Time GPU Telemetry.
    Telemetry,
    /// Application Logs.
    Logs,
    /// Retained structures and separately scoped OS residency.
    Memory,
}

impl PanelId {
    /// The border title.
    #[must_use]
    pub const fn title(self) -> &'static str {
        match self {
            Self::Progress => "Profile Progress",
            Self::Metrics => "Real-Time Metrics",
            Self::Workers => "Worker Status",
            Self::Telemetry => "Real-Time GPU Telemetry",
            Self::Logs => "Application Logs",
            Self::Memory => "Memory Diagnostics",
        }
    }
}

/// What a panel may use while drawing one frame.
pub struct RenderContext<'a, 'b> {
    /// Clipped cell writer.
    pub painter: &'a mut Painter<'b>,
    /// Wall-clock UNIX nanoseconds.
    pub now_ns: i64,
    /// Monotonic seconds (animations).
    pub mono: f64,
}

/// A dashboard panel drawn inside the shell's border.
pub trait Panel {
    /// Draw the body. `outer` is the full bordered rectangle, `inner` the area inside the border.
    fn render(&mut self, cx: &mut RenderContext<'_, '_>, outer: Rect, inner: Rect);

    /// Scroll by `dx` columns and `dy` rows (negative is left/up); panels that
    /// do not scroll ignore it. Offsets clamp at the next render.
    fn scroll(&mut self, _dx: isize, _dy: isize) {}
}
