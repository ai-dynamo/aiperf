// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Application Logs on the evaluation page: the run page's log viewer
//! ([`aiperf::tui::panels::logs::LogsPanel`]) composed behind [`EvalPanel`], so
//! wrapping, follow/pin scrolling, and copy behave identically.

use std::borrow::Cow;

use ratatui::layout::Rect;

use crate::tui::eval::{EvalContext, EvalPanel};
use crate::tui::model::LogRecord;
use crate::tui::panels::logs::LogsPanel;
use crate::tui::panels::{Panel, RenderContext};
use crate::tui::text::Painter;

/// The evaluation page's log viewer.
#[derive(Debug, Default)]
pub struct EvalLogsPanel {
    logs: LogsPanel,
}

impl EvalLogsPanel {
    /// Append one log record.
    pub fn on_log(&mut self, record: LogRecord) {
        self.logs.on_log(record);
    }

    /// Every record as plain text, for copying.
    #[must_use]
    pub fn plain_text(&self) -> String {
        self.logs.plain_text()
    }
}

impl EvalPanel for EvalLogsPanel {
    fn title(&self, _cx: &EvalContext<'_>) -> Cow<'static, str> {
        Cow::Borrowed("Application Logs")
    }

    fn render(&mut self, cx: &EvalContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        // The log viewer sizes its wrap from the bordered rectangle.
        let outer = Rect::new(
            inner.x.saturating_sub(1),
            inner.y.saturating_sub(1),
            inner.width + 2,
            inner.height + 2,
        );
        let mut rc = RenderContext {
            painter: p,
            now_ns: 0,
            mono: cx.mono,
        };
        self.logs.render(&mut rc, outer, inner);
    }

    fn scroll(&mut self, dx: isize, dy: isize) {
        self.logs.scroll(dx, dy);
    }
}
