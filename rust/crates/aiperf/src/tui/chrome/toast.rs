// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Toast notifications (`ToastRack`): bottom-right stack, 5 s lifetime.

use ratatui::layout::Rect;

use crate::tui::style::{
    ERROR, FOREGROUND, PRIMARY, TOAST_BG, TOAST_INFO_TITLE, TOAST_WARNING_TITLE, TextStyle, WARNING,
};
use crate::tui::text::{Painter, Span, word_wrap};

/// Textual's default notification timeout.
pub const TOAST_SECONDS: f64 = 5.0;

/// Toast severity.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Severity {
    /// Informational (green accent).
    Information,
    /// Warning (amber accent).
    Warning,
    /// Error (red accent).
    Error,
}

/// A transient notification.
#[derive(Clone, Debug, PartialEq)]
pub struct Toast {
    /// Optional bold title.
    pub title: Option<String>,
    /// Message body.
    pub message: String,
    /// Severity.
    pub severity: Severity,
    /// Monotonic seconds when shown.
    pub shown_at: f64,
}

/// The visible toasts, oldest first.
#[derive(Debug, Default)]
pub struct Toasts {
    toasts: Vec<Toast>,
}

impl Toasts {
    /// Show a toast.
    pub fn notify(
        &mut self,
        title: Option<&str>,
        message: impl Into<String>,
        severity: Severity,
        mono: f64,
    ) {
        self.toasts.push(Toast {
            title: title.map(str::to_owned),
            message: message.into(),
            severity,
            shown_at: mono,
        });
    }

    /// Drop expired toasts.
    pub fn tick(&mut self, mono: f64) {
        self.toasts.retain(|t| mono - t.shown_at < TOAST_SECONDS);
    }

    /// Draw the stack over `area`.
    pub fn render(&self, p: &mut Painter<'_>, area: Rect) {
        // ToastRack docks bottom-right with margin-bottom 1; toasts stack upward.
        let mut bottom = area.bottom().saturating_sub(1);
        for toast in self.toasts.iter().rev() {
            let toast_width = 60.min(area.width / 2);
            let lines = toast_lines(toast, usize::from(toast_width.saturating_sub(3)));
            let height = u16::try_from(lines.len() + 2).unwrap_or(4);
            let top = bottom.saturating_sub(height);
            let x = area.right().saturating_sub(toast_width + 2);
            let rect = Rect::new(x, top, toast_width, height);
            p.fill(rect, None, TOAST_BG);
            let accent = match toast.severity {
                Severity::Information => PRIMARY,
                Severity::Warning => WARNING,
                Severity::Error => ERROR,
            };
            for y in rect.top()..rect.bottom() {
                p.spans(
                    rect.x,
                    y,
                    &[Span::new("▌", TextStyle::fg(accent))],
                    None,
                    TOAST_BG,
                    TOAST_BG,
                );
            }
            for (i, line) in lines.iter().enumerate() {
                let y = rect.y + 1 + u16::try_from(i).unwrap_or(0);
                p.spans(rect.x + 2, y, line, Some(FOREGROUND), TOAST_BG, TOAST_BG);
            }
            bottom = top.saturating_sub(1);
        }
    }
}

fn toast_lines(toast: &Toast, cells: usize) -> Vec<Vec<Span>> {
    let mut lines = Vec::new();
    if let Some(title) = &toast.title {
        let color = match toast.severity {
            Severity::Information => TOAST_INFO_TITLE,
            Severity::Warning => TOAST_WARNING_TITLE,
            Severity::Error => ERROR,
        };
        lines.push(vec![Span::new(title.clone(), TextStyle::fg(color).bold())]);
    }
    for line in word_wrap(&toast.message, cells) {
        lines.push(vec![Span::new(line, TextStyle::NONE)]);
    }
    lines
}
