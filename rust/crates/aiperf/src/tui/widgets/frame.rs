// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Panel border with a centered title, and centered status messages.

use ratatui::layout::Rect;

use crate::tui::style::{BACKGROUND, PRIMARY, TextStyle, WARNING};
use crate::tui::text::{Justify, Painter, Span, fit, width};

/// Draw a round border with a centered bold title; returns the inner area.
pub fn frame(p: &mut Painter<'_>, rect: Rect, title: &str) -> Rect {
    let border = TextStyle::fg(PRIMARY);
    let w = usize::from(rect.width);
    let label = format!(" {title} ");
    let label_w = width(&label).min(w.saturating_sub(2));
    let left = 1 + (w.saturating_sub(2) - label_w) / 2;
    let mut top = vec![
        Span::new("╭", border),
        Span::new("─".repeat(left - 1), border),
    ];
    top.push(Span::new(label, border.bold()));
    top.push(Span::new(
        "─".repeat(w.saturating_sub(left + label_w + 1)),
        border,
    ));
    top.push(Span::new("╮", border));
    p.spans(rect.x, rect.y, &top, None, BACKGROUND, BACKGROUND);
    for y in rect.y + 1..rect.bottom().saturating_sub(1) {
        p.spans(
            rect.x,
            y,
            &[Span::new("│", border)],
            None,
            BACKGROUND,
            BACKGROUND,
        );
        p.spans(
            rect.right() - 1,
            y,
            &[Span::new("│", border)],
            None,
            BACKGROUND,
            BACKGROUND,
        );
    }
    let bottom = [
        Span::new("╰", border),
        Span::new("─".repeat(w.saturating_sub(2)), border),
        Span::new("╯", border),
    ];
    p.spans(
        rect.x,
        rect.bottom() - 1,
        &bottom,
        None,
        BACKGROUND,
        BACKGROUND,
    );
    Rect::new(
        rect.x + 1,
        rect.y + 1,
        rect.width.saturating_sub(2),
        rect.height.saturating_sub(2),
    )
}

/// Shrink a rectangle horizontally by `by` cells on each side.
#[must_use]
pub fn shrink_x(rect: Rect, by: u16) -> Rect {
    Rect::new(
        rect.x + by,
        rect.y,
        rect.width.saturating_sub(2 * by),
        rect.height,
    )
}

/// A centered italic warning-colored status message (`content-align: center middle`).
pub fn center_message(p: &mut Painter<'_>, area: Rect, message: &str) {
    if area.height == 0 {
        return;
    }
    // The status Static paints its whole region in its own style.
    let style = TextStyle::fg(WARNING).italic();
    let blank = [Span::new(" ".repeat(usize::from(area.width)), style)];
    let mut sub = p.sub(area);
    for y in area.top()..area.bottom() {
        sub.spans(area.x, y, &blank, None, BACKGROUND, BACKGROUND);
    }
    let y = area.y + (area.height - 1) / 2;
    let line = fit(
        &[Span::new(message, style)],
        usize::from(area.width),
        Justify::Center,
        style,
    );
    sub.spans(area.x, y, &line, None, BACKGROUND, BACKGROUND);
}
