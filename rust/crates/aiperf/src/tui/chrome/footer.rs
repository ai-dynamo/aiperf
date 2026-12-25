// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The footer listing visible key bindings.

use ratatui::layout::Rect;

use crate::tui::keymap::{Action, Binding};
use crate::tui::style::{FOOTER_KEY, FOREGROUND, PANEL, TextStyle};
use crate::tui::text::{Painter, Span, width};

/// Shown bindings with their key and description cells, left to right.
fn items(bindings: &[Binding]) -> impl Iterator<Item = (&Binding, String, String)> {
    bindings.iter().filter(|b| b.is_shown).map(|binding| {
        let key = format!(" {} ", binding.key_label);
        let desc = format!("{} ", binding.description);
        (binding, key, desc)
    })
}

/// Draw the footer from the shown entries of a page's `bindings`.
pub fn render(p: &mut Painter<'_>, row: Rect, bindings: &[Binding]) {
    p.fill(row, None, PANEL);
    let mut spans = Vec::with_capacity(bindings.len() * 2);
    for (_, key, desc) in items(bindings) {
        spans.push(Span::new(key, TextStyle::fg(FOOTER_KEY).bold()));
        spans.push(Span::new(desc, TextStyle::fg(FOREGROUND)));
    }
    p.spans(row.x, row.y, &spans, None, PANEL, PANEL);
}

/// The action of the footer entry under column `x` of `row`, like clicking a
/// Textual `FooterKey` (key label and description together).
#[must_use]
pub fn action_at(row: Rect, x: u16, bindings: &[Binding]) -> Option<Action> {
    let mut start = row.x;
    for (binding, key, desc) in items(bindings) {
        let end = start.saturating_add((width(&key) + width(&desc)) as u16);
        if (start..end.min(row.right())).contains(&x) {
            return Some(binding.action);
        }
        start = end;
    }
    None
}
