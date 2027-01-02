// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Repetition Map: one glyph per planned repetition in plan order, grouped by endpoint
//! profile, wrapped to the panel width, with a legend and per-profile pass
//! counts. A whole suite of hundreds of repetitions reads at a glance.

use std::borrow::Cow;

use ratatui::layout::Rect;

use super::{outcome_color, outcome_glyph, percent, trial_glyph};
use crate::tui::eval::model::Outcome;
use crate::tui::eval::state::board::RepetitionStatus;
use crate::tui::eval::{EvalContext, EvalPanel};
use crate::tui::style::{Ansi, BACKGROUND, TEXT_MUTED, TextStyle};
use crate::tui::text::{Painter, Span, spans_width};
use crate::tui::widgets::frame::center_message;

/// Repetition Map panel state.
#[derive(Debug, Default)]
pub struct RepetitionsPanel {
    /// Rows scrolled past at the top.
    top: usize,
}

/// One drawn line of the map.
enum Line {
    /// A profile heading with its pass counts.
    Heading(Vec<Span>),
    /// A run of trial glyphs.
    Glyphs(Vec<Span>),
}

/// The legend's entries, each a glyph and its label.
fn legend_entries() -> Vec<[Span; 2]> {
    let muted = TextStyle::fg(TEXT_MUTED);
    let outcomes = [
        Outcome::Passed,
        Outcome::Failed,
        Outcome::Excluded(String::new()),
        Outcome::Unscored(String::new()),
        Outcome::Infrastructure(String::new()),
        Outcome::HarnessFault(String::new()),
    ];
    let mut entries: Vec<[Span; 2]> = outcomes
        .iter()
        .map(|outcome| {
            [
                Span::new(
                    outcome_glyph(outcome),
                    TextStyle::fg(outcome_color(outcome)),
                ),
                Span::new(format!(" {}", outcome.label()), muted),
            ]
        })
        .collect();
    entries.push([
        Span::new("↻", TextStyle::fg(Ansi::Yellow.rgb())),
        Span::new(" retry", muted),
    ]);
    entries.push([Span::new("○", muted.dimmed()), Span::new(" pending", muted)]);
    entries.push([Span::new("·", muted), Span::new(" not run", muted)]);
    entries
}

/// The legend packed into lines of at most `width` cells.
fn legend(width: usize) -> Vec<Vec<Span>> {
    const GAP: &str = "  ";
    let mut lines: Vec<Vec<Span>> = Vec::new();
    let mut line: Vec<Span> = Vec::new();
    for entry in legend_entries() {
        let used = spans_width(&line);
        if used > 0 && used + GAP.len() + spans_width(&entry) > width {
            lines.push(std::mem::take(&mut line));
        } else if used > 0 {
            line.push(Span::new(GAP, TextStyle::NONE));
        }
        line.extend(entry);
    }
    lines.push(line);
    lines
}

impl RepetitionsPanel {
    fn lines(cx: &EvalContext<'_>, width: usize) -> Vec<Line> {
        let state = cx.state;
        let width = width.max(1);
        let mut lines = Vec::new();
        for (profile, name) in state.plan.profiles.iter().enumerate() {
            let slots: Vec<&RepetitionStatus> = state
                .plan
                .repetitions
                .iter()
                .zip(&state.board.slots)
                .filter(|(trial, _)| trial.profile == profile)
                .map(|(_, slot)| &slot.status)
                .collect();
            if state.plan.profiles.len() > 1 {
                let passed = slots
                    .iter()
                    .filter(|s| matches!(s, RepetitionStatus::Done(Outcome::Passed)))
                    .count();
                let graded = slots
                    .iter()
                    .filter(|s| {
                        matches!(s, RepetitionStatus::Done(o) if o.is_scored() || matches!(o, Outcome::Unscored(_)))
                    })
                    .count();
                let mut heading = vec![Span::new(
                    name.clone(),
                    TextStyle::fg(Ansi::Cyan.rgb()).bold(),
                )];
                #[allow(clippy::cast_precision_loss)]
                let rate = (graded > 0).then(|| percent(passed as f64 / graded as f64));
                heading.push(Span::new(
                    format!(
                        "  {passed} of {graded} graded passed{}",
                        rate.map_or_else(String::new, |r| format!(" ({r})"))
                    ),
                    TextStyle::fg(TEXT_MUTED),
                ));
                lines.push(Line::Heading(heading));
            }
            // One cell per glyph plus a separating space.
            let per_line = (width / 2).max(1);
            for chunk in slots.chunks(per_line) {
                let mut spans = Vec::new();
                for status in chunk {
                    spans.push(trial_glyph(status, cx.mono));
                    spans.push(Span::new(" ", TextStyle::NONE));
                }
                lines.push(Line::Glyphs(spans));
            }
        }
        lines
    }
}

impl EvalPanel for RepetitionsPanel {
    fn title(&self, cx: &EvalContext<'_>) -> Cow<'static, str> {
        Cow::Owned(format!(
            "Repetition Map ({})",
            cx.state.plan.repetitions.len()
        ))
    }

    fn render(&mut self, cx: &EvalContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        if cx.state.plan.repetitions.is_empty() {
            center_message(p, inner, "Waiting for the eval run plan...");
            return;
        }
        let area = Rect::new(
            inner.x + 1,
            inner.y,
            inner.width.saturating_sub(2),
            inner.height,
        );
        if area.height == 0 || area.width == 0 {
            return;
        }
        let legend = legend(usize::from(area.width));
        let lines = Self::lines(cx, usize::from(area.width));
        // The legend and a blank separator, when the map keeps every line it
        // has, or at least half the panel when it scrolls anyway.
        let height = usize::from(area.height);
        let legend_rows = legend.len() + 1;
        let map_rows = lines.len().min(height / 2).max(2);
        let has_legend = height >= legend_rows + map_rows;
        let body_height = height - if has_legend { legend_rows } else { 0 };
        self.top = self.top.min(lines.len().saturating_sub(body_height));
        for (y, line) in (area.y..).zip(lines.iter().skip(self.top).take(body_height)) {
            let spans = match line {
                Line::Heading(spans) | Line::Glyphs(spans) => spans,
            };
            p.spans(area.x, y, spans, None, BACKGROUND, BACKGROUND);
        }
        if has_legend {
            let first = area.bottom() - u16::try_from(legend.len()).unwrap_or(area.height);
            for (y, line) in (first..).zip(&legend) {
                p.spans(area.x, y, line, None, BACKGROUND, BACKGROUND);
            }
        }
    }

    fn scroll(&mut self, _dx: isize, dy: isize) {
        self.top = self.top.saturating_add_signed(dy);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::eval::model::EvalEvent;
    use crate::tui::eval::state::EvalState;
    use crate::tui::eval::state::tests::{finish, plan, start};
    use ratatui::buffer::Buffer;

    #[test]
    fn the_legend_wraps_whole_entries_to_the_width() {
        let lines = legend(30);
        assert!(lines.len() > 1);
        for line in &lines {
            assert!(spans_width(line) <= 30, "{line:?}");
        }
        let text: String = lines
            .iter()
            .flatten()
            .map(|span| span.text.as_str())
            .collect();
        for label in ["passed", "failed", "infra", "retry", "not run"] {
            assert!(text.contains(label), "{text}");
        }
        assert_eq!(legend(400).len(), 1);
    }

    #[test]
    fn glyphs_wrap_per_profile_with_pass_counts() {
        let mut state = EvalState::new(0.0);
        state.apply(EvalEvent::Plan(plan(10, 1, 2)), 0.0);
        state.apply(start(0, 0), 0.0);
        state.apply(finish(0, 0, Outcome::Passed), 1.0);
        state.apply(start(10, 0), 0.0);
        state.apply(finish(10, 0, Outcome::Failed), 1.0);
        let area = Rect::new(0, 0, 14, 12);
        let mut buf = Buffer::empty(area);
        RepetitionsPanel::default().render(
            &EvalContext {
                state: &state,
                mono: 0.0,
            },
            &mut Painter::new(&mut buf, area),
            area,
        );
        let rows: Vec<String> = (0..area.height)
            .map(|y| (0..area.width).map(|x| buf[(x, y)].symbol()).collect())
            .collect();
        assert!(rows[0].starts_with(" profile-0"), "{rows:#?}");
        // Twelve cells fit six glyphs a line: ten trials take two lines.
        assert_eq!(rows[1].trim_end(), " ● ○ ○ ○ ○ ○", "{rows:#?}");
        assert_eq!(rows[2].trim_end(), " ○ ○ ○ ○", "{rows:#?}");
        assert!(rows[3].starts_with(" profile-1"), "{rows:#?}");
        assert!(rows[4].starts_with(" ✖"), "{rows:#?}");
    }
}
