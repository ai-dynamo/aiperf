// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Outcomes: horizontal bar charts of the trials' latest classifications,
//! the scored-reward histogram, and the agents' stop reasons.

use std::borrow::Cow;

use ratatui::layout::Rect;

use super::{outcome_color, outcome_glyph};
use crate::tui::eval::model::Outcome;
use crate::tui::eval::state::EvalState;
use crate::tui::eval::state::tally::REWARD_BUCKETS;
use crate::tui::eval::{EvalContext, EvalPanel};
use crate::tui::style::{Ansi, BACKGROUND, Rgb, TEXT_MUTED, TextStyle};
use crate::tui::text::{Justify, Painter, Span, fit};
use crate::tui::widgets::bar::block_bar;
use crate::tui::widgets::frame::center_message;

/// Stop reasons listed before the rest fold into "other".
const MAX_STOPS: usize = 6;

/// Outcomes panel state.
#[derive(Debug, Default)]
pub struct OutcomesPanel;

/// One bar row: a label, its color, and its count.
struct BarRow {
    label: String,
    color: Rgb,
    count: usize,
}

/// A titled group of bars scaled to its own largest count.
struct Section {
    title: &'static str,
    rows: Vec<BarRow>,
}

fn classification(state: &EvalState) -> Section {
    let kinds = [
        Outcome::Passed,
        Outcome::Failed,
        Outcome::Excluded(String::new()),
        Outcome::Unscored(String::new()),
        Outcome::Infrastructure(String::new()),
        Outcome::HarnessFault(String::new()),
    ];
    let rows = kinds
        .iter()
        .map(|kind| BarRow {
            label: format!("{} {}", outcome_glyph(kind), kind.label()),
            color: outcome_color(kind),
            count: state
                .board
                .outcome_count(|o| std::mem::discriminant(o) == std::mem::discriminant(kind)),
        })
        .filter(|row| {
            row.count > 0 || row.label.ends_with("passed") || row.label.ends_with("failed")
        })
        .collect();
    Section {
        title: "Repetitions",
        rows,
    }
}

fn rewards(state: &EvalState) -> Section {
    let tally = &state.tally;
    // Binary graders put every reward in the end buckets: show only buckets
    // that hold a reward, plus out-of-range ones.
    let mut rows: Vec<BarRow> = (0..REWARD_BUCKETS)
        .filter(|bucket| tally.rewards[*bucket] > 0)
        .map(|bucket| {
            #[allow(clippy::cast_precision_loss)]
            let lo = bucket as f64 / REWARD_BUCKETS as f64;
            #[allow(clippy::cast_precision_loss)]
            let hi = (bucket + 1) as f64 / REWARD_BUCKETS as f64;
            let close = if bucket + 1 == REWARD_BUCKETS {
                ']'
            } else {
                ')'
            };
            BarRow {
                label: format!("[{lo:.1}, {hi:.1}{close}"),
                color: if bucket + 1 == REWARD_BUCKETS {
                    Ansi::Green.rgb()
                } else if bucket == 0 {
                    Ansi::Red.rgb()
                } else {
                    Ansi::Yellow.rgb()
                },
                count: tally.rewards[bucket],
            }
        })
        .collect();
    if tally.rewards_out_of_range > 0 {
        rows.push(BarRow {
            label: "outside [0, 1]".into(),
            color: TEXT_MUTED,
            count: tally.rewards_out_of_range,
        });
    }
    Section {
        title: "Rewards",
        rows,
    }
}

fn stops(state: &EvalState) -> Section {
    let mut stops: Vec<(&String, &usize)> = state.tally.stops.iter().collect();
    stops.sort_by(|a, b| b.1.cmp(a.1).then(a.0.cmp(b.0)));
    let mut rows: Vec<BarRow> = stops
        .iter()
        .take(MAX_STOPS)
        .map(|(label, count)| BarRow {
            label: (*label).clone(),
            color: if label.as_str() == "submitted" {
                Ansi::Green.rgb()
            } else {
                Ansi::Cyan.rgb()
            },
            count: **count,
        })
        .collect();
    let other: usize = stops.iter().skip(MAX_STOPS).map(|(_, c)| **c).sum();
    if other > 0 {
        rows.push(BarRow {
            label: "other".into(),
            color: TEXT_MUTED,
            count: other,
        });
    }
    Section {
        title: "Agent stops",
        rows,
    }
}

impl OutcomesPanel {
    fn draw_section(p: &mut Painter<'_>, area: Rect, y: &mut u16, section: &Section) {
        if section.rows.is_empty() || *y >= area.bottom() {
            return;
        }
        let muted = TextStyle::fg(TEXT_MUTED);
        p.spans(
            area.x,
            *y,
            &[Span::new(
                section.title,
                TextStyle::fg(Ansi::Cyan.rgb()).bold(),
            )],
            None,
            BACKGROUND,
            BACKGROUND,
        );
        *y += 1;
        let total: usize = section.rows.iter().map(|r| r.count).sum();
        let max = section
            .rows
            .iter()
            .map(|r| r.count)
            .max()
            .unwrap_or(0)
            .max(1);
        let label_w = section
            .rows
            .iter()
            .map(|r| crate::tui::text::width(&r.label))
            .max()
            .unwrap_or(0)
            .min(24);
        // label, space, bar, space, "count  pct"
        let tail_w = 13;
        let bar_w = usize::from(area.width)
            .saturating_sub(label_w + 2 + tail_w)
            .max(4);
        for row in &section.rows {
            if *y >= area.bottom() {
                return;
            }
            #[allow(clippy::cast_precision_loss)]
            let share = row.count as f64 / total.max(1) as f64;
            #[allow(clippy::cast_precision_loss)]
            let scale = row.count as f64 / max as f64;
            let mut spans = fit(
                &[Span::new(row.label.clone(), TextStyle::NONE)],
                label_w,
                Justify::Left,
                TextStyle::NONE,
            );
            spans.push(Span::new(" ", TextStyle::NONE));
            spans.push(Span::new(block_bar(bar_w, scale), TextStyle::fg(row.color)));
            spans.push(Span::new(format!(" {:>5}", row.count), TextStyle::NONE));
            spans.push(Span::new(format!(" {:>5.1}%", share * 100.0), muted));
            p.spans(area.x, *y, &spans, None, BACKGROUND, BACKGROUND);
            *y += 1;
        }
        *y += 1;
    }
}

impl EvalPanel for OutcomesPanel {
    fn title(&self, _cx: &EvalContext<'_>) -> Cow<'static, str> {
        Cow::Borrowed("Outcomes")
    }

    fn render(&mut self, cx: &EvalContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        let state = cx.state;
        if state.board.finished_count() + state.board.not_run_count() == 0 {
            center_message(p, inner, "No outcomes yet.");
            return;
        }
        let area = Rect::new(
            inner.x + 1,
            inner.y,
            inner.width.saturating_sub(2),
            inner.height,
        );
        let mut y = area.y;
        for section in [classification(state), rewards(state), stops(state)] {
            Self::draw_section(p, area, &mut y, &section);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::eval::model::EvalEvent;
    use crate::tui::eval::state::tests::{finish, plan, start};
    use ratatui::buffer::Buffer;

    #[test]
    fn sections_scale_bars_to_their_largest_count() {
        let mut state = EvalState::new(0.0);
        state.apply(EvalEvent::Plan(plan(4, 1, 1)), 0.0);
        for (trial, outcome) in [
            Outcome::Passed,
            Outcome::Passed,
            Outcome::Failed,
            Outcome::Infrastructure("docker".into()),
        ]
        .into_iter()
        .enumerate()
        {
            state.apply(start(trial, 0), 0.0);
            state.apply(finish(trial, 0, outcome), 1.0);
        }
        let area = Rect::new(0, 0, 50, 16);
        let mut buf = Buffer::empty(area);
        OutcomesPanel.render(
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
        assert!(rows[0].contains("Repetitions"), "{rows:#?}");
        let passed = &rows[1];
        assert!(
            passed.contains("● passed") && passed.contains("2  50.0%"),
            "{rows:#?}"
        );
        // The largest row fills its bar; half of it fills half.
        let full = passed.matches('█').count();
        let half = rows[2].matches('█').count();
        assert!(full == half * 2 || full == half * 2 + 1, "{rows:#?}");
        assert!(rows.iter().any(|r| r.contains("⊘ infra")), "{rows:#?}");
        assert!(rows.iter().any(|r| r.contains("Rewards")), "{rows:#?}");
        assert!(rows.iter().any(|r| r.contains("[0.9, 1.0]")), "{rows:#?}");
        assert!(rows.iter().any(|r| r.contains("submitted")), "{rows:#?}");
    }
}
