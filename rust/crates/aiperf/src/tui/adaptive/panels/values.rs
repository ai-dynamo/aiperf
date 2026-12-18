// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Control Values: each control value tried, in first-seen order, with its
//! windows by verdict, mean throughput, and mean observed selected SLA.

use std::borrow::Cow;

use ratatui::layout::Rect;

use super::{control_text, verdict_color};
use crate::tui::adaptive::model::Verdict;
use crate::tui::adaptive::{AdaptiveContext, AdaptivePanel};
use crate::tui::format::grouped;
use crate::tui::style::{Ansi, TEXT_MUTED, TextStyle};
use crate::tui::text::{Justify, Painter, Span};
use crate::tui::widgets::table;

/// Control Values panel state.
#[derive(Debug, Default)]
pub struct ValuesPanel {
    scroll: table::Scroll,
}

/// Per-value tallies.
#[derive(Debug, Default)]
struct Tally {
    value: f64,
    counts: [usize; 3],
    throughput: Vec<f64>,
    observed: Vec<f64>,
}

fn mean(values: &[f64]) -> Option<f64> {
    #[allow(clippy::cast_precision_loss)]
    (!values.is_empty()).then(|| values.iter().sum::<f64>() / values.len() as f64)
}

impl AdaptivePanel for ValuesPanel {
    fn title(&self, _cx: &AdaptiveContext<'_>) -> Cow<'static, str> {
        Cow::Borrowed("Control Values")
    }

    fn render(&mut self, cx: &AdaptiveContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        let mut tallies: Vec<Tally> = Vec::new();
        for w in &cx.phase.windows {
            let index = match tallies.iter().position(|t| t.value == w.control_value) {
                Some(index) => index,
                None => {
                    tallies.push(Tally {
                        value: w.control_value,
                        ..Tally::default()
                    });
                    tallies.len() - 1
                }
            };
            let tally = &mut tallies[index];
            tally.counts[match w.verdict {
                Verdict::Pass => 0,
                Verdict::Fail => 1,
                Verdict::Inconclusive => 2,
            }] += 1;
            if let Some(throughput) = w.throughput_rps.filter(|_| w.completed > 0) {
                tally.throughput.push(throughput);
            }
            if let Some(observed) = w.slas.get(cx.sla_index()).and_then(|s| s.observed) {
                tally.observed.push(observed);
            }
        }
        let latest = cx.phase.latest();
        let variable = latest.map_or("control", |w| w.control_variable.as_str());
        let sla = cx
            .selected_sla()
            .map_or_else(|| "SLA".to_owned(), |s| s.short_label());
        // A narrow panel keeps every value whole by abbreviating the verdicts.
        let [pass, fail, inconclusive] = if inner.width < 52 {
            ["P", "F", "I"]
        } else {
            ["Pass", "Fail", "Inc."]
        };
        let header = [variable, pass, fail, inconclusive, "req/s", sla.as_str()];
        let justify = [Justify::Right; 6];
        let muted = TextStyle::fg(TEXT_MUTED);
        let count = |n: usize, verdict| {
            if n == 0 {
                Span::new("·", muted)
            } else {
                Span::new(n.to_string(), TextStyle::fg(verdict_color(verdict)))
            }
        };
        let rows: Vec<Vec<Span>> = tallies
            .iter()
            .map(|t| {
                let is_current = latest.is_some_and(|w| w.control_value == t.value);
                let value_style = if is_current {
                    TextStyle::fg(Ansi::Cyan.rgb()).bold()
                } else {
                    TextStyle::fg(Ansi::White.rgb())
                };
                vec![
                    Span::new(control_text(t.value), value_style),
                    count(t.counts[0], Verdict::Pass),
                    count(t.counts[1], Verdict::Fail),
                    count(t.counts[2], Verdict::Inconclusive),
                    mean(&t.throughput).map_or_else(
                        || Span::new("—", muted),
                        |v| Span::new(grouped(v, 1), TextStyle::NONE),
                    ),
                    mean(&t.observed).map_or_else(
                        || Span::new("—", muted),
                        |v| Span::new(grouped(v, 2), TextStyle::NONE),
                    ),
                ]
            })
            .collect();
        table::render(p, inner, &header, &justify, &rows, &mut self.scroll);
    }

    fn scroll(&mut self, dx: isize, dy: isize) {
        self.scroll.by(dx, dy);
    }
}
