// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Run History: every finished run, oldest first and following the newest
//! like the log viewer, with its duration, outcome, and its own throughput
//! and chart-axis latency.

use std::borrow::Cow;

use ratatui::layout::Rect;

use super::headline_value;
use crate::tui::format::elapsed;
use crate::tui::style::{Ansi, TEXT_MUTED, TextStyle};
use crate::tui::sweep::model::{HEADLINES, RunOutcome, THROUGHPUT};
use crate::tui::sweep::{SweepContext, SweepPanel};
use crate::tui::text::{Justify, Painter, Span};
use crate::tui::widgets::frame::center_message;
use crate::tui::widgets::table;

/// Inner widths below which the latency header drops its unit.
const COMPACT_BELOW: u16 = 72;

/// Run History panel state.
#[derive(Debug, Default)]
pub struct HistoryPanel {
    scroll: table::FollowScroll,
}

impl SweepPanel for HistoryPanel {
    fn title(&self, _cx: &SweepContext<'_>) -> Cow<'static, str> {
        Cow::Borrowed("Run History")
    }

    fn render(&mut self, cx: &SweepContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        let state = cx.state;
        if state.history.is_empty() {
            center_message(p, inner, "No runs finished yet.");
            return;
        }
        let latency = &HEADLINES[cx.view.latency];
        let throughput = &HEADLINES[THROUGHPUT];
        // One swept parameter is its own column (its value per run), a
        // single-trial plan has no Trial column, and a narrow panel drops the
        // latency header's unit.
        let single_param = (state.plan.params.len() == 1).then(|| state.plan.params[0].as_str());
        let has_trials = state.plan.trials > 1;
        let latency_header = if inner.width < COMPACT_BELOW {
            latency.header.to_owned()
        } else {
            format!("{} ({})", latency.header, latency.unit)
        };
        // A plain multi-run has one unnamed configuration: no column for it.
        let has_configuration = !state.plan.params.is_empty();
        let mut header = vec!["Run"];
        let mut justify = vec![Justify::Right];
        if has_configuration {
            header.push(single_param.unwrap_or("Configuration"));
            justify.push(Justify::Left);
        }
        if has_trials {
            header.push("Trial");
            justify.push(Justify::Right);
        }
        header.extend(["Duration", "Outcome", "Throughput", latency_header.as_str()]);
        justify.extend([
            Justify::Right,
            Justify::Left,
            Justify::Right,
            Justify::Right,
        ]);
        let muted = TextStyle::fg(TEXT_MUTED);
        let value = |v: Option<f64>, h| {
            v.map_or_else(
                || Span::new("—", muted),
                |v| Span::new(headline_value(h, v), TextStyle::fg(Ansi::White.rgb())),
            )
        };
        let rows: Vec<Vec<Span>> = state
            .history
            .iter()
            .map(|record| {
                let report = &record.report;
                let outcome = match &report.outcome {
                    RunOutcome::Succeeded => Span::new("● ok", TextStyle::fg(Ansi::Green.rgb())),
                    RunOutcome::Failed(error) => {
                        Span::new(format!("✖ {error}"), TextStyle::fg(Ansi::Red.rgb()))
                    }
                    RunOutcome::Cancelled => {
                        Span::new("⊘ cancel", TextStyle::fg(Ansi::Yellow.rgb()))
                    }
                };
                let configuration =
                    state
                        .plan
                        .cells
                        .get(report.cell)
                        .map_or_else(String::new, |c| {
                            if single_param.is_some() {
                                c.values.first().cloned().unwrap_or_default()
                            } else {
                                c.label.clone()
                            }
                        });
                let mut row = vec![Span::new(record.number.to_string(), muted)];
                if has_configuration {
                    row.push(Span::new(configuration, TextStyle::fg(Ansi::Cyan.rgb())));
                }
                if has_trials {
                    row.push(Span::new((report.trial + 1).to_string(), TextStyle::NONE));
                }
                row.extend([
                    Span::new(elapsed(Some(record.seconds)), TextStyle::NONE),
                    outcome,
                    value(report.values[THROUGHPUT], throughput),
                    value(report.values[cx.view.latency], latency),
                ]);
                row
            })
            .collect();
        table::render(p, inner, &header, &justify, &rows, self.scroll.for_render());
    }

    fn scroll(&mut self, dx: isize, dy: isize) {
        self.scroll.by(dx, dy);
    }
}
