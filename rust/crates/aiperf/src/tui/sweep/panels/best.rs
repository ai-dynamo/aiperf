// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Best Configurations: the winning cell per headline metric and the Pareto
//! frontier path for the chart's latency axis.

use std::borrow::Cow;

use ratatui::layout::Rect;

use super::headline_value;
use crate::tui::style::{Ansi, BACKGROUND, TEXT_MUTED, TextStyle, dim};
use crate::tui::sweep::model::HEADLINES;
use crate::tui::sweep::{SweepContext, SweepPanel};
use crate::tui::text::{Painter, Span};
use crate::tui::widgets::frame::center_message;
use crate::tui::widgets::grid::{GridRow, grid};

/// Best Configurations panel state.
#[derive(Debug, Default)]
pub struct BestPanel;

impl SweepPanel for BestPanel {
    fn title(&self, _cx: &SweepContext<'_>) -> Cow<'static, str> {
        Cow::Borrowed("Best Configurations")
    }

    fn render(&mut self, cx: &SweepContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        let state = cx.state;
        if state.completed_cells() == 0 {
            center_message(p, inner, "Waiting for the first completed cell...");
            return;
        }
        let muted = TextStyle::fg(TEXT_MUTED);
        let mut rows: Vec<GridRow> = HEADLINES
            .iter()
            .enumerate()
            .map(|(h, headline)| {
                let label = format!(
                    "{} {}:",
                    if headline.is_higher_better {
                        "Peak"
                    } else {
                        "Best"
                    },
                    headline.header
                );
                let value = state.best(h).and_then(|cell| {
                    let stat = state.cells[cell].report.as_ref()?.stats[h]?;
                    let mut spans = vec![
                        Span::new(
                            format!("{} {}", headline_value(headline, stat.value), headline.unit),
                            TextStyle::fg(Ansi::Green.rgb()),
                        ),
                        Span::new("  ", TextStyle::NONE),
                        Span::new(
                            state.plan.cells[cell].label.clone(),
                            TextStyle::fg(Ansi::Cyan.rgb()),
                        ),
                    ];
                    // One trial has no spread; never show it as ±0. A
                    // single-trial plan already says so on its Plan line.
                    match stat.cv {
                        Some(cv) => {
                            spans.push(Span::new(format!("  cv {:.1}%", cv * 100.0), muted));
                        }
                        None if state.plan.trials > 1 => {
                            spans.push(Span::new("  1 trial", muted));
                        }
                        None => {}
                    }
                    Some(spans)
                });
                GridRow::markup(label, value.unwrap_or_else(|| vec![Span::new("—", muted)]))
            })
            .collect();
        let frontier = state.frontier(cx.view.latency);
        let mut path: Vec<(f64, usize)> = frontier
            .iter()
            .enumerate()
            .filter(|(_, on)| **on)
            .filter_map(|(cell, _)| Some((state.display_point(cell, cx.view.latency)?.0, cell)))
            .collect();
        path.sort_by(|a, b| a.0.total_cmp(&b.0));
        // One swept parameter reads compactly as `name: 1 → 4 → 16`;
        // incomplete cells (provisional points) are dimmed.
        let is_single = state.plan.params.len() == 1;
        let mut spans = Vec::new();
        if is_single && !path.is_empty() {
            spans.push(Span::new(format!("{}: ", state.plan.params[0]), muted));
        }
        for (i, (_, cell)) in path.iter().enumerate() {
            if i > 0 {
                spans.push(Span::new(" → ", muted));
            }
            let plan = &state.plan.cells[*cell];
            let text = if is_single {
                plan.values.first().cloned().unwrap_or_default()
            } else {
                plan.label.clone()
            };
            let green = Ansi::Green.rgb();
            let color = if state.cells[*cell].report.is_some() {
                green
            } else {
                dim(green, BACKGROUND)
            };
            spans.push(Span::new(text, TextStyle::fg(color)));
        }
        // The frontier includes incomplete cells at their running mean
        // (dimmed); the best values above are from completed cells only.
        if path
            .iter()
            .any(|(_, cell)| state.cells[*cell].report.is_none())
        {
            spans.push(Span::new("  (dim: provisional)", muted));
        }
        rows.push(GridRow::markup(
            format!("Frontier ({}):", HEADLINES[cx.view.latency].header),
            spans,
        ));
        let content = Rect::new(
            inner.x + 1,
            inner.y,
            inner.width.saturating_sub(2),
            inner.height,
        );
        grid(&mut p.sub(content), content, &rows);
    }
}
