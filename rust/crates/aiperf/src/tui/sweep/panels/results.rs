// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sweep Results: one row per cell with the headline metrics (mean ± CV across
//! trials), the best value per column highlighted, and Pareto membership.

use std::borrow::Cow;

use ratatui::layout::Rect;

use super::headline_value;
use crate::tui::style::{Ansi, TEXT_MUTED, TextStyle};
use crate::tui::sweep::model::HEADLINES;
use crate::tui::sweep::state::{CellState, SweepRunStatus};
use crate::tui::sweep::{SweepContext, SweepPanel};
use crate::tui::text::{Justify, Painter, Span};
use crate::tui::widgets::table;

/// Sweep Results panel state.
#[derive(Debug, Default)]
pub struct ResultsPanel {
    scroll: table::Scroll,
}

fn status(cell: &CellState) -> Span {
    let has = |s| cell.trials.contains(&s);
    let (text, color) = if has(SweepRunStatus::Running) {
        ("running", Ansi::Green.rgb())
    } else if cell.report.is_some() {
        if cell.trials.iter().all(|t| *t == SweepRunStatus::Failed) {
            ("failed", Ansi::Red.rgb())
        } else if has(SweepRunStatus::Skipped) {
            ("converged", Ansi::Cyan.rgb())
        } else if has(SweepRunStatus::Failed) {
            ("partial", Ansi::Yellow.rgb())
        } else {
            ("done", Ansi::Green.rgb())
        }
    } else if has(SweepRunStatus::Cancelled) {
        ("cancelled", Ansi::Yellow.rgb())
    } else if cell.trials.iter().any(|t| *t != SweepRunStatus::Pending) {
        ("in progress", Ansi::Yellow.rgb())
    } else {
        ("pending", TEXT_MUTED)
    };
    Span::new(text, TextStyle::fg(color))
}

impl SweepPanel for ResultsPanel {
    fn title(&self, _cx: &SweepContext<'_>) -> Cow<'static, str> {
        Cow::Borrowed("Sweep Results")
    }

    fn render(&mut self, cx: &SweepContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        let state = cx.state;
        let headers: Vec<String> = std::iter::once("#".to_owned())
            .chain(state.plan.params.iter().cloned())
            .chain(
                HEADLINES
                    .iter()
                    .map(|h| format!("{} ({})", h.header, h.unit)),
            )
            .chain([
                "Trials".to_owned(),
                "Pareto".to_owned(),
                "Status".to_owned(),
            ])
            .collect();
        let header_refs: Vec<&str> = headers.iter().map(String::as_str).collect();
        let mut justify = vec![Justify::Right];
        justify.extend(state.plan.params.iter().map(|_| Justify::Right));
        justify.extend(HEADLINES.iter().map(|_| Justify::Right));
        justify.extend([Justify::Right, Justify::Center, Justify::Left]);
        let best: Vec<Option<usize>> = (0..HEADLINES.len()).map(|h| state.best(h)).collect();
        let frontier = state.frontier(cx.view.latency);
        let muted = TextStyle::fg(TEXT_MUTED);
        let rows: Vec<Vec<Span>> = state
            .cells
            .iter()
            .zip(&state.plan.cells)
            .enumerate()
            .map(|(i, (cell, plan))| {
                let mut row = vec![Span::new((i + 1).to_string(), muted)];
                row.extend(
                    plan.values
                        .iter()
                        .map(|v| Span::new(v.clone(), TextStyle::fg(Ansi::Cyan.rgb()).bold())),
                );
                for (h, headline) in HEADLINES.iter().enumerate() {
                    let stat = cell.report.as_ref().and_then(|r| r.stats[h]);
                    row.push(match stat {
                        Some(stat) => {
                            let mut text = headline_value(headline, stat.value);
                            if let Some(cv) = stat.cv {
                                text.push_str(&format!(" ±{:.1}%", cv * 100.0));
                            }
                            let style = if best[h] == Some(i) {
                                TextStyle::fg(Ansi::Green.rgb()).bold()
                            } else {
                                TextStyle::fg(Ansi::White.rgb())
                            };
                            Span::new(text, style)
                        }
                        // Running mean (and spread, once two trials ran).
                        None if cell.report.is_none() => cell.provisional(h).map_or_else(
                            || Span::new("—", muted),
                            |v| {
                                let mut text = headline_value(headline, v);
                                if let Some(cv) = cell.provisional_cv(h) {
                                    text.push_str(&format!(" ±{:.1}%", cv * 100.0));
                                }
                                Span::new(text, muted.italic())
                            },
                        ),
                        None => Span::new("—", muted),
                    });
                }
                let succeeded = cell
                    .trials
                    .iter()
                    .filter(|t| **t == SweepRunStatus::Succeeded)
                    .count();
                let planned = cell
                    .trials
                    .iter()
                    .filter(|t| **t != SweepRunStatus::Skipped)
                    .count();
                row.push(Span::new(format!("{succeeded}/{planned}"), TextStyle::NONE));
                row.push(if frontier[i] {
                    // A provisional point's membership can still change.
                    let color = if cell.report.is_some() {
                        Ansi::Green.rgb()
                    } else {
                        TEXT_MUTED
                    };
                    Span::new("★", TextStyle::fg(color).bold())
                } else {
                    Span::new("", TextStyle::NONE)
                });
                row.push(status(cell));
                row
            })
            .collect();
        let area = Rect::new(inner.x, inner.y, inner.width, inner.height);
        table::render(p, area, &header_refs, &justify, &rows, &mut self.scroll);
    }

    fn scroll(&mut self, dx: isize, dy: isize) {
        self.scroll.by(dx, dy);
    }
}
