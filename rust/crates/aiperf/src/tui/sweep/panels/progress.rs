// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Sweep Progress: status, run progress, timing, and a per-cell trial strip.

use std::borrow::Cow;

use ratatui::layout::Rect;

use crate::tui::format::{elapsed, eta};
use crate::tui::panels::progress::SPINNER;
use crate::tui::style::{Ansi, BACKGROUND, FOREGROUND, TEXT_MUTED, TextStyle};
use crate::tui::sweep::model::SweepOrder;
use crate::tui::sweep::state::{Stage, SweepRunStatus, SweepState};
use crate::tui::sweep::{SweepContext, SweepPanel};
use crate::tui::text::{Justify, Painter, Span, fit, width};
use crate::tui::widgets::bar::rich_bar;
use crate::tui::widgets::grid::{GridRow, grid};

/// Sweep Progress panel state.
#[derive(Debug, Default)]
pub struct ProgressPanel;

fn spinner(mono: f64) -> char {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = (mono.max(0.0) / 0.08) as usize;
    SPINNER[n % SPINNER.len()]
}

fn status(state: &SweepState, mono: f64) -> Vec<Span> {
    let green = TextStyle::fg(Ansi::Green.rgb());
    let yellow = TextStyle::fg(Ansi::Yellow.rgb());
    let (done, total) = (state.completed_runs(), state.total_label());
    match state.stage {
        Stage::Finished if state.is_cancelled => {
            vec![Span::new(
                format!("Cancelled after {done} of {total} runs"),
                yellow,
            )]
        }
        Stage::Finished if state.failed_runs() > 0 => vec![Span::new(
            format!("Complete · {} failed", state.failed_runs()),
            TextStyle::fg(Ansi::Red.rgb()),
        )],
        Stage::Finished => vec![Span::new("Complete", green)],
        Stage::Cooldown { until } => {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let left = (until - mono).max(0.0).ceil() as u64;
            vec![Span::new(
                format!("Cooldown {left}s before run {} of {total}", done + 1),
                yellow,
            )]
        }
        Stage::Running => match state.current {
            Some(run) => {
                let label = state
                    .plan
                    .cells
                    .get(run.cell)
                    .map_or("", |c| c.label.as_str());
                let mut text = format!(
                    "{} Running run {} of {total} · {label}",
                    spinner(mono),
                    done + 1
                );
                if state.plan.trials > 1 {
                    text.push_str(&format!(
                        " · trial {} of {}",
                        run.trial + 1,
                        state.plan.trials
                    ));
                }
                vec![Span::new(text, green)]
            }
            None => vec![Span::new("Starting...", TextStyle::fg(TEXT_MUTED))],
        },
    }
}

fn trial_glyph(status: SweepRunStatus, mono: f64) -> Span {
    match status {
        SweepRunStatus::Pending => Span::new("○", TextStyle::fg(TEXT_MUTED)),
        SweepRunStatus::Running => {
            Span::new(spinner(mono).to_string(), TextStyle::fg(Ansi::Green.rgb()))
        }
        SweepRunStatus::Succeeded => Span::new("●", TextStyle::fg(Ansi::Green.rgb())),
        SweepRunStatus::Failed => Span::new("✖", TextStyle::fg(Ansi::Red.rgb())),
        SweepRunStatus::Cancelled => Span::new("⊘", TextStyle::fg(Ansi::Yellow.rgb())),
        SweepRunStatus::Skipped => Span::new("·", TextStyle::fg(TEXT_MUTED)),
    }
}

impl ProgressPanel {
    fn rows(state: &SweepState, mono: f64, bar_cells: usize) -> Vec<GridRow> {
        let (done, total) = (state.completed_runs(), state.total_label());
        let mut bar = rich_bar(bar_cells, state.fraction() * 100.0);
        bar.push(Span::new(
            format!(" {:>3.0}%", state.fraction() * 100.0),
            TextStyle::fg(Ansi::Magenta.rgb()),
        ));
        bar.push(Span::new(
            format!("  {done} of {total} runs"),
            TextStyle::NONE,
        ));
        let order = match state.plan.order {
            SweepOrder::Repeated => "repeated",
            SweepOrder::Independent => "independent",
        };
        let trials = format!(
            "{} trial{} per cell",
            state.plan.trials,
            if state.plan.trials == 1 { "" } else { "s" },
        );
        let mut plan = match state.plan.max_cells {
            Some(max) => format!(
                "search · {} of up to {max} proposals · {trials}",
                state.plan.cells.len()
            ),
            None => format!(
                "{} cell{} · {trials} · {order}",
                state.plan.cells.len(),
                if state.plan.cells.len() == 1 { "" } else { "s" },
            ),
        };
        if state.plan.trials > 1 {
            plan.push_str(&format!(
                " · {:.0}% confidence",
                state.plan.confidence_level * 100.0
            ));
        }
        let mut runs = vec![Span::new(
            format!("{} succeeded", state.succeeded_runs()),
            TextStyle::fg(Ansi::Green.rgb()),
        )];
        if state.failed_runs() > 0 {
            runs.push(Span::new(" · ", TextStyle::NONE));
            runs.push(Span::new(
                format!("{} failed", state.failed_runs()),
                TextStyle::fg(Ansi::Red.rgb()),
            ));
        }
        vec![
            GridRow::text("Status:".into(), status(state, mono)),
            GridRow::markup("Progress:".into(), bar),
            GridRow::markup(
                "Elapsed:".into(),
                vec![Span::new(
                    elapsed(Some(state.elapsed(mono))),
                    TextStyle::NONE,
                )],
            ),
            GridRow::markup(
                "ETA:".into(),
                vec![Span::new(eta(state.eta(mono)), TextStyle::NONE)],
            ),
            GridRow::markup(
                "Cells:".into(),
                vec![Span::new(
                    format!(
                        "{} of {} complete",
                        state.completed_cells(),
                        state.plan.cells.len()
                    ),
                    TextStyle::NONE,
                )],
            ),
            GridRow::markup("Runs:".into(), runs),
            GridRow::markup("Plan:".into(), vec![Span::new(plan, TextStyle::NONE)]),
        ]
    }

    /// The per-cell trial strip, windowed to keep the running cell visible.
    fn strip(state: &SweepState, p: &mut Painter<'_>, area: Rect, mono: f64) {
        let rows = usize::from(area.height);
        let count = state.cells.len();
        if rows == 0 || count == 0 {
            return;
        }
        let focus = state.current.map_or_else(
            || {
                state
                    .cells
                    .iter()
                    .position(|c| c.report.is_none())
                    .unwrap_or(count - 1)
            },
            |run| run.cell,
        );
        let first = focus
            .saturating_sub(rows / 2)
            .min(count.saturating_sub(rows));
        let number_w = width(&count.to_string());
        let label_w = state
            .plan
            .cells
            .iter()
            .map(|c| width(&c.label))
            .max()
            .unwrap_or(0);
        let label_style = TextStyle::fg(Ansi::Cyan.rgb());
        for (offset, (cell, plan)) in state
            .cells
            .iter()
            .zip(&state.plan.cells)
            .enumerate()
            .skip(first)
            .take(rows)
        {
            let is_current = state.current.is_some_and(|run| run.cell == offset);
            let marker = if is_current { "▶" } else { " " };
            let mut line = vec![
                Span::new(marker, TextStyle::fg(Ansi::Green.rgb()).bold()),
                Span::new(
                    format!(" {:>number_w$} ", offset + 1),
                    TextStyle::fg(TEXT_MUTED),
                ),
            ];
            line.extend(fit(
                &[Span::new(
                    plan.label.clone(),
                    if is_current {
                        label_style.bold()
                    } else {
                        label_style
                    },
                )],
                label_w,
                Justify::Left,
                TextStyle::NONE,
            ));
            line.push(Span::new("  ", TextStyle::NONE));
            for (i, trial) in cell.trials.iter().enumerate() {
                if i > 0 {
                    line.push(Span::new(" ", TextStyle::NONE));
                }
                line.push(trial_glyph(*trial, mono));
            }
            let y = area.y + u16::try_from(offset - first).unwrap_or(0);
            p.spans(area.x, y, &line, Some(FOREGROUND), BACKGROUND, BACKGROUND);
        }
    }
}

impl SweepPanel for ProgressPanel {
    fn title(&self, _cx: &SweepContext<'_>) -> Cow<'static, str> {
        Cow::Borrowed("Sweep Progress")
    }

    fn render(&mut self, cx: &SweepContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        let content = Rect::new(
            inner.x + 1,
            inner.y,
            inner.width.saturating_sub(2),
            inner.height,
        );
        let bar_cells = usize::from(content.width).saturating_sub(30).clamp(10, 40);
        let rows = Self::rows(cx.state, cx.mono, bar_cells);
        let grid_h = u16::try_from(rows.len()).unwrap_or(0).min(content.height);
        grid(
            &mut p.sub(content),
            Rect::new(content.x, content.y, content.width, grid_h),
            &rows,
        );
        // A blank row, then the strip in whatever height remains.
        let strip_y = content.y + grid_h + 1;
        if strip_y < content.bottom() {
            let area = Rect::new(
                content.x,
                strip_y,
                content.width,
                content.bottom() - strip_y,
            );
            Self::strip(cx.state, &mut p.sub(area), area, cx.mono);
        }
    }
}
