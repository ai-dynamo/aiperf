// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Throughput vs Latency: completed cells as numbered points (incomplete cells
//! dimmed at their provisional mean), every succeeded trial as a faint dot,
//! and the Pareto frontier joined in throughput order.

use std::borrow::Cow;

use ratatui::layout::Rect;

use crate::tui::style::{Ansi, BACKGROUND, TEXT_MUTED, TextStyle, dim};
use crate::tui::sweep::model::{HEADLINES, THROUGHPUT};
use crate::tui::sweep::{SweepContext, SweepPanel};
use crate::tui::text::{Painter, Span, spans_width};
use crate::tui::widgets::frame::center_message;
use crate::tui::widgets::plot::{Axis, Mark, PointLabel, Series, plot};

/// Throughput vs Latency panel state.
#[derive(Debug, Default)]
pub struct ChartPanel;

impl SweepPanel for ChartPanel {
    fn title(&self, cx: &SweepContext<'_>) -> Cow<'static, str> {
        Cow::Owned(format!(
            "Throughput vs {}",
            HEADLINES[cx.view.latency].header
        ))
    }

    fn render(&mut self, cx: &SweepContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        let latency = cx.view.latency;
        let state = cx.state;
        // (cell, point, is_final): completed cells, and incomplete cells at
        // their provisional mean.
        let cells: Vec<(usize, (f64, f64), bool)> = (0..state.cells.len())
            .filter_map(|i| {
                let point = state.display_point(i, latency)?;
                Some((i, point, state.cells[i].report.is_some()))
            })
            .filter(|(_, (x, y), _)| x.is_finite() && y.is_finite())
            .collect();
        let trials: Vec<(f64, f64)> = state
            .cells
            .iter()
            .flat_map(|c| &c.trial_values)
            .filter_map(|v| Some((v[THROUGHPUT]?, v[latency]?)))
            .filter(|(x, y)| x.is_finite() && y.is_finite())
            .collect();
        if cells.is_empty() && trials.is_empty() {
            center_message(p, inner, "Waiting for the first completed run...");
            return;
        }
        let frontier = state.frontier(latency);
        let mut on_frontier: Vec<(f64, f64)> = cells
            .iter()
            .filter(|(i, _, _)| frontier[*i])
            .map(|(_, pt, _)| *pt)
            .collect();
        on_frontier.sort_by(|a, b| a.0.total_cmp(&b.0));
        let (green, cyan) = (Ansi::Green.rgb(), Ansi::Cyan.rgb());
        let (dim_green, dim_cyan) = (dim(green, BACKGROUND), dim(cyan, BACKGROUND));
        let color = |is_frontier: bool, is_final: bool| match (is_frontier, is_final) {
            (true, true) => green,
            (true, false) => dim_green,
            (false, true) => cyan,
            (false, false) => dim_cyan,
        };
        let mut series = vec![
            Series {
                points: trials.clone(),
                color: TEXT_MUTED,
                mark: Mark::Dot,
                priority: 0,
            },
            Series {
                points: on_frontier,
                color: green,
                mark: Mark::Line,
                priority: 1,
            },
        ];
        // Final points draw over provisional ones, frontier over the rest.
        for (priority, (is_frontier, is_final)) in [2, 3, 4, 5].into_iter().zip([
            (false, false),
            (true, false),
            (false, true),
            (true, true),
        ]) {
            series.push(Series {
                points: cells
                    .iter()
                    .filter(|(i, _, f)| frontier[*i] == is_frontier && *f == is_final)
                    .map(|(_, pt, _)| *pt)
                    .collect(),
                color: color(is_frontier, is_final),
                mark: Mark::Block,
                priority,
            });
        }
        let labels: Vec<PointLabel> = cells
            .iter()
            .map(|(i, pt, is_final)| PointLabel {
                at: *pt,
                text: (i + 1).to_string(),
                style: TextStyle::fg(color(frontier[*i], *is_final)).bold(),
            })
            .collect();
        let all = cells
            .iter()
            .map(|(_, pt, _)| *pt)
            .chain(trials.iter().copied());
        let (mut x_min, mut x_max, mut y_min, mut y_max) = (
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::INFINITY,
            f64::NEG_INFINITY,
        );
        for (x, y) in all {
            (x_min, x_max, y_min, y_max) = (x_min.min(x), x_max.max(x), y_min.min(y), y_max.max(y));
        }
        let (x_h, y_h) = (&HEADLINES[THROUGHPUT], &HEADLINES[latency]);
        let area = Rect::new(
            inner.x + 1,
            inner.y,
            inner.width.saturating_sub(2),
            inner.height,
        );
        plot(
            p,
            area,
            &Axis {
                title: format!("Output Token {} ({})", x_h.header, x_h.unit),
                min: x_min,
                max: x_max,
            },
            &Axis {
                title: format!("{} ({})", y_h.header, y_h.unit),
                min: y_min,
                max: y_max,
            },
            &series,
            &labels,
        );
        // Legend on the title row, right-aligned.
        let legend = [
            Span::new("■", TextStyle::fg(cyan)),
            Span::new(" cell  ", TextStyle::fg(TEXT_MUTED)),
            Span::new("■", TextStyle::fg(dim_cyan)),
            Span::new(" provisional  ", TextStyle::fg(TEXT_MUTED)),
            Span::new("━", TextStyle::fg(green)),
            Span::new(" frontier  ", TextStyle::fg(TEXT_MUTED)),
            Span::new("·", TextStyle::fg(TEXT_MUTED)),
            Span::new(" trial", TextStyle::fg(TEXT_MUTED)),
        ];
        let w = u16::try_from(spans_width(&legend)).unwrap_or(u16::MAX);
        if w + 24 <= area.width {
            p.spans(
                area.right() - w,
                area.y,
                &legend,
                None,
                BACKGROUND,
                BACKGROUND,
            );
        }
    }
}
