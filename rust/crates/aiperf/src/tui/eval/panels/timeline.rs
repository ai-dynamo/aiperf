// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Progress Over Time: trials finished, scored, and passed against elapsed
//! trial time, as Braille step lines, with the planned total as a ceiling.

use std::borrow::Cow;

use ratatui::layout::Rect;

use crate::tui::eval::{EvalContext, EvalPanel};
use crate::tui::style::{Ansi, BACKGROUND, TEXT_MUTED, TextStyle};
use crate::tui::text::{Painter, Span, spans_width};
use crate::tui::widgets::frame::center_message;
use crate::tui::widgets::plot::{Axis, Mark, Series, plot};

/// Progress Over Time panel state.
#[derive(Debug, Default)]
pub struct TimelinePanel;

/// Points of a step line through `(at, value)` samples that starts at zero
/// and holds the latest value until `now`.
fn steps(samples: impl Iterator<Item = (f64, f64)>, now: f64) -> Vec<(f64, f64)> {
    let mut points = vec![(0.0, 0.0)];
    for (at, value) in samples {
        let previous = points.last().map_or(0.0, |p| p.1);
        points.push((at, previous));
        points.push((at, value));
    }
    let last = points.last().map_or(0.0, |p| p.1);
    points.push((now.max(points.last().map_or(0.0, |p| p.0)), last));
    points
}

impl EvalPanel for TimelinePanel {
    fn title(&self, _cx: &EvalContext<'_>) -> Cow<'static, str> {
        Cow::Borrowed("Progress Over Time")
    }

    fn render(&mut self, cx: &EvalContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        let state = cx.state;
        let timeline = &state.tally.timeline;
        let Some(now) = state.trials_elapsed(cx.mono) else {
            center_message(p, inner, "Waiting for the eval run plan...");
            return;
        };
        if timeline.is_empty() {
            center_message(p, inner, "Waiting for the first finished trial...");
            return;
        }
        let (green, cyan, white) = (Ansi::Green.rgb(), Ansi::Cyan.rgb(), Ansi::White.rgb());
        #[allow(clippy::cast_precision_loss)]
        let series = vec![
            Series {
                points: steps(timeline.iter().map(|t| (t.at, t.finished as f64)), now),
                color: white,
                mark: Mark::Line,
                priority: 1,
            },
            Series {
                points: steps(timeline.iter().map(|t| (t.at, t.scored as f64)), now),
                color: cyan,
                mark: Mark::Line,
                priority: 2,
            },
            Series {
                points: steps(timeline.iter().map(|t| (t.at, t.passed as f64)), now),
                color: green,
                mark: Mark::Line,
                priority: 3,
            },
        ];
        #[allow(clippy::cast_precision_loss)]
        let total = state.plan.repetitions.len().max(1) as f64;
        let area = Rect::new(
            inner.x + 1,
            inner.y,
            inner.width.saturating_sub(2),
            inner.height,
        );
        let (minutes, scale) = if now >= 180.0 {
            ("minutes", 60.0)
        } else {
            ("seconds", 1.0)
        };
        let series: Vec<Series> = series
            .into_iter()
            .map(|mut s| {
                s.points.iter_mut().for_each(|pt| pt.0 /= scale);
                s
            })
            .collect();
        plot(
            p,
            area,
            &Axis {
                title: format!("Elapsed ({minutes})"),
                min: 0.0,
                max: (now / scale).max(1.0),
            },
            &Axis {
                title: format!("Repetitions (of {total:.0})"),
                min: 0.0,
                max: total,
            },
            &series,
            &[],
        );
        let muted = TextStyle::fg(TEXT_MUTED);
        let legend = [
            Span::new("━", TextStyle::fg(white)),
            Span::new(" finished  ", muted),
            Span::new("━", TextStyle::fg(cyan)),
            Span::new(" scored  ", muted),
            Span::new("━", TextStyle::fg(green)),
            Span::new(" passed", muted),
        ];
        let w = u16::try_from(spans_width(&legend)).unwrap_or(u16::MAX);
        if w + 20 <= area.width {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn step_lines_rise_at_each_sample_and_hold_to_now() {
        assert_eq!(
            steps([(2.0, 1.0), (5.0, 3.0)].into_iter(), 9.0),
            vec![
                (0.0, 0.0),
                (2.0, 0.0),
                (2.0, 1.0),
                (5.0, 1.0),
                (5.0, 3.0),
                (9.0, 3.0)
            ]
        );
    }
}
