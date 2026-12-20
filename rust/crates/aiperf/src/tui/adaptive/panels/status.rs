// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Adaptive Scale: the controller's stage, control value, boundary, window
//! verdicts, the binding SLA, and the outcome.

use std::borrow::Cow;

use ratatui::layout::Rect;

use super::{control_text, verdict_color, verdict_text};
use crate::tui::adaptive::model::{ControllerPhase, Outcome, Verdict};
use crate::tui::adaptive::{AdaptiveContext, AdaptivePanel};
use crate::tui::format::{elapsed, grouped};
use crate::tui::style::{Ansi, TEXT_MUTED, TextStyle};
use crate::tui::text::{Painter, Span};
use crate::tui::widgets::grid::{GridRow, grid};

/// Inner widths below which the verdict counts abbreviate.
const NARROW_BELOW: u16 = 50;

/// Adaptive Scale panel state.
#[derive(Debug, Default)]
pub struct StatusPanel;

impl AdaptivePanel for StatusPanel {
    fn title(&self, _cx: &AdaptiveContext<'_>) -> Cow<'static, str> {
        Cow::Borrowed("Adaptive Scale")
    }

    fn render(&mut self, cx: &AdaptiveContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        let phase = cx.phase;
        let Some(latest) = phase.latest() else {
            return;
        };
        let muted = TextStyle::fg(TEXT_MUTED);
        // The window that ended the phase was measured in its last stage, but
        // the controller is complete once an outcome exists.
        let controller_phase = if latest.outcome.is_some() {
            ControllerPhase::Complete
        } else {
            latest.controller_phase
        };
        let (stage, stage_color) = match controller_phase {
            ControllerPhase::Discover => ("Discover · stepping up until an SLA fails", Ansi::Cyan),
            ControllerPhase::Sustain => ("Sustain · holding the last passing value", Ansi::Yellow),
            ControllerPhase::Complete => ("Complete", Ansi::Green),
        };
        let mut control = vec![Span::new(
            format!(
                "{} {}",
                latest.control_variable,
                control_text(latest.control_value)
            ),
            TextStyle::fg(Ansi::White.rgb()).bold(),
        )];
        if let Some(next) = latest.next_control_value {
            control.push(Span::new(" → ", muted));
            control.push(Span::new(
                control_text(next),
                TextStyle::fg(Ansi::Cyan.rgb()).bold(),
            ));
        }
        let bound = |value: Option<f64>, color: Ansi| {
            value.map_or_else(
                || Span::new("—", muted),
                |v| Span::new(control_text(v), TextStyle::fg(color.rgb())),
            )
        };
        let mut windows = vec![Span::new(
            format!("{} ", phase.windows.len() + phase.dropped),
            TextStyle::NONE,
        )];
        let is_narrow = inner.width < NARROW_BELOW;
        for verdict in [Verdict::Pass, Verdict::Fail, Verdict::Inconclusive] {
            let text = match verdict {
                Verdict::Inconclusive if is_narrow => "inc.",
                _ => verdict_text(verdict),
            };
            windows.push(Span::new(" · ", muted));
            windows.push(Span::new(
                format!("{} {text}", phase.count(verdict)),
                TextStyle::fg(verdict_color(verdict)),
            ));
        }
        // Most important first: a short panel clips from the bottom.
        let mut rows = vec![
            GridRow::markup(
                "Phase:".into(),
                vec![Span::new(phase.title(), TextStyle::NONE)],
            ),
            GridRow::text(
                "Controller:".into(),
                vec![Span::new(stage, TextStyle::fg(stage_color.rgb()))],
            ),
        ];
        if let Some((outcome, reason)) = &latest.outcome {
            let (text, color) = match outcome {
                Outcome::Completed => ("Completed", Ansi::Green),
                Outcome::Incomplete => ("Incomplete", Ansi::Yellow),
                Outcome::Failed => ("Failed", Ansi::Red),
            };
            rows.push(GridRow::markup(
                "Outcome:".into(),
                vec![
                    Span::new(text, TextStyle::fg(color.rgb()).bold()),
                    // Reason codes read (and wrap) as words.
                    Span::new(format!(" · {}", reason.replace('_', " ")), muted),
                ],
            ));
        }
        rows.extend([
            GridRow::markup("Control:".into(), control),
            GridRow::markup(
                "Boundary:".into(),
                vec![
                    Span::new("last pass ", muted),
                    bound(latest.last_passing_value, Ansi::Green),
                    Span::new(" · first fail ", muted),
                    bound(latest.first_failing_value, Ansi::Red),
                ],
            ),
        ]);
        let binding = latest
            .binding_sla
            .as_ref()
            .and_then(|key| latest.slas.iter().find(|s| &s.key == key))
            .or_else(|| latest.slas.first());
        if let Some(sla) = binding {
            let mut spans = vec![Span::new(sla.label(), TextStyle::fg(Ansi::Cyan.rgb()))];
            if let (Some(observed), Some(margin)) = (sla.observed, sla.margin()) {
                // As the controller judges it: a strict bound fails at zero margin.
                let color = if sla.passes(observed) {
                    Ansi::Green
                } else {
                    Ansi::Red
                };
                spans.push(Span::new(
                    format!("  observed {}", grouped(observed, 2)),
                    TextStyle::NONE,
                ));
                spans.push(Span::new(
                    format!("  margin {:+.1}%", margin * 100.0),
                    TextStyle::fg(color.rgb()),
                ));
            }
            rows.push(GridRow::markup("Binding SLA:".into(), spans));
        }
        rows.extend([
            GridRow::markup("Windows:".into(), windows),
            GridRow::markup(
                "Latest:".into(),
                vec![
                    Span::new(
                        verdict_text(latest.verdict),
                        TextStyle::fg(verdict_color(latest.verdict)).bold(),
                    ),
                    Span::new(
                        latest
                            .rejection_reason
                            .as_ref()
                            .map_or_else(String::new, |r| format!(" ({r})")),
                        muted,
                    ),
                    Span::new(
                        format!(
                            " · {} ok · {} err · {} req/s",
                            latest.completed,
                            latest.errors,
                            latest
                                .throughput_rps
                                .map_or_else(|| "—".to_owned(), |v| grouped(v, 1))
                        ),
                        TextStyle::NONE,
                    ),
                ],
            ),
            GridRow::markup(
                "Elapsed:".into(),
                vec![Span::new(elapsed(Some(latest.elapsed_s)), TextStyle::NONE)],
            ),
        ]);
        let content = Rect::new(
            inner.x + 1,
            inner.y,
            inner.width.saturating_sub(2),
            inner.height,
        );
        grid(&mut p.sub(content), content, &rows);
    }
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use ratatui::buffer::Buffer;

    use super::*;
    use crate::tui::adaptive::AdaptiveView;
    use crate::tui::adaptive::state::PhaseWindows;
    use crate::tui::adaptive::state::tests::window;

    /// The binding SLA's margin text color for one window observed at `p95`.
    fn margin_color(is_strict: bool, p95: f64) -> ratatui::style::Color {
        let mut w = window(0, 4.0, Verdict::Fail, p95);
        w.slas[0].is_strict = is_strict;
        let phase = PhaseWindows {
            run: None,
            phase_name: "profiling".into(),
            windows: VecDeque::from([w]),
            dropped: 0,
            id: 1,
        };
        let cx = AdaptiveContext {
            phase: &phase,
            view: AdaptiveView::default(),
            mono: 0.0,
        };
        let area = Rect::new(0, 0, 120, 20);
        let mut buf = Buffer::empty(area);
        StatusPanel.render(&cx, &mut Painter::new(&mut buf, area), area);
        let (x, y) = (0..area.height)
            .find_map(|y| {
                let row: String = (0..area.width).map(|x| buf[(x, y)].symbol()).collect();
                let byte = row.find("margin")?;
                Some((u16::try_from(row[..byte].chars().count()).ok()?, y))
            })
            .expect("margin shown");
        buf[(x, y)].fg
    }

    #[test]
    fn a_strict_sla_at_its_threshold_colors_its_margin_as_a_fail() {
        let red = crate::tui::style::rgb(Ansi::Red.rgb());
        let green = crate::tui::style::rgb(Ansi::Green.rgb());
        assert_eq!(margin_color(false, 100.0), green);
        assert_eq!(margin_color(true, 100.0), red);
    }
}
