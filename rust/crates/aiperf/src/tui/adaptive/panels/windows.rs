// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Measurement Windows: every window, oldest first and following the newest
//! like the log viewer.

use std::borrow::Cow;

use ratatui::layout::Rect;

use super::{control_text, verdict_color, verdict_text};
use crate::tui::adaptive::model::ControllerPhase;
use crate::tui::adaptive::{AdaptiveContext, AdaptivePanel};
use crate::tui::format::grouped;
use crate::tui::style::{Ansi, TEXT_MUTED, TextStyle};
use crate::tui::text::{Justify, Painter, Span};
use crate::tui::widgets::table;

/// Measurement Windows panel state.
#[derive(Debug, Default)]
pub struct WindowsPanel {
    scroll: table::FollowScroll,
    /// The phase the scroll belongs to; a new phase (a new run's) starts
    /// following its newest rows again.
    phase: Option<(Option<String>, String)>,
}

impl AdaptivePanel for WindowsPanel {
    fn title(&self, _cx: &AdaptiveContext<'_>) -> Cow<'static, str> {
        Cow::Borrowed("Measurement Windows")
    }

    fn render(&mut self, cx: &AdaptiveContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        let is_same_phase = self.phase.as_ref().is_some_and(|(run, name)| {
            run.as_deref() == cx.phase.run.as_deref() && *name == cx.phase.phase_name
        });
        if !is_same_phase {
            self.scroll = table::FollowScroll::default();
            self.phase = Some((cx.phase.run.clone(), cx.phase.phase_name.clone()));
        }
        let variable = cx
            .phase
            .latest()
            .map_or("control", |w| w.control_variable.as_str());
        let sla_header = cx
            .selected_sla()
            .map_or_else(|| "SLA".to_owned(), |s| s.label());
        let header = [
            "#",
            "Time",
            "Stage",
            variable,
            "Verdict",
            "Next",
            "OK",
            "Err",
            "req/s",
            "Latency p95 (ms)",
            "TTFT p95 (ms)",
            "ITL p95 (ms)",
            sla_header.as_str(),
            "Reason",
        ];
        let mut justify = vec![Justify::Right; header.len()];
        justify[2] = Justify::Left;
        justify[4] = Justify::Left;
        justify[13] = Justify::Left;
        let muted = TextStyle::fg(TEXT_MUTED);
        let value = |v: Option<f64>, precision: usize| {
            v.map_or_else(
                || Span::new("—", muted),
                |v| Span::new(grouped(v, precision), TextStyle::NONE),
            )
        };
        let ms = |v: Option<f64>| value(v, 2);
        let rows: Vec<Vec<Span>> = cx
            .phase
            .windows
            .iter()
            .map(|w| {
                let stage = match w.controller_phase {
                    ControllerPhase::Discover => {
                        Span::new("discover", TextStyle::fg(Ansi::Cyan.rgb()))
                    }
                    ControllerPhase::Sustain => {
                        Span::new("sustain", TextStyle::fg(Ansi::Yellow.rgb()))
                    }
                    ControllerPhase::Complete => {
                        Span::new("complete", TextStyle::fg(Ansi::Green.rgb()))
                    }
                };
                // Each value is colored by its own threshold, not the window's verdict.
                let sla = w.slas.get(cx.sla_index()).and_then(|s| {
                    let observed = s.observed?;
                    let passes = s.passes(observed);
                    Some((observed, passes))
                });
                let sla = sla.map_or_else(
                    || Span::new("—", muted),
                    |(observed, passes)| {
                        let color = if passes { Ansi::Green } else { Ansi::Red };
                        Span::new(grouped(observed, 2), TextStyle::fg(color.rgb()))
                    },
                );
                vec![
                    Span::new((w.iteration + 1).to_string(), muted),
                    Span::new(format!("{:.0}s", w.elapsed_s), TextStyle::NONE),
                    stage,
                    Span::new(
                        control_text(w.control_value),
                        TextStyle::fg(Ansi::White.rgb()).bold(),
                    ),
                    Span::new(
                        verdict_text(w.verdict),
                        TextStyle::fg(verdict_color(w.verdict)),
                    ),
                    w.next_control_value.map_or_else(
                        || Span::new("", TextStyle::NONE),
                        |v| {
                            Span::new(
                                format!("→ {}", control_text(v)),
                                TextStyle::fg(Ansi::Cyan.rgb()),
                            )
                        },
                    ),
                    Span::new(w.completed.to_string(), TextStyle::NONE),
                    Span::new(
                        w.errors.to_string(),
                        if w.errors > 0 {
                            TextStyle::fg(Ansi::Red.rgb())
                        } else {
                            muted
                        },
                    ),
                    value(w.throughput_rps, 1),
                    ms(w.latency_p95_ms),
                    ms(w.ttft_p95_ms),
                    ms(w.itl_p95_ms),
                    sla,
                    Span::new(
                        w.outcome
                            .as_ref()
                            .map(|(_, reason)| reason.clone())
                            .or_else(|| w.rejection_reason.clone())
                            .unwrap_or_default(),
                        muted,
                    ),
                ]
            })
            .collect();
        table::render(p, inner, &header, &justify, &rows, self.scroll.for_render());
    }

    fn scroll(&mut self, dx: isize, dy: isize) {
        self.scroll.by(dx, dy);
    }
}
