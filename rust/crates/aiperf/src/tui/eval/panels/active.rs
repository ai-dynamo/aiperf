// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Active Trials: every executing trial, oldest first, with its stage,
//! time in stage, wall-budget use, and model activity.

use std::borrow::Cow;

use ratatui::layout::Rect;

use super::{compact, latency, spinner, stage_color};
use crate::tui::eval::state::live::LiveTrial;
use crate::tui::eval::{EvalContext, EvalPanel};
use crate::tui::format::elapsed;
use crate::tui::style::{Ansi, BAR_BACK, ERROR, TEXT_MUTED, TextStyle, WARNING};
use crate::tui::text::{Justify, Painter, Span};
use crate::tui::widgets::bar::textual_bar;
use crate::tui::widgets::frame::center_message;
use crate::tui::widgets::table;

/// Cells of the wall-budget bar.
const BUDGET_CELLS: usize = 10;

/// Active Trials panel state.
#[derive(Debug, Default)]
pub struct ActivePanel {
    scroll: table::Scroll,
}

fn stage_cell(live: &LiveTrial, mono: f64) -> Span {
    match live.stage {
        Some(stage) => Span::new(
            format!("{} {}", spinner(mono), stage.label()),
            TextStyle::fg(stage_color(stage)),
        ),
        None => Span::new(
            format!("{} starting", spinner(mono)),
            TextStyle::fg(TEXT_MUTED),
        ),
    }
}

/// The wall-budget bar: green under half, yellow under 90%, red beyond.
fn budget_cell(live: &LiveTrial, mono: f64) -> Vec<Span> {
    let (Some(started), Some(budget)) = (live.started, live.budget.wall_s) else {
        return vec![Span::new("—", TextStyle::fg(TEXT_MUTED))];
    };
    if budget <= 0.0 {
        return vec![Span::new("—", TextStyle::fg(TEXT_MUTED))];
    }
    let fraction = ((mono - started) / budget).clamp(0.0, 1.0);
    let color = if fraction < 0.5 {
        Ansi::Green.rgb()
    } else if fraction < 0.9 {
        WARNING
    } else {
        ERROR
    };
    let mut spans = textual_bar(
        BUDGET_CELLS,
        fraction,
        TextStyle::fg(color),
        TextStyle::fg(BAR_BACK),
    );
    spans.push(Span::new(
        format!(" {:>3.0}%", fraction * 100.0),
        TextStyle::fg(color),
    ));
    spans
}

impl EvalPanel for ActivePanel {
    fn title(&self, cx: &EvalContext<'_>) -> Cow<'static, str> {
        Cow::Owned(format!(
            "Active Trials ({} of {})",
            cx.state.live.len(),
            cx.state.plan.concurrency
        ))
    }

    fn render(&mut self, cx: &EvalContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        let state = cx.state;
        if state.live.is_empty() {
            let message = if state.is_admission_paused {
                "Admission paused: waiting for the environment probes to pass..."
            } else if state.plan.repetitions.is_empty() {
                "Waiting for the eval run plan..."
            } else {
                "No trials executing."
            };
            center_message(p, inner, message);
            return;
        }
        let has_profiles = state.plan.profiles.len() > 1;
        let has_repetitions = state.plan.repetitions.iter().any(|t| t.repetition > 0);
        let mut header = vec!["Task"];
        let mut justify = vec![Justify::Left];
        if has_profiles {
            header.push("Profile");
            justify.push(Justify::Left);
        }
        if has_repetitions {
            header.push("Rep");
            justify.push(Justify::Right);
        }
        header.extend([
            "Try",
            "Stage",
            "In Stage",
            "Elapsed",
            "Budget",
            "Calls",
            "Tokens In",
            "Tokens Out",
            "Last Call",
        ]);
        justify.extend([
            Justify::Right,
            Justify::Left,
            Justify::Right,
            Justify::Right,
            Justify::Left,
            Justify::Right,
            Justify::Right,
            Justify::Right,
            Justify::Right,
        ]);
        let muted = TextStyle::fg(TEXT_MUTED);
        let rows: Vec<Vec<Vec<Span>>> = state
            .live
            .by_start()
            .into_iter()
            .map(|(at, live)| {
                let mut row = vec![vec![Span::new(
                    state.task_of(at.repetition_row_index),
                    TextStyle::fg(Ansi::White.rgb()),
                )]];
                if has_profiles {
                    row.push(vec![Span::new(
                        state.profile_of(at.repetition_row_index),
                        TextStyle::fg(Ansi::Cyan.rgb()),
                    )]);
                }
                if has_repetitions {
                    let repetition = state
                        .plan
                        .repetitions
                        .get(at.repetition_row_index)
                        .map_or(0, |t| t.repetition);
                    row.push(vec![Span::new(
                        (repetition + 1).to_string(),
                        TextStyle::NONE,
                    )]);
                }
                let mut trial = (at.trial_index + 1).to_string();
                if live.is_verify_only {
                    trial.push_str(" v");
                }
                row.push(vec![Span::new(
                    trial,
                    if at.trial_index > 0 {
                        TextStyle::fg(Ansi::Yellow.rgb())
                    } else {
                        TextStyle::NONE
                    },
                )]);
                row.push(vec![stage_cell(live, cx.mono)]);
                let since = |t: Option<f64>| {
                    t.map_or_else(
                        || Span::new("—", muted),
                        |t| Span::new(elapsed(Some((cx.mono - t).max(0.0))), TextStyle::NONE),
                    )
                };
                row.push(vec![since(live.stage_since)]);
                row.push(vec![since(live.started)]);
                row.push(budget_cell(live, cx.mono));
                let activity = live.activity;
                let calls = match live.budget.model_calls {
                    // A ceiling at Harbor's default is effectively unlimited.
                    Some(limit) if limit < 1_000_000 => {
                        format!("{} / {}", activity.calls, compact(u64::from(limit)))
                    }
                    _ => activity.calls.to_string(),
                };
                row.push(vec![Span::new(
                    calls,
                    if activity.failed_calls > 0 {
                        TextStyle::fg(WARNING)
                    } else {
                        TextStyle::NONE
                    },
                )]);
                row.push(vec![Span::new(
                    compact(activity.input_tokens),
                    TextStyle::NONE,
                )]);
                row.push(vec![Span::new(
                    compact(activity.output_tokens),
                    TextStyle::NONE,
                )]);
                row.push(vec![activity.last_latency_s.map_or_else(
                    || Span::new("—", muted),
                    |s| Span::new(latency(s), TextStyle::NONE),
                )]);
                row
            })
            .collect();
        table::render(p, inner, &header, &justify, &rows, &mut self.scroll);
    }

    fn scroll(&mut self, dx: isize, dy: isize) {
        self.scroll.by(dx, dy);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::eval::model::{Activity, Budget, EvalEvent, Stage};
    use crate::tui::eval::state::EvalState;
    use crate::tui::eval::state::tests::{at, plan, start};
    use ratatui::buffer::Buffer;

    fn rows(state: &EvalState, mono: f64) -> (Buffer, Vec<String>) {
        let area = Rect::new(0, 0, 140, 6);
        let mut buf = Buffer::empty(area);
        ActivePanel::default().render(
            &EvalContext { state, mono },
            &mut Painter::new(&mut buf, area),
            area,
        );
        let text = (0..area.height)
            .map(|y| (0..area.width).map(|x| buf[(x, y)].symbol()).collect())
            .collect();
        (buf, text)
    }

    #[test]
    fn a_live_trial_shows_stage_budget_and_calls_under_their_headers() {
        let mut state = EvalState::new(0.0);
        state.apply(EvalEvent::Plan(plan(3, 1, 1)), 0.0);
        state.apply(start(0, 0), 0.0);
        state.apply(
            EvalEvent::Budget(
                at(0, 0),
                Budget {
                    model_calls: Some(50),
                    wall_s: Some(100.0),
                },
            ),
            0.0,
        );
        state.apply(EvalEvent::Stage(at(0, 0), Stage::Agent), 10.0);
        state.apply(
            EvalEvent::Activity(
                at(0, 0),
                Activity {
                    calls: 3,
                    input_tokens: 12_345,
                    output_tokens: 678,
                    last_latency_s: Some(1.25),
                    ..Activity::default()
                },
            ),
            20.0,
        );
        let (buf, text) = rows(&state, 60.0);
        let (header, row) = (&text[0], &text[1]);
        assert!(row.contains("task-00") && row.contains("agent"), "{row}");
        assert!(row.contains("50.0s") && row.contains(" 1m "), "{row}");
        assert!(row.contains(" 60%") && row.contains("12.3k"), "{row}");
        // Right-justified columns end where their header ends.
        let end = |line: &str, needle: &str| {
            line.find(needle)
                .map(|byte| line[..byte].chars().count() + needle.chars().count())
        };
        assert_eq!(end(header, "Calls"), end(row, "3 / 50"), "{header}\n{row}");
        assert_eq!(
            end(header, "Last Call"),
            end(row, "1.2s"),
            "{header}\n{row}"
        );
        // Past half the wall budget the bar warns.
        let x = u16::try_from(row.chars().position(|c| c == '%').expect("budget %")).expect("x");
        assert_eq!(buf[(x, 1)].fg, crate::tui::style::rgb(WARNING));
    }

    #[test]
    fn no_live_trials_says_why() {
        let mut state = EvalState::new(0.0);
        let (_, text) = rows(&state, 0.0);
        assert!(
            text.iter()
                .any(|l| l.contains("Waiting for the eval run plan"))
        );
        state.apply(EvalEvent::Plan(plan(1, 1, 1)), 0.0);
        state.apply(EvalEvent::AdmissionPaused(true), 0.0);
        let (_, text) = rows(&state, 0.0);
        assert!(text.iter().any(|l| l.contains("Admission paused")));
    }
}
