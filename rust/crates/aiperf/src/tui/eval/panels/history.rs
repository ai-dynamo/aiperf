// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Finished Trials: every finished trial, oldest first and following the
//! newest like the log viewer, with its outcome, reward, stop, duration, and
//! model activity.

use std::borrow::Cow;

use ratatui::layout::Rect;

use super::{compact, outcome_color, outcome_span};
use crate::tui::eval::{EvalContext, EvalPanel};
use crate::tui::format::elapsed;
use crate::tui::style::{Ansi, TEXT_MUTED, TextStyle};
use crate::tui::text::{Justify, Painter, Span};
use crate::tui::widgets::frame::center_message;
use crate::tui::widgets::table;

/// Finished Trials panel state.
#[derive(Debug, Default)]
pub struct HistoryPanel {
    scroll: table::FollowScroll,
}

impl EvalPanel for HistoryPanel {
    fn title(&self, cx: &EvalContext<'_>) -> Cow<'static, str> {
        let history = &cx.state.history;
        let count = history.rows.len() + history.dropped;
        if history.dropped > 0 {
            Cow::Owned(format!(
                "Finished Trials ({count}, oldest {} not shown)",
                history.dropped
            ))
        } else {
            Cow::Owned(format!("Finished Trials ({count})"))
        }
    }

    fn render(&mut self, cx: &EvalContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        let state = cx.state;
        if state.history.rows.is_empty() {
            center_message(p, inner, "No trials finished yet.");
            return;
        }
        let has_profiles = state.plan.profiles.len() > 1;
        let has_repetitions = state.plan.repetitions.iter().any(|t| t.repetition > 0);
        let mut header = vec!["#", "Task"];
        let mut justify = vec![Justify::Right, Justify::Left];
        if has_profiles {
            header.push("Profile");
            justify.push(Justify::Left);
        }
        if has_repetitions {
            header.push("Rep");
            justify.push(Justify::Right);
        }
        // Numbers first and the free-text stop last, so a narrow panel clips
        // text rather than right-justified values; an outcome carries its
        // reason (an infrastructure cause) in the same cell.
        header.extend([
            "Try", "Outcome", "Reward", "Duration", "Calls", "Tokens", "Stop",
        ]);
        justify.extend([
            Justify::Right,
            Justify::Left,
            Justify::Right,
            Justify::Right,
            Justify::Right,
            Justify::Right,
            Justify::Left,
        ]);
        let muted = TextStyle::fg(TEXT_MUTED);
        let dash = || Span::new("—", muted);
        let rows: Vec<Vec<Vec<Span>>> = state
            .history
            .rows
            .iter()
            .map(|row| {
                let mut cells = vec![
                    Span::new(row.number.to_string(), muted),
                    Span::new(
                        state.task_of(row.at.repetition_row_index),
                        TextStyle::fg(Ansi::White.rgb()),
                    ),
                ];
                if has_profiles {
                    cells.push(Span::new(
                        state.profile_of(row.at.repetition_row_index),
                        TextStyle::fg(Ansi::Cyan.rgb()),
                    ));
                }
                if has_repetitions {
                    let repetition = state
                        .plan
                        .repetitions
                        .get(row.at.repetition_row_index)
                        .map_or(0, |t| t.repetition);
                    cells.push(Span::new((repetition + 1).to_string(), TextStyle::NONE));
                }
                let mut trial = (row.at.trial_index + 1).to_string();
                if row.is_verify_only {
                    trial.push_str(" v");
                }
                cells.push(Span::new(trial, TextStyle::NONE));
                let mut outcome = outcome_span(&row.outcome);
                if row.is_retried {
                    outcome.text.push_str(" ↻");
                }
                let mut outcome = vec![outcome];
                if let Some(detail) = row.outcome.detail() {
                    outcome.push(Span::new(format!(" ({detail})"), muted));
                }
                let mut cells: Vec<Vec<Span>> = cells.into_iter().map(|cell| vec![cell]).collect();
                cells.push(outcome);
                cells.push(vec![row.reward.map_or_else(dash, |r| {
                    Span::new(
                        format!("{r:.3}"),
                        TextStyle::fg(outcome_color(&row.outcome)),
                    )
                })]);
                cells.push(vec![row.seconds.map_or_else(dash, |s| {
                    Span::new(elapsed(Some(s)), TextStyle::NONE)
                })]);
                let activity = row.activity;
                if activity.calls == 0 {
                    cells.push(vec![dash()]);
                    cells.push(vec![dash()]);
                } else {
                    cells.push(vec![Span::new(activity.calls.to_string(), TextStyle::NONE)]);
                    cells.push(vec![Span::new(
                        format!(
                            "{} / {}",
                            compact(activity.input_tokens),
                            compact(activity.output_tokens)
                        ),
                        TextStyle::NONE,
                    )]);
                }
                cells.push(vec![
                    row.stop
                        .as_deref()
                        .map_or_else(dash, |s| Span::new(s, TextStyle::NONE)),
                ]);
                cells
            })
            .collect();
        table::render(p, inner, &header, &justify, &rows, self.scroll.for_render());
    }

    fn scroll(&mut self, dx: isize, dy: isize) {
        self.scroll.by(dx, dy);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::eval::model::{EvalEvent, Outcome, Retry};
    use crate::tui::eval::state::EvalState;
    use crate::tui::eval::state::tests::{at, finish, plan, start};
    use ratatui::buffer::Buffer;

    #[test]
    fn finished_trials_list_outcome_reward_retry_and_detail() {
        let mut state = EvalState::new(0.0);
        state.apply(EvalEvent::Plan(plan(2, 1, 1)), 0.0);
        state.apply(start(0, 0), 0.0);
        state.apply(finish(0, 0, Outcome::Passed), 75.0);
        state.apply(start(1, 0), 0.0);
        state.apply(
            finish(1, 0, Outcome::Infrastructure("environment_open".into())),
            5.0,
        );
        state.apply(
            EvalEvent::Retry(Retry {
                at: at(1, 0),
                cause: "environment_open".into(),
                is_verify_only: false,
            }),
            5.0,
        );
        let mut panel = HistoryPanel::default();
        let cx = EvalContext {
            state: &state,
            mono: 80.0,
        };
        assert_eq!(panel.title(&cx), "Finished Trials (2)");
        let area = Rect::new(0, 0, 140, 4);
        let mut buf = Buffer::empty(area);
        panel.render(&cx, &mut Painter::new(&mut buf, area), area);
        let line = |y: u16| -> String { (0..area.width).map(|x| buf[(x, y)].symbol()).collect() };
        let (first, second) = (line(1), line(2));
        assert!(
            first.contains("● passed") && first.contains("1.000"),
            "{first}"
        );
        assert!(
            first.contains("1m 15s") && first.contains("submitted"),
            "{first}"
        );
        assert!(second.contains("⊘ infra ↻"), "{second}");
        assert!(second.contains("environment_open"), "{second}");
    }
}
