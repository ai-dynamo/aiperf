// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Evaluation status: lifecycle, steps, progress, timing, pass rate, live
//! concurrency by stage, and model activity.

use std::borrow::Cow;

use ratatui::layout::Rect;

use super::{compact, latency, percent, spinner, stage_color};
use crate::tui::eval::model::{Outcome, PrepPhase};
use crate::tui::eval::state::{EvalState, Lifecycle};
use crate::tui::eval::{EvalContext, EvalPanel};
use crate::tui::format::{elapsed, eta};
use crate::tui::style::{Ansi, ERROR, TEXT_MUTED, TextStyle, WARNING};
use crate::tui::text::{Painter, Span};
use crate::tui::widgets::bar::rich_bar;
use crate::tui::widgets::grid::{GridRow, grid, grid_height};

/// Cells the progress bars take before their labels.
const BAR_CELLS: usize = 24;

/// Evaluation status panel.
#[derive(Debug, Default)]
pub struct StatusPanel;

fn lifecycle(state: &EvalState, mono: f64) -> Vec<Span> {
    let green = TextStyle::fg(Ansi::Green.rgb());
    let yellow = TextStyle::fg(Ansi::Yellow.rgb());
    if let Some(why) = &state.unavailable {
        return vec![Span::new(
            format!("Live view unavailable ({why}); use aiperf eval status"),
            TextStyle::fg(ERROR),
        )];
    }
    if state.is_cancelling && !matches!(state.lifecycle, Lifecycle::Closed { .. }) {
        return vec![Span::new(
            format!("{} Cancelling · retiring live trials", spinner(mono)),
            yellow,
        )];
    }
    match state.lifecycle {
        Lifecycle::Preparing => {
            let step = state.phase.map_or("starting", PrepPhase::label);
            vec![Span::new(
                format!("{} Preparing · {step}", spinner(mono)),
                TextStyle::fg(Ansi::Cyan.rgb()),
            )]
        }
        Lifecycle::Running if state.is_admission_paused => vec![Span::new(
            format!(
                "{} Admission paused · environment probes failing; live trials continue",
                spinner(mono)
            ),
            TextStyle::fg(WARNING),
        )],
        Lifecycle::Running if state.phase == Some(PrepPhase::Report) => vec![Span::new(
            format!("{} Assembling the report", spinner(mono)),
            green,
        )],
        Lifecycle::Running => vec![Span::new(
            format!(
                "{} Running · {} active of {}",
                spinner(mono),
                state.live.len(),
                state.plan.concurrency
            ),
            green,
        )],
        Lifecycle::Closed { is_complete: true } => vec![Span::new("Complete", green)],
        Lifecycle::Closed { is_complete: false } => vec![Span::new(
            "Incomplete · resume with aiperf eval resume",
            yellow,
        )],
    }
}

fn steps(state: &EvalState, mono: f64) -> Vec<Span> {
    let mut spans = Vec::new();
    let is_closed = matches!(state.lifecycle, Lifecycle::Closed { .. });
    for step in PrepPhase::ALL {
        let is_current = state.phase == Some(step) && !is_closed;
        let is_seen = state.phases_seen.contains(&step);
        // A step that never started before a later one does not apply to
        // this command (resume has no preflight; a YAML run has no dataset
        // resolution): leave it out.
        if !is_seen && state.phase.is_some_and(|phase| phase > step) {
            continue;
        }
        // Eligibility is opt-in: it appears only once it runs.
        if step == PrepPhase::Eligibility && !is_seen {
            continue;
        }
        let (glyph, style) = if is_current {
            (
                spinner(mono).to_string(),
                TextStyle::fg(Ansi::Cyan.rgb()).bold(),
            )
        } else if is_seen {
            ("✓".to_owned(), TextStyle::fg(Ansi::Green.rgb()))
        } else {
            ("○".to_owned(), TextStyle::fg(TEXT_MUTED))
        };
        if !spans.is_empty() {
            spans.push(Span::new(" ", TextStyle::NONE));
        }
        spans.push(Span::new(glyph, style));
        spans.push(Span::new(
            format!(" {}", step.label()),
            if is_current {
                style
            } else {
                TextStyle::fg(TEXT_MUTED)
            },
        ));
    }
    spans
}

fn bar(fraction: f64, label: String) -> Vec<Span> {
    let mut spans = rich_bar(BAR_CELLS, fraction * 100.0);
    spans.push(Span::new(
        format!(" {:>3.0}%", fraction * 100.0),
        TextStyle::fg(Ansi::Magenta.rgb()),
    ));
    spans.push(Span::new(format!("  {label}"), TextStyle::NONE));
    spans
}

fn counts(state: &EvalState) -> Vec<Span> {
    let board = &state.board;
    let entries: [(usize, &str, TextStyle); 7] = [
        (state.passed(), "passed", TextStyle::fg(Ansi::Green.rgb())),
        (
            board.outcome_count(|o| matches!(o, Outcome::Failed)),
            "failed",
            TextStyle::fg(Ansi::Red.rgb()),
        ),
        (
            board.outcome_count(|o| matches!(o, Outcome::Excluded(_))),
            "excluded",
            TextStyle::fg(TEXT_MUTED),
        ),
        (
            state.unscored(),
            "unscored",
            TextStyle::fg(Ansi::Yellow.rgb()),
        ),
        (
            board.outcome_count(|o| matches!(o, Outcome::Infrastructure(_))),
            "infra",
            TextStyle::fg(WARNING),
        ),
        (
            board.outcome_count(|o| matches!(o, Outcome::HarnessFault(_))),
            "harness",
            TextStyle::fg(ERROR),
        ),
        (board.not_run_count(), "not run", TextStyle::fg(TEXT_MUTED)),
    ];
    let mut spans = Vec::new();
    for (count, label, style) in entries {
        // The pass/fail pair always shows; the rest only once they occur.
        if count == 0 && !matches!(label, "passed" | "failed") {
            continue;
        }
        if !spans.is_empty() {
            spans.push(Span::new(" · ", TextStyle::fg(TEXT_MUTED)));
        }
        spans.push(Span::new(format!("{count} {label}"), style));
    }
    spans
}

fn concurrency(state: &EvalState) -> Vec<Span> {
    let mut spans = vec![Span::new(
        format!(
            "{} of {} · peak {}",
            state.live.len(),
            state.plan.concurrency,
            state.live.peak
        ),
        TextStyle::NONE,
    )];
    for (stage, count) in state.live.stage_counts() {
        let (label, style) = stage.map_or(("starting", TextStyle::fg(TEXT_MUTED)), |stage| {
            (stage.label(), TextStyle::fg(stage_color(stage)))
        });
        spans.push(Span::new(" · ", TextStyle::fg(TEXT_MUTED)));
        spans.push(Span::new(format!("{count} {label}"), style));
    }
    spans
}

/// Each endpoint profile's provisional pass rate, for A/B comparison.
fn profiles(state: &EvalState) -> Vec<Span> {
    let mut spans = Vec::new();
    for (name, passed, graded) in state.profile_pass_counts() {
        if !spans.is_empty() {
            spans.push(Span::new(" · ", TextStyle::fg(TEXT_MUTED)));
        }
        spans.push(Span::new(name.to_owned(), TextStyle::fg(Ansi::Cyan.rgb())));
        #[allow(clippy::cast_precision_loss)]
        let rate = (graded > 0).then(|| percent(passed as f64 / graded as f64));
        spans.push(Span::new(
            format!(" {} ({passed}/{graded})", rate.as_deref().unwrap_or("—")),
            TextStyle::NONE,
        ));
    }
    spans
}

fn model(state: &EvalState) -> Vec<Span> {
    let activity = state.activity_total();
    let mut text = format!("{} calls", compact(u64::from(activity.calls)));
    if activity.failed_calls > 0 {
        text.push_str(&format!(" ({} failed)", activity.failed_calls));
    }
    text.push_str(&format!(
        " · {} in / {} out tokens",
        compact(activity.input_tokens),
        compact(activity.output_tokens)
    ));
    if let (Some(p50), Some(p90)) = (
        state.tally.latency_quantile(0.5),
        state.tally.latency_quantile(0.9),
    ) {
        text.push_str(&format!(
            " · recent p50 {} p90 {}",
            latency(p50),
            latency(p90)
        ));
    }
    vec![Span::new(text, TextStyle::NONE)]
}

impl StatusPanel {
    /// Rows the bordered panel needs at `width` cells to show every status
    /// row, wrapping included.
    #[must_use]
    pub fn height(state: &EvalState, width: u16) -> u16 {
        let inner = width.saturating_sub(4);
        let rows = grid_height(&Self::rows(state, 0.0), inner);
        u16::try_from(rows).unwrap_or(u16::MAX).saturating_add(2)
    }

    fn rows(state: &EvalState, mono: f64) -> Vec<GridRow> {
        let mut rows = vec![
            GridRow::text("Status:".into(), lifecycle(state, mono)),
            GridRow::markup("Steps:".into(), steps(state, mono)),
        ];
        if let Some(sources) = state.sources
            && sources.total > 0
        {
            #[allow(clippy::cast_precision_loss)]
            let fraction = sources.completed as f64 / sources.total as f64;
            let label = format!("{} of {} sources", sources.completed, sources.total);
            rows.push(GridRow::markup("Sources:".into(), bar(fraction, label)));
        }
        if let Some(images) = state.images
            && images.total > 0
        {
            #[allow(clippy::cast_precision_loss)]
            let fraction = images.settled as f64 / images.total as f64;
            let mut label = format!("{} of {} images", images.settled, images.total);
            if images.reused > 0 {
                label.push_str(&format!(" · {} reused", images.reused));
            }
            if images.failed > 0 {
                label.push_str(&format!(" · {} failed", images.failed));
            }
            rows.push(GridRow::markup("Images:".into(), bar(fraction, label)));
        }
        if state.lifecycle == Lifecycle::Preparing {
            rows.push(GridRow::markup(
                "Elapsed:".into(),
                vec![Span::new(
                    elapsed(Some(state.elapsed(mono))),
                    TextStyle::NONE,
                )],
            ));
            return rows;
        }
        let total = state.board.slots.len();
        let settled = state.board.finished_count() + state.board.not_run_count();
        rows.push(GridRow::markup(
            "Repetitions:".into(),
            bar(
                state.board.fraction(),
                format!(
                    "{settled} of {total} · {} pending",
                    state.board.pending_count()
                ),
            ),
        ));
        rows.push(GridRow::markup("Outcomes:".into(), counts(state)));
        let pass = state.pass_rate().map_or_else(
            || Span::new("—", TextStyle::fg(TEXT_MUTED)),
            |rate| {
                Span::new(
                    format!(
                        "{} · {} of {} graded so far",
                        percent(rate),
                        state.passed(),
                        state.scored() + state.unscored()
                    ),
                    TextStyle::fg(Ansi::Green.rgb()).bold(),
                )
            },
        );
        let mut pass = vec![pass];
        if let Some(mean) = state.tally.mean_reward() {
            pass.push(Span::new(
                format!(" · mean reward {mean:.3}"),
                TextStyle::NONE,
            ));
        }
        rows.push(GridRow::markup("Pass rate:".into(), pass));
        if state.plan.profiles.len() > 1 {
            rows.push(GridRow::markup("Profiles:".into(), profiles(state)));
        }
        rows.push(GridRow::markup("Active:".into(), concurrency(state)));
        rows.push(GridRow::markup("Model:".into(), model(state)));
        let mut timing = elapsed(Some(state.elapsed(mono)));
        if let Some(rate) = state.throughput_per_minute(mono) {
            timing.push_str(&format!(" · {rate:.1} trials/min"));
        }
        rows.push(GridRow::markup(
            "Elapsed:".into(),
            vec![Span::new(timing, TextStyle::NONE)],
        ));
        let eta_text = match state.eta() {
            _ if state.plan.is_regrade => "unavailable for a regrade".to_owned(),
            None if state.lifecycle == Lifecycle::Running
                && state.history.recent_durations(3).len() < 3 =>
            {
                "estimated after 3 finished trials".to_owned()
            }
            estimate => eta(estimate),
        };
        rows.push(GridRow::markup(
            "ETA:".into(),
            vec![Span::new(eta_text, TextStyle::NONE)],
        ));
        let mut events = vec![Span::new(
            format!(
                "{} retr{}",
                state.retries,
                if state.retries == 1 { "y" } else { "ies" }
            ),
            TextStyle::NONE,
        )];
        if state.pauses > 0 {
            events.push(Span::new(
                format!(
                    " · {} admission pause{}",
                    state.pauses,
                    if state.pauses == 1 { "" } else { "s" }
                ),
                TextStyle::fg(WARNING),
            ));
        }
        for (profile, reason) in &state.aborted {
            let name = state
                .plan
                .profiles
                .get(*profile)
                .map_or("?", String::as_str);
            events.push(Span::new(
                format!(" · {name} aborted ({reason})"),
                TextStyle::fg(ERROR),
            ));
        }
        rows.push(GridRow::markup("Events:".into(), events));
        rows
    }
}

impl EvalPanel for StatusPanel {
    fn title(&self, _cx: &EvalContext<'_>) -> Cow<'static, str> {
        Cow::Borrowed("Evaluation")
    }

    fn render(&mut self, cx: &EvalContext<'_>, p: &mut Painter<'_>, inner: Rect) {
        let area = Rect::new(
            inner.x + 1,
            inner.y,
            inner.width.saturating_sub(2),
            inner.height,
        );
        grid(p, area, &Self::rows(cx.state, cx.mono));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::eval::model::{EvalEvent, SourcesProgress};
    use crate::tui::eval::state::tests::{finish, plan, start};
    use ratatui::buffer::Buffer;

    fn text(state: &EvalState) -> String {
        let area = Rect::new(0, 0, 120, 14);
        let mut buf = Buffer::empty(area);
        StatusPanel.render(
            &EvalContext { state, mono: 30.0 },
            &mut Painter::new(&mut buf, area),
            area,
        );
        (0..area.height)
            .map(|y| {
                (0..area.width)
                    .map(|x| buf[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn preparing_shows_steps_then_running_shows_counts_and_rate() {
        let mut state = EvalState::new(0.0);
        state.apply(EvalEvent::Phase(PrepPhase::Sources), 1.0);
        let screen = text(&state);
        assert!(screen.contains("Preparing · sources"), "{screen}");
        // Steps that do not apply (none before sources ran) are left out.
        assert!(!screen.contains("resolve"), "{screen}");
        state.apply(EvalEvent::Plan(plan(3, 1, 1)), 2.0);
        state.apply(start(0, 0), 2.0);
        state.apply(start(1, 0), 2.0);
        state.apply(finish(0, 0, Outcome::Passed), 10.0);
        state.apply(finish(1, 0, Outcome::Failed), 10.0);
        let screen = text(&state);
        assert!(screen.contains("1 passed · 1 failed"), "{screen}");
        assert!(screen.contains("50.0% · 1 of 2 graded so far"), "{screen}");
        assert!(screen.contains("mean reward 0.500"), "{screen}");
        assert!(screen.contains("2 of 3 · 1 pending"), "{screen}");
        assert!(!screen.contains("preflight"), "{screen}");
        assert!(
            screen.contains("estimated after 3 finished trials"),
            "{screen}"
        );
    }

    #[test]
    fn preparing_shows_sources_progress_before_images() {
        let mut state = EvalState::new(0.0);
        state.apply(EvalEvent::Phase(PrepPhase::Sources), 1.0);
        // Nothing to acquire yet: no row.
        state.apply(EvalEvent::Sources(SourcesProgress::default()), 1.0);
        assert!(!text(&state).contains("Sources:"));
        state.apply(
            EvalEvent::Sources(SourcesProgress {
                completed: 2,
                total: 5,
            }),
            2.0,
        );
        let screen = text(&state);
        assert!(screen.contains("Sources:"), "{screen}");
        assert!(screen.contains("2 of 5 sources"), "{screen}");
        // The Sources row precedes the Images row.
        let sources_at = screen.find("Sources:").expect("sources row");
        state.apply(
            EvalEvent::Images(crate::tui::eval::model::ImageProgress {
                settled: 1,
                total: 4,
                ..crate::tui::eval::model::ImageProgress::default()
            }),
            3.0,
        );
        let screen = text(&state);
        let images_at = screen.find("Images:").expect("images row");
        assert!(sources_at < images_at, "{screen}");
    }
}
