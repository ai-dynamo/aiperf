// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Profile Progress panel: Rich progress rows and the stats grid.

use ratatui::layout::Rect;

use super::{Panel, RenderContext};
use crate::tui::chrome::header::returned_percent;
use crate::tui::format::{elapsed, eta, grouped, grouped_int};
use crate::tui::model::PhaseStats;
use crate::tui::style::{Ansi, BACKGROUND, FOREGROUND, TextStyle};
use crate::tui::text::{Justify, Painter, Span, fit, width};
use crate::tui::widgets::bar::rich_bar;
use crate::tui::widgets::frame::{center_message, shrink_x};
use crate::tui::widgets::grid::{GridRow, collapse_widths, grid};

/// Rich `dots` spinner frames (80 ms per frame).
pub(crate) const SPINNER: [char; 10] = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏'];
/// Rich `BarColumn` default width.
const BAR_WIDTH: usize = 40;

/// One Rich progress task row.
#[derive(Clone, Debug, PartialEq)]
pub struct ProgressTask {
    /// Description.
    pub name: &'static str,
    /// Completed out of 100.
    pub completed: f64,
    /// Rendered green when the phase completed.
    pub is_complete: bool,
}

/// Snapshot of what the stats grid shows, captured at update time like the oracle.
#[derive(Clone, Debug, PartialEq)]
pub struct StatsView {
    /// The phase stats passed to `update_display`.
    pub stats: Option<PhaseStats>,
    /// Wall clock when the grid was built.
    pub built_at_ns: i64,
}

/// Progress panel state (`ProgressDashboard`).
#[derive(Debug, Default)]
pub struct ProgressPanel {
    tasks: Vec<ProgressTask>,
    /// When the spinner started: the first update with an unfinished task,
    /// as Rich's spinner starts when the oracle first renders the updated
    /// progress, not at a later screen layout.
    spinner_started_ns: Option<i64>,
    has_stats: bool,
    stats_view: Option<StatsView>,
    warmup: Option<PhaseStats>,
    profiling: Option<PhaseStats>,
    records: Option<PhaseStats>,
    is_cancelling: bool,
}

impl ProgressPanel {
    /// Warmup progress (`on_warmup_progress`).
    pub fn on_warmup_progress(&mut self, stats: PhaseStats, now_ns: i64) {
        self.on_requests_progress(stats, now_ns, "Warmup", "Warmup Grace");
        self.warmup = self.stats_view.as_ref().and_then(|v| v.stats);
    }

    /// Profiling progress (`on_profiling_progress`).
    pub fn on_profiling_progress(&mut self, stats: PhaseStats, now_ns: i64) {
        self.on_requests_progress(stats, now_ns, "Profiling", "Grace Period");
        self.profiling = self.stats_view.as_ref().and_then(|v| v.stats);
    }

    fn on_requests_progress(
        &mut self,
        stats: PhaseStats,
        now_ns: i64,
        name: &'static str,
        grace: &'static str,
    ) {
        self.has_stats = true;
        if stats.timeout_triggered {
            self.upsert_task(name, Some(100.0), true);
            let progress = grace_progress(&stats, now_ns);
            self.upsert_task(grace, Some(progress), stats.is_requests_complete());
        } else {
            let pct = stats.requests_progress_percent(now_ns);
            self.upsert_task(name, pct, stats.is_requests_complete());
        }
        self.start_spinner(now_ns);
        self.stats_view = Some(StatsView {
            stats: Some(stats),
            built_at_ns: now_ns,
        });
    }

    /// Records progress (`on_records_progress`).
    pub fn on_records_progress(&mut self, stats: PhaseStats, now_ns: i64) {
        if let Some(pct) = stats.records_progress_percent().filter(|p| *p > 0.0) {
            self.has_stats = true;
            self.upsert_task("Records", Some(pct), stats.is_records_complete());
            self.records = Some(stats);
            self.start_spinner(now_ns);
        }
        // The oracle redraws the grid with the profiling stats, not the records stats.
        self.stats_view = Some(StatsView {
            stats: self.profiling,
            built_at_ns: now_ns,
        });
    }

    /// Profiling stats seen so far.
    #[must_use]
    pub const fn profiling(&self) -> Option<&PhaseStats> {
        self.profiling.as_ref()
    }

    /// Show or clear the `Cancelling` status.
    pub fn set_cancelling(&mut self, is_cancelling: bool) {
        self.is_cancelling = is_cancelling;
    }

    // A new task is created *and* updated, so a phase seen once still shows its progress.
    fn upsert_task(&mut self, name: &'static str, completed: Option<f64>, is_complete: bool) {
        let index = match self.tasks.iter().position(|t| t.name == name) {
            Some(index) => index,
            None => {
                self.tasks.push(ProgressTask {
                    name,
                    completed: 0.0,
                    is_complete: false,
                });
                self.tasks.len() - 1
            }
        };
        let task = &mut self.tasks[index];
        if let Some(completed) = completed {
            task.completed = completed;
        }
        if is_complete {
            task.is_complete = true;
        }
    }

    fn start_spinner(&mut self, now_ns: i64) {
        if self.spinner_started_ns.is_none() && self.tasks.iter().any(|t| t.completed < 100.0) {
            self.spinner_started_ns = Some(now_ns);
        }
    }

    fn draw(&mut self, p: &mut Painter<'_>, inner: Rect, now_ns: i64) {
        // Container padding 0 1; progress Static margin 0 1; stats Static no margin.
        let content = shrink_x(inner, 1);
        let mut y = content.y;
        if !self.tasks.is_empty() {
            let desc_width = self.tasks.iter().map(|t| width(t.name)).max().unwrap_or(0);
            // Rich shrinks the widest column (the bar) when the row does not fit.
            let widths = collapse_widths(
                &[2, desc_width + 1, BAR_WIDTH + 1, 4],
                &[true; 4],
                usize::from(shrink_x(content, 1).width),
            );
            let bar_width = widths[2].saturating_sub(1);
            let frame_idx = self.spinner_started_ns.map_or(0, |start| {
                // 80 ms per frame.
                let n = usize::try_from(now_ns.saturating_sub(start) / 80_000_000).unwrap_or(0);
                n % SPINNER.len()
            });
            let progress_area = shrink_x(content, 1);
            for task in &self.tasks {
                if y >= content.bottom() {
                    break;
                }
                let is_finished = task.completed >= 100.0;
                let spinner = if is_finished {
                    Span::new(" ", TextStyle::NONE)
                } else {
                    Span::new(
                        SPINNER[frame_idx].to_string(),
                        TextStyle::fg(Ansi::Green.rgb()),
                    )
                };
                let desc_style = if task.is_complete {
                    TextStyle::fg(Ansi::Green.rgb())
                } else {
                    TextStyle::NONE
                };
                let mut row = vec![spinner, Span::new(" ", TextStyle::NONE)];
                row.extend(fit(
                    &[Span::new(task.name, desc_style)],
                    desc_width,
                    Justify::Left,
                    TextStyle::NONE,
                ));
                row.push(Span::new(" ", TextStyle::NONE));
                row.extend(rich_bar(bar_width, task.completed));
                row.push(Span::new(" ", TextStyle::NONE));
                let pct = task.completed.clamp(0.0, 100.0);
                row.push(Span::new(
                    format!("{pct:>3.0}%"),
                    TextStyle::fg(Ansi::Magenta.rgb()),
                ));
                p.sub(progress_area).spans(
                    progress_area.x,
                    y,
                    &row,
                    Some(FOREGROUND),
                    BACKGROUND,
                    BACKGROUND,
                );
                y += 1;
            }
        }
        let rest = Rect::new(
            content.x,
            y,
            content.width,
            content.bottom().saturating_sub(y),
        );
        if !self.has_stats {
            center_message(p, rest, "Waiting for profile data...");
            return;
        }
        let Some(view) = self.stats_view.clone() else {
            return;
        };
        let rows = self.stats_rows(view.stats.as_ref(), view.built_at_ns);
        let mut sub = p.sub(rest);
        grid(&mut sub, rest, &rows);
    }

    fn status(&self) -> (String, TextStyle) {
        let green = TextStyle::fg(Ansi::Green.rgb()).bold();
        let yellow = TextStyle::fg(Ansi::Yellow.rgb()).bold();
        if self.is_cancelling {
            return ("Cancelling".into(), yellow);
        }
        if self
            .records
            .as_ref()
            .is_some_and(PhaseStats::is_records_complete)
        {
            ("Complete".into(), green)
        } else if self
            .profiling
            .as_ref()
            .is_some_and(PhaseStats::is_requests_complete)
        {
            ("Processing".into(), green)
        } else if self.profiling.as_ref().is_some_and(|s| s.timeout_triggered) {
            ("Grace Period".into(), yellow)
        } else if self.profiling.is_some() {
            ("Profiling".into(), yellow)
        } else if self.warmup.as_ref().is_some_and(|s| s.timeout_triggered) {
            ("Warmup Grace".into(), yellow)
        } else if self.warmup.is_some() {
            ("Warmup".into(), yellow)
        } else {
            (
                "Waiting for profile data...".into(),
                TextStyle::NONE.dimmed(),
            )
        }
    }

    /// `create_stats_table` rows: `(label, value spans)`.
    #[allow(clippy::cast_precision_loss)]
    fn stats_rows(&self, stats: Option<&PhaseStats>, now_ns: i64) -> Vec<GridRow> {
        let mut rows = Vec::new();
        let Some(stats) = stats else {
            return rows;
        };
        let value = |text: String| vec![Span::new(text, TextStyle::NONE)];
        let (status, status_style) = self.status();
        rows.push(GridRow::text(
            "Status:".to_owned(),
            vec![Span::new(status, status_style)],
        ));
        let pct = stats.requests_progress_percent(now_ns).unwrap_or(0.0);
        if stats.timeout_triggered {
            let completed = stats.requests_completed + stats.requests_cancelled;
            let sent = stats.requests_sent;
            let pct = if sent > 0 {
                completed as f64 / sent as f64 * 100.0
            } else {
                0.0
            };
            rows.push(GridRow::markup(
                "Progress:".to_owned(),
                value(format!(
                    "{} / {} requests returned ({pct:.1}%)",
                    grouped_int(completed),
                    grouped_int(sent)
                )),
            ));
        } else if let Some(total) = stats.total_expected_requests.filter(|t| *t > 0) {
            rows.push(GridRow::markup(
                "Progress:".to_owned(),
                value(format!(
                    "{} / {} requests ({pct:.1}%)",
                    grouped_int(stats.requests_completed),
                    grouped_int(total)
                )),
            ));
        } else if let Some(sessions) = stats.expected_num_sessions.filter(|s| *s > 0) {
            rows.push(GridRow::markup(
                "Progress:".to_owned(),
                value(format!(
                    "{} / {} user sessions ({pct:.1}%)",
                    grouped_int(stats.completed_sessions),
                    grouped_int(sessions)
                )),
            ));
        } else if let Some(duration) = stats.expected_duration_sec.filter(|d| *d != 0.0) {
            rows.push(GridRow::markup(
                "Progress:".to_owned(),
                value(format!(
                    "{:.1} / {duration:.1} seconds ({pct:.1}%)",
                    stats.requests_elapsed_time(now_ns)
                )),
            ));
        }
        if !stats.is_requests_complete() {
            rows.push(GridRow::markup(
                "Live Concurrency:".to_owned(),
                value(format!(
                    "{} requests in flight",
                    grouped_int(stats.in_flight_requests())
                )),
            ));
        }
        if let Some(records) = &self.records {
            let error_percent = records.records_error_percent();
            let color = if error_percent == 0.0 {
                Ansi::Green
            } else if error_percent > 10.0 {
                Ansi::Red
            } else {
                Ansi::Yellow
            };
            rows.push(GridRow::markup(
                "Errors:".to_owned(),
                vec![Span::new(
                    format!(
                        "{} / {} ({error_percent:.1}%)",
                        grouped_int(records.error_records),
                        grouped_int(records.total_records())
                    ),
                    TextStyle::fg(color.rgb()),
                )],
            ));
        }
        rows.push(GridRow::markup(
            "Request Rate:".to_owned(),
            value(format!(
                "{} requests/s",
                grouped(stats.requests_per_second.unwrap_or(0.0), 1)
            )),
        ));
        if let Some(records) = &self.records {
            rows.push(GridRow::markup(
                "Processing Rate:".to_owned(),
                value(format!(
                    "{} records/s",
                    grouped(records.records_per_second.unwrap_or(0.0), 1)
                )),
            ));
        }
        if !stats.is_requests_complete() {
            if stats.start_ns.is_some() {
                rows.push(GridRow::markup(
                    "Elapsed:".to_owned(),
                    value(elapsed(Some(stats.requests_elapsed_time(now_ns)))),
                ));
            }
            if let (true, Some(sent_end)) = (stats.timeout_triggered, stats.sent_end_ns) {
                let grace = (now_ns - sent_end) as f64 / 1_000_000_000.0;
                rows.push(GridRow::markup(
                    "Grace Period:".to_owned(),
                    value(elapsed(Some(grace))),
                ));
            } else if stats.requests_eta_sec.is_some() {
                // An ETA of exactly zero is still shown.
                rows.push(GridRow::markup(
                    "ETA:".to_owned(),
                    value(eta(stats.requests_eta_sec)),
                ));
            }
        } else if let Some(records) = &self.records {
            if records.start_ns.is_some() {
                rows.push(GridRow::markup(
                    "Elapsed:".to_owned(),
                    value(elapsed(Some(records.records_elapsed_time(now_ns)))),
                ));
            }
            if records.records_eta_sec.is_some() {
                rows.push(GridRow::markup(
                    "Records ETA:".to_owned(),
                    value(eta(records.records_eta_sec)),
                ));
            }
        }
        rows
    }
}

impl Panel for ProgressPanel {
    fn render(&mut self, cx: &mut RenderContext<'_, '_>, _outer: Rect, inner: Rect) {
        self.draw(cx.painter, inner, cx.now_ns);
    }
}

/// `_get_grace_period_progress`: time-based when the grace period is finite.
#[allow(clippy::cast_precision_loss)]
fn grace_progress(stats: &PhaseStats, now_ns: i64) -> f64 {
    if let (Some(grace), Some(sent_end)) = (stats.expected_grace_period_sec, stats.sent_end_ns)
        && grace > 0.0
        && grace.is_finite()
    {
        let elapsed = (now_ns - sent_end) as f64 / 1_000_000_000.0;
        return (elapsed / grace * 100.0).min(100.0);
    }
    returned_percent(stats)
}

#[cfg(test)]
mod tests {
    use ratatui::buffer::Buffer;

    use super::*;

    const SECOND: i64 = 1_000_000_000;

    fn render(panel: &mut ProgressPanel, now_ns: i64) -> String {
        let area = Rect::new(0, 0, 120, 24);
        let mut buffer = Buffer::empty(area);
        panel.draw(&mut Painter::new(&mut buffer, area), area, now_ns);
        (0..area.height)
            .map(|y| {
                (0..area.width)
                    .map(|x| buffer[(x, y)].symbol())
                    .collect::<String>()
            })
            .map(|line| line.split_whitespace().collect::<Vec<_>>().join(" "))
            .filter(|line| !line.is_empty())
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn first_updates_zero_etas_and_terminal_states_reach_the_panel() {
        let mut panel = ProgressPanel::default();
        assert!(render(&mut panel, 0).contains("Waiting for profile data..."));
        let stats = PhaseStats {
            start_ns: Some(0),
            requests_sent: 60,
            requests_completed: 40,
            total_expected_requests: Some(100),
            requests_per_second: Some(2.0),
            requests_eta_sec: Some(0.0),
            ..PhaseStats::default()
        };
        panel.on_warmup_progress(stats, SECOND);
        assert_eq!(panel.tasks[0].name, "Warmup");
        assert_eq!(panel.tasks[0].completed, 40.0);
        let text = render(&mut panel, SECOND);
        assert!(text.contains("Status: Warmup"), "{text}");
        assert!(
            text.contains("Progress: 40 / 100 requests (40.0%)"),
            "{text}"
        );
        assert!(
            text.contains("Live Concurrency: 20 requests in flight"),
            "{text}"
        );
        assert!(text.contains("ETA: 0.0s"), "{text}");

        panel.on_profiling_progress(
            PhaseStats {
                requests_end_ns: Some(5 * SECOND),
                ..stats
            },
            5 * SECOND,
        );
        let records = PhaseStats {
            start_ns: Some(0),
            success_records: 20,
            error_records: 5,
            total_expected_requests: Some(100),
            records_per_second: Some(5.0),
            records_eta_sec: Some(0.0),
            ..PhaseStats::default()
        };
        panel.on_records_progress(records, 6 * SECOND);
        let text = render(&mut panel, 6 * SECOND);
        assert!(text.contains("Status: Processing"), "{text}");
        assert!(text.contains("Errors: 5 / 25 (20.0%)"), "{text}");
        assert!(text.contains("Records ETA: 0.0s"), "{text}");

        panel.on_records_progress(
            PhaseStats {
                records_end_ns: Some(6 * SECOND),
                ..records
            },
            6 * SECOND,
        );
        assert!(render(&mut panel, 6 * SECOND).contains("Status: Complete"));
    }

    #[test]
    fn duration_session_and_grace_period_bounds_have_distinct_progress_rows() {
        let mut duration = ProgressPanel::default();
        duration.on_profiling_progress(
            PhaseStats {
                start_ns: Some(0),
                expected_duration_sec: Some(10.0),
                ..PhaseStats::default()
            },
            2_500_000_000,
        );
        let text = render(&mut duration, 2_500_000_000);
        assert!(
            text.contains("Progress: 2.5 / 10.0 seconds (25.0%)"),
            "{text}"
        );

        let mut sessions = ProgressPanel::default();
        sessions.on_profiling_progress(
            PhaseStats {
                start_ns: Some(0),
                completed_sessions: 2,
                expected_num_sessions: Some(8),
                ..PhaseStats::default()
            },
            SECOND,
        );
        let text = render(&mut sessions, SECOND);
        assert!(
            text.contains("Progress: 2 / 8 user sessions (25.0%)"),
            "{text}"
        );

        let mut grace = ProgressPanel::default();
        grace.on_profiling_progress(
            PhaseStats {
                start_ns: Some(0),
                sent_end_ns: Some(8 * SECOND),
                requests_sent: 100,
                requests_completed: 75,
                expected_duration_sec: Some(10.0),
                expected_grace_period_sec: Some(10.0),
                timeout_triggered: true,
                ..PhaseStats::default()
            },
            9 * SECOND,
        );
        let text = render(&mut grace, 9 * SECOND);
        assert!(text.contains("Status: Grace Period"), "{text}");
        assert!(
            text.contains("Progress: 75 / 100 requests returned (75.0%)"),
            "{text}"
        );
        assert!(text.contains("Grace Period: 1.0s"), "{text}");
        let task = grace
            .tasks
            .iter()
            .find(|task| task.name == "Grace Period")
            .expect("grace progress task");
        assert_eq!(task.completed, 10.0);
    }
}
