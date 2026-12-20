// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The docked header: phase name, title, and phase progress bar (`ProgressHeader`).

use ratatui::layout::Rect;

use crate::tui::layout::{Dim, resolve};
use crate::tui::model::PhaseStats;
use crate::tui::style::{BACKGROUND, PANEL, PRIMARY, TextStyle, WARNING};
use crate::tui::text::{Justify, Painter, Span, fit};
use crate::tui::widgets::bar::textual_bar;

/// Textual `Bar` width inside the header `ProgressBar`.
const HEADER_BAR_WIDTH: usize = 32;

/// Header progress indicator.
#[derive(Clone, Debug, PartialEq)]
pub struct HeaderProgress {
    /// `Warmup`, `Warmup Grace`, `Profiling`, `Grace Period`, or `Records`.
    pub name: &'static str,
    /// Percent in `0..=100`.
    pub percent: f64,
}

/// Header state (`ProgressHeader` plus the app's progress forwarding).
#[derive(Debug)]
pub struct Header {
    title: String,
    progress: Option<HeaderProgress>,
    /// The fraction the bar draws: Textual's `Bar._validate_percentage`
    /// floors it to whole half-cells, but only once the bar has a width (it
    /// has none until a frame lays it out after it is first shown), and only
    /// when the percentage changes.
    bar: f64,
    /// Whether a frame has drawn the bar since it was shown.
    is_bar_laid_out: std::cell::Cell<bool>,
}

impl Header {
    /// A header showing `title` and no phase yet.
    #[must_use]
    pub fn new(title: impl Into<String>) -> Self {
        Self {
            title: title.into(),
            progress: None,
            bar: 0.0,
            is_bar_laid_out: std::cell::Cell::new(false),
        }
    }

    /// Replace the title.
    pub fn set_title(&mut self, title: impl Into<String>) {
        self.title = title.into();
    }

    /// Show `progress` directly (pages whose progress is not a benchmark phase).
    pub fn set_progress(&mut self, progress: Option<HeaderProgress>) {
        match progress {
            Some(progress) => self.update(progress.name, progress.percent),
            None => {
                self.progress = None;
                self.is_bar_laid_out.set(false);
            }
        }
    }

    /// Show `percent` under `name`, as `ProgressHeader.update_progress` does.
    fn update(&mut self, name: &'static str, percent: f64) {
        let fraction = (percent / 100.0).clamp(0.0, 1.0);
        let previous = self
            .progress
            .as_ref()
            .map(|p| (p.percent / 100.0).clamp(0.0, 1.0));
        #[allow(clippy::float_cmp)]
        if previous != Some(fraction) {
            self.bar = if self.is_bar_laid_out.get() {
                #[allow(clippy::cast_precision_loss)]
                let halves = (HEADER_BAR_WIDTH * 2) as f64;
                (fraction * halves).trunc() / halves
            } else {
                // Not laid out yet: the bar has no width to quantize to.
                fraction
            };
        }
        self.progress = Some(HeaderProgress { name, percent });
    }

    /// Warmup progress: completed+cancelled of sent during the grace period.
    pub fn on_warmup_progress(&mut self, stats: &PhaseStats, now_ns: i64) {
        self.on_requests_progress(stats, now_ns, "Warmup", "Warmup Grace");
    }

    /// Profiling progress: completed+cancelled of sent during the grace period.
    pub fn on_profiling_progress(&mut self, stats: &PhaseStats, now_ns: i64) {
        self.on_requests_progress(stats, now_ns, "Profiling", "Grace Period");
    }

    /// Records progress replaces the phase once profiling requests completed.
    pub fn on_records_progress(
        &mut self,
        records_percent: Option<f64>,
        profiling: Option<&PhaseStats>,
    ) {
        if let Some(pct) = records_percent.filter(|p| *p > 0.0)
            && profiling.is_some_and(PhaseStats::is_requests_complete)
        {
            self.update("Records", pct);
        }
    }

    fn on_requests_progress(
        &mut self,
        stats: &PhaseStats,
        now_ns: i64,
        name: &'static str,
        grace: &'static str,
    ) {
        if stats.timeout_triggered {
            self.update(grace, returned_percent(stats));
        } else if let Some(pct) = stats.requests_progress_percent(now_ns) {
            self.update(name, pct);
        }
    }

    /// Draw the header row.
    pub fn render(&self, p: &mut Painter<'_>, row: Rect) {
        p.fill(row, None, PANEL);
        let cols = resolve(row.width, &[Dim::fr(1), Dim::fr(1), Dim::fr(1)]);
        let header_style = TextStyle::fg(PRIMARY).bold();
        // The phase-name Static (padding-left 1) paints its whole 1fr region in
        // its phase color, even before any phase is known.
        let name_style = match self.progress.as_ref().map(|h| h.name) {
            Some("Warmup" | "Warmup Grace") => TextStyle::fg(WARNING).bold(),
            _ => header_style,
        };
        let name_region = Rect::new(row.x + cols[0].0, row.y, cols[0].1, 1);
        let name = self.progress.as_ref().map_or("", |h| h.name);
        let cells = usize::from(cols[0].1.saturating_sub(1));
        let line = fit(
            &crate::experimental::header_phase_spans(name, name_style, cells),
            cells,
            Justify::Left,
            name_style,
        );
        p.sub(name_region)
            .spans(name_region.x + 1, row.y, &line, None, PANEL, PANEL);
        let title_region = Rect::new(row.x + cols[1].0, row.y, cols[1].1, 1);
        let title = fit(
            &[Span::new(self.title.clone(), header_style)],
            usize::from(cols[1].1),
            Justify::Center,
            header_style,
        );
        p.sub(title_region)
            .spans(title_region.x, row.y, &title, None, PANEL, PANEL);
        if let Some(header) = &self.progress {
            let region = Rect::new(row.x + cols[2].0, row.y, cols[2].1, 1);
            let content = HEADER_BAR_WIDTH + 5;
            let start = region
                .right()
                .saturating_sub(1 + u16::try_from(content).unwrap_or(0));
            let fraction = (header.percent / 100.0).clamp(0.0, 1.0);
            self.is_bar_laid_out.set(true);
            let bar = textual_bar(
                HEADER_BAR_WIDTH,
                self.bar,
                TextStyle::fg(PRIMARY).bold(),
                TextStyle::fg(BACKGROUND).bold(),
            );
            let x = p.sub(region).spans(start, row.y, &bar, None, PANEL, PANEL);
            let pct_color = match header.name {
                "Warmup" | "Warmup Grace" => WARNING,
                _ => PRIMARY,
            };
            #[allow(clippy::cast_possible_truncation)]
            let percent = (fraction * 100.0).round_ties_even() as i64;
            let label = fit(
                &[Span::new(
                    format!("{percent}%"),
                    TextStyle::fg(pct_color).bold(),
                )],
                5,
                Justify::Right,
                TextStyle::fg(pct_color).bold(),
            );
            p.sub(region).spans(x, row.y, &label, None, PANEL, PANEL);
        }
    }
}

/// Completed + cancelled out of sent (grace-period progress).
#[allow(clippy::cast_precision_loss)]
#[must_use]
pub fn returned_percent(stats: &PhaseStats) -> f64 {
    if stats.requests_sent == 0 {
        return 0.0;
    }
    (stats.requests_completed + stats.requests_cancelled) as f64 / stats.requests_sent as f64
        * 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_bar_floors_to_half_cells_once_it_has_been_shown() {
        let mut header = Header::new("t");
        // Until a frame lays the bar out it has no width, so updates stay exact.
        for percent in [50.0, 99.75] {
            header.set_progress(Some(HeaderProgress {
                name: "Profiling",
                percent,
            }));
        }
        assert!((header.bar - 0.9975).abs() < 1e-12);
        let row = Rect::new(0, 0, 120, 1);
        let mut buf = ratatui::buffer::Buffer::empty(row);
        header.render(&mut Painter::new(&mut buf, row), row);
        // Once drawn, changes floor to whole half-cells of the 32-cell bar.
        header.set_progress(Some(HeaderProgress {
            name: "Records",
            percent: 99.875,
        }));
        assert!((header.bar - 63.0 / 64.0).abs() < 1e-12);
        // An unchanged percentage keeps what the bar holds.
        header.set_progress(Some(HeaderProgress {
            name: "Records",
            percent: 99.875,
        }));
        assert!((header.bar - 63.0 / 64.0).abs() < 1e-12);
    }
}
