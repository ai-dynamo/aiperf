// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Worker Status panel (`WorkerDashboard` + `WorkerStatusTable`).

use ratatui::layout::Rect;

use super::{Panel, RenderContext};
use crate::tui::format::{bytes, grouped_int};
use crate::tui::model::{WorkerRow, WorkerStatus};
use crate::tui::style::{
    Ansi, BACKGROUND, ERROR, FOREGROUND, PRIMARY, SURFACE_DARKEN, TEXT_MUTED, TextStyle, WARNING,
    WORKER_HEALTHY,
};
use crate::tui::text::{Justify, Painter, Span};
use crate::tui::widgets::table;

/// Workers panel state.
#[derive(Debug, Default)]
pub struct WorkersPanel {
    workers: Vec<WorkerRow>,
    worker_counts: [usize; 5],
    scroll: table::Scroll,
}

impl WorkersPanel {
    /// Upsert one worker row.
    pub fn on_worker_update(&mut self, worker: WorkerRow) {
        match self
            .workers
            .iter_mut()
            .find(|w| w.worker_id == worker.worker_id)
        {
            Some(existing) => *existing = worker,
            None => self.workers.push(worker),
        }
    }

    /// Replace the per-status worker counts.
    pub fn on_worker_status_summary(&mut self, statuses: impl IntoIterator<Item = WorkerStatus>) {
        let mut counts = [0; 5];
        for status in statuses {
            if let Some(i) = WorkerStatus::ALL.iter().position(|s| *s == status) {
                counts[i] += 1;
            }
        }
        self.worker_counts = counts;
    }

    fn draw(&mut self, p: &mut Painter<'_>, inner: Rect) {
        // Summary row: margin 0 1, labels with 1-cell margins between them.
        let mut x = inner.x + 2;
        let y = inner.y;
        let mut summary: Vec<(String, TextStyle)> =
            vec![("Summary: ".to_owned(), TextStyle::NONE.bold())];
        for (i, status) in WorkerStatus::ALL.iter().enumerate() {
            let style = match status {
                WorkerStatus::Healthy => TextStyle::fg(PRIMARY).bold(),
                WorkerStatus::HighLoad => TextStyle::fg(WARNING).bold(),
                WorkerStatus::Error => TextStyle::fg(ERROR).bold(),
                WorkerStatus::Idle => TextStyle::fg(TEXT_MUTED),
                WorkerStatus::Stale => TextStyle::fg(SURFACE_DARKEN),
            };
            summary.push((
                format!("{} {}", self.worker_counts[i], status.label()),
                style,
            ));
            // No separator after the last status.
            if i + 1 < WorkerStatus::ALL.len() {
                summary.push(("•".to_owned(), TextStyle::NONE));
            }
        }
        for (text, style) in &summary {
            x = p.spans(
                x,
                y,
                &[Span::new(text.clone(), *style)],
                Some(FOREGROUND),
                BACKGROUND,
                BACKGROUND,
            ) + 1;
        }
        // `#table-section` margin 1 0 0 1 inside the vertical content container,
        // whose last column the table does not paint.
        let table_area = Rect::new(
            inner.x + 1,
            inner.y + 2,
            inner.width.saturating_sub(2),
            inner.height.saturating_sub(2),
        );
        let header = [
            "Worker ID",
            "Status",
            "In-flight",
            "Completed",
            "Failed",
            "CPU",
            "Memory",
            "Total Read",
            "Total Write",
        ];
        let na = || Span::new("N/A", TextStyle::NONE);
        let rows: Vec<Vec<Span>> = self
            .workers
            .iter()
            .map(|w| {
                let status_style = match w.status {
                    WorkerStatus::Healthy => TextStyle::fg(WORKER_HEALTHY).bold(),
                    WorkerStatus::HighLoad => TextStyle::fg(Ansi::Yellow.rgb()).bold(),
                    WorkerStatus::Error => TextStyle::fg(Ansi::Red.rgb()).bold(),
                    WorkerStatus::Idle => TextStyle::NONE.dimmed(),
                    WorkerStatus::Stale => TextStyle::fg(Ansi::White.rgb()).dimmed(),
                };
                vec![
                    Span::new(w.worker_id.clone(), TextStyle::fg(Ansi::Cyan.rgb()).bold()),
                    Span::new(w.status.title(), status_style),
                    Span::new(grouped_int(w.in_flight), TextStyle::NONE),
                    Span::new(grouped_int(w.completed), TextStyle::NONE),
                    Span::new(grouped_int(w.failed), TextStyle::NONE),
                    w.cpu_percent
                        .map_or_else(na, |c| Span::new(format!("{c:5.1}%"), TextStyle::NONE)),
                    w.memory_bytes
                        .map_or_else(na, |m| Span::new(bytes(Some(m)), TextStyle::NONE)),
                    w.read_bytes
                        .map_or_else(na, |b| Span::new(bytes(Some(b)), TextStyle::NONE)),
                    w.write_bytes
                        .map_or_else(na, |b| Span::new(bytes(Some(b)), TextStyle::NONE)),
                ]
            })
            .collect();
        table::render(
            p,
            table_area,
            &header,
            &[Justify::Right; 9],
            &rows,
            &mut self.scroll,
        );
    }
}

impl Panel for WorkersPanel {
    fn render(&mut self, cx: &mut RenderContext<'_, '_>, _outer: Rect, inner: Rect) {
        self.draw(cx.painter, inner);
    }

    fn scroll(&mut self, dx: isize, dy: isize) {
        self.scroll.by(dx, dy);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ratatui::buffer::Buffer;

    #[test]
    fn worker_summary_has_no_trailing_separator() {
        let mut panel = WorkersPanel::default();
        panel.on_worker_status_summary([WorkerStatus::Healthy, WorkerStatus::Stale]);
        let area = Rect::new(0, 0, 200, 12);
        let mut buffer = Buffer::empty(area);
        panel.draw(&mut Painter::new(&mut buffer, area), area);
        let summary: String = (0..area.width).map(|x| buffer[(x, 0)].symbol()).collect();
        let summary = summary.trim_end();
        assert!(summary.contains("Summary:  1 healthy • 0 high load • 0 error • 0 idle • 1 stale"));
        assert_eq!(summary.matches('•').count(), 4);
        assert!(!summary.ends_with('•'));
    }

    #[test]
    fn resident_memory_renders_independently_of_cpu_availability() {
        for cpu_percent in [None, Some(25.0)] {
            for memory_bytes in [None, Some(1_234_567_890)] {
                let mut panel = WorkersPanel::default();
                panel.on_worker_update(WorkerRow {
                    worker_id: "memory-probe".into(),
                    status: WorkerStatus::Healthy,
                    in_flight: 0,
                    completed: 0,
                    failed: 0,
                    cpu_percent,
                    memory_bytes,
                    read_bytes: Some(0),
                    write_bytes: Some(0),
                });
                let area = Rect::new(0, 0, 160, 12);
                let mut buffer = Buffer::empty(area);
                panel.draw(&mut Painter::new(&mut buffer, area), area);
                let rendered = buffer
                    .content
                    .iter()
                    .map(|cell| cell.symbol())
                    .collect::<String>();
                assert!(rendered.contains("Memory"));
                assert!(rendered.contains("memory-probe"));
                if let Some(memory) = memory_bytes {
                    assert!(
                        rendered.contains(&bytes(Some(memory))),
                        "CPU {cpu_percent:?}: {rendered}"
                    );
                } else {
                    assert!(rendered.contains("N/A"));
                    assert!(!rendered.contains(&bytes(Some(1_234_567_890))));
                }
            }
        }
    }
}
