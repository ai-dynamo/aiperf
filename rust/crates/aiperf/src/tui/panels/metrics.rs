// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Real-Time Metrics panel (`RealtimeMetricsDashboard`).

use ratatui::layout::Rect;

use super::{Panel, RenderContext};
use crate::tui::format::grouped;
use crate::tui::model::MetricRow;
use crate::tui::style::{Ansi, TextStyle};
use crate::tui::text::{Justify, Painter, Span};
use crate::tui::widgets::frame::center_message;
use crate::tui::widgets::table;

/// Metrics panel state.
#[derive(Debug, Default)]
pub struct MetricsPanel {
    metrics: Vec<MetricRow>,
    has_metrics: bool,
    scroll: table::Scroll,
}

impl MetricsPanel {
    /// Update real-time rows, retaining the last values for tags absent from a batch.
    pub fn on_realtime_metrics(&mut self, rows: Vec<MetricRow>) {
        for row in rows {
            if let Some(existing) = self.metrics.iter_mut().find(|metric| metric.tag == row.tag) {
                *existing = row;
            } else {
                self.metrics.push(row);
            }
        }
        // Rows always follow display order, including metrics that appear late.
        self.metrics
            .sort_by_key(|r| r.display_order.unwrap_or(i64::MAX));
        self.has_metrics = true;
    }

    fn draw(&mut self, p: &mut Painter<'_>, inner: Rect) {
        if !self.has_metrics {
            center_message(p, inner, "No metrics available yet. Please wait...");
            return;
        }
        let header = ["Metric", "avg", "min", "max", "p99", "p90", "p50", "std"];
        let rows: Vec<Vec<Span>> = self
            .metrics
            .iter()
            .map(|m| {
                let mut cells = vec![Span::new(
                    m.label.clone(),
                    TextStyle::fg(Ansi::Cyan.rgb()).bold(),
                )];
                cells.extend(m.values.iter().map(|v| metric_value(*v)));
                cells
            })
            .collect();
        table::render(
            p,
            inner,
            &header,
            &[Justify::Right; 8],
            &rows,
            &mut self.scroll,
        );
    }
}

impl Panel for MetricsPanel {
    fn render(&mut self, cx: &mut RenderContext<'_, '_>, _outer: Rect, inner: Rect) {
        self.draw(cx.painter, inner);
    }

    fn scroll(&mut self, dx: isize, dy: isize) {
        self.scroll.by(dx, dy);
    }
}

fn metric_value(value: Option<f64>) -> Span {
    match value {
        None => Span::new("N/A", TextStyle::NONE.dimmed()),
        Some(v) => Span::new(grouped(v, 2), TextStyle::fg(Ansi::Green.rgb())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(tag: &str, value: f64) -> MetricRow {
        MetricRow {
            tag: tag.to_owned(),
            label: tag.to_owned(),
            display_order: None,
            values: [Some(value); 7],
        }
    }

    #[test]
    fn partial_and_empty_batches_keep_absent_rows_stale() {
        let mut panel = MetricsPanel::default();
        panel.on_realtime_metrics(vec![row("latency", 10.0), row("throughput", 20.0)]);
        panel.on_realtime_metrics(vec![row("latency", 30.0), row("tokens", 40.0)]);
        panel.on_realtime_metrics(vec![]);
        assert_eq!(panel.metrics.len(), 3);
        assert_eq!(panel.metrics[0].values, [Some(30.0); 7]);
        assert_eq!(panel.metrics[1].tag, "throughput");
        assert_eq!(panel.metrics[1].values, [Some(20.0); 7]);
        assert_eq!(panel.metrics[2].tag, "tokens");
    }

    #[test]
    fn late_rows_follow_display_order() {
        let mut panel = MetricsPanel::default();
        let mut latency = row("latency", 10.0);
        latency.display_order = Some(300);
        let mut throughput = row("throughput", 20.0);
        throughput.display_order = Some(100);
        panel.on_realtime_metrics(vec![latency, throughput]);

        let mut ttft = row("ttft", 30.0);
        ttft.display_order = Some(200);
        panel.on_realtime_metrics(vec![ttft]);

        let tags: Vec<&str> = panel.metrics.iter().map(|row| row.tag.as_str()).collect();
        assert_eq!(tags, ["throughput", "ttft", "latency"]);
    }
}
