// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Real-Time GPU Telemetry panel (`RealtimeTelemetryDashboard`).

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;

use super::{Panel, RenderContext};
use crate::tui::format::{grouped, scientific};
use crate::tui::model::GpuBlock;
use crate::tui::style::{Ansi, BACKGROUND, BOOST, FOREGROUND, TextStyle};
use crate::tui::text::{Justify, Painter, Span};
use crate::tui::widgets::frame::center_message;
use crate::tui::widgets::{scrollbar, table};

/// Telemetry panel state.
#[derive(Debug, Default)]
pub struct TelemetryPanel {
    gpus: Vec<GpuBlock>,
    scroll_y: usize,
    telemetry_status: Option<String>,
    has_telemetry: bool,
    is_live_telemetry_requested: bool,
}

impl TelemetryPanel {
    /// Set whether this run started in preconfigured realtime-dashboard mode.
    pub fn set_live_telemetry_active(&mut self, is_active: bool) {
        self.is_live_telemetry_requested = is_active;
    }

    /// Live GPU telemetry blocks.
    pub fn on_gpu_telemetry(&mut self, blocks: Vec<GpuBlock>) {
        // Every batch re-shows the data view.
        self.telemetry_status = None;
        self.has_telemetry = true;
        for block in blocks {
            // A new GPU table keeps its first update.
            match self.gpus.iter_mut().find(|g| g.key == block.key) {
                Some(existing) => {
                    for row in block.rows {
                        match existing.rows.iter_mut().find(|r| r.tag == row.tag) {
                            Some(slot) => *slot = row,
                            None => existing.rows.push(row),
                        }
                    }
                }
                None => self.gpus.push(block),
            }
        }
    }

    /// Show why live telemetry is unavailable instead of "Enabling..." forever.
    pub fn on_gpu_telemetry_unavailable(&mut self, reason: &str) {
        if self.has_telemetry {
            self.telemetry_status = None;
        } else {
            self.telemetry_status = Some(format!("Live GPU telemetry unavailable: {reason}"));
        }
    }

    /// The run finished; retain its telemetry view and suppress later enable requests.
    pub fn on_run_finished(&mut self) {
        self.is_live_telemetry_requested = true;
        if self.has_telemetry {
            self.telemetry_status = None;
        }
    }

    /// Key `5`: request live telemetry once; returns whether the host must enable it.
    pub fn request_live(&mut self) -> bool {
        if self.is_live_telemetry_requested {
            return false;
        }
        self.is_live_telemetry_requested = true;
        // Default mode shows "Enabling..." until the next batch, even over existing data.
        self.telemetry_status = Some("Enabling live GPU telemetry...".to_owned());
        true
    }

    fn draw(&mut self, p: &mut Painter<'_>, inner: Rect) {
        if let Some(status) = &self.telemetry_status {
            center_message(p, inner, status);
            return;
        }
        if !self.has_telemetry {
            center_message(p, inner, "No telemetry data available yet. Please wait...");
            return;
        }
        // `SingleNodeView` is a VerticalScroll (padding 1 2) of GPU blocks: a
        // title Static, then a DataTable (auto height, max 20), margin-bottom 1.
        let header = [
            "Metric", "current", "avg", "min", "max", "p99", "p90", "p50", "std",
        ];
        let mut justify = [Justify::Right; 9];
        justify[0] = Justify::Left;
        let blocks: Vec<(String, Vec<Vec<Span>>, u16)> = self
            .gpus
            .iter()
            .map(|gpu| {
                let rows: Vec<Vec<Span>> = gpu
                    .rows
                    .iter()
                    .map(|r| {
                        let mut cells = vec![Span::new(
                            r.label.clone(),
                            TextStyle::fg(Ansi::Cyan.rgb()).bold(),
                        )];
                        cells.extend(r.values.iter().map(|v| telemetry_value(*v)));
                        cells
                    })
                    .collect();
                let height = u16::try_from((rows.len() + 1).min(20)).unwrap_or(20);
                let title = format!("{} | GPU {} | {}", gpu.endpoint, gpu.gpu_index, gpu.model);
                (title, rows, height)
            })
            .collect();
        // VerticalScroll padding (1 2) stays fixed; only the area inside it
        // scrolls, with the scrollbar inside the right padding.
        let viewport = Rect::new(
            inner.x + 2,
            inner.y + 1,
            inner.width.saturating_sub(4),
            inner.height.saturating_sub(2),
        );
        let content_height: u16 = blocks
            .iter()
            .fold(0u16, |h, (_, _, table_h)| h.saturating_add(table_h + 2));
        let window = viewport.height;
        let overflows = content_height > window;
        let view_w = if overflows {
            viewport.width.saturating_sub(2)
        } else {
            viewport.width
        };
        let mut layer = Buffer::empty(Rect::new(0, 0, view_w, content_height.max(1)));
        {
            let layer_area = layer.area;
            let mut lp = Painter::new(&mut layer, layer_area);
            lp.fill(layer_area, None, BACKGROUND);
            let mut y = 0;
            for (title, rows, height) in &blocks {
                let title_row = Rect::new(0, y, view_w, 1);
                lp.fill(title_row, None, BOOST);
                lp.sub(title_row).spans(
                    1,
                    y,
                    &[Span::new(title.clone(), TextStyle::NONE.bold())],
                    Some(FOREGROUND),
                    BOOST,
                    BOOST,
                );
                y += 1;
                let mut table_scroll = table::Scroll::default();
                table::render(
                    &mut lp,
                    Rect::new(0, y, view_w, *height),
                    &header,
                    &justify,
                    rows,
                    &mut table_scroll,
                );
                y = y.saturating_add(height + 1);
            }
        }
        self.scroll_y = self
            .scroll_y
            .min(usize::from(content_height.saturating_sub(window)));
        let top = u16::try_from(self.scroll_y).unwrap_or(u16::MAX);
        p.blit(
            &layer,
            top,
            Rect::new(viewport.x, viewport.y, view_w, window),
        );
        if overflows {
            let gutter = Rect::new(viewport.x + view_w, viewport.y, 2, window);
            scrollbar::vertical(
                p,
                scrollbar::DEFAULT,
                gutter,
                usize::from(content_height),
                usize::from(window),
                self.scroll_y,
            );
        }
    }
}

impl Panel for TelemetryPanel {
    fn render(&mut self, cx: &mut RenderContext<'_, '_>, _outer: Rect, inner: Rect) {
        self.draw(cx.painter, inner);
    }

    fn scroll(&mut self, _dx: isize, dy: isize) {
        self.scroll_y = self.scroll_y.saturating_add_signed(dy);
    }
}

fn telemetry_value(value: Option<f64>) -> Span {
    match value {
        None => Span::new("N/A", TextStyle::NONE.dimmed()),
        Some(v) if v.abs() >= 1_000_000.0 => {
            Span::new(scientific(v, 2), TextStyle::fg(Ansi::Green.rgb()))
        }
        Some(v) => Span::new(grouped(v, 2), TextStyle::fg(Ansi::Green.rgb())),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::model::GpuMetricRow;

    fn gpu_block() -> GpuBlock {
        GpuBlock {
            key: "localhost:9400|GPU-12345678".to_owned(),
            endpoint: "localhost:9400".to_owned(),
            gpu_index: 0,
            model: "NVIDIA RTX 4090".to_owned(),
            rows: vec![GpuMetricRow {
                tag: "gpu_util".to_owned(),
                label: "GPU Utilization (%)".to_owned(),
                values: [
                    Some(75.0),
                    Some(75.0),
                    Some(75.0),
                    Some(75.0),
                    Some(75.0),
                    Some(75.0),
                    Some(75.0),
                    Some(0.0),
                ],
            }],
        }
    }

    fn rendered(panel: &mut TelemetryPanel) -> String {
        let area = Rect::new(0, 0, 120, 24);
        let mut buffer = Buffer::empty(area);
        panel.draw(&mut Painter::new(&mut buffer, area), area);
        (0..area.height)
            .map(|y| {
                (0..area.width)
                    .map(|x| buffer[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn telemetry_batch_restores_view_after_live_request_status() {
        let mut panel = TelemetryPanel::default();
        panel.on_gpu_telemetry(vec![gpu_block()]);
        assert!(rendered(&mut panel).contains("GPU Utilization (%)"));

        assert!(panel.request_live());
        assert_eq!(
            panel.telemetry_status.as_deref(),
            Some("Enabling live GPU telemetry...")
        );
        let enabling = rendered(&mut panel);
        assert!(enabling.contains("Enabling live GPU telemetry..."));
        assert!(!enabling.contains("NVIDIA RTX 4090"));
        assert!(!enabling.contains("GPU Utilization (%)"));

        panel.on_gpu_telemetry(vec![gpu_block()]);
        assert_eq!(panel.telemetry_status, None);
        let restored = rendered(&mut panel);
        assert!(!restored.contains("Enabling live GPU telemetry..."));
        assert!(restored.contains("localhost:9400 | GPU 0 | NVIDIA RTX 4090"));
        assert!(restored.contains("GPU Utilization (%)"));
        assert!(restored.contains("75.00"));
    }

    #[test]
    fn configured_live_telemetry_keeps_existing_table_visible() {
        let mut panel = TelemetryPanel::default();
        panel.on_gpu_telemetry(vec![gpu_block()]);
        panel.set_live_telemetry_active(true);

        assert!(!panel.request_live());
        assert_eq!(panel.telemetry_status, None);
        let rendered = rendered(&mut panel);
        assert!(!rendered.contains("Enabling live GPU telemetry..."));
        assert!(rendered.contains("localhost:9400 | GPU 0 | NVIDIA RTX 4090"));
        assert!(rendered.contains("GPU Utilization (%)"));
    }

    #[test]
    fn telemetry_rejection_restores_existing_table_after_live_request() {
        let mut panel = TelemetryPanel::default();
        panel.on_gpu_telemetry(vec![gpu_block()]);
        assert!(panel.request_live());

        panel.on_gpu_telemetry_unavailable("dcgm unavailable");

        assert_eq!(panel.telemetry_status, None);
        let rendered = rendered(&mut panel);
        assert!(!rendered.contains("Enabling live GPU telemetry..."));
        assert!(!rendered.contains("Live GPU telemetry unavailable"));
        assert!(rendered.contains("localhost:9400 | GPU 0 | NVIDIA RTX 4090"));
        assert!(rendered.contains("GPU Utilization (%)"));
    }

    #[test]
    fn run_finish_retains_existing_table_and_suppresses_live_request() {
        let mut panel = TelemetryPanel::default();
        panel.on_gpu_telemetry(vec![gpu_block()]);
        assert!(panel.request_live());

        panel.on_run_finished();

        assert_eq!(panel.telemetry_status, None);
        assert!(!panel.request_live());
        let rendered = rendered(&mut panel);
        assert!(!rendered.contains("Enabling live GPU telemetry..."));
        assert!(rendered.contains("localhost:9400 | GPU 0 | NVIDIA RTX 4090"));
        assert!(rendered.contains("GPU Utilization (%)"));
    }

    fn block(gpu_index: u32) -> GpuBlock {
        GpuBlock {
            key: format!("gpu-{gpu_index}"),
            endpoint: "localhost:9401".to_owned(),
            gpu_index,
            model: "Test GPU".to_owned(),
            rows: vec![GpuMetricRow {
                tag: "power".to_owned(),
                label: "Power (W)".to_owned(),
                values: [Some(1_234.0); 8],
            }],
        }
    }

    fn render(panel: &mut TelemetryPanel) -> String {
        let area = Rect::new(0, 0, 120, 8);
        let mut buffer = Buffer::empty(area);
        panel.draw(&mut Painter::new(&mut buffer, area), area);
        (0..area.height)
            .map(|y| {
                (0..area.width)
                    .map(|x| buffer[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    #[test]
    fn the_first_telemetry_batch_is_rendered() {
        let mut panel = TelemetryPanel::default();
        panel.on_gpu_telemetry(vec![block(0)]);
        let text = render(&mut panel);
        assert!(text.contains("GPU 0"));
        assert!(text.contains("Power (W)"));
        assert!(text.contains("1,234.00"));
    }

    #[test]
    fn telemetry_scroll_reaches_later_gpus_and_clamps_at_the_tail() {
        let mut panel = TelemetryPanel::default();
        panel.on_gpu_telemetry(vec![block(0), block(1), block(2)]);
        panel.scroll(0, 100);
        let text = render(&mut panel);
        assert_eq!(panel.scroll_y, 6);
        assert!(text.contains("GPU 2"));
        assert!(!text.contains("GPU 0"));
    }
}
