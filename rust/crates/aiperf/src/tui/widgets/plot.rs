// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A deterministic Braille scatter/line plot with "nice" axis ticks.
//!
//! Each cell holds a 2×4 Braille dot grid. Data maps to dots with plain f64
//! arithmetic and tick labels are pre-formatted, so frames are cell-exact and
//! golden-testable. Where series overlap a cell, the higher-priority series
//! colors it.

use ratatui::layout::Rect;

use crate::tui::format::grouped;
use crate::tui::style::{BACKGROUND, Rgb, TEXT_MUTED, TextStyle};
use crate::tui::text::{Justify, Painter, Span, fit, width};

/// One axis: its title and the data range it must cover.
#[derive(Clone, Debug, PartialEq)]
pub struct Axis {
    /// Title (`TTFT p99 (ms)`).
    pub title: String,
    /// Smallest data value.
    pub min: f64,
    /// Largest data value.
    pub max: f64,
}

/// How a series draws.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mark {
    /// One dot per point.
    Dot,
    /// A 2×2 dot block per point.
    Block,
    /// Points joined in order by straight lines.
    Line,
}

/// A data series.
#[derive(Clone, Debug, PartialEq)]
pub struct Series {
    /// Points in data coordinates.
    pub points: Vec<(f64, f64)>,
    /// Color.
    pub color: Rgb,
    /// Drawing mode.
    pub mark: Mark,
    /// Higher priority wins a shared cell's color.
    pub priority: u8,
}

/// A text label next to a data point (drawn right of it when it fits).
#[derive(Clone, Debug, PartialEq)]
pub struct PointLabel {
    /// Point in data coordinates.
    pub at: (f64, f64),
    /// Label text.
    pub text: String,
    /// Label style.
    pub style: TextStyle,
}

/// Tick layout for one axis.
#[derive(Clone, Debug, PartialEq)]
pub struct Ticks {
    /// Lower bound shown.
    pub lo: f64,
    /// Upper bound shown.
    pub hi: f64,
    /// Tick values from `lo` to `hi`.
    pub values: Vec<f64>,
    /// Decimals the labels use.
    pub decimals: usize,
}

/// "Nice" 1/2/5 ticks covering `[min, max]` with at most `max_ticks` ticks.
#[must_use]
pub fn nice_ticks(min: f64, max: f64, max_ticks: usize) -> Ticks {
    let (mut min, mut max) = if min.is_finite() && max.is_finite() {
        (min.min(max), min.max(max))
    } else {
        (0.0, 1.0)
    };
    if max - min < f64::EPSILON * max.abs().max(1.0) {
        let pad = (min.abs() * 0.1).max(1.0);
        min -= pad;
        max += pad;
    }
    let intervals = max_ticks.max(2) - 1;
    #[allow(clippy::cast_precision_loss)]
    let raw = (max - min) / intervals as f64;
    let magnitude = 10f64.powf(raw.log10().floor());
    let step = [1.0, 2.0, 5.0, 10.0]
        .iter()
        .map(|m| m * magnitude)
        .find(|s| *s >= raw)
        .unwrap_or(10.0 * magnitude);
    let lo = (min / step).floor() * step;
    let hi = (max / step).ceil() * step;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let count = ((hi - lo) / step).round() as usize;
    #[allow(clippy::cast_precision_loss)]
    let values = (0..=count).map(|i| lo + step * i as f64).collect();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let decimals = if step >= 1.0 {
        0
    } else {
        (-step.log10().floor()) as usize
    };
    Ticks {
        lo,
        hi,
        values,
        decimals,
    }
}

/// A Braille dot raster with a per-cell color.
#[derive(Debug)]
struct Raster {
    cols: usize,
    rows: usize,
    dots: Vec<u8>,
    colors: Vec<Option<(u8, Rgb)>>,
}

impl Raster {
    fn new(cols: usize, rows: usize) -> Self {
        Self {
            cols,
            rows,
            dots: vec![0; cols * rows],
            colors: vec![None; cols * rows],
        }
    }

    const fn dot_width(&self) -> i64 {
        self.cols as i64 * 2
    }

    const fn dot_height(&self) -> i64 {
        self.rows as i64 * 4
    }

    fn set(&mut self, dx: i64, dy: i64, color: Rgb, priority: u8) {
        if dx < 0 || dy < 0 || dx >= self.dot_width() || dy >= self.dot_height() {
            return;
        }
        #[allow(clippy::cast_sign_loss, clippy::cast_possible_truncation)]
        let (dx, dy) = (dx as usize, dy as usize);
        let index = (dy / 4) * self.cols + dx / 2;
        // Unicode Braille dot numbering: columns 1-3/7 and 4-6/8.
        const BITS: [[u8; 4]; 2] = [[0x01, 0x02, 0x04, 0x40], [0x08, 0x10, 0x20, 0x80]];
        self.dots[index] |= BITS[dx % 2][dy % 4];
        if self.colors[index].is_none_or(|(p, _)| priority >= p) {
            self.colors[index] = Some((priority, color));
        }
    }

    fn line(&mut self, from: (i64, i64), to: (i64, i64), color: Rgb, priority: u8) {
        // Bresenham: every intermediate dot, endpoints included.
        let (mut x, mut y) = from;
        let (dx, dy) = ((to.0 - x).abs(), -(to.1 - y).abs());
        let (sx, sy) = ((to.0 - x).signum(), (to.1 - y).signum());
        let mut err = dx + dy;
        loop {
            self.set(x, y, color, priority);
            if (x, y) == to {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    fn render(&self, p: &mut Painter<'_>, x: u16, y: u16) {
        for row in 0..self.rows {
            for col in 0..self.cols {
                let index = row * self.cols + col;
                let bits = self.dots[index];
                if bits == 0 {
                    continue;
                }
                let ch = char::from_u32(0x2800 + u32::from(bits)).unwrap_or(' ');
                let color = self.colors[index].map_or(TEXT_MUTED, |(_, c)| c);
                let (cx, cy) = (
                    x + u16::try_from(col).unwrap_or(0),
                    y + u16::try_from(row).unwrap_or(0),
                );
                p.spans(
                    cx,
                    cy,
                    &[Span::new(ch.to_string(), TextStyle::fg(color))],
                    None,
                    BACKGROUND,
                    BACKGROUND,
                );
            }
        }
    }
}

/// Map `value` in `[lo, hi]` onto `0..=span` (dots).
fn to_dot(value: f64, lo: f64, hi: f64, span: i64) -> i64 {
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let dot = ((value - lo) / (hi - lo) * span as f64).round() as i64;
    dot.clamp(0, span)
}

/// Draw axes, ticks, series, and point labels into `area`.
///
/// Rows: the y title, the plot, the x axis line, x tick labels, the x title.
pub fn plot(
    p: &mut Painter<'_>,
    area: Rect,
    x_axis: &Axis,
    y_axis: &Axis,
    series: &[Series],
    labels: &[PointLabel],
) {
    if area.width < 12 || area.height < 6 {
        return;
    }
    let muted = TextStyle::fg(TEXT_MUTED);
    let plot_rows = usize::from(area.height) - 4;
    let y_ticks = nice_ticks(y_axis.min, y_axis.max, (plot_rows / 3).clamp(2, 8));
    let y_labels: Vec<String> = y_ticks
        .values
        .iter()
        .map(|v| grouped(*v, y_ticks.decimals))
        .collect();
    let gutter = y_labels.iter().map(|l| width(l)).max().unwrap_or(1) + 1;
    let gutter_u16 = u16::try_from(gutter).unwrap_or(area.width);
    let plot_x = area.x + gutter_u16 + 1;
    let plot_cols = usize::from(area.right().saturating_sub(plot_x + 1));
    if plot_cols < 4 {
        return;
    }
    let plot_y = area.y + 1;
    let x_ticks = nice_ticks(x_axis.min, x_axis.max, (plot_cols / 12).clamp(2, 10));

    // Titles.
    p.spans(
        area.x,
        area.y,
        &fit(
            &[Span::new(y_axis.title.clone(), muted.bold())],
            usize::from(area.width),
            Justify::Left,
            TextStyle::NONE,
        ),
        None,
        BACKGROUND,
        BACKGROUND,
    );
    p.spans(
        area.x,
        area.bottom() - 1,
        &fit(
            &[Span::new(x_axis.title.clone(), muted.bold())],
            usize::from(area.width),
            Justify::Center,
            TextStyle::NONE,
        ),
        None,
        BACKGROUND,
        BACKGROUND,
    );

    // Y axis: labels right-aligned in the gutter, `┤` on tick rows.
    let axis_x = plot_x - 1;
    let dot_rows = i64::try_from(plot_rows * 4 - 1).unwrap_or(0);
    let tick_rows: Vec<(u16, &String)> = y_ticks
        .values
        .iter()
        .zip(&y_labels)
        .map(|(v, label)| {
            let dot = dot_rows - to_dot(*v, y_ticks.lo, y_ticks.hi, dot_rows);
            (plot_y + u16::try_from(dot / 4).unwrap_or(0), label)
        })
        .collect();
    for row in plot_y..plot_y + u16::try_from(plot_rows).unwrap_or(0) {
        let label = tick_rows.iter().find(|(r, _)| *r == row).map(|(_, l)| *l);
        let (glyph, text) = label.map_or(("│", String::new()), |l| ("┤", l.clone()));
        p.spans(
            area.x,
            row,
            &fit(&[Span::new(text, muted)], gutter, Justify::Right, muted),
            None,
            BACKGROUND,
            BACKGROUND,
        );
        p.spans(
            axis_x,
            row,
            &[Span::new(glyph, muted)],
            None,
            BACKGROUND,
            BACKGROUND,
        );
    }

    // X axis line with `┬` ticks and centered labels that do not overlap.
    let axis_y = plot_y + u16::try_from(plot_rows).unwrap_or(0);
    let dot_cols = i64::try_from(plot_cols * 2 - 1).unwrap_or(0);
    let mut line = vec!["─"; plot_cols];
    let mut next_free = area.x;
    let mut tick_labels = Vec::new();
    for v in &x_ticks.values {
        let col = usize::try_from(to_dot(*v, x_ticks.lo, x_ticks.hi, dot_cols) / 2).unwrap_or(0);
        if let Some(slot) = line.get_mut(col) {
            *slot = "┬";
        }
        let label = grouped(*v, x_ticks.decimals);
        let center = plot_x + u16::try_from(col).unwrap_or(0);
        let half = u16::try_from(width(&label) / 2).unwrap_or(0);
        let start = center.saturating_sub(half).max(area.x);
        if start >= next_free && start + u16::try_from(width(&label)).unwrap_or(0) <= area.right() {
            next_free = start + u16::try_from(width(&label)).unwrap_or(0) + 1;
            tick_labels.push((start, label));
        }
    }
    p.spans(
        axis_x,
        axis_y,
        &[Span::new("└", muted)],
        None,
        BACKGROUND,
        BACKGROUND,
    );
    p.spans(
        plot_x,
        axis_y,
        &[Span::new(line.concat(), muted)],
        None,
        BACKGROUND,
        BACKGROUND,
    );
    for (start, label) in tick_labels {
        p.spans(
            start,
            axis_y + 1,
            &[Span::new(label, muted)],
            None,
            BACKGROUND,
            BACKGROUND,
        );
    }

    // Series.
    let mut raster = Raster::new(plot_cols, plot_rows);
    let to_dots = |(x, y): (f64, f64)| {
        (
            to_dot(x, x_ticks.lo, x_ticks.hi, dot_cols),
            dot_rows - to_dot(y, y_ticks.lo, y_ticks.hi, dot_rows),
        )
    };
    let mut ordered: Vec<&Series> = series.iter().collect();
    ordered.sort_by_key(|s| s.priority);
    for s in ordered {
        let dots: Vec<(i64, i64)> = s
            .points
            .iter()
            .filter(|(x, y)| x.is_finite() && y.is_finite())
            .map(|pt| to_dots(*pt))
            .collect();
        match s.mark {
            Mark::Dot => dots
                .iter()
                .for_each(|d| raster.set(d.0, d.1, s.color, s.priority)),
            Mark::Block => {
                for (x, y) in &dots {
                    let (bx, by) = (x - x % 2, y - y % 4 + 1);
                    for (ox, oy) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                        raster.set(bx + ox, by + oy, s.color, s.priority);
                    }
                }
            }
            Mark::Line => {
                for pair in dots.windows(2) {
                    raster.line(pair[0], pair[1], s.color, s.priority);
                }
                if let [only] = dots.as_slice() {
                    raster.set(only.0, only.1, s.color, s.priority);
                }
            }
        }
    }
    raster.render(p, plot_x, plot_y);

    // Point labels one cell right of their point, when they fit the plot.
    for label in labels {
        let (dx, dy) = to_dots(label.at);
        let col = plot_x + u16::try_from(dx / 2).unwrap_or(0) + 1;
        let row = plot_y + u16::try_from(dy / 4).unwrap_or(0);
        if col + u16::try_from(width(&label.text)).unwrap_or(0)
            <= plot_x + u16::try_from(plot_cols).unwrap_or(0)
        {
            p.spans(
                col,
                row,
                &[Span::new(label.text.clone(), label.style)],
                None,
                BACKGROUND,
                BACKGROUND,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use ratatui::buffer::Buffer;

    use super::*;

    #[test]
    fn nice_ticks_use_one_two_five_steps() {
        let t = nice_ticks(3.2, 97.0, 6);
        assert_eq!(t.values, vec![0.0, 20.0, 40.0, 60.0, 80.0, 100.0]);
        assert_eq!(t.decimals, 0);
        let t = nice_ticks(0.12, 0.47, 5);
        assert_eq!(t.lo, 0.1);
        assert_eq!(t.decimals, 1);
        // A single value still gets a range around it.
        let t = nice_ticks(50.0, 50.0, 5);
        assert!(t.lo < 50.0 && t.hi > 50.0);
    }

    #[test]
    fn braille_dots_follow_unicode_numbering() {
        let mut r = Raster::new(1, 1);
        r.set(0, 0, (1, 1, 1), 0);
        r.set(1, 3, (1, 1, 1), 0);
        assert_eq!(r.dots[0], 0x01 | 0x80);
        let mut r = Raster::new(2, 1);
        r.line((0, 0), (3, 3), (1, 1, 1), 0);
        assert_eq!(r.dots, vec![0x01 | 0x10, 0x04 | 0x80]);
    }

    #[test]
    fn higher_priority_series_owns_a_shared_cell() {
        let mut r = Raster::new(1, 1);
        r.set(0, 0, (9, 9, 9), 2);
        r.set(1, 1, (1, 1, 1), 1);
        assert_eq!(r.colors[0], Some((2, (9, 9, 9))));
    }

    #[test]
    fn plot_draws_axes_ticks_and_points() {
        let area = Rect::new(0, 0, 40, 12);
        let mut buf = Buffer::empty(area);
        let mut p = Painter::new(&mut buf, area);
        plot(
            &mut p,
            area,
            &Axis {
                title: "x".into(),
                min: 0.0,
                max: 100.0,
            },
            &Axis {
                title: "y".into(),
                min: 0.0,
                max: 10.0,
            },
            &[Series {
                points: vec![(0.0, 0.0), (100.0, 10.0)],
                color: (1, 2, 3),
                mark: Mark::Dot,
                priority: 0,
            }],
            &[],
        );
        let text: Vec<String> = (0..area.height)
            .map(|y| {
                (0..area.width)
                    .map(|x| buf[(x, y)].symbol().to_owned())
                    .collect()
            })
            .collect();
        assert!(text[0].starts_with('y'));
        assert!(text[9].contains('└'));
        assert!(text[10].trim_start().starts_with('0'));
        assert!(text[10].contains("100"));
        // Bottom-left and top-right dots.
        let braille: usize = text
            .iter()
            .map(|l| {
                l.chars()
                    .filter(|c| ('\u{2801}'..='\u{28ff}').contains(c))
                    .count()
            })
            .sum();
        assert_eq!(braille, 2);
    }
}
