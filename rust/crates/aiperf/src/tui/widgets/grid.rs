// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rich `Table.grid` used by the progress stats.

use aiperf_results::rich::table::shrink_column_widths;
use ratatui::layout::Rect;

use crate::tui::style::{Ansi, BACKGROUND, FOREGROUND, TextStyle};
use crate::tui::text::{
    Justify, Painter, Span, fit, spans_width, split_at_cells, width, word_wrap,
};

/// One stats-grid row: a label and a value that is either a styled Rich `Text`
/// (its base style also pads the cell) or markup (padded with the column style).
pub struct GridRow {
    label: String,
    value: Vec<Span>,
    base: TextStyle,
}

impl GridRow {
    /// A styled Rich `Text` value: its base style pads the cell.
    #[must_use]
    pub fn text(label: String, value: Vec<Span>) -> Self {
        let base = value.first().map_or(TextStyle::NONE, |s| s.style);
        Self { label, value, base }
    }

    /// A markup value: padded with the column style.
    #[must_use]
    pub fn markup(label: String, value: Vec<Span>) -> Self {
        Self {
            label,
            value,
            base: TextStyle::NONE,
        }
    }
}

/// A Rich `Table.grid(padding=(0, 1, 0, 0))` of right-justified bold cyan labels
/// and bold white values.
pub fn grid(p: &mut Painter<'_>, area: Rect, rows: &[GridRow]) {
    let (label_w, value_w) = column_widths(rows, area.width);
    let label_style = TextStyle::fg(Ansi::Cyan.rgb()).bold();
    let value_style = TextStyle::fg(Ansi::White.rgb()).bold();
    let mut y = area.y;
    for row in rows {
        let (label, value) = (&row.label, &row.value);
        if y >= area.bottom() {
            break;
        }
        let label_lines = wrap_cell(&[Span::new(label.clone(), label_style)], label_w - 1);
        let value_spans: Vec<Span> = value
            .iter()
            .map(|s| Span::new(s.text.clone(), value_style.patch(s.style)))
            .collect();
        let value_lines = wrap_cell(&value_spans, value_w);
        let height = label_lines.len().max(value_lines.len());
        for i in 0..height {
            if y >= area.bottom() {
                break;
            }
            let mut line = fit(
                label_lines.get(i).map_or(&[][..], Vec::as_slice),
                label_w - 1,
                Justify::Right,
                label_style,
            );
            line.push(Span::new(" ", label_style));
            let value_line = value_lines.get(i).cloned().unwrap_or_default();
            // Rich pads with the Text base style: Status is a styled Text, the rest are markup.
            let pad_style = value_style.patch(row.base);
            line.extend(fit(&value_line, value_w, Justify::Left, pad_style));
            p.spans(area.x, y, &line, Some(FOREGROUND), BACKGROUND, BACKGROUND);
            y += 1;
        }
    }
}

/// The label and value column widths for `rows` within `available` cells.
fn column_widths(rows: &[GridRow], available: u16) -> (usize, usize) {
    let label_w = rows.iter().map(|r| width(&r.label)).max().unwrap_or(0);
    let value_w = rows
        .iter()
        .map(|r| spans_width(&r.value))
        .max()
        .unwrap_or(0);
    let collapsed = collapse_widths(
        &[label_w + 1, value_w],
        &[true, true],
        usize::from(available),
    );
    (collapsed[0].max(2), collapsed[1].max(1))
}

/// The rows [`grid`] draws for `rows` at `available` cells wide, wrapping
/// included.
#[must_use]
pub fn grid_height(rows: &[GridRow], available: u16) -> usize {
    let (label_w, value_w) = column_widths(rows, available);
    rows.iter()
        .map(|row| {
            let label = wrap_cell(
                &[Span::new(row.label.clone(), TextStyle::NONE)],
                label_w - 1,
            );
            wrap_cell(&row.value, value_w).len().max(label.len())
        })
        .sum()
}

/// Rich's column shrink for a non-expanding table
/// ([`aiperf_results::rich::table::shrink_column_widths`]) on terminal cell widths.
/// `widths` include each column's padding.
#[must_use]
pub fn collapse_widths(widths: &[usize], wrapable: &[bool], max_width: usize) -> Vec<usize> {
    let to_i64 = |value: usize| i64::try_from(value).unwrap_or(i64::MAX);
    let widths: Vec<i64> = widths.iter().copied().map(to_i64).collect();
    shrink_column_widths(&widths, wrapable, to_i64(max_width))
        .into_iter()
        .map(|width| usize::try_from(width).unwrap_or(0))
        .collect()
}

/// Wrap a cell's spans to `cells`. Long words fold via [`aiperf::tui::text::word_wrap`]
/// (Rich `overflow="fold"`); only a glyph wider than the cell is cut with `…`.
fn wrap_cell(spans: &[Span], cells: usize) -> Vec<Vec<Span>> {
    if spans_width(spans) <= cells {
        return vec![spans.to_vec()];
    }
    let style = spans.first().map_or(TextStyle::NONE, |s| s.style);
    let text: String = spans.iter().map(|s| s.text.as_str()).collect();
    word_wrap(&text, cells)
        .into_iter()
        .map(|line| {
            if width(&line) > cells {
                let (head, _) = split_at_cells(&line, cells.saturating_sub(1));
                vec![Span::new(format!("{head}…"), style)]
            } else {
                vec![Span::new(line, style)]
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use ratatui::buffer::Buffer;

    use super::*;

    #[test]
    fn narrow_stats_grid_wraps_without_clipping_labels_or_values() {
        let rows = vec![
            GridRow::text(
                "Status:".to_owned(),
                vec![Span::new("Grace Period", TextStyle::NONE)],
            ),
            GridRow::markup(
                "Live Concurrency:".to_owned(),
                vec![Span::new("123 requests in flight", TextStyle::NONE)],
            ),
        ];
        let height = u16::try_from(grid_height(&rows, 20)).expect("test grid height");
        assert!(height >= 4);
        let area = Rect::new(0, 0, 20, height);
        let mut buffer = Buffer::empty(area);
        grid(&mut Painter::new(&mut buffer, area), area, &rows);
        let text = (0..area.height)
            .map(|y| {
                (0..area.width)
                    .map(|x| buffer[(x, y)].symbol())
                    .collect::<String>()
            })
            .collect::<Vec<_>>()
            .join(" ");
        let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
        // Deliberate native folding, not Rich's default mid-word ellipsis.
        for word in [
            "Status:",
            "Grace",
            "Period",
            "Live",
            "Concurren",
            "cy:",
            "123",
            "requests",
            "in",
            "flight",
        ] {
            assert!(normalized.contains(word), "missing {word}: {normalized}");
        }
        assert!(
            !normalized.contains('…'),
            "unexpected clipping: {normalized}"
        );
    }
}
