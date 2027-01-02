// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Textual `DataTable`: header row, zebra stripes, cell padding 1, scrollbars.

use ratatui::layout::Rect;

use crate::tui::style::{
    BACKGROUND, FOREGROUND, HEADER_FILL, PANEL, TextStyle, ZEBRA_EVEN, ZEBRA_EVEN_FILL,
};
use crate::tui::text::{Justify, Painter, Span, fit, skip_cells, spans_width, width};
use crate::tui::widgets::scrollbar;

/// A table's scroll position in cells (columns) and data rows; clamped on render.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scroll {
    /// Columns scrolled past on the left.
    pub x: usize,
    /// Data rows scrolled past at the top (the header row stays fixed).
    pub y: usize,
    /// The largest `y` at the last render (the bottom of the table).
    pub max_y: usize,
}

impl Scroll {
    /// Move by `dx` columns and `dy` rows; clamping happens at render.
    pub fn by(&mut self, dx: isize, dy: isize) {
        self.x = self.x.saturating_add_signed(dx);
        self.y = self.y.saturating_add_signed(dy);
    }
}

/// Tail-following scroll for an append-only table, like the log viewer:
/// it stays on the newest rows until scrolled up, and follows again once
/// scrolled back to the bottom.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FollowScroll {
    /// The underlying offsets.
    pub scroll: Scroll,
    is_pinned: bool,
}

impl FollowScroll {
    /// Move by `dx` columns and `dy` rows; up pins, reaching the bottom follows.
    pub fn by(&mut self, dx: isize, dy: isize) {
        if self.is_pinned {
            self.scroll.by(dx, dy);
        } else {
            // Following sits at the bottom whatever `y` held before.
            self.scroll.y = self.scroll.max_y;
            self.scroll.by(dx, dy);
        }
        // Nothing to scroll back to yet: keep following.
        if dy < 0 && self.scroll.max_y > 0 {
            self.is_pinned = true;
        } else if self.scroll.y >= self.scroll.max_y {
            self.is_pinned = false;
        }
    }

    /// Whether the view follows the newest rows.
    #[must_use]
    pub const fn is_following(&self) -> bool {
        !self.is_pinned
    }

    /// The scroll to render with (at the bottom while following).
    pub fn for_render(&mut self) -> &mut Scroll {
        if !self.is_pinned {
            self.scroll.y = usize::MAX;
        }
        &mut self.scroll
    }
}

/// One table cell's styled content.
pub trait TableCell {
    /// The cell's spans, in order.
    fn spans(&self) -> &[Span];
}

impl TableCell for Span {
    fn spans(&self) -> &[Span] {
        std::slice::from_ref(self)
    }
}

impl TableCell for Vec<Span> {
    fn spans(&self) -> &[Span] {
        self
    }
}

/// Draw a Textual `DataTable` (zebra stripes, padding 1, fixed header row)
/// with scrollbars, at `scroll` (clamped in place to the scrollable range).
/// A cell is any [`TableCell`]: one span, or several (a bar and its label).
pub fn render<C: TableCell>(
    p: &mut Painter<'_>,
    area: Rect,
    header: &[&str],
    justify: &[Justify],
    rows: &[Vec<C>],
    scroll: &mut Scroll,
) {
    if area.width == 0 || area.height == 0 {
        return;
    }
    let mut widths: Vec<usize> = header.iter().map(|h| width(h)).collect();
    for row in rows {
        for (i, cell) in row.iter().enumerate() {
            if let Some(w) = widths.get_mut(i) {
                *w = (*w).max(spans_width(cell.spans()));
            }
        }
    }
    let table_width: usize = widths.iter().map(|w| w + 2).sum();
    let total_height = rows.len() + 1;
    let mut view_w = usize::from(area.width);
    let mut view_h = usize::from(area.height);
    let needs_v = total_height > view_h;
    if needs_v {
        view_w = view_w.saturating_sub(2);
    }
    let needs_h = table_width > view_w;
    if needs_h {
        view_h = view_h.saturating_sub(1);
    }
    let needs_v = total_height > view_h;
    let view_w = if needs_v {
        usize::from(area.width).saturating_sub(2)
    } else {
        usize::from(area.width)
    };
    let view = Rect::new(
        area.x,
        area.y,
        u16::try_from(view_w).unwrap_or(0),
        u16::try_from(view_h).unwrap_or(0),
    );
    scroll.x = scroll.x.min(table_width.saturating_sub(view_w));
    scroll.max_y = total_height.saturating_sub(view_h);
    scroll.y = scroll.y.min(scroll.max_y);
    let mut sub = p.sub(view);
    // The DataTable paints its whole region, including below the last row.
    sub.fill(view, Some(FOREGROUND), BACKGROUND);

    // Header row.
    let mut y = view.y;
    let header_style = TextStyle::fg(FOREGROUND).bold();
    let mut spans = Vec::new();
    for (i, h) in header.iter().enumerate() {
        spans.push(Span::new(" ", header_style));
        spans.extend(fit(
            &[Span::new(*h, header_style)],
            widths[i],
            justify.get(i).copied().unwrap_or(Justify::Left),
            header_style,
        ));
        spans.push(Span::new(" ", header_style));
    }
    let x_end = sub.spans(
        view.x,
        y,
        &skip_cells(&spans, scroll.x),
        Some(FOREGROUND),
        PANEL,
        BACKGROUND,
    );
    if x_end < view.right() {
        sub.fill(
            Rect::new(x_end, y, view.right() - x_end, 1),
            Some(FOREGROUND),
            HEADER_FILL,
        );
    }
    y += 1;
    for (index, row) in rows.iter().enumerate().skip(scroll.y) {
        if y >= view.bottom() {
            break;
        }
        let even = index % 2 == 0;
        let row_bg = if even { ZEBRA_EVEN } else { BACKGROUND };
        let fill_bg = if even { ZEBRA_EVEN_FILL } else { BACKGROUND };
        let mut spans = Vec::new();
        // Cells beyond the header have no column (and are not drawn).
        for (i, cell) in row.iter().enumerate().take(widths.len()) {
            spans.push(Span::new(" ", TextStyle::NONE));
            let cell = cell.spans();
            spans.extend(fit(
                cell,
                widths[i],
                justify.get(i).copied().unwrap_or(Justify::Left),
                // A justified Rich `Text` pads with its own style.
                cell.first().map_or(TextStyle::NONE, |span| span.style),
            ));
            spans.push(Span::new(" ", TextStyle::NONE));
        }
        let x_end = sub.spans(
            view.x,
            y,
            &skip_cells(&spans, scroll.x),
            Some(FOREGROUND),
            row_bg,
            BACKGROUND,
        );
        if x_end < view.right() {
            sub.fill(
                Rect::new(x_end, y, view.right() - x_end, 1),
                Some(FOREGROUND),
                fill_bg,
            );
        }
        y += 1;
    }
    if needs_v {
        let gutter = Rect::new(view.right(), area.y, 2, u16::try_from(view_h).unwrap_or(0));
        scrollbar::vertical(
            p,
            scrollbar::DEFAULT,
            gutter,
            total_height,
            view_h,
            scroll.y,
        );
    }
    if needs_v && needs_h {
        // The scrollbar corner takes the track color.
        let corner = Rect::new(view.right(), view.bottom(), 2, 1);
        p.fill(corner, None, scrollbar::DEFAULT.track);
    }
    if needs_h {
        let bar = Rect::new(
            area.x,
            area.y + u16::try_from(view_h).unwrap_or(0),
            u16::try_from(view_w).unwrap_or(0),
            1,
        );
        scrollbar::horizontal(p, scrollbar::DEFAULT, bar, table_width, view_w, scroll.x);
    }
}

#[cfg(test)]
mod tests {
    use ratatui::buffer::Buffer;

    use super::*;
    use crate::tui::style::TextStyle;

    /// Render `count` one-cell rows into a 6-row area (header + 5 rows).
    fn draw(follow: &mut FollowScroll, count: usize) {
        let area = Rect::new(0, 0, 20, 6);
        let rows: Vec<Vec<Span>> = (0..count)
            .map(|i| vec![Span::new(i.to_string(), TextStyle::NONE)])
            .collect();
        let mut buf = Buffer::empty(area);
        let mut p = Painter::new(&mut buf, area);
        render(
            &mut p,
            area,
            &["n"],
            &[Justify::Right],
            &rows,
            follow.for_render(),
        );
    }

    #[test]
    fn follow_scroll_tails_until_scrolled_up_and_resumes_at_the_bottom() {
        let mut follow = FollowScroll::default();
        draw(&mut follow, 20);
        assert_eq!((follow.scroll.y, follow.scroll.max_y), (15, 15));
        draw(&mut follow, 30);
        assert_eq!(follow.scroll.y, 25, "new rows stay in view");
        follow.by(0, -3);
        assert!(!follow.is_following());
        draw(&mut follow, 40);
        assert_eq!(follow.scroll.y, 22, "a pinned view does not move");
        follow.by(0, 100);
        assert!(follow.is_following(), "reaching the bottom follows again");
        draw(&mut follow, 45);
        assert_eq!(follow.scroll.y, 40);
    }
}
