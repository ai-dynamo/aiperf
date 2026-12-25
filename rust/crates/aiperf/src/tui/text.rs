// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Styled text, terminal cell widths, wrapping, and the painter that writes cells.

use ratatui::buffer::Buffer;
use ratatui::layout::Rect;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

use crate::tui::style::{Rgb, TextStyle};

/// A run of text with one style.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Span {
    /// Text content (no newlines).
    pub text: String,
    /// Style relative to the containing widget.
    pub style: TextStyle,
}

impl Span {
    /// Construct a span.
    #[must_use]
    pub fn new(text: impl Into<String>, style: TextStyle) -> Self {
        Self {
            text: text.into(),
            style,
        }
    }
}

/// Terminal cell width of one character (control characters count as zero).
#[must_use]
pub fn char_width(ch: char) -> usize {
    ch.width().unwrap_or(0)
}

/// Terminal cell width of a string, summed per character.
///
/// This is the measure the dashboard's cell grid uses, where each scalar owns
/// its own cell. It is *not* sequence-aware: a ZWJ emoji or a regional-indicator
/// pair is counted as several glyphs. Use [`display_width`] wherever the result
/// decides column alignment in a rendered table.
#[must_use]
pub fn width(text: &str) -> usize {
    text.chars().map(char_width).sum()
}

/// Total cell width of spans.
#[must_use]
pub fn spans_width(spans: &[Span]) -> usize {
    spans.iter().map(|s| width(&s.text)).sum()
}

/// Render control and terminal-format characters as visible escapes so a value
/// taken from a file or a server cannot act on the reader's terminal.
///
/// A table cell is one line: a raw `\n` splits the row, a raw `\t` advances to
/// the next tab stop and shifts every later column, and a raw `\x1b` starts an
/// escape sequence that can repaint the screen, move the cursor, or set the
/// window title. The escape keeps the value readable and lossless — `\x1b`
/// becomes the six characters `\u{1b}` — instead of dropping it, so the reader
/// can still see what the file contained. Printable text, including wide,
/// combining, and non-joiner emoji base glyphs, is returned unchanged.
/// Zero-width joiners and every other format character (Cf) are escaped
/// visibly, so a ZWJ emoji sequence such as `👨‍👩‍👧` renders as
/// `👨\u{200d}👩\u{200d}👧` rather than as one glyph.
///
/// `char::is_control` is Cc only, so it misses the bidi overrides (U+202E and
/// the rest of Cf) that reorder a rendered cell, and U+2028/U+2029 (Zl/Zp)
/// that split a line for a line-oriented reader. This delegates to
/// [`aiperf_core::fsio::text::terminal_safe`], the workspace owner of that
/// table, so a cell cannot be narrower than the rest of the console surfaces.
#[must_use]
pub fn escape_control(text: &str) -> String {
    aiperf_core::fsio::text::terminal_safe(text)
}

/// Terminal cell width of a string, measured as one *sequence* rather than as a
/// sum of independent scalars.
///
/// [`width`] adds each character's width, which is correct for plain text but
/// wrong for a sequence a terminal draws as a single glyph: the ZWJ emoji
/// `👨‍👩‍👧` is three 2-cell scalars joined by two zero-width joiners, so scalar
/// summation reports 6 cells where the terminal draws 2. Padding a column by the
/// summed figure leaves that row short and shifts every later column, so any
/// alignment decision must use this measure instead.
///
/// This folds the string once with the Unicode-width crate's sequence-aware
/// measure, which accounts for ZWJ emoji sequences, emoji modifiers, regional
/// indicator pairs, and variation selectors. Combining marks stay zero width
/// (`e` + U+0301 is one cell), CJK ideographs stay two cells each, and
/// right-to-left letters keep their per-scalar width.
#[must_use]
pub fn display_width(text: &str) -> usize {
    UnicodeWidthStr::width(text)
}

/// Split `text` after at most `cells` cells, never splitting a wide glyph
/// (Rich `chop_cells`: a glyph that does not fit moves to the next piece).
#[must_use]
pub fn split_at_cells(text: &str, cells: usize) -> (&str, &str) {
    let mut used = 0;
    for (idx, ch) in text.char_indices() {
        let w = char_width(ch);
        if used + w > cells {
            return text.split_at(idx);
        }
        used += w;
    }
    (text, "")
}

/// Truncate spans to `cells`, returning the kept prefix.
#[must_use]
pub fn truncate_spans(spans: &[Span], cells: usize) -> Vec<Span> {
    let mut out = Vec::new();
    let mut left = cells;
    for span in spans {
        if left == 0 {
            break;
        }
        let (head, _) = split_at_cells(&span.text, left);
        left -= width(head);
        if !head.is_empty() {
            out.push(Span::new(head, span.style));
        }
    }
    out
}

/// Drop the first `cells` cells of `spans` (horizontal scrolling). A wide glyph
/// cut in half becomes a space, as a terminal shows it.
#[must_use]
pub fn skip_cells(spans: &[Span], cells: usize) -> Vec<Span> {
    if cells == 0 {
        return spans.to_vec();
    }
    let mut out = Vec::new();
    let mut left = cells;
    for span in spans {
        if left == 0 {
            out.push(span.clone());
            continue;
        }
        let mut text = String::new();
        for ch in span.text.chars() {
            let w = char_width(ch);
            if left == 0 {
                text.push(ch);
            } else if w > left {
                text.push_str(&" ".repeat(w - left));
                left = 0;
            } else {
                left -= w;
            }
        }
        if !text.is_empty() {
            out.push(Span::new(text, span.style));
        }
    }
    out
}

/// Horizontal justification inside a fixed width.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Justify {
    /// Pad on the right.
    Left,
    /// Pad on the left.
    Right,
    /// Pad both sides (extra cell on the right, as Rich does).
    Center,
}

/// Fit spans into exactly `cells` cells: justify with `pad` style or truncate.
#[must_use]
pub fn fit(spans: &[Span], cells: usize, justify: Justify, pad: TextStyle) -> Vec<Span> {
    let used = spans_width(spans);
    if used >= cells {
        return truncate_spans(spans, cells);
    }
    let gap = cells - used;
    let (left, right) = match justify {
        Justify::Left => (0, gap),
        Justify::Right => (gap, 0),
        Justify::Center => (gap / 2, gap - gap / 2),
    };
    let mut out = Vec::with_capacity(spans.len() + 2);
    if left > 0 {
        out.push(Span::new(" ".repeat(left), pad));
    }
    out.extend(spans.iter().cloned());
    if right > 0 {
        out.push(Span::new(" ".repeat(right), pad));
    }
    out
}

/// Rich word wrapping (`Text.wrap` with `overflow="fold"`): break on spaces,
/// fold words longer than the width. Returns the lines as plain strings.
#[must_use]
pub fn word_wrap(text: &str, cells: usize) -> Vec<String> {
    let cells = cells.max(1);
    let mut lines: Vec<String> = Vec::new();
    let mut line = String::new();
    let mut line_width = 0;
    for word in split_words(text) {
        let word_width = width(word);
        let trimmed = word.trim_end();
        if line_width + width(trimmed) <= cells {
            line.push_str(word);
            line_width += word_width;
            continue;
        }
        if !line.is_empty() {
            lines.push(line.trim_end().to_owned());
            line.clear();
        }
        let mut rest = word;
        while width(rest.trim_end()) > cells {
            let (head, tail) = split_at_cells(rest, cells);
            let (head, tail) = if head.is_empty() {
                // A glyph wider than the line still advances (one per line),
                // or the loop would never end.
                let n = rest.chars().next().map_or(rest.len(), char::len_utf8);
                rest.split_at(n)
            } else {
                (head, tail)
            };
            lines.push(head.to_owned());
            rest = tail;
        }
        line.push_str(rest);
        line_width = width(rest);
    }
    if !line.is_empty() || lines.is_empty() {
        lines.push(line.trim_end().to_owned());
    }
    lines
}

/// Words including their trailing whitespace (Rich `re_word = \s*\S+\s*`).
fn split_words(text: &str) -> Vec<&str> {
    let mut words = Vec::new();
    let mut start = 0;
    let mut seen_non_space = false;
    let mut in_trailing_space = false;
    for (idx, ch) in text.char_indices() {
        if ch.is_whitespace() {
            if seen_non_space {
                in_trailing_space = true;
            }
        } else if in_trailing_space {
            words.push(&text[start..idx]);
            start = idx;
            in_trailing_space = false;
        } else {
            seen_non_space = true;
        }
    }
    if start < text.len() {
        words.push(&text[start..]);
    }
    words
}

/// Writes styled cells into a ratatui buffer, clipped to a rectangle.
pub struct Painter<'a> {
    buf: &'a mut Buffer,
    clip: Rect,
}

impl<'a> Painter<'a> {
    /// Paint into `buf`, never outside `clip`.
    pub fn new(buf: &'a mut Buffer, clip: Rect) -> Self {
        Self { buf, clip }
    }

    /// The same buffer with a tighter clip.
    pub fn sub(&mut self, clip: Rect) -> Painter<'_> {
        Painter {
            buf: self.buf,
            clip: self.clip.intersection(clip),
        }
    }

    /// The clip rectangle.
    #[must_use]
    pub const fn clip(&self) -> Rect {
        self.clip
    }

    /// Fill a rectangle with spaces in `style`.
    pub fn fill(&mut self, area: Rect, fg: Option<Rgb>, bg: Rgb) {
        let area = self.clip.intersection(area);
        let style = TextStyle::NONE.paint(fg, bg, bg);
        for y in area.top()..area.bottom() {
            for x in area.left()..area.right() {
                if let Some(cell) = self.buf.cell_mut((x, y)) {
                    cell.reset();
                    cell.set_symbol(" ");
                    cell.set_style(style);
                }
            }
        }
    }

    /// Write spans at `(x, y)`; `default_fg` applies to unstyled foregrounds,
    /// `bg` is the widget background and `dim_base` the color dim blends toward.
    /// Returns the x after the last written cell.
    pub fn spans(
        &mut self,
        x: u16,
        y: u16,
        spans: &[Span],
        default_fg: Option<Rgb>,
        bg: Rgb,
        dim_base: Rgb,
    ) -> u16 {
        let mut cx = x;
        for span in spans {
            let style = span.style.paint(default_fg, bg, dim_base);
            for ch in span.text.chars() {
                let w = char_width(ch);
                if w == 0 {
                    continue;
                }
                let w = u16::try_from(w).unwrap_or(1);
                if self.contains(cx, y) && self.contains(cx + w - 1, y) {
                    if let Some(cell) = self.buf.cell_mut((cx, y)) {
                        cell.reset();
                        cell.set_char(ch);
                        cell.set_style(style);
                    }
                    // Like ratatui's `set_stringn`: cells covered by a wide glyph are
                    // reset (the backend diff skips them) but keep its background.
                    for extra in 1..w {
                        if let Some(cell) = self.buf.cell_mut((cx + extra, y)) {
                            cell.reset();
                            cell.set_style(style);
                        }
                    }
                } else if self.contains(cx, y) {
                    // A wide glyph cut by the clip edge renders as a blank.
                    if let Some(cell) = self.buf.cell_mut((cx, y)) {
                        cell.reset();
                        cell.set_symbol(" ");
                        cell.set_style(style);
                    }
                }
                cx = cx.saturating_add(w);
            }
        }
        cx
    }

    /// Copy rows `src_top..` of `src` (an off-screen layer) into `dest`, clipped.
    pub fn blit(&mut self, src: &Buffer, src_top: u16, dest: Rect) {
        let dest = self.clip.intersection(dest);
        for dy in 0..dest.height {
            let sy = src_top.saturating_add(dy);
            if sy >= src.area.bottom() {
                break;
            }
            for dx in 0..dest.width.min(src.area.width) {
                if let Some(cell) = self.buf.cell_mut((dest.x + dx, dest.y + dy)) {
                    *cell = src[(src.area.x + dx, sy)].clone();
                }
            }
        }
    }

    fn contains(&self, x: u16, y: u16) -> bool {
        x >= self.clip.left()
            && x < self.clip.right()
            && y >= self.clip.top()
            && y < self.clip.bottom()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escape_control_keeps_printable_text_and_escapes_control_characters() {
        // A raw ESC would start a terminal escape sequence; a raw newline would
        // split a table row; a raw tab would shift every later column.
        assert_eq!(
            escape_control("evil\x1b[31mRED\x1b[0m"),
            "evil\\u{1b}[31mRED\\u{1b}[0m"
        );
        assert_eq!(escape_control("line1\nline2"), "line1\\nline2");
        assert_eq!(escape_control("a\tb"), "a\\tb");
        assert_eq!(escape_control("a\rb"), "a\\rb");
        assert_eq!(escape_control("bell\x07"), "bell\\u{7}");
        // A bidi override is Cf, not Cc, so a Cc-only check would pass it
        // through and let a server-discovered model id reorder the cell.
        assert_eq!(escape_control("a\u{202e}b"), "a\\u{202e}b");
        // U+2028/U+2029 are Zl/Zp: a line-oriented reader splits on them.
        assert_eq!(escape_control("a\u{2028}b"), "a\\u{2028}b");
        assert_eq!(escape_control("a\u{2029}b"), "a\\u{2029}b");
        assert_eq!(escape_control("a\u{2066}b"), "a\\u{2066}b");
        // Printable text is untouched, including wide, combining, and emoji.
        for text in ["模型-A", "e\u{301}", "🚀", "plain ascii", ""] {
            assert_eq!(escape_control(text), text);
        }
        // ZWJ is Cf: the shared policy escapes it visibly, so a joined emoji
        // sequence is shown as its parts. The input here is written with
        // explicit escapes so the literal carries no invisible character.
        assert_eq!(
            escape_control("\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}"),
            "\u{1F468}\\u{200d}\u{1F469}\\u{200d}\u{1F467}"
        );
        assert_eq!(escape_control("a\u{200c}b"), "a\\u{200c}b");
        // The escaped form is what a column measures, so the row stays aligned.
        assert_eq!(width(&escape_control("模型\n")), 6);
    }

    #[test]
    fn display_width_measures_sequences_not_scalars() {
        // CJK ideographs are two cells each: 4 scalars, 8 bytes, 6 cells.
        assert_eq!(display_width("模型-A"), 6);
        // A combining accent adds a scalar but no cell.
        assert_eq!(display_width("e\u{301}"), 1);
        // A ZWJ emoji is one 2-cell glyph despite three 2-cell scalars.
        assert_eq!(display_width("👨‍👩‍👧"), 2);
        // Right-to-left letters keep their per-scalar width.
        assert_eq!(display_width("موديل-ب"), 7);
        assert_eq!(display_width("plain"), 5);
        // The scalar sum is exactly what makes the ZWJ case wrong, which is why
        // a table cannot align with `width`.
        assert_eq!(width("👨‍👩‍👧"), 6);
    }

    #[test]
    fn wide_glyphs_split_on_cell_boundaries() {
        assert_eq!(split_at_cells("模型ab", 3), ("模", "型ab"));
        assert_eq!(width("模型 ✅ 🚀"), 10);
    }

    #[test]
    fn word_wrap_advances_past_a_glyph_wider_than_the_line() {
        // A 2-cell glyph in 1 cell would otherwise loop forever.
        assert_eq!(word_wrap("a模b", 1), vec!["a", "模", "b"]);
    }

    #[test]
    fn word_wrap_breaks_on_spaces_and_folds_long_words() {
        assert_eq!(
            word_wrap(
                "Waiting for in-flight requests to finish. Press ctrl+c again to force quit.",
                57
            ),
            vec![
                "Waiting for in-flight requests to finish. Press ctrl+c",
                "again to force quit."
            ]
        );
        assert_eq!(word_wrap("abcdefgh", 3), vec!["abc", "def", "gh"]);
    }
}
