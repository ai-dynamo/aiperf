// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The Application Logs panel (`SelectableRichLog`), with the oracle viewer's wrapping and ellipsis corrected.

use std::collections::VecDeque;

use ratatui::layout::Rect;

use super::{Panel, RenderContext};
use crate::tui::highlight::highlight;
use crate::tui::model::LogRecord;
use crate::tui::style::{BACKGROUND, LOG_TEXT, TextStyle, rich};
use crate::tui::text::{Painter, Span, split_at_cells, width};
use crate::tui::widgets::scrollbar;

/// Oracle `MAX_LOG_LINES`.
pub const MAX_LOG_LINES: usize = 2000;
/// Oracle `MAX_LOG_MESSAGE_LENGTH` (characters).
pub const MAX_LOG_MESSAGE_CHARS: usize = 500;
/// Log continuation lines indent only at or above this console width.
const INDENT_WIDTH_THRESHOLD: usize = 90;

/// Log viewer scroll state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LogScroll {
    /// Follow the newest line (oracle auto-scroll).
    Follow,
    /// Pinned with this wrapped line at the top, like Textual's `scroll_y`:
    /// new lines arriving below do not move the text being read.
    Pinned(usize),
}

/// Log viewer state.
///
/// Wrapping and highlighting a record is the expensive part of a frame, so each
/// record's wrapped lines are cached for the current wrap width and only the
/// visible window is copied per frame.
#[derive(Debug)]
pub struct LogsPanel {
    logs: VecDeque<LogRecord>,
    wrapped: VecDeque<Option<Vec<Vec<Span>>>>,
    wrap_width: usize,
    log_scroll: LogScroll,
    /// `(total wrapped lines, window rows)` from the last render, for scrolling.
    geometry: (usize, usize),
}

impl Default for LogsPanel {
    fn default() -> Self {
        Self {
            logs: VecDeque::with_capacity(MAX_LOG_LINES),
            wrapped: VecDeque::with_capacity(MAX_LOG_LINES),
            wrap_width: 0,
            log_scroll: LogScroll::Follow,
            geometry: (0, 0),
        }
    }
}

impl LogsPanel {
    /// Append one log record (over-long messages end with an ellipsis).
    pub fn on_log(&mut self, mut record: LogRecord) {
        if record.message.chars().count() > MAX_LOG_MESSAGE_CHARS {
            record.message = record
                .message
                .chars()
                .take(MAX_LOG_MESSAGE_CHARS - 1)
                .chain(std::iter::once('…'))
                .collect();
        }
        if self.logs.len() == MAX_LOG_LINES {
            self.logs.pop_front();
            let dropped = self
                .wrapped
                .pop_front()
                .flatten()
                .map_or(1, |lines| lines.len());
            // The pinned view keeps showing the same text as the buffer slides.
            if let LogScroll::Pinned(top) = &mut self.log_scroll {
                *top = top.saturating_sub(dropped);
            }
        }
        self.logs.push_back(record);
        self.wrapped.push_back(None);
    }

    /// Resume following the newest line.
    pub fn follow(&mut self) {
        self.log_scroll = LogScroll::Follow;
    }

    /// All records as plain text (no display wrapping).
    #[must_use]
    pub fn plain_text(&self) -> String {
        self.logs
            .iter()
            .map(plain_log_line)
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Wrap every record for `size_width`, reusing cached lines.
    fn ensure_wrapped(&mut self, size_width: usize) {
        if size_width != self.wrap_width {
            // Reflow at the new width.
            self.wrap_width = size_width;
            self.wrapped.iter_mut().for_each(|entry| *entry = None);
        }
        for (record, entry) in self.logs.iter().zip(self.wrapped.iter_mut()) {
            if entry.is_none() {
                *entry = Some(wrap_log(record, size_width));
            }
        }
    }

    fn draw_logs(&mut self, p: &mut Painter<'_>, rect: Rect, inner: Rect) {
        // padding 0 1, stable 2-cell vertical scrollbar gutter between content and right padding.
        let content = Rect::new(
            inner.x + 1,
            inner.y,
            inner.width.saturating_sub(4),
            inner.height,
        );
        let gutter = Rect::new(content.right(), inner.y, 2, inner.height);
        self.ensure_wrapped(log_size_width(rect.width));
        let total: usize = self.wrapped.iter().flatten().map(Vec::len).sum();
        let window = usize::from(content.height);
        let max_top = total.saturating_sub(window);
        let top = match self.log_scroll {
            LogScroll::Follow => max_top,
            LogScroll::Pinned(top) => top.min(max_top),
        };
        self.geometry = (total, window);
        let mut line_index = 0;
        let mut y = content.y;
        for lines in self.wrapped.iter().flatten() {
            if line_index + lines.len() <= top {
                line_index += lines.len();
                continue;
            }
            for line in lines {
                if line_index >= top && y < content.bottom() {
                    p.sub(content).spans(
                        content.x,
                        y,
                        line,
                        Some(LOG_TEXT),
                        BACKGROUND,
                        BACKGROUND,
                    );
                    y += 1;
                }
                line_index += 1;
            }
            if y >= content.bottom() {
                break;
            }
        }
        scrollbar::vertical(p, scrollbar::LOG_VIEWER, gutter, total, window, top);
    }
}

impl Panel for LogsPanel {
    fn render(&mut self, cx: &mut RenderContext<'_, '_>, outer: Rect, inner: Rect) {
        self.draw_logs(cx.painter, outer, inner);
    }

    fn scroll(&mut self, _dx: isize, dy: isize) {
        let (total, window) = self.geometry;
        let max_top = total.saturating_sub(window);
        let top = match self.log_scroll {
            LogScroll::Follow => max_top,
            LogScroll::Pinned(top) => top.min(max_top),
        };
        let top = top.saturating_add_signed(dy).min(max_top);
        // Reaching the bottom by any scroll resumes following (the oracle
        // re-evaluated this only on a mouse-wheel-down).
        self.log_scroll = if top >= max_top {
            LogScroll::Follow
        } else {
            LogScroll::Pinned(top)
        };
    }
}

/// `"[ts] LEVEL    message (file:line)"` without display wrapping.
#[must_use]
pub fn plain_log_line(record: &LogRecord) -> String {
    format!(
        "[{}] {:<8} {} {}",
        record.timestamp,
        record.level,
        record.message,
        log_suffix(record)
    )
}

/// `(file:line)`, `(file)`, or the logger name fallback.
#[must_use]
pub fn log_suffix(record: &LogRecord) -> String {
    let file = record.filename.as_deref().unwrap_or("aiperf");
    match record.lineno {
        Some(line) => format!("({file}:{line})"),
        None => format!("({file})"),
    }
}

/// The widget `size.width` the oracle log viewer wraps against (border + padding excluded).
/// Content width the log pane wraps records at for a panel `panel_width` cells
/// wide: the panel minus its 1-cell left padding, 2-cell scrollbar gutter, and
/// 1-cell right padding.
///
/// A console print diverted into the pane must be laid out at this width, not
/// the terminal width, or the pane wraps it and breaks its own box.
pub fn log_content_width(panel_width: usize) -> usize {
    panel_width.saturating_sub(4)
}

fn log_size_width(panel_width: u16) -> usize {
    log_content_width(usize::from(panel_width))
}

/// Level styles (`SelectableRichLog.LOG_LEVEL_STYLES`).
fn level_style(level: &str) -> TextStyle {
    rich(match level {
        "TRACE" | "DEBUG" => "dim",
        "INFO" => "cyan",
        "NOTICE" => "blue",
        "WARNING" => "yellow",
        "SUCCESS" => "green",
        "ERROR" => "red",
        "CRITICAL" => "bold red",
        _ => "white",
    })
}

/// Wrap one record exactly like the corrected oracle viewer (cell widths, reflow).
fn wrap_log(record: &LogRecord, size_width: usize) -> Vec<Vec<Span>> {
    let console_width = if size_width > 0 {
        (size_width.saturating_sub(4)).max(40)
    } else {
        120
    };
    let target_width = console_width - 2;
    let prefix = format!("[{}] {:<8} ", record.timestamp, record.level);
    let prefix_len = prefix.chars().count();
    let content_width = target_width.saturating_sub(prefix_len).max(1);
    let indent = console_width >= INDENT_WIDTH_THRESHOLD;
    let continuation_width = if indent { content_width } else { target_width };
    let suffix = log_suffix(record);
    let full = format!("{} {}", record.message, suffix);
    let suffix_start = record.message.len() + 1;
    let mut pieces: Vec<&str> = Vec::new();
    let mut rest = full.as_str();
    while !rest.is_empty() {
        let cells = if pieces.is_empty() {
            content_width
        } else {
            continuation_width
        };
        if width(rest) <= cells {
            pieces.push(rest);
            break;
        }
        let (head, tail) = split_at_cells(rest, cells.max(1));
        let (head, tail) = if head.is_empty() {
            // A glyph wider than the line still advances.
            let n = rest.chars().next().map_or(rest.len(), char::len_utf8);
            rest.split_at(n)
        } else {
            (head, tail)
        };
        pieces.push(head);
        rest = tail;
    }
    let base = TextStyle::fg(LOG_TEXT);
    let suffix_style = TextStyle::NONE.dimmed().italic();
    let mut lines = Vec::with_capacity(pieces.len());
    let mut pos = 0;
    for (i, piece) in pieces.iter().enumerate() {
        let mut line = Vec::new();
        if i == 0 {
            line.push(Span::new(
                format!("[{}] ", record.timestamp),
                rich("log.time"),
            ));
            line.push(Span::new(
                format!("{:<8} ", record.level),
                level_style(&record.level),
            ));
        } else if indent {
            line.push(Span::new(" ".repeat(prefix_len), TextStyle::NONE));
        }
        let end = pos + piece.len();
        if pos >= suffix_start {
            line.push(Span::new(*piece, suffix_style));
        } else if end <= suffix_start {
            line.extend(highlight(piece, base));
        } else {
            let cut = suffix_start - pos;
            line.extend(highlight(&piece[..cut], base));
            line.push(Span::new(&piece[cut..], suffix_style));
        }
        pos = end;
        lines.push(line);
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record(message: &str) -> LogRecord {
        LogRecord {
            timestamp: "00:00:00.000".to_owned(),
            level: "INFO".to_owned(),
            message: message.to_owned(),
            filename: None,
            lineno: None,
        }
    }

    /// A panel with `lines` single-line records shown `window` rows at a time.
    fn panel(lines: usize, window: usize) -> LogsPanel {
        let mut panel = LogsPanel::default();
        for i in 0..lines {
            panel.on_log(record(&i.to_string()));
            panel
                .wrapped
                .back_mut()
                .expect("record")
                .replace(vec![Vec::new()]);
        }
        panel.geometry = (lines, window);
        panel
    }

    #[test]
    fn scrolling_up_pins_and_any_scroll_to_the_bottom_follows_again() {
        let mut logs = panel(10, 4);
        logs.scroll(0, -2);
        assert_eq!(logs.log_scroll, LogScroll::Pinned(4));
        // New lines arrive below the text being read.
        logs.on_log(record("new"));
        assert_eq!(logs.log_scroll, LogScroll::Pinned(4));
        // A scroll that reaches the bottom resumes following, however it got there.
        logs.geometry = (11, 4);
        logs.scroll(0, 3);
        assert_eq!(logs.log_scroll, LogScroll::Follow);
        // Scrolling down while following stays following.
        logs.scroll(0, 5);
        assert_eq!(logs.log_scroll, LogScroll::Follow);
    }

    #[test]
    fn a_pinned_view_stays_on_its_text_as_the_buffer_slides() {
        let mut logs = panel(MAX_LOG_LINES, 10);
        logs.scroll(0, -100);
        let LogScroll::Pinned(top) = logs.log_scroll else {
            panic!("pinned");
        };
        logs.on_log(record("evicts the oldest"));
        assert_eq!(logs.log_scroll, LogScroll::Pinned(top - 1));
    }

    #[test]
    fn wide_glyphs_reflow_at_the_new_width_without_losing_text() {
        let mut logs = LogsPanel::default();
        logs.on_log(record(
            "Wide glyphs: 模型加载完成 ✅ — tokenizer=Qwen/Qwen3 🚀 done",
        ));
        logs.ensure_wrapped(40);
        let narrow = logs.wrapped[0].clone().expect("narrow wrapped record");
        logs.ensure_wrapped(100);
        let wide = logs.wrapped[0].clone().expect("wide wrapped record");

        assert!(narrow.len() > wide.len());
        for line in &narrow {
            let cells: usize = line.iter().map(|span| width(&span.text)).sum();
            assert!(cells <= 38, "line exceeds the narrow log width: {cells}");
        }
        for glyph in ["模", "型", "✅", "🚀"] {
            for lines in [&narrow, &wide] {
                let text: String = lines
                    .iter()
                    .flatten()
                    .map(|span| span.text.as_str())
                    .collect();
                assert_eq!(text.matches(glyph).count(), 1, "lost or duplicated {glyph}");
            }
        }
    }

    #[test]
    fn copy_keeps_the_unwrapped_record() {
        let message = "a long message that wraps for display ".repeat(8);
        let mut logs = LogsPanel::default();
        logs.on_log(record(&message));
        logs.ensure_wrapped(40);
        assert!(logs.wrapped[0].as_ref().expect("wrapped record").len() > 1);
        assert_eq!(logs.plain_text(), plain_log_line(&record(&message)));
        assert!(!logs.plain_text().contains('\n'));
    }

    #[test]
    fn truncation_has_an_explicit_ellipsis() {
        let mut logs = LogsPanel::default();
        logs.on_log(record(&"x".repeat(MAX_LOG_MESSAGE_CHARS + 1)));
        let stored = &logs.logs[0];
        assert_eq!(stored.message.chars().count(), MAX_LOG_MESSAGE_CHARS);
        assert!(stored.message.ends_with('…'));
        assert_eq!(stored.message.chars().filter(|c| *c == 'x').count(), 499);
    }
}
