// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Rich's `ReprHighlighter` as used by the oracle log viewer.
//!
//! The patterns and their application order are owned by
//! `aiperf_results::rich::highlighter::ReprHighlighter`; this module maps each
//! `repr.<group>` match onto dashboard cell styles. Overlapping spans combine
//! with later fields winning.

use aiperf_results::rich::highlighter::ReprHighlighter;

use crate::tui::style::{Ansi, TextStyle};
use crate::tui::text::Span;

/// The `repr.<group>` style, or `None` for groups without a style (`attrib_equal` is not captured).
fn group_style(name: &str) -> Option<TextStyle> {
    let not = |mut s: TextStyle, italic: bool, bold: bool| {
        if !italic {
            s.italic = Some(false);
        }
        if !bold {
            s.bold = Some(false);
        }
        s
    };
    Some(match name {
        "tag_start" | "tag_end" | "brace" => TextStyle::NONE.bold(),
        "tag_name" => TextStyle::fg(Ansi::BrightMagenta.rgb()).bold(),
        // `color="default"` restores the widget foreground.
        "tag_contents" => TextStyle::NONE,
        "attrib_name" => not(TextStyle::fg(Ansi::Yellow.rgb()), false, true),
        "attrib_value" => not(TextStyle::fg(Ansi::Magenta.rgb()), false, true),
        "number" | "number_complex" => not(TextStyle::fg(Ansi::Cyan.rgb()).bold(), false, true),
        "bool_true" => TextStyle::fg(Ansi::BrightGreen.rgb()).italic(),
        "bool_false" => TextStyle::fg(Ansi::BrightRed.rgb()).italic(),
        "none" => TextStyle::fg(Ansi::Magenta.rgb()).italic(),
        "url" => {
            let mut s = not(TextStyle::fg(Ansi::BrightBlue.rgb()), false, false);
            s.underline = Some(true);
            s
        }
        "uuid" => {
            let mut s = TextStyle::fg(Ansi::BrightYellow.rgb());
            s.bold = Some(false);
            s
        }
        "call" => TextStyle::fg(Ansi::Magenta.rgb()).bold(),
        "path" => TextStyle::fg(Ansi::Magenta.rgb()),
        "filename" => TextStyle::fg(Ansi::BrightMagenta.rgb()),
        "str" => not(TextStyle::fg(Ansi::Green.rgb()), false, false),
        "ipv4" | "ipv6" | "eui48" | "eui64" => TextStyle::fg(Ansi::BrightGreen.rgb()).bold(),
        "ellipsis" => TextStyle::fg(Ansi::Yellow.rgb()),
        _ => return None,
    })
}

/// Highlight `text`, returning spans whose styles patch `base`.
#[must_use]
pub fn highlight(text: &str, base: TextStyle) -> Vec<Span> {
    if text.is_empty() {
        return Vec::new();
    }
    // Per-byte style, starting from the base; spans patch in Rich application order.
    let mut styles: Vec<TextStyle> = vec![base; text.len()];
    for range in ReprHighlighter.group_ranges(text) {
        if let Some(style) = group_style(range.name) {
            for s in &mut styles[range.bytes] {
                *s = s.patch(style);
            }
        }
    }
    let mut spans: Vec<Span> = Vec::new();
    for (idx, ch) in text.char_indices() {
        let style = styles[idx];
        match spans.last_mut() {
            Some(last) if last.style == style => last.text.push(ch),
            _ => spans.push(Span::new(ch.to_string(), style)),
        }
    }
    spans
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::style::LOG_TEXT;

    fn styled(spans: &[Span], text: &str) -> TextStyle {
        spans
            .iter()
            .find(|s| s.text == text)
            .unwrap_or_else(|| panic!("no span {text:?} in {spans:?}"))
            .style
    }

    #[test]
    fn matches_oracle_captured_log_styles() {
        let base = TextStyle::fg(LOG_TEXT);
        let spans = highlight(
            "worker_3 credit drop received id=4f1c9e2a phase=profiling",
            base,
        );
        assert_eq!(styled(&spans, "id").fg, Some(Ansi::Yellow.rgb()));
        assert_eq!(styled(&spans, "4f1c9e2a").fg, Some(Ansi::Magenta.rgb()));
        let spans = highlight("ClientPayloadError('x', None)", base);
        let call = styled(&spans, "ClientPayloadError");
        assert_eq!(
            (call.fg, call.bold),
            (Some(Ansi::Magenta.rgb()), Some(true))
        );
        assert_eq!(styled(&spans, "None").italic, Some(true));
        assert_eq!(styled(&spans, "'x'").fg, Some(Ansi::Green.rgb()));
        let spans = highlight("url http://localhost:8000/v1/chat", base);
        assert_eq!(
            styled(&spans, "http://localhost:8000/v1/chat").underline,
            Some(true)
        );
    }
}
