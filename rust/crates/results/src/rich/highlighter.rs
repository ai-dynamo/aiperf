// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Regex highlighters, ported from rich. This module is the single
//! owner of Rich's `ReprHighlighter` patterns; other crates (the TUI log
//! viewer) consume [`ReprHighlighter::group_ranges`] instead of copying them.

use std::ops::Range;
use std::sync::OnceLock;

use fancy_regex::Regex;

use crate::rich::text::Text;

/// Applies highlighting spans to text in place (`rich.highlighter.Highlighter`).
pub trait Highlighter: Send + Sync {
    /// Add highlight spans to `text`.
    fn highlight(&self, text: &mut Text);

    /// Highlight a plain string (`Highlighter.__call__(str)`): a fresh
    /// unstyled [`Text`] with highlight spans.
    fn highlight_str(&self, plain: &str) -> Text {
        let mut text = Text::new(plain);
        self.highlight(&mut text);
        text
    }
}

/// A highlighter that does nothing (`NullHighlighter`).
#[derive(Debug, Clone, Copy, Default)]
pub struct NullHighlighter;

impl Highlighter for NullHighlighter {
    fn highlight(&self, _text: &mut Text) {}
}

/// Rich's `ReprHighlighter.highlights`, in application order. Rust's regex
/// syntax needs the brace class's `[` and `]` escaped; everything else is
/// Rich's pattern verbatim.
const REPR_PATTERNS: [&str; 4] = [
    r"(?P<tag_start><)(?P<tag_name>[-\w.:|]*)(?P<tag_contents>[\w\W]*)(?P<tag_end>>)",
    r#"(?P<attrib_name>[\w_]{1,50})=(?P<attrib_value>"?[\w_]+"?)?"#,
    r"(?P<brace>[\]\[{}()])",
    concat!(
        r"(?P<ipv4>[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3})",
        r"|(?P<ipv6>([A-Fa-f0-9]{1,4}::?){1,7}[A-Fa-f0-9]{1,4})",
        r"|(?P<eui64>(?:[0-9A-Fa-f]{1,2}-){7}[0-9A-Fa-f]{1,2}|(?:[0-9A-Fa-f]{1,2}:){7}[0-9A-Fa-f]{1,2}|(?:[0-9A-Fa-f]{4}\.){3}[0-9A-Fa-f]{4})",
        r"|(?P<eui48>(?:[0-9A-Fa-f]{1,2}-){5}[0-9A-Fa-f]{1,2}|(?:[0-9A-Fa-f]{1,2}:){5}[0-9A-Fa-f]{1,2}|(?:[0-9A-Fa-f]{4}\.){2}[0-9A-Fa-f]{4})",
        r"|(?P<uuid>[a-fA-F0-9]{8}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{4}-[a-fA-F0-9]{12})",
        r"|(?P<call>[\w.]*?)\(",
        r"|\b(?P<bool_true>True)\b|\b(?P<bool_false>False)\b|\b(?P<none>None)\b",
        r"|(?P<ellipsis>\.\.\.)",
        r"|(?P<number_complex>(?<!\w)(?:\-?[0-9]+\.?[0-9]*(?:e[-+]?\d+?)?)(?:[-+](?:[0-9]+\.?[0-9]*(?:e[-+]?\d+)?))?j)",
        r"|(?P<number>(?<!\w)\-?[0-9]+\.?[0-9]*(e[-+]?\d+?)?\b|0x[0-9a-fA-F]*)",
        r"|(?P<path>\B(/[-\w._+]+)*\/)(?P<filename>[-\w._+]*)?",
        r#"|(?<![\\\w])(?P<str>b?'''.*?(?<!\\)'''|b?'.*?(?<!\\)'|b?""".*?(?<!\\)"""|b?".*?(?<!\\)")"#,
        r"|(?P<url>(file|https|http|ws|wss)://[-0-9a-zA-Z$_+!`(),.?/;:&=%#~@]*)",
    ),
];

#[expect(
    clippy::panic,
    reason = "invariant: REPR_PATTERNS are compile-time constants compiled by the unit \
              tests below, so a compile failure is a programming error"
)]
fn repr_regexes() -> &'static [Regex] {
    static REGEXES: OnceLock<Vec<Regex>> = OnceLock::new();
    REGEXES.get_or_init(|| {
        REPR_PATTERNS
            .iter()
            .map(|pattern| {
                Regex::new(pattern)
                    .unwrap_or_else(|error| panic!("invalid repr pattern {pattern}: {error}"))
            })
            .collect()
    })
}

/// One named-group match of a highlighter pattern.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GroupRange {
    /// Byte range in the highlighted string.
    pub bytes: Range<usize>,
    /// Group name without the style prefix (e.g. `number`).
    pub name: &'static str,
}

/// Highlights the text typically produced by `__repr__`
/// (`rich.highlighter.ReprHighlighter`), styling groups as `repr.<group>`.
#[derive(Debug, Clone, Copy, Default)]
pub struct ReprHighlighter;

impl ReprHighlighter {
    /// The theme-style prefix of every group (`base_style`).
    pub const BASE_STYLE: &'static str = "repr.";

    /// Every non-empty named-group match in Rich's application order:
    /// pattern by pattern, match by match, group by group.
    #[must_use]
    pub fn group_ranges(&self, plain: &str) -> Vec<GroupRange> {
        let mut out = Vec::new();
        for (pattern, regex) in REPR_PATTERNS.iter().zip(repr_regexes()) {
            let names: Vec<(usize, &'static str)> = group_names(pattern);
            for captures in regex.captures_iter(plain) {
                let Ok(captures) = captures else {
                    break;
                };
                for (index, name) in &names {
                    if let Some(group) = captures.get(*index)
                        && group.end() > group.start()
                    {
                        out.push(GroupRange {
                            bytes: group.start()..group.end(),
                            name,
                        });
                    }
                }
            }
        }
        out
    }
}

/// `(capture index, name)` of every named group in `pattern`, borrowed from
/// the static pattern so names outlive the compiled regex.
fn group_names(pattern: &'static str) -> Vec<(usize, &'static str)> {
    let mut out = Vec::new();
    let bytes = pattern.as_bytes();
    let mut index = 0usize;
    let mut group = 0usize;
    while index < bytes.len() {
        match bytes[index] {
            b'\\' => index += 2,
            b'[' => {
                // Skip a character class (escapes handled; no nesting used).
                index += 1;
                if bytes.get(index) == Some(&b']') {
                    index += 1;
                }
                while index < bytes.len() && bytes[index] != b']' {
                    if bytes[index] == b'\\' {
                        index += 1;
                    }
                    index += 1;
                }
                index += 1;
            }
            b'(' => {
                let rest = &pattern[index + 1..];
                if let Some(named) = rest.strip_prefix("?P<") {
                    group += 1;
                    let end = named.find('>').unwrap_or(0);
                    out.push((group, &named[..end]));
                } else if !rest.starts_with('?') {
                    group += 1;
                }
                index += 1;
            }
            _ => index += 1,
        }
    }
    out
}

impl Highlighter for ReprHighlighter {
    fn highlight(&self, text: &mut Text) {
        for regex in repr_regexes() {
            text.highlight_regex(regex, Self::BASE_STYLE);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn group_names_match_regex_capture_indices() {
        for (pattern, regex) in REPR_PATTERNS.iter().zip(repr_regexes()) {
            let expected: Vec<(usize, &str)> = regex
                .capture_names()
                .enumerate()
                .filter_map(|(index, name)| name.map(|name| (index, name)))
                .collect();
            assert_eq!(group_names(pattern), expected, "{pattern}");
        }
    }

    #[test]
    fn highlights_like_rich() {
        // Oracle: ReprHighlighter()(s).spans
        let text =
            ReprHighlighter.highlight_str("call foo(1, 'x') took 30.0s at http://h:1/a None");
        let spans: Vec<(usize, usize, String)> = text
            .spans()
            .iter()
            .map(|span| (span.start, span.end, span.style.to_string()))
            .collect();
        assert_eq!(
            spans,
            [
                (8, 9, "repr.brace".to_string()),
                (15, 16, "repr.brace".to_string()),
                (5, 8, "repr.call".to_string()),
                (9, 10, "repr.number".to_string()),
                (12, 15, "repr.str".to_string()),
                (22, 25, "repr.number".to_string()),
                (31, 43, "repr.url".to_string()),
                (44, 48, "repr.none".to_string()),
            ]
        );
    }
}
