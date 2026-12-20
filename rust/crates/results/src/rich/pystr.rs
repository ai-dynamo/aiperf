// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python `str` semantics over Rust strings: Rich indexes text by code point
//! and uses `str.isspace`, `str.splitlines`, and `str.split()`.

use aiperf_core::cpython_compat::repr::is_python_whitespace;

/// Number of code points (Python `len`).
pub(crate) fn char_len(text: &str) -> usize {
    text.chars().count()
}

/// Byte offset of code-point index `index`, clamped to the end.
pub(crate) fn byte_offset(text: &str, index: usize) -> usize {
    text.char_indices()
        .nth(index)
        .map_or(text.len(), |(offset, _)| offset)
}

/// `text[start:end]` by code point, with Python's clamping of out-of-range
/// bounds (both non-negative here).
pub(crate) fn char_slice(text: &str, start: usize, end: usize) -> &str {
    if start >= end {
        return "";
    }
    let begin = byte_offset(text, start);
    let finish = byte_offset(text, end);
    &text[begin..finish.max(begin)]
}

/// Code-point to byte offset table with a trailing entry for the end.
pub(crate) fn char_offsets(text: &str) -> Vec<usize> {
    let mut offsets: Vec<usize> = text.char_indices().map(|(offset, _)| offset).collect();
    offsets.push(text.len());
    offsets
}

/// `text.translate(...)` that deletes Rich's `STRIP_CONTROL_CODES`
/// (bell, backspace, vertical tab, form feed, carriage return).
pub(crate) fn strip_control_codes(text: &str) -> String {
    if !text.contains(['\x07', '\x08', '\x0b', '\x0c', '\r']) {
        return text.to_string();
    }
    text.chars()
        .filter(|c| !matches!(c, '\x07' | '\x08' | '\x0b' | '\x0c' | '\r'))
        .collect()
}

/// Python `str.rstrip()`.
pub(crate) fn rstrip(text: &str) -> &str {
    text.trim_end_matches(is_python_whitespace)
}

/// Python `str.split()` (whitespace runs, no empty pieces).
pub(crate) fn split_whitespace(text: &str) -> impl Iterator<Item = &str> {
    text.split(is_python_whitespace)
        .filter(|piece| !piece.is_empty())
}

/// Python `str.splitlines()` (without keepends).
pub(crate) fn splitlines(text: &str) -> Vec<&str> {
    let mut lines = Vec::new();
    let mut start = 0usize;
    let mut chars = text.char_indices().peekable();
    while let Some((offset, c)) = chars.next() {
        let is_break = matches!(
            c,
            '\n' | '\r'
                | '\x0b'
                | '\x0c'
                | '\x1c'
                | '\x1d'
                | '\x1e'
                | '\u{85}'
                | '\u{2028}'
                | '\u{2029}'
        );
        if is_break {
            lines.push(&text[start..offset]);
            let mut next = offset + c.len_utf8();
            if c == '\r' && matches!(chars.peek(), Some((_, '\n'))) {
                chars.next();
                next += 1;
            }
            start = next;
        }
    }
    if start < text.len() {
        lines.push(&text[start..]);
    }
    lines
}

/// Python floor division for a positive divisor.
pub(crate) fn floor_div(value: i64, divisor: i64) -> i64 {
    value.div_euclid(divisor)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_string_helpers() {
        assert_eq!(char_slice("héllo", 1, 3), "él");
        assert_eq!(char_slice("abc", 2, 9), "c");
        assert_eq!(strip_control_codes("a\rb\x07c"), "abc");
        assert_eq!(splitlines("a\nb\r\nc\n"), ["a", "b", "c"]);
        assert_eq!(splitlines(""), Vec::<&str>::new());
        assert_eq!(split_whitespace(" a  b ").collect::<Vec<_>>(), ["a", "b"]);
        assert_eq!(floor_div(-3, 2), -2);
    }
}
