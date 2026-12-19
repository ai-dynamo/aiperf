// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//! CPython 3.12 `textwrap.fill(text, width, subsequent_indent=...)` with the
//! default `TextWrapper` options: `expand_tabs` (tabsize 8),
//! `replace_whitespace`, `drop_whitespace`, `break_long_words`,
//! `break_on_hyphens` (the real `wordsep_re`), no `fix_sentence_endings`,
//! no `max_lines`, and an empty `initial_indent`.
//!
//! Widths and lengths are Python `len()` — code points, not terminal cells —
//! exactly as the oracle measures them. `wordsep_re` needs look-around the
//! `regex` crate lacks, so it is matched by hand: every position starts a
//! whitespace run, an em-dash (`--` between word characters), or a
//! (possibly hyphen-split) word, so `re.split` yields only matches. Python's
//! Unicode `\w` is `str.isalnum() or "_"` and `\d` is `str.isdecimal()`;
//! they are matched with the letter, number, and decimal-number general categories.
//!
//! Verified against `textwrap_cases.json`.

use std::sync::LazyLock;

use regex::Regex;

use crate::literal_regex::literal_regex;

/// `textwrap._whitespace`: the only characters `wordsep_re` splits on and
/// `replace_whitespace` maps to a space.
fn is_wrap_whitespace(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\u{0b}' | '\u{0c}' | '\r' | ' ')
}

/// Python `str.isspace` (used by `chunk.strip() == ''`): Unicode
/// `White_Space` plus the ASCII information separators U+001C..U+001F.
fn is_python_space(c: char) -> bool {
    matches!(c, '\u{1c}'..='\u{1f}') || c.is_whitespace()
}

static WORD_CHAR: LazyLock<Regex> = LazyLock::new(|| literal_regex(r"\A[\p{L}\p{N}_]\z"));
static DECIMAL_CHAR: LazyLock<Regex> = LazyLock::new(|| literal_regex(r"\A\p{Decimal_Number}\z"));

fn char_matches(pattern: &Regex, c: char) -> bool {
    let mut buffer = [0u8; 4];
    pattern.is_match(c.encode_utf8(&mut buffer))
}

/// Python regex `\w`.
fn is_word(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_';
    }
    char_matches(&WORD_CHAR, c)
}

/// Python regex `\d`.
fn is_decimal(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    char_matches(&DECIMAL_CHAR, c)
}

/// `letter = r'[^\d\W]'`.
fn is_letter(c: char) -> bool {
    is_word(c) && !is_decimal(c)
}

/// `word_punct = r'[\w!"\'&.,?]'`.
fn is_word_punct(c: char) -> bool {
    is_word(c) || matches!(c, '!' | '"' | '\'' | '&' | '.' | ',' | '?')
}

/// `str.expandtabs(8)` followed by the whitespace-to-space translation.
fn munge_whitespace(text: &str) -> Vec<char> {
    const TABSIZE: usize = 8;
    let mut out = Vec::with_capacity(text.len());
    let mut column = 0usize;
    for c in text.chars() {
        match c {
            '\t' => {
                let spaces = TABSIZE - column % TABSIZE;
                out.extend(std::iter::repeat_n(' ', spaces));
                column += spaces;
            }
            '\n' | '\r' => {
                out.push(' ');
                column = 0;
            }
            _ => {
                out.push(if is_wrap_whitespace(c) { ' ' } else { c });
                column += 1;
            }
        }
    }
    out
}

/// Length of the hyphen run starting at `at`.
fn hyphen_run(text: &[char], at: usize) -> usize {
    text[at.min(text.len())..]
        .iter()
        .take_while(|&&c| c == '-')
        .count()
}

/// `(?=-{2,}\w)` at `at`.
fn em_dash_ahead(text: &[char], at: usize) -> bool {
    let run = hyphen_run(text, at);
    run >= 2 && text.get(at + run).is_some_and(|&c| is_word(c))
}

/// `-(?:(?<=lt{2}-)|(?<=lt-lt-))(?=lt-?lt)` with the `-` at `at`.
fn hyphen_break_at(text: &[char], at: usize) -> bool {
    let letter = |index: usize| text.get(index).is_some_and(|&c| is_letter(c));
    if text.get(at) != Some(&'-') {
        return false;
    }
    let behind = (at >= 2 && letter(at - 2) && letter(at - 1))
        || (at >= 3 && letter(at - 3) && text[at - 2] == '-' && letter(at - 1));
    let ahead =
        letter(at + 1) && (letter(at + 2) || (text.get(at + 2) == Some(&'-') && letter(at + 3)));
    behind && ahead
}

/// End of the `wordsep_re` match starting at `start` (always non-empty).
fn match_end(text: &[char], start: usize) -> usize {
    let len = text.len();
    // Any whitespace.
    if is_wrap_whitespace(text[start]) {
        return start
            + text[start..]
                .iter()
                .take_while(|&&c| is_wrap_whitespace(c))
                .count();
    }
    // Em-dash between words: `(?<=wp)-{2,}(?=\w)`.
    if text[start] == '-' && start > 0 && is_word_punct(text[start - 1]) {
        let run = hyphen_run(text, start);
        if run >= 2 && text.get(start + run).is_some_and(|&c| is_word(c)) {
            return start + run;
        }
    }
    // Word, possibly hyphenated: lazy `nws+?` then the first alternative
    // that holds at each extension.
    let mut end = start + 1;
    loop {
        if hyphen_break_at(text, end) {
            return end + 1;
        }
        if end == len || is_wrap_whitespace(text[end]) {
            return end;
        }
        if is_word_punct(text[end - 1]) && em_dash_ahead(text, end) {
            return end;
        }
        end += 1;
    }
}

/// `TextWrapper._split` with `break_on_hyphens=True`.
fn split(text: &[char]) -> Vec<&[char]> {
    let mut chunks = Vec::new();
    let mut start = 0;
    while start < text.len() {
        let end = match_end(text, start);
        chunks.push(&text[start..end]);
        start = end;
    }
    chunks
}

fn is_blank(chunk: &[char]) -> bool {
    chunk.iter().all(|&c| is_python_space(c))
}

/// `TextWrapper._handle_long_word` with `break_long_words=True`.
fn handle_long_word<'a>(
    reversed_chunks: &mut [&'a [char]],
    cur_line: &mut Vec<&'a [char]>,
    cur_len: usize,
    width: isize,
) {
    let space_left = if width < 1 {
        1
    } else {
        // `width >= 1` here, and `cur_len <= width` by construction.
        (width as usize).saturating_sub(cur_len)
    };
    let Some(last) = reversed_chunks.last_mut() else {
        return;
    };
    let chunk = *last;
    let mut end = space_left;
    if chunk.len() > space_left {
        let hyphen = chunk[..space_left].iter().rposition(|&c| c == '-');
        if let Some(hyphen) = hyphen
            && hyphen > 0
            && chunk[..hyphen].iter().any(|&c| c != '-')
        {
            end = hyphen + 1;
        }
    }
    let end = end.min(chunk.len());
    cur_line.push(&chunk[..end]);
    *last = &chunk[end..];
}

/// `textwrap.wrap(text, width, subsequent_indent=...)`.
///
/// Python raises `ValueError` for `width <= 0`; this returns no lines.
pub(crate) fn wrap(text: &str, width: usize, subsequent_indent: &str) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    if width == 0 {
        return lines;
    }
    let munged = munge_whitespace(text);
    let mut chunks = split(&munged);
    chunks.reverse();
    let indent_len = subsequent_indent.chars().count();

    while !chunks.is_empty() {
        let mut cur_line: Vec<&[char]> = Vec::new();
        let mut cur_len = 0usize;
        let indent = if lines.is_empty() {
            ""
        } else {
            subsequent_indent
        };
        let line_width = if lines.is_empty() {
            width as isize
        } else {
            width as isize - indent_len as isize
        };

        if !lines.is_empty() && chunks.last().is_some_and(|c| is_blank(c)) {
            chunks.pop();
        }

        while let Some(chunk) = chunks.last() {
            if (cur_len + chunk.len()) as isize <= line_width {
                cur_len += chunk.len();
                cur_line.push(chunk);
                chunks.pop();
            } else {
                break;
            }
        }

        if chunks
            .last()
            .is_some_and(|chunk| chunk.len() as isize > line_width)
        {
            handle_long_word(&mut chunks, &mut cur_line, cur_len, line_width);
        }

        if cur_line.last().is_some_and(|c| is_blank(c)) {
            cur_line.pop();
        }

        if !cur_line.is_empty() {
            let mut line = String::from(indent);
            line.extend(cur_line.iter().flat_map(|chunk| chunk.iter()));
            lines.push(line);
        }
    }
    lines
}

/// `textwrap.fill(text, width, subsequent_indent=...)`.
pub(crate) fn fill(text: &str, width: usize, subsequent_indent: &str) -> String {
    wrap(text, width, subsequent_indent).join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(serde::Deserialize)]
    struct Case {
        text: String,
        width: usize,
        subsequent_indent: String,
        expected: String,
    }

    #[test]
    fn textwrap_cases() {
        let cases: Vec<Case> =
            serde_json::from_str(include_str!("textwrap_cases.json")).expect("cases json");
        assert!(cases.len() >= 60, "only {} cases", cases.len());
        let mut failures = Vec::new();
        for case in &cases {
            let actual = fill(&case.text, case.width, &case.subsequent_indent);
            if actual != case.expected {
                failures.push(format!(
                    "width {} indent {:?} text {:?}\n  expected {:?}\n  actual   {:?}",
                    case.width,
                    case.subsequent_indent.len(),
                    case.text,
                    case.expected,
                    actual
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "{} of {} cases differ:\n{}",
            failures.len(),
            cases.len(),
            failures.join("\n")
        );
    }

    #[test]
    fn splits_like_the_docstring_example() {
        let text: Vec<char> = "Look, goof-ball -- use the -b option!".chars().collect();
        let chunks: Vec<String> = split(&text)
            .into_iter()
            .map(|chunk| chunk.iter().collect())
            .collect();
        assert_eq!(
            chunks,
            [
                "Look,", " ", "goof-", "ball", " ", "--", " ", "use", " ", "the", " ", "-b", " ",
                "option!"
            ]
        );
    }
}
