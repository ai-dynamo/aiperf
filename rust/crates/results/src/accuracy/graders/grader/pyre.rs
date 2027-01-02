// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python `re` patterns executed with CPython 3.13 semantics.
//!
//! The pinned oracle's extraction and LaTeX normalization are regex pipelines
//! written for CPython's backtracking engine: lookarounds, lazy quantifiers,
//! alternation order, `$` before a final newline, and Unicode-15 `\d`, `\s`,
//! and `\w` classes. Patterns are kept in their Python spelling (so they can be
//! compared byte-for-byte with the oracle's compiled patterns) and translated
//! here into an equivalent `fancy_regex` program:
//!
//! - `\d` is the oracle's exact decimal table (Unicode 15.1), `\s` is
//!   `str.isspace` (Unicode `White_Space` plus the four ASCII information
//!   separators), and `\w`/`\W` are restricted to Unicode 15.1 letters/numbers.
//! - `$` outside a class is CPython's end-or-before-final-newline assertion.
//! - Escaped punctuation and non-ASCII escapes become hex literals, and a `{`
//!   that does not start a CPython repeat is a literal brace.
//! - Inside `(?i:...)`, a literal `i`/`I` also matches `İ` and `ı`, which
//!   CPython's case-insensitive matcher equates with `i`.
//!
//! Matching is bounded by the backtracking limit; exceeding it is reported as
//! an error, and callers abstain rather than guess.

use std::fmt::Write as _;

use fancy_regex::{Regex, RegexBuilder};

use super::pystr;

/// Backtracking budget per match trial. Exceeding it is an abstention.
const BACKTRACK_LIMIT: usize = 1_000_000;

/// A compiled Python pattern.
pub(super) struct PyRegex {
    regex: Regex,
    names: Vec<Option<String>>,
}

/// One match: span plus every participating named group, in definition order.
pub(super) struct PyMatch<'r, 't> {
    pub(super) start: usize,
    pub(super) end: usize,
    pub(super) groups: Vec<(&'r str, &'t str)>,
    captures: fancy_regex::Captures<'t>,
}

impl<'t> PyMatch<'_, 't> {
    /// The text of a named group, when it participated.
    pub(super) fn group(&self, name: &str) -> Option<&'t str> {
        self.groups
            .iter()
            .find(|(group, _)| *group == name)
            .map(|(_, text)| *text)
    }

    /// The text of a numbered group, when it participated.
    pub(super) fn index(&self, index: usize) -> Option<&'t str> {
        self.captures.get(index).map(|group| group.as_str())
    }
}

/// The matching budget was exhausted; the outcome is unknown.
#[derive(Debug)]
pub(super) struct Exhausted;

impl PyRegex {
    /// Compile a Python pattern that is program text. `dotall` mirrors
    /// `re.DOTALL`.
    ///
    /// Every caller passes a literal or a format of grader constants, each
    /// compiled by the grader unit tests, so a translation failure is a
    /// programming error.
    #[expect(
        clippy::expect_used,
        reason = "invariant: callers pass only program-text Python patterns, each \
                  compiled by the grader unit tests, so translation cannot fail at runtime"
    )]
    pub(super) fn new(pattern: &str, dotall: bool) -> Self {
        Self::try_new(pattern, dotall).expect("program-text Python pattern translates")
    }

    /// Compile a Python pattern, reporting an unsupported or malformed one.
    pub(super) fn try_new(pattern: &str, dotall: bool) -> Result<Self, String> {
        let translated = translate(pattern, dotall)?;
        let regex = RegexBuilder::new(&translated)
            .backtrack_limit(BACKTRACK_LIMIT)
            .build()
            .map_err(|error| format!("python pattern {pattern:?}: {error}"))?;
        let names = regex
            .capture_names()
            .map(|name| name.map(str::to_string))
            .collect();
        Ok(Self { regex, names })
    }

    /// `re.finditer`: every non-overlapping match, left to right.
    pub(super) fn finditer<'r, 't>(
        &'r self,
        text: &'t str,
    ) -> Result<Vec<PyMatch<'r, 't>>, Exhausted> {
        let mut matches = Vec::new();
        for captures in self.regex.captures_iter(text) {
            let captures = captures.map_err(|_| Exhausted)?;
            let whole = captures.get(0).ok_or(Exhausted)?;
            let mut groups = Vec::new();
            for (index, name) in self.names.iter().enumerate() {
                if let (Some(name), Some(group)) = (name, captures.get(index)) {
                    groups.push((name.as_str(), group.as_str()));
                }
            }
            matches.push(PyMatch {
                start: whole.start(),
                end: whole.end(),
                groups,
                captures,
            });
        }
        Ok(matches)
    }

    /// `re.search(...) is not None`.
    pub(super) fn is_match(&self, text: &str) -> Result<bool, Exhausted> {
        self.regex.is_match(text).map_err(|_| Exhausted)
    }

    /// `re.sub` with a replacement function.
    pub(super) fn sub(
        &self,
        text: &str,
        replacement: impl Fn(&PyMatch<'_, '_>) -> String,
    ) -> Result<String, Exhausted> {
        let mut output = String::with_capacity(text.len());
        let mut cursor = 0;
        for matched in self.finditer(text)? {
            output.push_str(&text[cursor..matched.start]);
            output.push_str(&replacement(&matched));
            cursor = matched.end;
        }
        output.push_str(&text[cursor..]);
        Ok(output)
    }

    /// `re.split` for a pattern without capturing groups.
    pub(super) fn split<'t>(&self, text: &'t str) -> Result<Vec<&'t str>, Exhausted> {
        let mut parts = Vec::new();
        let mut cursor = 0;
        for matched in self.finditer(text)? {
            parts.push(&text[cursor..matched.start]);
            cursor = matched.end;
        }
        parts.push(&text[cursor..]);
        Ok(parts)
    }
}

/// CPython `\d` members as a flat character-class body (no brackets).
fn digit_ranges() -> String {
    let mut ranges = String::new();
    for zero in pystr::decimal_zeroes() {
        let _ = write!(ranges, "\\x{{{:X}}}-\\x{{{:X}}}", zero, zero + 9);
    }
    ranges
}

const SPACE_BODY: &str = r"\s\x{1C}-\x{1F}";
const WORD: &str = r"[\p{L}\p{N}_&&\p{Age=V15_1}]";
const NOT_WORD: &str = r"[^\p{L}\p{N}_&&\p{Age=V15_1}]";

/// Translate one Python pattern into `fancy_regex` syntax. Fails on a
/// trailing backslash, an unterminated class, or an unsupported escape.
pub(super) fn translate(pattern: &str, dotall: bool) -> Result<String, String> {
    let digits = digit_ranges();
    let characters: Vec<char> = pattern.chars().collect();
    let mut output = String::with_capacity(pattern.len() * 2);
    if dotall {
        output.push_str("(?s)");
    }
    // Stack of open groups: whether each is a case-insensitive `(?i:` group.
    let mut groups: Vec<bool> = Vec::new();
    let mut index = 0;
    while index < characters.len() {
        let c = characters[index];
        match c {
            '\\' => {
                let next = *characters
                    .get(index + 1)
                    .ok_or_else(|| format!("trailing backslash in {pattern:?}"))?;
                output.push_str(&translate_escape(next, false, &digits, pattern)?);
                index += 2;
            }
            '[' => {
                index = translate_class(&characters, index, &digits, pattern, &mut output)?;
            }
            '(' => {
                let rest: String = characters[index..characters.len().min(index + 4)]
                    .iter()
                    .collect();
                groups.push(rest.starts_with("(?i:"));
                output.push('(');
                index += 1;
            }
            ')' => {
                groups.pop();
                output.push(')');
                index += 1;
            }
            '$' => {
                output.push_str(r"(?=\n?\z)");
                index += 1;
            }
            '{' => {
                if let Some((end, quantifier)) = repeat(&characters, index) {
                    output.push_str(&quantifier);
                    index = end;
                } else {
                    output.push_str(r"\{");
                    index += 1;
                }
            }
            '}' => {
                output.push_str(r"\}");
                index += 1;
            }
            'i' | 'I'
                if groups.iter().any(|&insensitive| insensitive)
                    && !after_group_open(&characters, index) =>
            {
                output.push_str("[iIİı]");
                index += 1;
            }
            _ => {
                output.push(c);
                index += 1;
            }
        }
    }
    Ok(output)
}

/// Whether `index` is the flag letter of a `(?i:` opener rather than a literal.
fn after_group_open(characters: &[char], index: usize) -> bool {
    index >= 2 && characters[index - 1] == '?' && characters[index - 2] == '('
}

/// A CPython repeat `{m}`, `{m,}`, `{,n}`, or `{m,n}` starting at `index`.
fn repeat(characters: &[char], index: usize) -> Option<(usize, String)> {
    let close = characters[index..].iter().position(|&c| c == '}')? + index;
    let body: String = characters[index + 1..close].iter().collect();
    let (low, high) = match body.split_once(',') {
        Some((low, high)) => (low, Some(high)),
        None => (body.as_str(), None),
    };
    let digits = |text: &str| text.chars().all(|c| c.is_ascii_digit());
    if !digits(low)
        || !high.is_none_or(digits)
        || (low.is_empty() && high.is_none_or(str::is_empty))
    {
        return None;
    }
    let low = if low.is_empty() { "0" } else { low };
    let quantifier = match high {
        None => format!("{{{low}}}"),
        Some(high) => format!("{{{low},{high}}}"),
    };
    Some((close + 1, quantifier))
}

fn translate_escape(
    next: char,
    in_class: bool,
    digits: &str,
    pattern: &str,
) -> Result<String, String> {
    Ok(match next {
        'd' if in_class => digits.to_string(),
        'd' => format!("[{digits}]"),
        's' if in_class => SPACE_BODY.to_string(),
        's' => format!("[{SPACE_BODY}]"),
        'S' if !in_class => format!("[^{SPACE_BODY}]"),
        'w' if !in_class => WORD.to_string(),
        'W' if !in_class => NOT_WORD.to_string(),
        'n' => r"\n".to_string(),
        't' => r"\t".to_string(),
        'r' => r"\r".to_string(),
        c if c.is_ascii_alphanumeric() => {
            return Err(format!("unsupported python escape \\{c} in {pattern:?}"));
        }
        c => format!("\\x{{{:X}}}", u32::from(c)),
    })
}

/// Translate a character class starting at `start` (`[`); returns the index
/// after the closing `]`.
fn translate_class(
    characters: &[char],
    start: usize,
    digits: &str,
    pattern: &str,
    output: &mut String,
) -> Result<usize, String> {
    let mut index = start + 1;
    output.push('[');
    if characters.get(index) == Some(&'^') {
        output.push('^');
        index += 1;
    }
    // CPython: a leading `]` is a literal member.
    if characters.get(index) == Some(&']') {
        output.push_str(r"\x{5D}");
        index += 1;
    }
    loop {
        let c = *characters
            .get(index)
            .ok_or_else(|| format!("unterminated class in {pattern:?}"))?;
        match c {
            ']' => {
                output.push(']');
                return Ok(index + 1);
            }
            '\\' => {
                let next = *characters
                    .get(index + 1)
                    .ok_or_else(|| format!("trailing backslash in {pattern:?}"))?;
                output.push_str(&translate_escape(next, true, digits, pattern)?);
                index += 2;
            }
            // Rust class set operators and nesting have no CPython meaning.
            '[' | '&' | '~' => {
                let _ = write!(output, "\\x{{{:X}}}", u32::from(c));
                index += 1;
            }
            '-' if characters.get(index + 1) == Some(&'-') => {
                output.push_str(r"\x{2D}");
                index += 1;
            }
            _ => {
                output.push(c);
                index += 1;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_python_patterns_are_errors_not_panics() {
        for (pattern, needle) in [
            ("abc\\", "trailing backslash"),
            (r"[abc", "unterminated class"),
            ("[a\\", "trailing backslash"),
            ("\\q", "unsupported python escape"),
        ] {
            let Err(error) = PyRegex::try_new(pattern, false) else {
                panic!("{pattern:?} must not compile");
            };
            assert!(error.contains(needle), "{pattern:?}: {error}");
        }
        assert!(PyRegex::try_new(r"\d+", false).is_ok());
    }

    fn all(pattern: &str, text: &str) -> Vec<String> {
        PyRegex::new(pattern, false)
            .finditer(text)
            .unwrap()
            .into_iter()
            .map(|matched| text[matched.start..matched.end].to_string())
            .collect()
    }

    #[test]
    fn translates_python_semantics() {
        // `$` also matches before one final newline, never two.
        assert_eq!(all(r"a$", "a\n"), ["a"]);
        assert!(all(r"a$", "a\n\n").is_empty());
        // `\d` is the Unicode 15.1 decimal table; `\s` includes \x1c-\x1f.
        assert_eq!(all(r"\d+", "x٤٢y"), ["٤٢"]);
        assert!(all(r"\d", "\u{11bf0}").is_empty());
        assert_eq!(all(r"a\sb", "a\u{1c}b"), ["a\u{1c}b"]);
        // Literal braces, escaped punctuation, and non-ASCII escapes.
        assert_eq!(all(r"\\boxed{.+}", r"\boxed{1}"), [r"\boxed{1}"]);
        assert_eq!(all(r"x{2}", "xxx"), ["xx"]);
        assert_eq!(all(r"x{,2}y", "xxy"), ["xxy"]);
        assert_eq!(all(r"[\$€]1", "€1"), ["€1"]);
        assert_eq!(all(r"\×", "×"), ["×"]);
        assert_eq!(all(r"[]a]+", "a]a"), ["a]a"]);
        // CPython IGNORECASE equates dotted and dotless i with i.
        assert_eq!(all(r"(?i:final)", "FİNAL fınal"), ["FİNAL", "fınal"]);
        // Lookarounds and lazy quantifiers keep backtracking semantics.
        assert_eq!(all(r"(?<!\\|\d)\$(?P<x>.+?)\$", r"5$1$ \$2$ $3$"), ["$3$"]);
        assert_eq!(
            all(
                r"answer(?:.{0,100}=\s*|.{0,50}?)(?P<n>\d+)(?!\s*=)",
                "answer 1 = 2"
            ),
            ["answer 1 = 2"]
        );
        // `\w`/`\W` follow the Unicode 15.1 database.
        assert_eq!(all(r"\w", "\u{1c89}a"), ["a"]);
        assert_eq!(all(r"\W", "\u{1c89}a"), ["\u{1c89}"]);
    }

    #[test]
    fn sub_and_split_follow_python() {
        let regex = PyRegex::new(r"(?<!\\|\<|\!|\>)=", false);
        assert_eq!(regex.split("a=b\\=c<=d").unwrap(), ["a", "b\\=c<=d"]);
        let regex = PyRegex::new(r"(a)|(b)", false);
        assert_eq!(
            regex
                .sub("abc", |m| format!(
                    "[{}{}]",
                    m.index(1).unwrap_or(""),
                    m.index(2).unwrap_or("")
                ))
                .unwrap(),
            "[a][b]c"
        );
    }
}
