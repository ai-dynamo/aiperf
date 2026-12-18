// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Port of `latex2sympy2_extended.math_normalization.normalize_latex` (1.0.6),
//! the normalization the pinned oracle's Lighteval extractors apply before
//! parsing and before using a match as the string fallback.
//!
//! The string fallback makes this a parity surface on its own: two extracted
//! LaTeX spans compare equal through Lighteval's `first_match` fallback exactly
//! when their normalized strings are equal. Every step keeps the oracle's
//! order, regexes (executed with CPython semantics by [`super::pyre`]), and
//! replacement spellings, including its quirks (for example the unit list's
//! leading-whitespace lookahead, which leaves only `" m east"` reachable, and
//! the `\1\2` unit replacement that refers to the first two alternatives).

use std::sync::LazyLock;

use super::pyre::{Exhausted, PyRegex};
use super::pystr;

/// Which boxed extraction mode the normalization applies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Boxed {
    /// `boxed="all"`: every boxed body, joined by commas.
    All,
    /// `boxed="last"`: the last boxed body run joined by valid separators.
    Last,
}

/// The oracle extractors' `NormalizationConfig(basic_latex, units,
/// malformed_operators, nits, equations)` with a boxed mode.
#[cfg(test)]
pub(super) fn normalize(text: &str, boxed: Boxed) -> Result<String, Exhausted> {
    let body = equation_body(text, boxed)?;
    normalize_body(&body)
}

/// The normalization steps after [`equation_body`], applied to an already
/// extracted and `basic_latex`-normalized body.
///
/// Callers that need both the body and the fully normalized text (the
/// extraction path does, to decide statement shape) compute the body once and
/// pass it here, so the two regex-heavy prefix steps are not repeated.
pub(super) fn normalize_body(body: &str) -> Result<String, Exhausted> {
    let text = equations(body)?;
    let text = units(&text)?;
    let text = nits(text);
    let text = malformed_operators(&text)?;
    Ok(pystr::strip(&text).to_string())
}

/// The extracted body after `basic_latex`, before the `equations` step: the
/// text whose top-level `=` decides whether an equation that `equations`
/// would cut at its last `=` (`\sum_{k=1}^{4}k=11`) is a statement.
pub(super) fn equation_body(text: &str, boxed: Boxed) -> Result<String, Exhausted> {
    let text = extract_boxed_content(text, boxed)?;
    basic_latex(&text)
}

static R_LEFT: LazyLock<PyRegex> = LazyLock::new(|| {
    PyRegex::new(
        r"\\m?left(\\\{|\{|\\\||\||\[|\(|\\rbracl|\\lgroup|\\lbrace|\\lbrack|\\vert|\\lvert|\\lceil|\\lfloor|\\vert|\\lvert|\\langle|\\llcorner|\\ulcorner)",
        false,
    )
});
static R_RIGHT: LazyLock<PyRegex> = LazyLock::new(|| {
    PyRegex::new(
        r"\\m?right(\\\}|\}|\\\||\||\]|\)|\\rbrack|\\rgroup|\\rbrace|\\rbrack|\\vert|\\rvert|\\rceil|\\rfloor|\\vert|\\rvert|\\rangle|\\lrcorner|\\urcorner)",
        false,
    )
});
static EMPTY_TEXT: LazyLock<PyRegex> = LazyLock::new(|| PyRegex::new(r"\\text\s*\{\s*\}", false));

/// The oracle's unit list, in order, including its accidental
/// `"integer" "point"` concatenation.
const UNITS: &[&str] = &[
    "integerpoint",
    "feet",
    "sue",
    "digit",
    "pound",
    "meal",
    "edge",
    "student",
    "children ticket",
    "multiple",
    "east",
    "degree",
    "mph",
    "kmph",
    "ft",
    "m square",
    " m east",
    "sq m",
    "deg",
    "mile",
    "q .",
    "monkey",
    "prime",
    "ratio",
    "profit of rs",
    "rd",
    "o",
    "gm",
    "p . m",
    "lb",
    "tile",
    "per",
    "dm",
    "lt",
    "gain",
    "ab",
    "way",
    "west",
    "a .",
    "b .",
    "c .",
    "d .",
    "e .",
    "f .",
    "g .",
    "h .",
    "t",
    "h",
    "no change",
    "men",
    "soldier",
    "pie",
    "bc",
    "excess",
    "st",
    "inches",
    "noon",
    "cent",
    "by",
    "gal",
    "kmh",
    "c",
    "acre",
    "rise",
    "a . m",
    "th",
    "π r 2",
    "sq",
    "mark",
    "l",
    "toy",
    "coin",
    "sq . m",
    "gallon",
    "° f",
    "profit",
    "minw",
    "yr",
    "women",
    "am",
    "pm",
    "hr",
    "cu cm",
    "square",
    "v â € ™",
    "are",
    "rupee",
    "rounds",
    "cubic",
    "cc",
    "mtr",
    "s",
    "ohm",
    "number",
    "kmph",
    "day",
    "hour",
    "minute",
    "min",
    "second",
    "man",
    "woman",
    "sec",
    "cube",
    "mt",
    "sq inch",
    "mp",
    "∏ cm ³",
    "hectare",
    "more",
    "sec",
    "unit",
    "cu . m",
    "cm 2",
    "rs .",
    "rs",
    "kg",
    "g",
    "month",
    "km",
    "m",
    "cm",
    "mm",
    "apple",
    "liter",
    "loss",
    "yard",
    "pure",
    "year",
    "increase",
    "decrease",
    "d",
    "less",
    "Surface",
    "litre",
    "pi sq m",
    "s .",
    "metre",
    "meter",
    "inch",
];

static UNITS_RE: LazyLock<PyRegex> = LazyLock::new(|| {
    let alternatives: Vec<String> = UNITS
        .iter()
        .map(|unit| format!(r"(?=\s)(?:{unit}(?:s|es)?)($|\W)"))
        .collect();
    PyRegex::new(&alternatives.join("|"), false)
});

static TO_REMOVE: LazyLock<PyRegex> = LazyLock::new(|| {
    PyRegex::new(
        concat!(
            r"\\mathrm\{th\}|",
            r"\\!\s*|",
            r"\\text\s*\{\s*\}|",
            r"\\text\s*\{\s*\}|",
            r"\\\$|\$|",
            r#"(?<!\\)["']|"#,
            r"\\displaystyle"
        ),
        false,
    )
});

/// `to_replace_patterns`: (group name, pattern, literal replacement).
const TO_REPLACE: &[(&str, &str, &str)] = &[
    ("math", r"\\math(?:rm|it|bf)", r"\text"),
    ("text", r"\\text(?:normal|bf|it|rm)", r"\text"),
    ("frac", r"\\(?:d|t|c)frac", r"\frac"),
    ("decimal_space", r"\s\.", r" 0."),
    ("decimal_brace", r"\{\.", r"{0."),
    ("approx", r"\~\=", r"\approx"),
    ("comma", r"\s*\{\s*,\s*\}", r","),
    ("and_or", r"(?<!\w)(?:and|or)(?!\w)", r";"),
    ("and_or_text", r"(\\text{\s*(?:and|or)\s*})", r";"),
    ("backslash_space", r"(?<!\\)\\\s", r" "),
    ("infinity", r"infinity", r"\infty"),
    ("dot", r",?(\\ldots)", r" "),
    ("percent", r"\s*percent", r"\\%"),
    ("percent_in_text", r"\\text{percent}", r"\\%"),
    ("inf", r"((?<!\\)inf(?!inity))", r"\infty"),
    ("sqrt", r" sqrt", r"\sqrt"),
];

static TO_REPLACE_RE: LazyLock<PyRegex> = LazyLock::new(|| {
    let pattern = TO_REPLACE
        .iter()
        .map(|(name, pattern, _)| format!("(?P<{name}>{pattern})"))
        .collect::<Vec<_>>()
        .join("|");
    PyRegex::new(&pattern, false)
});

static COMMAND_SLASH_FIX: LazyLock<PyRegex> =
    LazyLock::new(|| PyRegex::new(r"\\\\(?=[a-zA-Z])", false));
static PERMUTATION: LazyLock<PyRegex> = LazyLock::new(|| {
    PyRegex::new(
        r"\(([a-zA-Z0-9+\-*/\\ ]+?)\)_{([a-zA-Z0-9+\-*/\\ ]+?)}",
        false,
    )
});
static EQUATION_SPLIT: LazyLock<PyRegex> =
    LazyLock::new(|| PyRegex::new(r"(?<!\\|\<|\!|\>)=", false));
static UNIT_SUPERSCRIPT: LazyLock<PyRegex> =
    LazyLock::new(|| PyRegex::new(r"(\\(?:text|mbox){.*?})(\^\d|\{\^\d\})?$", false));
static VALID_SEPARATOR: LazyLock<PyRegex> =
    LazyLock::new(|| PyRegex::new(r"^\s*(?:and|or|,)\s*$", false));

/// Renders a `_fix_malformed_operators` replacement from numbered groups.
type Render = fn(&[&str]) -> String;

/// `_fix_malformed_operators` patterns with their replacement templates
/// rendered from the numbered groups.
static MALFORMED: LazyLock<Vec<(PyRegex, Render)>> = LazyLock::new(|| {
    vec![
        (
            PyRegex::new(r"\^\s?\((.*?)\)", false),
            (|g: &[&str]| format!("^{{{}}}", g[0])) as Render,
        ),
        (PyRegex::new(r"sqrt\s?\((.*?)\)", false), |g: &[&str]| {
            format!("\\sqrt{{{}}}", g[0])
        }),
        (
            PyRegex::new(r"\\frac\s?(\d)\s?(\d+)", false),
            |g: &[&str]| format!("\\frac{{{}}}{{{}}}", g[0], g[1]),
        ),
        (
            PyRegex::new(r"\\log_\s?(\d)\s?(\d+)", false),
            |g: &[&str]| format!("\\log_{{{}}}{{{}}}", g[0], g[1]),
        ),
        (
            PyRegex::new(r"\\frac\s?{(.*?)}\s?(\d)", false),
            |g: &[&str]| format!("\\frac{{{}}}{{{}}}", g[0], g[1]),
        ),
        (
            PyRegex::new(r"\\frac\s?(\d)\s?{(.*?)}", false),
            |g: &[&str]| format!("\\frac{{{}}}{{{}}}", g[0], g[1]),
        ),
        (PyRegex::new(r"\\sqrt\s?(\d)", false), |g: &[&str]| {
            format!("\\sqrt{{{}}}", g[0])
        }),
    ]
});

fn python_lstrip(text: &str) -> &str {
    text.trim_start_matches(|c: char| c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}'))
}

fn python_isspace(c: char) -> bool {
    c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}')
}

/// `extract_boxed_content`: boxed/fbox bodies found right to left.
pub(super) fn extract_boxed_content(text: &str, mode: Boxed) -> Result<String, Exhausted> {
    // Without either command the backward scan below finds nothing on its first
    // step and returns the text unchanged; skip building the character vector.
    if !text.contains("\\boxed") && !text.contains("\\fbox") {
        return Ok(text.to_string());
    }
    // Python indexes code points; work on a char vector to keep its offsets.
    let chars: Vec<char> = text.chars().collect();
    let rfind = |needle: &str, end: usize| -> Option<usize> {
        let needle: Vec<char> = needle.chars().collect();
        (0..=end.checked_sub(needle.len())?)
            .rev()
            .find(|&start| chars[start..start + needle.len()] == needle[..])
    };
    let slice = |start: usize, end: usize| chars[start..end].iter().collect::<String>();
    let mut results: Vec<String> = Vec::new();
    let mut current = chars.len();
    let mut last_boxed_start: Option<usize> = None;
    let mut max_pos = chars.len();
    loop {
        let boxed = rfind("\\boxed", current);
        let fbox = rfind("\\fbox", current);
        // `Option`'s ordering puts `None` below every `Some`, so the max is
        // the later of the two commands and `None` only when neither exists.
        let Some(start) = boxed.max(fbox) else {
            break;
        };
        let command_end = start + if boxed > fbox { 6 } else { 5 };
        let mut next = command_end;
        while next < max_pos && python_isspace(chars[next]) {
            next += 1;
        }
        if next >= max_pos {
            break;
        }
        if chars[next] == '{' {
            // find_content_boundaries
            let mut depth = 1usize;
            let mut index = next;
            let mut close = None;
            while index + 1 < max_pos {
                index += 1;
                match chars[index] {
                    '{' => depth += 1,
                    '}' => {
                        depth -= 1;
                        if depth == 0 {
                            close = Some(index);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let Some(close) = close else {
                if results.is_empty() {
                    results.push(slice(next, chars.len()));
                }
                break;
            };
            let content = pystr::strip(&slice(next + 1, close)).to_string();
            if mode == Boxed::Last
                && let Some(previous) = last_boxed_start
                && !VALID_SEPARATOR.is_match(&slice(close + 1, previous))?
            {
                break;
            }
            results.push(content);
            last_boxed_start = Some(start);
            max_pos = start;
        } else {
            if results.is_empty() {
                results.push(slice(next, chars.len()));
            }
            break;
        }
        current = start;
    }
    if results.is_empty() {
        return Ok(text.to_string());
    }
    results.reverse();
    Ok(results.join(","))
}

fn basic_latex(text: &str) -> Result<String, Exhausted> {
    let mut text = text
        .replace(r"\mathrm{T}", "T")
        .replace(r"\mathrm{d}", "d")
        .replace(r"{\rm d}", "d")
        .replace(r"\left[\begin{matrix}", r"\begin{bmatrix}")
        .replace(r"\end{matrix}\right]", r"\end{bmatrix}");
    text = R_LEFT.sub(&text, |m| m.index(1).unwrap_or_default().to_string())?;
    text = R_RIGHT.sub(&text, |m| m.index(1).unwrap_or_default().to_string())?;
    text = PERMUTATION.sub(&text, |m| {
        let (n, k) = (
            m.index(1).unwrap_or_default(),
            m.index(2).unwrap_or_default(),
        );
        format!("\\frac{{({n})!}}{{(({n})-({k}))!}}")
    })?;
    text = TO_REMOVE.sub(&text, |_| String::new())?;
    text = TO_REPLACE_RE.sub(&text, |m| {
        // `match.lastgroup`: exactly one top-level named alternative matched.
        TO_REPLACE
            .iter()
            .find(|(name, _, _)| m.group(name).is_some())
            .map_or_else(String::new, |(_, _, replacement)| {
                (*replacement).to_string()
            })
    })?;
    text = text.replace(['\n', '\t'], " ");
    if !text.contains("matrix") {
        text = COMMAND_SLASH_FIX.sub(&text, |_| "\\".to_string())?;
    }
    Ok(text)
}

fn equations(text: &str) -> Result<String, Exhausted> {
    if !text.contains(',') && !text.contains(';') {
        let parts = EQUATION_SPLIT.split(text)?;
        if parts.len() > 2 {
            return Ok(parts[parts.len() - 1].to_string());
        }
    }
    Ok(text.to_string())
}

fn units(text: &str) -> Result<String, Exhausted> {
    let mut text = text.to_string();
    let stripped = pystr::strip(&UNIT_SUPERSCRIPT.sub(&text, |_| String::new())?).to_string();
    if !stripped.is_empty() && stripped != text {
        text = stripped;
    }
    for _ in 0..2 {
        // `\1\2` names the first two alternatives' groups; an unmatched group
        // substitutes the empty string.
        let replaced = UNITS_RE.sub(&text, |m| {
            format!("{}{}", m.index(1).unwrap_or(""), m.index(2).unwrap_or(""))
        })?;
        if !replaced.is_empty() && replaced != text {
            text = replaced;
        }
    }
    EMPTY_TEXT.sub(&text, |_| " ".to_string())
}

fn nits(mut text: String) -> String {
    if text.starts_with('.') {
        text.insert(0, '0');
    }
    if text == "0.5" {
        text = "\\frac{1}{2}".to_string();
    }
    text
}

fn malformed_operators(text: &str) -> Result<String, Exhausted> {
    let mut text = text.to_string();
    for (pattern, render) in MALFORMED.iter() {
        text = pattern.sub(&text, |m| {
            let groups: Vec<&str> = (1..=2).map(|index| m.index(index).unwrap_or("")).collect();
            render(&groups)
        })?;
    }
    text = text.replace(" sqrt", "\\sqrt");
    text = fix_sqrt(&text);
    text = fix_fracs(&text);
    Ok(fix_a_slash_b(&text))
}

/// `_fix_sqrt`: a braceless `\sqrt` argument becomes its first character.
fn fix_sqrt(text: &str) -> String {
    if !text.contains("\\sqrt") {
        return text.to_string();
    }
    let mut splits = text.split("\\sqrt");
    let mut output = splits.next().unwrap_or_default().to_string();
    for split in splits {
        let split = python_lstrip(split);
        match split.chars().next() {
            Some(first) if first != '{' && first != '[' => {
                output.push_str("\\sqrt{");
                output.push(first);
                output.push('}');
                output.push_str(&split[first.len_utf8()..]);
            }
            _ => {
                output.push_str("\\sqrt");
                output.push_str(split);
            }
        }
    }
    output
}

/// `_fix_fracs` (Hendrycks MATH): braceless `\frac` arguments, character-wise.
fn fix_fracs(text: &str) -> String {
    let mut substrings = text.split("\\frac");
    let mut output = substrings.next().unwrap_or_default().to_string();
    for substring in substrings {
        let substring = python_lstrip(substring);
        output.push_str("\\frac");
        let chars: Vec<char> = substring.chars().collect();
        if chars.first() == Some(&'{') {
            output.push_str(substring);
        } else if chars.len() < 2 {
            return text.to_string();
        } else {
            let (a, b) = (chars[0], chars[1]);
            let post: String = chars[2..].iter().collect();
            if b == '{' {
                output.push_str(&format!("{{{a}}}{b}{post}"));
            } else {
                output.push_str(&format!("{{{a}}}{{{b}}}{post}"));
            }
        }
    }
    output
}

/// `_fix_a_slash_b`: `a/b` becomes `\frac{a}{b}` only when both sides are
/// Python ints whose canonical spelling reproduces the text exactly.
fn fix_a_slash_b(text: &str) -> String {
    let parts: Vec<&str> = text.split('/').collect();
    if parts.len() != 2 {
        return text.to_string();
    }
    let canonical = |part: &str| {
        let digits = part.strip_prefix('-').unwrap_or(part);
        !digits.is_empty()
            && digits.bytes().all(|b| b.is_ascii_digit())
            && (digits == "0" && part == "0" || !digits.starts_with('0'))
    };
    if canonical(parts[0]) && canonical(parts[1]) {
        format!("\\frac{{{}}}{{{}}}", parts[0], parts[1])
    } else {
        text.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_like_latex2sympy() {
        let all = |text: &str| normalize(text, Boxed::All).unwrap();
        assert_eq!(all(r"\boxed{\dfrac{1}{2}}"), r"\frac{1}{2}");
        assert_eq!(
            all(r"\left( 3, \frac{\pi}{2} \right)"),
            r"( 3, \frac{\pi}{2} )"
        );
        assert_eq!(all("0.5"), r"\frac{1}{2}");
        assert_eq!(all(".5"), r"\frac{1}{2}");
        assert_eq!(all("2/3"), r"\frac{2}{3}");
        assert_eq!(all("02/3"), "02/3");
        assert_eq!(all(r"\frac12"), r"\frac{1}{2}");
        assert_eq!(all(r"\sqrt3"), r"\sqrt{3}");
        assert_eq!(all("a=b=c"), "c");
        assert_eq!(all("1 and 2"), "1 ; 2");
        assert_eq!(all(r"\$32,\!348"), "32,348");
        assert_eq!(
            normalize(r"\boxed{1} and \boxed{2}", Boxed::Last).unwrap(),
            "1,2"
        );
        assert_eq!(
            normalize(r"\boxed{1} x \boxed{2}", Boxed::Last).unwrap(),
            "2"
        );
    }
}
