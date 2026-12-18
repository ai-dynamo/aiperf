// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native math answer extraction, normalization, and equivalence.
//!
//! Source-grounded in the reference math grader and its string-stripping
//! helpers. The native evaluator keeps the reference strategy
//! order and implements constant arithmetic, LaTeX equivalence, and exact
//! algebraic equivalence (polynomial, rational-function, and radical
//! identities) without a Python sympy process. Transcendental identities remain
//! outside the bounded fragment and abstain.

use std::sync::LazyLock;

use aiperf_core::model::metrics::accuracy::GradingResult;
use async_trait::async_trait;
use regex::Regex;

use super::bigint::{self, BigInt};
use super::{pystr, scalar};
use crate::accuracy::Grader;
use crate::accuracy::graders::GraderError;

const BOXED: &str = "\\boxed{";
/// The math grader's absolute tolerance, 1e-4, as an exact denominator.
const ABS_TOLERANCE_DENOMINATOR: i128 = 10_000;

// Keep this list in the source order used by the inherited recipe. Some entries
// deliberately contain regex metacharacters because the Python implementation
// interpolates them into the pattern without escaping.
const UNIT_TEXTS_BASE: &[&str] = &[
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
    "a",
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
    "percent",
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
    "feet",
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

/// `1{,}234`: LaTeX digit grouping. The group must be exactly three digits
/// (the trailing boundary keeps `1{,}2345` from becoming `12345`).
static BRACE_GROUPING: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"([0-9])\{,\}([0-9]{3})([^0-9]|$)"));
/// A numeric literal with an exponent (`1e-5`, `.5E3`, `1_000e3`). The
/// mantissa must start its own token: the `e` in a command or identifier
/// (`\operatorname{3}`, `x2e5`) is not exponent syntax.
static EXPONENT_LITERAL: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(
        r"(?:^|[^A-Za-z0-9_\\])(?:[0-9][0-9_]*\.?[0-9_]*|\.[0-9][0-9_]*)[eE][+-]?[0-9]",
    )
});
static MATRIX_BEGIN: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"\\begin\{array\}\{.*?\}"));
static MATRIX_END: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"\\end\{array\}"));
static TRAILING_TEXT: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"\\text\{.*?\}$"));
static TEXT_COMMAND: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"\\text\{(.*?)\}"));
static MBOX_COMMAND: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"\\mbox\{.*?\}"));
static MONTH: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(
        r"(?i)(?:January|February|March|Apr[iİı]l|May|June|July|August|September|October|November|December)",
    )
});
static NUMERIC_ZERO_WITH_SUFFIX: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(&format!(
        r"({}+)\.0*([^{}])",
        pystr::DECIMAL_CLASS,
        pystr::DECIMAL_CLASS
    ))
});
static NUMERIC_ZERO_AT_END: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(&format!(r"({}+)\.0*$", pystr::DECIMAL_CLASS))
});
static UNIT_PATTERNS: LazyLock<Vec<Regex>> = LazyLock::new(|| {
    UNIT_TEXTS_BASE
        .iter()
        .map(|unit| (*unit).to_string())
        .chain(UNIT_TEXTS_BASE.iter().map(|unit| format!("{unit}s")))
        .map(|unit| {
            crate::literal_regex::literal_regex(&format!(
                r"(^|[^{word}]){unit}($|[^{word}])",
                word = pystr::WORD_CLASS
            ))
        })
        .collect()
});

/// Native math/AIME grader.
#[derive(Debug)]
pub struct MathGrader {
    answer_phrase: Regex,
    number: Regex,
}

impl MathGrader {
    /// Builds the precompiled grader.
    pub fn new() -> Self {
        Self {
            answer_phrase: crate::literal_regex::literal_regex(
                r"(?i)(?:f[iİı]nal[\s\x1c-\x1f]+answer|the[\s\x1c-\x1f]+answer[\s\x1c-\x1f]+[iİı]s|answer[\s\x1c-\x1f]*[:=]|answer[\s\x1c-\x1f]+[iİı]s)[\s\x1c-\x1f]*[:=]?[\s\x1c-\x1f]*(.)",
            ),
            number: crate::literal_regex::literal_regex(&format!(
                r"-?{digit}+(?:\.{digit}+)?(?:/{digit}+)?",
                digit = pystr::DECIMAL_CLASS
            )),
        }
    }

    /// Extracts `(answer, fallback_used)` with boxed > final-answer phrase >
    /// last-number priority.
    pub fn extract_answer(&self, response_text: &str) -> (String, bool) {
        if response_text.is_empty() {
            return (String::new(), true);
        }
        if let Some(boxed) = extract_last_boxed(response_text) {
            return (format_response_tail(&boxed), false);
        }
        if let Some(tail) = self.last_answer_phrase_tail(response_text) {
            if let Some(boxed) = extract_last_boxed(&tail) {
                return (format_response_tail(&boxed), true);
            }
            if tail.contains(['\\', '{', '}']) {
                return (tail, true);
            }
            if let Some(number) = self.number.find_iter(&tail).last() {
                return (number.as_str().to_string(), true);
            }
            return (tail, true);
        }
        if let Some(number) = self.number.find_iter(response_text).last() {
            return (number.as_str().to_string(), true);
        }
        (pystr::strip(response_text).to_string(), true)
    }

    fn last_answer_phrase_tail(&self, response: &str) -> Option<String> {
        let mut cursor = 0;
        let mut last_tail = None;
        while let Some(captures) = self.answer_phrase.captures_at(response, cursor) {
            // Capture the first dot-matched character with the marker so greedy
            // whitespace backtracks like Python's `\s*(.+?)`. In particular,
            // a bare marker at EOF is not a complete answer-phrase match.
            let first = captures.get(1)?;
            let mut end = response.len();
            let mut terminator_len = 0;
            for (offset, ch) in response[first.end()..].char_indices() {
                let index = first.end() + offset;
                let is_terminator = ch == '\n'
                    || (ch == '.'
                        && !response[..index]
                            .chars()
                            .next_back()
                            .is_some_and(|c| pystr::decimal(c).is_some())
                        && !response[index + 1..]
                            .chars()
                            .next()
                            .is_some_and(|c| pystr::decimal(c).is_some()));
                if is_terminator {
                    end = index;
                    terminator_len = ch.len_utf8();
                    break;
                }
            }
            last_tail = Some(pystr::strip(&response[first.start()..end]).to_string());
            // Python findall consumes the entire group and terminator, not just
            // the marker. A nested marker belongs to this tail, not a new match.
            if end == response.len() {
                break;
            }
            cursor = end + terminator_len;
        }
        last_tail
    }

    /// Compares already-extracted answers under the native math policy.
    pub fn equivalent(&self, prediction: &str, reference: &str) -> bool {
        math_equal(
            &strip_math_string(prediction),
            &strip_math_string(reference),
            0,
        )
    }
}

impl Default for MathGrader {
    fn default() -> Self {
        Self::new()
    }
}

#[async_trait(?Send)]
impl Grader for MathGrader {
    fn name(&self) -> &'static str {
        "math"
    }

    fn export_name(&self) -> &'static str {
        "math"
    }

    async fn grade(
        &self,
        response_text: &str,
        ground_truth: &str,
    ) -> Result<GradingResult, GraderError> {
        let (prediction, fallback) = self.extract_answer(response_text);
        let prediction_normalized = strip_math_string(&prediction);
        let gold_normalized = strip_math_string(ground_truth);
        // Full native math policy for supported inputs. Empty normalization keeps
        // the recorded stdlib decision, rather than awarding empty=empty.
        // Exact algebraic identities are proved by the bounded symbolic fragment;
        // forms outside it (transcendental identities, function calls) conservatively
        // score false and the verdict MARKS that abstention: an unproved
        // comparison is user-visible in the reasoning, not indistinguishable from a
        // wrong answer.
        let verdict = if prediction_normalized.is_empty() || gold_normalized.is_empty() {
            if stdlib_fallback_equal(&prediction_normalized, &gold_normalized) {
                Cmp::Equal
            } else {
                Cmp::NotEqual
            }
        } else {
            math_verdict(&prediction_normalized, &gold_normalized, 0)
        };
        let mode = if prediction_normalized.is_empty() || gold_normalized.is_empty() {
            "stdlib-fallback"
        } else {
            "math_equal"
        };
        let correct = verdict == Cmp::Equal;
        let attribution = if verdict == Cmp::Unsupported {
            " (unsupported: outside the pinned comparison model; abstained, not disproved)"
        } else {
            ""
        };
        Ok(GradingResult {
            correct,
            unparsed: fallback,
            confidence: Some(if correct { 1.0 } else { 0.0 }),
            extracted: Some(prediction.clone()),
            ground_truth: Some(pystr::strip(ground_truth).to_string()),
            reasoning: Some(format!(
                "extracted '{prediction}' (stripped '{prediction_normalized}'); ground_truth '{ground_truth}' (stripped '{gold_normalized}'); compared via {mode}; match={}{}{}",
                if correct { "True" } else { "False" },
                if fallback { " (regex fallback)" } else { "" },
                attribution
            )),
        })
    }
}

pub(super) fn extract_last_boxed(text: &str) -> Option<String> {
    let start = text.rfind(BOXED)? + BOXED.len();
    let mut depth = 0usize;
    for (offset, character) in text[start..].char_indices() {
        match character {
            '{' => depth += 1,
            '}' if depth == 0 => return Some(text[start..start + offset].to_string()),
            '}' => depth -= 1,
            _ => {}
        }
    }
    None
}

fn format_response_tail(content: &str) -> String {
    static BOXED_NEWLINE: LazyLock<Regex> =
        LazyLock::new(|| crate::literal_regex::literal_regex(r"\n[\s\x1c-\x1f]*"));
    let mut output = BOXED_NEWLINE.replace_all(content, "").into_owned();
    if output.starts_with(':') {
        output.remove(0);
    }
    // Malformed dot/slash scoring remains characterized, not oracle parity.
    if output.ends_with(['.', '/']) {
        output.pop();
    }
    output
}

/// Hendrycks/ToRA-style normalization used before comparison.
pub(super) fn strip_math_string(input: &str) -> String {
    // This order follows the reference string-stripping recipe; seemingly redundant
    // replacements and the non-escaped unit regexes are observable behavior.
    let mut value = pystr::strip(input).replace('\n', "");
    while value.ends_with('.') {
        value.pop();
    }
    value = value.replace("\\!", "");

    value = MATRIX_BEGIN
        .replace_all(&value, "\\begin{pmatrix}")
        .into_owned();
    value = MATRIX_END
        .replace_all(&value, "\\end{pmatrix}")
        .into_owned();
    value = value.replace("bmatrix", "pmatrix");

    value = value
        .replace("tfrac", "frac")
        .replace("dfrac", "frac")
        .replace("\\neq", "\\ne")
        .replace("\\leq", "\\le")
        .replace("\\geq", "\\ge")
        .replace("\\left", "")
        .replace("\\right", "")
        .replace("\\{", "{")
        .replace("\\}", "}");

    let without_trailing_text = pystr::strip(&TRAILING_TEXT.replace(&value, "")).to_string();
    if !without_trailing_text.is_empty() && without_trailing_text != value {
        value = without_trailing_text;
    }
    // Every inherited unit pattern spells at least one ASCII letter, and a
    // replacement only removes unit text (its boundary characters are put back),
    // so it can never introduce a letter. A value with no ASCII letter — a bare
    // integer or decimal, the common answer shape — cannot match any pattern and
    // skips all 264 whole-string scans (132 units plus their plural forms).
    if value.bytes().any(|byte| byte.is_ascii_alphabetic()) {
        for pattern in UNIT_PATTERNS.iter() {
            // `replace_all` only owns a new string when it actually replaced
            // something; a no-match pass must not copy the value.
            let candidate = match pattern.replace_all(&value, "$1$2") {
                std::borrow::Cow::Owned(candidate) => candidate,
                std::borrow::Cow::Borrowed(_) => continue,
            };
            if !candidate.is_empty() {
                value = candidate;
            }
        }
    }

    value = value
        .replace("^{\\circ}", "")
        .replace("^\\circ", "")
        .replace("\\$", "")
        .replace('$', "")
        .replace("\\(", "")
        .replace("\\)", "");

    // The reference `_convert_word_number` is an intentional
    // no-op stub: the reference recipe converts spelled-out numbers via
    // `word2number.w2n.word_to_num`, but this repo declares no `word2number`
    // dependency and deliberately skips the call (see that function's
    // docstring). `convert_word_number` below is kept as a real, tested
    // implementation for a caller that installs the dependency and wants it,
    // but `strip_math_string` must not invoke it unconditionally or Rust's
    // normalization diverges from Python's for any spelled-out-number input.
    value = TEXT_COMMAND.replace_all(&value, "$1").into_owned();
    for assignment in [
        "x=", "y=", "z=", "x\\in", "y\\in", "z\\in", "x\\to", "y\\to", "z\\to",
    ] {
        value = value.replace(assignment, "");
    }
    value = value
        .replace("\\emptyset", "{}")
        .replace("(-\\infty,\\infty)", "\\mathbb{R}")
        .replace("\\%", "")
        .replace('%', "");

    value = MONTH
        .replace_all(&value, |captures: &regex::Captures<'_>| {
            let Some(matched) = captures.get(0) else {
                return String::new();
            };
            let before = value[..matched.start()].chars().next_back();
            let after = value[matched.end()..].chars().next();
            if before.is_some_and(pystr::is_word) || after.is_some_and(pystr::is_word) {
                matched.as_str().to_string()
            } else {
                String::new()
            }
        })
        .into_owned();
    value = value.replace(" .", " 0.").replace("{.", "{0.");

    value = value.replace("infinity", "\\infty");
    if !value.contains("\\infty") {
        value = value.replace("inf", "\\infty");
    }
    value = value
        .replace("+\\inity", "\\infty")
        .replace("and", "")
        .replace("\\mathbf", "");
    value = MBOX_COMMAND.replace_all(&value, "").into_owned();
    if value.contains('j') && !value.contains('i') {
        value = value.replace('j', "i");
    }

    value = NUMERIC_ZERO_WITH_SUFFIX
        .replace_all(&value, "$1$2")
        .into_owned();
    value = NUMERIC_ZERO_AT_END.replace(&value, "$1").into_owned();
    if value.is_empty() {
        return value;
    }
    if value.starts_with('.') {
        value.insert(0, '0');
    }
    // `x=5` names the answer (as does an empty left side, the oracle's
    // strip); a nonempty left side that does not start with a letter
    // (`35=27`, `√9=4`) is a statement whose right side is not the answer (an
    // adjudicated exception).
    if let Some((lhs, rhs)) = value.split_once('=')
        && !rhs.contains('=')
        && lhs.chars().count() <= 2
        && (lhs.trim_start().is_empty() || lhs.trim_start().starts_with(char::is_alphabetic))
    {
        value = rhs.to_string();
    }

    value = fix_sqrt(&value);
    value = value.replace(' ', "");
    value = fix_fracs(&value);
    value = fix_simple_slash(&value);
    value
}

// The reference `_convert_word_number` is an intentional no-op stub (no
// `word2number` dependency declared anywhere in this repo's `pyproject.toml`),
// so `strip_math_string` never calls the port below. It stays test-only,
// exercised by gold vectors from the real `word2number` package, to prove the
// port is byte-exact should a future caller need it.
#[cfg(test)]
mod word_number {

    /// Convert an English number phrase using Qwen2.5-Math / `word2number` semantics.
    ///
    /// Models the optional `word2number` package, not the pinned oracle's no-op
    /// `_convert_word_number`. Conversion failures keep the authored text; numeric
    /// results use Python-style integer/float formatting.
    pub(super) fn convert_word_number(text: &str) -> String {
        match word_to_num(text) {
            Some(Number::Int(n)) => n.to_string(),
            Some(Number::Float(f)) => format_python_float(f),
            None => text.to_string(),
        }
    }

    /// A parsed word-number, preserving Python's int-vs-float distinction so the
    /// stringified output matches `str()`.
    enum Number {
        Int(i64),
        Float(f64),
    }

    /// Render an `f64` the way Python's `str(float)` does: shortest round-trip, but
    /// always with a decimal point (`20.0`, not `20`). Rust's `{}` already yields the
    /// shortest round-trip form; the only divergence is integral values, where Python
    /// keeps a trailing `.0`.
    fn format_python_float(f: f64) -> String {
        let rendered = format!("{f}");
        if rendered.contains('.')
            || rendered.contains('e')
            || rendered.contains("inf")
            || rendered.contains("NaN")
        {
            rendered
        } else {
            format!("{rendered}.0")
        }
    }

    /// Map a single American-number-system token to its value, or `None`.
    /// `point` maps to the decimal marker and is handled specially by the caller.
    fn number_word_value(word: &str) -> Option<i64> {
        Some(match word {
            "zero" => 0,
            "one" => 1,
            "two" => 2,
            "three" => 3,
            "four" => 4,
            "five" => 5,
            "six" => 6,
            "seven" => 7,
            "eight" => 8,
            "nine" => 9,
            "ten" => 10,
            "eleven" => 11,
            "twelve" => 12,
            "thirteen" => 13,
            "fourteen" => 14,
            "fifteen" => 15,
            "sixteen" => 16,
            "seventeen" => 17,
            "eighteen" => 18,
            "nineteen" => 19,
            "twenty" => 20,
            "thirty" => 30,
            "forty" => 40,
            "fifty" => 50,
            "sixty" => 60,
            "seventy" => 70,
            "eighty" => 80,
            "ninety" => 90,
            "hundred" => 100,
            "thousand" => 1000,
            "million" => 1_000_000,
            "billion" => 1_000_000_000,
            _ => return None,
        })
    }

    /// True when `word` is one of the digit words valid after a decimal `point`.
    fn is_decimal_word(word: &str) -> bool {
        matches!(
            word,
            "zero" | "one" | "two" | "three" | "four" | "five" | "six" | "seven" | "eight" | "nine"
        )
    }

    /// Port of `word2number.w2n.number_formation`.
    ///
    /// Callers must ensure every word passes `number_word_value`; `word_to_num`
    /// already filters the list to only valid number words before delegating.
    fn number_formation(words: &[&str]) -> i64 {
        let numbers: Vec<i64> = words
            .iter()
            .map(|w| number_word_value(w).unwrap())
            .collect();
        match numbers.len() {
            4 => numbers[0] * numbers[1] + numbers[2] + numbers[3],
            3 => numbers[0] * numbers[1] + numbers[2],
            2 => {
                if numbers.contains(&100) {
                    numbers[0] * numbers[1]
                } else {
                    numbers[0] + numbers[1]
                }
            }
            _ => numbers[0],
        }
    }

    /// Port of `word2number.w2n.get_decimal_sum`. Returns `None` to signal the
    /// Python `return 0` (int) branch when a non-decimal word appears.
    fn get_decimal_sum(words: &[&str]) -> Option<f64> {
        let mut digits = String::from("0.");
        for w in words {
            if !is_decimal_word(w) {
                return None;
            }
            // invariant: is_decimal_word implies number_word_value returns Some.
            digits.push_str(&number_word_value(w).unwrap().to_string());
        }
        digits.parse::<f64>().ok()
    }

    /// Port of `word2number.w2n.word_to_num`. Returns `None` where the Python raises
    /// `ValueError` (the caller treats that as "leave the text unchanged").
    fn word_to_num(number_sentence: &str) -> Option<Number> {
        let sentence = number_sentence.replace('-', " ").to_lowercase();

        // `str.isdigit()`: non-empty and all ASCII digits → return the integer.
        if !sentence.is_empty() && sentence.bytes().all(|b| b.is_ascii_digit()) {
            return sentence.parse::<i64>().ok().map(Number::Int);
        }

        let split_words: Vec<&str> = sentence.split_whitespace().collect();
        let clean: Vec<&str> = split_words
            .into_iter()
            .filter(|w| number_word_value(w).is_some() || *w == "point")
            .collect();

        if clean.is_empty() {
            return None;
        }
        let count = |t: &str| clean.iter().filter(|w| **w == t).count();
        if count("thousand") > 1
            || count("million") > 1
            || count("billion") > 1
            || count("point") > 1
        {
            return None;
        }

        let mut clean_numbers = clean.clone();
        let mut clean_decimal: Vec<&str> = Vec::new();
        if let Some(pt) = clean_numbers.iter().position(|w| *w == "point") {
            clean_decimal = clean_numbers[pt + 1..].to_vec();
            clean_numbers = clean_numbers[..pt].to_vec();
        }

        let idx = |t: &str| {
            clean_numbers
                .iter()
                .position(|w| *w == t)
                .map(|i| i as i64)
                .unwrap_or(-1)
        };
        let billion_index = idx("billion");
        let million_index = idx("million");
        let thousand_index = idx("thousand");

        if (thousand_index > -1
            && (thousand_index < million_index || thousand_index < billion_index))
            || (million_index > -1 && million_index < billion_index)
        {
            return None;
        }

        let mut total_sum: f64 = 0.0;
        let mut is_float = false;
        let seg =
            |a: i64, b: i64| -> i64 { number_formation(&clean_numbers[a as usize..b as usize]) };

        if !clean_numbers.is_empty() {
            if clean_numbers.len() == 1 {
                // SAFETY: clean_numbers is the prefix of clean before "point";
                // clean was filtered to only valid number words, so this
                // unwrap cannot fail.
                total_sum += number_word_value(clean_numbers[0]).unwrap() as f64;
            } else {
                if billion_index > -1 {
                    total_sum += seg(0, billion_index) as f64 * 1_000_000_000.0;
                }
                if million_index > -1 {
                    let m = if billion_index > -1 {
                        seg(billion_index + 1, million_index)
                    } else {
                        seg(0, million_index)
                    };
                    total_sum += m as f64 * 1_000_000.0;
                }
                if thousand_index > -1 {
                    let t = if million_index > -1 {
                        seg(million_index + 1, thousand_index)
                    } else if billion_index > -1 && million_index == -1 {
                        seg(billion_index + 1, thousand_index)
                    } else {
                        seg(0, thousand_index)
                    };
                    total_sum += t as f64 * 1000.0;
                }
                let len = clean_numbers.len() as i64;
                let hundreds = if thousand_index > -1 && thousand_index != len - 1 {
                    seg(thousand_index + 1, len)
                } else if million_index > -1 && million_index != len - 1 {
                    seg(million_index + 1, len)
                } else if billion_index > -1 && billion_index != len - 1 {
                    seg(billion_index + 1, len)
                } else if thousand_index == -1 && million_index == -1 && billion_index == -1 {
                    number_formation(&clean_numbers)
                } else {
                    0
                };
                total_sum += hundreds as f64;
            }
        }

        if !clean_decimal.is_empty()
            && let Some(d) = get_decimal_sum(&clean_decimal)
        {
            total_sum += d;
            is_float = true;
        }

        // Python keeps `total_sum` an int until a float decimal part is added.
        if is_float {
            Some(Number::Float(total_sum))
        } else {
            Some(Number::Int(total_sum as i64))
        }
    }
} // mod word_number

fn fix_sqrt(input: &str) -> String {
    static SQRT_WORD: LazyLock<Regex> = LazyLock::new(|| {
        crate::literal_regex::literal_regex(&format!(r"\\sqrt({}+)", pystr::WORD_CLASS))
    });
    SQRT_WORD.replace_all(input, "\\sqrt{$1}").into_owned()
}

fn fix_fracs(input: &str) -> String {
    let mut parts = input.split("\\frac");
    let mut output = parts.next().unwrap_or_default().to_string();
    for part in parts {
        output.push_str("\\frac");
        if part.starts_with('{') {
            output.push_str(part);
            continue;
        }
        let mut characters = part.char_indices();
        let Some((_, first)) = characters.next() else {
            return input.to_string();
        };
        let Some((second_offset, second)) = characters.next() else {
            return input.to_string();
        };
        let remainder_offset = second_offset + second.len_utf8();
        output.push('{');
        output.push(first);
        output.push('}');
        if second == '{' {
            output.push('{');
            output.push_str(&part[remainder_offset..]);
        } else {
            output.push('{');
            output.push(second);
            output.push('}');
            output.push_str(&part[remainder_offset..]);
        }
    }
    output
}

fn fix_simple_slash(input: &str) -> String {
    let Some((numerator, denominator)) = input.split_once('/') else {
        return input.to_string();
    };
    if denominator.contains('/') {
        return input.to_string();
    }
    // Normalize spelling without constraining Python's int() to Rust i128.
    // Arithmetic comparison still uses the separately bounded exact parser.
    let numerator_display = if numerator.contains("sqrt") {
        Some(numerator.to_string())
    } else {
        pystr::integer_spelling(numerator)
    };
    let denominator_display = if denominator.contains("sqrt") {
        Some(denominator.to_string())
    } else {
        pystr::integer_spelling(denominator)
    };
    match (numerator_display, denominator_display) {
        (Some(numerator), Some(denominator)) => format!("\\frac{{{numerator}}}{{{denominator}}}"),
        _ => input.to_string(),
    }
}

// Port of the reference `_stdlib_fallback_equal` and its helpers
// (`_stdlib_normalize`, `_to_fraction`), used by the oracle when the optional
// `sympy`/`latex2sympy2_extended` dependencies are absent. CPython's
// `fractions.Fraction` string grammar uses a lookahead assertion the `regex`
// crate cannot express, so fraction parsing is hand-written below instead of
// mirroring the Python `_RATIONAL_FORMAT` regex byte-for-byte.

static STDLIB_DFRAC_RE: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"\\(?:dfrac|tfrac)"));
static STDLIB_LEFT_RIGHT_RE: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"\\(?:left|right)"));
static STDLIB_SIMPLE_FRAC_RE: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"\\frac\{([^{}]+)\}\{([^{}]+)\}"));
static STDLIB_TEXT_WRAPPER_RE: LazyLock<Regex> = LazyLock::new(|| {
    crate::literal_regex::literal_regex(r"\\(?:text|mathrm|mathit|mathbf)\{([^{}]*)\}")
});
static STDLIB_TRAILING_PUNCT_RE: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"[.,;:!?]+$"));
static STDLIB_WHITESPACE_RE: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"[\s\x1c-\x1f]+"));

/// Port of the reference `_stdlib_normalize`. Lightweight LaTeX-aware
/// normalization applied only inside the stdlib-fallback comparison (not
/// reflected in the `grade()` reasoning's "stripped" value, which uses
/// `strip_math_string` instead).
fn stdlib_normalize(expr: &str) -> String {
    let mut s = pystr::strip(expr).to_string();
    s = STDLIB_TRAILING_PUNCT_RE.replace(&s, "").into_owned();
    if s.starts_with('$') && s.ends_with('$') && s.len() >= 2 {
        s = s[1..s.len() - 1].to_string();
    }
    s = STDLIB_LEFT_RIGHT_RE.replace_all(&s, "").into_owned();
    s = STDLIB_DFRAC_RE.replace_all(&s, "\\frac").into_owned();
    s = STDLIB_SIMPLE_FRAC_RE
        .replace_all(&s, "($1)/($2)")
        .into_owned();
    s = STDLIB_TEXT_WRAPPER_RE.replace_all(&s, "$1").into_owned();
    s = STDLIB_WHITESPACE_RE.replace_all(&s, "").into_owned();
    s
}

fn gcd(a: i128, b: i128) -> i128 {
    if b == 0 { a.max(1) } else { gcd(b, a % b) }
}

/// Reduces `num/den` to lowest terms with a positive denominator.
///
/// Every current caller guards `den == 0` before calling; a zero denominator
/// here would silently produce a zero-denominator "fraction" instead of
/// erroring, so this asserts the invariant for any future caller.
fn reduce_fraction(num: i128, den: i128) -> (i128, i128) {
    debug_assert!(den != 0, "reduce_fraction called with a zero denominator");
    if num == 0 {
        return (0, 1);
    }
    let divisor = gcd(num.abs(), den.abs());
    let (mut n, mut d) = (num / divisor, den / divisor);
    if d < 0 {
        n = -n;
        d = -d;
    }
    (n, d)
}

/// Parses supported ASCII ratios/decimals into a reduced `i128` pair.
/// Python `_to_fraction` accepts additional `Fraction(str)` grammar and precision
/// that remain unsupported here.
fn parse_fraction(s: &str) -> Option<(i128, i128)> {
    let s = pystr::ascii_decimal_spelling(pystr::strip(s));
    // Python Fraction allows underscores only between decimal digits. Validate
    // before removing them; malformed spellings must not become valid numbers.
    static RATIONAL: LazyLock<Regex> = LazyLock::new(|| {
        let digits = r"[0-9](?:_?[0-9])*";
        crate::literal_regex::literal_regex(&format!(
            r"^[+-]?(?:{digits}/[\t ]*{digits}|(?:{digits}(?:\.(?:{digits})?)?|\.{digits})(?:[eE][+-]?{digits})?)$"
        ))
    });
    if !RATIONAL.is_match(&s) {
        return None;
    }
    let s = s.replace('_', "");
    if let Some((num, den)) = s.split_once('/') {
        let n: i128 = num.parse().ok()?;
        let d: i128 = pystr::strip(den).parse().ok()?;
        if d == 0 {
            return None;
        }
        n.checked_abs()?;
        return Some(reduce_fraction(n, d));
    }
    parse_decimal(&s)
}

fn parse_decimal(s: &str) -> Option<(i128, i128)> {
    let (sign, rest): (i128, &str) = match s.as_bytes().first() {
        Some(b'+') => (1, &s[1..]),
        Some(b'-') => (-1, &s[1..]),
        _ => (1, s),
    };
    if rest.is_empty() {
        return None;
    }
    let (mantissa, exponent) = match rest.find(['e', 'E']) {
        Some(idx) => (&rest[..idx], Some(&rest[idx + 1..])),
        None => (rest, None),
    };
    let exp: i32 = match exponent {
        Some(e) if !e.is_empty() => e.parse().ok()?,
        Some(_) => return None,
        None => 0,
    };
    let (int_part, frac_part) = match mantissa.find('.') {
        Some(idx) => (&mantissa[..idx], &mantissa[idx + 1..]),
        None => (mantissa, ""),
    };
    if int_part.is_empty() && frac_part.is_empty() {
        return None;
    }
    if !int_part.chars().all(|c| c.is_ascii_digit())
        || !frac_part.chars().all(|c| c.is_ascii_digit())
    {
        return None;
    }
    let digits = format!("{int_part}{frac_part}");
    let value: i128 = if digits.is_empty() {
        0
    } else {
        digits.parse().ok()?
    };
    // `exp` is parsed from model-authored response text and can legitimately be
    // i32::MIN, so both the subtraction and the negation below must be checked
    // rather than relying on wrapping/panicking arithmetic.
    let net_exp = exp.checked_sub(frac_part.len() as i32)?;
    let (num, den) = if net_exp >= 0 {
        (value.checked_mul(10i128.checked_pow(net_exp as u32)?)?, 1)
    } else {
        (value, 10i128.checked_pow(net_exp.checked_neg()? as u32)?)
    };
    Some(reduce_fraction(sign * num, den))
}

/// Port of the reference `_to_fraction`: strips literal parens, then parses.
fn to_fraction(value: &str) -> Option<(i128, i128)> {
    if value.is_empty() {
        return None;
    }
    let cleaned: String = pystr::strip(value)
        .chars()
        .filter(|&c| c != '(' && c != ')')
        .collect();
    parse_fraction(&cleaned)
}

/// Port of the reference `_stdlib_fallback_equal`, retained for the named empty-
/// normalization decision in `MathGrader::grade`: normalize
/// both sides, compare as exact fractions when both parse as one, otherwise
/// fall back to normalized-string equality (empty strings never match).
fn stdlib_fallback_equal(prediction: &str, reference: &str) -> bool {
    let pred_norm = stdlib_normalize(prediction);
    let gold_norm = stdlib_normalize(reference);
    let pred_frac = to_fraction(&pred_norm);
    let gold_frac = to_fraction(&gold_norm);
    if let (Some(p), Some(g)) = (pred_frac, gold_frac) {
        return p == g;
    }
    pred_norm == gold_norm && !pred_norm.is_empty()
}

/// The comparison's tri-state verdict — equality proved, inequality
/// proved, or unprovable within the pinned model. Compositional: a proved
/// inequality is decisive and wins over an unsupported component.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Cmp {
    Equal,
    NotEqual,
    Unsupported,
}

impl Cmp {
    /// Conjunction over member verdicts (all pairs evaluated first): a proved
    /// inequality is decisive; otherwise any unsupported member leaves the
    /// aggregate unproved.
    fn all(members: impl IntoIterator<Item = Cmp>) -> Cmp {
        let mut unsupported = false;
        for member in members {
            match member {
                Cmp::NotEqual => return Cmp::NotEqual,
                Cmp::Unsupported => unsupported = true,
                Cmp::Equal => {}
            }
        }
        if unsupported {
            Cmp::Unsupported
        } else {
            Cmp::Equal
        }
    }
}

fn math_equal(prediction: &str, reference: &str, depth: usize) -> bool {
    math_verdict(prediction, reference, depth) == Cmp::Equal
}

/// `math_equal` as a compositional tri-state.
fn math_verdict(prediction: &str, reference: &str, depth: usize) -> Cmp {
    if depth > 5 {
        return Cmp::Unsupported;
    }
    // Borrowed unless the text actually carries a `{,}` group, so the recursive
    // comparisons below do not copy both operands on entry.
    let grouped_prediction = digit_grouping(prediction);
    let grouped_reference = digit_grouping(reference);
    let (prediction, reference) = (&*grouped_prediction, &*grouped_reference);
    if pystr::lower(pystr::strip(prediction)) == pystr::lower(pystr::strip(reference)) {
        return Cmp::Equal;
    }
    // Parentheses around a single A-E choice are answer notation, not
    // precedence. Preserve that adopted convention without erasing grouping
    // from arbitrary expressions.
    let choice = |text: &str| {
        let text = text
            .strip_prefix('(')
            .and_then(|text| text.strip_suffix(')'))
            .unwrap_or(text);
        (text.len() == 1)
            .then(|| text.as_bytes()[0].to_ascii_uppercase())
            .filter(|letter| matches!(*letter, b'A'..=b'E'))
    };
    if let (Some(left), Some(right)) = (choice(prediction), choice(reference))
        && left == right
    {
        return Cmp::Equal;
    }
    // The oracle uppercases the cleaned prediction first, then extracts the
    // last standalone A-E letter; case mappings follow CPython 3.13 (Unicode
    // 15.1), so a combining ypogegrammeni becomes a full iota that blocks the
    // word boundary instead of folding away.
    if let Some(reference_letter) = matches!(reference, "A" | "B" | "C" | "D" | "E")
        .then(|| reference.chars().next())
        .flatten()
    {
        let cleaned = prediction
            .trim_matches('\n')
            .trim_end_matches('.')
            .trim_end_matches('/')
            .trim_matches(' ')
            .trim_start_matches(':');
        let uppercased = pystr::upper(cleaned);
        if pystr::standalone_letters(&uppercased, 'E').last() == Some(reference_letter) {
            return Cmp::Equal;
        }
    }
    for prefix in [
        "(A)", "(B)", "(C)", "(D)", "(E)", "A.", "B.", "C.", "D.", "E.", "A)", "B)", "C)", "D)",
        "E)", "**A**", "**B**", "**C**", "**D**", "**E**", "A:", "B:", "C:", "D:", "E:",
    ] {
        if let Some(stripped) = prediction.strip_prefix(prefix)
            && math_verdict(pystr::strip(stripped), reference, depth + 1) == Cmp::Equal
        {
            return Cmp::Equal;
        }
    }
    // A union of intervals compares component by component, one to one and
    // order-free; a union never equals a single interval or value, and an
    // empty component is malformed (abstain).
    if prediction.contains("\\cup") || reference.contains("\\cup") {
        let left = prediction
            .split("\\cup")
            .map(pystr::strip)
            .collect::<Vec<_>>();
        let right = reference
            .split("\\cup")
            .map(pystr::strip)
            .collect::<Vec<_>>();
        // A union never equals a single interval or value; a malformed
        // (empty) component abstains rather than proving inequality.
        if left.len() < 2 || right.len() < 2 {
            return Cmp::NotEqual;
        }
        if left.iter().chain(&right).any(|item| item.is_empty()) {
            return Cmp::Unsupported;
        }
        return matched_one_to_one(&left, &right, depth);
    }
    // Both shape readings below are of the same unchanged text, so parse each
    // operand once instead of splitting and re-wrapping it twice.
    let prediction_container = container(prediction);
    let reference_container = container(reference);
    if let (Some(left), Some(right)) = (&prediction_container, &reference_container)
        && let Some(verdict) = containers_equal(left, right, depth)
    {
        return verdict;
    }
    // A set, interval, or tuple is never a single number or expression (an
    // equation such as `x=(1,2)` still reaches the assignment step below).
    if !prediction.contains('=')
        && !reference.contains('=')
        && prediction_container
            .as_ref()
            .is_some_and(|shape| shape.is_bracketed_group())
            != reference_container
                .as_ref()
                .is_some_and(|shape| shape.is_bracketed_group())
    {
        return Cmp::NotEqual;
    }
    if prediction.contains(',') && reference.contains(',') {
        let mut left = prediction.split(',').map(pystr::strip).collect::<Vec<_>>();
        let mut right = reference.split(',').map(pystr::strip).collect::<Vec<_>>();
        left.sort_unstable();
        right.sort_unstable();
        if left.len() == right.len() {
            // Evaluate every pair: a proved-unequal member is decisive even
            // when another member is unsupported.
            match Cmp::all(
                left.iter()
                    .zip(right.iter())
                    .map(|(left, right)| math_verdict(left, right, depth + 1)),
            ) {
                Cmp::Equal => return Cmp::Equal,
                verdict => return verdict,
            }
        }
    }
    if parse_number(prediction).is_some() && parse_number(reference).is_some() {
        // Refuse numeric spellings outside the checked scalar bound rather than
        // awarding equivalence after lossy conversion to f64.
        let (Some(exact_left), Some(exact_right)) =
            (bounded_numeric(prediction), bounded_numeric(reference))
        else {
            // A numeric spelling outside the checked bound is unprovable
            // within the model, not proved unequal.
            return Cmp::Unsupported;
        };
        // Two exact numbers (no decimal literal) are equal exactly. The
        // absolute tolerance applies only to a decimal literal, and it is
        // measured on the exact values, never after f64 rounding.
        let decimal = float_literal(prediction) || float_literal(reference);
        let hundred = scalar::Rational::new(100, 1);
        let numeric = [
            hundred.and_then(|hundred| exact_right.divide(hundred)),
            Some(exact_right),
            hundred.and_then(|hundred| exact_right.multiply(hundred)),
        ]
        .into_iter()
        .flatten()
        .any(|right| exact_close(exact_left, right, decimal));
        return if numeric { Cmp::Equal } else { Cmp::NotEqual };
    }
    if prediction.is_empty() {
        return Cmp::NotEqual;
    }
    if brace_paren_equal(prediction, reference) {
        return Cmp::Equal;
    }
    // Two equations in a variable compare as `lhs - rhs`; a closed numeric
    // equation (`1+1=2`, `3=3`) is a statement, never an equation to match.
    let has_variable = |text: &str| {
        let mut letters = false;
        let mut command = false;
        for c in text.chars() {
            command = c == '\\' || (command && c.is_ascii_alphabetic());
            letters |= !command && c.is_ascii_alphabetic();
        }
        letters
    };
    if let (Some((left_lhs, left_rhs)), Some((right_lhs, right_rhs))) =
        (single_equation(prediction), single_equation(reference))
        && has_variable(prediction)
        && has_variable(reference)
    {
        let left = format!("({left_lhs})-({left_rhs})");
        let right = format!("({right_lhs})-({right_rhs})");
        if expression_verdict(&left, &right) == Some(true) {
            return Cmp::Equal;
        }
    }
    // A short left side names the answer (`x=5`); a numeric one (`35=27`) is
    // a statement, not an answer.
    let names_answer = |lhs: &str| {
        let lhs = pystr::strip(lhs);
        lhs.chars().count() <= 2 && lhs.chars().next().is_some_and(char::is_alphabetic)
    };
    if let Some((lhs, rhs)) = single_equation(prediction)
        && names_answer(lhs)
        && !reference.contains('=')
    {
        return math_verdict(rhs, reference, depth + 1);
    }
    if let Some((lhs, rhs)) = single_equation(reference)
        && names_answer(lhs)
        && !prediction.contains('=')
    {
        return math_verdict(prediction, rhs, depth + 1);
    }
    match expression_verdict(prediction, reference) {
        Some(true) => Cmp::Equal,
        Some(false) => Cmp::NotEqual,
        None => Cmp::Unsupported,
    }
}

/// The exact value of a `parse_number` spelling (a percent is scaled by
/// 1/100), or `None` outside the checked scalar bound.
fn bounded_numeric(input: &str) -> Option<scalar::Rational> {
    let input = pystr::ascii_decimal_spelling(pystr::strip(input)).replace(',', "");
    let (input, percent) = match input.strip_suffix('%') {
        Some(value) => (value.strip_suffix('\\').unwrap_or(value), true),
        None => (input.as_str(), false),
    };
    let value = parse_fraction(input).and_then(|(n, d)| scalar::Rational::new(n, d))?;
    if percent {
        value.divide(scalar::Rational::new(100, 1)?)
    } else {
        Some(value)
    }
}

/// Whether the text spells a decimal (`0.5`, `1.5e3`): a floating-point
/// literal, the only operand the numeric tolerance applies to.
fn float_literal(text: &str) -> bool {
    text.contains('.') || EXPONENT_LITERAL.is_match(text)
}

fn parse_number(input: &str) -> Option<f64> {
    // Python float grammar includes Unicode decimal digits and valid underscore
    // separators; slash ratios/LaTeX must reach the symbolic branch instead.
    let input = pystr::ascii_decimal_spelling(pystr::strip(input)).replace(',', "");
    if input.contains('/') {
        return None;
    }
    let (input, percent) = if let Some(value) = input.strip_suffix('%') {
        (value.strip_suffix('\\').unwrap_or(value), true)
    } else {
        (input.as_str(), false)
    };
    parse_fraction(input)?;
    let number = input.replace('_', "").parse::<f64>().ok()?;
    Some(if percent { number / 100.0 } else { number })
}

/// `1{,}234` → `1234`, repeated for every exactly-three-digit group.
fn digit_grouping(text: &str) -> std::borrow::Cow<'_, str> {
    if !text.contains("{,}") {
        return std::borrow::Cow::Borrowed(text);
    }
    let mut grouped = text.to_string();
    while let std::borrow::Cow::Owned(next) = BRACE_GROUPING.replace_all(&grouped, "$1$2$3") {
        grouped = next;
    }
    std::borrow::Cow::Owned(grouped)
}

/// The top-level shape of a stripped math answer that holds several values.
#[derive(Debug)]
enum Container<'a> {
    /// `{a,b}` (a stripped `\{a,b\}`): members compare order-free.
    Set(Vec<&'a str>),
    /// `(a,b)`, `[a,b]`, `(a,b]`, `[a,b)`: an ordered tuple or an interval;
    /// the brackets (endpoint inclusion) are part of the value.
    Bracketed {
        open: char,
        close: char,
        items: Vec<&'a str>,
    },
    /// A bare comma list `a,b`.
    List(Vec<&'a str>),
}

impl Container<'_> {
    /// A set of several members, an interval, or a tuple.
    fn is_bracketed_group(&self) -> bool {
        match self {
            Self::Set(items) => items.len() >= 2,
            Self::Bracketed { .. } => true,
            Self::List(_) => false,
        }
    }
}

fn container(text: &str) -> Option<Container<'_>> {
    let text = pystr::strip(text);
    let open = text.chars().next()?;
    let close = text.chars().last()?;
    if text.len() >= 2 && wrapped_whole(text) {
        let inner = &text[open.len_utf8()..text.len() - close.len_utf8()];
        let items = split_top_level_commas(inner);
        if open == '{' && close == '}' {
            return Some(Container::Set(items));
        }
        if matches!(open, '(' | '[') && matches!(close, ')' | ']') && items.len() >= 2 {
            return Some(Container::Bracketed { open, close, items });
        }
        return None;
    }
    let items = split_top_level_commas(text);
    (items.len() >= 2).then_some(Container::List(items))
}

/// Whether the first opening bracket closes only at the last character.
fn wrapped_whole(text: &str) -> bool {
    if !text.starts_with(['(', '[', '{']) {
        return false;
    }
    let mut depth = 0i32;
    let last = text.char_indices().last().map_or(0, |(index, _)| index);
    for (index, c) in text.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            _ => {}
        }
        if depth <= 0 && index != last {
            return false;
        }
    }
    depth == 0
}

fn split_top_level_commas(text: &str) -> Vec<&str> {
    let mut items = Vec::new();
    let mut depth = 0i32;
    let mut start = 0;
    for (index, c) in text.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ',' if depth == 0 => {
                items.push(pystr::strip(&text[start..index]));
                start = index + 1;
            }
            _ => {}
        }
    }
    items.push(pystr::strip(&text[start..]));
    items
}

/// Component-count bound for bipartite matching: a union/set/pair-list with
/// more components than this is outside the pinned comparison model.
const MAX_MATCH_COMPONENTS: usize = 64;

/// Whether `left` and `right` pair up one to one, in any order: each member
/// is matched to a distinct equal member of the other side. Equality under
/// the decimal tolerance is not transitive, so a first-fit pairing can strand
/// a member that another pairing would match; this searches for a perfect
/// bipartite matching with augmenting paths (Kuhn's algorithm), which finds
/// one whenever one exists, whatever the member order.
fn matched_one_to_one(left: &[&str], right: &[&str], depth: usize) -> Cmp {
    if left.len() != right.len() {
        return Cmp::NotEqual;
    }
    // Bound the matching work BEFORE allocating the
    // N×N matrix and recursing — an oversized component list is outside the
    // pinned model (unproved), not silently quadratic.
    if left.len() > MAX_MATCH_COMPONENTS {
        return Cmp::Unsupported;
    }
    let verdicts: Vec<Vec<Cmp>> = left
        .iter()
        .map(|item| {
            right
                .iter()
                .map(|other| math_verdict(item, other, depth + 1))
                .collect()
        })
        .collect();
    let equal: Vec<Vec<bool>> = verdicts
        .iter()
        .map(|row| row.iter().map(|verdict| *verdict == Cmp::Equal).collect())
        .collect();
    let mut owner: Vec<Option<usize>> = vec![None; right.len()];
    if (0..left.len()).all(|item| augment(item, &equal, &mut owner, &mut vec![false; right.len()]))
    {
        return Cmp::Equal;
    }
    // No perfect matching over proved-equal pairs. The failure is proved
    // unequal only when no matching exists even counting UNSUPPORTED edges
    // as matchable (contention like `["x+x","x+x"]` vs
    // `["x+x","2x"]` — an unknown edge could complete the matching, so the
    // failure is unproved, not decisive). A member with only proved-unequal
    // candidates keeps the failure decisive.
    let feasible: Vec<Vec<bool>> = verdicts
        .iter()
        .map(|row| {
            row.iter()
                .map(|verdict| *verdict != Cmp::NotEqual)
                .collect()
        })
        .collect();
    let mut owner: Vec<Option<usize>> = vec![None; right.len()];
    if (0..left.len())
        .all(|item| augment(item, &feasible, &mut owner, &mut vec![false; right.len()]))
    {
        Cmp::Unsupported
    } else {
        Cmp::NotEqual
    }
}

/// One augmenting-path step of Kuhn's algorithm: match `item` to a free
/// equal member, or re-match that member's owner elsewhere to free it.
fn augment(
    item: usize,
    equal: &[Vec<bool>],
    owner: &mut [Option<usize>],
    seen: &mut [bool],
) -> bool {
    for index in 0..owner.len() {
        if equal[item][index] && !seen[index] {
            seen[index] = true;
            let current = owner[index];
            if current.is_none_or(|other| augment(other, equal, owner, seen)) {
                owner[index] = Some(item);
                return true;
            }
        }
    }
    false
}

/// Set, interval, and tuple equality: a set
/// never equals an interval or a tuple, bracket kinds and endpoint inclusion
/// must match, a parenthesized pair reads a bare list in order, and a set
/// reads one order-free. The degenerate closed interval `[a,a]` is `{a}`.
/// `None` leaves two bare lists to the oracle's sorted comparison.
fn containers_equal(left: &Container<'_>, right: &Container<'_>, depth: usize) -> Option<Cmp> {
    let ordered = |left: &[&str], right: &[&str]| {
        if left.len() != right.len() {
            return Cmp::NotEqual;
        }
        // Every pair evaluated: a proved-unequal member is decisive even when
        // another member is unsupported.
        Cmp::all(
            left.iter()
                .zip(right.iter())
                .map(|(left, right)| math_verdict(left, right, depth + 1)),
        )
    };
    let covers = |left: &[&str], right: &[&str]| {
        // The same pre-allocation bound as matched_one_to_one.
        if left.len() > MAX_MATCH_COMPONENTS || right.len() > MAX_MATCH_COMPONENTS {
            return Cmp::Unsupported;
        }
        let verdicts: Vec<Vec<Cmp>> = left
            .iter()
            .map(|item| {
                right
                    .iter()
                    .map(|other| math_verdict(item, other, depth + 1))
                    .collect()
            })
            .collect();
        if verdicts.iter().all(|row| row.contains(&Cmp::Equal)) {
            return Cmp::Equal;
        }
        // An uncovered member whose candidates were all proved unequal is a
        // DECISIVE failure regardless of other members; unproved only when
        // every uncovered member had an unknown candidate (convergence:
        // `{1,x+x}` vs `{2}` is proved unequal through `1`).
        let mut unproved = false;
        for row in &verdicts {
            if row.contains(&Cmp::Equal) {
                continue;
            }
            if row.contains(&Cmp::Unsupported) {
                unproved = true;
            } else {
                return Cmp::NotEqual;
            }
        }
        if unproved {
            Cmp::Unsupported
        } else {
            Cmp::NotEqual
        }
    };
    let degenerate = |open: char, close: char, items: &[&str], set: &[&str]| {
        if !(open == '[' && close == ']' && items.len() == 2 && set.len() == 1) {
            return Cmp::NotEqual;
        }
        Cmp::all([
            math_verdict(items[0], items[1], depth + 1),
            math_verdict(items[0], set[0], depth + 1),
        ])
    };
    Some(match (left, right) {
        // Bare lists of plain values keep the oracle's sorted comparison;
        // lists of bracketed members (`(2,2),(3,3)`) match whole members one
        // to one in any order, never by splitting inside a member.
        (Container::List(left), Container::List(right)) => {
            if !left
                .iter()
                .chain(right)
                .any(|item| item.starts_with(['(', '[', '{']))
            {
                return None;
            }
            matched_one_to_one(left, right, depth)
        }
        (Container::Set(left), Container::Set(right) | Container::List(right))
        | (Container::List(left), Container::Set(right)) => {
            Cmp::all([covers(left, right), covers(right, left)])
        }
        (Container::Set(set), Container::Bracketed { open, close, items })
        | (Container::Bracketed { open, close, items }, Container::Set(set)) => {
            degenerate(*open, *close, items, set)
        }
        (
            Container::Bracketed {
                open: left_open,
                close: left_close,
                items: left,
            },
            Container::Bracketed {
                open: right_open,
                close: right_close,
                items: right,
            },
        ) => {
            if left_open == right_open && left_close == right_close {
                ordered(left, right)
            } else {
                Cmp::NotEqual
            }
        }
        (Container::Bracketed { open, close, items }, Container::List(list))
        | (Container::List(list), Container::Bracketed { open, close, items }) => {
            if *open == '(' && *close == ')' {
                ordered(items, list)
            } else {
                Cmp::NotEqual
            }
        }
    })
}

fn brace_paren_equal(prediction: &str, reference: &str) -> bool {
    let mut prediction = pystr::strip(prediction);
    let mut reference = pystr::strip(reference);
    // Only one bracket pair wrapping the whole answer is trimmed: the outer
    // endpoints of `[4,12]\cup[14,18]` belong to different intervals.
    if wrapped_whole(prediction)
        && ((prediction.starts_with('[')
            && prediction.ends_with(']')
            && !reference.starts_with('('))
            || (prediction.starts_with('(')
                && prediction.ends_with(')')
                && !reference.starts_with('[')))
    {
        prediction = prediction.trim_matches(['[', ']', '(', ')']);
        reference = reference.trim_matches(['[', ']', '(', ')']);
    }
    // Strip only GROUPING braces here — parentheses
    // are precedence-semantic (`x*(x+1)` vs `x*x+1` must NOT compare equal),
    // and braces inside a `^{...}`/`_{...}` script group are semantic
    // (`x^{2+1}` vs `x^2+1` must NOT collapse to identical text). Whole-answer
    // wrapping was already trimmed above.
    let residual = |value: &str| {
        let mut out = String::with_capacity(value.len());
        let mut script_depth = 0_u32;
        let mut previous = None;
        for c in value.chars() {
            match c {
                // A brace opens a script group after `^`/`_`, and braces must
                // balance WITHIN the group — a nested `{` inside one is kept
                // and counted, so `x^{{2}+1}` never collapses to `x^{2}+1`.
                '{' if script_depth > 0 || matches!(previous, Some('^') | Some('_')) => {
                    script_depth += 1;
                    out.push(c);
                }
                '}' if script_depth > 0 => {
                    script_depth -= 1;
                    out.push(c);
                }
                '{' | '}' => {}
                _ => out.push(c),
            }
            previous = Some(c);
        }
        pystr::lower(&out)
    };
    residual(prediction) == residual(reference)
}

fn single_equation(input: &str) -> Option<(&str, &str)> {
    let (left, right) = input.split_once('=')?;
    (!right.contains('=')).then_some((left, right))
}

/// Exact equality, or, when a side spells a decimal, an absolute difference of
/// at most 1e-4 measured on the exact rational values.
fn exact_close(left: scalar::Rational, right: scalar::Rational, decimal: bool) -> bool {
    left == right
        || decimal
            && scalar::Rational::new(1, ABS_TOLERANCE_DENOMINATOR)
                .and_then(|tolerance| left.within(right, tolerance))
                .unwrap_or(false)
}

/// The oracle's `_sympy_parse`: `parse_expr` first, then latex2sympy. A
/// backslash, `×`, `÷`, or a braced superscript always fails `parse_expr`
/// (line continuation, invalid characters, `int ^ set`), so such text is read entirely with
/// latex2sympy semantics: `×`/`÷` are multiplication and division, `^` is
/// power, and `e` is Euler's number. In both modes `n!!` is the double
/// factorial (k marks are the k-fold multifactorial).
fn math_scalar(text: &str) -> Option<scalar::Rational> {
    let (expression, mode) = math_expression(text)?;
    scalar::evaluate(&expression, mode)
}

/// The evaluator text and parser semantics for one math operand, or `None`
/// for a Python set literal, a ratio chain, or a clock time. Digit grouping
/// (`1{,}234`) is already folded by `math_equal`.
fn math_expression(text: &str) -> Option<(String, scalar::Mode)> {
    // parse_expr rejects a backslash, `×`, `÷`, `⋅`, `−`, a ratio colon, or a
    // braced superscript, so the oracle reads such text with latex2sympy.
    if text.contains(['\\', '×', '÷', '⋅', '−', ':']) || text.contains("^{") {
        return Some((
            ratio_as_division(&latex_to_expression(text))?,
            scalar::Mode::LatexParse,
        ));
    }
    // Braces outside a superscript are Python set literals to parse_expr.
    if text.contains(['{', '}']) {
        return None;
    }
    Some((latex_to_expression(text), scalar::Mode::Math))
}

/// An ASCII word, optionally wrapped whole in one text-style command.
fn plain_word(text: &str) -> Option<&str> {
    let text = text.trim();
    let word = [
        "\\mathrm{",
        "\\text{",
        "\\textbf{",
        "\\mathbf{",
        "\\mathit{",
    ]
    .iter()
    .find_map(|command| text.strip_prefix(command)?.strip_suffix('}'))
    .unwrap_or(text);
    (word.len() > 1 && word.bytes().all(|b| b.is_ascii_alphabetic())).then_some(word)
}

/// An exact integer operand through the arbitrary-precision evaluator
/// (`2^{200}`, `34!`, `\frac{2^{200}}{2^{100}}`).
fn math_big_integer(text: &str) -> Option<BigInt> {
    let (expression, mode) = math_expression(text)?;
    bigint::evaluate(&expression, mode)
}

/// A single ratio colon as division (`20:4` is 5). A ratio chain (`1:2:3`)
/// is not one number, and a clock time (`3:15`, `12:30`, hours at most 24
/// and two-digit minutes below 60) is not a quotient: both abstain.
pub(super) fn ratio_as_division(expression: &str) -> Option<String> {
    let Some((left, right)) = expression.split_once(':') else {
        return Some(expression.to_string());
    };
    if right.contains(':') {
        return None;
    }
    let (left, right) = (left.trim(), right.trim());
    let digits = |text: &str| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit());
    let clock = digits(left)
        && left.len() <= 2
        && left.parse::<u32>().is_ok_and(|hours| hours <= 24)
        && digits(right)
        && right.len() == 2
        && right.parse::<u32>().is_ok_and(|minutes| minutes < 60);
    (!clock).then(|| expression.replacen(':', "/", 1))
}

/// The terminal comparison is a tri-state — `Some` proves equal or
/// unequal within the pinned model, `None` is an unsupported symbolic form
/// (abstained, not disproved). The verdict must mark the difference.
fn expression_verdict(left: &str, right: &str) -> Option<bool> {
    let decimal = float_literal(left) || float_literal(right);
    if let (Some(left), Some(right)) = (math_scalar(left), math_scalar(right)) {
        // Exact values are equal only exactly; the tolerance credits a
        // decimal approximation, never two unequal exact numbers.
        return Some(exact_close(left, right, decimal));
    }
    if let (Some(left), Some(right)) = (math_big_integer(left), math_big_integer(right)) {
        return Some(left == right);
    }
    // A word in a text-style wrapper is that word (`\mathrm{yes}` is `yes`).
    if let (Some(left), Some(right)) = (plain_word(left), plain_word(right)) {
        return Some(left == right);
    }
    // Exact algebraic equivalence (polynomial, rational-function, and radical
    // identities) over the bounded symbolic fragment. `None` leaves the
    // operand outside the fragment, which abstains rather than guessing.
    if let Some(verdict) = super::symbolic::equivalent(left, right) {
        return Some(verdict);
    }
    // The oracle's `str(a) == str(b)` compares parsed SymPy forms, which this
    // evaluator cannot render; normalized spellings that collapse distinct
    // parses (`\ln 2` vs `ln2`) must not match. Identical inputs already
    // matched by the leading string-equality step, so abstain here.
    None
}

/// Render LaTeX into the scalar evaluator's syntax. Superscripts stay `^`
/// (braced exponents become parenthesized groups); the evaluator's mode gives
/// `^` its owner's meaning. A raw `^(` is not a LaTeX superscript, so it is
/// poisoned rather than read as a braced group.
pub(super) fn latex_to_expression(input: &str) -> String {
    let mut value = String::with_capacity(input.len());
    let mut characters = input.chars().peekable();
    while let Some(c) = characters.next() {
        value.push(c);
        if c == '^' {
            let mut spaces = String::new();
            while let Some(&next) = characters.peek().filter(|next| next.is_whitespace()) {
                spaces.push(next);
                characters.next();
            }
            if characters.peek() == Some(&'(') {
                value.push('?');
            }
            value.push_str(&spaces);
        }
    }
    for _ in 0..16 {
        let mut expanded_fraction = value.clone();
        for fraction in ["\\frac", "\\dfrac", "\\tfrac"] {
            expanded_fraction = expand_command(&expanded_fraction, fraction, |parts| {
                format!("(({})/({}))", parts[0], parts[1])
            });
        }
        let expanded_sqrt = expand_command(&expanded_fraction, "\\sqrt", |parts| {
            if parts.len() == 2 {
                // SymPy `root(arg, n)`: value first, index second.
                format!("root({},{})", parts[0], parts[1])
            } else {
                format!("sqrt({})", parts[0])
            }
        });
        if expanded_sqrt == value {
            break;
        }
        value = expanded_sqrt;
    }
    for command in [
        "\\operatorname",
        "\\mathrm",
        "\\mathit",
        "\\mathbf",
        "\\textbf",
        "\\text",
    ] {
        value = expand_command(&value, command, |parts| parts[0].clone());
    }
    value = value
        .replace("\\cdot", "*")
        .replace("\\times", "*")
        .replace("\\div", "/")
        .replace('×', "*")
        .replace('÷', "/")
        .replace('⋅', "*")
        .replace('−', "-")
        .replace("\\left", "")
        .replace("\\right", "")
        .replace("\\!", "")
        .replace("\\,", " ")
        .replace("\\;", " ")
        .replace("\\:", " ")
        .replace("\\ ", " ")
        .replace("\\pi", "pi")
        .replace("\\sin", "sin")
        .replace("\\cos", "cos")
        .replace("\\tan", "tan")
        .replace("\\arcsin", "asin")
        .replace("\\arccos", "acos")
        .replace("\\arctan", "atan")
        .replace("\\ln", "ln")
        .replace("\\log", "log")
        .replace("\\exp", "exp")
        .replace("^{\\circ}", "")
        .replace("^\\circ", "")
        .replace('{', "(")
        .replace('}', ")");
    // Remaining alphabetic commands cannot be evaluated as closed scalars;
    // their non-identical forms conservatively abstain.
    let mut output = String::with_capacity(value.len());
    let mut characters = value.chars().peekable();
    while let Some(character) = characters.next() {
        if character == '\\'
            && characters
                .peek()
                .is_some_and(|next| next.is_ascii_alphabetic())
        {
            continue;
        }
        output.push(character);
    }
    output
}

fn expand_command(input: &str, command: &str, render: impl Fn(&[String]) -> String) -> String {
    let arity = if matches!(command, "\\frac" | "\\dfrac" | "\\tfrac") {
        2
    } else {
        1
    };
    let mut output = String::new();
    let mut cursor = 0;
    while let Some(relative) = input[cursor..].find(command) {
        let start = cursor + relative;
        output.push_str(&input[cursor..start]);
        let mut part_start = start + command.len();
        let mut root_index = None;
        if command == "\\sqrt"
            && input.as_bytes().get(part_start) == Some(&b'[')
            && let Some(end) = input[part_start + 1..].find(']')
        {
            root_index = Some(input[part_start + 1..part_start + 1 + end].to_string());
            part_start += end + 2;
        }
        let mut parts = Vec::with_capacity(arity);
        let mut valid = true;
        for _ in 0..arity {
            // LaTeX allows whitespace before a braced argument: `\frac {1} {2}`.
            let rest = &input[part_start..];
            let spaced = part_start + rest.len() - rest.trim_start().len();
            if input.as_bytes().get(spaced) == Some(&b'{') {
                part_start = spaced;
            }
            if input.as_bytes().get(part_start) != Some(&b'{') {
                // Braceless LaTeX argument (fraction variants only): a single
                // command or character token after optional whitespace, e.g.
                // `\dfrac43` or `\frac 59` = `\frac{4}{3}` / `\frac{5}{9}`.
                if arity != 2 {
                    valid = false;
                    break;
                }
                let rest = &input[part_start..];
                let skipped = rest.len() - rest.trim_start().len();
                let rest = rest.trim_start();
                let token_len = if let Some(command) = rest.strip_prefix('\\') {
                    command
                        .find(|c: char| !c.is_ascii_alphabetic())
                        .map_or(rest.len(), |index| index + 1)
                } else {
                    rest.chars().next().map_or(0, char::len_utf8)
                };
                if token_len == 0 {
                    valid = false;
                    break;
                }
                parts.push(rest[..token_len].to_string());
                part_start += skipped + token_len;
                continue;
            }
            let content_start = part_start + 1;
            let Some(end) = matching_brace_end(input, content_start) else {
                valid = false;
                break;
            };
            parts.push(input[content_start..end].to_string());
            part_start = end + 1;
        }
        if !valid {
            output.push_str(command);
            cursor = start + command.len();
            continue;
        }
        if let Some(index) = root_index {
            parts.push(index);
        }
        let rendered = render(&parts);
        if arity == 2 {
            let trimmed_len = output.trim_end().len();
            let digits_start = output[..trimmed_len]
                .char_indices()
                .rev()
                .find(|(_, c)| !c.is_ascii_digit())
                .map_or(0, |(index, c)| index + c.len_utf8());
            let integer = output[digits_start..trimmed_len].to_string();
            if integer.is_empty() {
                output.push_str(&rendered);
            } else {
                let reading = adjacent_fraction_reading(
                    &output[..digits_start],
                    &parts,
                    &input[part_start..],
                );
                output.truncate(digits_start);
                match reading {
                    // `137 \frac{1}{2}` = 137.5.
                    Adjacency::Mixed => output.push_str(&format!("({integer}+{rendered})")),
                    Adjacency::Product => output.push_str(&format!("{integer}*{rendered}")),
                    // An unverified reading never evaluates.
                    Adjacency::Unknown => output.push_str(&format!("{integer}?{rendered}")),
                }
            }
        } else {
            output.push_str(&rendered);
        }
        cursor = part_start;
    }
    output.push_str(&input[cursor..]);
    output
}

/// How latex2sympy reads an integer written directly before a fraction.
enum Adjacency {
    Mixed,
    Product,
    Unknown,
}

/// latex2sympy reads `2\frac{1}{2}` as the mixed number 5/2 only for a whole
/// number before an integer fraction with nothing binding tighter after it;
/// a power, factorial, letter, or second fraction after it (or a decimal or
/// exponent before it) makes it a product (`2\frac{1}{2}^2` = 2·(1/2)²).
/// Contexts outside the verified oracle probes are unknown.
fn adjacent_fraction_reading(before: &str, parts: &[String], after: &str) -> Adjacency {
    let previous = before.chars().next_back();
    if matches!(previous, Some('.' | '^')) {
        return Adjacency::Product;
    }
    let whole_context = match previous {
        None => true,
        Some(c) if c.is_whitespace() => true,
        Some('+' | '-' | '*' | '/' | '(' | '[' | '=' | ',') => true,
        Some(_) => before.ends_with("\\cdot") || before.ends_with("\\times"),
    };
    if !whole_context {
        return Adjacency::Unknown;
    }
    let numeric = |part: &str| {
        let part = part.trim();
        !part.is_empty()
            && part
                .chars()
                .all(|c| c.is_ascii_digit() || matches!(c, '.' | '-'))
    };
    if !parts.iter().all(|part| numeric(part)) {
        return Adjacency::Unknown;
    }
    let integer_fraction = parts
        .iter()
        .all(|part| part.trim().chars().all(|c| c.is_ascii_digit()));
    if !integer_fraction {
        return Adjacency::Product;
    }
    let after = after.trim_start();
    if after.starts_with(['^', '!'])
        || after.starts_with(|c: char| c.is_ascii_alphabetic())
        || ["\\frac", "\\dfrac", "\\tfrac"]
            .iter()
            .any(|command| after.starts_with(command))
    {
        return Adjacency::Product;
    }
    if after.is_empty()
        || after.starts_with(['+', '-', ')', ']', ',', '='])
        || after.starts_with("\\cdot")
        || after.starts_with("\\times")
    {
        return Adjacency::Mixed;
    }
    Adjacency::Unknown
}

fn matching_brace_end(input: &str, content_start: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (relative, character) in input[content_start..].char_indices() {
        match character {
            '{' => depth += 1,
            '}' if depth == 0 => return Some(content_start + relative),
            '}' => depth -= 1,
            _ => {}
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::word_number::convert_word_number;
    use super::*;

    #[test]
    fn fraction_adjacency_and_latex_fallback_follow_latex2sympy() {
        // Mixed numbers only where latex2sympy reads them; a power after the
        // fraction makes a product (2·(1/2)² = 1/2), never (5/2)².
        for (left, right, equal) in [
            ("2\\frac{1}{2}", "2.5", true),
            ("-2\\frac{1}{2}", "-2.5", true),
            ("3\\cdot2\\frac{1}{2}", "7.5", true),
            ("2\\frac{1}{2}\\cdot2", "5", true),
            ("2\\frac{1}{2}^2", "0.5", true),
            ("2\\frac{1}{2}^2", "6.25", false),
            ("2.5\\frac{1}{2}", "1.25", true),
            ("2^2\\frac{1}{2}", "2", true),
            // ×/÷ always fail parse_expr; latex2sympy multiplies, divides,
            // and reads ^ as power.
            ("2×3", "6", true),
            ("6÷3", "2", true),
            ("2×3^2", "18", true),
            ("2×3", "5", false),
            ("27\\div100", "0.27", true),
            ("6 \\div 2 \\times 3", "9", true),
            // Adjudicated readings: multifactorials, exact integers
            // beyond i128, ratio colons, brace digit grouping, Unicode
            // operators, bold numbers, and wrapped words.
            ("3!!!", "3", true),
            ("3!!", "720", false),
            (
                "2^{200}",
                "1606938044258990275541962092341162602522202993782792835301376",
                true,
            ),
            (
                "2^{200}",
                "1606938044258990275541962092341162602522202993782792835301377",
                false,
            ),
            ("20:4", "5", true),
            ("\\textbf{5}", "5", true),
            ("−5", "-5", true),
            ("2⋅3", "6", true),
            ("\\mathrm{yes}", "yes", true),
            ("\\mathrm{yes}", "no", false),
            // Collapsed spellings of distinct parses never match.
            ("\\ln 2", "ln2", false),
            ("\\operatorname{yes}", "yes", false),
        ] {
            assert_eq!(
                expression_verdict(left, right).unwrap_or(false),
                equal,
                "{left} vs {right}"
            );
        }
    }

    #[test]
    fn exponent_literals_use_decimal_tolerance_without_relaxing_the_bound() {
        assert_eq!(math_verdict("1e-5", "0e0", 0), Cmp::Equal);
        assert_eq!(math_verdict("1E-5", "0", 0), Cmp::Equal);
        assert_eq!(math_verdict("1e-3", "0e0", 0), Cmp::NotEqual);
        assert_eq!(math_verdict("0.00001", "0", 0), Cmp::Equal);
    }

    #[test]
    fn command_and_identifier_letters_are_not_exponent_syntax() {
        for literal in ["1e-5", "0e0", "1E-5", ".5e3", "1_000e3", "{2e5}"] {
            assert!(float_literal(literal), "{literal} is a decimal literal");
        }
        for exact in [
            r"\operatorname{33334}/100000",
            "1/3",
            "x2e5",
            "2e",
            r"e^{2}",
            r"\exp{3}",
        ] {
            assert!(!float_literal(exact), "{exact} has no decimal literal");
        }
        // An exact ratio inside a command must not gain decimal tolerance.
        assert_eq!(
            math_verdict(r"\operatorname{33334}/100000", "1/3", 0),
            Cmp::NotEqual
        );
    }

    #[test]
    fn containers_ratios_grouping_and_exact_integers_follow_the_mathematics() {
        let grader = MathGrader::new();
        for (left, right, equal) in [
            // A set is never an interval or a tuple; brackets and endpoint
            // inclusion are part of the value; [a,a] is {a}.
            ("\\{1,2\\}", "(1,2)", false),
            ("(2,5)", "\\{2,5\\}", false),
            ("[1,2]", "\\{1,2\\}", false),
            ("[6,9]", "[6,9)", false),
            ("(2,6)", "(2,6]", false),
            ("(3,4)", "(3,4]", false),
            ("(-\\infty,3)", "(-\\infty,3]", false),
            ("[3,3]", "\\{3\\}", true),
            ("[3,3]", "(3,3)", false),
            ("\\{1,2\\}", "\\{2,1\\}", true),
            ("\\{1,2\\}", "2,1", true),
            ("(1,2)", "1,2", true),
            ("(13,6)", "6,13", false),
            ("[7,11]", "7,11", false),
            ("(-\\infty, 0]", "(-\\infty,0]", true),
            ("[2,5]", "2", false),
            // A ratio colon is division for exactly two terms, never a chain
            // or a clock time.
            ("20:4", "5", true),
            ("1:2:3", "\\frac{1}{6}", false),
            ("1:2:3", "2:3:4", false),
            ("6:3:2", "1", false),
            ("4:60", "2:30", false),
            ("3:15 \\text{ PM}", "0.2", false),
            // Digit grouping is exactly three digits.
            ("369{,}444", "369444", true),
            ("1{,}234{,}567", "1234567", true),
            ("1{,}234,567", "1234567", true),
            ("1{,}2345", "12345", false),
            ("1{,}234{,}5678", "12345678", false),
            // Exact numbers compare exactly; tolerance is for decimals.
            ("2^{100}", "1267650600228229401496703205377", false),
            ("2^{100}", "1267650600228229401496703205376", true),
            ("25!", "15511210043330985984000001", false),
            ("25!", "15511210043330985984000000", true),
            (
                "1267650600228229401496703205376",
                "1267650600228229401496703205377",
                false,
            ),
            ("10^{30}+1", "1000000000000000000000000000000", false),
            ("53!!", "157952079428395476360490147277859376", false),
            (
                "\\frac{2^{200}}{2^{100}}",
                "1267650600228229401496703205376",
                true,
            ),
            ("2^{128}/2", "170141183460469231731687303715884105728", true),
            ("1^{10^{30}}", "1", true),
            ("0.3333", "\\frac{1}{3}", true),
            ("0.333", "\\frac{1}{3}", false),
            // The decimal tolerance is measured on exact values, not f64.
            ("91346404156164541.5", "91346404156164541", false),
            ("91346404156164541.00001", "91346404156164541", true),
            // Unions compare component by component.
            ("[4,12]\\cup[14,18]", "[4,12]\\cup[14,18)", false),
            ("(23,26)\\cup(28,32)", "(23,26)\\cup(28,32]", false),
            ("[4,12]\\cup[14,18]", "[14,18]\\cup[4,12]", true),
            ("[4,12]\\cup[14,18]", "[4,18]", false),
            // An empty component is malformed; components match one to one.
            ("[4,12]\\cup", "\\cup[4,12]", false),
            ("[1,2]\\cup\\cup[3,4]", "[1,2]\\cup[3,4]\\cup", false),
            (
                "[1,2]\\cup[1,2]\\cup[3,4]",
                "[1,2]\\cup[3,4]\\cup[3,4]",
                false,
            ),
            // Lists of bracketed members match whole members one to one.
            ("(2,2),(3,3)", "(2,3),(3,2)", false),
            ("(8,16),(18,22)", "(8,22),(18,16)", false),
            ("(10,14),(6,8)", "(6,8),(10,14)", true),
            ("(1,2),(1,2),(3,4)", "(1,2),(3,4),(3,4)", false),
            ("(1,2),(3,4),(1,2)", "(1,2),(1,2),(3,4)", true),
            // Matching is a bipartite search, not first fit: under the
            // decimal tolerance the member order never decides the verdict.
            ("(0.0000,1),(0.00015,1)", "(0.000075,1),(0,1)", true),
            ("(0.00015,1),(0.0000,1)", "(0.000075,1),(0,1)", true),
            ("(0.0000,1),(0.00025,1)", "(0.000075,1),(0,1)", false),
            // A short left side names the answer only when it starts with a
            // letter: `√9=4` is a false statement, `x=4` an assignment.
            ("√9=4", "4", false),
            ("x=4", "4", true),
        ] {
            assert_eq!(grader.equivalent(left, right), equal, "{left} vs {right}");
        }
    }

    #[test]
    fn balanced_box_and_latex_expression_equivalence() {
        assert_eq!(
            extract_last_boxed("x \\boxed{1} then \\boxed{\\frac{1}{2}}"),
            Some("\\frac{1}{2}".to_string())
        );
        let grader = MathGrader::new();
        assert!(grader.equivalent("\\frac{1}{2}", "0.5"));
        // Exact algebraic identities are proved by the bounded symbolic fragment;
        // transcendental identities stay outside it and abstain.
        assert!(grader.equivalent("\\sqrt{2}", "2^{1/2}"));
        assert!(grader.equivalent("(x+1)^2", "x^2+2x+1"));
        assert!(grader.equivalent("x+x", "2x"));
        assert!(grader.equivalent("2(x+1)", "2x+2"));
        assert!(grader.equivalent("\\sqrt[3]{8}", "2"));
        assert!(grader.equivalent("\\sqrt[4]{16}", "2"));
        assert!(!grader.equivalent("x^2", "x^3"));
        assert!(!grader.equivalent("24", "25"));
    }

    #[tokio::test]
    async fn parenthesized_choice_golds_keep_the_adopted_convention() {
        let grader = MathGrader::new();
        for letter in ['A', 'B', 'C', 'D', 'E'] {
            for response in [
                format!("\\boxed{{{letter}}}"),
                format!("\\boxed{{\\text{{{letter}}}}}"),
            ] {
                let result = grader
                    .grade(&response, &format!("\\text{{({letter})}}"))
                    .await
                    .unwrap();
                assert!(result.correct, "{response}");
                assert!(!result.reasoning.unwrap().contains("unsupported"));
            }
        }
        assert!(
            !grader
                .grade("\\boxed{A}", "\\text{(B)}")
                .await
                .unwrap()
                .correct
        );
        assert!(!grader.equivalent("x*(x+1)", "x*x+1"));
        assert!(!grader.equivalent("x^{2+1}", "x^2+1"));
    }

    /// Direct seam pins — the grouping residual must not
    /// collapse script-group braces, and a failed matching is only unproved
    /// when an unmatched member had an unsupported candidate.
    #[test]
    fn residual_keeps_script_group_braces() {
        assert!(!brace_paren_equal("x^{2+1}", "x^2+1"));
        // Nested braces inside a script group must balance within it.
        assert!(!brace_paren_equal("x^{{2}+1}", "x^{2}+1"));
        // Purely grouping braces still collapse for comparison.
        assert!(brace_paren_equal("\\frac{1}{2}", "\\frac12"));
    }

    #[test]
    fn failed_matching_is_unproved_only_for_unsupported_candidates() {
        // Contention among equal pairs: proved unequal, not unproved.
        assert_eq!(
            matched_one_to_one(&["{1}", "{1}"], &["{1}", "{2}"], 0),
            Cmp::NotEqual
        );
        // An unmatched member with an unsupported candidate: unproved.
        assert_eq!(
            matched_one_to_one(&["\\sin x", "1"], &["1", "2"], 0),
            Cmp::Unsupported
        );
        // Contention: unknown edges could complete the matching, so
        // the failure is unproved, NOT a proved inequality.
        assert_eq!(
            matched_one_to_one(&["\\sin x", "\\cos x"], &["\\sin x", "2x"], 0),
            Cmp::Unsupported
        );
        // A member with only proved-unequal candidates: decisive.
        assert_eq!(
            matched_one_to_one(&["{1}", "{3}"], &["{1}", "{2}"], 0),
            Cmp::NotEqual
        );
        // Set cover: a decisively-uncovered member wins over an unrelated
        // unknown candidate (the reviewers' `{1,x+x}` vs `{2}` case).
        assert_eq!(math_verdict("{1,x+x}", "{2}", 0), Cmp::NotEqual);
        // And unproved only when every uncovered member is unprovable.
        assert_eq!(
            math_verdict("{\\sin x,\\cos x}", "{2}", 0),
            Cmp::Unsupported
        );
    }

    /// An abstained (unsupported) comparison is user-visible in the
    /// verdict — never indistinguishable from a proved-wrong answer.
    #[tokio::test]
    async fn unsupported_symbolic_comparisons_are_marked_in_the_verdict() {
        let grader = MathGrader::new();
        // The witness classes outside the bounded algebraic fragment abstain and
        // SAY so: transcendental identities and function calls.
        for (prediction, gold) in [
            ("\\boxed{\\sin^2x+\\cos^2x}", "1"),
            ("\\boxed{\\lne}", "1"),
            ("\\boxed{e^{i\\pi}}", "-1"),
        ] {
            let result = grader.grade(prediction, gold).await.unwrap();
            assert!(!result.correct, "{prediction} vs {gold}");
            assert!(!result.unparsed, "{prediction} vs {gold}");
            assert_eq!(result.confidence, Some(0.0));
            let reasoning = result.reasoning.unwrap();
            assert!(
                reasoning.contains("unsupported: outside the pinned comparison model"),
                "{prediction} vs {gold}: {reasoning}"
            );
        }
        // A proved-unequal supported comparison carries no abstention marker.
        // (Reviewer counterexample: contention among equal pairs is a PROVED
        // inequality, not an unsupported comparison.)
        let result = grader
            .grade("\\boxed{[1,1]\\cup[2,2]}", "[1,1]\\cup[3,3]")
            .await
            .unwrap();
        assert!(!result.correct);
        let reasoning = result.reasoning.unwrap();
        assert!(
            !reasoning.contains("unsupported"),
            "proved-unequal union must not be marked unsupported: {reasoning}"
        );
        // An oversized SET (covers path) abstains marked, same as the
        // matching path. Reversed member order: equal meaning, but the
        // string-equality shortcut must not decide it first.
        let forward: String = (1..=70)
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let reversed: String = (1..=70)
            .rev()
            .map(|n| n.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let result = grader
            .grade(
                &format!("\\boxed{{{{{forward}}}}}"),
                &format!("{{{reversed}}}"),
            )
            .await
            .unwrap();
        assert!(!result.correct);
        let reasoning = result.reasoning.unwrap();
        assert!(
            reasoning.contains("unsupported: outside the pinned comparison model"),
            "oversized set abstains marked: {reasoning}"
        );
        let result = grader.grade("\\boxed{24}", "25").await.unwrap();
        assert!(!result.correct);
        let reasoning = result.reasoning.unwrap();
        assert!(reasoning.contains("match=False"), "{reasoning}");
        assert!(!reasoning.contains("unsupported"), "{reasoning}");
        // A supported equal pair still credits, marker-free.
        let result = grader.grade("\\boxed{\\frac{1}{2}}", "0.5").await.unwrap();
        assert!(result.correct, "{}", result.reasoning.unwrap());

        // Negative controls: grouping normalization must not
        // credit precedence-different expressions, and oversized matchings
        // abstain (marked) instead of allocating an unbounded matrix.
        // Braces inside a script group are semantic — `x^{2+1}` is
        // NOT `x^2+1` — while LaTeX grouping braces still collapse.
        let result = grader.grade("\\boxed{x^{2+1}}", "x^2+1").await.unwrap();
        assert!(
            !result.correct,
            "script-group braces are semantic: {}",
            result.reasoning.unwrap()
        );
        let result = grader.grade("\\boxed{x*(x+1)}", "x*x+1").await.unwrap();
        assert!(!result.correct, "grouping normalization must not credit");
        let reasoning = result.reasoning.unwrap();
        assert!(
            !reasoning.contains("unsupported"),
            "an algebraic pair is proved unequal, not abstained: {reasoning}"
        );
        let oversized: String = (1..=100)
            .map(|n| format!("[{n},{n}]"))
            .collect::<Vec<_>>()
            .join("\\cup");
        // Reversed order: equal meaning, different spelling (string equality
        // must not short-circuit the matching bound).
        let gold: String = (1..=100)
            .rev()
            .map(|n| format!("[{n},{n}]"))
            .collect::<Vec<_>>()
            .join("\\cup");
        let result = grader
            .grade(&format!("\\\\boxed{{{oversized}}}"), &gold)
            .await
            .unwrap();
        assert!(!result.correct, "oversized matching must not run");
        let reasoning = result.reasoning.unwrap();
        assert!(
            reasoning.contains("unsupported: outside the pinned comparison model"),
            "oversized matching abstains marked: {reasoning}"
        );
        // A closed beyond-i128 integer pair proves equal via bigint (no marker).
        let result = grader
            .grade(
                "\\boxed{340282366920938463463374607431768211456}",
                "340282366920938463463374607431768211456",
            )
            .await
            .unwrap();
        assert!(result.correct, "{}", result.reasoning.unwrap());
        // The beyond-i128 ratio witness (2^128/2) also proves equal through
        // bigint — parity with the oracle on that class, no marker.
        let result = grader
            .grade(
                "\\boxed{340282366920938463463374607431768211456/2}",
                "170141183460469231731687303715884105728",
            )
            .await
            .unwrap();
        assert!(result.correct);
        let reasoning = result.reasoning.unwrap();
        assert!(!reasoning.contains("unsupported"), "{reasoning}");
    }

    /// Replays the symbolic-comparison corpus captured from the pinned oracle.
    ///
    /// `tests/gold/oracle_math_symbolic.json` records `MathGrader.grade` output
    /// from the oracle revision's own `math.py`
    /// (sha256 `7cbedcb24627a512fdb884e79fa74a00d3d5289d7dadffc9e5f98a8c77524778`)
    /// executed with sympy 1.14.0 and latex2sympy2-extended 1.0.6.
    #[tokio::test]
    async fn symbolic_corpus_verdicts_match_the_pinned_oracle() {
        const CORPUS: &str =
            include_str!("../../../../tests/accuracy_graders/gold/oracle_math_symbolic.json");
        // Rows the oracle credits that the bounded fragment deliberately withholds
        // credit on. Each is marked `unsupported` in the reasoning, never silently
        // scored wrong, and none of them can award credit.
        const WITHHELD: &[&str] = &[
            // Transcendental simplification, which this crate does not implement.
            "trig-pythagorean",
            "log-identity",
            // A closed XOR sub-expression inside parentheses: `parse_expr`
            // evaluates it before the surrounding `+`, so the oracle reads
            // `6+x`. The fragment abstains rather than implement XOR.
            "paren-xor-plus-variable-xor-gold",
            // A single uppercase letter applied to arguments is a SymPy namespace
            // name (`N` is the numeric evaluator), not a free symbol.
            "sympy-N-call",
        ];
        let corpus: serde_json::Value = serde_json::from_str(CORPUS).expect("valid corpus");
        let grader = MathGrader::new();
        let mut compared = 0;
        for case in corpus["cases"].as_array().expect("cases") {
            let id = case["id"].as_str().expect("id");
            let response = case["response"].as_str().expect("response");
            let ground_truth = case["ground_truth"].as_str().expect("ground_truth");
            let expected = case["result"]["correct"].as_bool().expect("correct");
            let unparsed = case["result"]["unparsed"].as_bool().expect("unparsed");
            let result = grader.grade(response, ground_truth).await.expect("grade");
            if WITHHELD.contains(&id) {
                assert!(!result.correct, "{id}: this class must withhold credit");
                assert!(
                    result
                        .reasoning
                        .as_deref()
                        .is_some_and(|reasoning| reasoning
                            .contains("unsupported: outside the pinned comparison model")),
                    "{id}: abstention must be marked: {:?}",
                    result.reasoning
                );
                continue;
            }
            assert_eq!(
                result.correct, expected,
                "{id}: {response} vs {ground_truth}"
            );
            assert_eq!(result.unparsed, unparsed, "{id}: unparsed flag");
            compared += 1;
        }
        assert_eq!(compared, 46, "every non-withheld corpus row is replayed");
    }

    #[test]
    fn simple_slash_fraction_strips_leading_zeros() {
        // The reference `_fix_a_slash_b` parses integer sides with `int()`;
        // sides containing `sqrt` retain their original spelling.
        for (input, expected) in [
            ("007/2", "\\frac{7}{2}"),
            ("7/007", "\\frac{7}{7}"),
            ("sqrt007/2", "\\frac{sqrt007}{2}"),
        ] {
            assert_eq!(strip_math_string(input), expected, "input {input:?}");
        }
    }

    #[test]
    fn strip_string_matches_inherited_recipe_edge_cases() {
        // Expected strings were generated by the reference string-stripping recipe.
        for (input, expected) in [
            ("5 mph", "5"),
            (
                "\\begin{array}{cc}1&2\\\\3&4\\end{array}",
                "\\begin{pmatrix}1&2\\\\3&4\\end{pmatrix}",
            ),
            ("42\\text{ meters}", "42"),
            ("January 5", "5"),
            ("\\mbox{units}42", "42"),
            ("\\sqrt12", "\\sqrt{12}"),
            ("\\frac1{2}", "\\frac{1}{2}"),
            ("3.000x", "3x"),
            ("{.5}", "{0.5}"),
            ("x=42", "42"),
            ("7 and 8", "78"),
            ("\\mathbf{x}", "{x}"),
            ("5 inches", "5"),
        ] {
            assert_eq!(strip_math_string(input), expected, "input {input:?}");
        }
    }

    #[test]
    fn strip_math_string_leaves_word_numbers_untouched() {
        // The pinned reference `_convert_word_number` returns its input;
        // normalization must not call the separate word-number converter.
        for (input, expected) in [("twenty", "twenty"), ("twenty three", "twentythree")] {
            assert_eq!(strip_math_string(input), expected, "input {input:?}");
        }
    }

    #[test]
    fn word_number_conversion_matches_word2number_reference() {
        // Gold generated by the pinned `word2number.w2n.word_to_num` via
        // `str(word_to_num(x))`, falling back to the original text on failure
        // These test-only package semantics are not the pinned no-op stub.
        for (input, expected) in [
            ("twenty", "20"),
            ("five", "5"),
            ("one hundred twenty three", "123"),
            ("two thousand", "2000"),
            ("nineteen", "19"),
            ("0.5", "0.5"),
            ("point five", "0.5"),
            ("twenty point five", "20.5"),
            (
                "two million twenty three thousand and forty nine",
                "2023049",
            ),
            ("\\frac{1}{2}", "\\frac{1}{2}"),
            ("x^2", "x^2"),
            ("forty two", "42"),
            ("ninety nine", "99"),
            ("one", "1"),
            ("zero", "0"),
            ("hundred", "100"),
            ("three point one four", "3.14"),
            ("seventeen", "17"),
            ("1234", "1234"),
            ("5", "5"),
            ("negative", "negative"),
            ("the answer", "the answer"),
            ("fifty", "50"),
            ("one thousand", "1000"),
            ("eleven", "11"),
            ("twelve hundred", "1200"),
            ("ten point zero", "10.0"),
            ("seven point eight nine", "7.89"),
        ] {
            assert_eq!(convert_word_number(input), expected, "input {input:?}");
        }
    }

    #[tokio::test]
    async fn extraction_priority_and_fallback_are_retained() {
        let grader = MathGrader::new();
        let boxed = grader
            .grade("first 99, then \\boxed{42}", "42")
            .await
            .unwrap();
        assert!(boxed.correct);
        assert!(!boxed.unparsed);
        let phrase = grader
            .grade("the answer is 5. Wait, the answer is 12", "12")
            .await
            .unwrap();
        assert!(phrase.correct);
        assert!(phrase.unparsed);
        let fraction = grader
            .grade("The answer is \\frac{1}{2}", "1/2")
            .await
            .unwrap();
        assert!(fraction.correct);
    }

    #[tokio::test]
    async fn grade_uses_native_math_equal_for_supported_roots() {
        let grader = MathGrader::new();
        let result = grader
            .grade("The answer is \\boxed{\\sqrt{4}}", "2")
            .await
            .unwrap();
        assert!(
            result.correct,
            "sqrt(4) is proven by exact scalar arithmetic"
        );
        assert_eq!(
            result.reasoning.as_deref(),
            Some(
                "extracted '\\sqrt{4}' (stripped '\\sqrt{4}'); ground_truth '2' (stripped '2'); compared via math_equal; match=True"
            )
        );
    }

    #[tokio::test]
    async fn grade_reasoning_uses_math_equal_mode_label() {
        let grader = MathGrader::new();
        let result = grader
            .grade("The answer is \\boxed{42}", "42")
            .await
            .unwrap();
        assert!(result.correct);
        assert_eq!(
            result.reasoning.as_deref(),
            Some(
                "extracted '42' (stripped '42'); ground_truth '42' (stripped '42'); compared via math_equal; match=True"
            )
        );
    }

    #[test]
    fn stdlib_fallback_equal_matches_python_fraction_pairs() {
        assert!(stdlib_fallback_equal("1/2", "0.5"));
        assert!(stdlib_fallback_equal("0.50", "1/2"));
        assert!(stdlib_fallback_equal("(1/2)", "0.5"));
        assert!(stdlib_fallback_equal("3", "3.0"));
        assert!(!stdlib_fallback_equal("-1/3", "-0.3333333333333"));
    }

    #[test]
    fn stdlib_normalize_matches_python_regex_pipeline() {
        assert_eq!(stdlib_normalize("$\\frac{1}{2}$"), "(1)/(2)");
        assert_eq!(stdlib_normalize("\\dfrac{1}{2}"), "(1)/(2)");
        assert_eq!(stdlib_normalize("\\left(1\\right)"), "(1)");
        assert_eq!(stdlib_normalize("\\text{5}."), "5");
        assert_eq!(stdlib_normalize(" 1 + 2 "), "1+2");
    }

    #[test]
    fn to_fraction_parses_decimals_ratios_and_parens() {
        assert_eq!(to_fraction("1/2"), Some((1, 2)));
        assert_eq!(to_fraction("0.5"), Some((1, 2)));
        assert_eq!(to_fraction("(1/2)"), Some((1, 2)));
        assert_eq!(to_fraction("3.0"), Some((3, 1)));
        assert_eq!(to_fraction(""), None);
        assert_eq!(to_fraction("abc"), None);
    }

    #[test]
    fn to_fraction_rejects_extreme_exponents_without_panicking() {
        // `exp` comes straight from model-authored response text, so it can
        // legitimately hit i32::MIN; a fractional mantissa alongside it must
        // not underflow the exponent subtraction or overflow its negation.
        assert_eq!(to_fraction("1e-2147483648"), None);
        assert_eq!(to_fraction("1.5e-2147483648"), None);
        assert_eq!(to_fraction("1e2147483647"), None);
    }
}
