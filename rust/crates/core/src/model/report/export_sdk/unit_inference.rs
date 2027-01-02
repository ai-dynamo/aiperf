// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Priority-ordered Prometheus unit inference.
//!
//! The scale override, exact DCGM parenthetical tags, phrase patterns, and
//! longest-suffix rules are implemented here.

use std::cell::RefCell;
use std::collections::{HashMap, VecDeque};
use std::sync::LazyLock;

use crate::model::report::units::Unit;
use regex::Regex;

const CACHE_CAPACITY: usize = 2_048;

/// Extension seam for metric-name/HELP-text unit policies.
pub trait UnitInferer {
    /// Infers a display unit, returning `None` when no rule is authoritative.
    fn infer(&self, metric_name: &str, description: Option<&str>) -> Option<Unit>;
}

/// Cached implementation of AIPerf's native Prometheus inference table.
#[derive(Debug, Default)]
pub struct PrometheusUnitInferer {
    cache: RefCell<HashMap<(String, String), Option<Unit>>>,
    order: RefCell<VecDeque<(String, String)>>,
}

impl UnitInferer for PrometheusUnitInferer {
    fn infer(&self, metric_name: &str, description: Option<&str>) -> Option<Unit> {
        let key = (
            metric_name.to_string(),
            description.unwrap_or_default().to_string(),
        );
        if let Some(unit) = self.cache.borrow().get(&key) {
            return *unit;
        }
        let unit = infer_unit(metric_name, description);
        let mut cache = self.cache.borrow_mut();
        let mut order = self.order.borrow_mut();
        if cache.len() >= CACHE_CAPACITY
            && let Some(oldest) = order.pop_front()
        {
            cache.remove(&oldest);
        }
        order.push_back(key.clone());
        cache.insert(key, unit);
        unit
    }
}

/// Infers a unit using description scale, description unit, then metric name.
pub fn infer_unit(metric_name: &str, description: Option<&str>) -> Option<Unit> {
    parse_scale_from_description(description)
        .or_else(|| parse_unit_from_description(description))
        .or_else(|| parse_unit_from_metric_name(metric_name))
}

fn parse_unit_from_metric_name(metric_name: &str) -> Option<Unit> {
    let name = metric_name.to_ascii_lowercase();
    // Longest suffix first, matching Python's `_SORTED_SUFFIXES` (sorted by
    // `len` descending), so a compound suffix like `_error_count_total`
    // matches before its shorter substrings `_error_count`/`_total`. This
    // table must stay sorted by descending byte length -- a manually
    // eyeballed order is fragile and silently wrong when a new entry is
    // added without re-checking every other entry's length.
    const SUFFIXES: &[(&str, Unit)] = &[
        ("_error_count_total", Unit::Error),
        ("_requests_total", Unit::Request),
        ("request_success", Unit::Request),
        ("_seconds_total", Unit::Second),
        ("_milliseconds", Unit::Millisecond),
        ("_tokens_total", Unit::Token),
        ("_errors_total", Unit::Error),
        ("_blocks_total", Unit::Block),
        ("_nanoseconds", Unit::Nanosecond),
        ("_bytes_total", Unit::Byte),
        ("_error_count", Unit::Error),
        ("_block_count", Unit::Block),
        ("_kilobytes", Unit::Kilobyte),
        ("_megabytes", Unit::Megabyte),
        ("_gigabytes", Unit::Gigabyte),
        ("_ms_total", Unit::Millisecond),
        ("_ns_total", Unit::Nanosecond),
        ("_requests", Unit::Request),
        ("_seconds", Unit::Second),
        ("_percent", Unit::Percent),
        ("_celsius", Unit::Celsius),
        ("_tokens", Unit::Token),
        ("_errors", Unit::Error),
        ("_blocks", Unit::Block),
        ("_joules", Unit::Joule),
        ("_bytes", Unit::Byte),
        ("_count", Unit::Count),
        ("_ratio", Unit::Ratio),
        ("_total", Unit::Count),
        ("_watts", Unit::Watt),
        ("_reqs", Unit::Request),
        ("_gb_s", Unit::GigabytesPerSecond),
        ("_perc", Unit::Percent),
        ("_ms", Unit::Millisecond),
        ("_ns", Unit::Nanosecond),
    ];
    SUFFIXES
        .iter()
        .find_map(|(suffix, unit)| name.ends_with(suffix).then_some(*unit))
        .or_else(|| name.contains("num_requests_").then_some(Unit::Request))
}

static PARENTHETICAL_UNIT: LazyLock<Regex> =
    LazyLock::new(|| crate::literal_regex::literal_regex(r"\(in\s+([^\s\)]+)\)"));

static RATIO_RANGE: LazyLock<Regex> = LazyLock::new(|| {
    // Ported from Python's `_RATIO_RANGE_PATTERN`: four alternatives, each
    // carrying its own delimiter requirement. An earlier native version made
    // the leading `(` optional and accepted a bare trailing word boundary,
    // which matched text Python does not (e.g. `x0-1y`). Each `\b` is spelled
    // out with Python's word class, and matching runs on folded text.
    let start = PY_WORD_START;
    let end = PY_WORD_END;
    crate::literal_regex::literal_regex(&format!(
        concat!(
            r"\(0(?:\.0)?\s*(?:[-–—]+|to)\s*1(?:\.0)?\)",
            r"|{start}0(?:\.0)?\s*(?:[-–—]+|to)\s*1(?:\.0)?{end}",
            r"|{start}range\s+0(?:\.0)?\s*(?:[-–—]+|to)\s*1(?:\.0)?{end}",
            r"|(?:{start}|\()1(?:\.0)?\s*(?:means|is|equals?|==?)\s*100\s*(?:%|percent)",
        ),
        start = start,
        end = end,
    ))
});

// Ported from Python's `_PERCENT_RANGE_PATTERN`: a bare "0-100" is NOT
// sufficient on its own (it would also match a ratio-adjacent "0.0-100.0"
// phrase with no percent semantics at all). One of three delimiter forms is
// required: parenthesized ("(0-100)"), an explicit "range" keyword prefix
// ("range 0-100"), or a trailing "%" ("0-100%").
static PERCENT_RANGE: LazyLock<Regex> = LazyLock::new(|| {
    let start = PY_WORD_START;
    let end = PY_WORD_END;
    crate::literal_regex::literal_regex(&format!(
        concat!(
            r"\(0(?:\.0)?\s*(?:[-–—]+|to)\s*100(?:\.0)?\)",
            r"|{start}range\s+0\s*(?:[-–—]+|to)\s*100{end}",
            r"|{start}0\s*(?:[-–—]+|to)\s*100\s*%",
        ),
        start = start,
        end = end,
    ))
});

fn parse_scale_from_description(description: Option<&str>) -> Option<Unit> {
    let description = description?;
    let folded = python_fold_description(description);
    if RATIO_RANGE.is_match(&folded) {
        Some(Unit::Ratio)
    } else if PERCENT_RANGE.is_match(&folded) {
        Some(Unit::Percent)
    } else {
        None
    }
}

/// Python's `str`-pattern word class: `str.isalnum()` (Unicode letters,
/// decimal digits, `Nl`, `No`) plus `_`.
///
/// Rust's `\w` additionally includes combining marks (`\p{M}`), connector
/// punctuation and join controls, so Python's `\b` cannot be reused verbatim:
/// a combining mark after `ms` is a non-word character in Python but a word
/// character in Rust, and Rust's `\b` therefore rejects `ms\u{0301}`.
///
/// `\b` at the start of a pattern: start of text or a Python non-word
/// character. Consuming the preceding character is harmless because the
/// description patterns are only used for existence checks.
const PY_WORD_START: &str = r"(?:^|[^\p{L}\d\p{Nl}\p{No}_])";

/// `\b` at the end of a pattern: end of text or a Python non-word character.
const PY_WORD_END: &str = r"(?:$|[^\p{L}\d\p{Nl}\p{No}_])";

/// CPython's `re.IGNORECASE` equivalence classes that go beyond simple
/// lowercase, restricted to the classes that can equal a literal in these
/// patterns.
///
/// For a `str` pattern CPython compiles an ignore-case literal `p` into the
/// set `{simple_lowercase(p)} | _EXTRA_CASES[simple_lowercase(p)]`
/// (`Lib/re/_compiler.py`, `_sre.c`), so `p` matches any member of that set.
/// `_EXTRA_CASES` is the complete enumeration (`Lib/re/_casefix.py`, CPython
/// 3.12.16 -- the oracle's interpreter), reproduced here by code point so the
/// subset below can be checked rather than guessed:
///
/// ```text
/// 0069 -> 0131        0073 -> 017F        00B5 -> 03BC        0131 -> 0069
/// 017F -> 0073        0345 -> 03B9 1FBE   0390 -> 1FD3        03B0 -> 1FE3
/// 03B2 -> 03D0        03B5 -> 03F5        03B8 -> 03D1        03B9 -> 0345 1FBE
/// 03BA -> 03F0        03BC -> 00B5        03C0 -> 03D6        03C1 -> 03F1
/// 03C2 -> 03C3        03C3 -> 03C2        03C6 -> 03D5        03D0 -> 03B2
/// 03D1 -> 03B8        03D5 -> 03C6        03D6 -> 03C0        03F0 -> 03BA
/// 03F1 -> 03C1        03F5 -> 03B5        0432 -> 1C80        0434 -> 1C81
/// 043E -> 1C82        0441 -> 1C83        0442 -> 1C84 1C85   044A -> 1C86
/// 0463 -> 1C87        1C80 -> 0432        1C81 -> 0434        1C82 -> 043E
/// 1C83 -> 0441        1C84 -> 0442 1C85   1C85 -> 0442 1C84   1C86 -> 044A
/// 1C87 -> 0463        1C88 -> A64B        1E61 -> 1E9B        1E9B -> 1E61
/// 1FBE -> 0345 03B9   1FD3 -> 0390        1FE3 -> 03B0        A64B -> 1C88
/// FB05 -> FB06        FB06 -> FB05
/// ```
///
/// These description patterns are ASCII-only, so only a class that contains an
/// ASCII letter can ever equal a pattern literal. Exactly two do: `{i, ı}` and
/// `{s, ſ}`. (`K` folds to `k` through simple lowercase -- Rust's table maps
/// `U+212A` KELVIN SIGN to `U+006B` -- which matters because `tokens` is one of
/// the patterns.) Every other class is Greek, Cyrillic, Armenian or a Latin
/// ligature and cannot equal an ASCII literal; folding it would be inert for
/// matching while risking a change to Python's `\b` word class -- `U+0345`,
/// for instance, is a combining mark that `re` treats as a non-word character
/// but that shares a class with the letters `U+03B9`/`U+1FBE`. Those classes
/// are therefore deliberately left unfolded.
const PY_IGNORECASE_ASCII_EXTRAS: &[(char, char)] = &[
    ('\u{0131}', 'i'), // LATIN SMALL LETTER DOTLESS I
    ('\u{017f}', 's'), // LATIN SMALL LETTER LONG S
];

/// CPython's *simple* lowercase mapping, which `re.IGNORECASE` compares.
///
/// Rust's [`char::to_lowercase`] applies the *full* mapping, which differs
/// only for `U+0130` (`İ`): full is `U+0069 U+0307`, simple is `U+0069`.
/// `U+0130` is the only code point whose full lowercase mapping expands, and
/// its simple mapping is that expansion's first code point, so taking the
/// first code point reproduces CPython's *simple-versus-full* distinction
/// exactly.
///
/// That is not the same as reproducing CPython 3.12 character for character:
/// the Unicode databases differ by version (CPython 3.12.16 ships Unicode
/// 15.0.0, Rust 1.99.1 ships 17.0.0), so a code point assigned only in the
/// newer database lowercases here and stays unchanged there -- `U+A7CB` is one
/// such. No such character can equal an ASCII pattern literal, so the fold is
/// still correct for these patterns; a future non-ASCII literal would need the
/// databases reconciled.
fn python_simple_lowercase(ch: char) -> char {
    ch.to_lowercase().next().unwrap_or(ch)
}

/// Apply CPython `re.IGNORECASE`'s simple-lowercase + `_EXTRA_CASES`
/// equivalence to one character.
fn python_ignorecase_fold(ch: char) -> char {
    let lower = python_simple_lowercase(ch);
    PY_IGNORECASE_ASCII_EXTRAS
        .iter()
        .find_map(|(extra, base)| (*extra == lower).then_some(*base))
        .unwrap_or(lower)
}

/// Normalise description text to the semantics CPython's `re` applies to
/// `str` patterns, so the Rust patterns below can be written in Rust's
/// (different) syntax.
///
/// * `re.IGNORECASE` compares CPython's *simple* lowercase plus its
///   `_EXTRA_CASES` equivalences, so `U+0130` (`İ`), `U+0131` (`ı`) and
///   `U+017F` (`ſ`) all match `i`/`s` in the pattern. Rust's `(?i)` uses
///   Unicode simple case folding, which maps `ſ` to `s` but has no
///   single-codepoint fold for `İ` or `ı`; see
///   [`PY_IGNORECASE_ASCII_EXTRAS`] for the complete equivalence set.
/// * Python's `\s` matches the bidirectional `B`/`S` separators
///   `U+001C..=U+001F`, which are not `\p{White_Space}` and so do not match
///   Rust's `\s`; map them to a plain space.
///
/// Word boundaries are handled by [`PY_WORD_START`]/[`PY_WORD_END`] rather
/// than here.
fn python_fold_description(text: &str) -> String {
    let mut folded = String::with_capacity(text.len());
    for ch in text.chars() {
        if ('\u{001c}'..='\u{001f}').contains(&ch) {
            folded.push(' ');
        } else {
            folded.push(python_ignorecase_fold(ch));
        }
    }
    folded
}

/// Map Python's `\s`-only separators to a plain space without changing case,
/// so the case-sensitive `(in <tag>)` lookup sees the same characters.
fn python_normalize_whitespace(text: &str) -> String {
    text.chars()
        .map(|ch| {
            if ('\u{001c}'..='\u{001f}').contains(&ch) {
                ' '
            } else {
                ch
            }
        })
        .collect()
}

/// Description phrase patterns in priority order.
///
/// These are Python's `_DESCRIPTION_UNIT_PATTERNS`. The per-second patterns
/// spell the three accepted suffixes out (`s` / `sec` / `second`) instead of
/// nesting optional fragments, so the codespell hook does not read a fragment
/// as a misspelling; the set of accepted strings is identical. The regexes
/// accept `(` + unit + word boundary, so the unit may be followed by more text
/// inside the same parenthetical (`(ms per request)`), may use the singular
/// form (`in second`), or may be written as `(ns per op)`; a trailing `)` is
/// not required.
///
/// Matching Python's *semantics* (not just its syntax) needs the input folded
/// by [`python_fold_description`] and Python's `\b` spelled out with
/// [`PY_WORD_START`]/[`PY_WORD_END`]; see those items for the three
/// divergences from Rust `regex`.
static DESCRIPTION_PATTERNS: LazyLock<Vec<(Regex, Unit)>> = LazyLock::new(|| {
    let start = PY_WORD_START;
    let end = PY_WORD_END;
    let specs: &[(String, Unit)] = &[
        (
            format!(r"(?:{start}in\s+|\()seconds?(?:{end}|\))"),
            Unit::Second,
        ),
        (
            format!(r"(?:{start}in\s+|\()(?:milliseconds?|ms)(?:{end}|\))"),
            Unit::Millisecond,
        ),
        (
            format!(r"(?:{start}in\s+|\()(?:nanoseconds?|ns)(?:{end}|\))"),
            Unit::Nanosecond,
        ),
        (
            format!(r"(?:{start}in\s+|\()bytes?(?:{end}|\))"),
            Unit::Byte,
        ),
        (
            format!(r"(?:{start}in\s+|\()gb/s(?:{end}|\))"),
            Unit::GigabytesPerSecond,
        ),
        (
            format!(r"(?:{start}in\s+|\()mb/s(?:{end}|\))"),
            Unit::MegabytesPerSecond,
        ),
        (
            format!(r"(?:{start}in\s+|\()tokens?/(?:s|sec|second)(?:{end}|\))"),
            Unit::TokensPerSecond,
        ),
        (
            format!(r"(?:{start}in\s+|\()requests?/(?:s|sec|second)(?:{end}|\))"),
            Unit::RequestsPerSecond,
        ),
        (format!(r"(?:{start}in\s+tokens?{end})"), Unit::Token),
    ];
    specs
        .iter()
        .map(|(pattern, unit)| (crate::literal_regex::literal_regex(pattern), *unit))
        .collect()
});

fn parse_unit_from_description(description: Option<&str>) -> Option<Unit> {
    let description = description?;
    // The `(in <tag>)` lookup is case-sensitive (`mJ` vs `MJ`), so it runs on
    // text whose case is preserved.
    let case_preserved = python_normalize_whitespace(description);
    if let Some(captures) = PARENTHETICAL_UNIT.captures(&case_preserved) {
        let tag = captures.get(1)?.as_str();
        if let Some(unit) = exact_unit_tag(tag) {
            return Some(unit);
        }
    }
    let folded = python_fold_description(description);
    DESCRIPTION_PATTERNS
        .iter()
        .find_map(|(pattern, unit)| pattern.is_match(&folded).then_some(*unit))
}

fn exact_unit_tag(tag: &str) -> Option<Unit> {
    match tag {
        "MiB" | "MB" => Some(Unit::Megabyte),
        "GiB" | "GB" => Some(Unit::Gigabyte),
        "KiB" | "KB" => Some(Unit::Kilobyte),
        "B" => Some(Unit::Byte),
        "TB" => Some(Unit::Terabyte),
        "C" | "°C" => Some(Unit::Celsius),
        "F" | "°F" => Some(Unit::Fahrenheit),
        "K" => Some(Unit::Kelvin),
        "Hz" => Some(Unit::Hertz),
        "MHz" => Some(Unit::Megahertz),
        "GHz" => Some(Unit::Gigahertz),
        "W" => Some(Unit::Watt),
        "mW" => Some(Unit::Milliwatt),
        "J" => Some(Unit::Joule),
        "mJ" => Some(Unit::Millijoule),
        "MJ" => Some(Unit::Megajoule),
        "s" | "sec" => Some(Unit::Second),
        "ms" => Some(Unit::Millisecond),
        "ns" => Some(Unit::Nanosecond),
        "us" | "µs" => Some(Unit::Microsecond),
        "GB/s" => Some(Unit::GigabytesPerSecond),
        "MB/s" => Some(Unit::MegabytesPerSecond),
        "%" | "percent" => Some(Unit::Percent),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn longest_suffixes_preserve_semantic_quantities() {
        assert_eq!(
            infer_unit("server_requests_total", None),
            Some(Unit::Request)
        );
        assert_eq!(
            infer_unit("vllm:iteration_tokens_total", None),
            Some(Unit::Token)
        );
        assert_eq!(
            infer_unit("latency_milliseconds", None),
            Some(Unit::Millisecond)
        );
        assert_eq!(
            infer_unit("num_requests_running", None),
            Some(Unit::Request)
        );
        assert_eq!(infer_unit("mystery", None), None);
    }

    #[test]
    fn description_scale_overrides_a_misleading_name() {
        assert_eq!(
            infer_unit("cache_hit_percent", Some("Hit rate (0.0-1.0)")),
            Some(Unit::Ratio)
        );
        assert_eq!(
            infer_unit("cache_hit_ratio", Some("Hit rate range 0 to 100%")),
            Some(Unit::Percent)
        );
    }

    #[test]
    fn parenthetical_tags_are_case_sensitive() {
        assert_eq!(
            infer_unit("energy", Some("Energy (in mJ)")),
            Some(Unit::Millijoule)
        );
        assert_eq!(
            infer_unit("energy", Some("Energy (in MJ)")),
            Some(Unit::Megajoule)
        );
        assert_eq!(
            infer_unit("memory", Some("Used (in MiB)")),
            Some(Unit::Megabyte)
        );
        assert_eq!(
            infer_unit("latency", Some("Latency (in µs)")),
            Some(Unit::Microsecond)
        );
    }

    #[test]
    fn percent_range_requires_one_of_pythons_three_delimiter_forms() {
        // Parenthesized, "range" keyword, and trailing "%" all match, per
        // Python's `_PERCENT_RANGE_PATTERN`.
        assert_eq!(
            infer_unit("cache_hit", Some("Hit rate (0-100)")),
            Some(Unit::Percent)
        );
        assert_eq!(
            infer_unit("cache_hit", Some("Hit rate range 0-100")),
            Some(Unit::Percent)
        );
        assert_eq!(
            infer_unit("cache_hit", Some("Hit rate 0-100%")),
            Some(Unit::Percent)
        );
        // A bare "0-100" with none of the three delimiter forms must NOT
        // match: making every delimiter optional would infer Percent for a
        // ratio-adjacent phrase with no percent semantics, which Python's
        // stricter pattern avoids by requiring one of parens/"range"/trailing
        // "%".
        assert_eq!(infer_unit("cache_hit", Some("Hit rate 0-100")), None);
    }

    #[test]
    fn suffix_table_matches_longest_suffix_first() {
        // `_error_count_total` (18 chars) must win over the shorter
        // `_error_count` (12) and `_total` (6) substrings it contains. The
        // shorter `_total` maps to `Count`, so resolving to `Errors` is itself
        // proof the longer suffix matched first.
        assert_eq!(
            infer_unit("worker_error_count_total", None),
            Some(Unit::Error)
        );
        // The bare `_error_count` suffix must also resolve, distinct from
        // `_errors`/`_errors_total`.
        assert_eq!(infer_unit("worker_error_count", None), Some(Unit::Error));
        // `_blocks` carries the KV-cache block unit, not the generic count.
        assert_eq!(infer_unit("gpu_blocks_total", None), Some(Unit::Block));
    }

    #[test]
    fn description_phrases_match_the_oracle_patterns() {
        // Python's `_DESCRIPTION_UNIT_PATTERNS` accept `(` + unit + a word
        // boundary, so a parenthetical that continues past the unit still names
        // the unit, and the singular form matches. The previous substring list
        // required the exact closing paren and the plural, so all of these fell
        // through to the metric-name suffix and disagreed with the Parquet sink
        // (which already used the oracle's regexes).
        assert_eq!(
            infer_unit("latency_seconds", Some("Latency (ms per request)")),
            Some(Unit::Millisecond)
        );
        assert_eq!(
            infer_unit("latency", Some("Latency in second")),
            Some(Unit::Second)
        );
        assert_eq!(
            infer_unit("latency", Some("Latency (ns per op)")),
            Some(Unit::Nanosecond)
        );
        assert_eq!(
            infer_unit("latency", Some("Latency (milliseconds elapsed)")),
            Some(Unit::Millisecond)
        );
        assert_eq!(
            infer_unit("payload_bytes", Some("Payload (bytes sent)")),
            Some(Unit::Byte)
        );
        // A bare `0-1` embedded in a longer token is not a ratio range: the
        // oracle's pattern requires a word boundary before the `0`.
        assert_eq!(infer_unit("x", Some("x0-1y")), None);
    }

    #[test]
    fn description_phrases_follow_python_regex_semantics() {
        // Oracle-derived. Each expected value was produced by executing
        // a56e9873:src/aiperf/server_metrics/units.py
        // `_parse_unit_from_description` on the same input; the three positive
        // cases are the counterexamples a Rust-regex *syntax* port got wrong,
        // because CPython's `re.IGNORECASE` simple-folds U+0130 to `i`, its
        // `\b` treats a combining mark as a non-word character, and its `\s`
        // matches the U+001C..=U+001F separators.
        assert_eq!(
            infer_unit("latency", Some("Latency \u{0130}N SECOND")),
            Some(Unit::Second)
        );
        assert_eq!(
            infer_unit("latency", Some("Latency (ms\u{0301} per op)")),
            Some(Unit::Millisecond)
        );
        assert_eq!(
            infer_unit("latency", Some("Latency in\u{001c}second")),
            Some(Unit::Second)
        );
        // Negative controls: the same normalisation must not invent matches the
        // oracle rejects. A combining mark is non-word but is *not*
        // whitespace, and it is not part of a literal either.
        assert_eq!(
            infer_unit("latency", Some("Latency in\u{0301}second")),
            None
        );
        assert_eq!(
            infer_unit("latency", Some("Latency (m\u{0301}s per op)")),
            None
        );
        // U+200B is not whitespace in Python or Rust.
        assert_eq!(
            infer_unit("latency", Some("Latency in\u{200b}second")),
            None
        );
    }

    #[test]
    fn description_phrases_fold_python_ignorecase_extras() {
        // Oracle-derived. Each expected value was produced by executing
        // a56e9873:src/aiperf/server_metrics/units.py
        // `_parse_unit_from_description` on the same input with CPython
        // 3.12.16. `re.IGNORECASE` folds U+0131 (dotless `ı`) into `i` and
        // U+017F (long `ſ`) into `s`; simple lowercase leaves both unchanged,
        // and the `regex` crate's simple case fold handles `ſ` but not `ı`, so
        // a lowercase-only fold rejected every case below.
        //
        // Dotless `ı` is an `i`-equivalence, so it matches `i` but never `s`.
        assert_eq!(
            infer_unit("latency", Some("Latency \u{0131}n second")),
            Some(Unit::Second)
        );
        assert_eq!(
            infer_unit("latency", Some("Latency (m\u{0131}lliseconds per op)")),
            Some(Unit::Millisecond)
        );
        // Long `ſ` is an `s`-equivalence.
        assert_eq!(
            infer_unit("latency", Some("Latency (m\u{017f} per op)")),
            Some(Unit::Millisecond)
        );
        assert_eq!(
            infer_unit("latency", Some("Latency in \u{017f}econd")),
            Some(Unit::Second)
        );
        assert_eq!(
            infer_unit("latency", Some("Latency (n\u{017f} per op)")),
            Some(Unit::Nanosecond)
        );
        assert_eq!(
            infer_unit("latency", Some("Latency (byte\u{017f} sent)")),
            Some(Unit::Byte)
        );
        assert_eq!(
            infer_unit("latency", Some("Latency (gb/\u{017f})")),
            Some(Unit::GigabytesPerSecond)
        );
        assert_eq!(
            infer_unit("latency", Some("Latency (mb/\u{017f})")),
            Some(Unit::MegabytesPerSecond)
        );
        assert_eq!(
            infer_unit("latency", Some("Latency (token\u{017f}/s)")),
            Some(Unit::TokensPerSecond)
        );
        assert_eq!(
            infer_unit("latency", Some("Latency (request\u{017f}/s)")),
            Some(Unit::RequestsPerSecond)
        );
        assert_eq!(
            infer_unit("latency", Some("Latency in token\u{017f}")),
            Some(Unit::Token)
        );
        // Negative controls: `ı` is not an `s`-equivalence, so it must not
        // stand in for the `s` in these units.
        assert_eq!(
            infer_unit("latency", Some("Latency in \u{0131}econd")),
            None
        );
        assert_eq!(
            infer_unit("latency", Some("Latency (n\u{0131} per op)")),
            None
        );
        assert_eq!(
            infer_unit("latency", Some("Latency (byte\u{0131} sent)")),
            None
        );
        assert_eq!(infer_unit("latency", Some("Latency (gb/\u{0131})")), None);
        assert_eq!(
            infer_unit("latency", Some("Latency in token\u{0131}")),
            None
        );
        // The `(in <tag>)` lookup stays case-sensitive: the fold must not leak
        // into it, and an unknown tag still falls through to the patterns.
        assert_eq!(
            infer_unit("energy", Some("Energy (in mJ)")),
            Some(Unit::Millijoule)
        );
        assert_eq!(
            infer_unit("energy", Some("Energy (in MJ)")),
            Some(Unit::Megajoule)
        );
        assert_eq!(infer_unit("latency", Some("Latency (in \u{017f})")), None);
        assert_eq!(infer_unit("latency", Some("Latency (in \u{0131})")), None);
        assert_eq!(infer_unit("latency", Some("Latency (in \u{0130})")), None);
    }

    #[test]
    fn cached_inferer_matches_pure_policy() {
        let inferer = PrometheusUnitInferer::default();
        assert_eq!(
            inferer.infer("latency", Some("Request latency in seconds")),
            Some(Unit::Second)
        );
        assert_eq!(
            inferer.infer("latency", Some("Request latency in seconds")),
            Some(Unit::Second)
        );
        assert_eq!(inferer.cache.borrow().len(), 1);
    }
}
