// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python string and choice-boundary semantics shared by native graders.

use std::sync::LazyLock;

use regex::Regex;

pub(super) fn strip(text: &str) -> &str {
    // Python additionally classifies the four ASCII information separators as
    // whitespace; Rust's Unicode White_Space property does not.
    text.trim_matches(|c: char| c.is_whitespace() || matches!(c, '\u{1c}'..='\u{1f}'))
}

pub(super) fn standalone_letters(text: &str, last: char) -> impl Iterator<Item = char> + '_ {
    text.char_indices().filter_map(move |(index, letter)| {
        if !('A'..=last).contains(&letter) {
            return None;
        }
        let before = text[..index].chars().next_back();
        let after = text[index + letter.len_utf8()..].chars().next();
        (!before.is_some_and(is_word) && !after.is_some_and(is_word)).then_some(letter)
    })
}

pub(super) const WORD_CLASS: &str = r"[\p{L}\p{N}_&&\p{Age=V15_1}]";
pub(super) const DECIMAL_CLASS: &str = r"[\p{Decimal_Number}&&\p{Age=V15_1}]";

// Captured from CPython 3.13.12's Unicode 15.1 database; each zero starts ten
// consecutive digits.
const DECIMAL_ZEROES: &[u32] = &[
    0x30, 0x660, 0x6f0, 0x7c0, 0x966, 0x9e6, 0xa66, 0xae6, 0xb66, 0xbe6, 0xc66, 0xce6, 0xd66,
    0xde6, 0xe50, 0xed0, 0xf20, 0x1040, 0x1090, 0x17e0, 0x1810, 0x1946, 0x19d0, 0x1a80, 0x1a90,
    0x1b50, 0x1bb0, 0x1c40, 0x1c50, 0xa620, 0xa8d0, 0xa900, 0xa9d0, 0xa9f0, 0xaa50, 0xabf0, 0xff10,
    0x104a0, 0x10d30, 0x11066, 0x110f0, 0x11136, 0x111d0, 0x112f0, 0x11450, 0x114d0, 0x11650,
    0x116c0, 0x11730, 0x118e0, 0x11950, 0x11c50, 0x11d50, 0x11da0, 0x11f50, 0x16a60, 0x16ac0,
    0x16b50, 0x1d7ce, 0x1d7d8, 0x1d7e2, 0x1d7ec, 0x1d7f6, 0x1e140, 0x1e2f0, 0x1e4f0, 0x1e950,
    0x1fbf0,
];

/// The first code point of every ten-digit decimal run (CPython 3.13).
pub(super) fn decimal_zeroes() -> &'static [u32] {
    DECIMAL_ZEROES
}

pub(super) fn decimal(c: char) -> Option<u32> {
    let point = u32::from(c);
    let index = DECIMAL_ZEROES.partition_point(|&zero| zero <= point);
    let zero = *DECIMAL_ZEROES.get(index.checked_sub(1)?)?;
    (point < zero + 10).then_some(point - zero)
}

pub(super) fn ascii_decimal_spelling(text: &str) -> String {
    text.chars()
        .map(|c| decimal(c).map_or(c, |digit| char::from(b'0' + digit as u8)))
        .collect()
}

/// Python base-ten int spelling, without any fixed-width arithmetic conversion.
pub(super) fn integer_spelling(text: &str) -> Option<String> {
    let text = ascii_decimal_spelling(strip(text));
    let (negative, digits) = if let Some(rest) = text.strip_prefix('-') {
        (true, rest)
    } else {
        (false, text.strip_prefix('+').unwrap_or(&text))
    };
    let mut last_digit = false;
    let mut output = String::new();
    for c in digits.chars() {
        if c.is_ascii_digit() {
            output.push(c);
            last_digit = true;
        } else if c == '_' && last_digit {
            last_digit = false;
        } else {
            return None;
        }
    }
    if !last_digit {
        return None;
    }
    let digits = output.trim_start_matches('0');
    if digits.is_empty() {
        Some("0".to_string())
    } else {
        Some(format!("{}{digits}", if negative { "-" } else { "" }))
    }
}

// Explicit answer patterns have no left boundary, but a captured choice must
// end before a non-word character, allowing trailing underscore emphasis
// closers unless another word character follows the underscore run. Use Python's
// word semantics, not regex's broader combining-mark boundary.
pub(super) fn last_choice_capture(pattern: &Regex, text: &str) -> Option<char> {
    let mut start = 0;
    let mut last = None;
    while let Some(caps) = pattern.captures_at(text, start) {
        let (Some(matched), Some(choice)) = (caps.get(0), caps.get(1)) else {
            break;
        };
        let after = text[choice.end()..].chars().find(|&c| c != '_');
        if !after.is_some_and(is_word) {
            last = choice.as_str().chars().next();
        }
        // An invalid choice can itself begin another answer label, such as
        // "Answer: Answer: B". Advance one character, not past the capture.
        let Some(first) = text[matched.start()..].chars().next() else {
            break;
        };
        start = matched.start() + first.len_utf8();
    }
    last
}

pub(super) fn is_word(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphanumeric() || c == '_';
    }
    // Reuse regex's category/age tables rather than add a second Unicode data
    // dependency. Age is cumulative: restrict letters/numbers to Unicode 15.1,
    // the pinned CPython 3.13 oracle's database, not the host Rust/regex version.
    static WORD: LazyLock<Regex> =
        LazyLock::new(|| crate::literal_regex::literal_regex(r"^[\p{L}\p{N}_&&\p{Age=V15_1}]$"));
    WORD.is_match(c.encode_utf8(&mut [0; 4]))
}

/// Whether the character is assigned in the pinned oracle's Unicode 15.1
/// database. Case mappings for newer characters must not apply: the oracle's
/// CPython 3.13 leaves them unchanged.
fn assigned_by_unicode_15_1(c: char) -> bool {
    if c.is_ascii() {
        return true;
    }
    static ORACLE_AGE: LazyLock<Regex> =
        LazyLock::new(|| crate::literal_regex::literal_regex(r"^\p{Age=V15_1}$"));
    ORACLE_AGE.is_match(c.encode_utf8(&mut [0; 4]))
}

fn matches_property(pattern: &'static LazyLock<Regex>, c: char) -> bool {
    pattern.is_match(c.encode_utf8(&mut [0; 4]))
}

/// Unicode 15.1 `Case_Ignorable` (CPython `_PyUnicode_IsCaseIgnorable`).
///
/// U+1171E AHOM CONSONANT SIGN MEDIAL RA was a nonspacing mark (`Mn`, case
/// ignorable) through Unicode 15.1 and became a spacing mark in Unicode 16; the
/// exhaustive table test lists any further drift of the host tables.
pub(super) fn is_case_ignorable(c: char) -> bool {
    static CASE_IGNORABLE: LazyLock<Regex> = LazyLock::new(|| {
        crate::literal_regex::literal_regex(r"^[[\p{Case_Ignorable}\x{1171E}]&&\p{Age=V15_1}]$")
    });
    matches_property(&CASE_IGNORABLE, c)
}

/// Unicode 15.1 `Cased` (CPython `_PyUnicode_IsCased`).
pub(super) fn is_cased(c: char) -> bool {
    static CASED: LazyLock<Regex> =
        LazyLock::new(|| crate::literal_regex::literal_regex(r"^[\p{Cased}&&\p{Age=V15_1}]$"));
    matches_property(&CASED, c)
}

/// One character's full case mapping as CPython 3.13 performs it: only
/// characters assigned in Unicode 15.1 map, and only to characters that
/// existed then. Newer Rust tables add mappings to later capitals (for
/// example `ɤ` to U+A7CB, Unicode 16) that the oracle's database lacks.
fn map_unicode_15_1(c: char, mapped: impl Iterator<Item = char>, output: &mut String) {
    if !assigned_by_unicode_15_1(c) {
        output.push(c);
        return;
    }
    // ASCII is assigned in every Unicode version and maps only within ASCII, so
    // the target checks cannot reject it; emit the mapping directly instead of
    // buffering one character per input character.
    if c.is_ascii() {
        output.extend(mapped);
        return;
    }
    let mut mapped = mapped;
    match (mapped.next(), mapped.next()) {
        // The overwhelmingly common non-ASCII case: a one-character mapping.
        (Some(first), None) if assigned_by_unicode_15_1(first) => output.push(first),
        (Some(_), None) => output.push(c),
        (first, second) => {
            // A multi-character full case mapping (`İ` lowercases to `i` plus a
            // combining dot). Rare, and the length is not bounded by the
            // language, so this path collects.
            let mapped: Vec<char> = first.into_iter().chain(second).chain(mapped).collect();
            if mapped.iter().all(|&m| assigned_by_unicode_15_1(m)) {
                output.extend(mapped);
            } else {
                output.push(c);
            }
        }
    }
}

/// CPython's `handle_capital_sigma`: skip case-ignorable characters on each
/// side; the sigma is word-final when a cased character precedes it and no
/// cased character follows it.
fn is_final_sigma(characters: &[char], index: usize) -> bool {
    let preceded = characters[..index]
        .iter()
        .rev()
        .find(|c| !is_case_ignorable(**c))
        .is_some_and(|c| is_cased(*c));
    preceded
        && !characters[index + 1..]
            .iter()
            .find(|c| !is_case_ignorable(**c))
            .is_some_and(|c| is_cased(*c))
}

/// CPython 3.13 `str.lower`: full case mappings with the word-final sigma
/// context rule, restricted to the Unicode 15.1 database.
pub(super) fn lower(text: &str) -> String {
    // Only a capital sigma needs its neighbors, so text without one needs no
    // character buffer at all.
    let characters = text
        .contains('Σ')
        .then(|| text.chars().collect::<Vec<char>>());
    let mut output = String::with_capacity(text.len());
    for (index, c) in text.chars().enumerate() {
        if c == 'Σ'
            && let Some(characters) = &characters
        {
            output.push(if is_final_sigma(characters, index) {
                'ς'
            } else {
                'σ'
            });
            continue;
        }
        map_unicode_15_1(c, c.to_lowercase(), &mut output);
    }
    output
}

/// CPython 3.13 `str.upper`: full case mappings (no context rules),
/// restricted to the Unicode 15.1 database.
pub(super) fn upper(text: &str) -> String {
    let mut output = String::with_capacity(text.len());
    for c in text.chars() {
        map_unicode_15_1(c, c.to_uppercase(), &mut output);
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn case_folding_keeps_the_oracles_unicode_15_1_database() {
        // Python applies the word-final sigma context rule in str.lower.
        assert_eq!(lower("ΑΣ"), "ας");
        assert_eq!(lower("Σ"), "σ");
        assert_eq!(lower("ΣΑ"), "σα");
        assert_eq!(lower("ΑΣ ΑΣ"), "ας ας");
        // Combining ypogegrammeni uppercases to a full iota (CPython 3.13).
        assert_eq!(upper("b\u{345}"), "B\u{399}");
        // Characters assigned after Unicode 15.1 pass through unchanged, while
        // the host Rust tables would fold them.
        assert_eq!(lower("\u{1c89}"), "\u{1c89}");
        assert_eq!(lower("\u{1c8a}"), "\u{1c8a}");
        assert_eq!(upper("\u{a7cb}"), "\u{a7cb}");
        // Unicode 15.1 characters whose capitals arrived in Unicode 16 stay put.
        for c in ['\u{19b}', '\u{264}', '\u{a7d3}', '\u{a7d5}'] {
            assert_eq!(upper(&c.to_string()), c.to_string());
        }
        // Final sigma follows Case_Ignorable/Cased: punctuation and symbols
        // block the context, modifier letters and periods are skipped.
        assert_eq!(lower("Α+Σ"), "α+σ");
        assert_eq!(lower("Α.Σ"), "α.ς");
        assert_eq!(lower("ʰΣ"), "ʰσ");
        assert_eq!(lower("ǅΣ"), "ǆς");
        assert_eq!(lower("İ"), "i\u{307}");
        assert_eq!(upper("ß"), "SS");
        assert_eq!(lower("Hello WorLD"), "hello world");
    }

    #[test]
    fn word_boundaries_keep_the_oracles_unicode_15_1_database() {
        let raw = Regex::new(r"^[\p{L}\p{N}]$").unwrap();
        // Regex-syntax 0.8.11 Unicode 16 word characters absent from the pinned
        // CPython 3.13 Unicode 15.1 database; check both ends of every drift range.
        // Extend this diagnostic list when regex-syntax's Unicode tables change.
        for (first, last) in [
            (0x1c89, 0x1c8a),
            (0xa7cb, 0xa7cd),
            (0xa7da, 0xa7dc),
            (0x105c0, 0x105f3),
            (0x10d40, 0x10d65),
            (0x10d6f, 0x10d85),
            (0x10ec2, 0x10ec4),
            (0x11380, 0x11389),
            (0x1138b, 0x1138b),
            (0x1138e, 0x1138e),
            (0x11390, 0x113b5),
            (0x113b7, 0x113b7),
            (0x113d1, 0x113d1),
            (0x113d3, 0x113d3),
            (0x116d0, 0x116e3),
            (0x11bc0, 0x11be0),
            (0x11bf0, 0x11bf9),
            (0x13460, 0x143fa),
            (0x16100, 0x1611d),
            (0x16130, 0x16139),
            (0x16d40, 0x16d6c),
            (0x16d70, 0x16d79),
            (0x18cff, 0x18cff),
            (0x1ccf0, 0x1ccf9),
            (0x1e5d0, 0x1e5ed),
            (0x1e5f0, 0x1e5fa),
        ] {
            for point in [first, last] {
                let c = char::from_u32(point).unwrap();
                assert!(raw.is_match(c.encode_utf8(&mut [0; 4])));
                assert!(!is_word(c), "U+{point:04X}");
            }
        }
        // U+2EBF0..=U+2EE5D (CJK Unified Ideographs Extension I) is `Lo` in
        // Unicode 15.1, so it is a word character and is asserted positively
        // here rather than in the drift list above.
        //
        // The other two 15.1 additions are `So` (U+2FFC..=U+2FFF and U+31EF,
        // ideographic description characters), so they are printable without
        // being word characters -- they stay out of this list.
        for c in ['A', '_', 'é', '²', '\u{4e00}', '\u{2ebf0}', '\u{2ee5d}'] {
            assert!(is_word(c), "U+{:04X}", c as u32);
        }
        for c in ['\u{2ffc}', '\u{31ef}'] {
            assert!(
                !is_word(c),
                "U+{:04X} is So, not a word character",
                c as u32
            );
        }
        for c in ['\u{301}', '\u{200d}', '\u{fe0f}', '\u{1c}'] {
            assert!(!is_word(c));
        }
    }
}
