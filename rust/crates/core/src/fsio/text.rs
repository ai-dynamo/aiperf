// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Terminal-safety primitives for printing untrusted text.

/// Make a string safe to print to a terminal: control characters (ANSI/OSC
/// introducers included) and the full [`is_terminal_format_character`] set
/// render as their escape-debug forms.
///
/// This is the escape-debug policy: the text stays reversible, so it suits a
/// diagnostic the reader may want to copy back out (a refused run directory, a
/// hint). Single-line report fields, paths and structural multi-line causes
/// have the companion policies below; all four share the one
/// format/separator table in this module, and secret normalization uses the
/// same rule. A console surface must route through one of these policies
/// rather than re-derive a narrower rule from `char::is_control` (Cc only),
/// which misses the bidi overrides (Cf) and the Zl/Zp line separators.
///
/// Adoption is not complete: the table has one owner, but a surface that never
/// calls these policies keeps its own narrower rule. Each such surface carries
/// its own note beside its check; this module does not enumerate them.
#[must_use]
pub fn terminal_safe(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for character in value.chars() {
        if character.is_control() || is_terminal_format_character(character) {
            out.extend(character.escape_debug());
        } else {
            out.push(character);
        }
    }
    out
}

/// Make a string safe as one line of a line-oriented console report: every
/// control character — the newline included — and every Cf/Zl/Zp character
/// becomes U+FFFD.
///
/// A field is one line of a report, so an authored newline has no structural
/// meaning there and would forge a new line, including one that reads like a
/// passing verdict. This is the single-line companion to [`terminal_safe`],
/// which escapes the same characters instead of replacing them; both share
/// [`is_terminal_format_character`], so there is one table.
#[must_use]
pub fn terminal_safe_field(value: &str) -> String {
    value
        .chars()
        .map(|character| {
            if is_unsafe_on_a_line(character) {
                '\u{FFFD}'
            } else {
                character
            }
        })
        .collect()
}

/// Like [`terminal_safe_field`], but a newline is structural and preserved.
///
/// A decoder's refusal is multi-line by design (a span block and an
/// expected-field list), so replacing its newlines would corrupt exactly the
/// text the reader needs. Authored single values must not use this variant:
/// they use [`terminal_safe_field`] or [`terminal_safe_path`].
#[must_use]
pub fn terminal_safe_cause(value: &str) -> String {
    value
        .chars()
        .map(|character| {
            if character != '\n' && is_unsafe_on_a_line(character) {
                '\u{FFFD}'
            } else {
                character
            }
        })
        .collect()
}

/// Render a path for one line of a console report.
///
/// The filesystem keeps the exact authored path; only the diagnostic echo is
/// neutralized. A console-bound interpolation of a path should use this helper
/// rather than `path.display()`, because a Unix path component can carry a
/// newline, an ESC or a BEL. A console echo that still formats a path
/// directly does not get this protection and should be converted to this helper
/// when touched.
#[must_use]
pub fn terminal_safe_path(path: &std::path::Path) -> String {
    terminal_safe_field(&path.display().to_string())
}

/// Remove the controls and formatting characters guarded by [`terminal_safe`].
/// Normalize diagnostic text before secret matching so later display cleanup
/// cannot reassemble a credential split by invisible characters.
#[must_use]
pub fn strip_display_controls(value: &str) -> String {
    value
        .chars()
        .filter(|character| !is_unsafe_on_a_line(*character))
        .collect()
}

/// Whether a character is unsafe on one line of a console report: a control
/// character (Cc, which includes the newline) or a format/separator character
/// (Cf/Zl/Zp).
fn is_unsafe_on_a_line(character: char) -> bool {
    character.is_control() || is_terminal_format_character(character)
}

/// Whether `character` is terminal-hostile formatting: Unicode format (Cf),
/// line/paragraph separators (Zl/Zp), or the explicitly guarded unassigned
/// default-ignorable code points U+2065 and U+E0000..=U+E001F (except U+E0001,
/// which is already Cf). `char::is_control` (Cc only) lets these through.
///
/// The table covers the complete Cf/Zl/Zp assignment as of Unicode 16 plus
/// those 32 default-ignorables, without a unicode-category dependency. All four
/// console policies and secret normalization share this rule. Narrowing it can
/// let display cleanup reassemble secrets after matching, so preserve the full
/// set.
#[must_use]
pub fn is_terminal_format_character(character: char) -> bool {
    matches!(
        character,
        '\u{00AD}'
            | '\u{0600}'..='\u{0605}'
            | '\u{061C}'
            | '\u{06DD}'
            | '\u{070F}'
            | '\u{0890}'..='\u{0891}'
            | '\u{08E2}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{2028}'..='\u{2029}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{FEFF}'
            | '\u{FFF9}'..='\u{FFFB}'
            | '\u{110BD}'
            | '\u{110CD}'
            | '\u{13430}'..='\u{1343F}'
            | '\u{1BCA0}'..='\u{1BCA3}'
            | '\u{1D173}'..='\u{1D17A}'
            | '\u{E0000}'..='\u{E007F}'
    )
}

/// Damerau-Levenshtein edit distance (adjacent transposition costs one
/// edit) for "did you mean" suggestions. Kept dependency-free; inputs are
/// option/command names of tens of bytes, so the quadratic table is a few
/// hundred cells.
#[must_use]
pub fn damerau_levenshtein(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut table = vec![vec![0usize; b.len() + 1]; a.len() + 1];
    for (i, row) in table.iter_mut().enumerate() {
        row[0] = i;
    }
    for (j, cell) in table[0].iter_mut().enumerate() {
        *cell = j;
    }
    for i in 1..=a.len() {
        for j in 1..=b.len() {
            let substitution = table[i - 1][j - 1] + usize::from(a[i - 1] != b[j - 1]);
            table[i][j] = (table[i - 1][j] + 1)
                .min(table[i][j - 1] + 1)
                .min(substitution);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                table[i][j] = table[i][j].min(table[i - 2][j - 2] + 1);
            }
        }
    }
    table[a.len()][b.len()]
}

/// The closest candidate to `typed`, when it is plausibly a typo: at most
/// `(chars / 3).clamp(1, 2)` edits away, the smallest distance winning and
/// ties broken toward the earliest candidate. Returns `None` for empty
/// input or when no candidate is close enough.
#[must_use]
pub fn closest_match<'a, I>(typed: &str, candidates: I) -> Option<&'a str>
where
    I: IntoIterator<Item = &'a str>,
{
    if typed.is_empty() {
        return None;
    }
    let threshold = (typed.chars().count() / 3).clamp(1, 2);
    candidates
        .into_iter()
        .map(|candidate| (candidate, damerau_levenshtein(typed, candidate)))
        .filter(|(_, distance)| *distance <= threshold)
        .min_by_key(|(_, distance)| *distance)
        .map(|(candidate, _)| candidate)
}

#[cfg(test)]
mod tests {
    use super::{
        closest_match, damerau_levenshtein, terminal_safe, terminal_safe_cause,
        terminal_safe_field, terminal_safe_path,
    };

    /// The hand-rolled recurrence must agree with an independent
    /// implementation. `strsim` is a dev-only oracle: the production crate
    /// stays dependency-free, which is why the implementation exists at all.
    #[test]
    fn damerau_levenshtein_matches_an_independent_osa_implementation() {
        let corpus = [
            "",
            "a",
            "ab",
            "ba",
            "abc",
            "acb",
            "ca",
            "kitten",
            "sitting",
            "profile",
            "profiles",
            "porfile", // codespell:ignore porfile
            "config",
            "confgi", // codespell:ignore confgi
            "validate",
            "validte", // codespell:ignore validte
            "aip",
            "api",
            "benchmark",
            "benchmrk",
        ];
        for a in corpus {
            for b in corpus {
                assert_eq!(
                    damerau_levenshtein(a, b),
                    strsim::osa_distance(a, b),
                    "{a:?} -> {b:?}"
                );
            }
        }
        // Optimal-string-alignment edits a substring at most once, so
        // `ca` -> `abc` costs 3 here where unrestricted Damerau-Levenshtein
        // costs 2. This pins which of the two the crate implements.
        assert_eq!(damerau_levenshtein("ca", "abc"), 3);
        assert_eq!(strsim::damerau_levenshtein("ca", "abc"), 2);
    }

    #[test]
    fn strip_display_controls_normalizes_before_secret_matching() {
        for character in [
            '\u{1}',
            '\n',
            '\u{061c}',
            '\u{200b}',
            '\u{202e}',
            '\u{2066}',
            '\u{feff}',
            '\u{e0001}',
        ] {
            assert_eq!(
                super::strip_display_controls(&format!("canary-{character}private-value")),
                "canary-private-value"
            );
        }
        assert_eq!(super::strip_display_controls("clean text"), "clean text");
    }

    #[test]
    fn default_ignorables_remain_escaped_and_removed_before_secret_matching() {
        for value in std::iter::once(0x2065).chain(0xE0000..=0xE001F) {
            if value == 0xE0001 {
                continue; // Assigned Cf, already covered by the shared table.
            }
            let character = char::from_u32(value).expect("valid scalar");
            let split_secret = format!("sk-a{character}bc");
            assert_eq!(
                terminal_safe(&split_secret),
                format!("sk-a{}bc", character.escape_debug())
            );
            let normalized = super::strip_display_controls(&split_secret);
            assert_eq!(normalized, "sk-abc");
            assert_eq!(normalized.replace("sk-abc", "[REDACTED]"), "[REDACTED]");
        }
    }

    #[test]
    fn terminal_safe_escapes_control_and_format_characters() {
        assert_eq!(terminal_safe("clean text"), "clean text");
        assert_eq!(terminal_safe("a\u{1b}[31mb"), "a\\u{1b}[31mb");
        assert_eq!(terminal_safe("a\u{202e}b"), "a\\u{202e}b");
        assert_eq!(terminal_safe("a\u{200b}b"), "a\\u{200b}b");
        assert_eq!(terminal_safe("a\u{e0001}b"), "a\\u{e0001}b");
        assert_eq!(terminal_safe("a\tb"), "a\\tb");
    }

    /// Pin the 52 assigned Cf code points that must be treated as terminal-hostile.
    #[test]
    fn terminal_safe_covers_every_assigned_format_character() {
        let format_characters = [
            '\u{00AD}',
            '\u{0600}',
            '\u{0601}',
            '\u{0602}',
            '\u{0603}',
            '\u{0604}',
            '\u{0605}',
            '\u{06DD}',
            '\u{070F}',
            '\u{0890}',
            '\u{0891}',
            '\u{08E2}',
            '\u{180E}',
            '\u{206A}',
            '\u{206B}',
            '\u{206C}',
            '\u{206D}',
            '\u{206E}',
            '\u{206F}',
            '\u{FFF9}',
            '\u{FFFA}',
            '\u{FFFB}',
            '\u{110BD}',
            '\u{110CD}',
            '\u{13430}',
            '\u{13431}',
            '\u{13432}',
            '\u{13433}',
            '\u{13434}',
            '\u{13435}',
            '\u{13436}',
            '\u{13437}',
            '\u{13438}',
            '\u{13439}',
            '\u{1343A}',
            '\u{1343B}',
            '\u{1343C}',
            '\u{1343D}',
            '\u{1343E}',
            '\u{1343F}',
            '\u{1BCA0}',
            '\u{1BCA1}',
            '\u{1BCA2}',
            '\u{1BCA3}',
            '\u{1D173}',
            '\u{1D174}',
            '\u{1D175}',
            '\u{1D176}',
            '\u{1D177}',
            '\u{1D178}',
            '\u{1D179}',
            '\u{1D17A}',
        ];
        assert_eq!(
            format_characters.len(),
            52,
            "the table must cover all 52 assigned Cf code points"
        );
        for character in format_characters {
            assert!(
                super::is_terminal_format_character(character),
                "U+{:04X} is an assigned Cf character and must be treated as terminal-hostile",
                u32::from(character)
            );
            assert_eq!(
                terminal_safe(&format!("a{character}b")),
                format!("a{}b", character.escape_debug()),
                "U+{:04X} must not reach the terminal raw",
                u32::from(character)
            );
            assert_eq!(
                super::strip_display_controls(&format!("canary-{character}value")),
                "canary-value",
                "U+{:04X} must not survive secret normalization",
                u32::from(character)
            );
        }
    }

    /// Exact scalar snapshot: Unicode 16 Cf/Zl/Zp (172), plus the 32
    /// explicitly guarded unassigned default-ignorables. Enumerating every
    /// scalar also catches accidental widening, not just lost range endpoints.
    #[test]
    fn terminal_format_table_matches_the_complete_scalar_snapshot() {
        let ranges = [
            (0x00AD, 0x00AD),
            (0x0600, 0x0605),
            (0x061C, 0x061C),
            (0x06DD, 0x06DD),
            (0x070F, 0x070F),
            (0x0890, 0x0891),
            (0x08E2, 0x08E2),
            (0x180E, 0x180E),
            (0x200B, 0x200F),
            (0x2028, 0x202E),
            (0x2060, 0x206F),
            (0xFEFF, 0xFEFF),
            (0xFFF9, 0xFFFB),
            (0x110BD, 0x110BD),
            (0x110CD, 0x110CD),
            (0x13430, 0x1343F),
            (0x1BCA0, 0x1BCA3),
            (0x1D173, 0x1D17A),
            (0xE0000, 0xE007F),
        ];
        let expected: Vec<u32> = ranges
            .iter()
            .flat_map(|&(start, end)| start..=end)
            .collect();
        assert_eq!(expected.len(), 204);
        let actual: Vec<u32> = (0..=0x10FFFF)
            .filter_map(char::from_u32)
            .filter(|&character| super::is_terminal_format_character(character))
            .map(u32::from)
            .collect();
        assert_eq!(actual, expected, "terminal format scalar set drifted");
        for (start, end) in ranges {
            for neighbor in [start - 1, end + 1] {
                let character = char::from_u32(neighbor).expect("valid boundary neighbor");
                assert!(!super::is_terminal_format_character(character));
            }
        }
        for value in expected {
            let character = char::from_u32(value).expect("valid guarded scalar");
            assert_eq!(
                terminal_safe(&format!("a{character}b")),
                format!("a{}b", character.escape_debug())
            );
            assert_eq!(
                super::strip_display_controls(&format!("a{character}b")),
                "ab"
            );
        }
    }

    #[test]
    fn damerau_levenshtein_counts_transposition_as_one_edit() {
        assert_eq!(damerau_levenshtein("chatt", "chat"), 1);
        assert_eq!(damerau_levenshtein("chat", "chat"), 0);
        assert_eq!(damerau_levenshtein("", "chat"), 4);
        assert_eq!(damerau_levenshtein("mooncake", "mooncake_trace"), 6);
    }

    #[test]
    fn closest_match_prefers_the_nearest_candidate() {
        let candidates = ["chat", "completions", "embeddings"];
        assert_eq!(closest_match("chatt", candidates), Some("chat"));
        assert_eq!(closest_match("embeddng", candidates), Some("embeddings"));
        assert_eq!(closest_match("zzz-unrelated", candidates), None);
        assert_eq!(closest_match("", candidates), None);
    }

    /// The single-line field sanitizer replaces every control character,
    /// including the newline, so authored content cannot forge a line.
    #[test]
    fn terminal_safe_field_replaces_the_newline_and_controls() {
        const AUTHORED: &str = "plan\u{1b}[2J\u{7}\nOK: 0 errors, 0 warning(s).";
        let safe = terminal_safe_field(AUTHORED);
        assert!(!safe.contains('\u{1b}'), "{safe:?}");
        assert!(!safe.contains('\u{7}'), "{safe:?}");
        assert!(!safe.contains('\n'), "{safe:?}");
        assert!(safe.contains("plan\u{FFFD}[2J"), "{safe:?}");
        assert_eq!(terminal_safe_field("clean text"), "clean text");
    }

    /// The cause sanitizer keeps a decoder's structural newline but replaces
    /// the terminal hazards around it.
    #[test]
    fn terminal_safe_cause_keeps_the_newline_and_replaces_controls() {
        let safe = terminal_safe_cause("first\nsecond\u{1b}[31m");
        assert_eq!(safe, "first\nsecond\u{FFFD}[31m");
    }

    /// The widened table covers the Cf/Zl/Zp characters the previous table
    /// missed (soft hyphen, Arabic number signs, interlinear annotation).
    #[test]
    fn terminal_safe_field_replaces_the_widened_format_table_members() {
        // Spot checks of the widened members plus the 32 unassigned code points
        // a terminal still honours as invisible layout hazards (U+2065, U+E0000
        // and U+E0002..=U+E001F); the ranges themselves are covered by
        // `widened_format_table_also_applies_to_escaping_and_secret_normalization`
        // and by the graph console's own table test.
        for character in [
            '\u{00AD}',
            '\u{0600}',
            '\u{0605}',
            '\u{FFF9}',
            '\u{FFFB}',
            '\u{2065}',
            '\u{E0000}',
            '\u{E001F}',
        ] {
            assert_eq!(
                terminal_safe_field(&format!("a{character}b")),
                "a\u{FFFD}b",
                "U+{:04X} must be replaced",
                character as u32
            );
        }
    }

    #[test]
    fn widened_format_table_also_applies_to_escaping_and_secret_normalization() {
        for (character, escaped) in [
            ('\u{00ad}', "\\u{ad}"),
            ('\u{0600}', "\\u{600}"),
            ('\u{fff9}', "\\u{fff9}"),
        ] {
            let authored = format!("a{character}b");
            assert_eq!(terminal_safe(&authored), format!("a{escaped}b"));
            assert_eq!(super::strip_display_controls(&authored), "ab");
        }
        assert_eq!(terminal_safe("ordinary-model"), "ordinary-model");
        assert_eq!(
            super::strip_display_controls("ordinary-model"),
            "ordinary-model"
        );
    }

    /// A path is rendered through the field rule: the authored directory name
    /// is still named, with the hazard replaced.
    #[test]
    fn terminal_safe_path_neutralizes_an_authored_directory() {
        let path = std::path::Path::new("plan\u{1b}[2J\u{7}\nOK: 0 errors.");
        let safe = terminal_safe_path(path);
        assert!(!safe.contains('\u{1b}'), "{safe:?}");
        assert!(!safe.contains('\u{7}'), "{safe:?}");
        assert!(!safe.contains('\n'), "{safe:?}");
        assert!(safe.contains("plan\u{FFFD}[2J"), "{safe:?}");
    }
}
