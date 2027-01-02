// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! kopf's namespace-pattern semantics.
//!
//! kopf's `--namespace` values are PATTERNS, not names: the namespace
//! observer lists the live namespaces and watches those matching any pattern
//! (kopf's `revise_namespaces` over `match_namespace`). A value
//! carrying glob syntax that reaches the watch layer as a literal name
//! matches nothing real — the apiserver rejects the list/watch and the
//! informer never comes up, while the operator reports Running. Resolving
//! the watch scope therefore needs kopf's matcher, ported here exactly.

/// Whether a `--namespace` value is a pattern kopf expands against the live
/// namespaces rather than a specific name it can watch directly.
///
/// kopf's `select_specific_namespaces` treats a value as specific only when
/// it carries none of `! * ? ,`. `[` joins the set
/// because fnmatch interprets it as a character class (a value like
/// `team-[ab]` matches several real namespaces under kopf, and an
/// unterminated `[` matches nothing real — either way it must not become a
/// literal informer scope), and `{` because the claim's own warning already
/// flags it as pattern-looking (`namespace_claim.rs`'s `GLOB_CHARS`).
#[must_use]
pub fn is_pattern(value: &str) -> bool {
    value
        .chars()
        .any(|c| matches!(c, '*' | '?' | '[' | '!' | ',' | '{'))
}

/// kopf's `match_namespace`: the pattern is
/// comma-separated globs; a glob prefixed with `!` excludes; when the first
/// glob is exclusive a catch-all `*` is implied in front of it; after an
/// exclusion, a later inclusive glob re-matches only what the FIRST glob had
/// matched. Matching itself is Python's `fnmatch.fnmatch` (case-sensitive on
/// POSIX).
#[must_use]
pub fn matches(name: &str, pattern: &str) -> bool {
    let mut globs: Vec<&str> = pattern.split(',').map(str::trim).collect();
    if globs.first().is_none_or(|glob| glob.starts_with('!')) {
        globs.insert(0, "*");
    }
    let first_match = fnmatch(name, globs[0]);
    let mut matches = first_match;
    for glob in &globs[1..] {
        if glob.starts_with('!') {
            // Python's `glob.lstrip('!')` strips every leading '!'.
            matches = matches && !fnmatch(name, glob.trim_start_matches('!'));
        } else {
            matches = matches || (first_match && fnmatch(name, glob));
        }
    }
    matches
}

/// Python's `fnmatch.fnmatch` on POSIX (no case folding): `*` matches any
/// run, `?` exactly one char, `[...]` a character class with `!` negation and
/// `a-z` ranges. Memoized over (pattern, name) positions so a `*`-heavy
/// pattern against a long name stays polynomial instead of exponential.
/// Backslash escapes are not special-cased: fnmatch's own translate only
/// normalizes them inside classes, and namespace names are DNS-1123.
fn fnmatch(name: &str, pattern: &str) -> bool {
    fn step(
        pattern: &[char],
        name: &[char],
        memo: &mut [Vec<Option<bool>>],
        pi: usize,
        ni: usize,
    ) -> bool {
        if let Some(known) = memo[pi][ni] {
            return known;
        }
        let matched = match pattern.get(pi) {
            None => ni == name.len(),
            Some('*') => {
                step(pattern, name, memo, pi + 1, ni)
                    || (ni < name.len() && step(pattern, name, memo, pi, ni + 1))
            }
            Some('?') => ni < name.len() && step(pattern, name, memo, pi + 1, ni + 1),
            Some('[') => match parse_class(&pattern[pi..]) {
                Some((negated, members, consumed)) => {
                    ni < name.len()
                        && class_matches(negated, &members, name[ni])
                        && step(pattern, name, memo, pi + consumed, ni + 1)
                }
                // An unterminated '[' is a literal (fnmatch.translate).
                None => {
                    ni < name.len() && name[ni] == '[' && step(pattern, name, memo, pi + 1, ni + 1)
                }
            },
            Some(&literal) => {
                ni < name.len() && name[ni] == literal && step(pattern, name, memo, pi + 1, ni + 1)
            }
        };
        memo[pi][ni] = Some(matched);
        matched
    }
    let pattern: Vec<char> = pattern.chars().collect();
    let name: Vec<char> = name.chars().collect();
    let mut memo = vec![vec![None; name.len() + 1]; pattern.len() + 1];
    step(&pattern, &name, &mut memo, 0, 0)
}

/// Parse the `[...]` class at the head of `pattern` (whose first char is
/// `[`). Returns (negated, member chars, chars consumed including both
/// brackets), or `None` when the class never closes. A `]` immediately after
/// `[` or `[!` is a literal member — fnmatch's translate skips it before
/// scanning for the closer.
fn parse_class(pattern: &[char]) -> Option<(bool, Vec<char>, usize)> {
    let mut index = 1;
    let negated = pattern.get(index) == Some(&'!');
    if negated {
        index += 1;
    }
    let mut members = Vec::new();
    if pattern.get(index) == Some(&']') {
        members.push(']');
        index += 1;
    }
    while let Some(&c) = pattern.get(index) {
        if c == ']' {
            return Some((negated, members, index + 1));
        }
        members.push(c);
        index += 1;
    }
    None
}

/// Regex character-class semantics over the member chars: a `-` with a
/// member on both sides is an inclusive range, anywhere else it is literal.
fn class_matches(negated: bool, members: &[char], c: char) -> bool {
    let mut hit = false;
    let mut index = 0;
    while index < members.len() {
        if index + 2 < members.len() && members[index + 1] == '-' {
            hit = hit || (members[index] <= c && c <= members[index + 2]);
            index += 3;
        } else {
            hit = hit || members[index] == c;
            index += 1;
        }
    }
    hit != negated
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The worked examples from `match_namespace`'s own docstring.
    #[test]
    fn match_namespace_follows_kopfs_glob_algebra() {
        let pattern = "myapp-*, !*-pr-*, *pr-123";
        assert!(matches("myapp-test", pattern));
        assert!(matches("myapp-live", pattern));
        assert!(matches("myapp-pr-123", pattern));
        assert!(!matches("myapp-pr-456", pattern));
        assert!(!matches("otherapp-pr-123", pattern));

        // A leading exclusive implies a catch-all in front of it:
        // "!*-pr-*, *pr-123" ≡ "*, !*-pr-*, *pr-123".
        let pattern = "!*-pr-*, *pr-123";
        assert!(matches("myapp-test", pattern));
        assert!(matches("myapp-live", pattern));
        assert!(matches("myapp-pr-123", pattern));
        assert!(matches("anyapp-anything", pattern));
        assert!(matches("otherapp-pr-123", pattern));
        assert!(!matches("myapp-pr-456", pattern));
    }

    #[test]
    fn fnmatch_wildcards_and_classes() {
        assert!(matches("team-a", "team-*"));
        assert!(matches("team-", "team-*"));
        assert!(!matches("other", "team-*"));
        assert!(matches("team-a1", "team-a?"));
        assert!(!matches("team-a12", "team-a?"));
        assert!(matches("team-a", "team-[ab]"));
        assert!(matches("team-b", "team-[ab]"));
        assert!(!matches("team-c", "team-[ab]"));
        assert!(matches("team-c", "team-[!ab]"));
        assert!(!matches("team-a", "team-[!ab]"));
        assert!(matches("team-m", "team-[a-z]"));
        assert!(!matches("team-A", "team-[a-z]"));
        // A `]` right after the bracket is a literal member.
        assert!(matches("team-]", "team-[]a]"));
        // An unterminated class is a literal '['.
        assert!(matches("team-[ab", "team-[ab"));
        assert!(!matches("team-a", "team-[ab"));
    }

    #[test]
    fn a_value_is_a_pattern_exactly_when_kopf_cannot_use_it_as_a_name() {
        assert!(!is_pattern("alpha"));
        assert!(!is_pattern("team-a.dev"));
        assert!(is_pattern("team-*"));
        assert!(is_pattern("!kube-*"));
        assert!(is_pattern("alpha,beta"));
        assert!(is_pattern("team-[ab]"));
        assert!(is_pattern("team-{a,b}"));
    }
}
