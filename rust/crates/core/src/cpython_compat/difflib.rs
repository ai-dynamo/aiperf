// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CPython `difflib` matching semantics.
//!
//! The pinned oracle frontend (cyclopts 4.x) builds every "did you mean"
//! suggestion with `difflib.get_close_matches`, so any native surface that
//! reproduces an oracle diagnostic selects its suggestion with the same
//! algorithm. [`ratio`] is `SequenceMatcher(None, candidate, key).ratio()`;
//! [`get_close_matches`] is `difflib.get_close_matches(key, candidates, n,
//! cutoff)`.
//!
//! **Pin.** `difflib` has been algorithmically stable across CPython 3.x.
//! These primitives were verified differentially against CPython 3.12.16, the
//! interpreter of the oracle venv built from the pinned oracle revision, which
//! is the implementation whose diagnostics they reproduce. The `autojunk`
//! heuristic is not emulated: it engages only when the searched sequence
//! (`key`) has at least 200 elements, so a caller that can receive a token of
//! that length would diverge from CPython here.
//!
//! **Order matters.** `SequenceMatcher.ratio` is asymmetric: `get_close_matches`
//! sets seq1 to the candidate and seq2 to the searched word, so [`ratio`]
//! takes `(candidate, key)` in that order. Swapping the arguments changes the
//! selected suggestion for real inputs (`sweep`/`sepwep` scores 8/11 one way
//! and 6/11 the other); the unit tests pin the executed counterexamples.

/// CPython `difflib.SequenceMatcher(None, candidate, key).ratio()`.
///
/// `2*M/T` with `M` the summed length of the recursively found longest
/// contiguous matching blocks and `T` the summed length of both sequences.
/// Matching is over Unicode scalar values (Python `str` semantics), not bytes,
/// so multibyte characters do not inflate the denominator.
#[must_use]
pub fn ratio(candidate: &str, key: &str) -> f64 {
    let (a, b): (Vec<char>, Vec<char>) = (candidate.chars().collect(), key.chars().collect());
    let total = a.len() + b.len();
    if total == 0 {
        return 1.0;
    }
    2.0 * matching_blocks_len(&a, &b) as f64 / total as f64
}

/// The summed length of the matching blocks, found by recursing on the prefix
/// and suffix around each longest match.
///
/// The recursion depth is bounded by `min(a.len(), b.len())` (every level
/// consumes at least one matched element), so it matches CPython's result for
/// any input; CPython's own iterative queue exists to keep that depth off the
/// call stack. Callers here match short tokens against short names.
fn matching_blocks_len(a: &[char], b: &[char]) -> usize {
    match find_longest_match(a, b) {
        (_, _, 0) => 0,
        (i, j, size) => {
            size + matching_blocks_len(&a[..i], &b[..j])
                + matching_blocks_len(&a[i + size..], &b[j + size..])
        }
    }
}

/// `difflib`'s `find_longest_match`: the longest contiguous matching block;
/// ties keep the earliest position in `a`, then in `b`.
fn find_longest_match(a: &[char], b: &[char]) -> (usize, usize, usize) {
    let (mut best_i, mut best_j, mut best_size) = (0, 0, 0);
    for (i, &ca) in a.iter().enumerate() {
        for (j, &cb) in b.iter().enumerate() {
            if ca == cb {
                let mut size = 1;
                while i + size < a.len() && j + size < b.len() && a[i + size] == b[j + size] {
                    size += 1;
                }
                if size > best_size {
                    best_i = i;
                    best_j = j;
                    best_size = size;
                }
            }
        }
    }
    (best_i, best_j, best_size)
}

/// CPython `difflib.get_close_matches(key, candidates, n, cutoff)`.
///
/// Keeps every candidate whose [`ratio`] reaches `cutoff`, ordered by
/// descending ratio with ties broken toward the lexicographically larger
/// candidate (`heapq.nlargest` over `(ratio, candidate)` tuples), and returns
/// at most `n` of them. `difflib`'s `real_quick_ratio`/`quick_ratio`
/// pre-filters are upper bounds on [`ratio`] and never change the selected
/// set, so they are not emulated.
///
/// CPython raises `ValueError` for `n == 0` or a `cutoff` outside `[0, 1]`;
/// this primitive does not validate them, so callers pass constants in range.
#[must_use]
pub fn get_close_matches<'a, I>(key: &str, candidates: I, n: usize, cutoff: f64) -> Vec<&'a str>
where
    I: IntoIterator<Item = &'a str>,
{
    let mut scored: Vec<(f64, &'a str)> = candidates
        .into_iter()
        .map(|candidate| (ratio(candidate, key), candidate))
        .filter(|(score, _)| *score >= cutoff)
        .collect();
    scored.sort_by(|(left_score, left), (right_score, right)| {
        right_score
            .partial_cmp(left_score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| right.cmp(left))
    });
    scored.truncate(n);
    scored.into_iter().map(|(_, candidate)| candidate).collect()
}

#[cfg(test)]
mod tests {
    use super::{get_close_matches, ratio};

    /// `difflib`'s documented example plus the block-recursion cases the
    /// envelope-key port pinned.
    #[test]
    fn ratio_matches_cpython_sequence_matcher() {
        // difflib docs: SequenceMatcher(None, 'tide', 'diet').ratio() == 0.25
        // (one matching character over eight).
        assert_eq!(ratio("tide", "diet"), 0.25);
        assert_eq!(ratio("abcd", "abcd"), 1.0);
        assert_eq!(ratio("", ""), 1.0);
        assert_eq!(ratio("abc", ""), 0.0);
        // 'sweeps' vs 'sweep': one shared block of five over eleven.
        assert_eq!(ratio("sweeps", "sweep"), 10.0 / 11.0);
        // Recursion: 'abcXab' vs 'abcYab' finds both blocks.
        assert_eq!(ratio("abcXab", "abcYab"), 10.0 / 12.0);
        // Unicode: Python matches characters, not UTF-8 bytes — the é pair
        // must not inflate the denominator.
        assert_eq!(ratio("sweep", "sweéé"), 0.6);
    }

    /// The comparison is asymmetric, and callers must pass the candidate
    /// first. Executed CPython 3.12.16 values.
    #[test]
    fn ratio_is_asymmetric_in_the_candidate_first_order() {
        assert_eq!(ratio("sweep", "sepwep"), 8.0 / 11.0);
        assert_eq!(ratio("sepwep", "sweep"), 6.0 / 11.0);
        assert_eq!(ratio("multi_run", "multinrn"), 14.0 / 17.0);
        assert_eq!(ratio("multiRun", "multinrn"), 0.75);
        assert_eq!(ratio("random_seed", "randomseed"), 20.0 / 21.0);
        assert_eq!(ratio("randomSeed", "randomseed"), 0.9);
    }

    /// Executed CPython `get_close_matches` results: the cutoff filter, the
    /// `n` truncation, and the lexicographically-larger tie-break.
    #[test]
    fn get_close_matches_matches_cpython() {
        let candidates = ["abd", "abe"];
        assert_eq!(get_close_matches("abc", candidates, 1, 0.6), ["abe"]);
        assert_eq!(get_close_matches("abc", candidates, 2, 0.6), ["abe", "abd"]);
        assert_eq!(get_close_matches("abc", candidates, 5, 0.6), ["abe", "abd"]);
        // Below the cutoff: nothing is suggested.
        assert!(get_close_matches("xyzzy", ["chat", "config"], 1, 0.6).is_empty());
        // The oracle's command-typo cases (cutoff 0.6, n=1).
        let commands = ["chat", "plugins", "profile", "analyze-trace"];
        assert_eq!(get_close_matches("chatttt", commands, 1, 0.6), ["chat"]);
        assert_eq!(
            get_close_matches("pluginsssss", commands, 1, 0.6),
            ["plugins"]
        );
        assert_eq!(
            get_close_matches("kube-profil", commands, 1, 0.6),
            ["profile"]
        );
        assert_eq!(
            get_close_matches("analze-trace", commands, 1, 0.6),
            ["analyze-trace"]
        );
    }
}
