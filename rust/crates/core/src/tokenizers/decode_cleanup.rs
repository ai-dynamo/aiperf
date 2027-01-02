// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Tokenizer-owned post-decode text cleanup.
//!
//! transformers normalizes detokenized text with `clean_up_tokenization` when a
//! repository's `tokenizer_config.json` asks for it. The rule belongs to the
//! tokenizer that resolved the repository metadata, so it is resolved once at
//! load and applied by that tokenizer's `decode`.

use serde_json::Value;

/// The detokenizer model family, as far as the cleanup gate needs it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DecoderModel {
    /// Byte-pair encoding: cleanup would corrupt byte-level output.
    Bpe,
    /// Any other model (WordPiece, Unigram, WordLevel).
    Other,
}

/// Text cleanup a tokenizer applies after decoding token ids.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum DecodeCleanup {
    /// Return the decoder's text unchanged.
    #[default]
    Verbatim,
    /// transformers' `PreTrainedTokenizerBase.clean_up_tokenization`.
    TransformersSpaces,
}

impl DecodeCleanup {
    /// transformers' effective decode cleanup (pinned oracle venv,
    /// transformers 5.15 `TokenizersBackend._decode`):
    /// `clean_up_tokenization_spaces` from `tokenizer_config.json` (default
    /// `false`), skipped for a BPE model unless
    /// `clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output`
    /// forces it.
    pub(crate) fn from_tokenizer_config(config: Option<&Value>, model: DecoderModel) -> Self {
        let flag = |key: &str| {
            config
                .and_then(|config| config.get(key))
                .and_then(Value::as_bool)
                .unwrap_or(false)
        };
        let enabled = flag("clean_up_tokenization_spaces")
            && (model != DecoderModel::Bpe
                || flag("clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output"));
        if enabled {
            Self::TransformersSpaces
        } else {
            Self::Verbatim
        }
    }

    /// Apply this cleanup to decoded text.
    pub(crate) fn apply(self, text: String) -> String {
        match self {
            Self::Verbatim => text,
            Self::TransformersSpaces => transformers_spaces(text),
        }
    }
}

/// transformers' `clean_up_tokenization` substitutions, in application order.
///
/// The order is the contract: an earlier substitution can create a later one's
/// match, so this must stay a sequence of whole-string passes rather than a
/// single scan. For example `"  ' s"` becomes `" 's"` after `" ' " -> "'"`,
/// which the following `" 's" -> "'s"` then matches, yielding `"'s"`; a
/// one-pass scan that only looks at the original text would stop at `" 's"`.
const TRANSFORMERS_SPACE_SUBSTITUTIONS: [(&str, &str); 10] = [
    (" .", "."),
    (" ?", "?"),
    (" !", "!"),
    (" ,", ","),
    (" ' ", "'"),
    (" n't", "n't"),
    (" 'm", "'m"),
    (" 's", "'s"),
    (" 've", "'ve"),
    (" 're", "'re"),
];

/// Apply the substitutions above with one reusable buffer instead of a fresh
/// `String` per pass: `str::replace` allocates a new `String` for every call,
/// so the chained form cost ten allocations per decode. The emitted bytes are
/// identical to `text.replace(from, to)` applied in order.
fn transformers_spaces(text: String) -> String {
    // Every pattern begins with a space, so text without one is already clean.
    if !text.as_bytes().contains(&b' ') {
        return text;
    }
    let mut current = text;
    let mut scratch = String::new();
    for (from, to) in TRANSFORMERS_SPACE_SUBSTITUTIONS {
        // `str::replace` is the identity when `from` is absent; skip the copy so
        // the common case pays only a scan.
        if !current.contains(from) {
            continue;
        }
        scratch.clear();
        scratch.reserve(current.len());
        replace_into(&current, from, to, &mut scratch);
        std::mem::swap(&mut current, &mut scratch);
    }
    current
}

/// Append `haystack` with every non-overlapping, left-to-right occurrence of
/// `from` replaced by `to`, matching `str::replace`'s traversal exactly.
fn replace_into(haystack: &str, from: &str, to: &str, out: &mut String) {
    let mut last_end = 0;
    for (start, matched) in haystack.match_indices(from) {
        out.push_str(&haystack[last_end..start]);
        out.push_str(to);
        last_end = start + matched.len();
    }
    out.push_str(&haystack[last_end..]);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cleanup_follows_the_transformers_bpe_gate() {
        let enabled = serde_json::json!({"clean_up_tokenization_spaces": true});
        let forced = serde_json::json!({
            "clean_up_tokenization_spaces": true,
            "clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output": true,
        });
        let resolve = DecodeCleanup::from_tokenizer_config;
        // Non-BPE honors the flag; BPE ignores it unless forced; an absent key
        // or config means no cleanup.
        assert_eq!(
            resolve(Some(&enabled), DecoderModel::Other),
            DecodeCleanup::TransformersSpaces
        );
        assert_eq!(
            resolve(Some(&enabled), DecoderModel::Bpe),
            DecodeCleanup::Verbatim
        );
        assert_eq!(
            resolve(Some(&forced), DecoderModel::Bpe),
            DecodeCleanup::TransformersSpaces
        );
        assert_eq!(
            resolve(Some(&serde_json::json!({})), DecoderModel::Other),
            DecodeCleanup::Verbatim
        );
        assert_eq!(resolve(None, DecoderModel::Other), DecodeCleanup::Verbatim);
    }

    #[test]
    fn transformers_spaces_match_oracle_wordpiece_decode() {
        // Pinned oracle venv (transformers 5.15): BAAI/bge-small-en-v1.5
        // backend decode vs `Tokenizer.decode` of the same ids.
        let cleanup = DecodeCleanup::TransformersSpaces;
        assert_eq!(
            cleanup.apply("hello, world. it is n ' t so! ok? yes".into()),
            "hello, world. it isn't so! ok? yes"
        );
        assert_eq!(
            cleanup.apply("a . b ? c ! d , e i 'm f 's g 've h 're".into()),
            "a. b? c! d, e i'm f's g've h're"
        );
        assert_eq!(DecodeCleanup::Verbatim.apply("a . b".into()), "a . b");
    }

    /// The chained `str::replace` reference form of this cleanup: the
    /// buffer-reusing implementation must reproduce it byte for byte.
    fn chained_reference(text: &str) -> String {
        text.replace(" .", ".")
            .replace(" ?", "?")
            .replace(" !", "!")
            .replace(" ,", ",")
            .replace(" ' ", "'")
            .replace(" n't", "n't")
            .replace(" 'm", "'m")
            .replace(" 's", "'s")
            .replace(" 've", "'ve")
            .replace(" 're", "'re")
    }

    #[test]
    fn transformers_spaces_match_the_chained_reference() {
        let cases = [
            "",
            " ",
            "no spaces at all",
            "hello, world. it is n ' t so! ok? yes",
            "a . b ? c ! d , e i 'm f 's g 've h 're",
            // Substitutions that create a later substitution's match.
            "  ' s",
            "  've",
            "  're",
            "  n't",
            "  'm",
            "  ' ",
            "x  ' s y  ' ve z",
            // Overlapping / adjacent patterns and repeated punctuation.
            " . .",
            "a . ? ! ,",
            " n't n't",
            " ' ' ",
            "  .",
            " .'",
            "a . 's b",
            "i ' s ' s",
            " ' ' s",
            "n't n't n't",
            " . ? ! , ' ' n't 'm 's 've 're",
            // Non-ASCII neighbours, to pin byte-index handling.
            "café . naïve ? über ! 日本 , ok",
            "  ' s café  ' ve",
        ];
        for case in cases {
            assert_eq!(
                DecodeCleanup::TransformersSpaces.apply(case.to_string()),
                chained_reference(case),
                "mismatch for {case:?}"
            );
        }
    }
}
