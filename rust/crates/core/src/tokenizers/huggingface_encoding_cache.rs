// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Construction-time eligibility from the actual, post-merge HF pipeline.
//!
//! The allowlist proves the same cut as `encoding_cache`: BEFORE a space that
//! follows an ASCII non-whitespace byte and precedes an ASCII letter. Each
//! pattern starts the next letter match at that space; no alternative consumes
//! it from the preceding match. The trailing-whitespace lookahead sees the same
//! non-whitespace on either side of the cut. ByteLevel must neither insert a
//! prefix nor split again, and added tokens must neither cross a cut nor
//! strip/context-match its neighbors. BPE is confined to pre-tokenizer pieces,
//! including when `ignore_merges` is enabled.
//!
//! Normalization is either absent or exactly NFC. NFC composes combining marks
//! onto a preceding starter; the cut sits on an ASCII space (a starter with
//! combining class 0) between an ASCII non-whitespace predecessor and an ASCII
//! letter successor, and ASCII characters are NFC-stable, so no composition
//! crosses the cut and per-piece normalization equals whole-text normalization.
//! Empty-string BPE affixes (`continuing_subword_prefix`/`end_of_word_suffix`)
//! are accepted as the identity affixes they are; any non-empty affix rewrites
//! subword spellings inside pieces and stays rejected.
//!
//! Unknown pipelines keep full encoding. Corpus reuse needs determinism and
//! content identity, not this stronger split proof, so deterministic WordPiece,
//! Unigram, WordLevel and non-allowlisted BPE models still share corpus work.

use serde_json::Value;

const GPT2: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const CL100K: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const O200K: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    "|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?",
    "|",
    r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);
/// Qwen2/Qwen3 (`Qwen2Tokenizer` repositories, also MiMo and the Qwen distill
/// derivatives): the case-insensitive contraction branch over GPT2-style
/// letter classes with a single-digit number branch. The cut argument is the
/// CL100K one: the letter branch starts the next match at the space, and no
/// alternative consumes the space from the preceding match.
const QWEN2: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Qwen3.5+ extends the Qwen2 letter classes with combining marks (`\p{M}`).
/// The cut sits between ASCII characters, which are never marks, so the wider
/// classes do not change the boundary argument.
const QWEN35: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
/// Nemotron-3 (`nemotron_h`): the o200k letter-class structure without the
/// contraction suffixes and with a single-digit number branch. Both letter
/// branches start the next match at the cut's space.
const NEMO: &str = concat!(
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+",
    "|",
    r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*",
    r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
);

/// Every pre-tokenization regex with a proven cut.
const PROVEN_PATTERNS: &[&str] = &[GPT2, CL100K, O200K, QWEN2, QWEN35, NEMO];

/// Hash the exact in-memory tokenizer, including class overrides and merged
/// added tokens. Sorting object keys avoids randomized vocab map iteration.
/// No pathname, model name, decoder metadata or later file read is authority.
pub(super) fn corpus_identity(pipeline: &mut Value) -> Option<String> {
    let model = &pipeline["model"];
    match model["type"].as_str()? {
        "BPE" if !model["dropout"].is_null() && model["dropout"].as_f64() != Some(0.0) => {
            return None;
        }
        "BPE" | "WordPiece" | "WordLevel" | "Unigram" => {}
        _ => return None,
    }
    pipeline.sort_all_objects();
    let bytes = serde_json::to_vec(pipeline).ok()?;
    Some(format!("hf:effective-v1:{}", blake3::hash(&bytes)))
}

/// Accept only audited pre-tokenizer layouts, not model/repository names.
pub(super) fn can_split(pipeline: &Value) -> bool {
    let model = &pipeline["model"];
    if model["type"] != "BPE"
        || (!model["dropout"].is_null() && model["dropout"].as_f64() != Some(0.0))
        || !is_identity_affix(&model["continuing_subword_prefix"])
        || !is_identity_affix(&model["end_of_word_suffix"])
        || !is_proven_normalizer(&pipeline["normalizer"])
        || !(pipeline["post_processor"].is_null()
            || pipeline["post_processor"]["type"] == "ByteLevel")
    {
        return false;
    }
    let Some(added) = pipeline["added_tokens"].as_array() else {
        return false;
    };
    if !added.iter().all(|token| {
        token["content"]
            .as_str()
            .is_some_and(|text| !text.is_empty() && !text.chars().any(char::is_whitespace))
            && ["single_word", "lstrip", "rstrip", "normalized"]
                .iter()
                .all(|flag| token[*flag] == false)
    }) {
        return false;
    }
    let pre = &pipeline["pre_tokenizer"];
    // ByteLevel's internal regex is exactly GPT2 in tokenizers 0.23.2.
    // Its pin is checked against the compiled dependency source in tests.
    if byte_level(pre, true) {
        return true;
    }
    let Some(parts) = pre["pretokenizers"].as_array() else {
        return false;
    };
    pre["type"] == "Sequence"
        && parts.len() == 2
        && parts[0]["type"] == "Split"
        && parts[0]["behavior"] == "Isolated"
        && parts[0]["invert"] == false
        && parts[0]["pattern"]["Regex"]
            .as_str()
            .is_some_and(|pattern| PROVEN_PATTERNS.contains(&pattern))
        && byte_level(&parts[1], false)
}

/// An absent or empty BPE affix: `""` is the identity in subword assembly
/// (`prefix + symbol` / `symbol + suffix`), while any non-empty affix rewrites
/// subword spellings and is unproven at the cut.
fn is_identity_affix(value: &Value) -> bool {
    value.is_null() || value.as_str().is_some_and(str::is_empty)
}

/// Normalization proven to distribute over the cut: absent, or NFC (canonical
/// composition). See the module documentation for the composition argument.
fn is_proven_normalizer(value: &Value) -> bool {
    // NFC is fieldless in the pinned tokenizers release; reject any extra
    // fields rather than trusting the version pin alone.
    value.is_null() || (value["type"] == "NFC" && value.as_object().is_some_and(|o| o.len() == 1))
}

fn byte_level(value: &Value, use_regex: bool) -> bool {
    value["type"] == "ByteLevel"
        && value["add_prefix_space"] == false
        && value["use_regex"] == use_regex
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn pipeline(pattern: &str) -> Value {
        pipeline_with(pattern, false)
    }

    /// `nfc` mirrors the real Qwen-family serialization: an NFC normalizer and
    /// empty-string BPE affixes.
    fn pipeline_with(pattern: &str, nfc: bool) -> Value {
        let mut value = json!({
            "model": {"type": "BPE", "dropout": null},
            "added_tokens": [],
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": pattern}, "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": false}
            ]}
        });
        if nfc {
            value["normalizer"] = json!({"type": "NFC"});
            value["model"]["continuing_subword_prefix"] = json!("");
            value["model"]["end_of_word_suffix"] = json!("");
        }
        value
    }

    #[test]
    fn bytelevel_dependency_pattern_is_pinned() {
        // Other platforms' unbuilt dependencies need not be cached offline.
        // Keep Cargo's actual source resolution for the compiled target.
        let output = std::process::Command::new(env!("CARGO"))
            .args([
                "metadata",
                "--locked",
                "--offline",
                "--filter-platform",
                env!("AIPERF_TOKENIZERS_TARGET"),
                "--format-version",
                "1",
                "--manifest-path",
            ])
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/Cargo.toml"))
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            concat!(
                "offline Cargo metadata must resolve the compiled dependency source for {} ({}).\n",
                "Offline source checks require the complete workspace dependency cache, ",
                "including excluded packages. Run `cargo fetch --locked --target {}` ",
                "before these tests.\n{}"
            ),
            env!("AIPERF_TOKENIZERS_TARGET"),
            output.status,
            env!("AIPERF_TOKENIZERS_TARGET"),
            String::from_utf8_lossy(&output.stderr)
        );
        let metadata: Value = serde_json::from_slice(&output.stdout).unwrap();
        let packages: Vec<_> = metadata["packages"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|package| package["name"] == "tokenizers")
            .collect();
        assert_eq!(packages.len(), 1);
        // Audited against 0.23.2 when the workspace moved to the latest
        // frontend-crates triple: the GPT2 regex, the three printable ranges,
        // the `256 + n` fill and the raw-bytes fallback asserted below are all
        // unchanged, and `DenseByteDecoder::char_to_byte` still reproduces them.
        assert_eq!(
            packages[0]["version"], "0.23.2",
            "re-audit ByteLevel before upgrading"
        );
        let manifest = std::path::Path::new(packages[0]["manifest_path"].as_str().unwrap());
        let source = std::fs::read_to_string(
            manifest
                .parent()
                .unwrap()
                .join("src/pre_tokenizers/byte_level.rs"),
        )
        .unwrap();
        assert!(source.contains(&format!("SysRegex::new(r\"{GPT2}\")")));
        // The dense decode table in `huggingface.rs` replicates this exact
        // byte->unicode assignment and the all-or-nothing raw-bytes fallback.
        for needle in [
            "bs.extend(b'!'..=b'~')",
            "bs.extend(b'\\xA1'..=b'\\xAC')",
            "bs.extend(b'\\xAE'..=b'\\xFF')",
            "cs.push(u32::pow(2, 8) + n)",
            ".unwrap_or_else(|| t.as_bytes().to_vec())",
        ] {
            assert!(source.contains(needle), "byte_level.rs drifted: {needle}");
        }
    }

    fn write_fixture(directory: &std::path::Path, pattern: Option<&str>, nfc: bool) {
        use std::collections::BTreeMap;
        let mut alphabet: Vec<_> = tokenizers::pre_tokenizers::byte_level::ByteLevel::alphabet()
            .into_iter()
            .collect();
        alphabet.sort_unstable();
        let mut vocab: BTreeMap<String, u32> = alphabet
            .into_iter()
            .enumerate()
            .map(|(id, ch)| (ch.to_string(), id as u32))
            .collect();
        let merges = [
            ["A", "l"],
            ["Al", "p"],
            ["h", "a"],
            ["Alp", "ha"],
            ["Ġ", "Alpha"],
            ["a", "Ġ"],
        ];
        for (index, [a, b]) in merges.iter().enumerate() {
            vocab.insert(format!("{a}{b}"), 256 + index as u32);
        }
        let mut value = pipeline_with(pattern.unwrap_or(GPT2), nfc);
        value["version"] = json!("1.0");
        value["model"]["vocab"] = json!(vocab);
        value["model"]["merges"] = json!(merges);
        value["decoder"] = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true});
        if pattern.is_none() {
            value["pre_tokenizer"] = json!({"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true});
        }
        std::fs::write(
            directory.join("tokenizer.json"),
            serde_json::to_vec(&value).unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn effective_identity_covers_merged_config_and_class_override() {
        use crate::model::exchange::TextTokenizer;
        use crate::tokenizers::HuggingFaceTokenizer;
        let directory = tempfile::tempdir().unwrap();
        write_fixture(directory.path(), Some(O200K), false);
        let path = directory.path().join("tokenizer.json");
        let original = HuggingFaceTokenizer::from_file(&path).unwrap();
        let key = original.corpus_cache_key().unwrap();
        assert!(original.create_encoder().is_some());
        assert_eq!(
            Some(key.clone()),
            HuggingFaceTokenizer::from_file(&path)
                .unwrap()
                .corpus_cache_key()
        );
        let config = directory.path().join("tokenizer_config.json");
        std::fs::write(&config, r#"{"added_tokens_decoder":{"262":{"content":"<extra>","special":true,"rstrip":true}}}"#).unwrap();
        let merged = HuggingFaceTokenizer::from_file(&path).unwrap();
        assert_ne!(Some(key.clone()), merged.corpus_cache_key());
        assert!(merged.create_encoder().is_none());
        assert_ne!(
            original.encode("<extra> Alpha").unwrap(),
            merged.encode("<extra> Alpha").unwrap()
        );
        std::fs::write(&config, r#"{"tokenizer_class":"LlamaTokenizer"}"#).unwrap();
        let llama = HuggingFaceTokenizer::from_directory(directory.path()).unwrap();
        assert_ne!(Some(key), llama.corpus_cache_key());
        assert!(llama.create_encoder().is_none());
    }

    fn assert_piece_equivalence(exhaustive: bool) {
        use crate::model::exchange::TextTokenizer;
        use crate::tokenizers::HuggingFaceTokenizer;
        let fragments = [
            "",
            "a",
            "Z",
            " Alpha",
            " can't",
            " I'LL",
            "12345",
            ".,!?/",
            " ",
            "  ",
            "\t",
            "\r\n",
            "\u{a0}",
            "\u{2003}",
            "é",
            "中",
            "🙂",
            "a\u{301}",
            "�",
            "<special>",
        ];
        for (pattern, nfc) in [
            (None, false),
            (Some(GPT2), false),
            (Some(CL100K), false),
            (Some(O200K), false),
            (Some(QWEN2), false),
            (Some(QWEN2), true),
            (Some(QWEN35), true),
            (Some(NEMO), false),
        ] {
            let directory = tempfile::tempdir().unwrap();
            write_fixture(directory.path(), pattern, nfc);
            let tokenizer =
                HuggingFaceTokenizer::from_file(directory.path().join("tokenizer.json")).unwrap();
            let mut cached = tokenizer.create_encoder().unwrap();
            let predecessors: Vec<u8> = if exhaustive {
                (0..=127).collect()
            } else {
                vec![b'a', b' ', b'\t', 0x0b, b'\n']
            };
            for left in fragments {
                for right in fragments {
                    for &previous in &predecessors {
                        let text = format!("{left}{} Alpha{right} beta", char::from(previous));
                        assert_eq!(
                            cached.encode(&text).unwrap(),
                            tokenizer.encode(&text).unwrap(),
                            "{pattern:?}: {text:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn hf_cached_pieces_preserve_ids_across_audited_pipelines() {
        assert_piece_equivalence(false);
    }

    #[test]
    #[ignore = "exhaustive HF boundary sweep; run with --ignored"]
    fn hf_cached_pieces_exhaustive_ascii_predecessors() {
        assert_piece_equivalence(true);
    }

    #[test]
    fn eligibility_rejects_every_context_changing_pipeline() {
        for pattern in PROVEN_PATTERNS {
            for nfc in [false, true] {
                let good = pipeline_with(pattern, nfc);
                assert!(can_split(&good), "{pattern} nfc={nfc}");
                for (pointer, value) in [
                    ("/normalizer", json!({"type": "Lowercase"})),
                    ("/normalizer", json!({"type": "NFD"})),
                    ("/normalizer", json!({"type": "NFKC"})),
                    (
                        "/normalizer",
                        json!({"type": "Sequence", "normalizers": [{"type": "NFC"}]}),
                    ),
                    ("/model/dropout", json!(0.1)),
                    ("/model/continuing_subword_prefix", json!("##")),
                    ("/model/end_of_word_suffix", json!("</w>")),
                    ("/pre_tokenizer/pretokenizers/0/pattern/Regex", json!(".+")),
                    ("/pre_tokenizer/pretokenizers/0/invert", json!(true)),
                    (
                        "/pre_tokenizer/pretokenizers/0/behavior",
                        json!("MergedWithPrevious"),
                    ),
                    (
                        "/pre_tokenizer/pretokenizers/1/add_prefix_space",
                        json!(true),
                    ),
                    ("/pre_tokenizer/pretokenizers/1/use_regex", json!(true)),
                ] {
                    let mut bad = good.clone();
                    // Some model fields are absent from this minimal fixture.
                    if let Some(slot) = bad.pointer_mut(pointer) {
                        *slot = value;
                    } else {
                        let key = pointer.rsplit('/').next().unwrap();
                        let parent = pointer.rsplit_once('/').unwrap().0;
                        bad.pointer_mut(parent).unwrap()[key] = value;
                    }
                    assert!(!can_split(&bad), "{pointer} nfc={nfc}");
                }
                for flag in ["single_word", "lstrip", "rstrip", "normalized"] {
                    let mut bad = good.clone();
                    let mut token = json!({"content": "<special>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false});
                    token[flag] = json!(true);
                    bad["added_tokens"] = json!([token]);
                    assert!(!can_split(&bad), "{flag} nfc={nfc}");
                }
            }
        }
    }

    #[test]
    fn identity_covers_encoding_configuration_but_rejects_dropout() {
        let mut first = pipeline(O200K);
        let key = corpus_identity(&mut first).unwrap();
        assert_eq!(Some(key.clone()), corpus_identity(&mut first.clone()));
        first["added_tokens"] = json!([{"content": "extra", "id": 12}]);
        assert_ne!(Some(key), corpus_identity(&mut first));
        first["model"]["dropout"] = json!(0.1);
        assert!(corpus_identity(&mut first).is_none());
    }
}
