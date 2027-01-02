// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The tokenizer files that the `generated_agent` token alphabet is drawn from.
//!
//! A token-native endpoint builds its alphabet from `get_vocab(false)`, the added
//! tokens, and four JSON5 metadata files (`generation_config.json`,
//! `config.json`, `tokenizer_config.json`, `special_tokens_map.json`), exactly
//! as the agent-loadgen oracle does. This module reads them from the model
//! directory the tokenizer owner already resolved; it adds no fetch path. A
//! missing metadata file is reported as absent so the consumer can refuse token
//! mode rather than run with a different alphabet.

use std::collections::BTreeMap;
use std::path::Path;

use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::model::exchange::{TokenizerError, TokenizerResult};
use crate::tokenizers::metadata::{MAX_METADATA_BYTES, MAX_TOKENIZER_FILE_BYTES, read_bounded};

/// The metadata files the alphabet needs, in the oracle's order.
pub const ALPHABET_METADATA_FILES: [&str; 4] = [
    "generation_config.json",
    "config.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
];

/// One added token from the tokenizer's added-token decoder.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AlphabetAddedToken {
    /// The token's ID.
    pub id: u32,
    /// The token's content.
    pub content: String,
    /// Whether the tokenizer marks it special.
    pub special: bool,
}

/// One parsed metadata file with the digest of its bytes.
#[derive(Debug, Clone)]
pub struct AlphabetMetadataFile {
    /// Lowercase hex SHA-256 of the file bytes.
    pub digest_sha256: String,
    /// The parsed JSON5 document.
    pub value: Value,
}

/// Everything the token alphabet reads from one model directory.
#[derive(Debug, Clone)]
pub struct TokenAlphabetInputs {
    /// Lowercase hex SHA-256 of `tokenizer.json`.
    pub tokenizer_digest_sha256: String,
    /// `get_vocab(false)`: content to ID, without added tokens.
    pub vocab: BTreeMap<String, u32>,
    /// `get_added_tokens_decoder()`.
    pub added_tokens: Vec<AlphabetAddedToken>,
    /// The four metadata files in [`ALPHABET_METADATA_FILES`] order; `None`
    /// when the file is absent from the directory.
    pub metadata: [Option<AlphabetMetadataFile>; 4],
}

fn load_error(message: String) -> TokenizerError {
    TokenizerError::Load(message)
}

fn hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes.iter().fold(String::new(), |mut out, byte| {
        let _ = write!(out, "{byte:02x}");
        out
    })
}

/// Reads `tokenizer.json` and the four metadata files from `directory`.
///
/// # Errors
///
/// Returns [`TokenizerError::Load`] when `tokenizer.json` is missing or
/// unreadable, a file exceeds its bound, or a metadata file is present but is
/// not valid JSON5. A metadata file that is simply absent yields `None`.
pub fn load_token_alphabet_inputs(directory: &Path) -> TokenizerResult<TokenAlphabetInputs> {
    let tokenizer_path = directory.join("tokenizer.json");
    let tokenizer_bytes = read_bounded(&tokenizer_path, MAX_TOKENIZER_FILE_BYTES)?
        .ok_or_else(|| load_error(format!("{} does not exist", tokenizer_path.display())))?;
    let tokenizer = tokenizers::Tokenizer::from_bytes(&tokenizer_bytes).map_err(|error| {
        load_error(format!(
            "failed to load tokenizer {}: {error}",
            tokenizer_path.display()
        ))
    })?;
    let vocab = tokenizer
        .get_vocab(false)
        .into_iter()
        .collect::<BTreeMap<_, _>>();
    let mut added_tokens = tokenizer
        .get_added_tokens_decoder()
        .into_iter()
        .map(|(id, token)| AlphabetAddedToken {
            id,
            content: token.content,
            special: token.special,
        })
        .collect::<Vec<_>>();
    added_tokens.sort_by_key(|token| token.id);

    let mut metadata: [Option<AlphabetMetadataFile>; 4] = [None, None, None, None];
    for (slot, name) in metadata.iter_mut().zip(ALPHABET_METADATA_FILES) {
        let path = directory.join(name);
        let Some(bytes) = read_bounded(&path, MAX_METADATA_BYTES)? else {
            continue;
        };
        let text = std::str::from_utf8(&bytes)
            .map_err(|_| load_error(format!("{} is not UTF-8", path.display())))?;
        let value = json5::from_str::<Value>(text).map_err(|error| {
            load_error(format!("{} is not valid JSON5: {error}", path.display()))
        })?;
        *slot = Some(AlphabetMetadataFile {
            digest_sha256: hex(&Sha256::digest(&bytes)),
            value,
        });
    }
    Ok(TokenAlphabetInputs {
        tokenizer_digest_sha256: hex(&Sha256::digest(&tokenizer_bytes)),
        vocab,
        added_tokens,
        metadata,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The added token carries `id: 3`, but `tokenizers` does not take that id
    /// from the file: `AddedVocabulary::add_tokens` keeps the model's id when
    /// the content is already in the vocab and otherwise assigns
    /// `model.get_vocab_size()`, treating the JSON `id` as advisory and only
    /// warning on a mismatch. The three-entry vocab is what makes that
    /// assignment land on 3 instead of colliding with `<unk>`.
    const TOKENIZER_JSON: &str = r#"{"version":"1.0","truncation":null,"padding":null,
"added_tokens":[{"id":3,"content":"<s>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
"normalizer":null,"pre_tokenizer":null,"post_processor":null,"decoder":null,
"model":{"type":"WordLevel","vocab":{"a":0,"b":1,"<unk>":2},"unk_token":"<unk>"}}"#;

    #[test]
    fn reads_the_vocabulary_added_tokens_and_json5_metadata() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("tokenizer.json"), TOKENIZER_JSON).unwrap();
        std::fs::write(
            dir.path().join("config.json"),
            "// comment\n{bos_token_id: 3, trailing: [1,],}",
        )
        .unwrap();
        let inputs = load_token_alphabet_inputs(dir.path()).unwrap();
        assert_eq!(inputs.vocab.get("a"), Some(&0));
        assert!(!inputs.vocab.contains_key("<s>"));
        assert_eq!(
            inputs.added_tokens,
            vec![AlphabetAddedToken {
                id: 3,
                content: "<s>".into(),
                special: true
            }]
        );
        assert!(inputs.metadata[0].is_none());
        let config = inputs.metadata[1].as_ref().unwrap();
        assert_eq!(config.value["bos_token_id"], 3);
        assert_eq!(config.digest_sha256.len(), 64);
        assert_eq!(inputs.tokenizer_digest_sha256.len(), 64);
    }

    #[test]
    fn a_missing_tokenizer_json_and_invalid_metadata_are_errors() {
        let dir = tempfile::tempdir().unwrap();
        assert!(load_token_alphabet_inputs(dir.path()).is_err());
        std::fs::write(dir.path().join("tokenizer.json"), TOKENIZER_JSON).unwrap();
        std::fs::write(dir.path().join("config.json"), "{not json").unwrap();
        assert!(load_token_alphabet_inputs(dir.path()).is_err());
    }

    #[test]
    fn the_read_bound_admits_exactly_its_limit() {
        // The production bounds are 512 MiB and 16 MiB; the shared reader is
        // exercised at a small limit so the test writes no large file.
        assert_eq!(MAX_TOKENIZER_FILE_BYTES, 512 * 1024 * 1024);
        assert_eq!(MAX_METADATA_BYTES, 16 * 1024 * 1024);
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("config.json");
        std::fs::write(&path, b"{}  ").unwrap();
        assert_eq!(
            read_bounded(&path, 4).unwrap().as_deref(),
            Some(&b"{}  "[..])
        );
        std::fs::write(&path, b"{}   ").unwrap();
        let error = read_bounded(&path, 4).unwrap_err().to_string();
        assert!(error.contains("exceeds the 4-byte read bound"), "{error}");
        assert!(
            read_bounded(&dir.path().join("absent.json"), 4)
                .unwrap()
                .is_none()
        );
    }

    /// A Hugging Face hub snapshot links every file into the blob store, so
    /// the reader follows symlinks; a dangling link reads as an absent file,
    /// which the consumer refuses for token mode.
    #[cfg(unix)]
    #[test]
    fn hub_cache_symlinks_are_followed() {
        let dir = tempfile::tempdir().unwrap();
        let blobs = dir.path().join("blobs");
        let snapshot = dir.path().join("snapshots").join("rev");
        std::fs::create_dir_all(&blobs).unwrap();
        std::fs::create_dir_all(&snapshot).unwrap();
        std::fs::write(blobs.join("tok"), TOKENIZER_JSON).unwrap();
        std::fs::write(blobs.join("cfg"), "{bos_token_id: 3}").unwrap();
        std::os::unix::fs::symlink(blobs.join("tok"), snapshot.join("tokenizer.json")).unwrap();
        std::os::unix::fs::symlink(blobs.join("cfg"), snapshot.join("config.json")).unwrap();
        std::os::unix::fs::symlink(
            blobs.join("missing"),
            snapshot.join("generation_config.json"),
        )
        .unwrap();

        let inputs = load_token_alphabet_inputs(&snapshot).unwrap();
        assert_eq!(
            inputs.tokenizer_digest_sha256,
            hex(&Sha256::digest(TOKENIZER_JSON.as_bytes()))
        );
        assert_eq!(inputs.vocab.get("a"), Some(&0));
        let config = inputs.metadata[1].as_ref().unwrap();
        assert_eq!(config.value["bos_token_id"], 3);
        assert_eq!(
            config.digest_sha256,
            hex(&Sha256::digest(b"{bos_token_id: 3}"))
        );
        assert!(
            inputs.metadata[0].is_none(),
            "a dangling link reads as absent"
        );
    }
}
