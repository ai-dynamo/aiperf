// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Preparation-count reuse tests over concrete tokenizers.

use crate::model::exchange::*;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

struct Observed<T> {
    inner: T,
    calls: AtomicUsize,
}
impl<T> Observed<T> {
    fn new(inner: T) -> Self {
        Self {
            inner,
            calls: AtomicUsize::new(0),
        }
    }
    fn calls(&self) -> usize {
        self.calls.load(Ordering::Relaxed)
    }
}
impl<T: TextTokenizer> TextTokenizer for Observed<T> {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        self.inner.encode(text)
    }
    fn count(&self, text: &str) -> TokenizerResult<usize> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        self.inner.count(text)
    }
    fn create_preparation_counts(&self) -> Option<PreparedContentCounts<'_>> {
        // Instrument exact delegated backend results, not a count override.
        self.inner.create_preparation_counts()?;
        Some(PreparedContentCounts::new(self))
    }
    fn decode(&self, ids: &[u32]) -> TokenizerResult<String> {
        self.inner.decode(ids)
    }
    fn bos_token_id(&self) -> Option<u32> {
        self.inner.bos_token_id()
    }
    fn eos_token_id(&self) -> Option<u32> {
        self.inner.eos_token_id()
    }
    fn name(&self) -> &str {
        "same-diagnostic-name"
    }
}

#[derive(Clone, Copy)]
enum HfLoad {
    File,
    Directory,
}

fn hf_with_file_settings(
    load: HfLoad,
    dropout: bool,
    padded: bool,
    max_length: Option<usize>,
) -> crate::tokenizers::HuggingFaceTokenizer {
    let model = if dropout {
        serde_json::json!({"type":"BPE","dropout":0.5,"unk_token":"[MISSING_UNK]",
            "continuing_subword_prefix":null,"end_of_word_suffix":null,
            "fuse_unk":false,"byte_fallback":false,
            "vocab":{"h":0,"e":1,"l":2,"o":3},"merges":[]})
    } else {
        serde_json::json!({"type":"WordLevel","vocab":{
            "hello":0,"world":1,"café":2,"cafe\u{301}":3,"[SPECIAL]":4},
            "unk_token":"[MISSING_UNK]"})
    };
    hf_with_model_settings(load, model, padded, max_length)
}

fn hf_with_model_settings(
    load: HfLoad,
    model: serde_json::Value,
    padded: bool,
    max_length: Option<usize>,
) -> crate::tokenizers::HuggingFaceTokenizer {
    let directory = tempfile::tempdir().unwrap();
    let value = serde_json::json!({
        "version":"1.0",
        "truncation": max_length.map(|max_length| serde_json::json!({
            "max_length":max_length,"stride":0,"strategy":"LongestFirst","direction":"Right"
        })),
        "padding": if padded { Some(serde_json::json!({"strategy":{"Fixed":4},
            "direction":"Right","pad_to_multiple_of":null,
            "pad_id":0,"pad_type_id":0,"pad_token":"hello"})) } else { None },
        "added_tokens":[{"id":4,"content":"[SPECIAL]","single_word":false,
            "lstrip":false,"rstrip":false,"normalized":false,"special":true}],
        "normalizer":null,"pre_tokenizer":{"type":"Whitespace"},
        "post_processor":null,"decoder":null,"model":model
    });
    let path = directory.path().join("tokenizer.json");
    std::fs::write(&path, serde_json::to_vec(&value).unwrap()).unwrap();
    match load {
        HfLoad::File => crate::tokenizers::HuggingFaceTokenizer::from_file(path).unwrap(),
        HfLoad::Directory => {
            crate::tokenizers::HuggingFaceTokenizer::from_directory(directory.path()).unwrap()
        }
    }
}

fn hf(dropout: bool) -> crate::tokenizers::HuggingFaceTokenizer {
    hf_with_file_settings(HfLoad::File, dropout, false, None)
}

fn assert_file_authored_encode_ids(
    load: HfLoad,
    padded: bool,
    max_length: Option<usize>,
    ordinary: &str,
    expected_ordinary: &[u32],
) {
    let tokenizer = hf_with_file_settings(load, false, padded, max_length);
    let ordinary = tokenizer.encode(ordinary).unwrap();
    let special = tokenizer.encode("hello [SPECIAL] world").unwrap();
    assert_eq!(
        (ordinary, special),
        (expected_ordinary.to_vec(), vec![0, 4, 1])
    );
}

fn assert_file_authored_encode_batch_ids(
    load: HfLoad,
    padded: bool,
    max_length: Option<usize>,
    ordinary: &str,
    expected_ordinary: &[u32],
) {
    let tokenizer = hf_with_file_settings(load, false, padded, max_length);
    let actual = tokenizer
        .encode_batch(&[ordinary, "hello [SPECIAL] world"])
        .unwrap();
    assert_eq!(actual, vec![expected_ordinary.to_vec(), vec![0, 4, 1]]);
}

#[test]
fn file_authored_padding_from_file_preserves_encode_ids() {
    assert_file_authored_encode_ids(HfLoad::File, true, None, "hello world", &[0, 1]);
}

#[test]
fn file_authored_padding_from_file_preserves_encode_batch_ids() {
    assert_file_authored_encode_batch_ids(HfLoad::File, true, None, "hello world", &[0, 1]);
}

#[test]
fn file_authored_padding_from_directory_preserves_encode_ids() {
    assert_file_authored_encode_ids(HfLoad::Directory, true, None, "hello world", &[0, 1]);
}

#[test]
fn file_authored_padding_from_directory_preserves_encode_batch_ids() {
    assert_file_authored_encode_batch_ids(HfLoad::Directory, true, None, "hello world", &[0, 1]);
}

#[test]
fn file_authored_truncation_from_file_preserves_encode_ids() {
    assert_file_authored_encode_ids(
        HfLoad::File,
        false,
        Some(2),
        "hello world hello",
        &[0, 1, 0],
    );
}

#[test]
fn file_authored_truncation_from_file_preserves_encode_batch_ids() {
    assert_file_authored_encode_batch_ids(
        HfLoad::File,
        false,
        Some(2),
        "hello world hello",
        &[0, 1, 0],
    );
}

#[test]
fn file_authored_truncation_from_directory_preserves_encode_ids() {
    assert_file_authored_encode_ids(
        HfLoad::Directory,
        false,
        Some(2),
        "hello world hello",
        &[0, 1, 0],
    );
}

#[test]
fn file_authored_truncation_from_directory_preserves_encode_batch_ids() {
    assert_file_authored_encode_batch_ids(
        HfLoad::Directory,
        false,
        Some(2),
        "hello world hello",
        &[0, 1, 0],
    );
}

#[test]
fn file_authored_padding_preserves_count() {
    let tokenizer = hf_with_file_settings(HfLoad::File, false, true, None);
    assert_eq!(tokenizer.count("hello").unwrap(), 1);
}

#[test]
fn file_authored_truncation_preserves_count() {
    let tokenizer = hf_with_file_settings(HfLoad::File, false, false, Some(1));
    assert_eq!(tokenizer.count("hello world").unwrap(), 2);
}

#[test]
fn file_authored_combined_from_file_preserves_encode_ids() {
    assert_file_authored_encode_ids(HfLoad::File, true, Some(2), "hello world hello", &[0, 1, 0]);
}

#[test]
fn file_authored_combined_from_directory_preserves_encode_batch_ids() {
    assert_file_authored_encode_batch_ids(
        HfLoad::Directory,
        true,
        Some(2),
        "hello world hello",
        &[0, 1, 0],
    );
}

#[test]
fn shared_atoms_count_once_across_stages_but_every_failure_calls_the_backend() {
    let hello: Arc<str> = "hello".into();
    let empty: Arc<str> = "".into();
    let unknown: Arc<str> = "unknown".into();
    let special: Arc<str> = "[SPECIAL]".into();
    let composed: Arc<str> = "café".into();
    let decomposed: Arc<str> = "cafe\u{301}".into();
    let backend = Observed::new(hf(false));
    let source = TokenizerCountSource::new(&backend);
    let mut prepared = source.prepare_counts().unwrap();
    let texts = [
        hello.as_ref(),
        unknown.as_ref(),
        empty.as_ref(),
        hello.as_ref(),
        unknown.as_ref(),
        special.as_ref(),
        composed.as_ref(),
        decomposed.as_ref(),
    ];
    for stage in 0..3 {
        let results = prepared.count_batch(&texts);
        assert_eq!(results.len(), texts.len());
        for (text, actual) in texts.iter().zip(results) {
            match (backend.inner.count(text), actual) {
                (Ok(expected), Ok(actual)) => assert_eq!(actual, expected),
                (Err(TokenizerError::Encode(expected)), Err(TokenizerError::Encode(actual))) => {
                    assert_eq!(actual, expected);
                    assert_eq!(
                        actual,
                        "Error tokenizing input: WordLevel error: Missing [UNK] token from the vocabulary"
                    );
                }
                results => panic!("count mismatch: {results:?}"),
            }
        }
        assert_eq!(backend.calls(), 5 + 2 * (stage + 1));
        assert_eq!(prepared.retained_successes(), 5);
    }
    drop(prepared);
    let mut fresh = source.prepare_counts().unwrap();
    assert_eq!(
        fresh.count_batch(&[hello.as_ref()])[0].as_ref().unwrap(),
        &1
    );
    assert_eq!(backend.calls(), 12, "no cross-preparation retention");
}

#[test]
fn distinct_live_allocations_and_different_tokenizer_bindings_cannot_alias() {
    let first: Arc<str> = "hello".into();
    let second: Arc<str> = String::from("hello").into();
    let backend = Observed::new(hf(false));
    let different = Observed::new(hf_with_model_settings(
        HfLoad::File,
        serde_json::json!({"type":"BPE","dropout":null,"unk_token":"[MISSING_UNK]",
            "continuing_subword_prefix":null,"end_of_word_suffix":null,
            "fuse_unk":false,"byte_fallback":false,
            "vocab":{"h":0,"e":1,"l":2,"o":3},"merges":[]}),
        true,
        None,
    ));
    assert_eq!(backend.name(), different.name());
    let source = TokenizerCountSource::new(&backend);
    let other = TokenizerCountSource::new(&different);
    let mut prepared = source.prepare_counts().unwrap();
    let mut other = other.prepare_counts().unwrap();
    assert_eq!(
        prepared
            .count_batch(&[&first, &second])
            .into_iter()
            .collect::<TokenizerResult<Vec<_>>>()
            .unwrap(),
        [1, 1]
    );
    assert_eq!(
        backend.calls(),
        2,
        "equal bytes in distinct allocations are safe misses"
    );
    assert_eq!(
        other
            .count_batch(&[&first, &first])
            .into_iter()
            .collect::<TokenizerResult<Vec<_>>>()
            .unwrap(),
        [5, 5]
    );
    assert_eq!(different.calls(), 1);
}

#[test]
fn dropout_and_unknown_owners_bypass_preparation_reuse() {
    let backend = Observed::new(hf(true));
    let source = TokenizerCountSource::new(&backend);
    assert!(source.prepare_counts().is_none());
    assert_eq!(source.count("hello").unwrap(), 5);
    assert_eq!(source.count("hello").unwrap(), 5);
    assert_eq!(backend.calls(), 2);
    let unknown = Observed::new(crate::tokenizers::ScalarOnlyTokenizer);
    let source = TokenizerCountSource::new(&unknown);
    assert!(source.prepare_counts().is_none());
    assert_eq!(source.count("hello").unwrap(), 5);
    assert_eq!(source.count("hello").unwrap(), 5);
    assert_eq!(unknown.calls(), 2);
}

#[test]
fn builtin_full_input_counts_preserve_ids_and_have_no_content_size_cutoff() {
    let text: Arc<str> = "hello world ".repeat(100_000).into();
    let backend = Observed::new(crate::tokenizers::TiktokenTokenizer::builtin());
    let source = TokenizerCountSource::new(&backend);
    let mut prepared = source.prepare_counts().unwrap();
    let ids = backend.inner.encode(&text).unwrap();
    assert_eq!(
        prepared
            .count_batch(&[&text, &text])
            .into_iter()
            .collect::<TokenizerResult<Vec<_>>>()
            .unwrap(),
        [ids.len(), ids.len()]
    );
    assert_eq!(backend.calls(), 1, "whole inputs above 1 MiB still reuse");
    assert_eq!(backend.inner.encode(&text).unwrap(), ids);
    assert!(prepared.count_batch(&[]).is_empty());
    assert_eq!(backend.calls(), 1);
}
