// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stable Cargo-native microbenchmark: no nightly, downloads, or Python driver.
//! Supply AIPERF_BENCH_K3_DIR and AIPERF_BENCH_HF_FILE. Run under an external
//! deadline and fixed CPU affinity; repeated-byte cases are deliberately small.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

mod common;

use std::hint::black_box;
use std::path::Path;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::tokenizers::{HuggingFaceTokenizer, NativeTiktokenTokenizer};
use serde_json::json;

use common::{cases, dynamo, measure, witness};

fn native(backend: &str, tokenizer: &dyn TextTokenizer, cases: &[(String, String)]) {
    println!(
        "{}",
        json!({"kind":"accessors","backend":backend,
        "vocab_size":tokenizer.vocab_size(),"bos":tokenizer.bos_token_id(),
        "eos":tokenizer.eos_token_id(),"special_added":tokenizer.num_special_tokens_to_add(),
        "random_pool":tokenizer.allowed_random_token_ids().map(|ids| ids.len())})
    );
    for (name, text) in cases {
        let ids = tokenizer.encode(text).unwrap();
        let decoded = tokenizer.decode(&ids).unwrap();
        assert_eq!(decoded, *text, "{backend}/{name} roundtrip");
        witness(backend, name, &ids, &decoded);
        measure(backend, name, "encode", text.len(), || {
            black_box(tokenizer.encode(black_box(text)).unwrap()).len()
        });
        measure(backend, name, "decode", text.len(), || {
            black_box(tokenizer.decode(black_box(&ids)).unwrap()).len()
        });
        if let Some(mut encoder) = tokenizer.create_encoder() {
            // Model the repair loop's ordered adjacent prompt sizes, not a
            // permanent memoization wrapper around every tokenizer call.
            let sequence = [text.clone(), format!("{text} next"), text.clone()];
            let sequence_bytes: usize = sequence.iter().map(String::len).sum();
            for input in &sequence {
                assert_eq!(
                    encoder.encode(input).unwrap(),
                    tokenizer.encode(input).unwrap()
                );
            }
            measure(backend, name, "reusable_sequence_3", sequence_bytes, || {
                sequence
                    .iter()
                    .map(|input| black_box(encoder.encode(black_box(input)).unwrap()).len())
                    .sum()
            });
        }
    }
}

fn main() {
    let k3 = std::env::var("AIPERF_BENCH_K3_DIR").expect("set AIPERF_BENCH_K3_DIR");
    let hf = std::env::var("AIPERF_BENCH_HF_FILE").expect("set AIPERF_BENCH_HF_FILE");
    let cases = cases();
    println!(
        "{}",
        json!({"kind":"environment","arch":std::env::consts::ARCH,
        "os":std::env::consts::OS,"cases":cases.len(),"method":"stable Instant + black_box; allocation inclusive; no allocation counter"})
    );
    native(
        "native_k3",
        &NativeTiktokenTokenizer::from_directory(&k3).unwrap(),
        &cases,
    );
    dynamo(
        "dynamo_generic_k3",
        &dynamo_tokenizers::TikTokenTokenizer::from_file_auto(
            Path::new(&k3).join("tiktoken.model").to_str().unwrap(),
        )
        .unwrap(),
        &cases,
    );
    native(
        "aiperf_hf",
        &HuggingFaceTokenizer::from_file(&hf).unwrap(),
        &cases,
    );
    dynamo(
        "dynamo_hf",
        &dynamo_tokenizers::HuggingFaceTokenizer::from_file(&hf).unwrap(),
        &cases,
    );
}
