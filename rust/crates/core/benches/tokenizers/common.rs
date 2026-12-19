// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared cases and timing loop for the tokenizer cost benchmarks.
//!
//! Kept out of either bench target so the two can share one timing loop without
//! one compiling the other.

use std::hint::black_box;
use std::time::Instant;

use dynamo_tokenizers::traits::Tokenizer;
use serde_json::json;

pub(crate) fn measure(
    backend: &str,
    case: &str,
    operation: &str,
    bytes: usize,
    mut f: impl FnMut() -> usize,
) {
    const WARMUP: usize = 3;
    const ITERATIONS: usize = 20;
    const SAMPLES: usize = 5;
    for _ in 0..WARMUP {
        black_box(f());
    }
    for sample in 0..SAMPLES {
        let start = Instant::now();
        let mut units = 0;
        for _ in 0..ITERATIONS {
            units += black_box(f());
        }
        let elapsed = start.elapsed().as_nanos();
        assert!(units > 0 && elapsed > 0);
        println!(
            "{}",
            json!({"kind":"timing", "backend":backend,"case":case,
            "operation":operation,"sample":sample,"iterations":ITERATIONS,
            "warmup":WARMUP,"units":units,"input_bytes":bytes,"elapsed_ns":elapsed,
            "ns_per_op":elapsed as f64 / ITERATIONS as f64,
            "bytes_per_second":bytes as f64 * ITERATIONS as f64 * 1e9 / elapsed as f64})
        );
    }
}

pub(crate) fn witness(backend: &str, case: &str, ids: &[u32], decoded: &str) {
    let ids_bytes = serde_json::to_vec(ids).unwrap();
    println!(
        "{}",
        json!({"kind":"witness","backend":backend,"case":case,
        "tokens":ids.len(),"ids_blake3":blake3::hash(&ids_bytes).to_hex().to_string(),
        "decoded_blake3":blake3::hash(decoded.as_bytes()).to_hex().to_string()})
    );
}

pub(crate) fn dynamo(backend: &str, tokenizer: &dyn Tokenizer, cases: &[(String, String)]) {
    assert!(tokenizer.vocab_size().is_none_or(|size| size > 0));
    let specials = tokenizer.special_token_ids().unwrap();
    println!(
        "{}",
        json!({"kind":"accessors","backend":backend,
        "vocab_size":tokenizer.vocab_size(),"special_ids":specials.len(),
        "special_added":tokenizer.num_special_tokens_added().unwrap()})
    );
    for (name, text) in cases {
        let ids = tokenizer.encode(text).unwrap().token_ids().to_vec();
        let decoded: String = tokenizer.decode(&ids, false).unwrap().into();
        assert_eq!(decoded, *text, "{backend}/{name} roundtrip");
        witness(backend, name, &ids, &decoded);
        measure(backend, name, "encode", text.len(), || {
            black_box(tokenizer.encode(black_box(text)).unwrap())
                .token_ids()
                .len()
        });
        measure(backend, name, "decode", text.len(), || {
            let text: String = tokenizer.decode(black_box(&ids), false).unwrap().into();
            black_box(text).len()
        });
    }
}

pub(crate) fn cases() -> Vec<(String, String)> {
    let short = "The tokenizer counts words, code fn main() { println!(\"hello\"); }, 中文和日本語, café.\n";
    vec![
        ("short".into(), short.into()),
        ("representative_4k".into(), short.repeat(48)),
        (
            "special".into(),
            "[im_start]user[im_sep]Hello <|im_end|> [im_end]".into(),
        ),
        ("unicode_canary".into(), "x[im_end] I'ſ".into()),
        ("repeat_x_1024".into(), "x".repeat(1024)),
        ("spaces_1024".into(), " ".repeat(1024)),
    ]
}
