// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Explicit experimental fast backend; never selects the production K3 route.
//! Shares the exact cases and timing loop with the generic tokenizer target.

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

use dynamo_tokenizers::traits::{Decoder, Encoder, Tokenizer};
use dynamo_tokenizers::{FastTikTokenTokenizer, TikTokenTokenizer};
use serde_json::json;

fn main() {
    let directory = std::env::var("AIPERF_BENCH_K3_DIR").expect("set AIPERF_BENCH_K3_DIR");
    let path = std::path::Path::new(&directory).join("tiktoken.model");
    let path = path.to_str().unwrap();
    let generic = TikTokenTokenizer::from_file_auto(path).unwrap();
    let fast = FastTikTokenTokenizer::from_file_auto(path).unwrap();
    let cases = common::cases();
    for (name, text) in &cases {
        let generic_ids = generic.encode(text).unwrap().token_ids().to_vec();
        let fast_ids = fast.encode(text).unwrap().token_ids().to_vec();
        println!(
            "{}",
            json!({"kind":"parity","case":name,"equal":generic_ids == fast_ids,
            "generic_tokens":generic_ids.len(),"fast_tokens":fast_ids.len()})
        );
    }
    // Invalid-ID policies differ; timing never proves semantic transparency.
    // tiktoken-rs indexes its decoder and can panic instead of returning Err.
    let generic_invalid = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        generic.decode(&[u32::MAX], false)
    }));
    println!(
        "{}",
        json!({"kind":"invalid_id_policy",
        "generic_panics":generic_invalid.is_err(),
        "generic_is_error":generic_invalid.as_ref().is_ok_and(|result| result.is_err()),
        "fast_is_error":fast.decode(&[u32::MAX], false).is_err(),
        "fast_prefix_cache_rejected":fast.validate_prefix_cache().is_err()})
    );
    common::dynamo("dynamo_generic_k3", &generic, &cases);
    common::dynamo("dynamo_fast_k3_experimental", &fast, &cases);
}
