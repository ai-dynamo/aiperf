// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Diagnostic attribution of uncached Hugging Face prompt generation.
//!
//! Set `AIPERF_SYNTH_PROFILE_TOKENIZER` to a local snapshot, then run the
//! `aiperf-workloads` example `dataset_synthesis_profile_uncached_hf_prompt_stages`
//! in release mode.
//! This reports host timings, not correctness assertions or a parity oracle.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable,
    clippy::todo,
    clippy::unimplemented,
    reason = "test/bench/example code"
)]

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use aiperf_core::model::exchange::TextTokenizer;
use aiperf_core::model::exchange::TokenizerResult;
use aiperf_core::rng::RngRoot;
use aiperf_core::tokenizers::HuggingFaceTokenizer;
use aiperf_workloads::dataset::synthesis::prompt::{
    CorpusPromptGeneratorFactory, PromptGeneratorFactory,
};

// Deliberately decline cache opt-ins to retain the uncached attribution path.
struct Timed {
    inner: HuggingFaceTokenizer,
    encode_ns: AtomicU64,
    decode_ns: AtomicU64,
    encodes: AtomicUsize,
    decodes: AtomicUsize,
}

impl TextTokenizer for Timed {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        let start = Instant::now();
        let result = self.inner.encode(text);
        self.encode_ns
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.encodes.fetch_add(1, Ordering::Relaxed);
        result
    }

    fn decode(&self, ids: &[u32]) -> TokenizerResult<String> {
        let start = Instant::now();
        let result = self.inner.decode(ids);
        self.decode_ns
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.decodes.fetch_add(1, Ordering::Relaxed);
        result
    }

    fn bos_token_id(&self) -> Option<u32> {
        self.inner.bos_token_id()
    }

    fn eos_token_id(&self) -> Option<u32> {
        self.inner.eos_token_id()
    }

    fn vocab_size(&self) -> Option<u32> {
        self.inner.vocab_size()
    }

    fn name(&self) -> &str {
        "timed-uncached-hf"
    }
}

fn main() {
    let path = std::env::var("AIPERF_SYNTH_PROFILE_TOKENIZER")
        .expect("set AIPERF_SYNTH_PROFILE_TOKENIZER to a local HF snapshot");
    let tokenizer = Timed {
        inner: HuggingFaceTokenizer::from_directory(path).unwrap(),
        encode_ns: AtomicU64::new(0),
        decode_ns: AtomicU64::new(0),
        encodes: AtomicUsize::new(0),
        decodes: AtomicUsize::new(0),
    };
    let start = Instant::now();
    let prepared = CorpusPromptGeneratorFactory::sonnet()
        .prepare(&tokenizer)
        .unwrap();
    let corpus_seconds = start.elapsed().as_secs_f64();
    tokenizer.encode_ns.store(0, Ordering::Relaxed);
    tokenizer.encodes.store(0, Ordering::Relaxed);
    let mut generator = prepared.create(&tokenizer, RngRoot::new(Some(42))).unwrap();
    let start = Instant::now();
    for _ in 0..5000 {
        std::hint::black_box(generator.generate(512, &[], 1).unwrap());
    }
    let prompts_seconds = start.elapsed().as_secs_f64();
    let encode_seconds = tokenizer.encode_ns.load(Ordering::Relaxed) as f64 / 1e9;
    let decode_seconds = tokenizer.decode_ns.load(Ordering::Relaxed) as f64 / 1e9;
    eprintln!(
        "corpus={corpus_seconds:.6}s prompts={prompts_seconds:.6}s encode={encode_seconds:.6}s decode={decode_seconds:.6}s sampling_and_repair={:.6}s encodes={} decodes={}",
        prompts_seconds - encode_seconds - decode_seconds,
        tokenizer.encodes.load(Ordering::Relaxed),
        tokenizer.decodes.load(Ordering::Relaxed)
    );
}
