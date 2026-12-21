// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Line filtering and character-bounded chunking shared by every corpus body.
//!
//! This file is compiled twice on purpose: as `crate::dataset::synthesis::corpus_chunking` for
//! custom corpora at runtime, and by `build.rs` (through `#[path]`) to
//! precompute the embedded Shakespeare corpus's chunks at build time. One
//! implementation is what makes the generated list byte-identical to the
//! runtime path by construction, and
//! `corpus::tests::precomputed_sonnet_chunks_match_the_runtime_chunker` proves
//! the compiled list equals this function's output over the actual asset.
//!
//! That shared implementation is also the equivalence test's blind spot: a
//! semantic change here regenerates both sides and still passes. The same test
//! therefore pins the embedded corpus's ordered chunk digest to a constant
//! derived outside this file, so an unintended chunk-boundary change fails until
//! the constant is deliberately updated.
//!
//! Chunk tokenization strips lines, drops empty lines, accumulates
//! character-bounded chunks, and joins each chunk's lines with a single space.
//! Character-based (not CPU-based) chunking is what makes the token boundaries
//! — and therefore every sampled prompt — reproducible across machines.

/// Fixed per-chunk character budget; never CPU-derived.
pub const MAX_CHARS_PER_CHUNK: usize = 10_000;

/// Split an arbitrary corpus body into character-bounded chunks.
///
/// Applying the identical stripping/chunking/join policy to custom corpora keeps
/// a caller-supplied corpus on the same reproducibility contract as the default
/// Shakespeare source rather than encoding the raw string wholesale (which would
/// merge line boundaries and cross-chunk BPE merges differently).
pub fn build_corpus_chunks(corpus: &str) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut buffer: Vec<&str> = Vec::new();
    let mut chars = 0_usize;

    for raw_line in corpus.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        buffer.push(line);
        chars = chars.saturating_add(line.chars().count());
        if chars >= MAX_CHARS_PER_CHUNK {
            chunks.push(buffer.join(" "));
            buffer.clear();
            chars = 0;
        }
    }
    if !buffer.is_empty() {
        chunks.push(buffer.join(" "));
    }
    chunks
}
