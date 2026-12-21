// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared deterministic [`TokenSynth`] double for this crate's unit tests.

use crate::agentx::synth::TokenSynth;

/// Deterministic stub: block `h` decodes to `bs` tokens `[h*1000 .. h*1000+bs)`,
/// tail sampler emits `[900000 + i]`, text is space-joined token ids.
///
/// `bs` must equal the trace's `block_size`: a stub that hardcodes its own
/// geometry only agrees with the trace by coincidence and drifts silently when
/// a test picks a different block size.
pub(crate) struct StubSynth {
    pub(crate) bs: i64,
}

impl TokenSynth for StubSynth {
    fn decode_block_tokens(&mut self, hash_ids: &[i128]) -> Vec<u32> {
        hash_ids
            .iter()
            .flat_map(|&h| (0..self.bs).map(move |i| (h as u32) * 1000 + i as u32))
            .collect()
    }
    fn sample_partial_tail_tokens(&mut self, n: usize, _seed: &str) -> Vec<u32> {
        (0..n as u32).map(|i| 900_000 + i).collect()
    }
    fn decode_tokens_to_text(&self, tokens: &[u32]) -> String {
        tokens
            .iter()
            .map(|t| t.to_string())
            .collect::<Vec<_>>()
            .join(" ")
    }
}
