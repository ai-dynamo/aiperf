// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared inter-token-latency decode-token accounting.

use std::sync::atomic::{AtomicBool, Ordering};

static HAS_WARNED_FIRST_CHUNK_MISMATCH: AtomicBool = AtomicBool::new(false);

/// Returns the tokens decoded after the first content-bearing streamed chunk.
///
/// Missing usage uses the `OSL - 1` divisor. A reported zero or a
/// count at least as large as OSL is inconsistent, so it also falls back while
/// warning once per process.
///
/// This is the non-empty-first-chunk path. When the first content-bearing frame
/// was an explicit empty chunk retained under `allow_empty_content`, use
/// [`decode_tokens_after_explicit_empty_first_chunk`] instead: that frame set
/// TTFT without delivering a token, so every output token lies in the decode
/// window.
pub fn decode_tokens_after_first_chunk(
    output_sequence_length: u64,
    first_content_chunk_tokens: Option<u64>,
) -> Option<u64> {
    if output_sequence_length < 2 {
        return None;
    }
    match first_content_chunk_tokens {
        None => Some(output_sequence_length - 1),
        Some(first_content_chunk_tokens)
            if first_content_chunk_tokens > 0
                && first_content_chunk_tokens < output_sequence_length =>
        {
            Some(output_sequence_length - first_content_chunk_tokens)
        }
        Some(first_content_chunk_tokens) => {
            if !HAS_WARNED_FIRST_CHUNK_MISMATCH.swap(true, Ordering::Relaxed) {
                tracing::warn!(
                    first_content_chunk_tokens,
                    output_sequence_length,
                    "server-reported first content chunk token count is inconsistent with output sequence length; falling back to OSL minus one; check per-chunk usage server support"
                );
            }
            Some(output_sequence_length - 1)
        }
    }
}

/// Returns the decode-token divisor when the request's FIRST content-bearing
/// frame was an explicit empty chunk retained under the chat
/// `allow_empty_content` opt-in.
///
/// The oracle's `_decode_token_count` returns the whole output sequence length
/// in that case: the frame that set TTFT delivered no token, so every output
/// token arrived inside the decode window and none may be subtracted. This
/// branch takes precedence over the first-chunk usage count, which for such a
/// frame is `0` and would otherwise be rejected as inconsistent and replaced
/// with `OSL - 1`.
///
/// `None` below two tokens matches the ITL-family metrics' own `OSL >= 2`
/// requirement, so the metric stays absent rather than dividing by a
/// degenerate divisor.
pub fn decode_tokens_after_explicit_empty_first_chunk(output_sequence_length: u64) -> Option<u64> {
    (output_sequence_length >= 2).then_some(output_sequence_length)
}
