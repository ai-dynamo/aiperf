// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Graph trace cache-isolation markers and their prompt placement.

use serde_json::Value;

/// Hexadecimal width of the live graph worker's `[rid:<digest>]` marker.
pub const GRAPH_CACHE_BUST_HEX_DIGITS: usize = 12;

/// First-turn cache-bust inputs shared by graph workers.
///
/// The marker is `[rid:<configured hex chars>]\n\n`; fixed shape preserves token-count
/// accounting while the trace instance id makes each conversation distinct.
#[derive(Clone)]
pub struct GraphCacheBust {
    /// Per-run benchmark identity digested into the marker.
    pub benchmark_id: String,
    /// Selected marker placement target: `FirstTurnPrefix` mints the digest
    /// marker, the warmup-isolation targets mint a fixed `[warmup]` marker, and
    /// `None` mints nothing.
    pub target: crate::input::graph_input::CacheBustTarget,
    /// Fixed hexadecimal width for first-turn marker identities.
    pub prefix_hex_digits: usize,
    /// Whether chat media UUIDs receive the same trace digest.
    pub media_uuids: bool,
}

impl GraphCacheBust {
    /// Mint the per-conversation `[rid:<digest>]\n\n` marker for one trace
    /// instance, or `None` when the target is disabled. The digest is taken over
    /// the instance's whole wire request identity (its `trace_id` — base
    /// template + `::` nonce — unless it continues an earlier instance's
    /// session, see `GraphTraceProgram::request_identity`) so every fresh
    /// instance and recycle draws a distinct marker, every node of one instance
    /// shares it, and a continuation reuses the marker of the session it
    /// continues. The warmup-isolation targets instead mint the fixed
    /// `[warmup]\n\n` marker, which is shared by every instance.
    pub fn marker(&self, trace_id: &str) -> Option<String> {
        use sha2::{Digest, Sha256};
        if !self.target.is_enabled() {
            return None;
        }
        if matches!(
            self.target,
            crate::input::graph_input::CacheBustTarget::WarmupIsolationSystem
                | crate::input::graph_input::CacheBustTarget::WarmupIsolationFirstTurn
        ) {
            return Some("[warmup]\n\n".to_string());
        }
        // The trace instance nonce supplies uniqueness; fixed zeros keep marker
        // length and token accounting stable.
        let unique = format!("{}:0:0:{trace_id}", self.benchmark_id);
        let hex = Sha256::digest(unique.as_bytes())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        Some(format!("[rid:{}]\n\n", &hex[..self.prefix_hex_digits]))
    }
}

/// Idempotently prepend `marker` to the first message the target selects: the
/// first `system` message for `WarmupIsolationSystem`, the first `user` message
/// otherwise. Returns whether `messages` held such a message, so a caller
/// rendering a prompt in pieces marks only its first selected message.
///
/// A token-only host renders graph prompts from these same decoded messages,
/// so it places the marker with this function to count the live input.
pub fn prepend_cache_bust_marker(
    messages: &mut [Value],
    marker: &str,
    target: crate::input::graph_input::CacheBustTarget,
) -> bool {
    let role = if target == crate::input::graph_input::CacheBustTarget::WarmupIsolationSystem {
        "system"
    } else {
        "user"
    };
    for message in messages.iter_mut() {
        let Some(object) = message.as_object_mut() else {
            continue;
        };
        if object.get("role").and_then(Value::as_str) != Some(role) {
            continue;
        }
        match object.get_mut("content") {
            Some(Value::String(content)) if !content.starts_with(marker) => {
                content.insert_str(0, marker);
            }
            Some(Value::Array(parts)) => {
                let marker_part = serde_json::json!({"type": "text", "text": marker.trim_end()});
                if parts.first() != Some(&marker_part) {
                    parts.insert(0, marker_part);
                }
            }
            _ => {}
        }
        return true;
    }
    false
}
