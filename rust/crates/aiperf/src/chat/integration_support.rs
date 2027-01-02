// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thin observations over the actual chat transport, protocol and turn owners.

use super::*;
use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::TextTokenizer;
use std::rc::Rc;

/// The actual connection-timeout setting name.
pub const CHAT_CONNECT_TIMEOUT_ENV: &str = super::CHAT_CONNECT_TIMEOUT_ENV;
/// The actual chunk-read-timeout setting name.
pub const CHAT_READ_TIMEOUT_ENV: &str = super::CHAT_READ_TIMEOUT_ENV;

/// Original collected chat chunks, without exposing mutable production fields.
pub struct StreamedChunksForProbe(Vec<Chunk>);

/// A read-only view of one actual collected chunk.
pub struct ChunkView<'a> {
    /// The timestamp recorded by the production SSE path.
    pub perf_ns: u128,
    /// The actual assistant content.
    pub content: &'a str,
    /// The actual reasoning content.
    pub reasoning: &'a str,
}

fn view(chunk: &Chunk) -> ChunkView<'_> {
    ChunkView {
        perf_ns: chunk.perf_ns,
        content: &chunk.content,
        reasoning: &chunk.reasoning,
    }
}

impl StreamedChunksForProbe {
    /// Borrows the original first chunk.
    pub fn first(&self) -> Option<ChunkView<'_>> {
        self.0.first().map(view)
    }
    /// Borrows the original last chunk.
    pub fn last(&self) -> Option<ChunkView<'_>> {
        self.0.last().map(view)
    }
    /// Iterates the original collection in arrival order.
    pub fn iter(&self) -> impl Iterator<Item = ChunkView<'_>> {
        self.0.iter().map(view)
    }
}

/// Invokes the original URL normalization.
pub fn chat_completions_url(url: &str) -> String {
    super::chat_completions_url(url)
}
/// Invokes the original conversation assembly.
pub fn build_messages(system: &[Value], history: &[Value], user: &str) -> Value {
    super::build_messages(system, history, user)
}
/// Invokes the original content/reasoning extraction.
pub fn split_delta(delta: &Value) -> (String, String) {
    super::split_delta(delta)
}
/// Applies the actual timeout environment validation.
pub fn chat_timeout(
    var: &'static str,
    default_seconds: f64,
) -> anyhow::Result<std::time::Duration> {
    super::chat_timeout(var, default_seconds)
}
/// Reads prompt-token usage with the actual extraction policy.
pub fn prompt_tokens(usage: &Value) -> Option<i64> {
    super::prompt_tokens(usage)
}
/// Reads cache usage with the actual extraction policy.
pub fn cache_read_tokens(usage: &Value) -> Option<i64> {
    super::cache_read_tokens(usage)
}
/// Invokes the original tri-state counting operation.
pub fn count_generated_side(tok: &dyn TextTokenizer, text: &str) -> Option<Option<usize>> {
    super::count_generated_side(tok, text)
}
/// Invokes the original generated-side combination.
pub fn combine_osl(
    output: Option<Option<usize>>,
    reasoning: Option<Option<usize>>,
) -> (Option<usize>, bool) {
    super::combine_osl(output, reasoning)
}
/// Computes the actual production turn result over its original collected chunks.
pub fn turn_stats_and_assistant_text(
    chunks: &StreamedChunksForProbe,
    usage: Option<&Value>,
    tok: &dyn TextTokenizer,
) -> (String, String) {
    super::turn_stats_and_assistant_text(&chunks.0, usage, tok)
}
/// Runs the actual transport, SSE decoder, usage capture and injected-clock timing.
pub async fn stream_turn(
    url: &str,
    headers: &[(String, hyper::header::HeaderValue)],
    body: Vec<u8>,
    clock: &Rc<dyn Clock>,
) -> anyhow::Result<(StreamedChunksForProbe, Option<Value>)> {
    super::stream_turn(url, headers, body, clock)
        .await
        .map(|(chunks, usage)| (StreamedChunksForProbe(chunks), usage))
}
/// Runs the actual request construction and complete production turn path.
pub async fn run_turn(
    url: &str,
    headers: &[(String, hyper::header::HeaderValue)],
    model: &str,
    conversation: &Value,
    tok: &dyn TextTokenizer,
    clock: &Rc<dyn Clock>,
) -> anyhow::Result<String> {
    super::run_turn(url, headers, model, conversation, tok, clock).await
}
