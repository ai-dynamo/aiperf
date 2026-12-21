// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The AWS eventstream response record type.
//!
//! Mirrors the oracle's `AwsEventStreamMessage`: one decoded line from a
//! PayloadPart's bytes. Distinct from [`crate::model::exchange::measure::SseMessage`] because the
//! PayloadPart format has no SSE field typing (`event:`/`id:`/`retry:`) and
//! no `\n\n` message delimiter — the payload bytes are newline-delimited
//! lines of (optionally `data:`-prefixed) text, a line may span PayloadParts,
//! and one PayloadPart may carry several lines.

use bytes::Bytes;

/// One decoded line from an AWS eventstream response's PayloadPart bytes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AwsEventStreamMessage {
    /// Clock-nanoseconds of the network read the line arrived in, shared by
    /// every line decoded from that read; a trailing fragment flushed at EOF
    /// carries a fresh stamp. Matches the oracle's one-`perf_ns`-per-read
    /// rule (and SSE's per-read stamping) so eventstream ITL is comparable
    /// to SSE ITL from the same server.
    pub perf_ns: i64,
    /// The decoded line text: strict UTF-8, whitespace-stripped, with a
    /// leading `data:` prefix (and the whitespace after it) removed.
    pub line: String,
    /// The exact line bytes as received, before decoding or stripping, so
    /// raw-record exports reproduce what was sent.
    pub raw_line: Bytes,
}

impl AwsEventStreamMessage {
    /// The line text, absent when empty (the oracle's `get_text`).
    pub fn text(&self) -> Option<&str> {
        if self.line.is_empty() {
            None
        } else {
            Some(self.line.as_str())
        }
    }

    /// The line parsed as JSON; empty and `[DONE]` lines carry no JSON (the
    /// oracle's `get_json`).
    pub fn json(&self) -> Option<serde_json::Value> {
        if self.line.is_empty() || self.line == "[DONE]" {
            return None;
        }
        serde_json::from_str(&self.line).ok()
    }

    /// The exact line bytes as received (the oracle's `get_raw`).
    pub fn raw(&self) -> &Bytes {
        &self.raw_line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_handles_done_and_empty_like_the_oracle() {
        let message = AwsEventStreamMessage {
            perf_ns: 7,
            line: "[DONE]".to_owned(),
            raw_line: Bytes::from_static(b"data: [DONE]"),
        };
        assert!(message.json().is_none());
        assert_eq!(message.text(), Some("[DONE]"));
        let empty = AwsEventStreamMessage {
            perf_ns: 7,
            line: String::new(),
            raw_line: Bytes::new(),
        };
        assert!(empty.json().is_none());
        assert_eq!(empty.text(), None);
        let payload = AwsEventStreamMessage {
            perf_ns: 9,
            line: "{\"a\":1}".to_owned(),
            raw_line: Bytes::from_static(b"{\"a\":1}"),
        };
        assert_eq!(payload.json().unwrap()["a"], serde_json::json!(1));
    }
}
