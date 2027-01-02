// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Metric-ready request trace timing (computed from raw [`super::trace::TraceData`]).

use serde::{Deserialize, Serialize};

/// HTTP timing trace attached to a request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RequestTrace {
    /// Time from dispatch start until a 2xx response's headers were received
    /// and the response body began streaming (Python `recv_start_perf_ns -
    /// start_perf_ns`). `None` when no 2xx response headers arrived; once set
    /// it survives a later body or stream failure.
    pub stream_setup_ns: Option<i64>,
    /// Time from dispatch start until the last raw response message arrived:
    /// any SSE event (including usage-only chunks and `[DONE]`) or the
    /// non-streaming body (Python `record.responses[-1].perf_ns -
    /// start_perf_ns`, captured before parsing). Unlike the content-based
    /// latency end, this counts frames that carry no content. `None` when no
    /// response message was received.
    #[serde(default)]
    pub last_response_ns: Option<i64>,
    /// Queue or connector blocked duration in nanoseconds.
    pub blocked_ns: Option<i64>,
    /// DNS lookup duration in nanoseconds.
    pub dns_lookup_ns: Option<i64>,
    /// TCP/TLS connection duration in nanoseconds.
    pub connecting_ns: Option<i64>,
    /// Request send duration in nanoseconds.
    pub sending_ns: Option<i64>,
    /// Server wait duration in nanoseconds.
    pub waiting_ns: Option<i64>,
    /// Response receive duration in nanoseconds.
    pub receiving_ns: Option<i64>,
    /// Total HTTP duration in nanoseconds.
    pub duration_ns: Option<i64>,
    /// Whether the request reused a connection.
    pub connection_reused: Option<bool>,
    /// Request bytes sent.
    pub data_sent_bytes: Option<u64>,
    /// Response bytes received.
    pub data_received_bytes: Option<u64>,
    /// Request chunks sent.
    pub chunks_sent: Option<u64>,
    /// Response chunks received.
    pub chunks_received: Option<u64>,
    /// Producer-observed AgentX metadata end, relative to dispatch start.
    /// `Some(0)` preserves an observed start fallback; `None` means this
    /// producer supplied no separate observation. This is not an HTTP trace
    /// capability and is not part of Native artifact trace projections.
    #[serde(default)]
    pub agentx_metadata_end_offset_ns: Option<i64>,
}

impl RequestTrace {
    /// Resolve the last raw-response instant on the caller's clock timeline.
    ///
    /// `start_ns`, `last_content_ns` and `terminal_ns` share one epoch; this
    /// trace's response timestamp is a start-relative offset. An absent or
    /// overflowing response offset falls back to last content, then terminal.
    pub fn last_response_end_ns(
        &self,
        start_ns: i64,
        last_content_ns: Option<i64>,
        terminal_ns: i64,
    ) -> i64 {
        self.last_response_ns
            .and_then(|offset| start_ns.checked_add(offset))
            .or(last_content_ns)
            .unwrap_or(terminal_ns)
    }

    /// Whether the transport recorded any trace phase or counter.
    ///
    /// Presence, not non-zero-ness: a phase measured as zero nanoseconds was
    /// still measured.
    pub fn is_present(&self) -> bool {
        self.stream_setup_ns.is_some()
            || self.last_response_ns.is_some()
            || self.blocked_ns.is_some()
            || self.dns_lookup_ns.is_some()
            || self.connecting_ns.is_some()
            || self.sending_ns.is_some()
            || self.waiting_ns.is_some()
            || self.receiving_ns.is_some()
            || self.duration_ns.is_some()
            || self.connection_reused.is_some()
            || self.data_sent_bytes.is_some()
            || self.data_received_bytes.is_some()
            || self.chunks_received.is_some()
            || self.chunks_sent.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reference_end_observation_does_not_claim_http_trace_or_change_native_end() {
        let trace = RequestTrace {
            agentx_metadata_end_offset_ns: Some(0),
            ..Default::default()
        };
        assert_ne!(trace, RequestTrace::default());
        assert!(!trace.is_present());
        assert_eq!(trace.last_response_end_ns(100, None, 150), 150);
    }

    #[test]
    fn last_response_end_preserves_presence_and_fallback_order() {
        let mut trace = RequestTrace {
            last_response_ns: Some(30),
            ..Default::default()
        };
        assert_eq!(trace.last_response_end_ns(100, Some(120), 150), 130);
        trace.last_response_ns = Some(0);
        assert!(trace.is_present());
        assert_eq!(trace.last_response_end_ns(100, Some(120), 150), 100);
        trace.last_response_ns = None;
        assert_eq!(trace.last_response_end_ns(100, Some(120), 150), 120);
        assert_eq!(trace.last_response_end_ns(100, None, 150), 150);
    }

    #[test]
    fn last_response_end_overflow_uses_fallback_without_wrapping() {
        let trace = RequestTrace {
            last_response_ns: Some(10),
            ..Default::default()
        };
        assert_eq!(
            trace.last_response_end_ns(i64::MAX - 2, Some(i64::MAX - 1), i64::MAX),
            i64::MAX - 1
        );
        assert_eq!(
            trace.last_response_end_ns(i64::MAX - 2, None, i64::MAX),
            i64::MAX
        );
    }
}
