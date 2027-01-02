// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The boundary-owned endpoint facts a transport plugin is allowed to see.
//!
//! The runtime's `PreparedEndpoint` closes over the segment store, the authored
//! dialect implementation, and the whole endpoint registry, so it cannot cross
//! the plugin ABI. What a transport actually reads off a prepared endpoint is a
//! handful of scalars: the canonical id it verifies its dense table slot
//! against, the request path it dials, and two response-shape flags that decide
//! how a stream is reduced.
//!
//! [`TransportEndpointDescriptor`] is exactly that projection. It is produced
//! once per turn, on the runtime side, by resolving the dense endpoint key
//! against the worker-local prepared table — so the table lookup stays runtime
//! business and the plugin receives owned, store-free values.

/// The store-free endpoint projection carried on a dispatchable turn.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TransportEndpointDescriptor {
    /// Canonical endpoint identifier, such as `chat` or `kserve_v2_infer`.
    ///
    /// A worker that resolves a dense key to a different id must refuse the
    /// dispatch rather than send to whatever endpoint occupies the slot.
    pub id: String,
    /// Default request path for this endpoint, when the dialect declares one.
    pub endpoint_path: Option<String>,
    /// Streaming request path override, when the dialect declares one.
    pub streaming_path: Option<String>,
    /// Whether this endpoint produces output tokens.
    ///
    /// Drives token-level reduction: an endpoint that produces no tokens has no
    /// TTFT or ITL to report, and reducing its response as if it did would
    /// invent timing facts.
    pub produces_tokens: bool,
    /// Whether the endpoint reports `usage` on every streamed chunk rather than
    /// only on the terminal frame.
    pub per_chunk_usage: bool,
}

impl TransportEndpointDescriptor {
    /// Construct a descriptor from its canonical id, leaving every optional
    /// fact absent.
    pub fn new(id: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            endpoint_path: None,
            streaming_path: None,
            produces_tokens: false,
            per_chunk_usage: false,
        }
    }

    /// The path this turn dials, honoring the streaming override when the turn
    /// is streamed and the dialect declared a separate streaming path.
    pub fn path_for(&self, streaming: bool) -> Option<&str> {
        if streaming && let Some(path) = self.streaming_path.as_deref() {
            return Some(path);
        }
        self.endpoint_path.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_streaming_turn_prefers_the_streaming_path_when_one_is_declared() {
        let mut descriptor = TransportEndpointDescriptor::new("chat");
        descriptor.endpoint_path = Some("/v1/chat/completions".to_string());

        assert_eq!(descriptor.path_for(true), Some("/v1/chat/completions"));

        descriptor.streaming_path = Some("/v1/chat/stream".to_string());
        assert_eq!(descriptor.path_for(true), Some("/v1/chat/stream"));
        assert_eq!(descriptor.path_for(false), Some("/v1/chat/completions"));
    }

    #[test]
    fn an_endpoint_with_no_declared_path_reports_none() {
        assert_eq!(
            TransportEndpointDescriptor::new("chat").path_for(true),
            None
        );
    }
}
