// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The type-erased transport seam the transport registry can hold.
//!
//! The runtime's `ExecutionSinkBuilder` is generic over an associated `Sink` and
//! is monomorphized into each transport, so the worker loop calls the concrete
//! sink with no vtable hop. That is the right shape for the per-request path and
//! the wrong shape for a registry: the registry stores heterogeneous transports
//! behind one `dyn` and cannot name an associated type.
//!
//! [`DynTransportBuilder`] and [`DynWorkerSink`] are that registry-facing half.
//! The erasure costs one vtable indirection per *dispatch*, not per token, so it
//! sits outside the hot loop: a sink is built once per worker and the returned
//! `Box<dyn DynWorkerSink>` drives a whole request, including every token
//! observation, through the concrete type behind it.

use std::rc::Rc;

use crate::clock::Clock;
use crate::model::exchange::dispatch::{ReplayTerminalStatus, RequestObserver};
use crate::model::exchange::measure::TraceData;
use anyhow::Result;
use bytes::Bytes;
use serde_json::Value;

use crate::model::exchange::transport::turn::DispatchableTurn;

/// Model-response facts a transport parsed out of a terminal response.
///
/// Kept separate from the raw payload so a stateful consumer can preserve
/// reasoning, truncation, provider correlation, and failure classification
/// without reparsing transport bytes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelResponseFacts {
    /// User-visible assistant content, without a separate reasoning channel.
    pub content: Option<String>,
    /// Provider-emitted reasoning content, when the endpoint distinguishes it.
    pub reasoning: Option<String>,
    /// Prompt tokens served from a provider cache.
    pub cached_prompt_tokens: Option<u64>,
    /// Provider response identifier used by stateful APIs and artifacts.
    pub response_id: Option<String>,
    /// Endpoint-normalized finish reason, such as `stop` or `length`.
    pub finish_reason: Option<String>,
    /// Exact generated token IDs from a token-native non-text response.
    pub output_token_ids: Option<Vec<u32>>,
    /// Reassembled OpenAI-compatible assistant message, including tool calls.
    pub assistant_message: Option<Value>,
    /// Stable transport/provider failure category for a non-completed request.
    pub error_kind: Option<String>,
    /// Human-readable transport/provider failure detail.
    pub error_message: Option<String>,
}

/// The terminal outcome of one dispatched turn.
///
/// Timestamps are on the sink's own [`Clock`] timeline, so a virtual-clock run
/// reduces byte-identically to a real-clock one.
#[derive(Clone, Debug)]
pub struct TransportDispatchResult {
    /// Clock timestamp at which transport dispatch began.
    pub start_ns: i64,
    /// Clock timestamp at which dispatch reached terminal.
    pub end_ns: i64,
    /// Terminal classification emitted to the measurement observer.
    pub terminal: ReplayTerminalStatus,
    /// Assistant text captured for the next turn's dynamic prompt splice.
    pub response_text: String,
    /// Rich model-response metadata captured by the endpoint parser.
    pub model_response: ModelResponseFacts,
    /// Authoritative server prompt-token usage, when the endpoint reported it.
    ///
    /// Absent stays absent: a missing `usage` field is never defaulted to zero,
    /// because zero is a meaningful count.
    pub prompt_tokens: Option<u64>,
    /// Authoritative server completion-token usage, when reported.
    pub completion_tokens: Option<u64>,
    /// Fine-grained connection and request trace timing.
    pub trace: TraceData,
    /// Canonical request payload, before transport-specific body preparation.
    ///
    /// Retained only for the raw-record artifact. A run with no raw artifact
    /// leaves this empty rather than shipping the payload to a consumer that
    /// will drop it.
    pub request_payload: Bytes,
}

impl TransportDispatchResult {
    /// Whether this request reused an already-established connection.
    ///
    /// A trace that never recorded a reuse timestamp is not a reuse: absent
    /// evidence is reported as a fresh connection rather than guessed.
    pub const fn connection_reused(&self) -> bool {
        self.trace.connection_reused_ns.is_some()
    }
}

/// The registry-facing worker-local dispatch half of a transport.
///
/// `?Send`: a sink lives on one current-thread runtime with its worker-local
/// client and measurement state, so it needs no synchronization and its dispatch
/// future is not required to be `Send`.
///
/// `dispatch_measured` must not measure itself. The execution capsule applies
/// measurement once around this call; a sink that also measured internally would
/// double-count arrival and terminal facts, changing recorded TTFT and latency.
#[async_trait::async_trait(?Send)]
pub trait DynWorkerSink {
    /// Anchor this worker's measurement to the run origin, in clock ns.
    ///
    /// Shared with the worker observer so TTFT and ITL are not offset by the
    /// duration of run setup.
    fn set_run_origin(&self, origin_ns: i64);

    /// The worker-local clock every measurement and firing gate routes through.
    fn clock(&self) -> &dyn Clock;

    /// Whether this transport can stream partial responses to a live observer.
    fn supports_response_streaming(&self) -> bool {
        false
    }

    /// Drive one turn to terminal, emitting observations through `observer`.
    ///
    /// `on_first_token` fires once with TTFT in nanoseconds. It is separate from
    /// the observer's token events because it releases the issuer's prefill slot,
    /// which is a scheduling action rather than a measurement.
    async fn dispatch_measured(
        &self,
        observer: &dyn RequestObserver,
        turn: DispatchableTurn,
        on_first_token: &dyn Fn(i64),
    ) -> Result<TransportDispatchResult>;

    /// Release worker-local transport resources after all requests are terminal.
    async fn shutdown(&self) -> Result<()> {
        Ok(())
    }
}

/// The registry-facing builder that produces one worker-local sink per worker.
///
/// `Send + Sync + 'static` so a single builder is shared by every worker thread;
/// it is the only half that crosses threads. It builds each sink on that worker's
/// own reactor, so `!Send` worker state — a hyper client, an `Rc<dyn Clock>`, a
/// connection pool — never has to move between threads.
pub trait DynTransportBuilder: Send + Sync + 'static {
    /// A stable label for diagnostics and worker-thread naming (`"http"`,
    /// `"grpc"`). Not a registry identifier.
    fn label(&self) -> &'static str;

    /// Build worker `worker_id`'s sink on that worker's own reactor.
    fn build_sink(&self, clock: Rc<dyn Clock>, worker_id: usize) -> Result<Box<dyn DynWorkerSink>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn result() -> TransportDispatchResult {
        TransportDispatchResult {
            start_ns: 0,
            end_ns: 1,
            terminal: ReplayTerminalStatus::Completed,
            response_text: String::new(),
            model_response: ModelResponseFacts::default(),
            prompt_tokens: None,
            completion_tokens: None,
            trace: TraceData::default(),
            request_payload: Bytes::new(),
        }
    }

    #[test]
    fn an_unreported_connection_reuse_is_not_a_reuse() {
        let mut dispatch = result();
        assert!(!dispatch.connection_reused());

        dispatch.trace.connection_reused_ns = Some(42);
        assert!(dispatch.connection_reused());
    }

    /// The registrar stores builders behind one `dyn`, so the trait has to be
    /// object-safe. This fails to compile if an associated type or a generic
    /// method is ever added to it.
    #[test]
    fn the_builder_is_object_safe() {
        const fn assert_object_safe(_builder: Option<&dyn DynTransportBuilder>) {}
        assert_object_safe(None);
    }
}
