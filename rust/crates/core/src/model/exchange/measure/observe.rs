// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Boundary observation values for scheduled turn dispatch.

use std::task::{Context, Poll};

use anyhow::Result;
use serde_json::Value;

use crate::model::exchange::credit::TurnResponse;
use crate::model::exchange::dispatch::ReplayTerminalStatus;
use crate::model::exchange::endpoint_models::ParsedResponse;
use crate::model::exchange::measure::{FinishReason, RequestTrace};

/// Backpressured endpoint-normalized response-frame consumer.
///
/// HTTP invokes this callback on the local reactor as each decoded SSE event
/// arrives. The poll/send split reserves bounded downstream capacity without
/// blocking a current-thread reactor or allocating a future per frame. Raw SSE
/// bytes never cross this seam.
pub trait TurnResponseObserver {
    /// Reserve capacity for the next endpoint-parsed frame.
    fn poll_ready(&self, context: &mut Context<'_>) -> Poll<Result<()>>;

    /// Send one frame after [`Self::poll_ready`] returned ready.
    fn start_send(&self, response: ParsedResponse) -> Result<()>;
}

/// Endpoint-normalized assistant and terminal metadata retained by the normal
/// dispatch path.
///
/// Scheduled workloads that only need continuation text can keep using
/// [`TurnDispatchOutcome::response_text`]. Stateful consumers use this richer
/// record to preserve reasoning, truncation, provider correlation, cache usage,
/// and infrastructure failures without reparsing transport payloads.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ModelResponseMetadata {
    /// User-visible assistant content without a separate reasoning channel.
    pub content: Option<String>,
    /// Client count of `content` from the sink's post-response accounting.
    pub client_output_tokens: Option<usize>,
    /// Provider-emitted reasoning content, when the endpoint distinguishes it.
    pub reasoning: Option<String>,
    /// A Responses stream-end failure event selected the oracle's plain-text
    /// assistant-turn fallback (`response.failed`, `response.incomplete`,
    /// `response.error`, or `error`). This is independent of provider success.
    pub responses_plain_text_fallback: bool,
    /// Prompt tokens served from a provider cache.
    pub cached_prompt_tokens: Option<u64>,
    /// Provider response identifier used by stateful APIs and artifacts.
    pub response_id: Option<String>,
    /// Endpoint-normalized finish reason, such as `stop` or `length`.
    pub finish_reason: Option<String>,
    /// The endpoint's exact terminal predicate classified the reply as stopped
    /// at its output-token cap. Independent of normalized diagnostic strings.
    pub truncated: bool,
    /// Exact generated token IDs from a token-native non-text response.
    pub output_token_ids: Option<Vec<u32>>,
    /// Prompt token IDs echoed by an endpoint honoring `return_token_ids`, sent
    /// once (first streaming chunk or the whole response), first-report-wins.
    pub prompt_token_ids: Option<Vec<u32>>,
    /// Reassembled OpenAI-compatible assistant message, including tool calls.
    ///
    /// Singular artifact/response-ID projection. Continuation replay uses
    /// [`Self::assistant_raw_messages`] instead so a multi-item turn is not
    /// collapsed to its first replay-safe item.
    pub assistant_message: Option<Value>,
    /// Full ordered HTTP assistant turn for continuation replay. The gRPC
    /// commit owns its ordered turn instead, and report capture drops this
    /// dispatch-only copy. `None` when this projection has no structured turn
    /// (plain text is carried by [`TurnDispatchOutcome::response_text`]).
    pub assistant_raw_messages: Option<Vec<Value>>,
    /// Stable transport/provider failure category for non-completed requests.
    pub error_kind: Option<String>,
    /// Human-readable transport/provider failure detail.
    pub error_message: Option<String>,
    /// Existing request-record policy classified a model context overflow,
    /// independently of optional chat capture and raw-artifact retention.
    pub context_overflow: bool,
}

/// The unit in which capture exceeded a bound. The exhaustive failure mapping
/// in the engine's agent client stays deliberately total over every
/// variant, including the decode-compatible `HistoryBudget` and `Frames`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptureOverflowKind {
    /// Conversation content/argument budget; does not terminate transport.
    HistoryBudget,
    /// Raw SSE data byte safety budget; terminates transport before retention.
    ResponseBytes,
    /// Raw SSE frame safety budget; terminates transport before retention.
    Frames,
}

/// Typed chat dispatch failure, independent of diagnostic display strings.
#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum DispatchFailure {
    /// The transport's original kind and HTTP status.
    #[error("chat transport failure ({kind:?}, status {status:?})")]
    Transport {
        /// Transport-owned error category.
        kind: crate::model::exchange::measure::ErrorKind,
        /// Actual HTTP status, when received.
        status: Option<u16>,
    },
    /// A bounded capture exceeded its budget.
    #[error("chat capture overflow ({kind:?})")]
    CaptureOverflow {
        /// The exceeded budget's unit.
        kind: CaptureOverflowKind,
    },
    /// Invalid or incomplete provider-authored chat framing.
    #[error("malformed chat stream")]
    MalformedStream,
    /// The transport reached a clean end-of-stream before the provider's
    /// terminal lifecycle event (`message_stop` / `response.completed`)
    /// arrived. Every received frame was well-formed — unlike
    /// [`Self::MalformedStream`], which a frame-level lifecycle or decoding
    /// violation latches — so this names an upstream truncation, not a
    /// capture failure.
    #[error("provider stream ended before its terminal lifecycle event")]
    StreamTruncated,
    /// More than 32 tool invocations; model-output rejection, not infrastructure.
    #[error("too many chat tool calls")]
    TooManyToolCalls,
    /// Classified by the existing request-record context-overflow policy.
    #[error("model context overflow")]
    ContextOverflow,
}

/// Bounded typed reply retained separately from ordinary record/metric content.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ChatCapture {
    /// A complete validated assistant message; absent on failure.
    pub message: Option<crate::model::exchange::wire::ChatMessage>,
    /// The provider's terminal choice reason.
    pub finish: Option<FinishReason>,
    /// Content and argument bytes (plus reasoning only when replayed).
    pub history_content_bytes: u64,
    /// Typed capture, provider-output or transport failure.
    pub failure: Option<DispatchFailure>,
    /// Retry-After received with this reply, independent of raw capture.
    pub retry_after: Option<String>,
    /// The capture observed canonical model output — text, reasoning content,
    /// or a tool-call fragment — accumulated per frame before finalization.
    /// This is deliberately not derived from the finalized `message` (absent
    /// exactly on failure) and is independent of the first-token/content
    /// timing witnesses: a tool-only reply produces no text timing. It gates
    /// truncated-stream retry (a paid prefix must never be re-issued) and is
    /// never a metrics input.
    pub canonical_output_observed: bool,
    /// Sticky paid-prefix usage evidence: at least one accepted frame reported
    /// positive provider output usage. Latched per frame by the dispatch
    /// reduction, so the last-wins usage fold and the u32 metric narrowing
    /// cannot erase it (a later zero or absent update never clears it), and
    /// usage above the u32 metric range still counts. Retry-gate evidence
    /// only — never a metric.
    pub positive_output_usage_observed: bool,
}

/// Authoritative completion/credit error evidence, independent of terminal,
/// display metadata, and artifact-record retention. This local fact is not serialized.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompletionError {
    /// The producer supplied no authoritative error evidence.
    Unknown,
    /// The completion carries no error, including canceled/no-record returns.
    Absent,
    /// The completion carries an actual error, including record-bearing HTTP 499
    /// and dispatch failures returned as `Err` without a transport record.
    Present,
}

impl CompletionError {
    /// Capture the actual record's final error presence before retention policy drops it.
    pub fn from_record(record: &crate::model::exchange::measure::RequestRecord) -> Self {
        Self::from_error_presence(record.error.is_some())
    }

    /// Capture final error presence from a transport-specific record.
    pub fn from_error_presence(has_error: bool) -> Self {
        if has_error {
            Self::Present
        } else {
            Self::Absent
        }
    }
}

/// Terminal result returned by a scheduled turn dispatcher.
#[derive(Clone, Debug)]
pub struct TurnDispatchOutcome {
    /// Actual completion error presence; never inferred from terminal or diagnostics.
    pub completion_error: CompletionError,
    /// Clock timestamp at which transport/backend dispatch began.
    pub start_ns: i64,
    /// Clock timestamp at which dispatch reached terminal.
    pub end_ns: i64,
    /// Clock timestamp of the last response that carried meaningful content
    /// (any endpoint-parsed response with a non-empty payload), distinct from
    /// `end_ns` when a trailing usage-only chunk or `[DONE]` frame follows the
    /// last content response with no intervening await. `None` when no
    /// response ever carried content (e.g. an errored or empty request).
    pub last_content_ns: Option<i64>,
    /// Terminal classification emitted to the measurement observer.
    pub terminal: ReplayTerminalStatus,
    /// Assistant text captured for the next turn's dynamic prompt splice.
    pub response_text: String,
    /// Rich model-response metadata captured by the ordinary endpoint parser.
    pub model_response: ModelResponseMetadata,
    /// Opt-in bounded typed chat reply. Dataset outcomes pay one pointer only.
    pub chat_capture: Option<Box<ChatCapture>>,
    /// Authoritative server prompt-token usage, when available.
    pub prompt_tokens: Option<u64>,
    /// Authoritative server completion-token usage, when available.
    pub completion_tokens: Option<u64>,
    /// Fine-grained transport metrics, when the backend supplies them.
    pub http: RequestTrace,
}

impl TurnDispatchOutcome {
    /// Last retained raw response on this outcome's clock timeline, falling
    /// back to the last content response and then transport termination.
    pub fn last_response_end_ns(&self) -> i64 {
        self.http
            .last_response_end_ns(self.start_ns, self.last_content_ns, self.end_ns)
    }

    /// Whether the request-record policy classified a model context overflow.
    pub fn is_context_overflow(&self) -> bool {
        self.model_response.context_overflow
    }

    /// Whether the endpoint's exact terminal predicate classified this reply as
    /// stopped at the output-token cap.
    ///
    /// Chat/completions require a final finish-bearing `choices[0]` whose reason
    /// is exactly `length`; Responses requires a final status-bearing object
    /// that is `incomplete` for `max_output_tokens`; Anthropic requires its last
    /// reported stop reason to be `max_tokens`. Every other endpoint is false.
    /// The transport owns that stateful predicate, so normalized diagnostic
    /// finish strings cannot widen it.
    pub fn is_truncated(&self) -> bool {
        self.model_response.truncated
    }

    /// Project the fields a continuation request needs into a [`TurnResponse`].
    ///
    /// Request-rate, user-centric, and fixed-schedule completion hooks all build
    /// the same continuation response from this outcome; this keeps that shape in
    /// one place.
    pub fn to_turn_response(&self) -> TurnResponse {
        TurnResponse {
            text: self.response_text.clone(),
            assistant_message: self.model_response.assistant_message.clone(),
            assistant_raw_messages: self.model_response.assistant_raw_messages.clone(),
            output_token_ids: self.model_response.output_token_ids.clone(),
            completion_tokens: self.completion_tokens,
            client_completion_tokens: self.client_reply_tokens(),
            terminal: self.terminal,
        }
    }

    /// The token count a continuation charges for this reply when it is
    /// captured into a later request's history: the server's completion count,
    /// else the client count of the exact captured text.
    pub fn captured_reply_tokens(&self) -> Option<u64> {
        self.completion_tokens
            .or_else(|| self.client_reply_tokens())
    }

    /// The client output count, only when it counts exactly the replay text.
    fn client_reply_tokens(&self) -> Option<u64> {
        let replay_text = if self.model_response.assistant_raw_messages.is_none() {
            self.model_response
                .assistant_message
                .as_ref()
                .and_then(|message| message.get("content"))
                .and_then(serde_json::Value::as_str)
                .unwrap_or(self.response_text.as_str())
        } else {
            self.response_text.as_str()
        };
        self.model_response
            .client_output_tokens
            .filter(|_| self.model_response.content.as_deref() == Some(replay_text))
            .and_then(|tokens| u64::try_from(tokens).ok())
    }
}

#[cfg(test)]
mod layout_tests {
    use super::*;

    #[test]
    fn continuation_reuses_only_a_count_of_the_exact_captured_text() {
        let mut outcome = TurnDispatchOutcome {
            completion_error: CompletionError::Unknown,
            start_ns: 0,
            end_ns: 1,
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: "answer".into(),
            model_response: ModelResponseMetadata {
                content: Some("answer".into()),
                client_output_tokens: Some(7),
                assistant_raw_messages: Some(vec![serde_json::json!({
                    "type": "message",
                    "role": "assistant",
                    "content": "answer"
                })]),
                ..ModelResponseMetadata::default()
            },
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: Some(3),
            http: RequestTrace::default(),
        };
        let response = outcome.to_turn_response();
        assert_eq!(
            response.assistant_raw_messages, outcome.model_response.assistant_raw_messages,
            "report retention policy must not discard continuation replay"
        );
        assert_eq!(response.completion_tokens, Some(3));
        assert_eq!(response.client_completion_tokens, Some(7));
        outcome.response_text = "reasoninganswer".into();
        assert_eq!(outcome.to_turn_response().client_completion_tokens, None);
        outcome.response_text.clear();
        outcome.model_response.content = None;
        assert_eq!(outcome.to_turn_response().client_completion_tokens, None);
    }

    #[test]
    fn context_overflow_accessor_uses_only_request_record_classification() {
        let mut outcome = TurnDispatchOutcome {
            completion_error: CompletionError::Unknown,
            start_ns: 0,
            end_ns: 1,
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Failed,
            response_text: String::new(),
            model_response: ModelResponseMetadata {
                error_message: Some("maximum context length exceeded".into()),
                ..Default::default()
            },
            chat_capture: Some(Box::new(ChatCapture {
                failure: Some(DispatchFailure::ContextOverflow),
                ..Default::default()
            })),
            prompt_tokens: None,
            completion_tokens: None,
            http: RequestTrace::default(),
        };
        assert!(!outcome.is_context_overflow());
        outcome.chat_capture = None;
        outcome.model_response.error_message = None;
        outcome.model_response.context_overflow = true;
        assert!(outcome.is_context_overflow());
    }

    #[test]
    fn truncation_signal_uses_the_endpoint_predicate_not_a_diagnostic_string() {
        let outcome = |finish_reason: Option<&str>, truncated: bool| TurnDispatchOutcome {
            completion_error: CompletionError::Absent,
            start_ns: 0,
            end_ns: 1,
            last_content_ns: None,
            terminal: ReplayTerminalStatus::Completed,
            response_text: "answer".into(),
            model_response: ModelResponseMetadata {
                finish_reason: finish_reason.map(str::to_owned),
                truncated,
                ..ModelResponseMetadata::default()
            },
            chat_capture: None,
            prompt_tokens: None,
            completion_tokens: Some(3),
            http: RequestTrace::default(),
        };
        assert!(outcome(Some("length"), true).is_truncated());
        assert!(!outcome(Some("stop"), false).is_truncated());
        assert!(!outcome(Some("tool_calls"), false).is_truncated());
        assert!(!outcome(None, false).is_truncated());
        assert!(
            !outcome(Some("length"), false).is_truncated(),
            "a normalized string alone must not manufacture truncation"
        );
    }

    #[test]
    fn dataset_outcome_grows_by_one_pointer_only() {
        // The pre-capture field set, solely to pin the additive hot-path layout cost.
        #[allow(dead_code)]
        struct DatasetOutcome {
            completion_error: CompletionError,
            start_ns: i64,
            end_ns: i64,
            last_content_ns: Option<i64>,
            terminal: ReplayTerminalStatus,
            response_text: String,
            model_response: ModelResponseMetadata,
            prompt_tokens: Option<u64>,
            completion_tokens: Option<u64>,
            http: RequestTrace,
        }
        assert_eq!(
            std::mem::size_of::<TurnDispatchOutcome>(),
            std::mem::size_of::<DatasetOutcome>() + std::mem::size_of::<usize>()
        );
    }
}
