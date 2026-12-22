// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The runtime adapter: `aiperf_engine::kernel::agent::model::ModelClient` over the request plane.
//!
//! Each call assembles the request body from the append-only history through
//! the segment-store owner (`build_message_body_from_wire_parts`, so no second
//! body builder exists), issues it as a guard-stamped authored turn through
//! `ScheduledRuntime::issue_turn_and_wait` with the session's abort token as
//! its one cancellation input, and maps the settled typed capture to
//! `ModelCallOutcome` through the typed failure table. Nothing here reads an
//! error string: the mapping consumes `DispatchFailure`, `ErrorKind` and the
//! HTTP status only.

use std::cell::{Cell, RefCell};
use std::num::NonZeroU32;
use std::rc::Rc;

use async_trait::async_trait;
use bytes::Bytes;

use crate::kernel::agent::history::ChatHistory;
use aiperf_core::clock::ClockDeadline;
use aiperf_core::model::agent::cancel::CancelSource;
use aiperf_core::model::agent::stop::ProviderFailureClass;
use aiperf_core::model::agent::trajectory::FormatErrorKind;
use aiperf_core::model::agent::trajectory::Usage;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::credit::TurnEndpoint;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::measure::CaptureOverflowKind;
use aiperf_core::model::exchange::measure::DispatchFailure;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::FinishReason;
use aiperf_core::model::exchange::transport::ResponseCapture;
use aiperf_core::segment_store::body_plan::RequestBody;
use aiperf_core::segment_store::materialize::build_message_body_from_wire_parts;
use aiperf_workloads::agent::action::ModelCall;
use aiperf_workloads::agent::api::cancel::CancelLatch;
use uuid::Uuid;
use {crate::kernel::agent::model::ModelCallOutcome, crate::kernel::agent::model::ModelClient};

use aiperf_workloads::multiturn::AuthoredTurn;
use aiperf_workloads::scheduling::scheduled::ScheduledRuntime;
use aiperf_workloads::scheduling::session::SessionGuard;

#[path = "retry.rs"]
mod retry;

/// Where every model call of one agent session, and of its delegated
/// children, is sent: the prepared endpoint binding, that endpoint's request
/// headers, and the resolved per-session envelope tail (`model`, `stream`,
/// `stream_options`, sampling, extras and `tools`). Built once per session and
/// shared by `Rc` between the root and its children, which call the same
/// endpoint with the same program.
pub struct ModelCallTarget {
    /// Authored endpoint framing, shared by root and delegated model calls.
    pub streaming: bool,
    /// Backend-scoped Responses system-message lowering selected before listener routing.
    pub uses_codex_instructions: bool,
    /// Exact runtime provenance used only for credential-exfiltration checks.
    pub secret_values: aiperf_core::model::exchange::redact::SecretValues,
    /// The trial's prepared endpoint binding.
    pub endpoint: PreparedEndpointReference,
    /// The bound prepared endpoint's request headers, sent with every call
    /// (see `AuthoredTurn::request_headers`).
    pub request_headers: aiperf_core::model::exchange::headers::HeaderList,
    /// The serialized per-session envelope tail each call's body splices.
    pub override_inner: Bytes,
}

/// Prints header names only: `request_headers` carries the endpoint
/// credential.
impl std::fmt::Debug for ModelCallTarget {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ModelCallTarget")
            .field("endpoint", &self.endpoint)
            .field(
                "request_header_names",
                &self.request_headers.keys().collect::<Vec<_>>(),
            )
            .field("override_inner_bytes", &self.override_inner.len())
            .finish()
    }
}

/// The session-scoped model client: one per agent session, built by
/// [`crate::phase::agent::AgentSessionRunner`] over the trial's request plane.
///
/// The override bytes (`model`, `stream`, `stream_options`, sampling, extras
/// and `tools`) are serialized once per session at construction; each call
/// splices the current history into a fresh `RequestBody::Wire`.
pub struct ScheduledModelClient<'g> {
    runtime: Rc<ScheduledRuntime>,
    guard: &'g SessionGuard,
    abort: CancelLatch,
    stop: CancelLatch,
    retry_policy: Cell<aiperf_core::model::agent::spec::ModelRetryPolicy>,
    target: Rc<ModelCallTarget>,
    max_response_bytes: NonZeroU32,
    max_retained_bytes: NonZeroU32,
    max_tool_calls: Option<NonZeroU32>,
    /// The previous call's server-reported `prompt_tokens + completion_tokens`
    /// (0 before the first settlement), carried into the next turn's
    /// `input_length` for arrival accounting.
    previous_tokens: Cell<u64>,
    retry_deadline: RefCell<Option<ClockDeadline>>,
    allowance_clock: RefCell<Option<Rc<dyn aiperf_core::clock::Clock>>>,
    allowance_admitted_ns: Rc<Cell<Option<i64>>>,
    /// The trial-local persistence-provenance scope: every issued request's
    /// record UUID is bound to its registered logical call at issuance, so a
    /// request row retained at begin stays proven however the call settles.
    persistence: Option<aiperf_core::model::exchange::redact::PersistenceSecrets>,
}

impl<'g> ScheduledModelClient<'g> {
    /// Compose the client over its session guard. `target` is the session's
    /// shared call target; `max_response_bytes` and `max_retained_bytes` are
    /// per-response allocation envelopes, not cumulative history policy.
    pub fn new(
        runtime: Rc<ScheduledRuntime>,
        guard: &'g SessionGuard,
        cancel: aiperf_workloads::agent::cancel::SessionCancel,
        target: Rc<ModelCallTarget>,
        max_response_bytes: NonZeroU32,
        max_retained_bytes: NonZeroU32,
        max_tool_calls: Option<NonZeroU32>,
    ) -> Self {
        Self {
            runtime,
            guard,
            abort: cancel.abort,
            stop: cancel.stop,
            retry_policy: Cell::new(Default::default()),
            target,
            max_response_bytes,
            max_retained_bytes,
            max_tool_calls,
            previous_tokens: Cell::new(0),
            retry_deadline: RefCell::new(None),
            allowance_clock: RefCell::new(None),
            allowance_admitted_ns: Rc::new(Cell::new(None)),
            persistence: None,
        }
    }

    /// Bind the trial's persistence-provenance scope (the eval composition;
    /// profile sessions have none and register nothing).
    pub fn with_persistence_scope(
        mut self,
        scope: Option<aiperf_core::model::exchange::redact::PersistenceSecrets>,
    ) -> Self {
        self.persistence = scope;
        self
    }

    /// The guard's session identity (the run's per-agent `x_correlation_id`).
    pub fn session_id(&self) -> &str {
        self.guard.id()
    }
}

#[async_trait(?Send)]
impl ModelClient for ScheduledModelClient<'_> {
    fn set_deadline(&self, deadline: Option<ClockDeadline>) {
        *self.retry_deadline.borrow_mut() = deadline;
    }

    fn set_allowance_clock(&self, clock: Rc<dyn aiperf_core::clock::Clock>) {
        *self.allowance_clock.borrow_mut() = Some(clock);
    }

    fn allowance_admitted_ns(&self) -> Option<i64> {
        self.allowance_admitted_ns.get()
    }

    fn set_retry_policy(&self, policy: aiperf_core::model::agent::spec::ModelRetryPolicy) {
        self.retry_policy.set(policy);
    }

    async fn call(&self, call: &ModelCall, history: &ChatHistory) -> ModelCallOutcome {
        // Capture guards one response's allocations. Cumulative history admission
        // belongs to the agent runner and must not shrink this response envelope.
        let response_capture = ResponseCapture::chat_message(
            self.max_response_bytes,
            self.max_retained_bytes,
            self.max_tool_calls,
        );
        // Chat keeps its byte-native body; every other dialect lowers the
        // canonical envelope to its provider shape. The lowering consumes the
        // message wires and the pre-serialized override tail directly, so the
        // whole conversation history is never materialized as a `Value` and
        // re-emitted per call.
        let body = if self.target.endpoint.endpoint_id.as_str() == "chat" {
            build_message_body_from_wire_parts(history.messages(), &self.target.override_inner)
        } else {
            match aiperf_core::endpoints::format_agent_body_from_wire_parts(
                self.target.endpoint.endpoint_id.as_str(),
                self.target.uses_codex_instructions,
                history.messages(),
                &self.target.override_inner,
            ) {
                Ok(body) => body,
                Err(_) => {
                    return ModelCallOutcome::Failed {
                        class: ProviderFailureClass::Malformed,
                    };
                }
            }
        };
        let make_turn = || AuthoredTurn {
            endpoint: TurnEndpoint::Prepared(self.target.endpoint.clone()),
            request_body: Some(RequestBody::Wire(body.clone())),
            request_headers: self.target.request_headers.clone(),
            effective_model: None,
            input_length: self.previous_tokens.get() as usize,
            // Zero is the accounting sentinel for an unauthored cap; the
            // request body above omits the field rather than sending zero.
            max_output_tokens: call.max_output_tokens.map_or(0, |cap| cap as usize),
            is_streaming: self.target.streaming,
            response_capture,
        };
        let (credit, outcome, first_token) =
            match self.issue_with_retry(make_turn, call.call.get()).await {
                Ok(settled) => settled,
                Err(error) => return error.into_outcome(),
            };
        // A dispatch cancelled through the abort token settles with a Canceled
        // terminal and no capture; name the latch that fired. The runner
        // re-reads the latches after settlement, so a mis-named source here is
        // corrected there.
        if outcome.terminal == ReplayTerminalStatus::Canceled {
            return ModelCallOutcome::Cancelled {
                source: self.abort.source().unwrap_or(CancelSource::PhaseEnd),
            };
        }
        let Some(capture) = outcome.chat_capture else {
            // The dispatcher always fills the capture for a `ChatMessage`
            // turn; a missing capture means the dispatch task itself failed,
            // which is infrastructure, not model output.
            return ModelCallOutcome::Failed {
                class: ProviderFailureClass::Unavailable,
            };
        };
        if let Some(failure) = capture.failure {
            return map_failure(failure, credit.turn_uuid, &self.abort);
        }
        let Some(message) = capture.message else {
            return ModelCallOutcome::Failed {
                class: ProviderFailureClass::Malformed,
            };
        };
        if !self.target.secret_values.is_empty()
            && message.tool_calls.iter().any(|tool| {
                self.target.secret_values.contains_text(&tool.function.name)
                    || serde_json::from_str::<serde_json::Value>(&tool.function.arguments)
                        .ok()
                        .is_some_and(|mut args| self.target.secret_values.redact_json(&mut args))
            })
        {
            // Host-held credentials must not cross into task tool execution.
            // Other provider text stays live; persistence copies are redacted by the sink.
            tracing::warn!(
                "provider tool output contained an env-sourced credential; execution rejected"
            );
            return ModelCallOutcome::Failed {
                class: ProviderFailureClass::Malformed,
            };
        }
        let prompt_tokens = outcome.prompt_tokens.unwrap_or(0);
        let completion_tokens = outcome.completion_tokens.unwrap_or(0);
        self.previous_tokens.set(prompt_tokens + completion_tokens);
        ModelCallOutcome::Completed {
            message,
            finish: capture.finish.unwrap_or(FinishReason::Other),
            usage: Usage {
                prompt_tokens: u32::try_from(prompt_tokens).unwrap_or(u32::MAX),
                cached_prompt_tokens: u32::try_from(
                    outcome.model_response.cached_prompt_tokens.unwrap_or(0),
                )
                .unwrap_or(u32::MAX),
                completion_tokens: u32::try_from(completion_tokens).unwrap_or(u32::MAX),
            },
            record_uuid: credit.turn_uuid,
            start_ns: outcome.start_ns,
            first_token_ns: first_token.map(|delta| outcome.start_ns.saturating_add(delta)),
            end_ns: outcome.end_ns,
        }
    }
}

/// The typed failure table: one row per `DispatchFailure`, and an
/// exhaustive `ErrorKind` match with no wildcard and no string matching.
/// `record_uuid` is the issued turn's standard record linkage: the rejection
/// arms that settle as model output keep it (the request plane's raw capture
/// of the refused stream joins by it); the infrastructure arms produce no
/// format observation at all.
fn map_failure(
    failure: DispatchFailure,
    record_uuid: Uuid,
    abort: &CancelLatch,
) -> ModelCallOutcome {
    match failure {
        // Verified and scored: the trial stays in the denominator.
        DispatchFailure::ContextOverflow => ModelCallOutcome::ContextOverflow,
        // Model output, not transport: a format error observation, never an
        // infrastructure retry.
        DispatchFailure::TooManyToolCalls => ModelCallOutcome::ModelOutputRejected {
            kind: FormatErrorKind::TooManyToolCalls,
            record_uuid,
        },
        // The history budget is not a provider failure: it maps to the
        // history-bytes limit after settlement.
        DispatchFailure::CaptureOverflow {
            kind: CaptureOverflowKind::HistoryBudget,
        } => ModelCallOutcome::Overflow {
            kind: CaptureOverflowKind::HistoryBudget,
        },
        // Raw safety-cap trips end the stream as a transport error:
        // infrastructure (retried, never scored).
        DispatchFailure::CaptureOverflow {
            kind: raw @ (CaptureOverflowKind::ResponseBytes | CaptureOverflowKind::Frames),
        } => ModelCallOutcome::Overflow { kind: raw },
        DispatchFailure::MalformedStream => ModelCallOutcome::Failed {
            class: ProviderFailureClass::Malformed,
        },
        // A clean-EOF truncation keeps the provider-failed malformed
        // classification: the typed distinction rides in the record's error
        // detail, and the in-call retry gate (`retry.rs`) is the only place
        // that treats it differently from a frame-level violation.
        DispatchFailure::StreamTruncated => ModelCallOutcome::Failed {
            class: ProviderFailureClass::Malformed,
        },
        DispatchFailure::Transport { kind, status } => map_transport(kind, status, abort),
    }
}

/// Map each typed request failure to the agent outcome classification.
fn map_transport(kind: ErrorKind, status: Option<u16>, abort: &CancelLatch) -> ModelCallOutcome {
    match kind {
        ErrorKind::Http => match status {
            Some(401 | 403) => ModelCallOutcome::Failed {
                class: ProviderFailureClass::Auth,
            },
            Some(404) => ModelCallOutcome::Failed {
                class: ProviderFailureClass::ModelNotFound,
            },
            // Final 429: retries disabled, trial bound, wall, or Retry-After refusal.
            Some(429) => ModelCallOutcome::Failed {
                class: ProviderFailureClass::RateLimitExhausted,
            },
            Some(400..=499) => ModelCallOutcome::Failed {
                class: ProviderFailureClass::RequestRejected,
            },
            // 5xx, and an HTTP-class failure with no status retained.
            _ => ModelCallOutcome::Failed {
                class: ProviderFailureClass::Unavailable,
            },
        },
        ErrorKind::Connect
        | ErrorKind::Timeout
        | ErrorKind::SendTimeout
        | ErrorKind::Other
        | ErrorKind::InvalidInferenceResult => {
            ModelCallOutcome::Failed {
                class: ProviderFailureClass::Unavailable,
            }
        }
        // The only way an agent turn is cancelled is the session's abort latch
        // (authored turns carry no `cancel_after_ns`). Without a fired latch a
        // `Cancelled` kind is an ordinary transport failure.
        ErrorKind::Cancelled => match abort.source() {
            Some(source) => ModelCallOutcome::Cancelled { source },
            None => ModelCallOutcome::Failed {
                class: ProviderFailureClass::Unavailable,
            },
        },
        ErrorKind::Sse
        | ErrorKind::Decode
        | ErrorKind::Protocol
        | ErrorKind::SseDepthLimit
        // An AWS eventstream frame/decode failure is a malformed
        // provider stream, same as the SSE rows.
        | ErrorKind::AwsEventStream => ModelCallOutcome::Failed {
            class: ProviderFailureClass::Malformed,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The class a `Failed` outcome carries, for table assertions.
    fn failed_class(outcome: &ModelCallOutcome) -> Option<ProviderFailureClass> {
        match outcome {
            ModelCallOutcome::Failed { class } => Some(*class),
            _ => None,
        }
    }

    /// The capture rows of the typed failure table.
    #[test]
    fn capture_rows_map_without_string_matching() {
        let abort = CancelLatch::new();
        let record_uuid = Uuid::from_u64_pair(7, 77);
        assert!(matches!(
            map_failure(DispatchFailure::ContextOverflow, record_uuid, &abort),
            ModelCallOutcome::ContextOverflow
        ));
        assert!(matches!(
            map_failure(DispatchFailure::TooManyToolCalls, record_uuid, &abort),
            ModelCallOutcome::ModelOutputRejected {
                kind: FormatErrorKind::TooManyToolCalls,
                record_uuid: linked
            } if linked == record_uuid
        ));
        assert!(matches!(
            map_failure(
                DispatchFailure::CaptureOverflow {
                    kind: CaptureOverflowKind::HistoryBudget
                },
                record_uuid,
                &abort
            ),
            ModelCallOutcome::Overflow {
                kind: CaptureOverflowKind::HistoryBudget
            }
        ));
        for kind in [
            CaptureOverflowKind::ResponseBytes,
            CaptureOverflowKind::Frames,
        ] {
            assert!(
                matches!(
                    map_failure(DispatchFailure::CaptureOverflow { kind }, record_uuid, &abort),
                    ModelCallOutcome::Overflow { kind: mapped } if mapped == kind
                ),
                "raw safety-cap kind {kind:?} stays an overflow outcome"
            );
        }
        assert_eq!(
            failed_class(&map_failure(
                DispatchFailure::MalformedStream,
                record_uuid,
                &abort
            )),
            Some(ProviderFailureClass::Malformed)
        );
        // A clean-EOF truncation shares the malformed provider-failure row;
        // only the retry gate distinguishes it from a frame-level violation.
        assert_eq!(
            failed_class(&map_failure(
                DispatchFailure::StreamTruncated,
                record_uuid,
                &abort
            )),
            Some(ProviderFailureClass::Malformed)
        );
    }

    /// The HTTP status rows of the typed failure table.
    #[test]
    fn http_status_rows() {
        let abort = CancelLatch::new();
        let record_uuid = Uuid::from_u64_pair(7, 77);
        let map = |status| {
            map_failure(
                DispatchFailure::Transport {
                    kind: ErrorKind::Http,
                    status,
                },
                record_uuid,
                &abort,
            )
        };
        assert_eq!(
            failed_class(&map(Some(401))),
            Some(ProviderFailureClass::Auth)
        );
        assert_eq!(
            failed_class(&map(Some(403))),
            Some(ProviderFailureClass::Auth)
        );
        assert_eq!(
            failed_class(&map(Some(404))),
            Some(ProviderFailureClass::ModelNotFound)
        );
        assert_eq!(
            failed_class(&map(Some(429))),
            Some(ProviderFailureClass::RateLimitExhausted)
        );
        for status in [400, 402, 418, 422, 499] {
            assert_eq!(
                failed_class(&map(Some(status))),
                Some(ProviderFailureClass::RequestRejected),
                "non-auth 4xx {status} is a deterministic rejection"
            );
        }
        for status in [500, 502, 503] {
            assert_eq!(
                failed_class(&map(Some(status))),
                Some(ProviderFailureClass::Unavailable),
                "5xx {status} is infrastructure"
            );
        }
        assert_eq!(
            failed_class(&map(None)),
            Some(ProviderFailureClass::Unavailable)
        );
    }

    /// Every `ErrorKind` variant maps to exactly one row; the match is
    /// exhaustive with no wildcard, so a new variant fails to compile.
    #[test]
    fn every_typed_transport_error_maps_to_exactly_one_row() {
        let abort = CancelLatch::new();
        let record_uuid = Uuid::from_u64_pair(7, 77);
        let map = |kind| {
            map_failure(
                DispatchFailure::Transport { kind, status: None },
                record_uuid,
                &abort,
            )
        };
        assert_eq!(
            failed_class(&map(ErrorKind::Http)),
            Some(ProviderFailureClass::Unavailable)
        );
        assert_eq!(
            failed_class(&map(ErrorKind::Connect)),
            Some(ProviderFailureClass::Unavailable)
        );
        assert_eq!(
            failed_class(&map(ErrorKind::Timeout)),
            Some(ProviderFailureClass::Unavailable)
        );
        assert_eq!(
            failed_class(&map(ErrorKind::SendTimeout)),
            Some(ProviderFailureClass::Unavailable)
        );
        assert_eq!(
            failed_class(&map(ErrorKind::Other)),
            Some(ProviderFailureClass::Unavailable)
        );
        assert_eq!(
            failed_class(&map(ErrorKind::Sse)),
            Some(ProviderFailureClass::Malformed)
        );
        assert_eq!(
            failed_class(&map(ErrorKind::Decode)),
            Some(ProviderFailureClass::Malformed)
        );
        assert_eq!(
            failed_class(&map(ErrorKind::Protocol)),
            Some(ProviderFailureClass::Malformed)
        );
        assert_eq!(
            failed_class(&map(ErrorKind::SseDepthLimit)),
            Some(ProviderFailureClass::Malformed)
        );
        // Cancelled without a fired latch is an ordinary transport failure.
        assert_eq!(
            failed_class(&map(ErrorKind::Cancelled)),
            Some(ProviderFailureClass::Unavailable)
        );
    }

    /// A `Cancelled` transport kind under a fired abort latch names the latch's
    /// source; the runner's post-settlement read keeps precedence.
    #[test]
    fn cancelled_kind_names_the_fired_latch_source() {
        let abort = CancelLatch::new();
        let record_uuid = Uuid::from_u64_pair(7, 77);
        abort.fire(CancelSource::WallTime);
        assert!(matches!(
            map_failure(
                DispatchFailure::Transport {
                    kind: ErrorKind::Cancelled,
                    status: None
                },
                record_uuid,
                &abort
            ),
            ModelCallOutcome::Cancelled {
                source: CancelSource::WallTime
            }
        ));
    }
}
