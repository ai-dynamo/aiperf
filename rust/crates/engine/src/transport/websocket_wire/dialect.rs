// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Endpoint-owned application-event classification for WebSocket execution.

use bytes::Bytes;
use serde::Deserialize;
use serde_json::Value;

use aiperf_core::model::exchange::dispatch::ObservedUsage;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::endpoint::CurrentTurnBoundary;
use aiperf_core::model::exchange::endpoint::PreparedWsMessage;
use aiperf_core::model::exchange::endpoint::PreparedWsMessageRole;
use aiperf_core::model::exchange::endpoint::PreparedWsOpcode;
use aiperf_core::model::exchange::endpoint::PreparedWsOperation;
use aiperf_core::model::exchange::endpoint::WebSocketCorrelation;
use aiperf_core::model::exchange::endpoint::WebSocketDialect;
use aiperf_core::model::exchange::usage::UsageView;

use crate::transport::websocket_wire::RoundTripTimingState;

const OPERATION_METADATA_KEY: &str = "_aiperf_ws_operation";
const MAX_RESPONSE_METADATA_PAIRS: usize = 16;

/// Identities injected into one operation so its server events can be attributed.
#[derive(Clone, Debug)]
pub struct OperationCorrelation {
    operation_id: Option<String>,
    client_event_ids: Box<[String]>,
    mode: WebSocketCorrelation,
}

impl OperationCorrelation {
    /// The correlation mode used during injection.
    pub fn mode(&self) -> WebSocketCorrelation {
        self.mode
    }

    /// Whether the injected marker is strong enough to reuse an affinity socket.
    pub fn supports_reused_socket(&self) -> bool {
        match self.mode {
            WebSocketCorrelation::Marker => self.operation_id.is_some(),
            WebSocketCorrelation::None => true,
        }
    }
}

/// A prepared operation rewritten with its correlation identities.
#[derive(Clone, Debug)]
pub struct CorrelatedOperation {
    operation: PreparedWsOperation,
    correlation: OperationCorrelation,
}

impl CorrelatedOperation {
    /// The rewritten operation to dispatch.
    pub fn operation(&self) -> &PreparedWsOperation {
        &self.operation
    }

    /// The identities the response classifier attributes events against.
    pub fn correlation(&self) -> &OperationCorrelation {
        &self.correlation
    }
}

/// Inject dialect-appropriate correlation identities into every client event.
pub fn correlate_operation(
    request: &PreparedWsOperation,
    dialect: WebSocketDialect,
    operation_id: &str,
    correlation: WebSocketCorrelation,
) -> anyhow::Result<CorrelatedOperation> {
    anyhow::ensure!(
        !operation_id.is_empty(),
        "websocket operation correlation identity must not be empty"
    );
    let mut client_event_ids = Vec::with_capacity(request.messages().len());
    let mut has_operation_marker = false;
    let messages = request
        .messages()
        .iter()
        .enumerate()
        .map(|(index, message)| {
            anyhow::ensure!(
                message.opcode() == PreparedWsOpcode::Text,
                "websocket operation correlation requires text JSON messages"
            );
            let mut value: Value = serde_json::from_slice(message.payload())?;
            let object = value
                .as_object_mut()
                .ok_or_else(|| anyhow::anyhow!("websocket client event must be a JSON object"))?;
            let event_type = object
                .get("type")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow::anyhow!("websocket client event has no string type"))?
                .to_owned();
            match dialect {
                WebSocketDialect::Responses => {
                    anyhow::ensure!(
                        event_type == "response.create",
                        "Responses websocket operation contains unsupported client event {event_type:?}"
                    );
                    if correlation != WebSocketCorrelation::None {
                        has_operation_marker |=
                            insert_operation_metadata(object, operation_id)?;
                    }
                }
                WebSocketDialect::Realtime => {
                    let client_event_id = format!("{operation_id}:{index}");
                    anyhow::ensure!(
                        !object.contains_key("event_id"),
                        "Realtime event_id is reserved for operation correlation"
                    );
                    object.insert("event_id".to_owned(), Value::String(client_event_id.clone()));
                    client_event_ids.push(client_event_id);
                    if event_type == "response.create" {
                        let response = object
                            .entry("response")
                            .or_insert_with(|| Value::Object(Default::default()))
                            .as_object_mut()
                            .ok_or_else(|| {
                                anyhow::anyhow!(
                                    "Realtime response.create response must be an object"
                                )
                            })?;
                        has_operation_marker |=
                            insert_operation_metadata(response, operation_id)?;
                    }
                }
            }
            let payload = serde_json::to_vec(&value)?;
            Ok(PreparedWsMessage::new(
                message.opcode(),
                Bytes::from(payload),
                message.role(),
            ))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(CorrelatedOperation {
        operation: request.with_messages(messages),
        correlation: OperationCorrelation {
            operation_id: has_operation_marker.then(|| operation_id.to_owned()),
            client_event_ids: client_event_ids.into_boxed_slice(),
            mode: correlation,
        },
    })
}

fn insert_operation_metadata(
    object: &mut serde_json::Map<String, Value>,
    operation_id: &str,
) -> anyhow::Result<bool> {
    let metadata = object
        .entry("metadata")
        .or_insert_with(|| Value::Object(Default::default()))
        .as_object_mut()
        .ok_or_else(|| anyhow::anyhow!("websocket response metadata must be an object"))?;
    anyhow::ensure!(
        metadata.len() <= MAX_RESPONSE_METADATA_PAIRS,
        "websocket response metadata exceeds the public {MAX_RESPONSE_METADATA_PAIRS}-pair limit"
    );
    if metadata.len() == MAX_RESPONSE_METADATA_PAIRS
        || metadata.contains_key(OPERATION_METADATA_KEY)
    {
        return Ok(false);
    }
    metadata.insert(
        OPERATION_METADATA_KEY.to_owned(),
        Value::String(operation_id.to_owned()),
    );
    Ok(true)
}

/// How one decoded server event relates to the operation in flight.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum EventDisposition {
    /// The event belongs to this operation.
    Attributed {
        /// Whether it completes the operation.
        is_terminal: bool,
    },
    /// A correlated application error for this operation.
    AttributedError,
    /// The event belongs to some other operation on the same socket.
    Unattributed,
    /// An error that cannot be safely attributed on a reused socket.
    UnsafeUnattributedError,
}

/// One complete Responses application event.
#[derive(Clone, Debug, PartialEq)]
pub enum ResponsesEvent {
    /// The server-assigned identity for this logical response.
    Created {
        response_id: String,
        operation_id: Option<String>,
    },
    /// Non-empty user-visible content.
    Content {
        response_id: Option<String>,
        content: Bytes,
        /// Whether this content is tool-call payload (arguments/input) rather
        /// than message text. Tool payload tokens are counted separately.
        tool_payload: bool,
    },
    /// Non-visible reasoning delta.
    Reasoning { response_id: Option<String> },
    /// Binary audio carried inside a Realtime JSON event.
    Audio { response_id: String },
    /// Endpoint usage envelope.
    Usage {
        response_id: String,
        usage: ObservedUsage,
    },
    /// A continuation identity was rejected before visible output.
    RetriableContinuationRejection,
    /// Application error, optionally correlated to a client event.
    Error {
        client_event_id: Option<String>,
        code: Option<String>,
        message: String,
    },
    /// Logical operation completion.
    Terminal {
        response_id: String,
        usage: ObservedUsage,
        content: Bytes,
        status: ReplayTerminalStatus,
    },
    /// A control or irrelevant application envelope.
    Ignored,
}

fn response_id(event: &Value, context: &str) -> anyhow::Result<String> {
    event
        .get("response_id")
        .or_else(|| {
            event
                .get("response")
                .and_then(|response| response.get("id"))
        })
        .and_then(Value::as_str)
        .filter(|identity| !identity.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| anyhow::anyhow!("{context} has no response identity"))
}

fn operation_id(event: &Value) -> Option<String> {
    event
        .get("response")
        .and_then(|response| response.get("metadata"))
        .and_then(|metadata| metadata.get(OPERATION_METADATA_KEY))
        .and_then(Value::as_str)
        .filter(|identity| !identity.is_empty())
        .map(str::to_owned)
}

#[derive(Deserialize)]
struct ResponsesErrorEnvelope {
    #[serde(default)]
    code: Option<String>,
    message: String,
}

/// Gateway-style nested error: `{"error":{"message":...,"type":...,"code":...}}`.
#[derive(Deserialize)]
struct NestedResponsesError {
    error: NestedResponsesErrorInner,
}

#[derive(Deserialize)]
struct NestedResponsesErrorInner {
    #[serde(default)]
    code: Option<String>,
    message: String,
}

#[derive(Deserialize)]
struct RealtimeErrorEnvelope {
    error: RealtimeErrorDetails,
}

#[derive(Deserialize)]
struct RealtimeErrorDetails {
    #[serde(default)]
    code: Option<String>,
    #[serde(default)]
    event_id: Option<String>,
    message: String,
}

/// Classify one complete Responses text message.
pub fn classify_responses_event(payload: &[u8], is_text: bool) -> anyhow::Result<ResponsesEvent> {
    if !is_text {
        anyhow::bail!("Responses WebSocket requires text application messages");
    }
    let event: Value = serde_json::from_slice(payload)?;
    classify_responses_event_parsed(&event)
}

/// Classify one already-parsed Responses text message.
///
/// A caller that already holds the frame's `Value` reuses it here rather than
/// paying for a second parse of the same bytes.
pub fn classify_responses_event_parsed(event: &Value) -> anyhow::Result<ResponsesEvent> {
    let kind = event
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default();
    match kind {
        "response.created" => Ok(ResponsesEvent::Created {
            response_id: response_id(event, "response.created")?,
            operation_id: operation_id(event),
        }),
        "response.output_text.delta" => Ok(event
            .get("delta")
            .and_then(Value::as_str)
            .filter(|delta| !delta.is_empty())
            .map_or(ResponsesEvent::Ignored, |delta| ResponsesEvent::Content {
                response_id: None,
                content: Bytes::copy_from_slice(delta.as_bytes()),
                tool_payload: false,
            })),
        // Tool-call argument/input deltas are model-generated tokens observed
        // as output. Without this a tool-ending turn measures zero output.
        // The `.done` frame duplicates the deltas as a complete snapshot — ignore
        // it so visible_content_bytes matches the terminal snapshot exactly.
        "response.function_call_arguments.delta" | "response.custom_tool_call_input.delta" => {
            let text = event
                .get("delta")
                .or_else(|| event.get("text"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            Ok(
                text.map_or(ResponsesEvent::Ignored, |text| ResponsesEvent::Content {
                    response_id: None,
                    content: Bytes::copy_from_slice(text.as_bytes()),
                    tool_payload: true,
                }),
            )
        }
        "response.function_call_arguments.done" | "response.custom_tool_call_input.done" => {
            Ok(ResponsesEvent::Ignored)
        }
        "response.reasoning_text.delta"
        | "response.reasoning_text.done"
        | "response.reasoning_summary_text.delta"
        | "response.reasoning_summary_text.done" => {
            Ok(ResponsesEvent::Reasoning { response_id: None })
        }
        "response.completed" => Ok(ResponsesEvent::Terminal {
            response_id: response_id(event, "response.completed")?,
            usage: observed_usage(event.get("usage").or_else(|| {
                event
                    .get("response")
                    .and_then(|response| response.get("usage"))
            })),
            content: terminal_content(event),
            status: ReplayTerminalStatus::Completed,
        }),
        "response.failed" => Ok(ResponsesEvent::Terminal {
            response_id: response_id(event, "response.failed")?,
            usage: observed_usage(event.get("usage").or_else(|| {
                event
                    .get("response")
                    .and_then(|response| response.get("usage"))
            })),
            content: terminal_content(event),
            status: ReplayTerminalStatus::Failed,
        }),
        "error" => {
            // Try gateway-style nested envelope first:
            //   {"type":"error","status":400,"error":{"message":...,"type":...,"code":...}}
            // If the body doesn't have an "error" key, fall back to the flat
            // shape: {"type":"error","code":...,"message":...}
            // Deserializing from `&event` avoids deep-cloning the frame's DOM.
            let (code, message) = match NestedResponsesError::deserialize(event) {
                Ok(nested) => (nested.error.code, nested.error.message),
                Err(_) => {
                    let flat = ResponsesErrorEnvelope::deserialize(event)?;
                    (flat.code, flat.message)
                }
            };
            Ok(ResponsesEvent::Error {
                client_event_id: None,
                code: code.filter(|c| !c.is_empty()),
                message,
            })
        }
        "response.incomplete" => Ok(ResponsesEvent::Terminal {
            response_id: response_id(event, "response.incomplete")?,
            usage: observed_usage(event.get("usage").or_else(|| {
                event
                    .get("response")
                    .and_then(|response| response.get("usage"))
            })),
            content: terminal_content(event),
            status: ReplayTerminalStatus::Failed,
        }),
        "response.usage" => Ok(ResponsesEvent::Usage {
            response_id: response_id(event, "response.usage")?,
            usage: observed_usage(event.get("usage").or_else(|| {
                event
                    .get("response")
                    .and_then(|response| response.get("usage"))
            })),
        }),
        "response.continuation_rejected" => Ok(ResponsesEvent::RetriableContinuationRejection),
        _ => Ok(ResponsesEvent::Ignored),
    }
}

/// Classify one complete Realtime text JSON event into the shared operation
/// lifecycle vocabulary. Audio remains in the raw event stream for the
/// endpoint parser; it is not a text-token or round-trip sample.
pub fn classify_realtime_event(payload: &[u8], is_text: bool) -> anyhow::Result<ResponsesEvent> {
    if !is_text {
        anyhow::bail!("Realtime WebSocket requires text JSON application messages");
    }
    let event: Value = serde_json::from_slice(payload)?;
    classify_realtime_event_parsed(&event)
}

/// Classify one already-parsed Realtime text JSON event.
///
/// A caller that already holds the frame's `Value` reuses it here rather than
/// paying for a second parse of the same bytes.
pub fn classify_realtime_event_parsed(event: &Value) -> anyhow::Result<ResponsesEvent> {
    match event
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or_default()
    {
        "response.created" => Ok(ResponsesEvent::Created {
            response_id: response_id(event, "response.created")?,
            operation_id: operation_id(event),
        }),
        "response.output_text.delta" => {
            let response_id = response_id(event, "response.output_text.delta")?;
            Ok(event
                .get("delta")
                .and_then(Value::as_str)
                .filter(|delta| !delta.is_empty())
                .map_or(ResponsesEvent::Ignored, |delta| ResponsesEvent::Content {
                    response_id: Some(response_id),
                    content: Bytes::copy_from_slice(delta.as_bytes()),
                    tool_payload: false,
                }))
        }
        "response.output_audio.delta" => Ok(ResponsesEvent::Audio {
            response_id: response_id(event, "response.output_audio.delta")?,
        }),
        "response.done" => {
            let response = event
                .get("response")
                .ok_or_else(|| anyhow::anyhow!("Realtime response.done has no response object"))?;
            let status = match response.get("status").and_then(Value::as_str) {
                Some("completed") => ReplayTerminalStatus::Completed,
                Some("cancelled" | "canceled") => ReplayTerminalStatus::Canceled,
                Some("failed" | "incomplete") => ReplayTerminalStatus::Failed,
                Some(status) => {
                    anyhow::bail!("Realtime response.done has unknown response status {status:?}")
                }
                None => anyhow::bail!("Realtime response.done has no response status"),
            };
            Ok(ResponsesEvent::Terminal {
                response_id: response_id(event, "response.done")?,
                usage: observed_usage(event.get("usage").or_else(|| response.get("usage"))),
                content: terminal_content(event),
                status,
            })
        }
        "error" => {
            let error = RealtimeErrorEnvelope::deserialize(event)?;
            Ok(ResponsesEvent::Error {
                client_event_id: error.error.event_id.filter(|identity| !identity.is_empty()),
                code: error.error.code.filter(|code| !code.is_empty()),
                message: error.error.message,
            })
        }
        _ => Ok(ResponsesEvent::Ignored),
    }
}

/// Rebuild the materialized full-history request without a stale continuation.
pub fn full_history_retry(request: &PreparedWsOperation) -> Option<PreparedWsOperation> {
    let messages = request
        .messages()
        .iter()
        .map(|message| {
            if message.role() != PreparedWsMessageRole::MeasuredInput
                || message.opcode() != PreparedWsOpcode::Text
            {
                return Some(message.clone());
            }
            let mut value: Value = serde_json::from_slice(message.payload()).ok()?;
            value.as_object_mut()?.remove("previous_response_id");
            let payload = serde_json::to_vec(&value).ok()?;
            Some(PreparedWsMessage::text(
                Bytes::from(payload),
                PreparedWsMessageRole::MeasuredInput,
            ))
        })
        .collect::<Option<Vec<_>>>()?;
    Some(request.with_messages(messages))
}

/// Reduce a Responses request object to only its current turn's items.
///
/// `current_turn_boundary` records how many trailing items of `input` belong to
/// the current (last authored) turn, plus the endpoint-assembled details the
/// rewrite must undo. Without it the reduction falls back to the last
/// assistant-shaped element, which cannot tell an authored assistant item
/// inside the current row from a generated one in a prior row.
///
/// Returns `None` when the object has no `input` array, no boundary, or no new
/// input after it — the caller treats that as "this operation cannot carry a
/// continuation identity".
fn reduce_to_new_input(
    object: &mut serde_json::Map<String, Value>,
    current_turn_boundary: Option<&CurrentTurnBoundary>,
    system_prompt_in_stored_history: bool,
) -> Option<()> {
    let input = object.get_mut("input")?.as_array_mut()?;
    let start = match current_turn_boundary {
        // The boundary records a tail count, so it is unaffected by how many
        // items a captured reply splice expanded to.
        Some(boundary) => input.len().saturating_sub(boundary.tail),
        None => {
            input
                .iter()
                .rposition(|item| item.get("role").and_then(Value::as_str) == Some("assistant"))?
                + 1
        }
    };
    input.drain(..start);
    if let Some(boundary) = current_turn_boundary {
        aiperf_core::transport_http_wire::responses::apply_current_turn_boundary(
            input,
            boundary,
            system_prompt_in_stored_history,
        )
        .ok()?;
    }
    (!input.is_empty()).then_some(())
}

/// A reduced Responses continuation operation plus the system-prompt
/// bookkeeping its dispatch must commit.
#[derive(Debug)]
pub struct PreparedWsContinuation {
    /// The operation carrying only the new input and the predecessor id.
    pub operation: PreparedWsOperation,
    /// Whether the served history now holds the verbatim system prompt as an
    /// input item, so a later chained turn must not resend it.
    pub system_prompt_in_stored_history: bool,
}

/// Bind a prepared Responses operation to the preceding response on its
/// affinity-owned connection.
///
/// `system_prompt_in_stored_history` says whether the chain this operation
/// continues already holds the verbatim system prompt as an input item. The
/// reduction then applies the same carrier rule as the HTTP sink
/// (`aiperf_core::transport_http_wire::responses::apply_system_prompt_carrier`):
/// top-level `instructions` is dropped when the served history holds the
/// prompt, and otherwise merges into the newest turn's authored leading
/// `role: system` item when there is one.
pub fn with_previous_response_id(
    request: &PreparedWsOperation,
    response_id: &str,
    system_prompt_in_stored_history: bool,
) -> Option<PreparedWsContinuation> {
    let mut system_prompt_in_stored_history = system_prompt_in_stored_history;
    let current_turn_boundary = request.current_turn_boundary();
    let messages = request
        .messages()
        .iter()
        .map(|message| {
            if message.role() != PreparedWsMessageRole::MeasuredInput
                || message.opcode() != PreparedWsOpcode::Text
            {
                return Some(message.clone());
            }
            let mut value: Value = serde_json::from_slice(message.payload()).ok()?;
            let object = value.as_object_mut()?;
            // The caller resolved the chain: a live head wins over any authored
            // value, including null, and a headless turn
            // passes its own authored id, so `response_id` is always attached.
            if !current_turn_boundary.is_some_and(|boundary| boundary.verbatim_input) {
                reduce_to_new_input(
                    object,
                    current_turn_boundary,
                    system_prompt_in_stored_history,
                )?;
                system_prompt_in_stored_history =
                    aiperf_core::transport_http_wire::responses::apply_system_prompt_carrier(
                        object,
                        system_prompt_in_stored_history,
                        current_turn_boundary,
                    );
            }
            object.insert(
                "previous_response_id".to_owned(),
                Value::String(response_id.to_owned()),
            );
            Some(PreparedWsMessage::text(
                Bytes::from(serde_json::to_vec(&value).ok()?),
                PreparedWsMessageRole::MeasuredInput,
            ))
        })
        .collect::<Option<Vec<_>>>()?;
    Some(PreparedWsContinuation {
        operation: request.with_messages(messages),
        system_prompt_in_stored_history,
    })
}

/// Scalar lifecycle state for one turn-serialized operation.
#[derive(Debug, Default)]
pub struct TurnOperationState {
    timing: RoundTripTimingState,
    visible_content_bytes: usize,
    visible_content_digest: blake3::Hasher,
    has_observer_fact: bool,
    has_terminal: bool,
    response_id: Option<String>,
    operation_id: Option<String>,
    client_event_ids: Box<[String]>,
    is_reused_socket: bool,
    has_verified_correlation: bool,
    unattributed_response_id: Option<String>,
    mode: WebSocketCorrelation,
}

impl TurnOperationState {
    /// Start lifecycle state for one correlated operation.
    pub fn new(correlation: &OperationCorrelation, is_reused_socket: bool) -> Self {
        Self {
            operation_id: correlation.operation_id.clone(),
            client_event_ids: correlation.client_event_ids.clone(),
            is_reused_socket,
            mode: correlation.mode,
            ..Self::default()
        }
    }

    /// Classify one decoded event and fold it in when it is attributable.
    pub fn on_correlated_event(
        &mut self,
        event: &ResponsesEvent,
        timestamp_ns: i64,
    ) -> anyhow::Result<EventDisposition> {
        match event {
            ResponsesEvent::Created {
                response_id: _,
                operation_id,
            } if self.operation_id.is_some()
                && self.operation_id.as_deref() == operation_id.as_deref() =>
            {
                self.has_verified_correlation = true;
            }
            ResponsesEvent::Created { .. }
                if self.operation_id.is_none()
                    && (!self.is_reused_socket || self.mode == WebSocketCorrelation::None) =>
            {
                // Under Marker, a fresh socket latches on first Created (no-op here,
                // attribution completes in on_event below). Under None, the first
                // Created always latches, even on a reused socket.
                if self.mode == WebSocketCorrelation::None {
                    self.has_verified_correlation = true;
                }
            }
            ResponsesEvent::Created {
                response_id,
                operation_id: _,
            } => {
                anyhow::ensure!(
                    self.response_id.is_none(),
                    "websocket response identity changed after the correlated response was created"
                );
                match self.unattributed_response_id.as_deref() {
                    None => self.unattributed_response_id = Some(response_id.clone()),
                    Some(stale) if stale == response_id => {
                        anyhow::bail!(
                            "uncorrelated websocket response identity {response_id:?} was created twice"
                        )
                    }
                    Some(stale) => anyhow::bail!(
                        "uncorrelated websocket response identity changed from {stale:?} to {response_id:?}"
                    ),
                }
                return Ok(EventDisposition::Unattributed);
            }
            ResponsesEvent::Content {
                response_id: Some(response_id),
                ..
            }
            | ResponsesEvent::Reasoning {
                response_id: Some(response_id),
            }
            | ResponsesEvent::Audio { response_id }
            | ResponsesEvent::Usage { response_id, .. }
            | ResponsesEvent::Terminal { response_id, .. }
                if self.response_id.is_none()
                    && self.unattributed_response_id.as_deref() == Some(response_id) =>
            {
                if matches!(event, ResponsesEvent::Terminal { .. }) {
                    self.unattributed_response_id = None;
                }
                return Ok(EventDisposition::Unattributed);
            }
            ResponsesEvent::Content {
                response_id: None, ..
            }
            | ResponsesEvent::Reasoning { response_id: None }
                if self.response_id.is_none() && self.unattributed_response_id.is_some() =>
            {
                return Ok(EventDisposition::Unattributed);
            }
            ResponsesEvent::Error {
                client_event_id, ..
            } => {
                if let Some(client_event_id) = client_event_id {
                    return Ok(
                        if self
                            .client_event_ids
                            .iter()
                            .any(|expected| expected == client_event_id)
                        {
                            EventDisposition::AttributedError
                        } else {
                            EventDisposition::Unattributed
                        },
                    );
                }
                return Ok(if !self.is_reused_socket {
                    EventDisposition::AttributedError
                } else if self.mode == WebSocketCorrelation::None && self.has_verified_correlation {
                    // Under None with first-created-wins, once a Created has
                    // latched this error belongs to this operation.
                    EventDisposition::AttributedError
                } else {
                    EventDisposition::UnsafeUnattributedError
                });
            }
            ResponsesEvent::Ignored => return Ok(EventDisposition::Unattributed),
            ResponsesEvent::RetriableContinuationRejection
                if self.is_reused_socket && self.response_id.is_none() =>
            {
                return Ok(EventDisposition::UnsafeUnattributedError);
            }
            _ => {}
        }
        self.on_event(event, timestamp_ns)
            .map(|is_terminal| EventDisposition::Attributed { is_terminal })
    }

    /// Record the post-flush timestamp of one measured input.
    pub fn on_send(&mut self, timestamp_ns: i64) {
        self.timing.on_measured_input_flushed(timestamp_ns);
    }

    /// Fold one already-attributed event, returning whether the operation is terminal.
    pub(crate) fn on_event(
        &mut self,
        event: &ResponsesEvent,
        _timestamp_ns: i64,
    ) -> anyhow::Result<bool> {
        match event {
            ResponsesEvent::Created { response_id, .. } => match self.response_id.as_deref() {
                None => self.response_id = Some(response_id.clone()),
                Some(bound) if bound == response_id => {
                    anyhow::bail!("websocket response identity {response_id:?} was created twice")
                }
                Some(bound) => anyhow::bail!(
                    "websocket response identity changed from {bound:?} to {response_id:?}"
                ),
            },
            ResponsesEvent::Content { response_id, .. }
            | ResponsesEvent::Reasoning { response_id } => {
                let bound = self.response_id.as_deref().ok_or_else(|| {
                    anyhow::anyhow!("websocket response event arrived before response.created")
                })?;
                if response_id
                    .as_deref()
                    .is_some_and(|received| received != bound)
                {
                    let received = response_id
                        .as_deref()
                        .ok_or_else(|| anyhow::anyhow!("websocket response identity was lost"))?;
                    anyhow::bail!(
                        "websocket response identity mismatch: expected {bound:?}, received {received:?}"
                    );
                }
            }
            ResponsesEvent::Audio { response_id }
            | ResponsesEvent::Usage { response_id, .. }
            | ResponsesEvent::Terminal { response_id, .. } => {
                let bound = self.response_id.as_deref().ok_or_else(|| {
                    anyhow::anyhow!(
                        "websocket response event {response_id:?} arrived before response.created"
                    )
                })?;
                if bound != response_id {
                    anyhow::bail!(
                        "websocket response identity mismatch: expected {bound:?}, received {response_id:?}"
                    );
                }
            }
            ResponsesEvent::RetriableContinuationRejection
            | ResponsesEvent::Error { .. }
            | ResponsesEvent::Ignored => {}
        }
        if matches!(
            event,
            ResponsesEvent::Created { .. }
                | ResponsesEvent::Content { .. }
                | ResponsesEvent::Reasoning { .. }
                | ResponsesEvent::Audio { .. }
                | ResponsesEvent::Usage { .. }
                | ResponsesEvent::Terminal { .. }
                | ResponsesEvent::Error { .. }
        ) {
            self.has_observer_fact = true;
        }
        if matches!(event, ResponsesEvent::Terminal { .. }) {
            self.has_terminal = true;
        }
        Ok(self.has_terminal)
    }

    /// Return only content bytes not already emitted by earlier deltas.
    pub fn content_for_observation(
        &mut self,
        event: &ResponsesEvent,
        timestamp_ns: i64,
    ) -> anyhow::Result<Option<Bytes>> {
        let Some(content) = event.content().filter(|content| !content.is_empty()) else {
            return Ok(None);
        };
        let visible = match event {
            ResponsesEvent::Content { .. } => content.clone(),
            ResponsesEvent::Terminal { .. } => {
                if content.len() < self.visible_content_bytes {
                    anyhow::bail!(
                        "websocket terminal snapshot is shorter than its streamed prefix"
                    );
                }
                let terminal_prefix = blake3::hash(&content[..self.visible_content_bytes]);
                if terminal_prefix != self.visible_content_digest.finalize() {
                    anyhow::bail!("websocket terminal snapshot does not match its streamed prefix");
                }
                content.slice(self.visible_content_bytes..)
            }
            _ => return Ok(None),
        };
        if visible.is_empty() {
            return Ok(None);
        }
        self.visible_content_bytes = self
            .visible_content_bytes
            .checked_add(visible.len())
            .ok_or_else(|| anyhow::anyhow!("websocket visible content byte count overflowed"))?;
        self.visible_content_digest.update(&visible);
        self.timing.on_content_received(timestamp_ns);
        Ok(Some(visible))
    }

    /// Whether no observer fact has been emitted yet, so a replay stays exact.
    pub const fn can_retry(&self) -> bool {
        !self.has_observer_fact && !self.has_terminal
    }

    /// Whether the server echoed this operation's injected marker.
    pub const fn has_verified_correlation(&self) -> bool {
        self.has_verified_correlation
    }

    /// Finish the round-trip lag estimators, absent unless the operation completed.
    pub fn finish(
        &self,
        status: ReplayTerminalStatus,
    ) -> aiperf_core::model::exchange::dispatch::ObservedRoundTripMetrics {
        if self.has_terminal && status == ReplayTerminalStatus::Completed {
            self.timing.finish()
        } else {
            aiperf_core::model::exchange::dispatch::ObservedRoundTripMetrics::default()
        }
    }
}

impl ResponsesEvent {
    /// The rendered diagnostic when this event is an application error.
    pub fn error_message(&self) -> Option<String> {
        match self {
            Self::Error { code, message, .. } => Some(code.as_ref().map_or_else(
                || message.clone(),
                |code| format!("{message} (code: {code})"),
            )),
            _ => None,
        }
    }

    /// The user-visible content this event carries, if any.
    pub(crate) fn content(&self) -> Option<&Bytes> {
        match self {
            Self::Content { content, .. } | Self::Terminal { content, .. } => Some(content),
            _ => None,
        }
    }

    /// Whether this Content event carries tool-call payload (arguments/input).
    pub fn is_tool_payload(&self) -> bool {
        matches!(
            self,
            Self::Content {
                tool_payload: true,
                ..
            }
        )
    }
}

/// Count tool-call output items in a terminal response payload.
pub fn count_terminal_tool_calls(event: &Value) -> usize {
    let output = event
        .get("response")
        .and_then(|response| response.get("output"))
        .or_else(|| event.get("output"))
        .and_then(Value::as_array);
    output
        .into_iter()
        .flatten()
        .filter(|item| {
            matches!(
                item.get("type").and_then(Value::as_str),
                Some("function_call") | Some("custom_tool_call")
            )
        })
        .count()
}

/// Whether a terminal response payload carries any output items.
///
/// `terminal_content` renders only user-visible text; a completed response
/// whose output is a non-text payload (for example a compaction item's
/// `encrypted_content`) still produced output. Callers classifying the
/// record's content boundary use this to distinguish delivered-but-unrendered
/// output from a genuinely empty `output: []` response.
pub fn terminal_has_output_items(event: &Value) -> bool {
    event
        .get("response")
        .and_then(|response| response.get("output"))
        .or_else(|| event.get("output"))
        .and_then(Value::as_array)
        .is_some_and(|output| !output.is_empty())
}

fn terminal_content(event: &Value) -> Bytes {
    let mut content = Vec::new();
    let output = event
        .get("response")
        .and_then(|response| response.get("output"))
        .or_else(|| event.get("output"))
        .and_then(Value::as_array);
    for item in output.into_iter().flatten() {
        let item_type = item.get("type").and_then(Value::as_str);
        // Reasoning items are non-visible; skip them so the terminal snapshot
        // equals the streamed visible bytes.
        if item_type == Some("reasoning") {
            continue;
        }
        // Function calls carry arguments, custom tool calls carry input — both
        // are visible payload text produced by the model.
        if let Some(arguments) = item
            .get("arguments")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            content.extend_from_slice(arguments.as_bytes());
        }
        if let Some(input) = item
            .get("input")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            content.extend_from_slice(input.as_bytes());
        }
        for text in item
            .get("content")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            if let Some(text) = text.get("text").and_then(Value::as_str) {
                content.extend_from_slice(text.as_bytes());
            }
        }
    }
    Bytes::from(content)
}

fn observed_usage(value: Option<&Value>) -> ObservedUsage {
    let Some(usage) = value.and_then(UsageView::from_value) else {
        return ObservedUsage::default();
    };
    let as_usize = |value: Option<u64>| value.and_then(|count| usize::try_from(count).ok());
    ObservedUsage {
        prompt_tokens: as_usize(usage.prompt_tokens()),
        completion_tokens: as_usize(usage.completion_tokens()),
        total_tokens: as_usize(usage.total_tokens()),
        reasoning_tokens: as_usize(usage.reasoning_tokens()),
        first_content_chunk_tokens: None,
        first_content_chunk_usage_seen: false,
        prompt_cache_read_tokens: as_usize(usage.prompt_cache_read_tokens()),
        prompt_cache_write_tokens: as_usize(usage.prompt_cache_write_tokens()),
        prompt_cache_miss_tokens: as_usize(usage.prompt_cache_miss_tokens()),
        prompt_audio_tokens: as_usize(usage.prompt_audio_tokens()),
        completion_audio_tokens: as_usize(usage.completion_audio_tokens()),
        accepted_prediction_tokens: as_usize(usage.accepted_prediction_tokens()),
        rejected_prediction_tokens: as_usize(usage.rejected_prediction_tokens()),
        tool_use_prompt_tokens: as_usize(usage.tool_use_prompt_tokens()),
        prompt_audio_seconds: usage.prompt_audio_seconds(),
        // Never sourced from `usage`: the count is folded from the parsed
        // `output_token_ids` echo, which this path does not see.
        output_token_ids_count: None,
        server_error_input: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn responses_content_and_terminal_are_distinct() {
        assert_eq!(
            classify_responses_event(
                br#"{"type":"response.output_text.delta","response_id":"r1","delta":"hello"}"#,
                true,
            )
            .expect("content event is valid"),
            ResponsesEvent::Content {
                response_id: None,
                content: Bytes::from_static(b"hello"),
                tool_payload: false,
            }
        );
        assert!(matches!(
            classify_responses_event(
                br#"{"type":"response.completed","response":{"id":"r1"}}"#,
                true,
            ),
            Ok(ResponsesEvent::Terminal { .. })
        ));
    }

    #[test]
    fn response_created_is_not_ignored_before_correlated_output() {
        let created = classify_responses_event(
            br#"{"type":"response.created","response":{"id":"r1","status":"in_progress"}}"#,
            true,
        )
        .expect("created event is valid");

        assert_ne!(created, ResponsesEvent::Ignored);
    }

    #[test]
    fn responses_delta_without_wire_identity_uses_correlated_created_response() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","model":"model","input":"current"}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let correlated = correlate_operation(
            &request,
            WebSocketDialect::Responses,
            "current-operation",
            WebSocketCorrelation::Marker,
        )
        .expect("Responses request accepts operation correlation");
        let mut state = TurnOperationState::new(correlated.correlation(), true);
        let created = classify_responses_event(
            br#"{"type":"response.created","response":{"id":"current","metadata":{"_aiperf_ws_operation":"current-operation"}}}"#,
            true,
        )
        .expect("current response.created parses");
        state
            .on_correlated_event(&created, 1)
            .expect("current marker arms response identity");

        let delta = classify_responses_event(
            br#"{"type":"response.output_text.delta","item_id":"message-1","output_index":0,"content_index":0,"delta":"hello","sequence_number":2}"#,
            true,
        )
        .expect("official Responses output delta parses without a response identity");
        assert_eq!(
            state
                .on_correlated_event(&delta, 2)
                .expect("sequential delta uses the correlated response"),
            EventDisposition::Attributed { is_terminal: false },
        );
        assert_eq!(
            state
                .content_for_observation(&delta, 2)
                .expect("delta is observable"),
            Some(Bytes::from_static(b"hello")),
        );
    }

    #[test]
    fn response_identity_mismatch_is_rejected_before_attribution() {
        let mut state = TurnOperationState::default();
        state
            .on_event(
                &ResponsesEvent::Created {
                    response_id: "expected".to_owned(),
                    operation_id: None,
                },
                1,
            )
            .expect("created identity binds");
        let error = state
            .on_event(
                &ResponsesEvent::Content {
                    response_id: Some("stale".to_owned()),
                    content: Bytes::from_static(b"wrong"),
                    tool_payload: false,
                },
                2,
            )
            .expect_err("stale socket output must not be attributed");

        assert!(error.to_string().contains("identity mismatch"));
        assert!(
            state
                .content_for_observation(
                    &ResponsesEvent::Content {
                        response_id: Some("expected".to_owned()),
                        content: Bytes::from_static(b"right"),
                        tool_payload: false,
                    },
                    3,
                )
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn reused_socket_ignores_stale_response_before_correlated_response() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","model":"model","input":"current"}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let correlated = correlate_operation(
            &request,
            WebSocketDialect::Responses,
            "current-operation",
            WebSocketCorrelation::Marker,
        )
        .expect("Responses request accepts operation correlation");
        let mut state = TurnOperationState::new(correlated.correlation(), true);
        for payload in [
            br#"{"type":"response.created","response":{"id":"stale","metadata":{"_aiperf_ws_operation":"stale-operation"}}}"#.as_slice(),
            br#"{"type":"response.output_text.delta","response_id":"stale","delta":"wrong"}"#.as_slice(),
            br#"{"type":"response.completed","response":{"id":"stale"}}"#.as_slice(),
        ] {
            let event = classify_responses_event(payload, true).expect("stale event parses");
            assert_eq!(
                state
                    .on_correlated_event(&event, 1)
                    .expect("stale event is quarantined"),
                EventDisposition::Unattributed,
            );
        }

        let created = classify_responses_event(
            br#"{"type":"response.created","response":{"id":"current","metadata":{"_aiperf_ws_operation":"current-operation"}}}"#,
            true,
        )
        .expect("current response.created parses");
        assert_eq!(
            state
                .on_correlated_event(&created, 2)
                .expect("current marker arms response identity"),
            EventDisposition::Attributed { is_terminal: false },
        );
        let content = classify_responses_event(
            br#"{"type":"response.output_text.delta","response_id":"current","delta":"right"}"#,
            true,
        )
        .expect("current output parses");
        assert_eq!(
            state
                .on_correlated_event(&content, 3)
                .expect("current output is attributed"),
            EventDisposition::Attributed { is_terminal: false },
        );
        assert_eq!(
            state
                .content_for_observation(&content, 3)
                .expect("current content is observable"),
            Some(Bytes::from_static(b"right")),
        );
    }

    #[test]
    fn correlation_is_injected_without_discarding_authored_metadata() {
        let responses = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","model":"model","input":"hello","metadata":{"tenant":"alpha"}}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let correlated = correlate_operation(
            &responses,
            WebSocketDialect::Responses,
            "operation-1",
            WebSocketCorrelation::Marker,
        )
        .expect("Responses metadata accepts the reserved marker");
        let payload: Value = serde_json::from_slice(correlated.operation().messages()[0].payload())
            .expect("correlated Responses event remains JSON");
        assert_eq!(payload["metadata"]["tenant"], "alpha");
        assert_eq!(payload["metadata"]["_aiperf_ws_operation"], "operation-1");

        let realtime = PreparedWsOperation::new(
            [
                PreparedWsMessage::text(
                    Bytes::from_static(
                        br#"{"type":"conversation.item.create","item":{"type":"message"}}"#,
                    ),
                    PreparedWsMessageRole::MeasuredInput,
                ),
                PreparedWsMessage::text(
                    Bytes::from_static(
                        br#"{"type":"response.create","response":{"metadata":{"tenant":"alpha"}}}"#,
                    ),
                    PreparedWsMessageRole::Control,
                ),
            ],
            None,
        );
        let correlated = correlate_operation(
            &realtime,
            WebSocketDialect::Realtime,
            "operation-2",
            WebSocketCorrelation::Marker,
        )
        .expect("Realtime events accept operation correlation");
        let input: Value = serde_json::from_slice(correlated.operation().messages()[0].payload())
            .expect("correlated Realtime input remains JSON");
        let create: Value = serde_json::from_slice(correlated.operation().messages()[1].payload())
            .expect("correlated Realtime create remains JSON");
        assert_eq!(input["event_id"], "operation-2:0");
        assert_eq!(create["event_id"], "operation-2:1");
        assert_eq!(create["response"]["metadata"]["tenant"], "alpha");
        assert_eq!(
            create["response"]["metadata"]["_aiperf_ws_operation"],
            "operation-2"
        );
    }

    #[test]
    fn full_public_metadata_capacity_is_preserved_without_an_internal_pair() {
        let authored = (0..16)
            .map(|index| {
                (
                    format!("key-{index}"),
                    Value::String(format!("value-{index}")),
                )
            })
            .collect::<serde_json::Map<_, _>>();
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from(
                    serde_json::to_vec(&serde_json::json!({
                        "type": "response.create",
                        "model": "model",
                        "input": "hello",
                        "metadata": authored,
                    }))
                    .expect("request serializes"),
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );

        let correlated = correlate_operation(
            &request,
            WebSocketDialect::Responses,
            "operation-16",
            WebSocketCorrelation::Marker,
        )
        .expect("valid public metadata remains dispatchable");
        let payload: Value = serde_json::from_slice(correlated.operation().messages()[0].payload())
            .expect("correlated request remains JSON");
        let metadata = payload["metadata"]
            .as_object()
            .expect("metadata remains an object");
        assert_eq!(metadata.len(), 16);
        assert_eq!(metadata["key-0"], "value-0");
        assert_eq!(metadata["key-15"], "value-15");
        assert!(!metadata.contains_key(OPERATION_METADATA_KEY));
        assert!(!correlated.correlation().supports_reused_socket());
    }

    #[test]
    fn authored_metadata_is_never_repurposed_as_an_internal_marker() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","metadata":{"_aiperf_ws_operation":"authored-value"}}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );

        let correlated = correlate_operation(
            &request,
            WebSocketDialect::Responses,
            "internal-operation",
            WebSocketCorrelation::Marker,
        )
        .expect("valid authored metadata remains valid");
        let message: Value = serde_json::from_slice(correlated.operation().messages()[0].payload())
            .expect("correlated request remains JSON");

        assert_eq!(
            message["metadata"][OPERATION_METADATA_KEY],
            "authored-value"
        );
        assert!(!correlated.correlation().supports_reused_socket());
    }

    #[test]
    fn authored_marker_like_metadata_completes_a_fresh_response_lifecycle() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","metadata":{"_aiperf_ws_operation":"authored-value"}}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let correlated = correlate_operation(
            &request,
            WebSocketDialect::Responses,
            "internal-operation",
            WebSocketCorrelation::Marker,
        )
        .expect("valid authored metadata remains valid");
        let mut state = TurnOperationState::new(correlated.correlation(), false);

        for (timestamp_ns, payload, expected) in [
            (
                1,
                br#"{"type":"response.created","response":{"id":"current","metadata":{"_aiperf_ws_operation":"authored-value"}}}"#.as_slice(),
                EventDisposition::Attributed { is_terminal: false },
            ),
            (
                2,
                br#"{"type":"response.output_text.delta","item_id":"message-1","output_index":0,"content_index":0,"delta":"hello","sequence_number":2}"#.as_slice(),
                EventDisposition::Attributed { is_terminal: false },
            ),
            (
                3,
                br#"{"type":"response.completed","response":{"id":"current","status":"completed","metadata":{"_aiperf_ws_operation":"authored-value"}}}"#.as_slice(),
                EventDisposition::Attributed { is_terminal: true },
            ),
        ] {
            let event = classify_responses_event(payload, true)
                .expect("official Responses lifecycle event parses");
            assert_eq!(
                state
                    .on_correlated_event(&event, timestamp_ns)
                    .expect("fresh response lifecycle remains attributable"),
                expected,
            );
        }

        assert!(!state.has_verified_correlation());
    }

    #[test]
    fn uncorrelated_error_is_never_attributed_to_reused_operation() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(br#"{"type":"response.create","response":{}}"#),
                PreparedWsMessageRole::Control,
            )],
            None,
        );
        let correlated = correlate_operation(
            &request,
            WebSocketDialect::Realtime,
            "operation-3",
            WebSocketCorrelation::Marker,
        )
        .expect("Realtime request accepts correlation");
        let mut state = TurnOperationState::new(correlated.correlation(), true);
        let stale = classify_realtime_event(
            br#"{"type":"error","event_id":"server-event-old","error":{"message":"stale","event_id":"older-operation:0"}}"#,
            true,
        )
        .expect("Realtime error envelope parses");
        assert_eq!(
            state
                .on_correlated_event(&stale, 1)
                .expect("stale error is quarantined"),
            EventDisposition::Unattributed,
        );
        let created = classify_realtime_event(
            br#"{"type":"response.created","response":{"id":"current","metadata":{"_aiperf_ws_operation":"operation-3"}}}"#,
            true,
        )
        .expect("correlated response.created parses");
        assert_eq!(
            state
                .on_correlated_event(&created, 2)
                .expect("correlated response is armed"),
            EventDisposition::Attributed { is_terminal: false },
        );
        assert_eq!(
            state
                .on_correlated_event(&stale, 3)
                .expect("explicitly stale error remains quarantined after creation"),
            EventDisposition::Unattributed,
        );
        let current = classify_realtime_event(
            br#"{"type":"error","event_id":"server-event-current","error":{"message":"current","event_id":"operation-3:0"}}"#,
            true,
        )
        .expect("correlated Realtime error envelope parses");
        assert_eq!(
            state
                .on_correlated_event(&current, 4)
                .expect("current error is attributed"),
            EventDisposition::AttributedError,
        );
    }

    #[test]
    fn realtime_error_uses_nested_client_event_identity() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(br#"{"type":"response.create","response":{}}"#),
                PreparedWsMessageRole::Control,
            )],
            None,
        );
        let correlated = correlate_operation(
            &request,
            WebSocketDialect::Realtime,
            "operation-4",
            WebSocketCorrelation::Marker,
        )
        .expect("Realtime request accepts correlation");
        let mut state = TurnOperationState::new(correlated.correlation(), true);
        let error = classify_realtime_event(
            br#"{"type":"error","event_id":"server-event-1","error":{"type":"invalid_request_error","code":"invalid_value","message":"bad request","param":null,"event_id":"operation-4:0"}}"#,
            true,
        )
        .expect("official Realtime error envelope parses");

        assert_eq!(
            state
                .on_correlated_event(&error, 1)
                .expect("nested client identity correlates the error"),
            EventDisposition::AttributedError,
        );
    }

    #[test]
    fn markerless_error_after_created_is_unsafe_on_a_reused_socket() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","model":"model","input":"current"}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let correlated = correlate_operation(
            &request,
            WebSocketDialect::Responses,
            "current-operation",
            WebSocketCorrelation::Marker,
        )
        .expect("Responses request accepts operation correlation");
        let mut state = TurnOperationState::new(correlated.correlation(), true);
        let created = classify_responses_event(
            br#"{"type":"response.created","response":{"id":"current","metadata":{"_aiperf_ws_operation":"current-operation"}}}"#,
            true,
        )
        .expect("current response.created parses");
        state
            .on_correlated_event(&created, 1)
            .expect("current marker arms response identity");
        let stale = classify_responses_event(
            br#"{"type":"error","code":"old_failure","message":"delayed stale error","param":null,"sequence_number":3}"#,
            true,
        )
        .expect("official Responses error parses");

        assert_eq!(
            state
                .on_correlated_event(&stale, 2)
                .expect("ambiguous error is handled fail-safe"),
            EventDisposition::UnsafeUnattributedError,
        );
    }

    #[test]
    fn responses_error_uses_top_level_diagnostic() {
        let error = classify_responses_event(
            br#"{"type":"error","code":"rate_limit_exceeded","message":"rate limited","param":null,"sequence_number":7}"#,
            true,
        )
        .expect("official Responses error envelope parses");

        assert_eq!(
            error.error_message(),
            Some("rate limited (code: rate_limit_exceeded)".to_owned())
        );
    }

    #[test]
    fn retry_removes_stale_continuation_identity() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","input":"history","previous_response_id":"stale"}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let replay = full_history_retry(&request).expect("full history can be replayed");
        let event: Value = serde_json::from_slice(replay.messages()[0].payload())
            .expect("replayed event remains JSON");
        assert!(event.get("previous_response_id").is_none());
    }

    /// The sink correlates the prepared operation before it can attempt or
    /// retry it, so every operation that reaches a retry rebuilds; only an
    /// operation correlation already rejects has no full-history retry.
    #[test]
    fn retry_rebuilds_every_operation_correlation_accepts() {
        for payload in [
            &br#"{"type":"response.create"}"#[..],
            &br#"{"type":"response.create","input":"h","previous_response_id":"p"}"#[..],
        ] {
            let request = PreparedWsOperation::new(
                [PreparedWsMessage::text(
                    Bytes::copy_from_slice(payload),
                    PreparedWsMessageRole::MeasuredInput,
                )],
                None,
            );
            correlate_operation(
                &request,
                WebSocketDialect::Responses,
                "op:0",
                WebSocketCorrelation::None,
            )
            .expect("well-formed operation correlates");
            assert!(full_history_retry(&request).is_some());
        }
        let malformed = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(b"[]"),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        assert!(
            correlate_operation(
                &malformed,
                WebSocketDialect::Responses,
                "op:0",
                WebSocketCorrelation::None,
            )
            .is_err()
        );
        assert!(full_history_retry(&malformed).is_none());
    }

    #[test]
    fn continuation_injection_replaces_stale_identity() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","input":[{"role":"assistant","content":"old"},{"role":"user","content":"new"}],"previous_response_id":"stale"}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let continued = with_previous_response_id(&request, "response-2", false)
            .expect("Responses request can carry continuation identity");
        let event: Value = serde_json::from_slice(continued.operation.messages()[0].payload())
            .expect("continued event remains JSON");
        assert_eq!(event["previous_response_id"], "response-2");
        assert_eq!(
            event["input"],
            serde_json::json!([{"role":"user","content":"new"}])
        );
    }

    /// A live head wins over an authored null, so the
    /// event still chains and reduces to the newest turn.
    #[test]
    fn authored_null_does_not_break_a_live_websocket_head() {
        let payload = Bytes::from_static(br#"{"type":"response.create","instructions":"PREFIX","input":[{"role":"user","content":"old"},{"role":"assistant","content":"answer"},{"role":"user","content":"new"}],"previous_response_id":null}"#);
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                payload,
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let continued = with_previous_response_id(&request, "resp-live", true).unwrap();
        let event: Value =
            serde_json::from_slice(continued.operation.messages()[0].payload()).unwrap();
        assert_eq!(event["previous_response_id"], "resp-live");
        assert_eq!(
            event["input"],
            serde_json::json!([{"role":"user","content":"new"}])
        );
        assert!(event.get("instructions").is_none());
        assert!(continued.system_prompt_in_stored_history);
    }

    /// A headless authored chain restores the prompt removed with the
    /// historical item, since no served history is known to hold it.
    #[test]
    fn headless_authored_websocket_chain_restores_historical_prompt() {
        let mut boundary = CurrentTurnBoundary::new(1);
        boundary.historical_system_prompt = Some("PREFIX".into());
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(br#"{"type":"response.create","input":[{"role":"system","content":"PREFIX\n\nPOLICY"},{"role":"user","content":"old"},{"role":"assistant","content":"answer"},{"role":"user","content":"new"}],"previous_response_id":"resp-authored"}"#),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        ).with_current_turn_boundary(boundary);
        let continued = with_previous_response_id(&request, "resp-authored", false).unwrap();
        let event: Value =
            serde_json::from_slice(continued.operation.messages()[0].payload()).unwrap();
        assert_eq!(event["previous_response_id"], "resp-authored");
        assert_eq!(event["instructions"], "PREFIX");
        assert_eq!(
            event["input"],
            serde_json::json!([{"role":"user","content":"new"}])
        );
        assert!(!continued.system_prompt_in_stored_history);
    }

    #[test]
    fn continuation_keeps_the_whole_authored_current_turn() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","input":[{"role":"system","content":"s"},{"role":"user","content":"one"},{"role":"assistant","content":"authored"},{"role":"user","content":"two"}]}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        )
        .with_current_turn_boundary(CurrentTurnBoundary::new(4));
        let continued = with_previous_response_id(&request, "response-2", false)
            .expect("Responses request can carry continuation identity");
        let event: Value = serde_json::from_slice(continued.operation.messages()[0].payload())
            .expect("continued event remains JSON");
        assert_eq!(
            event["input"],
            serde_json::json!([
                {"role":"system","content":"s"},
                {"role":"user","content":"one"},
                {"role":"assistant","content":"authored"},
                {"role":"user","content":"two"},
            ])
        );
    }

    /// Authored replacement is preserved verbatim by the WebSocket owner in
    /// both scalar and multi-item forms, with only the continuation ID added.
    #[test]
    fn authored_verbatim_input_is_preserved_on_continuation() {
        for authored in [
            serde_json::json!("authored-scalar"),
            serde_json::json!([
                {"role":"user","content":"A"},
                {"role":"user","content":"B"}
            ]),
        ] {
            let payload = serde_json::to_vec(&serde_json::json!({
                "type": "response.create",
                "input": authored,
                "model": "mock-model",
                "stream": false,
            }))
            .unwrap();
            let request = PreparedWsOperation::new(
                [PreparedWsMessage::text(
                    Bytes::from(payload),
                    PreparedWsMessageRole::MeasuredInput,
                )],
                None,
            )
            .with_current_turn_boundary(CurrentTurnBoundary {
                verbatim_input: true,
                ..CurrentTurnBoundary::default()
            });
            let continued = with_previous_response_id(&request, "response-2", false)
                .expect("authored replacement remains a valid continuation");
            let event: Value = serde_json::from_slice(continued.operation.messages()[0].payload())
                .expect("continued event remains JSON");
            assert_eq!(event["input"], authored);
            assert_eq!(event["previous_response_id"], "response-2");
        }
    }

    /// The WebSocket owner shares the HTTP owner's merge undo, so a
    /// stored chain ships the authored leading item unmerged and drops the
    /// user-context item the endpoint placed after it.
    #[test]
    fn continuation_undoes_the_endpoint_merge_when_the_prompt_is_stored() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","input":[{"role":"system","content":"PREFIX\n\nS"},{"role":"user","content":"CTX"},{"role":"user","content":"one"},{"role":"assistant","content":"A"},{"role":"user","content":"two"}]}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        )
        .with_current_turn_boundary(CurrentTurnBoundary {
            tail: 5,
            unmerged_leading_item: Some(Bytes::from_static(
                br#"{"role":"system","content":"S"}"#,
            )),
            user_context_item: true,
            historical_system_prompt: None,
            verbatim_input: false,
        });
        let continued = with_previous_response_id(&request, "response-2", true)
            .expect("Responses request can carry continuation identity");
        let event: Value = serde_json::from_slice(continued.operation.messages()[0].payload())
            .expect("continued event remains JSON");
        assert_eq!(
            event["input"],
            serde_json::json!([
                {"role":"system","content":"S"},
                {"role":"user","content":"one"},
                {"role":"assistant","content":"A"},
                {"role":"user","content":"two"},
            ])
        );
    }

    #[test]
    fn completed_terminal_carries_content_before_completion() {
        let event = classify_responses_event(
            br#"{"type":"response.completed","response":{"id":"r1","output":[{"content":[{"type":"output_text","text":"hello"}]}]}}"#,
            true,
        )
        .expect("terminal event is valid");
        assert!(matches!(
            event,
            ResponsesEvent::Terminal {
                content,
                status: ReplayTerminalStatus::Completed,
                ..
            } if content == Bytes::from_static(b"hello")
        ));
    }

    #[test]
    fn streamed_text_is_not_repeated_by_terminal_snapshot() {
        let mut state = TurnOperationState::default();
        let delta = ResponsesEvent::Content {
            response_id: Some("r1".to_owned()),
            content: Bytes::from_static(b"hello "),
            tool_payload: false,
        };
        let terminal = ResponsesEvent::Terminal {
            response_id: "r1".to_owned(),
            usage: ObservedUsage::default(),
            content: Bytes::from_static(b"hello world"),
            status: ReplayTerminalStatus::Completed,
        };
        assert_eq!(
            state.content_for_observation(&delta, 10).unwrap(),
            Some(Bytes::from_static(b"hello "))
        );
        assert_eq!(
            state.content_for_observation(&terminal, 20).unwrap(),
            Some(Bytes::from_static(b"world"))
        );
    }

    #[test]
    fn terminal_snapshot_must_extend_the_exact_streamed_prefix() {
        let mut state = TurnOperationState::default();
        let delta = ResponsesEvent::Content {
            response_id: Some("r1".to_owned()),
            content: Bytes::from_static(b"hello"),
            tool_payload: false,
        };
        let terminal = ResponsesEvent::Terminal {
            response_id: "r1".to_owned(),
            usage: ObservedUsage::default(),
            content: Bytes::from_static(b"jello world"),
            status: ReplayTerminalStatus::Completed,
        };
        assert_eq!(
            state.content_for_observation(&delta, 10).unwrap(),
            Some(Bytes::from_static(b"hello"))
        );
        let error = state
            .content_for_observation(&terminal, 20)
            .expect_err("a divergent terminal snapshot is a protocol failure");
        assert!(error.to_string().contains("streamed prefix"));
    }

    #[test]
    fn continuation_sends_only_items_after_the_last_assistant_turn() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","input":[{"role":"user","content":"old"},{"role":"assistant","content":"answer"},{"role":"user","content":"new"}]}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let continued = with_previous_response_id(&request, "response-2", false)
            .expect("Responses request can carry continuation identity");
        let event: Value = serde_json::from_slice(continued.operation.messages()[0].payload())
            .expect("continued event remains JSON");
        assert_eq!(event["previous_response_id"], "response-2");
        assert_eq!(
            event["input"],
            serde_json::json!([{"role":"user","content":"new"}])
        );
    }

    /// An authored `extra_body.input` replaces the synthesized array verbatim
    /// (Python `payload.update(extra)`), so a continuation chains it unchanged
    /// rather than reducing it to the items after the last assistant turn.
    #[test]
    fn continuation_keeps_a_verbatim_authored_input() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","input":[{"role":"user","content":[{"type":"input_text","text":"A"}]},{"role":"user","content":[{"type":"input_text","text":"B"}]}]}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        )
        .with_current_turn_boundary(CurrentTurnBoundary {
            verbatim_input: true,
            ..CurrentTurnBoundary::default()
        });
        let continued = with_previous_response_id(&request, "resp_previous", false)
            .expect("an authored input array can chain onto the previous response");
        let event: Value = serde_json::from_slice(continued.operation.messages()[0].payload())
            .expect("continued event remains JSON");

        assert_eq!(event["type"], "response.create");
        assert_eq!(event["previous_response_id"], "resp_previous");
        assert_eq!(
            event["input"],
            serde_json::json!([
                {"role":"user","content":[{"type":"input_text","text":"A"}]},
                {"role":"user","content":[{"type":"input_text","text":"B"}]},
            ])
        );
    }

    #[test]
    fn continuation_never_pairs_an_identity_with_full_history() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","input":[{"role":"user","content":"history"}]}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        assert!(with_previous_response_id(&request, "response-2", false).is_none());
    }

    /// A chained turn must not resend a prompt the served history already
    /// holds as an input item: `instructions` is not carried across
    /// `previous_response_id`, but stored input items are.
    #[test]
    fn continuation_drops_instructions_the_stored_history_already_holds() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","instructions":"policy","input":[{"role":"user","content":"old"},{"role":"assistant","content":"answer"},{"role":"user","content":"new"}]}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let continued = with_previous_response_id(&request, "response-2", true)
            .expect("Responses request can carry continuation identity");
        let event: Value = serde_json::from_slice(continued.operation.messages()[0].payload())
            .expect("continued event remains JSON");
        assert!(event.get("instructions").is_none(), "{event}");
        assert_eq!(
            event["input"],
            serde_json::json!([{"role":"user","content":"new"}])
        );
        assert!(continued.system_prompt_in_stored_history);
    }

    /// When the prompt is not stored yet, it must travel again — merged into
    /// the new input's authored leading `system` item, exactly as the endpoint
    /// does for a non-chained request.
    #[test]
    fn continuation_merges_instructions_into_the_new_inputs_leading_system_item() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","instructions":"policy","input":[{"role":"user","content":"old"},{"role":"assistant","content":"answer"},{"role":"system","content":"authored"},{"role":"user","content":"new"}]}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let continued = with_previous_response_id(&request, "response-2", false)
            .expect("Responses request can carry continuation identity");
        let event: Value = serde_json::from_slice(continued.operation.messages()[0].payload())
            .expect("continued event remains JSON");
        assert!(event.get("instructions").is_none(), "{event}");
        assert_eq!(
            event["input"],
            serde_json::json!([
                {"role":"system","content":"policy\n\nauthored"},
                {"role":"user","content":"new"},
            ])
        );
        assert!(
            continued.system_prompt_in_stored_history,
            "the merged item is served history from now on"
        );
    }

    /// Without a stored prompt and without an authored leading `system` item
    /// the prompt must still ship as `instructions`.
    #[test]
    fn continuation_keeps_instructions_when_the_prompt_is_not_stored() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","instructions":"policy","input":[{"role":"user","content":"old"},{"role":"assistant","content":"answer"},{"role":"user","content":"new"}]}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let continued = with_previous_response_id(&request, "response-2", false)
            .expect("Responses request can carry continuation identity");
        let event: Value = serde_json::from_slice(continued.operation.messages()[0].payload())
            .expect("continued event remains JSON");
        assert_eq!(event["instructions"], "policy");
        assert!(!continued.system_prompt_in_stored_history);
    }

    /// The endpoint (or a compiled per-turn program) may have merged the
    /// prompt before the transport saw the body. That item is in the served
    /// history just the same, so the flag is recorded without `instructions`.
    #[test]
    fn continuation_records_an_already_merged_prompt() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","input":[{"role":"user","content":"old"},{"role":"assistant","content":"answer"},{"role":"system","content":"policy\n\nauthored"},{"role":"user","content":"new"}]}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let continued = with_previous_response_id(&request, "response-2", false)
            .expect("Responses request can carry continuation identity");
        assert!(continued.system_prompt_in_stored_history);
    }

    #[test]
    fn incomplete_terminal_is_failed_and_never_retryable() {
        let event = classify_responses_event(
            br#"{"type":"response.incomplete","response":{"id":"r1"}}"#,
            true,
        )
        .expect("incomplete event is valid");
        assert!(matches!(
            event,
            ResponsesEvent::Terminal {
                status: ReplayTerminalStatus::Failed,
                ..
            }
        ));
        let mut state = TurnOperationState::default();
        state
            .on_event(
                &ResponsesEvent::Created {
                    response_id: "r1".to_owned(),
                    operation_id: None,
                },
                9,
            )
            .unwrap();
        assert!(state.on_event(&event, 10).unwrap());
        assert!(!state.can_retry());
        assert_eq!(
            state.finish(ReplayTerminalStatus::Failed),
            Default::default()
        );
    }

    #[test]
    fn reasoning_or_usage_disables_automatic_replay() {
        for event in [
            ResponsesEvent::Reasoning {
                response_id: Some("r1".to_owned()),
            },
            ResponsesEvent::Usage {
                response_id: "r1".to_owned(),
                usage: ObservedUsage::default(),
            },
        ] {
            let mut state = TurnOperationState::default();
            state
                .on_event(
                    &ResponsesEvent::Created {
                        response_id: "r1".to_owned(),
                        operation_id: None,
                    },
                    9,
                )
                .unwrap();
            state.on_event(&event, 10).unwrap();
            assert!(!state.can_retry());
        }
    }

    #[test]
    fn realtime_text_and_terminal_events_are_distinct() {
        assert_eq!(
            classify_realtime_event(
                br#"{"type":"response.output_text.delta","response_id":"r1","delta":"hello"}"#,
                true,
            )
            .expect("Realtime text event is valid"),
            ResponsesEvent::Content {
                response_id: Some("r1".to_owned()),
                content: Bytes::from_static(b"hello"),
                tool_payload: false,
            }
        );
        assert!(matches!(
            classify_realtime_event(
                br#"{"type":"response.done","response":{"id":"r1","status":"completed"}}"#,
                true,
            ),
            Ok(ResponsesEvent::Terminal {
                status: ReplayTerminalStatus::Completed,
                ..
            })
        ));
    }

    #[test]
    fn realtime_audio_is_an_observer_fact_without_a_text_token() {
        assert_eq!(
            classify_realtime_event(
                br#"{"type":"response.output_audio.delta","response_id":"r1","delta":"AAE="}"#,
                true,
            )
            .expect("Realtime audio event is valid"),
            ResponsesEvent::Audio {
                response_id: "r1".to_owned(),
            }
        );
    }

    #[test]
    fn realtime_done_maps_non_completed_response_statuses_to_failure() {
        for status in ["failed", "incomplete", "cancelled"] {
            let payload = format!(
                r#"{{"type":"response.done","response":{{"id":"r1","status":"{status}"}}}}"#
            );
            let event = classify_realtime_event(payload.as_bytes(), true)
                .expect("Realtime terminal envelope is valid");
            let expected = if status == "cancelled" {
                ReplayTerminalStatus::Canceled
            } else {
                ReplayTerminalStatus::Failed
            };
            assert!(matches!(
                event,
                ResponsesEvent::Terminal { status, .. } if status == expected
            ));
        }
    }

    #[test]
    fn realtime_done_rejects_missing_or_unknown_response_status() {
        for payload in [
            br#"{"type":"response.done","response":{"id":"r1"}}"#.as_slice(),
            br#"{"type":"response.done","response":{"id":"r1","status":"mystery"}}"#.as_slice(),
        ] {
            assert!(classify_realtime_event(payload, true).is_err());
        }
    }

    // ---- none correlation mode ----------------------------------------------

    #[test]
    fn correlate_none_leaves_metadata_untouched() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(
                    br#"{"type":"response.create","model":"m","input":[],"metadata":{"key":"auth"}}"#,
                ),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let correlated = correlate_operation(
            &request,
            WebSocketDialect::Responses,
            "op-1",
            WebSocketCorrelation::None,
        )
        .expect("correlate under None succeeds");
        let event: Value =
            serde_json::from_slice(correlated.operation().messages()[0].payload()).unwrap();
        assert_eq!(event["metadata"]["key"], "auth");
        assert!(event["metadata"].get("_aiperf_ws_operation").is_none());
        assert_eq!(correlated.correlation().mode(), WebSocketCorrelation::None);
        assert!(correlated.correlation().operation_id.is_none());
        assert!(correlated.correlation().supports_reused_socket());
    }

    #[test]
    fn correlate_none_without_metadata_produces_no_metadata_key() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(br#"{"type":"response.create","model":"m","input":[]}"#),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let correlated = correlate_operation(
            &request,
            WebSocketDialect::Responses,
            "op-1",
            WebSocketCorrelation::None,
        )
        .expect("correlate under None succeeds");
        let event: Value =
            serde_json::from_slice(correlated.operation().messages()[0].payload()).unwrap();
        assert!(event.get("metadata").is_none());
    }

    #[test]
    fn correlate_marker_is_unchanged() {
        let request = PreparedWsOperation::new(
            [PreparedWsMessage::text(
                Bytes::from_static(br#"{"type":"response.create","model":"m","input":[]}"#),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        );
        let correlated = correlate_operation(
            &request,
            WebSocketDialect::Responses,
            "op-1",
            WebSocketCorrelation::Marker,
        )
        .expect("correlate under Marker succeeds");
        let event: Value =
            serde_json::from_slice(correlated.operation().messages()[0].payload()).unwrap();
        assert_eq!(event["metadata"]["_aiperf_ws_operation"], "op-1");
        assert!(correlated.correlation().supports_reused_socket());
        assert_eq!(
            correlated.correlation().mode(),
            WebSocketCorrelation::Marker
        );
    }

    #[test]
    fn none_correlation_created_on_reused_socket_latches() {
        let mut state = TurnOperationState::new(
            &OperationCorrelation {
                operation_id: None,
                client_event_ids: Box::new([]),
                mode: WebSocketCorrelation::None,
            },
            /* is_reused_socket */ true,
        );
        // Under Marker, a Created on a reused socket without the echoed marker
        // is Unattributed. Under None with is_reused_socket=true, it must latch.
        let disposition = state
            .on_correlated_event(
                &ResponsesEvent::Created {
                    response_id: "response-1".to_owned(),
                    operation_id: None,
                },
                0,
            )
            .unwrap();
        assert_eq!(
            disposition,
            EventDisposition::Attributed { is_terminal: false }
        );
        assert!(state.has_verified_correlation());
        let terminal = state
            .on_event(
                &ResponsesEvent::Terminal {
                    response_id: "response-1".to_owned(),
                    usage: ObservedUsage::default(),
                    content: Bytes::new(),
                    status: ReplayTerminalStatus::Completed,
                },
                0,
            )
            .unwrap();
        assert!(terminal);
    }

    #[test]
    fn marker_created_without_marker_on_reused_socket_is_still_unattributed() {
        let mut state = TurnOperationState::new(
            &OperationCorrelation {
                operation_id: Some("op-1".to_owned()),
                client_event_ids: Box::new([]),
                mode: WebSocketCorrelation::Marker,
            },
            /* is_reused_socket */ true,
        );
        // Under Marker, a Created on a reused socket that doesn't echo the
        // marker must remain Unattributed.
        let disposition = state
            .on_correlated_event(
                &ResponsesEvent::Created {
                    response_id: "response-1".to_owned(),
                    operation_id: None,
                },
                0,
            )
            .unwrap();
        assert_eq!(disposition, EventDisposition::Unattributed);
        assert!(!state.has_verified_correlation());
    }

    // ---- reasoning channel ------------------------------------------------

    #[test]
    fn reasoning_text_delta_classified_as_reasoning() {
        let event = classify_responses_event(
            br#"{"type":"response.reasoning_text.delta","sequence_number":5,"item_id":"rsn-1","output_index":0,"content_index":0,"delta":"step 1"}"#,
            true,
        )
        .expect("reasoning_text.delta parses");
        assert!(matches!(event, ResponsesEvent::Reasoning { .. }));
    }

    #[test]
    fn reasoning_text_done_classified_as_reasoning() {
        let event = classify_responses_event(
            br#"{"type":"response.reasoning_text.done","sequence_number":6,"item_id":"rsn-1","output_index":0,"content_index":0,"text":"step 1 step 2"}"#,
            true,
        )
        .expect("reasoning_text.done parses");
        assert!(matches!(event, ResponsesEvent::Reasoning { .. }));
    }

    #[test]
    fn reasoning_summary_text_delta_classified_as_reasoning() {
        let event = classify_responses_event(
            br#"{"type":"response.reasoning_summary_text.delta","sequence_number":7,"item_id":"rsn-1","output_index":0,"content_index":0,"delta":"summary"}"#,
            true,
        )
        .expect("reasoning_summary_text.delta parses");
        assert!(matches!(event, ResponsesEvent::Reasoning { .. }));
    }

    #[test]
    fn reasoning_summary_text_done_classified_as_reasoning() {
        let event = classify_responses_event(
            br#"{"type":"response.reasoning_summary_text.done","sequence_number":8,"item_id":"rsn-1","output_index":0,"content_index":0,"text":"summary text"}"#,
            true,
        )
        .expect("reasoning_summary_text.done parses");
        assert!(matches!(event, ResponsesEvent::Reasoning { .. }));
    }

    #[test]
    fn terminal_content_excludes_reasoning_item() {
        // reasoning item is output[].type == "reasoning", not output_text.
        let terminal = serde_json::json!({
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "output": [
                    {
                        "id": "rsn-1",
                        "type": "reasoning",
                        "status": "completed",
                        "content": [{"type": "reasoning_text", "text": "secret steps"}]
                    },
                    {
                        "id": "msg-1",
                        "type": "message",
                        "status": "completed",
                        "content": [{"type": "output_text", "text": "hello world"}]
                    }
                ]
            }
        });
        let content = terminal_content(&terminal);
        assert_eq!(content, Bytes::from_static(b"hello world"));
    }

    #[test]
    fn terminal_content_includes_only_message_and_function_call_text() {
        let terminal = serde_json::json!({
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "output": [
                    {
                        "id": "msg-1",
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Here's the result:"}]
                    },
                    {
                        "id": "fn-1",
                        "type": "function_call",
                        "call_id": "call-1",
                        "name": "search",
                        "arguments": "{\"query\":\"cats\"}"
                    },
                    {
                        "id": "tool-1",
                        "type": "custom_tool_call",
                        "call_id": "call-2",
                        "name": "browse",
                        "input": "{\"url\":\"example.com\"}"
                    }
                ]
            }
        });
        let content = terminal_content(&terminal);
        assert_eq!(
            std::str::from_utf8(&content).unwrap(),
            "Here's the result:{\"query\":\"cats\"}{\"url\":\"example.com\"}"
        );
    }

    // ---- nested error envelopes -------------------------------------------

    #[test]
    fn response_failed_extracts_nested_error_message() {
        let event = classify_responses_event(
            br#"{"type":"response.failed","sequence_number":3,"response":{"id":"r1","status":"error","error":{"message":"upstream timeout","type":"timeout","code":"UPSTREAM_TIMEOUT"}}}"#,
            true,
        )
        .expect("response.failed parses");
        match event {
            ResponsesEvent::Terminal { status, .. } => {
                assert_eq!(status, ReplayTerminalStatus::Failed);
            }
            other => panic!("expected Terminal, got {other:?}"),
        }
    }

    #[test]
    fn flat_error_without_sequence_number_is_error_event() {
        // Gateway style: nested {error: {...}} with no sequence_number.
        let event = classify_responses_event(
            br#"{"type":"error","status":400,"error":{"message":"Invalid conversation","type":"invalid_request","code":"INVALID_CONVERSATION"}}"#,
            true,
        )
        .expect("nested error parses");
        match event {
            ResponsesEvent::Error { message, code, .. } => {
                assert_eq!(message, "Invalid conversation");
                assert_eq!(code.as_deref(), Some("INVALID_CONVERSATION"));
            }
            other => panic!("expected Error, got {other:?}"),
        }
    }

    #[test]
    fn nested_error_with_sequence_number_is_error_event() {
        // Mid-stream executor error: same nested shape but with sequence_number.
        let event = classify_responses_event(
            br#"{"type":"error","sequence_number":12,"status":500,"error":{"message":"executor crashed","type":"internal","code":"EXECUTOR_CRASH"}}"#,
            true,
        )
        .expect("mid-stream error parses");
        match event {
            ResponsesEvent::Error { message, code, .. } => {
                assert_eq!(message, "executor crashed");
                assert_eq!(code.as_deref(), Some("EXECUTOR_CRASH"));
            }
            other => panic!("expected Error, got {other:?}"),
        }
    }

    #[test]
    fn flat_error_shape_is_classified() {
        // The flat error shape: {type:"error", code:..., message:...}
        let event = classify_responses_event(
            br#"{"type":"error","code":"RATE_LIMITED","message":"Too many requests"}"#,
            true,
        )
        .expect("flat error parses");
        match event {
            ResponsesEvent::Error { message, code, .. } => {
                assert_eq!(message, "Too many requests");
                assert_eq!(code.as_deref(), Some("RATE_LIMITED"));
            }
            other => panic!("expected Error, got {other:?}"),
        }
    }

    // ---- tool payload classification ----------------------------------------

    #[test]
    fn tool_payload_delta_classified_as_content() {
        // Deltas classify as Content with tool_payload=true; `.done` is Ignored
        // because it duplicates the streamed delta content, which would double
        // visible_content_bytes and break the terminal-snapshot prefix check.
        let delta_cases: &[(&str, &str, &str)] = &[
            (
                "response.function_call_arguments.delta",
                "delta",
                r#"{"query":"cats"}"#,
            ),
            (
                "response.custom_tool_call_input.delta",
                "delta",
                r#"{"url":"https://example.com"}"#,
            ),
        ];
        for (event_name, payload_field, payload_value) in delta_cases {
            let mut payload_json = serde_json::Map::new();
            payload_json.insert("type".to_owned(), (*event_name).into());
            payload_json.insert((*payload_field).to_owned(), (*payload_value).into());
            let payload_bytes = serde_json::to_vec(&payload_json).unwrap();
            let event = classify_responses_event(&payload_bytes, true)
                .unwrap_or_else(|e| panic!("{event_name} must parse: {e}"));
            match event {
                ResponsesEvent::Content {
                    content,
                    tool_payload,
                    ..
                } => {
                    assert!(tool_payload, "{event_name} must be tool_payload=true");
                    assert_eq!(
                        std::str::from_utf8(&content).unwrap(),
                        *payload_value,
                        "{event_name} content mismatch"
                    );
                }
                other => panic!("{event_name} classified as {other:?}, expected Content"),
            }
        }
        // `.done` frames are Ignored — they duplicate the delta content.
        let done_cases: &[(&str, &str, &str)] = &[
            (
                "response.function_call_arguments.done",
                "arguments",
                r#"{"query":"cats"}"#,
            ),
            (
                "response.custom_tool_call_input.done",
                "input",
                r#"{"url":"https://example.com"}"#,
            ),
        ];
        for (event_name, payload_field, payload_value) in done_cases {
            let mut payload_json = serde_json::Map::new();
            payload_json.insert("type".to_owned(), (*event_name).into());
            payload_json.insert((*payload_field).to_owned(), (*payload_value).into());
            let payload_bytes = serde_json::to_vec(&payload_json).unwrap();
            let event = classify_responses_event(&payload_bytes, true)
                .unwrap_or_else(|e| panic!("{event_name} must parse: {e}"));
            assert!(
                matches!(event, ResponsesEvent::Ignored),
                "{event_name} must be Ignored, got {event:?}"
            );
        }
    }

    #[test]
    fn tool_payload_event_is_tool_payload() {
        let event = classify_responses_event(
            br#"{"type":"response.function_call_arguments.delta","delta":"x"}"#,
            true,
        )
        .expect("tool payload event parses");
        assert!(event.is_tool_payload());
    }

    #[test]
    fn regular_content_event_is_not_tool_payload() {
        let event = classify_responses_event(
            br#"{"type":"response.output_text.delta","delta":"hello"}"#,
            true,
        )
        .expect("output_text parses");
        assert!(!event.is_tool_payload());
    }

    #[test]
    fn tool_payload_is_observable_content() {
        let mut state = TurnOperationState::default();
        let event = ResponsesEvent::Content {
            response_id: None,
            content: Bytes::from_static(b"{\"query\":\"cats\"}"),
            tool_payload: true,
        };
        assert!(event.is_tool_payload());
        let visible = state
            .content_for_observation(&event, 1)
            .expect("tool payload content is observable");
        assert_eq!(
            visible.as_deref(),
            Some(b"{\"query\":\"cats\"}".as_slice()),
            "tool payload bytes are observable"
        );
    }

    #[test]
    fn count_terminal_tool_calls_in_mixed_output() {
        let terminal = serde_json::json!({
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "output": [
                    {
                        "id": "msg-1",
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Let me help"}]
                    },
                    {
                        "id": "fn-1",
                        "type": "function_call",
                        "call_id": "call-1",
                        "name": "get_weather",
                        "arguments": "{\"city\":\"Tokyo\"}"
                    },
                    {
                        "id": "tool-1",
                        "type": "custom_tool_call",
                        "call_id": "call-2",
                        "name": "search_web",
                        "input": "{\"query\":\"rust\"}"
                    },
                    {
                        "id": "msg-2",
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Here you go:"}]
                    },
                    {
                        "id": "fn-2",
                        "type": "function_call",
                        "call_id": "call-3",
                        "name": "save",
                        "arguments": "{\"file\":\"result.txt\"}"
                    }
                ]
            }
        });
        assert_eq!(count_terminal_tool_calls(&terminal), 3);
    }

    #[test]
    fn count_terminal_tool_calls_zero_when_no_tools() {
        let terminal = serde_json::json!({
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "output": [
                    {
                        "id": "msg-1",
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Just text"}]
                    }
                ]
            }
        });
        assert_eq!(count_terminal_tool_calls(&terminal), 0);
    }

    #[test]
    fn terminal_has_output_items_detects_non_text_payloads() {
        // A compaction item carries no user-visible text but is still output.
        let compaction = serde_json::json!({
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "output": [
                    {"type": "compaction", "status": "completed", "encrypted_content": "blob"}
                ]
            }
        });
        assert!(terminal_has_output_items(&compaction));

        let text = serde_json::json!({
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "output": [
                    {
                        "id": "msg-1",
                        "type": "message",
                        "content": [{"type": "output_text", "text": "hi"}]
                    }
                ]
            }
        });
        assert!(terminal_has_output_items(&text));
    }

    #[test]
    fn terminal_has_output_items_false_for_empty_or_absent_output() {
        let empty = serde_json::json!({
            "type": "response.completed",
            "response": {"id": "resp-1", "output": []}
        });
        assert!(!terminal_has_output_items(&empty));

        let failed = serde_json::json!({
            "type": "response.failed",
            "response": {"id": "resp-1", "status": "error", "output": []}
        });
        assert!(!terminal_has_output_items(&failed));

        let absent = serde_json::json!({
            "type": "response.completed",
            "response": {"id": "resp-1"}
        });
        assert!(!terminal_has_output_items(&absent));

        // Top-level `output` is accepted, mirroring `terminal_content`.
        let top_level = serde_json::json!({
            "type": "response.completed",
            "output": [{"type": "message"}]
        });
        assert!(terminal_has_output_items(&top_level));
    }

    #[test]
    fn terminal_content_includes_tool_payloads_in_output_order() {
        // Tool payload text (arguments + input) must appear in the terminal
        // content concatenation in output order so the streamed prefix and the
        // terminal snapshot agree.
        let terminal = serde_json::json!({
            "type": "response.completed",
            "response": {
                "id": "resp-1",
                "output": [
                    {
                        "id": "msg-1",
                        "type": "message",
                        "content": [{"type": "output_text", "text": "First:"}]
                    },
                    {
                        "id": "fn-1",
                        "type": "function_call",
                        "call_id": "call-1",
                        "name": "search",
                        "arguments": "a"
                    },
                    {
                        "id": "msg-2",
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Mid:"}]
                    },
                    {
                        "id": "tool-1",
                        "type": "custom_tool_call",
                        "call_id": "call-2",
                        "name": "browse",
                        "input": "b"
                    },
                    {
                        "id": "msg-3",
                        "type": "message",
                        "content": [{"type": "output_text", "text": "Last"}]
                    }
                ]
            }
        });
        let content = terminal_content(&terminal);
        assert_eq!(std::str::from_utf8(&content).unwrap(), "First:aMid:bLast");
    }
}
