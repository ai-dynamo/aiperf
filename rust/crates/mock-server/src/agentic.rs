// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Deterministic agentic gateway WebSocket surface.
//!
//! Serves a stateful Responses WebSocket on `GET /v1/responses` with the same
//! frame-emission semantics as the `vllm-project/agentic-api` gateway.
//! Turn planning is a sibling of the existing `ConnectionScenario`, reusing
//! absolute-target pacing, capture infrastructure, and the reader/writer split
//! driver.

use std::sync::Arc;

use axum::extract::State;
use axum::extract::ws::WebSocketUpgrade;
use axum::response::Response;
use bytes::Bytes;
use serde_json::Value;

use crate::config::{MockServerConfig, WebSocketAgenticScenario, WebSocketMetadataEcho};
use crate::state::AppState;
use crate::websocket::ServerAction;

/// Upgrade handler for `GET /v1/responses` — the agentic gateway route.
pub(crate) async fn agentic_upgrade(
    State(state): State<Arc<AppState>>,
    websocket: WebSocketUpgrade,
) -> Response {
    let max_message_bytes = state.config.websocket_max_message_bytes;
    websocket
        .max_message_size(max_message_bytes)
        .max_frame_size(max_message_bytes)
        .on_upgrade(move |socket| crate::websocket::serve_agentic_connection(state, socket))
}

/// Connection-local state for the agentic route's turn planner.
pub(crate) struct AgenticScenario {
    /// Which deterministic behavior to emit.
    scenario: WebSocketAgenticScenario,
    /// Where metadata is echoed.
    metadata_echo: WebSocketMetadataEcho,
    /// Turn counter for this connection (the connection gets fresh sockets, so
    /// turns reset each time).
    connection_id: u64,
    next_turn: u64,
    next_response_id: u64,
    /// Whether a turn is currently in-flight (only one at a time on agentic).
    has_in_flight_turn: bool,
    /// The last completed response id, for continuation validation.
    last_completed_response_id: Option<String>,
    /// The last completed conversation, for cross-connection rehydration.
    last_completed_conversation: Option<crate::state::AgenticConversation>,
    // Pacing parameters (same as ConnectionsScenario).
    content_events: u32,
    first_content_delay_ns: i64,
    content_interval_ns: i64,
}

impl AgenticScenario {
    /// Construct state for one accepted agentic connection.
    pub(crate) fn new(connection_id: u64, config: &MockServerConfig) -> Self {
        let metadata_echo = config
            .websocket_metadata_echo
            .unwrap_or(WebSocketMetadataEcho::None);
        Self {
            scenario: config.websocket_agentic_scenario,
            metadata_echo,
            connection_id,
            next_turn: 0,
            next_response_id: 0,
            has_in_flight_turn: false,
            last_completed_response_id: None,
            last_completed_conversation: None,
            content_events: config.websocket_content_events,
            first_content_delay_ns: ms_to_ns(config.websocket_first_content_delay_ms),
            content_interval_ns: ms_to_ns(config.websocket_content_interval_ms),
        }
    }

    /// Apply one validated client event and return its deterministic effects.
    /// `operation_id` is the metadata marker extracted from the `response.create`
    /// frame; it drives metadata echo on `response.created` and optionally
    /// `response.in_progress` per the `metadata_echo` knob.
    pub(crate) fn on_event(
        &mut self,
        model: &str,
        continuation: Option<String>,
        operation_id: Option<&str>,
        input_complete_ns: i64,
    ) -> Result<Vec<ServerAction>, AgenticError> {
        if self.has_in_flight_turn {
            return Err(AgenticError(
                "serialized turn already has an in-flight operation",
            ));
        }

        // Validate continuation if provided.
        if let Some(ref continuation) = continuation
            && self.last_completed_response_id.as_deref() != Some(continuation.as_str())
        {
            return Err(AgenticError(
                "continuation does not match completed response",
            ));
        }

        match self.scenario {
            WebSocketAgenticScenario::Text => {
                self.plan_text(model, operation_id, input_complete_ns)
            }
            WebSocketAgenticScenario::ReasoningMessage => {
                self.plan_reasoning_message(model, operation_id, input_complete_ns)
            }
            WebSocketAgenticScenario::FunctionCall => {
                self.plan_function_call(model, operation_id, input_complete_ns)
            }
            WebSocketAgenticScenario::CustomToolCall => {
                self.plan_custom_tool_call(model, operation_id, input_complete_ns)
            }
            WebSocketAgenticScenario::Compaction => {
                self.plan_compaction(model, operation_id, input_complete_ns)
            }
            WebSocketAgenticScenario::UpstreamFailure => {
                self.plan_upstream_failure(model, operation_id, input_complete_ns)
            }
            WebSocketAgenticScenario::PostTerminalFrame => {
                self.plan_post_terminal(model, operation_id, input_complete_ns)
            }
        }
    }

    // ── shared helpers ──────────────────────────────────────────────────────

    fn advance_turn(&mut self) -> (u64, u64, String) {
        self.has_in_flight_turn = true;
        self.next_turn = self.next_turn.saturating_add(1);
        self.next_response_id = self.next_response_id.saturating_add(1);
        let turn = self.next_turn;
        let response_id_num = self.next_response_id;
        let response_id = format!("mock-agentic-{}-{}", self.connection_id, response_id_num);
        (turn, response_id_num, response_id)
    }

    /// Mark a turn as complete and stash its conversation for
    /// cross-connection rehydration.
    fn complete_turn(&mut self, response_id: String) {
        let conversation_id = format!("conv-{}-{}", self.connection_id, self.next_turn);
        self.last_completed_response_id = Some(response_id.clone());
        self.last_completed_conversation = Some(crate::state::AgenticConversation {
            response_id,
            conversation_id,
        });
        self.has_in_flight_turn = false;
    }

    /// Mark a failed turn: no completed conversation to rehydrate.
    fn complete_failed_turn(&mut self) {
        self.last_completed_response_id = None;
        self.has_in_flight_turn = false;
        self.last_completed_conversation = None;
    }

    /// Extract the last completed conversation so the driver can push it
    /// into the cross-connection store.
    pub(crate) fn take_last_completed_conversation(
        &mut self,
    ) -> Option<crate::state::AgenticConversation> {
        self.last_completed_conversation.take()
    }

    /// Check whether `response_id` matches the locally-tracked last
    /// completed response.
    pub(crate) fn knows_response(&self, response_id: &str) -> bool {
        self.last_completed_response_id.as_deref() == Some(response_id)
    }

    /// Import a conversation from the cross-connection store so this
    /// connection can continue a turn completed by a different connection.
    pub(crate) fn hydrate_from_store(&mut self, conv: crate::state::AgenticConversation) {
        self.last_completed_response_id = Some(conv.response_id.clone());
        self.last_completed_conversation = Some(conv);
    }

    fn text_action(&self, at_ns: i64, value: Value) -> ServerAction {
        ServerAction::SendText {
            at_ns,
            payload: Bytes::from(value.to_string()),
        }
    }

    fn text_action_at(&self, at_ns: i64, value: Value) -> ServerAction {
        self.text_action(at_ns, value)
    }

    fn first_content_ns(&self, input_complete_ns: i64) -> i64 {
        input_complete_ns.saturating_add(self.first_content_delay_ns)
    }

    fn content_at(&self, first: i64, index: u32) -> i64 {
        first.saturating_add(self.content_interval_ns.saturating_mul(i64::from(index)))
    }

    fn output_tokens(&self) -> usize {
        self.content_events.max(1) as usize
    }

    fn output_text(&self) -> String {
        "mock".repeat(self.output_tokens())
    }

    fn reasoning_text(&self) -> String {
        "reasoning".repeat(self.output_tokens())
    }

    /// Returns the metadata for `response.created` and optionally
    /// `response.in_progress`, depending on `metadata_echo`.
    fn metadata_for(&self, operation_id: Option<&str>, event: MetadataEvent) -> Value {
        let has_metadata = match (self.metadata_echo, event) {
            (WebSocketMetadataEcho::Both, _) => true,
            (WebSocketMetadataEcho::CreatedOnly, MetadataEvent::Created) => true,
            (WebSocketMetadataEcho::CreatedOnly, MetadataEvent::InProgress) => false,
            (WebSocketMetadataEcho::None, _) => false,
        };
        if has_metadata {
            operation_id.map_or_else(
                || Value::Object(Default::default()),
                |id| serde_json::json!({"_aiperf_ws_operation": id}),
            )
        } else {
            Value::Object(Default::default())
        }
    }

    // ── scenario planners ───────────────────────────────────────────────────

    /// Plain text turn: `response.created` → `response.in_progress` →
    /// `response.output_item.added` → `response.content_part.added` →
    /// `response.output_text.delta`* → `response.output_text.done` →
    /// `response.content_part.done` → `response.output_item.done` →
    /// `response.completed`.
    fn plan_text(
        &mut self,
        model: &str,
        operation_id: Option<&str>,
        input_complete_ns: i64,
    ) -> Result<Vec<ServerAction>, AgenticError> {
        let (_turn, _rid_num, response_id) = self.advance_turn();
        let item_id = format!("msg-{}-{}", self.connection_id, self.next_turn);
        let content_index = 0;
        let mut actions = Vec::with_capacity(7 + self.content_events as usize);
        let mut seq: u32 = 0;

        let first = self.first_content_ns(input_complete_ns);

        // response.created
        seq += 1;
        actions.push(self.text_action(
            first,
            serde_json::json!({
                "type": "response.created",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::Created),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [],
                    "usage": null,
                },
            }),
        ));

        // response.in_progress
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 0),
            serde_json::json!({
                "type": "response.in_progress",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::InProgress),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [],
                    "usage": null,
                },
            }),
        ));

        // response.output_item.added
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 1),
            serde_json::json!({
                "type": "response.output_item.added",
                "sequence_number": seq,
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            }),
        ));

        // response.content_part.added
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 2),
            serde_json::json!({
                "type": "response.content_part.added",
                "sequence_number": seq,
                "item_id": item_id,
                "output_index": 0,
                "content_index": content_index,
                "part": {
                    "type": "output_text",
                    "text": "",
                    "annotations": [],
                },
            }),
        ));

        // text deltas
        for delta in text_deltas(&self.output_text()) {
            seq += 1;
            actions.push(self.text_action_at(
                self.content_at(first, seq - 1), // delta seq starts after the header frames
                serde_json::json!({
                    "type": "response.output_text.delta",
                    "sequence_number": seq,
                    "item_id": item_id,
                    "output_index": 0,
                    "content_index": content_index,
                    "delta": delta,
                }),
            ));
        }

        // response.output_text.done
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.output_text.done",
                "sequence_number": seq,
                "item_id": item_id,
                "output_index": 0,
                "content_index": content_index,
                "text": self.output_text(),
            }),
        ));

        // response.content_part.done
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.content_part.done",
                "sequence_number": seq,
                "item_id": item_id,
                "output_index": 0,
                "content_index": content_index,
                "part": {
                    "type": "output_text",
                    "text": self.output_text(),
                    "annotations": [],
                },
            }),
        ));

        // response.output_item.done
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.output_item.done",
                "sequence_number": seq,
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{
                        "type": "output_text",
                        "text": self.output_text(),
                        "annotations": [],
                    }],
                },
            }),
        ));

        // response.completed
        let terminal_offset = seq;
        let output_tokens = self.output_tokens();
        actions.push(self.text_action_at(
            self.content_at(first, terminal_offset),
            serde_json::json!({
                "type": "response.completed",
                "sequence_number": seq + 1,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "completed",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::InProgress),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [{
                        "type": "message",
                        "role": "assistant",
                        "content": [{
                            "type": "output_text",
                            "text": self.output_text(),
                            "annotations": [],
                        }],
                    }],
                    "usage": {
                        "input_tokens": 1,
                        "output_tokens": output_tokens,
                        "total_tokens": output_tokens + 1,
                    },
                },
            }),
        ));
        actions.push(ServerAction::CompleteOperation {
            completion_tokens: output_tokens,
        });

        self.complete_turn(response_id);
        Ok(actions)
    }

    /// Reasoning + message: `response.reasoning_text.delta`* →
    /// `response.reasoning_text.done` → `response.reasoning_summary_text.delta`* →
    /// `response.reasoning_summary_text.done` → then the usual message sequence.
    fn plan_reasoning_message(
        &mut self,
        model: &str,
        operation_id: Option<&str>,
        input_complete_ns: i64,
    ) -> Result<Vec<ServerAction>, AgenticError> {
        let (_turn, _rid_num, response_id) = self.advance_turn();
        let msg_item_id = format!("msg-{}-{}", self.connection_id, self.next_turn);
        let reasoning_item_id = format!("rsn-{}-{}", self.connection_id, self.next_turn);
        let content_index = 0;
        let mut actions = Vec::with_capacity(7 + self.content_events as usize * 4);
        let mut seq: u32 = 0;

        let first = self.first_content_ns(input_complete_ns);
        let output_tokens = self.output_tokens();
        let reasoning = self.reasoning_text();
        let message = self.output_text();

        // response.created
        seq += 1;
        actions.push(self.text_action(
            first,
            serde_json::json!({
                "type": "response.created",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::Created),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [],
                    "usage": null,
                },
            }),
        ));

        // response.in_progress
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 0),
            serde_json::json!({
                "type": "response.in_progress",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::InProgress),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [],
                    "usage": null,
                },
            }),
        ));

        // reasoning output_item.added
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 1),
            serde_json::json!({
                "type": "response.output_item.added",
                "sequence_number": seq,
                "output_index": 0,
                "item": {
                    "id": reasoning_item_id,
                    "type": "reasoning",
                    "status": "in_progress",
                    "summary": [],
                },
            }),
        ));

        // reasoning content_part.added
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 2),
            serde_json::json!({
                "type": "response.content_part.added",
                "sequence_number": seq,
                "item_id": reasoning_item_id,
                "output_index": 0,
                "content_index": content_index,
                "part": {
                    "type": "reasoning_text",
                    "text": "",
                },
            }),
        ));

        // reasoning text deltas
        for delta in text_deltas(&reasoning) {
            seq += 1;
            actions.push(self.text_action_at(
                self.content_at(first, seq - 1),
                serde_json::json!({
                    "type": "response.reasoning_text.delta",
                    "sequence_number": seq,
                    "item_id": reasoning_item_id,
                    "output_index": 0,
                    "content_index": content_index,
                    "delta": delta,
                }),
            ));
        }

        // response.reasoning_text.done
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.reasoning_text.done",
                "sequence_number": seq,
                "item_id": reasoning_item_id,
                "output_index": 0,
                "content_index": content_index,
                "text": reasoning,
            }),
        ));

        // reasoning content_part.done
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.content_part.done",
                "sequence_number": seq,
                "item_id": reasoning_item_id,
                "output_index": 0,
                "content_index": content_index,
                "part": {
                    "type": "reasoning_text",
                    "text": reasoning,
                },
            }),
        ));

        // reasoning summary text deltas
        for delta in text_deltas(&reasoning) {
            seq += 1;
            actions.push(self.text_action_at(
                self.content_at(first, seq - 1),
                serde_json::json!({
                    "type": "response.reasoning_summary_text.delta",
                    "sequence_number": seq,
                    "item_id": reasoning_item_id,
                    "output_index": 0,
                    "content_index": 1,
                    "delta": delta,
                }),
            ));
        }

        // response.reasoning_summary_text.done
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.reasoning_summary_text.done",
                "sequence_number": seq,
                "item_id": reasoning_item_id,
                "output_index": 0,
                "content_index": 1,
                "text": reasoning,
            }),
        ));

        // reasoning summary content_part.done
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.content_part.done",
                "sequence_number": seq,
                "item_id": reasoning_item_id,
                "output_index": 0,
                "content_index": 1,
                "part": {
                    "type": "reasoning_summary_text",
                    "text": reasoning,
                },
            }),
        ));

        // reasoning output_item.done
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.output_item.done",
                "sequence_number": seq,
                "output_index": 0,
                "item": {
                    "id": reasoning_item_id,
                    "type": "reasoning",
                    "status": "completed",
                    "summary": [{
                        "type": "reasoning_summary_text",
                        "text": reasoning,
                    }],
                    "content": [{
                        "type": "reasoning_text",
                        "text": reasoning,
                    }],
                },
            }),
        ));

        // message output_item.added
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.output_item.added",
                "sequence_number": seq,
                "output_index": 1,
                "item": {
                    "id": msg_item_id,
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            }),
        ));

        // message content_part.added
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.content_part.added",
                "sequence_number": seq,
                "item_id": msg_item_id,
                "output_index": 1,
                "content_index": content_index,
                "part": {
                    "type": "output_text",
                    "text": "",
                    "annotations": [],
                },
            }),
        ));

        // message text deltas
        for delta in text_deltas(&message) {
            seq += 1;
            actions.push(self.text_action_at(
                self.content_at(first, seq - 1),
                serde_json::json!({
                    "type": "response.output_text.delta",
                    "sequence_number": seq,
                    "item_id": msg_item_id,
                    "output_index": 1,
                    "content_index": content_index,
                    "delta": delta,
                }),
            ));
        }

        // message response.output_text.done
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.output_text.done",
                "sequence_number": seq,
                "item_id": msg_item_id,
                "output_index": 1,
                "content_index": content_index,
                "text": message,
            }),
        ));

        // message response.content_part.done
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.content_part.done",
                "sequence_number": seq,
                "item_id": msg_item_id,
                "output_index": 1,
                "content_index": content_index,
                "part": {
                    "type": "output_text",
                    "text": message,
                    "annotations": [],
                },
            }),
        ));

        // message response.output_item.done
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.output_item.done",
                "sequence_number": seq,
                "output_index": 1,
                "item": {
                    "id": msg_item_id,
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{
                        "type": "output_text",
                        "text": message,
                        "annotations": [],
                    }],
                },
            }),
        ));

        // response.completed
        let terminal_offset = seq;
        actions.push(self.text_action_at(
            self.content_at(first, terminal_offset),
            serde_json::json!({
                "type": "response.completed",
                "sequence_number": seq + 1,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "completed",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::InProgress),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [
                        {
                            "type": "reasoning",
                            "status": "completed",
                            "summary": [{
                                "type": "reasoning_summary_text",
                                "text": reasoning,
                            }],
                            "content": [{
                                "type": "reasoning_text",
                                "text": reasoning,
                            }],
                        },
                        {
                            "type": "message",
                            "role": "assistant",
                            "content": [{
                                "type": "output_text",
                                "text": message,
                                "annotations": [],
                            }],
                        },
                    ],
                    "usage": {
                        "input_tokens": 1,
                        "output_tokens": output_tokens,
                        "total_tokens": output_tokens + 1,
                        "completion_tokens_details": {
                            "reasoning_tokens": output_tokens,
                        },
                    },
                },
            }),
        ));
        actions.push(ServerAction::CompleteOperation {
            completion_tokens: output_tokens,
        });

        self.complete_turn(response_id);
        Ok(actions)
    }

    /// Function call: `response.function_call_arguments.delta`* →
    /// `response.function_call_arguments.done` → `response.completed`.
    fn plan_function_call(
        &mut self,
        model: &str,
        operation_id: Option<&str>,
        input_complete_ns: i64,
    ) -> Result<Vec<ServerAction>, AgenticError> {
        let (_turn, _rid_num, response_id) = self.advance_turn();
        let item_id = format!("fc-{}-{}", self.connection_id, self.next_turn);
        let call_id = format!("call_{}_{}", self.connection_id, self.next_turn);
        let function_name = "get_weather";
        let arguments = r#"{"location":"NYC"}"#;
        let mut actions = Vec::with_capacity(7 + self.content_events as usize);
        let mut seq: u32 = 0;

        let first = self.first_content_ns(input_complete_ns);
        let output_tokens = self.output_tokens();

        // response.created
        seq += 1;
        actions.push(self.text_action(
            first,
            serde_json::json!({
                "type": "response.created",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::Created),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [],
                    "usage": null,
                },
            }),
        ));

        // response.in_progress
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 0),
            serde_json::json!({
                "type": "response.in_progress",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::InProgress),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [],
                    "usage": null,
                },
            }),
        ));

        // output_item.added (function_call)
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 1),
            serde_json::json!({
                "type": "response.output_item.added",
                "sequence_number": seq,
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "function_call",
                    "call_id": call_id,
                    "name": function_name,
                    "arguments": "",
                    "status": "in_progress",
                },
            }),
        ));

        // function call argument deltas (one char at a time, per spec: not coalesced)
        for (i, c) in arguments.char_indices() {
            let delta = &arguments[i..i + c.len_utf8()];
            seq += 1;
            actions.push(self.text_action_at(
                self.content_at(first, seq - 1),
                serde_json::json!({
                    "type": "response.function_call_arguments.delta",
                    "sequence_number": seq,
                    "item_id": item_id,
                    "output_index": 0,
                    "delta": delta,
                }),
            ));
        }

        // response.function_call_arguments.done
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.function_call_arguments.done",
                "sequence_number": seq,
                "item_id": item_id,
                "output_index": 0,
                "arguments": arguments,
                "name": function_name,
            }),
        ));

        // response.output_item.done
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.output_item.done",
                "sequence_number": seq,
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "function_call",
                    "call_id": call_id,
                    "name": function_name,
                    "arguments": arguments,
                    "status": "completed",
                },
            }),
        ));

        // response.completed
        let terminal_offset = seq;
        actions.push(self.text_action_at(
            self.content_at(first, terminal_offset),
            serde_json::json!({
                "type": "response.completed",
                "sequence_number": seq + 1,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "completed",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::InProgress),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [{
                        "type": "function_call",
                        "call_id": call_id,
                        "name": function_name,
                        "arguments": arguments,
                        "status": "completed",
                    }],
                    "usage": {
                        "input_tokens": 1,
                        "output_tokens": output_tokens,
                        "total_tokens": output_tokens + 1,
                    },
                },
            }),
        ));
        actions.push(ServerAction::CompleteOperation {
            completion_tokens: output_tokens,
        });

        self.complete_turn(response_id);
        Ok(actions)
    }

    /// Custom tool call: `response.custom_tool_call_input.delta`* (coalesced per
    /// spec: one delta frame for the full input) →
    /// `response.custom_tool_call_input.done` → `response.completed`.
    fn plan_custom_tool_call(
        &mut self,
        model: &str,
        operation_id: Option<&str>,
        input_complete_ns: i64,
    ) -> Result<Vec<ServerAction>, AgenticError> {
        let (_turn, _rid_num, response_id) = self.advance_turn();
        let item_id = format!("ctc-{}-{}", self.connection_id, self.next_turn);
        let call_id = format!("ctcall_{}_{}", self.connection_id, self.next_turn);
        let input_text = r#"{"code":"print(1)"}"#;
        let mut actions = Vec::with_capacity(7);
        let mut seq: u32 = 0;

        let first = self.first_content_ns(input_complete_ns);
        let output_tokens = self.output_tokens();

        // response.created
        seq += 1;
        actions.push(self.text_action(
            first,
            serde_json::json!({
                "type": "response.created",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::Created),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [],
                    "usage": null,
                },
            }),
        ));

        // response.in_progress
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 0),
            serde_json::json!({
                "type": "response.in_progress",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::InProgress),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [],
                    "usage": null,
                },
            }),
        ));

        // output_item.added (custom_tool_call)
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 1),
            serde_json::json!({
                "type": "response.output_item.added",
                "sequence_number": seq,
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "custom_tool_call",
                    "call_id": call_id,
                    "name": "execute_code",
                    "input": "",
                    "status": "in_progress",
                },
            }),
        ));

        // custom tool call input delta — coalesced (single frame per spec)
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.custom_tool_call_input.delta",
                "sequence_number": seq,
                "item_id": item_id,
                "output_index": 0,
                "delta": input_text,
            }),
        ));

        // response.custom_tool_call_input.done
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.custom_tool_call_input.done",
                "sequence_number": seq,
                "item_id": item_id,
                "output_index": 0,
                "input": input_text,
            }),
        ));

        // response.output_item.done
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.output_item.done",
                "sequence_number": seq,
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "custom_tool_call",
                    "call_id": call_id,
                    "name": "execute_code",
                    "input": input_text,
                    "status": "completed",
                },
            }),
        ));

        // response.completed
        let terminal_offset = seq;
        actions.push(self.text_action_at(
            self.content_at(first, terminal_offset),
            serde_json::json!({
                "type": "response.completed",
                "sequence_number": seq + 1,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "completed",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::InProgress),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [{
                        "type": "custom_tool_call",
                        "call_id": call_id,
                        "name": "execute_code",
                        "input": input_text,
                        "status": "completed",
                    }],
                    "usage": {
                        "input_tokens": 1,
                        "output_tokens": output_tokens,
                        "total_tokens": output_tokens + 1,
                    },
                },
            }),
        ));
        actions.push(ServerAction::CompleteOperation {
            completion_tokens: output_tokens,
        });

        self.complete_turn(response_id);
        Ok(actions)
    }

    /// Compaction: one `compaction` output item with `encrypted_content`,
    /// no text deltas. The gateway calls the upstream with `stream: false`.
    fn plan_compaction(
        &mut self,
        model: &str,
        operation_id: Option<&str>,
        input_complete_ns: i64,
    ) -> Result<Vec<ServerAction>, AgenticError> {
        let (_turn, _rid_num, response_id) = self.advance_turn();
        let item_id = format!("comp-{}-{}", self.connection_id, self.next_turn);
        let compacted_text = "compacted".repeat(self.output_tokens());
        let mut actions = Vec::with_capacity(5);
        let mut seq: u32 = 0;

        let first = self.first_content_ns(input_complete_ns);
        let output_tokens = self.output_tokens();

        // response.created
        seq += 1;
        actions.push(self.text_action(
            first,
            serde_json::json!({
                "type": "response.created",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::Created),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [],
                    "usage": null,
                },
            }),
        ));

        // response.in_progress
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 0),
            serde_json::json!({
                "type": "response.in_progress",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::InProgress),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [],
                    "usage": null,
                },
            }),
        ));

        // output_item.added (compaction)
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 1),
            serde_json::json!({
                "type": "response.output_item.added",
                "sequence_number": seq,
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "compaction",
                    "status": "in_progress",
                },
            }),
        ));

        // output_item.done with encrypted_content (no deltas)
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.output_item.done",
                "sequence_number": seq,
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "compaction",
                    "status": "completed",
                    "encrypted_content": compacted_text,
                },
            }),
        ));

        // response.completed
        let terminal_offset = seq;
        actions.push(self.text_action_at(
            self.content_at(first, terminal_offset),
            serde_json::json!({
                "type": "response.completed",
                "sequence_number": seq + 1,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "completed",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::InProgress),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [{
                        "type": "compaction",
                        "status": "completed",
                        "encrypted_content": compacted_text,
                    }],
                    "usage": {
                        "input_tokens": 1,
                        "output_tokens": output_tokens,
                        "total_tokens": output_tokens + 1,
                    },
                },
            }),
        ));
        actions.push(ServerAction::CompleteOperation {
            completion_tokens: output_tokens,
        });

        self.complete_turn(response_id);
        Ok(actions)
    }

    /// Upstream failure: `response.created` →
    /// `response.in_progress` → `response.failed`.
    fn plan_upstream_failure(
        &mut self,
        model: &str,
        operation_id: Option<&str>,
        input_complete_ns: i64,
    ) -> Result<Vec<ServerAction>, AgenticError> {
        let (_turn, _rid_num, response_id) = self.advance_turn();
        let mut actions = Vec::with_capacity(3);
        let mut seq: u32 = 0;

        let first = self.first_content_ns(input_complete_ns);

        // response.created
        seq += 1;
        actions.push(self.text_action(
            first,
            serde_json::json!({
                "type": "response.created",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::Created),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [],
                    "usage": null,
                },
            }),
        ));

        // response.in_progress
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 0),
            serde_json::json!({
                "type": "response.in_progress",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::InProgress),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [],
                    "usage": null,
                },
            }),
        ));

        // response.failed
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 1),
            serde_json::json!({
                "type": "response.failed",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "error",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::InProgress),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [],
                    "usage": null,
                },
            }),
        ));
        // `CompleteOperation` with 0 tokens marks the failed operation as terminal
        actions.push(ServerAction::CompleteOperation {
            completion_tokens: 0,
        });

        self.complete_failed_turn();
        Ok(actions)
    }

    /// Post-terminal frame: normal text turn, then one stray delta frame after
    /// `response.completed`.
    fn plan_post_terminal(
        &mut self,
        model: &str,
        operation_id: Option<&str>,
        input_complete_ns: i64,
    ) -> Result<Vec<ServerAction>, AgenticError> {
        let (_turn, _rid_num, response_id) = self.advance_turn();
        let item_id = format!("msg-{}-{}", self.connection_id, self.next_turn);
        let content_index = 0;
        let mut actions = Vec::with_capacity(10 + self.content_events as usize);
        let mut seq: u32 = 0;

        let first = self.first_content_ns(input_complete_ns);

        // Standard text turn frame sequence...
        seq += 1;
        actions.push(self.text_action(
            first,
            serde_json::json!({
                "type": "response.created",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::Created),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [],
                    "usage": null,
                },
            }),
        ));

        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 0),
            serde_json::json!({
                "type": "response.in_progress",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "in_progress",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::InProgress),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [],
                    "usage": null,
                },
            }),
        ));

        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 1),
            serde_json::json!({
                "type": "response.output_item.added",
                "sequence_number": seq,
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "message",
                    "role": "assistant",
                    "status": "in_progress",
                    "content": [],
                },
            }),
        ));

        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, 2),
            serde_json::json!({
                "type": "response.content_part.added",
                "sequence_number": seq,
                "item_id": item_id,
                "output_index": 0,
                "content_index": content_index,
                "part": {
                    "type": "output_text",
                    "text": "",
                    "annotations": [],
                },
            }),
        ));

        for delta in text_deltas(&self.output_text()) {
            seq += 1;
            actions.push(self.text_action_at(
                self.content_at(first, seq - 1),
                serde_json::json!({
                    "type": "response.output_text.delta",
                    "sequence_number": seq,
                    "item_id": item_id,
                    "output_index": 0,
                    "content_index": content_index,
                    "delta": delta,
                }),
            ));
        }

        let output_tokens = self.output_tokens();
        let output_text = self.output_text();

        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.output_text.done",
                "sequence_number": seq,
                "item_id": item_id,
                "output_index": 0,
                "content_index": content_index,
                "text": output_text,
            }),
        ));

        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.content_part.done",
                "sequence_number": seq,
                "item_id": item_id,
                "output_index": 0,
                "content_index": content_index,
                "part": {
                    "type": "output_text",
                    "text": output_text,
                    "annotations": [],
                },
            }),
        ));

        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.output_item.done",
                "sequence_number": seq,
                "output_index": 0,
                "item": {
                    "id": item_id,
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{
                        "type": "output_text",
                        "text": output_text,
                        "annotations": [],
                    }],
                },
            }),
        ));

        // response.completed (normal terminal)
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, seq - 1),
            serde_json::json!({
                "type": "response.completed",
                "sequence_number": seq,
                "response": {
                    "id": response_id,
                    "object": "response",
                    "status": "completed",
                    "model": model,
                    "metadata": self.metadata_for(operation_id, MetadataEvent::InProgress),
                    "conversation_id": format!("conv-{}-{}", self.connection_id, self.next_turn),
                    "output": [{
                        "type": "message",
                        "role": "assistant",
                        "content": [{
                            "type": "output_text",
                            "text": output_text,
                            "annotations": [],
                        }],
                    }],
                    "usage": {
                        "input_tokens": 1,
                        "output_tokens": output_tokens,
                        "total_tokens": output_tokens + 1,
                    },
                },
            }),
        ));
        actions.push(ServerAction::CompleteOperation {
            completion_tokens: output_tokens,
        });

        // Stray post-terminal delta frame (simulates gateway quiescence violation)
        seq += 1;
        actions.push(self.text_action_at(
            self.content_at(first, (seq - 1) + 2),
            serde_json::json!({
                "type": "response.output_text.delta",
                "sequence_number": seq,
                "item_id": item_id,
                "output_index": 0,
                "content_index": content_index,
                "delta": "stray",
            }),
        ));

        self.complete_turn(response_id);
        Ok(actions)
    }
}

fn ms_to_ns(milliseconds: f64) -> i64 {
    (milliseconds * 1_000_000.0).round() as i64
}

/// Split a text into one-character deltas for the mock's deterministic pacing.
fn text_deltas(text: &str) -> Vec<String> {
    text.chars().map(|c| c.to_string()).collect()
}

/// Which event is being annotated with metadata.
#[derive(Clone, Copy, Debug)]
enum MetadataEvent {
    Created,
    InProgress,
}

/// A protocol-level error from the agentic planner.
#[derive(Debug, Eq, PartialEq)]
pub(crate) struct AgenticError(&'static str);

impl std::fmt::Display for AgenticError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::WebSocketAgenticScenario;

    fn test_config() -> MockServerConfig {
        MockServerConfig {
            websocket_agentic_scenario: WebSocketAgenticScenario::Text,
            websocket_metadata_echo: Some(WebSocketMetadataEcho::Both),
            websocket_first_content_delay_ms: 20.0,
            websocket_content_interval_ms: 5.0,
            websocket_content_events: 4,
            ..Default::default()
        }
    }

    fn first_delay(config: &MockServerConfig) -> i64 {
        ms_to_ns(config.websocket_first_content_delay_ms)
    }

    fn scenario(config: &MockServerConfig) -> AgenticScenario {
        AgenticScenario::new(1, config)
    }

    fn scenario_with(
        mut config: MockServerConfig,
        variant: WebSocketAgenticScenario,
    ) -> AgenticScenario {
        config.websocket_agentic_scenario = variant;
        AgenticScenario::new(1, &config)
    }

    // ── Text scenario ──────────────────────────────────────────────────────

    #[test]
    fn text_scenario_single_turn_completes() {
        let config = test_config();
        let mut s = scenario(&config);
        let input_ns = 1_000_000_000;
        let actions = s.on_event("mock-model", None, None, input_ns).unwrap();

        // Must include CompleteOperation
        assert!(
            actions
                .iter()
                .any(|a| matches!(a, ServerAction::CompleteOperation { .. }))
        );

        // First frame is response.created at first_content_delay
        let first_ns = input_ns + first_delay(&config);
        let created = &actions[0];
        if let ServerAction::SendText { at_ns, payload } = created {
            assert_eq!(*at_ns, first_ns, "created at first delay offset");
            let v: serde_json::Value = serde_json::from_slice(payload).unwrap();
            assert_eq!(v["type"], "response.created");
            assert_eq!(v["sequence_number"], 1);
            assert_eq!(v["response"]["status"], "in_progress");
            assert_eq!(v["response"]["model"], "mock-model");
        } else {
            panic!("first action should be SendText");
        }
    }

    #[test]
    fn text_scenario_completed_has_usage() {
        let config = test_config();
        let mut s = scenario(&config);
        let actions = s.on_event("mock-model", None, None, 1_000_000_000).unwrap();

        // Check that response.completed is present and has usage
        let completed = actions
            .iter()
            .find_map(|a| {
                if let ServerAction::SendText { payload, .. } = a {
                    let v: serde_json::Value = serde_json::from_slice(payload).unwrap();
                    if v["type"] == "response.completed" {
                        Some(v)
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .expect("response.completed must be present");
        assert_eq!(completed["response"]["status"], "completed");
        assert_eq!(completed["response"]["usage"]["output_tokens"], 4);
    }

    #[test]
    fn text_scenario_two_sequential_turns_succeed() {
        let config = test_config();
        let mut s = scenario(&config);
        // First turn
        let _ = s.on_event("mock-model", None, None, 0).unwrap();
        // Second turn — succeeds because the planner emits all frames including
        // CompleteOperation within one on_event call
        let actions = s.on_event("mock-model", None, None, 0).unwrap();
        assert!(
            actions
                .iter()
                .any(|a| matches!(a, ServerAction::CompleteOperation { .. }))
        );
    }

    #[test]
    fn text_scenario_sequence_numbers_are_monotonic_from_one() {
        let config = test_config();
        let mut s = scenario(&config);
        let actions = s.on_event("m1", None, None, 0).unwrap();
        let seqs: Vec<u32> = actions
            .iter()
            .filter_map(|a| {
                if let ServerAction::SendText { payload, .. } = a {
                    let v: serde_json::Value = serde_json::from_slice(payload).unwrap();
                    v["sequence_number"].as_u64().map(|n| n as u32)
                } else {
                    None
                }
            })
            .collect();
        assert!(!seqs.is_empty(), "must have sequence numbers");
        // First seq must be 1
        assert_eq!(seqs[0], 1);
        // All seqs must be strictly increasing
        for window in seqs.windows(2) {
            assert!(window[0] < window[1], "seq {} < {}", window[0], window[1]);
        }
    }

    #[test]
    fn text_scenario_rejects_wrong_continuation() {
        let config = test_config();
        let mut s = scenario(&config);
        s.on_event("m1", None, None, 0).unwrap();
        let err = s
            .on_event("m1", Some("wrong-id".into()), None, 0)
            .unwrap_err();
        assert!(err.to_string().contains("continuation"));
    }

    #[test]
    fn text_scenario_accepts_matching_continuation() {
        let config = test_config();
        let mut s = scenario(&config);
        let actions = s.on_event("m1", None, None, 0).unwrap();
        // Find the response id from response.created
        let created = actions
            .iter()
            .find_map(|a| {
                if let ServerAction::SendText { payload, .. } = a {
                    let v: serde_json::Value = serde_json::from_slice(payload).unwrap();
                    if v["type"] == "response.created" {
                        return v["response"]["id"].as_str().map(str::to_owned);
                    }
                }
                None
            })
            .expect("must have created");
        // Second turn with correct continuation must succeed
        let actions2 = s.on_event("m2", Some(created), None, 0).unwrap();
        assert!(
            actions2
                .iter()
                .any(|a| matches!(a, ServerAction::CompleteOperation { .. }))
        );
    }

    // ── ReasoningMessage scenario ──────────────────────────────────────────

    #[test]
    fn reasoning_message_scenario_has_reasoning_frames() {
        let config = test_config();
        let mut s = scenario_with(config, WebSocketAgenticScenario::ReasoningMessage);
        let actions = s.on_event("m1", None, None, 0).unwrap();
        let types: Vec<String> = actions
            .iter()
            .filter_map(|a| {
                if let ServerAction::SendText { payload, .. } = a {
                    let v: serde_json::Value = serde_json::from_slice(payload).unwrap();
                    v["type"].as_str().map(str::to_owned)
                } else {
                    None
                }
            })
            .collect();
        assert!(types.iter().any(|t| t == "response.reasoning_text.delta"));
        assert!(types.iter().any(|t| t == "response.reasoning_text.done"));
        assert!(
            types
                .iter()
                .any(|t| t == "response.reasoning_summary_text.delta")
        );
        assert!(
            types
                .iter()
                .any(|t| t == "response.reasoning_summary_text.done")
        );
    }

    #[test]
    fn reasoning_message_scenario_output_items_are_reasoning_then_message() {
        let config = test_config();
        let mut s = scenario_with(config, WebSocketAgenticScenario::ReasoningMessage);
        let actions = s.on_event("m1", None, None, 0).unwrap();
        let output_item_types: Vec<String> = actions
            .iter()
            .filter_map(|a| {
                if let ServerAction::SendText { payload, .. } = a {
                    let v: serde_json::Value = serde_json::from_slice(payload).unwrap();
                    if v["type"] == "response.output_item.added" {
                        v["item"]["type"].as_str().map(str::to_owned)
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .collect();
        assert_eq!(output_item_types[0], "reasoning");
        assert_eq!(output_item_types[1], "message");
    }

    // ── FunctionCall scenario ──────────────────────────────────────────────

    #[test]
    fn function_call_scenario_emits_argument_deltas() {
        let config = test_config();
        let mut s = scenario_with(config, WebSocketAgenticScenario::FunctionCall);
        let actions = s.on_event("m1", None, None, 0).unwrap();
        let delta_frames: Vec<String> = actions
            .iter()
            .filter_map(|a| {
                if let ServerAction::SendText { payload, .. } = a {
                    let v: serde_json::Value = serde_json::from_slice(payload).unwrap();
                    if v["type"] == "response.function_call_arguments.delta" {
                        v["delta"].as_str().map(str::to_owned)
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .collect();
        // Must have more than 1 delta (function arg deltas are NOT coalesced)
        assert!(
            delta_frames.len() > 1,
            "function call deltas should not be coalesced"
        );
        // Reassembled deltas should equal the full arguments
        let joined: String = delta_frames.concat();
        assert!(joined.contains("\"location\":\"NYC\""));
    }

    #[test]
    fn function_call_scenario_has_call_id() {
        let config = test_config();
        let mut s = scenario_with(config, WebSocketAgenticScenario::FunctionCall);
        let actions = s.on_event("m1", None, None, 0).unwrap();
        let completed = actions
            .iter()
            .find_map(|a| {
                if let ServerAction::SendText { payload, .. } = a {
                    let v: serde_json::Value = serde_json::from_slice(payload).unwrap();
                    if v["type"] == "response.completed" {
                        Some(v)
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .expect("must have completed");
        let output = &completed["response"]["output"][0];
        assert_eq!(output["type"], "function_call");
        assert!(output["call_id"].as_str().unwrap().starts_with("call_"));
        assert_eq!(output["name"], "get_weather");
    }

    // ── CustomToolCall scenario ────────────────────────────────────────────

    #[test]
    fn custom_tool_call_scenario_has_coalesced_delta() {
        let config = test_config();
        let mut s = scenario_with(config, WebSocketAgenticScenario::CustomToolCall);
        let actions = s.on_event("m1", None, None, 0).unwrap();
        let deltas: Vec<String> = actions
            .iter()
            .filter_map(|a| {
                if let ServerAction::SendText { payload, .. } = a {
                    let v: serde_json::Value = serde_json::from_slice(payload).unwrap();
                    if v["type"] == "response.custom_tool_call_input.delta" {
                        v["delta"].as_str().map(str::to_owned)
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .collect();
        // Spec: custom-tool deltas are coalesced into a single frame
        assert_eq!(
            deltas.len(),
            1,
            "custom tool call deltas should be coalesced (single frame)"
        );
        assert!(deltas[0].contains("\"code\":\"print(1)\""));
    }

    // ── Compaction scenario ────────────────────────────────────────────────

    #[test]
    fn compaction_scenario_has_no_text_deltas() {
        let config = test_config();
        let mut s = scenario_with(config, WebSocketAgenticScenario::Compaction);
        let actions = s.on_event("m1", None, None, 0).unwrap();
        let has_text_deltas = actions.iter().any(|a| {
            if let ServerAction::SendText { payload, .. } = a {
                payload
                    .windows(b"output_text.delta".len())
                    .any(|w| w == b"output_text.delta")
            } else {
                false
            }
        });
        assert!(!has_text_deltas, "compaction should have no text deltas");
    }

    #[test]
    fn compaction_scenario_has_encrypted_content() {
        let config = test_config();
        let mut s = scenario_with(config, WebSocketAgenticScenario::Compaction);
        let actions = s.on_event("m1", None, None, 0).unwrap();
        let completed = actions
            .iter()
            .find_map(|a| {
                if let ServerAction::SendText { payload, .. } = a {
                    let v: serde_json::Value = serde_json::from_slice(payload).unwrap();
                    if v["type"] == "response.completed" {
                        Some(v)
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .expect("must have completed");
        let output = &completed["response"]["output"][0];
        assert_eq!(output["type"], "compaction");
        assert!(output.get("encrypted_content").is_some());
    }

    // ── UpstreamFailure scenario ───────────────────────────────────────────

    #[test]
    fn upstream_failure_scenario_emits_failed_frame() {
        let config = test_config();
        let mut s = scenario_with(config, WebSocketAgenticScenario::UpstreamFailure);
        let actions = s.on_event("m1", None, None, 0).unwrap();
        let types: Vec<String> = actions
            .iter()
            .filter_map(|a| {
                if let ServerAction::SendText { payload, .. } = a {
                    let v: serde_json::Value = serde_json::from_slice(payload).unwrap();
                    v["type"].as_str().map(str::to_owned)
                } else {
                    None
                }
            })
            .collect();
        assert!(types.iter().any(|t| t == "response.failed"));
        assert!(!types.iter().any(|t| t == "response.completed"));
    }

    #[test]
    fn upstream_failure_scenario_has_error_status() {
        let config = test_config();
        let mut s = scenario_with(config, WebSocketAgenticScenario::UpstreamFailure);
        let actions = s.on_event("m1", None, None, 0).unwrap();
        let failed = actions
            .iter()
            .find_map(|a| {
                if let ServerAction::SendText { payload, .. } = a {
                    let v: serde_json::Value = serde_json::from_slice(payload).unwrap();
                    if v["type"] == "response.failed" {
                        Some(v)
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .expect("must have failed");
        assert_eq!(failed["response"]["status"], "error");
    }

    // ── PostTerminalFrame scenario ─────────────────────────────────────────

    #[test]
    fn post_terminal_scenario_has_frame_after_completed() {
        let config = test_config();
        let mut s = scenario_with(config, WebSocketAgenticScenario::PostTerminalFrame);
        let actions = s.on_event("m1", None, None, 0).unwrap();

        // Find indices of completed and CompleteOperation
        let _completed_idx = actions
            .iter()
            .position(|a| {
                if let ServerAction::SendText { payload, .. } = a {
                    payload
                        .as_ref()
                        .windows(b"response.completed".len())
                        .any(|w| w == b"response.completed")
                } else {
                    false
                }
            })
            .expect("must have completed");

        let co_idx = actions
            .iter()
            .position(|a| matches!(a, ServerAction::CompleteOperation { .. }))
            .expect("must have CompleteOperation");

        // There must be another SendText action after CompleteOperation
        let has_post_terminal = actions[co_idx + 1..]
            .iter()
            .any(|a| matches!(a, ServerAction::SendText { .. }));
        assert!(has_post_terminal, "must have stray frame after terminal");
    }

    // ── Metadata echo ──────────────────────────────────────────────────────

    #[test]
    fn metadata_echo_both_shows_on_created_and_in_progress() {
        let mut config = test_config();
        config.websocket_metadata_echo = Some(WebSocketMetadataEcho::Both);
        let mut s = AgenticScenario::new(1, &config);
        let actions = s.on_event("m1", None, Some("op-1"), 0).unwrap();
        let created = find_frame(&actions, "response.created");
        let in_progress = find_frame(&actions, "response.in_progress");
        assert!(
            created["response"]["metadata"]
                .as_object()
                .unwrap()
                .contains_key("_aiperf_ws_operation")
        );
        assert!(
            in_progress["response"]["metadata"]
                .as_object()
                .unwrap()
                .contains_key("_aiperf_ws_operation")
        );
    }

    #[test]
    fn metadata_echo_created_only_shows_only_on_created() {
        let mut config = test_config();
        config.websocket_metadata_echo = Some(WebSocketMetadataEcho::CreatedOnly);
        let mut s = AgenticScenario::new(1, &config);
        let actions = s.on_event("m1", None, Some("op-1"), 0).unwrap();
        let created = find_frame(&actions, "response.created");
        let in_progress = find_frame(&actions, "response.in_progress");
        assert!(
            created["response"]["metadata"]
                .as_object()
                .unwrap()
                .contains_key("_aiperf_ws_operation")
        );
        assert!(
            in_progress["response"]["metadata"]
                .as_object()
                .unwrap()
                .is_empty()
        );
    }

    #[test]
    fn metadata_echo_none_shows_no_metadata() {
        let mut config = test_config();
        config.websocket_metadata_echo = Some(WebSocketMetadataEcho::None);
        let mut s = AgenticScenario::new(1, &config);
        let actions = s.on_event("m1", None, None, 0).unwrap();
        let created = find_frame(&actions, "response.created");
        assert_eq!(
            created["response"]["metadata"].as_object().unwrap().len(),
            0
        );
    }

    fn find_frame(actions: &[ServerAction], event_type: &str) -> serde_json::Value {
        actions
            .iter()
            .find_map(|a| {
                if let ServerAction::SendText { payload, .. } = a {
                    let v: serde_json::Value = serde_json::from_slice(payload).unwrap();
                    if v["type"] == event_type {
                        Some(v)
                    } else {
                        None
                    }
                } else {
                    None
                }
            })
            .unwrap_or_else(|| panic!("must have {}", event_type))
    }
}
