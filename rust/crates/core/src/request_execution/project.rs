// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Projection of a runtime execution command onto the plugin boundary.
//!
//! [`PreparedTurn`] is the runtime's own owned execution command; its body can
//! still name the run's segment arena through an [`crate::model::exchange::endpoint::Handle`].
//! `DispatchableTurn` is what a transport plugin receives, and it cannot: a
//! plugin holds no store, so a handle it could not resolve must not reach it.
//!
//! This module is the single conversion site, and it fails closed. An
//! unresolved handle is a lowering bug — the body plan should have been
//! materialized against the store before dispatch — so it surfaces as a typed
//! refusal rather than as an empty field on the wire.

use std::fmt;
use std::sync::Arc;

use crate::model::exchange::transport::DispatchableTurn;
use crate::model::exchange::transport::FieldValue as BoundaryFieldValue;
use crate::model::exchange::transport::LiteralValue as BoundaryLiteralValue;
use crate::model::exchange::transport::TransportBody;
use crate::model::exchange::transport::TransportBodyPlan;
use crate::model::exchange::transport::TransportEndpointDescriptor;
use crate::model::exchange::transport::TransportFieldProgram;
use crate::model::exchange::transport::TransportRequest;
use smallvec::SmallVec;

use crate::endpoints::PreparedEndpointTable;
use crate::model::exchange::credit::PreparedEndpointReference;
use crate::request_execution::dispatch::PreparedTurn;
use crate::request_execution::dispatch::{PreparedEndpointBinding, Request};
use crate::segment_store::body_plan::FieldValue;
use crate::segment_store::body_plan::{BodyPlan, RequestBody};

/// Why a runtime execution command could not cross to a transport plugin.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TurnProjectionError {
    /// The body plan still holds a whole-body segment handle.
    UnresolvedRawBody,
    /// A field value still references the segment store.
    ///
    /// Carries the field name so the failure names the authored field rather
    /// than just the turn.
    UnresolvedSegmentField(String),
    /// A field slot reserved at lowering was never filled.
    ///
    /// This is distinct from an unresolved handle: the field has no value at
    /// all, so materializing it would silently emit a body with a missing —
    /// typically the message — field.
    UnfilledReservedField(String),
    /// The dense endpoint key does not name a binding in the prepared table.
    ///
    /// A projection cannot substitute a default endpoint here: dispatching to
    /// the wrong endpoint is worse than not dispatching at all.
    UnknownEndpointKey(u32),
}

impl fmt::Display for TurnProjectionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnresolvedRawBody => formatter.write_str(
                "request body plan holds an unresolved segment handle and cannot cross to a transport plugin",
            ),
            Self::UnresolvedSegmentField(name) => write!(
                formatter,
                "request body field `{name}` still references the segment store"
            ),
            Self::UnfilledReservedField(name) => write!(
                formatter,
                "request body field `{name}` reserved a slot that was never filled"
            ),
            Self::UnknownEndpointKey(key) => write!(
                formatter,
                "endpoint key {key} is not prepared in this worker's endpoint table"
            ),
        }
    }
}

impl std::error::Error for TurnProjectionError {}

impl PreparedTurn {
    /// Project this command onto the plugin boundary.
    ///
    /// The dense endpoint key is resolved against `table` here, on the runtime
    /// side, and only the resulting store-free descriptor crosses — so a plugin
    /// never holds an endpoint binding, and a key that names no prepared
    /// binding fails closed instead of dispatching somewhere else.
    pub fn into_dispatch(
        self,
        table: &PreparedEndpointTable,
    ) -> Result<DispatchableTurn, TurnProjectionError> {
        let allows_result_cache = self.data_policy.allow_result_cache();
        let PreparedEndpointBinding::Prepared(reference) = self.endpoint;
        // Graph DAG turns are dispatched directly by placement and never routed
        // as credits, so branch continuation keys never reach this projection.
        debug_assert!(
            self.responses_continuation_keys.is_none(),
            "Responses continuation keys must not cross the credit projection"
        );
        let endpoint = project_endpoint(table, &reference)?;
        Ok(DispatchableTurn {
            request: project_request(self.request)?,
            model: self.model,
            endpoint,
            allows_result_cache,
            runtime_session_id: self.runtime_session_id,
            deferred: self.deferred.is_some(),
        })
    }
}

/// Resolve a prepared binding and project the scalars a transport reads off it.
///
/// The canonical id is taken from the *resolved* binding rather than from the
/// coordinator's reference, so the descriptor a transport verifies against
/// describes the endpoint this worker would actually dispatch to.
fn project_endpoint(
    table: &PreparedEndpointTable,
    reference: &PreparedEndpointReference,
) -> Result<TransportEndpointDescriptor, TurnProjectionError> {
    let prepared = table
        .get(reference.key)
        .map_err(|_| TurnProjectionError::UnknownEndpointKey(reference.key.index()))?;
    let descriptor = prepared.descriptor();
    Ok(TransportEndpointDescriptor {
        id: descriptor.id.to_owned(),
        endpoint_path: descriptor.endpoint_path.map(str::to_owned),
        streaming_path: descriptor.streaming_path.map(str::to_owned),
        produces_tokens: descriptor.produces_tokens,
        per_chunk_usage: prepared.config().as_raw().per_chunk_usage,
    })
}

fn project_request(request: Request) -> Result<TransportRequest, TurnProjectionError> {
    let body = request.body.map(project_body).transpose()?;
    Ok(TransportRequest {
        uuid: request.uuid,
        input_length: request.input_length,
        max_output_tokens: request.max_output_tokens,
        prompt_text: request.prompt_text,
        body,
        headers: request.headers,
        parameters: request.parameters,
        endpoint_path: request.endpoint_path,
        streaming: request.streaming,
        x_correlation_id: request.x_correlation_id,
        is_final_turn: request.is_final_turn,
        response_capture: request.response_capture,
        cancel_after_ns: request.cancel_after_ns,
        url_index: request.url_index,
        image_count: request.image_count,
        recorded_api_time_ns: request.recorded_api_time_ns,
        recorded_ttft_ns: request.recorded_ttft_ns,
    })
}

fn project_body(body: RequestBody) -> Result<TransportBody, TurnProjectionError> {
    Ok(match body {
        RequestBody::Wire(bytes) => TransportBody::Wire(bytes),
        RequestBody::Views(body) => TransportBody::Views(body),
        RequestBody::WebSocket(operation) => TransportBody::WebSocket(operation),
        RequestBody::Value(value) => TransportBody::Value(value),
        RequestBody::Plan(plan) => TransportBody::Plan(Arc::new(project_plan(&plan)?)),
    })
}

fn project_plan(plan: &BodyPlan) -> Result<TransportBodyPlan, TurnProjectionError> {
    match plan {
        // A raw plan is a whole body still living in the store. Only lowering
        // can splice it, so it must not have survived this far.
        BodyPlan::Raw(_) => Err(TurnProjectionError::UnresolvedRawBody),
        BodyPlan::Prebuilt(bytes) => Ok(TransportBodyPlan::Prebuilt(bytes.clone())),
        BodyPlan::Fields(program) => {
            let mut fields: SmallVec<[_; 8]> = SmallVec::with_capacity(program.fields().len());
            for (name, value) in program.fields() {
                fields.push((name.clone(), project_field(name, value)?));
            }
            Ok(TransportBodyPlan::Fields(Box::new(
                TransportFieldProgram::new(fields, program.exact_len()),
            )))
        }
    }
}

fn project_field(
    name: &str,
    value: &FieldValue,
) -> Result<BoundaryFieldValue, TurnProjectionError> {
    match value {
        FieldValue::Literal(literal) => Ok(BoundaryFieldValue::Literal(BoundaryLiteralValue::new(
            literal.value().clone(),
        ))),
        FieldValue::Wire(bytes) => Ok(BoundaryFieldValue::Wire(bytes.clone())),
        FieldValue::Wires(wires) => Ok(BoundaryFieldValue::Wires(wires.clone())),
        FieldValue::Segment(_) | FieldValue::Segments(_) => {
            Err(TurnProjectionError::UnresolvedSegmentField(name.to_owned()))
        }
        FieldValue::Reserved | FieldValue::OutputTokenLimit => {
            Err(TurnProjectionError::UnfilledReservedField(name.to_owned()))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::exchange::endpoint::Handle;
    use bytes::Bytes;
    use serde_json::Value;
    use uuid::Uuid;

    use crate::model::exchange::credit::TurnDataPolicy;
    use crate::model::exchange::endpoint_models::EndpointKey;
    use crate::registry::registry_id::RegistryId as EndpointId;
    use {
        crate::endpoints::EndpointRegistry, crate::endpoints::PreparedEndpointTable,
        crate::endpoints::RawEndpointConfig,
    };

    /// A worker-local table holding one prepared `chat` binding at key 0.
    fn table() -> PreparedEndpointTable {
        let prepared = EndpointRegistry::builtin()
            .expect("the builtin registry composes")
            .prepare(
                &EndpointId::new("chat").expect("`chat` is a valid endpoint id"),
                RawEndpointConfig::default(),
            )
            .expect("`chat` prepares under a default config");
        let mut table = PreparedEndpointTable::new();
        table.push(prepared).expect("one binding fits");
        table
    }

    fn turn(body: Option<RequestBody>) -> PreparedTurn {
        PreparedTurn {
            parent_correlation_id: None,
            is_spawn: false,
            runtime_session_id: "session".to_string(),
            responses_continuation_keys: None,
            request: Request {
                uuid: Uuid::from_u128(5),
                input_length: 8,
                max_output_tokens: 4,
                prompt_text: None,
                body,
                headers: Default::default(),
                parameters: Default::default(),
                endpoint_path: Some("/v1/chat/completions".to_string()),
                streaming: true,
                x_correlation_id: None,
                is_final_turn: true,
                response_capture: crate::model::exchange::transport::ResponseCapture::Auto,
                cancel_after_ns: None,
                url_index: Some(2),
                image_count: None,
                num_choices: None,
                recorded_api_time_ns: None,
                recorded_ttft_ns: None,
                current_turn_boundary: None,
                asks_for_one_token: false,
            },
            model: "model-a".to_string(),
            endpoint: PreparedEndpointBinding::Prepared(PreparedEndpointReference {
                key: EndpointKey::from_index(0),
                endpoint_id: EndpointId::new("chat").unwrap(),
            }),
            endpoint_aware: true,
            allows_response_chaining: true,
            data_policy: TurnDataPolicy::ordinary(),
            deferred: None,
        }
    }

    #[test]
    fn the_endpoint_crosses_as_a_resolved_store_free_projection() {
        let dispatch = turn(Some(RequestBody::Wire(Bytes::from_static(b"{}"))))
            .into_dispatch(&table())
            .expect("a wire body projects");

        assert_eq!(dispatch.endpoint.id, "chat");
        assert_eq!(
            dispatch.endpoint.endpoint_path.as_deref(),
            Some("/v1/chat/completions")
        );
        assert!(dispatch.endpoint.produces_tokens);
        assert!(!dispatch.endpoint.per_chunk_usage);
        assert_eq!(dispatch.model, "model-a");
        assert_eq!(dispatch.request.uuid, Uuid::from_u128(5));
        assert!(dispatch.allows_result_cache);
        assert!(!dispatch.deferred);
    }

    /// The projection carries `response_capture` onto the boundary
    /// `TransportRequest` for the plugin path's consumers. The
    /// HTTP sink reads the request-execution `Request` directly — this assertion
    /// pins the projected path.
    #[test]
    fn the_response_capture_crosses_the_projection() {
        use crate::model::exchange::transport::ResponseCapture;
        for capture in [
            ResponseCapture::Auto,
            ResponseCapture::TextOnly,
            ResponseCapture::chat_message(
                std::num::NonZeroU32::new(1024).unwrap(),
                std::num::NonZeroU32::new(2048).unwrap(),
                None,
            ),
        ] {
            let mut source = turn(Some(RequestBody::Wire(Bytes::from_static(b"{}"))));
            source.request.response_capture = capture;
            source.request.is_final_turn = false;
            let dispatch = source
                .into_dispatch(&table())
                .expect("a wire body projects");
            assert_eq!(dispatch.request.response_capture, capture);
            assert!(!dispatch.request.is_final_turn);
        }
    }

    #[test]
    fn restricted_transient_content_refuses_the_result_cache() {
        use crate::model::exchange::transport::ResponseCapture;
        for capture in [ResponseCapture::Auto, ResponseCapture::TextOnly] {
            let mut source = turn(None);
            source.data_policy = TurnDataPolicy::restricted_transient();
            source.request.response_capture = capture;

            assert!(!source.into_dispatch(&table()).unwrap().allows_result_cache);
        }
    }

    #[test]
    fn a_store_backed_field_is_refused_by_name_rather_than_silently_dropped() {
        let plan = BodyPlan::new().segment("messages", Handle::new(0));
        let source = turn(Some(RequestBody::Plan(Arc::new(plan))));

        assert_eq!(
            source.into_dispatch(&table()).unwrap_err(),
            TurnProjectionError::UnresolvedSegmentField("messages".to_string())
        );
    }

    #[test]
    fn a_whole_body_segment_handle_is_refused_before_dispatch() {
        let source = turn(Some(RequestBody::Plan(Arc::new(BodyPlan::raw(
            Handle::new(0),
        )))));

        assert_eq!(
            source.into_dispatch(&table()).unwrap_err(),
            TurnProjectionError::UnresolvedRawBody
        );
    }

    #[test]
    fn an_unprepared_endpoint_key_refuses_rather_than_dispatching_elsewhere() {
        let mut source = turn(None);
        source.endpoint = PreparedEndpointBinding::Prepared(PreparedEndpointReference {
            key: EndpointKey::from_index(7),
            endpoint_id: EndpointId::new("chat").unwrap(),
        });

        assert_eq!(
            source.into_dispatch(&table()).unwrap_err(),
            TurnProjectionError::UnknownEndpointKey(7)
        );
    }

    #[test]
    fn a_store_free_field_program_projects_field_order_intact() {
        let plan = BodyPlan::new()
            .literal("model", Value::from("m"))
            .wire_field("stream", Bytes::from_static(b"true"));
        let source = turn(Some(RequestBody::Plan(Arc::new(plan))));

        let dispatch = source
            .into_dispatch(&table())
            .expect("a store-free plan projects");
        let Some(TransportBody::Plan(plan)) = dispatch.request.body else {
            panic!("expected a projected plan");
        };
        let TransportBodyPlan::Fields(projected) = plan.as_ref() else {
            panic!("expected a field program");
        };
        assert_eq!(
            projected
                .fields()
                .iter()
                .map(|(name, _value)| name.as_ref())
                .collect::<Vec<_>>(),
            ["model", "stream"]
        );
    }
}
