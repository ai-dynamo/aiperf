// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Token-in Chat Completions for Dynamo frontends (`nvext.token_data`).
//!
//! The wire is an OpenAI Chat Completions request whose prompt travels as exact
//! token IDs in `nvext.token_data`; the `messages` array carries only the
//! placeholder messages the source supplies. Like the other token-native
//! dialects (`vllm_generate`, `sglang_generate`) the endpoint declares
//! `requires_raw_token_ids` and reads the IDs from the typed
//! [`Turn::raw_token_ids_wire`](crate::endpoints::Turn) that the segment store resolves, so
//! the IDs are spliced into the body plan as pre-serialized bytes.
//!
//! The dialect owns the generation fields a token-exact replay needs: the
//! `max_tokens` spelling, a streaming response with a usage frame, greedy
//! `temperature`, and `ignore_eos` so generation runs to the planned budget.
//! Endpoint and per-turn extras are merged after those defaults, so an author can
//! still override them; they cannot override the typed prompt field.

use super::*;
use crate::endpoints::contract::{merge_extra, prepared_effective_model};

/// Chat Completions that sends its prompt as exact token IDs.
#[derive(Debug, Clone, Copy, Default)]
pub struct NvextTokenDataEndpoint;

/// The nested field that carries the prompt on the wire.
const NVEXT_FIELD: &str = "nvext";

/// The bytes that open the `nvext` object, up to the ID array.
const TOKEN_DATA_PREFIX: &[u8] = br#"{"token_data":"#;

static NVEXT_TOKEN_DATA_ENDPOINT_DESCRIPTOR: crate::endpoints::EndpointDescriptor =
    crate::endpoints::EndpointDescriptor {
        id: "nvext_token_data",
        aliases: &[],
        description: "Dynamo Chat Completions with token IDs in nvext.token_data",
        endpoint_path: Some("/v1/chat/completions"),
        streaming_path: None,
        supports_streaming: true,
        produces_tokens: true,
        tokenizes_input: false,
        requires_raw_token_ids: true,
        token_context_policy: crate::endpoints::TokenContextPolicy::Independent,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        input_modalities: &[
            crate::endpoints::Modality::Text,
            crate::endpoints::Modality::Tokens,
        ],
        output_modalities: &[crate::endpoints::Modality::Tokens],
        metrics_title: "LLM Metrics",
        service_kind: "llm",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    };

impl Endpoint for NvextTokenDataEndpoint {
    fn format_payload(&self, request_info: &RequestInfo) -> EndpointResult<BodyPlan> {
        format_legacy_payload(self, request_info)
    }

    fn readiness_policy(
        &self,
        config: &EndpointConfig,
        model: &str,
    ) -> EndpointResult<ReadinessPolicy> {
        ChatEndpoint.readiness_policy(config, model)
    }

    fn parse_response(&self, response: &ServerResponse) -> EndpointResult<Option<ParsedResponse>> {
        ChatEndpoint.parse_response(response)
    }

    fn parse_response_with_config(
        &self,
        response: &ServerResponse,
        config: &EndpointConfig,
    ) -> EndpointResult<Option<ParsedResponse>> {
        ChatEndpoint.parse_response_with_config(response, config)
    }

    // The prompt is the token IDs: the placeholder messages the body also
    // carries are not input, so the client-side input length is the ID count.
    fn extract_payload_inputs(&self, body: &Value) -> ExtractedPayload {
        let pretokenised_token_count = body
            .pointer("/nvext/token_data")
            .and_then(Value::as_array)
            .and_then(|ids| u64::try_from(ids.len()).ok())
            .unwrap_or(0);
        ExtractedPayload {
            pretokenised_token_count,
            ..ExtractedPayload::default()
        }
    }

    fn build_assistant_turn(&self, record: &RequestRecord) -> EndpointResult<Option<Turn>> {
        ChatEndpoint.build_assistant_turn(record)
    }

    fn captures_assistant_turn(&self) -> bool {
        ChatEndpoint.captures_assistant_turn()
    }

    fn descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &NVEXT_TOKEN_DATA_ENDPOINT_DESCRIPTOR
    }
}

impl crate::endpoints::EndpointDescriptorProvider for NvextTokenDataEndpoint {
    fn endpoint_descriptor(&self) -> &'static crate::endpoints::EndpointDescriptor {
        &NVEXT_TOKEN_DATA_ENDPOINT_DESCRIPTOR
    }
}

crate::register_endpoint!(crate::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<crate::endpoints::BuiltinEndpointsMarker>(),
    origin: crate::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "NvextTokenDataEndpoint",
    },
    descriptor: &NVEXT_TOKEN_DATA_ENDPOINT_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(
        crate::endpoints::StatelessEndpointFactory::new(
            NvextTokenDataEndpoint,
            crate::endpoints::EndpointType::Chat
        )
    ),
});

impl PreparedEndpointBehavior for NvextTokenDataEndpoint {
    fn output_token_field(&self, _config: &RawEndpointConfig) -> Option<&'static str> {
        Some("max_tokens")
    }

    fn format_prepared_payload(
        &self,
        request: &PreparedRequest<'_>,
        endpoint: &RawEndpointConfig,
    ) -> EndpointResult<BodyPlan> {
        let turns = request.turns();
        let Some(last) = turns.last() else {
            return Err(EndpointError::InvalidRequest(
                "nvext_token_data endpoint requires at least one turn".into(),
            ));
        };
        let token_data = token_data_wire(last)?;
        let message_wires =
            format_chat_message_wires(request, turns, endpoint.system_prompt_list_separator)?;
        let envelope = envelope_plan(request, turns, last, endpoint)?;
        let plan = build_reserved_plan(envelope, "messages", message_wires, last.max_tokens)?;
        Ok(plan.wire_field(NVEXT_FIELD, token_data))
    }

    // No reusable envelope: every body carries its own turn's token IDs, so the
    // graph and dataset program paths must format through
    // `format_prepared_payload` instead of splicing prompt wires into a cached
    // envelope that has no `nvext`.
    fn format_program_envelope(
        &self,
        _request: &PreparedRequest<'_>,
        _endpoint: &RawEndpointConfig,
    ) -> EndpointResult<Option<BodyPlan>> {
        Ok(None)
    }

    fn renders_all_turns(&self) -> bool {
        true
    }

    fn splices_lowered_wires(&self) -> bool {
        true
    }
}

/// The body envelope without the prompt: model, generation fields and extras,
/// with `messages` reserved for the placeholder wires. `last` is the final
/// entry of `turns`; the earlier turns are read only for the latest authored
/// tool list.
fn envelope_plan(
    request: &PreparedRequest<'_>,
    turns: &[Turn],
    last: &Turn,
    endpoint: &RawEndpointConfig,
) -> EndpointResult<BodyPlan> {
    validate_protected_extras(endpoint.extra.as_ref(), "endpoint.extra")?;
    validate_protected_extras(last.extra_body.as_ref(), "turn.extra_body")?;
    let mut payload = Map::new();
    // Reserved slot: the value is discarded, the key fixes the field's
    // insertion position, and `fill_reserved` supplies the real wires.
    payload.insert("messages".into(), Value::Null);
    payload.insert(
        "model".into(),
        Value::String(prepared_effective_model(request, last)),
    );
    // The dialect streams: token-exact replay reads the usage frame.
    payload.insert("stream".into(), Value::Bool(true));
    if let Some(tools) = latest_turn_attr(turns, |turn| turn.raw_tools.as_ref()) {
        payload.insert("tools".into(), Value::Array(tools.clone()));
    }
    payload.insert("temperature".into(), json!(0.0));
    if let Some(max_tokens) = last.max_tokens {
        payload.insert("max_tokens".into(), json!(max_tokens));
    }
    payload.insert("ignore_eos".into(), Value::Bool(true));
    merge_extra(&mut payload, endpoint.extra.as_ref());
    merge_extra(&mut payload, last.extra_body.as_ref());
    ensure_openai_stream_usage(
        &mut payload,
        endpoint.per_chunk_usage && endpoint.use_server_token_count,
    );
    build_program_envelope(payload, "messages", "max_tokens", last, endpoint)?.ok_or_else(|| {
        EndpointError::InvalidRequest("nvext_token_data envelope is unavailable".into())
    })
}

/// The pre-serialized `{"token_data":[…]}` object for the last turn.
///
/// The dataset and graph resolvers pre-serialize the ID array once into
/// [`Turn::raw_token_ids_wire`](crate::endpoints::Turn); the object wrapper is the only
/// bytes added here. A hand-built turn that carries only the typed IDs is
/// serialized on the fly so tests and readiness probes still work.
fn token_data_wire(turn: &Turn) -> EndpointResult<Bytes> {
    let array = match (&turn.raw_token_ids_wire, &turn.raw_token_ids) {
        (Some(wire), _) => wire.clone(),
        (None, Some(ids)) if !ids.is_empty() => {
            Bytes::from(serde_json::to_vec(ids).map_err(|error| {
                EndpointError::InvalidRequest(format!(
                    "nvext_token_data token_data serialization failed: {error}"
                ))
            })?)
        }
        _ => {
            return Err(EndpointError::InvalidRequest(
                "nvext_token_data requires validated Turn.raw_token_ids".into(),
            ));
        }
    };
    if array.first() != Some(&b'[') || array.last() != Some(&b']') || array.len() <= 2 {
        return Err(EndpointError::InvalidRequest(
            "nvext_token_data requires a non-empty token ID array".into(),
        ));
    }
    let mut wire = Vec::with_capacity(TOKEN_DATA_PREFIX.len() + array.len() + 1);
    wire.extend_from_slice(TOKEN_DATA_PREFIX);
    wire.extend_from_slice(&array);
    wire.push(b'}');
    Ok(Bytes::from(wire))
}

/// Refuse extras that would replace the typed prompt field.
fn validate_protected_extras(
    extra: Option<&Map<String, Value>>,
    owner: &str,
) -> EndpointResult<()> {
    let Some(extra) = extra else {
        return Ok(());
    };
    if extra.contains_key(NVEXT_FIELD) {
        return Err(EndpointError::InvalidRequest(format!(
            "{owner}.{NVEXT_FIELD} cannot override the typed nvext_token_data prompt field"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn token_data_wraps_the_pre_serialized_array() {
        let turn = Turn {
            raw_token_ids: Some(vec![5, 6, 7]),
            raw_token_ids_wire: Some(Bytes::from_static(b"[5,6,7]")),
            ..Turn::default()
        };
        assert_eq!(
            token_data_wire(&turn).unwrap().as_ref(),
            br#"{"token_data":[5,6,7]}"#
        );
    }

    #[test]
    fn token_data_serializes_typed_ids_when_no_wire_is_cached() {
        let turn = Turn {
            raw_token_ids: Some(vec![1, 2]),
            ..Turn::default()
        };
        assert_eq!(
            token_data_wire(&turn).unwrap().as_ref(),
            br#"{"token_data":[1,2]}"#
        );
    }

    #[test]
    fn a_turn_without_token_ids_is_refused() {
        let error = token_data_wire(&Turn::default()).unwrap_err().to_string();
        assert!(error.contains("raw_token_ids"), "{error}");
        let empty = Turn {
            raw_token_ids: Some(Vec::new()),
            ..Turn::default()
        };
        assert!(token_data_wire(&empty).is_err());
    }

    #[test]
    fn input_length_is_the_token_id_count_not_the_placeholder_messages() {
        let body = json!({
            "messages": [{"role": "user", "content": "shape replay"}],
            "nvext": {"token_data": [1, 2, 3, 4]},
        });
        let extracted = NvextTokenDataEndpoint.extract_payload_inputs(&body);
        assert_eq!(extracted.pretokenised_token_count, 4);
        assert!(extracted.texts.is_empty(), "{:?}", extracted.texts);
    }

    fn token_turn() -> Turn {
        Turn {
            role: Some("user".into()),
            texts: vec![Media::new(vec!["shape replay".to_string()])],
            raw_token_ids: Some(vec![11, 12, 13]),
            raw_token_ids_wire: Some(Bytes::from_static(b"[11,12,13]")),
            max_tokens: Some(64),
            ..Turn::default()
        }
    }

    /// The materialized wire body, parsed with key order preserved.
    fn rendered_body(turn: Turn, endpoint: &RawEndpointConfig) -> Map<String, Value> {
        let turns = [turn];
        let request = PreparedRequest::new(
            "token-model",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let plan = NvextTokenDataEndpoint
            .format_prepared_payload(&request, endpoint)
            .unwrap();
        let bytes = plan.materialize_standalone().unwrap();
        match serde_json::from_slice(&bytes).unwrap() {
            Value::Object(body) => body,
            other => panic!("body is not an object: {other}"),
        }
    }

    #[test]
    fn rendered_body_pins_every_token_exact_default() {
        let body = rendered_body(token_turn(), &RawEndpointConfig::default());
        assert_eq!(
            Value::Object(body.clone()),
            json!({
                "messages": [{"role": "user", "content": "shape replay"}],
                "model": "token-model",
                "stream": true,
                "temperature": 0.0,
                "max_tokens": 64,
                "ignore_eos": true,
                "stream_options": {"include_usage": true},
                "nvext": {"token_data": [11, 12, 13]},
            })
        );
        // The defaults precede the extras and the prompt field closes the body.
        let keys: Vec<&str> = body.keys().map(String::as_str).collect();
        assert_eq!(
            keys,
            [
                "messages",
                "model",
                "stream",
                "temperature",
                "max_tokens",
                "ignore_eos",
                "stream_options",
                "nvext",
            ]
        );
        assert_eq!(body["temperature"].as_f64(), Some(0.0));
    }

    #[test]
    fn a_turn_without_a_budget_omits_max_tokens() {
        let turn = Turn {
            max_tokens: None,
            ..token_turn()
        };
        let body = rendered_body(turn, &RawEndpointConfig::default());
        assert!(!body.contains_key("max_tokens"), "{body:?}");
        assert_eq!(body["ignore_eos"], json!(true));
    }

    #[test]
    fn extras_merge_after_the_defaults_turn_extras_last() {
        let endpoint = RawEndpointConfig {
            extra: Some(Map::from_iter([
                ("temperature".to_owned(), json!(0.7)),
                ("ignore_eos".to_owned(), json!(false)),
                ("max_tokens".to_owned(), json!(8)),
                ("top_p".to_owned(), json!(0.5)),
                ("stream_options".to_owned(), json!({"include_usage": false})),
            ])),
            ..RawEndpointConfig::default()
        };
        let turn = Turn {
            extra_body: Some(Map::from_iter([
                ("temperature".to_owned(), json!(0.2)),
                ("seed".to_owned(), json!(7)),
            ])),
            ..token_turn()
        };
        let body = rendered_body(turn, &endpoint);
        // Turn extras override endpoint extras, which override the defaults.
        assert_eq!(body["temperature"], json!(0.2));
        assert_eq!(body["ignore_eos"], json!(false));
        assert_eq!(body["top_p"], json!(0.5));
        assert_eq!(body["seed"], json!(7));
        // An authored generation field wins over the turn budget.
        assert_eq!(body["max_tokens"], json!(8));
        // An authored include_usage is kept, not forced back to true.
        assert_eq!(body["stream_options"], json!({"include_usage": false}));
        // The extras never displace the typed prompt.
        assert_eq!(body["nvext"], json!({"token_data": [11, 12, 13]}));
    }

    #[test]
    fn an_authored_non_streaming_body_gets_no_stream_options() {
        let endpoint = RawEndpointConfig {
            extra: Some(Map::from_iter([("stream".to_owned(), json!(false))])),
            ..RawEndpointConfig::default()
        };
        let body = rendered_body(token_turn(), &endpoint);
        assert_eq!(body["stream"], json!(false));
        assert!(!body.contains_key("stream_options"), "{body:?}");
    }

    #[test]
    fn nvext_in_turn_extras_is_refused_at_render() {
        let turn = Turn {
            extra_body: Some(Map::from_iter([(
                NVEXT_FIELD.to_owned(),
                json!({"token_data": [1]}),
            )])),
            ..token_turn()
        };
        let turns = [turn];
        let request = PreparedRequest::new(
            "token-model",
            &turns,
            None,
            None,
            CreditPhase::Profiling,
            None,
            None,
            None,
        );
        let error = NvextTokenDataEndpoint
            .format_prepared_payload(&request, &RawEndpointConfig::default())
            .unwrap_err()
            .to_string();
        assert!(error.contains("turn.extra_body.nvext"), "{error}");
    }

    #[test]
    fn nvext_extras_are_refused() {
        let extra = Map::from_iter([(NVEXT_FIELD.to_owned(), json!({"token_data": [1]}))]);
        let error = validate_protected_extras(Some(&extra), "endpoint.extra")
            .unwrap_err()
            .to_string();
        assert!(error.contains("endpoint.extra.nvext"), "{error}");
        assert!(validate_protected_extras(None, "endpoint.extra").is_ok());
    }
}
