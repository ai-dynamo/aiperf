// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Rust vLLM frontend gRPC endpoint lowering tests.

use aiperf_core::endpoints::models::{Media, Turn};
use aiperf_core::endpoints::{
    EndpointRegistry, GrpcFrameOutcome, PreparedRequest, RawCapturePolicy, RawEndpointConfig,
    vllm_grpc_abort_request,
};
use aiperf_core::grpc_protocols::vllm::{ABORT_METHOD, GENERATE_METHOD};
use aiperf_core::grpc_protocols::vllm::{
    AbortRequest, FinishInfo, GenerateRequest, GenerateResponse, PromptInfo, SequenceOutput,
    finish_info, generate_request,
};
use aiperf_core::grpc_protocols::{GrpcResponseFrame, GrpcStatusFacts, GrpcTransportEnd};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::model::exchange::endpoint_models::ResponseData;
use aiperf_core::registry::EndpointId;
use aiperf_core::segment_store::layered::LayeredSegmentStore;
use bytes::Bytes;
use prost::Message;
use prost_types::{Struct, Value as ProtobufValue, value::Kind};
use serde_json::json;
use uuid::Uuid;

const REQUEST_ID: Uuid = Uuid::from_u128(0x1234);

fn endpoint(extra: serde_json::Value) -> Box<dyn aiperf_core::endpoints::PreparedEndpoint> {
    EndpointRegistry::builtin()
        .expect("built-in endpoints register")
        .prepare(
            &EndpointId::new("vllm_grpc_generate").expect("valid endpoint ID"),
            RawEndpointConfig {
                urls: vec!["grpc://127.0.0.1:50051".to_owned()],
                streaming: true,
                extra: Some(extra.as_object().expect("object").clone()),
                ..RawEndpointConfig::default()
            },
        )
        .expect("native vLLM endpoint prepares")
}

fn successful_end() -> GrpcTransportEnd {
    GrpcTransportEnd {
        status: GrpcStatusFacts {
            code: 0,
            message: String::new(),
            details: Bytes::new(),
            http_status: 200,
        },
        response_metadata: Default::default(),
        trailers: Default::default(),
    }
}

#[test]
fn lowers_text_to_the_native_generate_stream_request() {
    let endpoint = endpoint(json!({"sampling_params": {"temperature": 0.25}}));
    let turns = [Turn {
        texts: vec![Media::new(vec!["write a haiku".to_owned()])],
        max_tokens: Some(7),
        ..Turn::default()
    }];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        Some("Be concise.".into()),
        None,
        CreditPhase::Profiling,
        Some("authored-correlation-id"),
        None,
        None,
    );
    let body = endpoint
        .format_payload(&request)
        .expect("format placeholder body");
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect("native vLLM operation");

    assert_eq!(operation.request().method(), GENERATE_METHOD);
    let wire = GenerateRequest::decode(operation.request().messages()[0].as_ref())
        .expect("native protobuf GenerateRequest");
    assert_eq!(wire.request_id, REQUEST_ID.to_string());
    assert_eq!(wire.model, "configured-model");
    assert_eq!(
        wire.prompt,
        Some(generate_request::Prompt::Text(
            "Be concise.\nwrite a haiku".to_owned()
        ))
    );
    assert_eq!(wire.temperature, Some(0.25));
    assert_eq!(
        wire.stopping
            .expect("typed stopping options")
            .max_new_tokens,
        7
    );
    assert_eq!(
        wire.response.expect("typed response options").output_text,
        Some(true)
    );
}

#[test]
fn lowers_token_ids_and_supported_sampling_to_native_typed_fields() {
    let endpoint = endpoint(json!({
        "sampling_params": {
            "top_k": 17,
            "top_p": 0.8,
            "min_p": 0.1,
            "seed": -4,
            "presence_penalty": 0.2,
            "frequency_penalty": 0.3,
            "repetition_penalty": 1.1,
            "logit_bias": {"7": -0.5},
            "stop": ["END"],
            "stop_token_ids": [2],
            "min_tokens": 2,
            "ignore_eos": true,
            "include_stop_str_in_output": true,
            "skip_special_tokens": false,
            "truncate_prompt_tokens": 99
        }
    }));
    let turns = [Turn {
        raw_token_ids: Some(vec![7, 8, 9]),
        max_tokens: Some(11),
        ..Turn::default()
    }];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint
        .format_payload(&request)
        .expect("format placeholder body");
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect("native vLLM operation");

    let wire = GenerateRequest::decode(operation.request().messages()[0].as_ref())
        .expect("native protobuf GenerateRequest");
    assert_eq!(
        wire.prompt,
        Some(generate_request::Prompt::TokenIds(
            aiperf_core::grpc_protocols::vllm::TokenIds { ids: vec![7, 8, 9] }
        ))
    );
    let random = wire.sampling.expect("typed random sampling");
    assert_eq!(random.num_sequences, 1);
    assert_eq!(random.top_k, 17);
    assert_eq!(random.top_p, 0.8);
    assert_eq!(random.min_p, 0.1);
    assert_eq!(random.seed, Some(-4));
    let decoding = wire.decoding.expect("typed decoding options");
    assert_eq!(decoding.presence_penalty, 0.2);
    assert_eq!(decoding.frequency_penalty, 0.3);
    assert_eq!(decoding.repetition_penalty, 1.1);
    assert_eq!(decoding.logit_bias.get(&7), Some(&-0.5));
    let stopping = wire.stopping.expect("typed stopping options");
    assert_eq!(stopping.max_new_tokens, 11);
    assert_eq!(stopping.min_new_tokens, 2);
    assert_eq!(stopping.stop_strings, ["END"]);
    assert_eq!(stopping.stop_token_ids, [2]);
    assert!(stopping.ignore_eos);
    assert!(stopping.include_stop_strings);
    let response = wire.response.expect("typed response options");
    assert_eq!(response.output_text, Some(true));
    assert!(response.output_token_ids);
    assert_eq!(response.skip_special_tokens, Some(false));
    assert_eq!(wire.truncate_prompt_tokens, 99);
}

#[test]
fn preserves_turn_sampling_when_lowering_native_request() {
    let endpoint = endpoint(json!({}));
    let turns = [Turn {
        raw_token_ids: Some(vec![7]),
        extra_body: Some(
            json!({"sampling_params": {"top_k": 23}})
                .as_object()
                .expect("object")
                .clone(),
        ),
        ..Turn::default()
    }];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint
        .format_payload(&request)
        .expect("format placeholder body");
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect("native vLLM operation");
    let wire = GenerateRequest::decode(operation.request().messages()[0].as_ref())
        .expect("native protobuf GenerateRequest");

    assert_eq!(wire.sampling.expect("typed random sampling").top_k, 23);
}

#[test]
fn lowers_controls_and_model_only_from_the_active_last_turn() {
    let endpoint = endpoint(json!({
        "sampling_params": {"top_k": 10, "max_tokens": 5}
    }));
    let turns = [
        Turn {
            texts: vec![Media::new(vec!["earlier prompt".to_owned()])],
            max_tokens: Some(13),
            extra_body: Some(
                json!({"sampling_params": {"top_k": 11, "max_tokens": 14}})
                    .as_object()
                    .expect("object")
                    .clone(),
            ),
            model: Some("earlier-model".to_owned()),
            ..Turn::default()
        },
        Turn {
            texts: vec![Media::new(vec!["active prompt".to_owned()])],
            max_tokens: Some(19),
            extra_body: Some(
                json!({"sampling_params": {"max_tokens": 17}})
                    .as_object()
                    .expect("object")
                    .clone(),
            ),
            model: Some("active-model".to_owned()),
            ..Turn::default()
        },
    ];
    let request = PreparedRequest::new(
        "primary-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint
        .format_payload(&request)
        .expect("format placeholder body");
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect("native vLLM operation");
    let wire = GenerateRequest::decode(operation.request().messages()[0].as_ref())
        .expect("native protobuf GenerateRequest");

    assert_eq!(wire.model, "active-model");
    assert_eq!(wire.sampling.expect("typed random sampling").top_k, 10);
    assert_eq!(
        wire.stopping
            .expect("typed stopping options")
            .max_new_tokens,
        17
    );
}

#[test]
fn commits_only_after_native_terminal_finish_info() {
    let endpoint = endpoint(json!({}));
    let turns = [Turn {
        texts: vec![Media::new(vec!["prompt".to_owned()])],
        ..Turn::default()
    }];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint
        .format_payload(&request)
        .expect("format placeholder body");
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect("native vLLM operation");
    let (_, _, _, mut sequence) = operation.into_parts();
    let prompt_info = GenerateResponse {
        prompt_info: Some(PromptInfo {
            num_prompt_tokens: 3,
            ..PromptInfo::default()
        }),
        ..GenerateResponse::default()
    };
    let prelude = sequence
        .decode(&GrpcResponseFrame::new(
            11,
            Bytes::from(prompt_info.encode_to_vec()),
        ))
        .expect("native prompt-info prelude decodes");
    assert!(matches!(prelude.outcome, GrpcFrameOutcome::Control));
    let response = GenerateResponse {
        outputs: Some(SequenceOutput {
            index: 0,
            text: "a haiku".to_owned(),
            num_tokens: 2,
            token_ids: vec![41, 42],
            finish_info: Some(FinishInfo {
                num_output_tokens: 2,
                finish_reason: finish_info::FinishReason::Stop as i32,
                ..FinishInfo::default()
            }),
            ..SequenceOutput::default()
        }),
        ..GenerateResponse::default()
    };
    let decoded = sequence
        .decode(&GrpcResponseFrame::new(
            17,
            Bytes::from(response.encode_to_vec()),
        ))
        .expect("terminal native response decodes");
    assert!(matches!(
        decoded.outcome,
        GrpcFrameOutcome::Semantic(response)
            if response.data == Some(ResponseData::Text { text: "a haiku".to_owned() })
                && response.output_token_ids == Some(vec![41, 42])
    ));
    let commit = sequence.finish(successful_end()).expect("finish commits");
    let assistant = commit.assistant_turn.expect("assistant turn commits");
    assert_eq!(assistant.raw_token_ids, Some(vec![41, 42]));
    assert_eq!(assistant.texts[0].contents, ["a haiku"]);
}

#[test]
fn empty_terminal_preserves_empty_token_provenance_for_continuation() {
    // This fails if an immediate successful EOS is treated as no assistant
    // history rather than an assistant turn carrying zero captured token IDs.
    let endpoint = endpoint(json!({}));
    let turns = [Turn {
        raw_token_ids: Some(vec![7, 8]),
        ..Turn::default()
    }];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint.format_payload(&request).expect("body placeholder");
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect("native vLLM operation");
    let (_, _, _, mut sequence) = operation.into_parts();
    let response = GenerateResponse {
        outputs: Some(SequenceOutput {
            index: 0,
            finish_info: Some(FinishInfo {
                num_output_tokens: 0,
                finish_reason: finish_info::FinishReason::Stop as i32,
                ..FinishInfo::default()
            }),
            ..SequenceOutput::default()
        }),
        ..GenerateResponse::default()
    };

    let decoded = sequence
        .decode(&GrpcResponseFrame::new(
            17,
            Bytes::from(response.encode_to_vec()),
        ))
        .expect("empty terminal native response decodes");
    assert!(matches!(
        decoded.outcome,
        GrpcFrameOutcome::Semantic(response)
            if response.data.is_none() && response.output_token_ids == Some(Vec::new())
    ));
    let assistant = sequence
        .finish(successful_end())
        .expect("empty terminal commits")
        .assistant_turn
        .expect("empty terminal retains assistant provenance");
    assert_eq!(assistant.role.as_deref(), Some("assistant"));
    assert_eq!(assistant.raw_token_ids, Some(Vec::new()));
    assert!(assistant.texts.is_empty());
}

#[test]
fn abort_helper_encodes_native_request_id() {
    let abort = vllm_grpc_abort_request(REQUEST_ID);
    assert_eq!(abort.method(), ABORT_METHOD);
    assert_eq!(
        AbortRequest::decode(abort.messages()[0].as_ref()).expect("native AbortRequest"),
        AbortRequest {
            request_ids: vec![REQUEST_ID.to_string()],
        }
    );
}

#[test]
fn lowers_captured_assistant_text_and_token_ids_with_text_precedence() {
    let endpoint = endpoint(json!({}));
    let turns = [
        Turn {
            texts: vec![Media::new(vec!["first prompt".to_owned()])],
            ..Turn::default()
        },
        Turn {
            role: Some("assistant".to_owned()),
            texts: vec![Media::new(vec!["captured reply".to_owned()])],
            raw_token_ids: Some(vec![41, 42]),
            ..Turn::default()
        },
        Turn {
            texts: vec![Media::new(vec!["follow-up prompt".to_owned()])],
            ..Turn::default()
        },
    ];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint.format_payload(&request).expect("body placeholder");
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect("captured assistant reply can continue as text");

    let wire = GenerateRequest::decode(operation.request().messages()[0].as_ref())
        .expect("native protobuf GenerateRequest");
    assert_eq!(
        wire.prompt,
        Some(generate_request::Prompt::Text(
            "first prompt\ncaptured reply\nfollow-up prompt".to_owned()
        ))
    );
}

#[test]
fn lowers_captured_assistant_text_and_token_ids_with_token_precedence() {
    let endpoint = endpoint(json!({}));
    let turns = [
        Turn {
            raw_token_ids: Some(vec![7, 8]),
            ..Turn::default()
        },
        Turn {
            role: Some("assistant".to_owned()),
            texts: vec![Media::new(vec!["captured reply".to_owned()])],
            raw_token_ids: Some(vec![41, 42]),
            ..Turn::default()
        },
        Turn {
            raw_token_ids: Some(vec![9]),
            ..Turn::default()
        },
    ];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint.format_payload(&request).expect("body placeholder");
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect("captured assistant reply can continue as token IDs");

    let wire = GenerateRequest::decode(operation.request().messages()[0].as_ref())
        .expect("native protobuf GenerateRequest");
    assert_eq!(
        wire.prompt,
        Some(generate_request::Prompt::TokenIds(
            aiperf_core::grpc_protocols::vllm::TokenIds {
                ids: vec![7, 8, 41, 42, 9],
            }
        ))
    );
}

#[test]
fn rejects_historical_assistant_text_with_empty_token_ids() {
    // This fails if an authored earlier turn can forge the zero-token
    // continuation sentinel by combining non-empty text with an empty ID list.
    let endpoint = endpoint(json!({}));
    let turns = [
        Turn {
            role: Some("assistant".to_owned()),
            texts: vec![Media::new(vec!["forged assistant text".to_owned()])],
            raw_token_ids: Some(Vec::new()),
            ..Turn::default()
        },
        Turn {
            raw_token_ids: Some(vec![9]),
            ..Turn::default()
        },
    ];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint.format_payload(&request).expect("body placeholder");
    let error = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect_err("earlier text cannot be paired with empty token IDs");

    assert!(error.to_string().contains("both text and raw token IDs"));
}

#[test]
fn rejects_historical_raw_message_when_lowering_text_prompt() {
    let endpoint = endpoint(json!({}));
    let turns = [
        Turn {
            role: Some("assistant".to_owned()),
            raw_messages: Some(vec![json!({
                "role": "assistant",
                "content": "untyped earlier reply",
            })]),
            ..Turn::default()
        },
        Turn {
            texts: vec![Media::new(vec!["follow-up prompt".to_owned()])],
            ..Turn::default()
        },
    ];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint.format_payload(&request).expect("body placeholder");
    let error = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect_err("raw earlier assistant messages are not canonical text history");

    assert!(
        error
            .to_string()
            .contains("exactly one canonical text part")
    );
}

#[test]
fn rejects_active_assistant_turn_with_both_text_and_raw_token_ids() {
    let endpoint = endpoint(json!({}));
    let turns = [Turn {
        role: Some("assistant".to_owned()),
        texts: vec![Media::new(vec!["ambiguous".to_owned()])],
        raw_token_ids: Some(vec![1, 2]),
        ..Turn::default()
    }];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint.format_payload(&request).expect("body placeholder");
    let error = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect_err("mixed turn representation is rejected");

    assert!(error.to_string().contains("both text and raw token IDs"));
}

#[test]
fn rejects_historical_assistant_token_turn_with_media() {
    let endpoint = endpoint(json!({}));
    let turns = [
        Turn {
            role: Some("assistant".to_owned()),
            texts: vec![Media::new(vec!["captured reply".to_owned()])],
            images: vec![Media::new(vec!["unexpected image".to_owned()])],
            raw_token_ids: Some(vec![41, 42]),
            ..Turn::default()
        },
        Turn {
            raw_token_ids: Some(vec![9]),
            ..Turn::default()
        },
    ];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint.format_payload(&request).expect("body placeholder");
    let error = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect_err("token prompt rejects unsupported earlier assistant media");

    assert!(error.to_string().contains("token input cannot carry"));
}

#[test]
fn text_and_token_ids_are_preserved_as_dual_vllm_response_facts() {
    let endpoint = endpoint(json!({}));
    let turns = [Turn {
        texts: vec![Media::new(vec!["prompt".to_owned()])],
        ..Turn::default()
    }];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint.format_payload(&request).expect("body placeholder");
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect("native vLLM operation");
    let (_, _, _, mut sequence) = operation.into_parts();
    let response = GenerateResponse {
        prompt_info: Some(PromptInfo {
            num_prompt_tokens: 3,
            ..PromptInfo::default()
        }),
        outputs: Some(SequenceOutput {
            index: 0,
            text: "two tokens".to_owned(),
            num_tokens: 2,
            token_ids: vec![41, 42],
            finish_info: Some(FinishInfo {
                num_output_tokens: 2,
                finish_reason: finish_info::FinishReason::Stop as i32,
                ..FinishInfo::default()
            }),
            ..SequenceOutput::default()
        }),
    };

    let decoded = sequence
        .decode(&GrpcResponseFrame::new(
            17,
            Bytes::from(response.encode_to_vec()),
        ))
        .expect("native output decodes");
    assert!(matches!(
        decoded.outcome,
        GrpcFrameOutcome::Semantic(response)
            if response.data == Some(ResponseData::Text { text: "two tokens".to_owned() })
                && response.output_token_ids == Some(vec![41, 42])
                && response.usage == Some(json!({
                    "prompt_tokens": 3,
                    "completion_tokens": 2,
                    "total_tokens": 5,
                }))
    ));
    let commit = sequence.finish(successful_end()).expect("finish commits");
    assert_eq!(
        commit.assistant_turn.expect("assistant turn").raw_token_ids,
        Some(vec![41, 42])
    );
}

#[test]
fn aborted_terminal_never_commits_an_assistant_turn() {
    let endpoint = endpoint(json!({}));
    let turns = [Turn {
        texts: vec![Media::new(vec!["prompt".to_owned()])],
        ..Turn::default()
    }];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint.format_payload(&request).expect("body placeholder");
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect("native vLLM operation");
    let (_, _, _, mut sequence) = operation.into_parts();
    let response = GenerateResponse {
        outputs: Some(SequenceOutput {
            index: 0,
            text: "partial".to_owned(),
            num_tokens: 1,
            token_ids: vec![41],
            finish_info: Some(FinishInfo {
                num_output_tokens: 1,
                finish_reason: finish_info::FinishReason::Aborted as i32,
                ..FinishInfo::default()
            }),
            ..SequenceOutput::default()
        }),
        ..GenerateResponse::default()
    };
    sequence
        .decode(&GrpcResponseFrame::new(
            17,
            Bytes::from(response.encode_to_vec()),
        ))
        .expect("aborted terminal frame decodes");
    let error = sequence
        .finish(successful_end())
        .expect_err("aborted stream must not commit");

    assert!(error.to_string().contains("aborted"));
}

#[test]
fn raw_capture_projects_native_request_and_response_without_changing_wire() {
    let endpoint = endpoint(json!({}));
    let turns = [Turn {
        texts: vec![Media::new(vec!["prompt".to_owned()])],
        ..Turn::default()
    }];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint.format_payload(&request).expect("body placeholder");
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Enabled,
        )
        .expect("native vLLM operation");
    assert_eq!(
        serde_json::from_slice::<serde_json::Value>(
            operation.request_projection().expect("request projection")
        )
        .expect("canonical request projection")["model"],
        "configured-model"
    );
    let (_, _, _, mut sequence) = operation.into_parts();
    let response = GenerateResponse {
        prompt_info: Some(PromptInfo {
            num_prompt_tokens: 3,
            ..PromptInfo::default()
        }),
        outputs: Some(SequenceOutput {
            index: 0,
            text: "token".to_owned(),
            num_tokens: 1,
            token_ids: vec![41],
            finish_info: Some(FinishInfo {
                num_output_tokens: 1,
                finish_reason: finish_info::FinishReason::Stop as i32,
                kv_transfer_params: Some(Struct {
                    fields: std::collections::BTreeMap::from([
                        (
                            "enabled".to_owned(),
                            ProtobufValue {
                                kind: Some(Kind::BoolValue(true)),
                            },
                        ),
                        (
                            "nested".to_owned(),
                            ProtobufValue {
                                kind: Some(Kind::StructValue(Struct {
                                    fields: std::collections::BTreeMap::from([(
                                        "name".to_owned(),
                                        ProtobufValue {
                                            kind: Some(Kind::StringValue("prefill".to_owned())),
                                        },
                                    )]),
                                })),
                            },
                        ),
                    ]),
                }),
                ec_transfer_params: Some(Struct {
                    fields: std::collections::BTreeMap::from([(
                        "tokens".to_owned(),
                        ProtobufValue {
                            kind: Some(Kind::NumberValue(1.0)),
                        },
                    )]),
                }),
                ..FinishInfo::default()
            }),
            ..SequenceOutput::default()
        }),
    };
    let decoded = sequence
        .decode(&GrpcResponseFrame::new(
            17,
            Bytes::from(response.encode_to_vec()),
        ))
        .expect("native response decodes");
    let projection = serde_json::from_slice::<serde_json::Value>(
        decoded.projection.expect("response projection").as_ref(),
    )
    .expect("canonical response projection");
    assert_eq!(projection["prompt_info"]["num_prompt_tokens"], 3);
    assert_eq!(projection["outputs"]["token_ids"], json!([41]));
    assert_eq!(
        projection["outputs"]["finish_info"]["kv_transfer_params"],
        json!({"enabled": true, "nested": {"name": "prefill"}})
    );
    assert_eq!(
        projection["outputs"]["finish_info"]["ec_transfer_params"],
        json!({"tokens": 1.0})
    );
}

#[test]
fn prompt_info_is_rejected_after_the_first_native_response() {
    let endpoint = endpoint(json!({}));
    let turns = [Turn {
        texts: vec![Media::new(vec!["prompt".to_owned()])],
        ..Turn::default()
    }];
    let request = PreparedRequest::new(
        "configured-model",
        &turns,
        None,
        None,
        CreditPhase::Profiling,
        None,
        None,
        None,
    );
    let body = endpoint.format_payload(&request).expect("body placeholder");
    let operation = endpoint
        .prepare_grpc_operation(
            &request,
            &body,
            &LayeredSegmentStore::default(),
            &Overrides::new(),
            REQUEST_ID,
            RawCapturePolicy::Disabled,
        )
        .expect("native vLLM operation");
    let (_, _, _, mut sequence) = operation.into_parts();
    let first = GenerateResponse {
        outputs: Some(SequenceOutput {
            index: 0,
            text: "first".to_owned(),
            num_tokens: 1,
            token_ids: vec![41],
            ..SequenceOutput::default()
        }),
        ..GenerateResponse::default()
    };
    sequence
        .decode(&GrpcResponseFrame::new(
            11,
            Bytes::from(first.encode_to_vec()),
        ))
        .expect("first native output decodes");
    let late_prompt_info = GenerateResponse {
        prompt_info: Some(PromptInfo {
            num_prompt_tokens: 3,
            ..PromptInfo::default()
        }),
        ..GenerateResponse::default()
    };
    let error = sequence
        .decode(&GrpcResponseFrame::new(
            17,
            Bytes::from(late_prompt_info.encode_to_vec()),
        ))
        .expect_err("late PromptInfo is rejected");

    assert!(error.to_string().contains("first response"));
}
