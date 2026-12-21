// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Endpoint adapters for request formatting, response parsing, and input extraction.
//!
//! The module owns decoded JSON body construction and decoded JSON response parsing for
//! provider endpoint dialects, including OpenAI-compatible APIs and Anthropic Messages.
//! Transport concerns such as URL assembly, SSE framing, and cancellation remain outside
//! this module; dialect-owned authentication headers are exposed through [`Endpoint`].
//! KServe HTTP/inference-protocol and NVIDIA Riva ASR/TTS/NLP dialects are
//! open-registry, protocol-v2-only factories; their native gRPC wire bindings
//! live in `aiperf_engine::transports::grpc`.

mod agent_body;
mod anthropic;
pub mod body_timing;
mod chat;
pub mod chat_chunk;
mod config;
mod contract;
mod declaration;
pub mod endpoint_tls;
mod extraction;
mod huggingface_generate;
mod kserve;
mod metadata;
pub mod models;
mod nim;
mod ollama;
pub mod openai;
pub mod profile_validation;
mod rankings;

pub mod registry;
mod riva;
mod sglang;
mod solido_rag;
mod spec_decode;
mod template_support;
mod type_id;
pub mod url_auth;
mod vllm;

/// Package handle applying every endpoint declared in this crate.
#[derive(Clone, Copy, Debug, Default)]
pub struct BuiltinEndpoints;

/// Private marker selecting this crate's endpoint registrations.
struct BuiltinEndpointsMarker;

impl BuiltinEndpoints {
    /// Apply this crate's endpoint registrations to `builder`.
    pub fn apply(
        builder: &mut EndpointRegistryBuilder,
        bindings: &EndpointFactoryBindings,
    ) -> Result<(), EndpointRegistryError> {
        apply_endpoint_bundle::<BuiltinEndpointsMarker>(builder, bindings)
    }
}

pub use agent_body::format_agent_body_from_wire_parts;
pub use anthropic::MessagesEndpoint;
pub use chat::chat_request_body;
pub use config::{
    EffectiveEndpointConfig, EndpointConfig, RawEndpointConfig, RequestContentType,
    ResetKvCacheConfig, ServerProfilerConfig, SystemPromptListSeparator,
    warn_streaming_unsupported_once,
};
pub use contract::Endpoint;
pub use declaration::{
    DeclarationOrigin, ENDPOINT_REGISTRATIONS, EndpointDescriptorProvider, EndpointFactoryBindings,
    EndpointRegistration, apply_endpoint_bundle,
};
pub use extraction::PartTypes;
pub use extraction::{extract_payload, extract_payload_texts};
pub use huggingface_generate::HuggingFaceGenerateEndpoint;
pub use kserve::{
    KServeChatFactory, KServeCompletionsFactory, KServeEmbeddingsFactory, KServeV1PredictFactory,
    KServeV2EmbeddingsFactory, KServeV2ImagesFactory, KServeV2InferFactory,
    KServeV2RankingsFactory, KServeV2VlmFactory,
};
pub use metadata::{EndpointDescriptor, EndpointType, Modality, TokenContextPolicy};
pub(crate) use models::Turn;
pub use nim::{ImageRetrievalEndpoint, NimEmbeddingsEndpoint};
pub use ollama::{
    OllamaChatFactory, OllamaEmbedFactory, OllamaEmbeddingsFactory, OllamaGenerateFactory,
};
pub use openai::{
    AudioTranscriptionEndpoint, ChatEmbeddingsEndpoint, ChatEndpoint, CompletionsEndpoint,
    EmbeddingsEndpoint, ImageEditEndpoint, ImageGenerationEndpoint, MessageRepresentation,
    NvextTokenDataEndpoint, RealtimeEndpoint, ResponsesEndpoint, ShapeLowerer, TurnMessageLowerer,
    VideoGenerationEndpoint, auth_headers_for_endpoint, extract_emitted_call_ids,
    extract_tool_result_call_ids, is_replay_unsafe_output_item,
};
pub use openai::{capture_endpoint_policy, request_id_field};
pub use rankings::{CohereRankingsEndpoint, HfTeiRankingsEndpoint, NimRankingsEndpoint};
/// Authored WebSocket endpoint binding flags and the continuous identity the
/// transport reports for one prepared endpoint handle.
pub use registry::{
    EndpointFactory, EndpointRegistry, EndpointRegistryBuilder, EndpointRegistryError,
    EndpointResolver, PreparedEndpoint, PreparedEndpointBehavior, PreparedEndpointTable,
    PreparedGrpcReadinessRequest, PreparedReadinessRequest, PreparedRequest, ReadinessMethod,
    ReadinessPolicy, ReadinessSuccess, ResponseFraming, StatelessEndpointFactory,
};
pub use registry::{
    GrpcFrameDecode, GrpcFrameOutcome, GrpcOperationCleanup, GrpcResponseSequence,
    GrpcSequenceCommit, PreparedGrpcOperation, RawCapturePolicy,
};
pub use riva::{
    RivaAnalyzeEntitiesFactory, RivaAnalyzeIntentFactory, RivaAsrFactory, RivaNaturalQueryFactory,
    RivaPunctuateTextFactory, RivaTextClassifyFactory, RivaTokenClassifyFactory,
    RivaTransformTextFactory, RivaTtsFactory,
};
pub use sglang::generate::{SglangGenerateFactory, StreamOutputMode, normalize_ids};
#[cfg(feature = "grpc-sglang")]
pub use sglang::runtime_v1::SglangRuntimeV1GenerateFactory;
#[cfg(feature = "grpc-sglang")]
pub use sglang::runtime_v1_text_generate::SglangRuntimeV1TextGenerateFactory;
pub use solido_rag::SolidoRagEndpoint;
pub use spec_decode::{
    SpecDecodeEngine, SpecDecodePayloadError, detect_spec_decode_engine, extract_spec_decode_stats,
    parse_sglang_spec_decode_stats, parse_trtllm_spec_decode_stats, parse_vllm_spec_decode_stats,
};
pub use template_support::{
    RawEndpoint, RawEndpointFactory, TemplateEndpoint, TemplateEndpointFactory,
};
pub use type_id::{EndpointTypeId, EndpointTypeRegistry};
pub use vllm::generate::VllmGenerateFactory;
#[cfg(feature = "grpc-vllm")]
pub use vllm::grpc_generate::{VllmGrpcGenerateFactory, vllm_grpc_abort_request};

/// Constructs worker-local prepared endpoint tables.
pub trait PreparedEndpointTableFactory: Send + Sync {
    /// Build one deterministic dense-key table.
    fn prepare_worker(&self) -> anyhow::Result<PreparedEndpointTable>;
}

#[cfg(test)]
mod spec_decode_tests {
    use super::spec_decode::{
        SpecDecodePayloadError, extract_spec_decode_stats, parse_vllm_spec_decode_stats,
    };
    use super::{
        SpecDecodeEngine, detect_spec_decode_engine, parse_sglang_spec_decode_stats,
        parse_trtllm_spec_decode_stats,
    };
    use std::collections::BTreeMap;

    fn trtllm_payload() -> serde_json::Value {
        serde_json::json!({"acceptance_rate": 0.5, "total_accepted_draft_tokens": 30, "total_draft_tokens": 60, "num_spec_steps": 20, "acceptance_histogram": [8,0,6,6], "num_spec_tokens": 3})
    }

    fn sglang_payload() -> serde_json::Value {
        serde_json::json!({
            "spec_accept_length": 2.55,
            "spec_accept_rate": 0.5,
            "spec_num_correct_drafts": 30,
            "spec_num_proposed_drafts": 60,
            "spec_verify_ct": 20,
            "spec_correct_drafts_histogram": [8, 0, 6, 6]
        })
    }

    #[test]
    fn sglang_worked_example_normalizes_without_prefill_token() {
        let record = parse_sglang_spec_decode_stats(sglang_payload(), Some(51)).unwrap();
        assert_eq!(record.engine, "sglang");
        assert_eq!(record.mean_acceptance_length, 2.5);
        assert_eq!(record.draft_acceptance_rate, 0.5);
        assert_eq!(
            record.acceptance_histogram,
            BTreeMap::from([(0, 8), (2, 6), (3, 6)])
        );
        assert_eq!(record.num_accepted_draft_tokens, 30);
        assert_eq!(record.num_draft_tokens, 60);
        assert_eq!(record.num_spec_steps, 20);
        assert_eq!(record.num_spec_tokens, None);
        assert_eq!(record.completion_tokens, Some(51));
        assert_eq!(record.per_step_accepted, None);
        assert_eq!(record.per_step_drafted, None);
    }

    #[test]
    fn sglang_zero_steps_and_all_rejected_drafts_normalize() {
        for steps in [0, 5] {
            let payload = serde_json::json!({
                "spec_num_correct_drafts": 0,
                "spec_num_proposed_drafts": 3 * steps,
                "spec_verify_ct": steps,
                "spec_correct_drafts_histogram": if steps == 0 { vec![] } else { vec![steps] }
            });
            let record = parse_sglang_spec_decode_stats(payload, None).unwrap();
            assert_eq!(record.mean_acceptance_length, 1.0);
            assert_eq!(record.draft_acceptance_rate, 0.0);
            assert_eq!(record.num_spec_steps, steps);
            assert_eq!(record.completion_tokens, None);
        }
    }

    #[test]
    fn malformed_sglang_payloads_are_rejected() {
        for (key, value) in [
            ("spec_verify_ct", serde_json::json!(19)),
            ("spec_num_correct_drafts", serde_json::json!(31)),
            ("spec_num_proposed_drafts", serde_json::json!(29)),
            ("spec_num_proposed_drafts", serde_json::json!(-1)),
            ("spec_num_proposed_drafts", serde_json::json!(true)),
            ("spec_num_proposed_drafts", serde_json::json!("60")),
            ("spec_verify_ct", serde_json::json!(20.0)),
            ("spec_correct_drafts_histogram", serde_json::Value::Null),
            ("spec_correct_drafts_histogram", serde_json::json!({})),
            ("spec_correct_drafts_histogram", serde_json::json!([])),
            (
                "spec_correct_drafts_histogram",
                serde_json::json!([true, 0, 6, 6]),
            ),
            (
                "spec_correct_drafts_histogram",
                serde_json::json!([-1, 9, 6, 6]),
            ),
        ] {
            let mut payload = sglang_payload();
            payload[key] = value.clone();
            assert!(
                parse_sglang_spec_decode_stats(payload, None).is_err(),
                "{key} must reject {value}"
            );
        }
        let mut missing = sglang_payload();
        missing
            .as_object_mut()
            .unwrap()
            .remove("spec_correct_drafts_histogram");
        assert!(parse_sglang_spec_decode_stats(missing, None).is_err());
    }

    #[test]
    fn trtllm_worked_example_and_validation() {
        let record = parse_trtllm_spec_decode_stats(trtllm_payload(), Some(50)).unwrap();
        assert_eq!(record.engine, "tensorrt_llm");
        assert_eq!(record.mean_acceptance_length, 2.5);
        assert_eq!(
            record.acceptance_histogram,
            BTreeMap::from([(0, 8), (2, 6), (3, 6)])
        );
        assert_eq!(record.completion_tokens, Some(50));
        assert_eq!(record.per_step_accepted, None);
        assert_eq!(record.per_step_drafted, None);
        for (key, value) in [
            ("num_spec_steps", serde_json::json!(0)),
            ("acceptance_histogram", serde_json::json!([8, 0, 6])),
            ("acceptance_histogram", serde_json::json!([8, false, 6, 6])),
        ] {
            let mut payload = trtllm_payload();
            payload[key] = value;
            assert!(parse_trtllm_spec_decode_stats(payload, None).is_err());
        }
        let mut payload = trtllm_payload();
        payload.as_object_mut().unwrap().remove("acceptance_rate");
        assert!(parse_trtllm_spec_decode_stats(payload, None).is_err());
        for rate in [-0.2, 1.5] {
            let mut payload = trtllm_payload();
            payload["acceptance_rate"] = serde_json::json!(rate);
            assert_eq!(
                parse_trtllm_spec_decode_stats(payload, None)
                    .unwrap()
                    .draft_acceptance_rate,
                rate
            );
        }
    }

    #[test]
    fn engine_signatures_collect_all_and_do_not_claim_partial_payloads() {
        assert_eq!(
            detect_spec_decode_engine(&worked_payload()),
            Ok(Some(SpecDecodeEngine::Vllm))
        );
        assert_eq!(
            detect_spec_decode_engine(&trtllm_payload()),
            Ok(Some(SpecDecodeEngine::TensorRtLlm))
        );
        assert_eq!(
            detect_spec_decode_engine(&sglang_payload()),
            Ok(Some(SpecDecodeEngine::Sglang))
        );
        let mut payload = worked_payload();
        payload
            .as_object_mut()
            .unwrap()
            .remove("mean_acceptance_length");
        assert_eq!(detect_spec_decode_engine(&payload), Ok(None));
        let mut payload = worked_payload();
        payload["total_accepted_draft_tokens"] = serde_json::json!(30);
        payload["total_draft_tokens"] = serde_json::json!(60);
        assert!(detect_spec_decode_engine(&payload).is_err());
    }

    #[test]
    fn root_including_empty_wins_and_exactly_one_choice_is_required() {
        for root in [serde_json::json!({}), worked_payload()] {
            let response = serde_json::json!({"metrics":{"speculative_decoding":root},"choices":[{"speculative_decoding":trtllm_payload()}],"sglext":{"spec_tokens_details":sglang_payload()}});
            assert_eq!(
                extract_spec_decode_stats(&response),
                Some(&response["metrics"]["speculative_decoding"])
            );
        }
        let response = serde_json::json!({"choices":[{"speculative_decoding":trtllm_payload()}]});
        assert_eq!(
            extract_spec_decode_stats(&response),
            Some(&response["choices"][0]["speculative_decoding"])
        );
        let response =
            serde_json::json!({"choices":[{"speculative_decoding":trtllm_payload()},{}]});
        assert_eq!(extract_spec_decode_stats(&response), None);
    }

    #[test]
    fn sglang_capture_precedes_choice_stats_and_rejects_ambiguous_sequences() {
        for choices in [serde_json::json!([]), serde_json::json!([{"text": "hi"}])] {
            let response = serde_json::json!({
                "choices": choices,
                "sglext": {"spec_tokens_details": sglang_payload()}
            });
            assert_eq!(
                extract_spec_decode_stats(&response),
                Some(&response["sglext"]["spec_tokens_details"])
            );
        }

        let response = serde_json::json!({
            "choices": [{"speculative_decoding": trtllm_payload()}],
            "sglext": {"spec_tokens_details": sglang_payload()}
        });
        assert_eq!(
            extract_spec_decode_stats(&response),
            Some(&response["sglext"]["spec_tokens_details"])
        );

        for extension in [
            serde_json::Value::Null,
            serde_json::json!([]),
            serde_json::json!("bad"),
            serde_json::json!({}),
            serde_json::json!({"spec_tokens_details": null}),
            serde_json::json!({"spec_tokens_details": []}),
            serde_json::json!({"spec_tokens_details": [sglang_payload()]}),
        ] {
            assert_eq!(
                extract_spec_decode_stats(&serde_json::json!({"sglext": extension})),
                None
            );
        }

        let response = serde_json::json!({
            "choices": [{"text": "a"}, {"text": "b"}],
            "sglext": {"spec_tokens_details": sglang_payload()}
        });
        assert_eq!(extract_spec_decode_stats(&response), None);
    }

    fn worked_payload() -> serde_json::Value {
        serde_json::json!({
            "mean_acceptance_length": 3.25,
            "draft_acceptance_rate": 0.5625,
            "acceptance_histogram": [1, 1, 2, 3, 1],
            "num_accepted_draft_tokens": 18,
            "num_draft_tokens": 32,
            "num_spec_steps": 8,
            "num_spec_tokens": 4,
            "per_step_accepted": [2, 3, 1, 4, 2, 0, 3, 3],
            "per_step_drafted": [4, 4, 4, 4, 4, 4, 4, 4]
        })
    }

    #[test]
    fn vllm_worked_example_normalizes_to_the_canonical_record() {
        let record = parse_vllm_spec_decode_stats(worked_payload(), Some(26))
            .expect("worked payload is canonical");
        assert_eq!(record.engine, "vllm");
        assert_eq!(
            record.acceptance_histogram,
            BTreeMap::from([(0, 1), (1, 1), (2, 2), (3, 3), (4, 1)])
        );
        assert_eq!(record.num_spec_steps, 8);
        assert_eq!(record.num_accepted_draft_tokens, 18);
        assert_eq!(record.num_draft_tokens, 32);
        assert_eq!(record.completion_tokens, Some(26));
    }

    #[test]
    fn inconsistent_vllm_aggregate_is_rejected() {
        let mut payload = worked_payload();
        payload["num_accepted_draft_tokens"] = serde_json::json!(19);
        assert!(parse_vllm_spec_decode_stats(payload, None).is_err());
    }

    #[test]
    fn vllm_draft_acceptance_rate_accepts_any_finite_value() {
        for invalid_rate in [-0.01, 1.01] {
            let mut payload = worked_payload();
            payload["draft_acceptance_rate"] = serde_json::json!(invalid_rate);
            assert!(parse_vllm_spec_decode_stats(payload, None).is_ok());
        }
    }

    #[test]
    fn response_root_stats_are_independent_of_choice_count() {
        let response = serde_json::json!({
            "choices": [
                {"speculative_decoding_stats": worked_payload()},
                {"speculative_decoding_stats": worked_payload()}
            ],
            "metrics": {"speculative_decoding": worked_payload()}
        });
        assert_eq!(
            extract_spec_decode_stats(&response),
            Some(&response["metrics"]["speculative_decoding"])
        );
    }

    #[test]
    fn obsolete_per_choice_stats_are_not_accepted() {
        let response = serde_json::json!({
            "choices": [{"speculative_decoding_stats": worked_payload()}]
        });
        assert_eq!(extract_spec_decode_stats(&response), None);
    }

    #[test]
    fn dense_zero_step_and_fully_rejected_histograms_normalize_sparsely() {
        let mut zero_step = worked_payload();
        zero_step["mean_acceptance_length"] = serde_json::json!(1.0);
        zero_step["draft_acceptance_rate"] = serde_json::json!(0.0);
        zero_step["acceptance_histogram"] = serde_json::json!([0, 0, 0, 0, 0]);
        zero_step["num_spec_steps"] = serde_json::json!(0);
        zero_step["num_accepted_draft_tokens"] = serde_json::json!(0);
        zero_step["num_draft_tokens"] = serde_json::json!(0);
        zero_step["per_step_accepted"] = serde_json::json!([]);
        zero_step["per_step_drafted"] = serde_json::json!([]);
        let zero = parse_vllm_spec_decode_stats(zero_step, None).unwrap();
        assert!(zero.acceptance_histogram.is_empty());

        let mut rejected = worked_payload();
        rejected["mean_acceptance_length"] = serde_json::json!(1.0);
        rejected["draft_acceptance_rate"] = serde_json::json!(0.0);
        rejected["acceptance_histogram"] = serde_json::json!([20, 0, 0, 0, 0]);
        rejected["num_spec_steps"] = serde_json::json!(20);
        rejected["num_accepted_draft_tokens"] = serde_json::json!(0);
        rejected["num_draft_tokens"] = serde_json::json!(80);
        rejected
            .as_object_mut()
            .unwrap()
            .remove("per_step_accepted");
        rejected.as_object_mut().unwrap().remove("per_step_drafted");
        let rejected = parse_vllm_spec_decode_stats(rejected, None).unwrap();
        assert_eq!(rejected.acceptance_histogram, BTreeMap::from([(0, 20)]));
    }

    #[test]
    fn zero_steps_with_drafts_are_malformed() {
        let payload = serde_json::json!({
            "mean_acceptance_length": 1.0,
            "draft_acceptance_rate": 0.0,
            "acceptance_histogram": [0, 0, 0, 0],
            "num_spec_steps": 0,
            "num_accepted_draft_tokens": 0,
            "num_draft_tokens": 3
        });
        assert!(matches!(
            parse_vllm_spec_decode_stats(payload, None),
            Err(SpecDecodePayloadError::InconsistentCounts(_))
        ));
    }

    #[test]
    fn dense_histogram_rejects_obsolete_and_impossible_shapes() {
        let mut obsolete = worked_payload();
        obsolete["acceptance_histogram"] = serde_json::json!({"0": 1, "4": 1});
        assert!(parse_vllm_spec_decode_stats(obsolete, None).is_err());

        for histogram in [
            serde_json::json!([1, 1, 2, 4]),
            serde_json::json!([1, 1, 2, 3, 0, 1]),
            serde_json::json!([1, 1, 2, false, 1]),
        ] {
            let mut payload = worked_payload();
            payload["acceptance_histogram"] = histogram;
            assert!(parse_vllm_spec_decode_stats(payload, None).is_err());
        }
    }

    #[test]
    fn missing_fixed_draft_width_accepts_the_observed_dense_histogram() {
        let mut payload = worked_payload();
        payload.as_object_mut().unwrap().remove("num_spec_tokens");
        let record = parse_vllm_spec_decode_stats(payload, None).unwrap();
        assert_eq!(record.num_spec_tokens, None);
    }

    #[test]
    fn vllm_accepts_pydantic_lax_numeric_strings() {
        // The oracle's Pydantic fields coerce numeric strings; its raw adapter
        // performs no arithmetic on these fields, so the strings survive.
        let mut payload = worked_payload();
        payload["mean_acceptance_length"] = serde_json::json!("3.25");
        payload["draft_acceptance_rate"] = serde_json::json!("0.5625");
        payload["num_accepted_draft_tokens"] = serde_json::json!("18");
        payload["num_draft_tokens"] = serde_json::json!("32");
        payload["num_spec_steps"] = serde_json::json!("8");
        let record = parse_vllm_spec_decode_stats(payload, None)
            .expect("numeric strings coerce like the oracle");
        assert_eq!(record.mean_acceptance_length, 3.25);
        assert_eq!(record.draft_acceptance_rate, 0.5625);
        assert_eq!(record.num_accepted_draft_tokens, 18);
        assert_eq!(record.num_draft_tokens, 32);
        assert_eq!(record.num_spec_steps, 8);
    }

    #[test]
    fn vllm_accepts_integral_floats_and_booleans() {
        let mut payload = worked_payload();
        payload["mean_acceptance_length"] = serde_json::json!(3.0);
        payload["draft_acceptance_rate"] = serde_json::json!(0.0);
        payload["num_accepted_draft_tokens"] = serde_json::json!(18.0);
        payload["num_draft_tokens"] = serde_json::json!(32.0);
        payload["num_spec_steps"] = serde_json::json!(8.0);
        let record = parse_vllm_spec_decode_stats(payload, None)
            .expect("integral JSON floats coerce like the oracle");
        assert_eq!(record.num_spec_steps, 8);

        // Booleans are Python `int` subclasses, so Pydantic accepts them when
        // the aggregate identities still reconcile.
        let boolean = serde_json::json!({
            "mean_acceptance_length": true,
            "draft_acceptance_rate": false,
            "acceptance_histogram": [1, 0],
            "num_accepted_draft_tokens": false,
            "num_draft_tokens": false,
            "num_spec_steps": true,
            "num_spec_tokens": true
        });
        let record = parse_vllm_spec_decode_stats(boolean, None)
            .expect("boolean counts coerce like the oracle");
        assert_eq!(record.mean_acceptance_length, 1.0);
        assert_eq!(record.draft_acceptance_rate, 0.0);
        assert_eq!(record.num_spec_steps, 1);
        assert_eq!(record.num_spec_tokens, Some(1));
    }

    #[test]
    fn vllm_num_spec_tokens_rejects_strings_but_accepts_integral_float_and_bool() {
        // The oracle computes `num_spec_tokens + 1` on the raw value, so a
        // string raises `TypeError` before Pydantic, while an integral float or
        // boolean survives the arithmetic and then coerces.
        let mut string_width = worked_payload();
        string_width["num_spec_tokens"] = serde_json::json!("4");
        assert!(
            parse_vllm_spec_decode_stats(string_width, None).is_err(),
            "a stringified num_spec_tokens is rejected by the oracle's raw arithmetic"
        );

        let mut float_width = worked_payload();
        float_width["num_spec_tokens"] = serde_json::json!(4.0);
        assert_eq!(
            parse_vllm_spec_decode_stats(float_width, None)
                .expect("an integral float width survives the raw arithmetic")
                .num_spec_tokens,
            Some(4)
        );
    }

    #[test]
    fn vllm_per_step_elements_accept_lax_integer_forms() {
        let mut payload = worked_payload();
        payload["per_step_accepted"] = serde_json::json!(["2", "3", "1", "4", "2", "0", "3", "3"]);
        payload["per_step_drafted"] = serde_json::json!([4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0]);
        let record = parse_vllm_spec_decode_stats(payload, None)
            .expect("lax per-step elements coerce like the oracle");
        assert_eq!(record.per_step_accepted, Some(vec![2, 3, 1, 4, 2, 0, 3, 3]));
        assert_eq!(record.per_step_drafted, Some(vec![4; 8]));
    }

    #[test]
    fn vllm_histogram_elements_stay_strict() {
        // The oracle validates `type(count) is int` before Pydantic, so bools,
        // floats, strings and nulls are all rejected.
        for element in [
            serde_json::json!(true),
            serde_json::json!(1.0),
            serde_json::json!("1"),
            serde_json::Value::Null,
        ] {
            let mut payload = worked_payload();
            payload["acceptance_histogram"] = serde_json::json!([1, 1, 2, element, 1]);
            assert!(
                parse_vllm_spec_decode_stats(payload, None).is_err(),
                "a non-int histogram element must stay rejected: {element}"
            );
        }
    }

    #[test]
    fn vllm_rejects_invalid_lax_forms() {
        for (field, value) in [
            ("num_accepted_draft_tokens", serde_json::json!(18.5)),
            ("num_draft_tokens", serde_json::json!(-32)),
            ("num_spec_steps", serde_json::json!("eight")),
            ("mean_acceptance_length", serde_json::Value::Null),
            ("draft_acceptance_rate", serde_json::json!([0.5])),
        ] {
            let mut payload = worked_payload();
            payload[field] = value;
            assert!(
                parse_vllm_spec_decode_stats(payload, None).is_err(),
                "{field} must reject an invalid lax form"
            );
        }
    }

    #[test]
    fn trtllm_accepts_lax_forms_without_erasing_raw_arithmetic_rejections() {
        // `acceptance_rate` and `total_draft_tokens` never pass through raw
        // arithmetic, so Pydantic's lax coercion applies to them.
        let mut payload = trtllm_payload();
        payload["acceptance_rate"] = serde_json::json!("0.5");
        payload["total_draft_tokens"] = serde_json::json!("60");
        let record = parse_trtllm_spec_decode_stats(payload, None)
            .expect("lax rate and draft-total strings coerce like the oracle");
        assert_eq!(record.draft_acceptance_rate, 0.5);
        assert_eq!(record.num_draft_tokens, 60);

        let mut boolean = trtllm_payload();
        boolean["acceptance_rate"] = serde_json::json!(false);
        boolean["total_accepted_draft_tokens"] = serde_json::json!(true);
        boolean["total_draft_tokens"] = serde_json::json!(true);
        boolean["num_spec_steps"] = serde_json::json!(true);
        boolean["acceptance_histogram"] = serde_json::json!([0, 1]);
        boolean["num_spec_tokens"] = serde_json::json!(true);
        let record = parse_trtllm_spec_decode_stats(boolean, None)
            .expect("boolean counts coerce like the oracle");
        assert_eq!(record.draft_acceptance_rate, 0.0);
        assert_eq!(record.num_accepted_draft_tokens, 1);
        assert_eq!(record.num_spec_steps, 1);

        // The oracle divides and compares these raw, so a string raises before
        // Pydantic can coerce it.
        for field in ["total_accepted_draft_tokens", "num_spec_steps"] {
            let mut payload = trtllm_payload();
            payload[field] = serde_json::json!("30");
            assert!(
                parse_trtllm_spec_decode_stats(payload, None).is_err(),
                "{field} is used in raw arithmetic and must reject a string"
            );
        }
    }
}
