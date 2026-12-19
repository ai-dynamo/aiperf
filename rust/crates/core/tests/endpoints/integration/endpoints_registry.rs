// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Registry, preparation, and protocol-v1 compatibility invariants.

use aiperf_core::endpoints::models::{EndpointResult, Media, Turn};
use aiperf_core::endpoints::{
    EffectiveEndpointConfig, EndpointConfig, EndpointDescriptor, EndpointFactory, EndpointRegistry,
    EndpointRegistryBuilder, EndpointRegistryError, EndpointType, Modality, PreparedEndpoint,
    PreparedEndpointTable, PreparedRequest, RawEndpointConfig, ReadinessMethod, ReadinessPolicy,
    ReadinessSuccess,
};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint_models::ResponseData;
use aiperf_core::model::exchange::endpoint_models::ServerResponse;
use aiperf_core::registry::EndpointId;
use serde_json::{Value, json};

fn plan_body(plan: aiperf_core::segment_store::BodyPlan) -> Value {
    serde_json::from_slice(&plan.materialize_standalone().unwrap()).unwrap()
}

#[derive(Debug, Clone, Copy)]
struct RegistrationOnlyFactory(&'static EndpointDescriptor);

impl EndpointFactory for RegistrationOnlyFactory {
    fn descriptor(&self) -> &'static EndpointDescriptor {
        self.0
    }

    fn prepare(
        &self,
        _config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        unreachable!("registration-only test factory is never prepared")
    }
}

const ALPHA: EndpointDescriptor = descriptor("alpha", &["alpha_v1", "shared"]);
const BETA_WITH_COLLIDING_ALIAS: EndpointDescriptor = descriptor("beta", &["shared"]);
const SHARED_CANONICAL: EndpointDescriptor = descriptor("shared", &[]);
const INTERNAL_DUPLICATE: EndpointDescriptor = descriptor("duplicate", &["duplicate"]);

const fn descriptor(id: &'static str, aliases: &'static [&'static str]) -> EndpointDescriptor {
    EndpointDescriptor {
        id,
        aliases,
        description: "test-only endpoint",
        endpoint_path: Some("/test"),
        streaming_path: None,
        supports_streaming: true,
        produces_tokens: true,
        tokenizes_input: true,
        requires_raw_token_ids: false,
        requires_form_data: false,
        requires_polling: false,
        requires_inline_media: false,
        token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
        input_modalities: &[Modality::Text],
        output_modalities: &[Modality::Tokens],
        metrics_title: "Test Metrics",
        service_kind: "test",
        consumes_system_message: false,
        supports_cache_bust: false,
        test_only: false,
    }
}

fn prepared_request<'a>(turns: &'a [Turn]) -> PreparedRequest<'a> {
    PreparedRequest::new(
        "model-a",
        turns,
        Some("system".into()),
        Some("context"),
        CreditPhase::Profiling,
        Some("request-1"),
        Some("correlation-1"),
        Some("conversation-1"),
    )
}

#[test]
fn endpoint_id_normalizes_case_and_hyphens_preserves_padding_and_rejects_only_empty() {
    for (input, expected) in [
        ("a", "a"),
        ("chat", "chat"),
        ("chat_2", "chat_2"),
        ("a0_b9", "a0_b9"),
        ("Chat", "chat"),
        ("chat-completions", "chat_completions"),
        // The seam does not trim: padding is part of the identifier.
        ("chat ", "chat "),
        (" Chat-2 ", " chat_2 "),
        ("   ", "   "),
        ("2chat", "2chat"),
        ("_chat", "_chat"),
    ] {
        assert_eq!(EndpointId::new(input).unwrap().as_str(), expected);
        assert_eq!(
            serde_json::from_value::<EndpointId>(json!(input))
                .unwrap()
                .as_str(),
            expected
        );
    }
    let error = EndpointId::new("").unwrap_err();
    assert!(error.to_string().contains("invalid registry ID"));
}

#[test]
fn registry_order_aliases_and_unknown_diagnostics_are_deterministic() {
    let registry = EndpointRegistry::builtin().unwrap();
    let ids = registry
        .canonical_ids()
        .map(EndpointId::as_str)
        .collect::<Vec<_>>();
    let mut sorted = ids.clone();
    sorted.sort_unstable();
    assert_eq!(ids, sorted);
    assert!(!ids.contains(&"chat_completions"));

    let alias = EndpointId::new("chat_completions").unwrap();
    assert_eq!(registry.canonical_id(&alias).unwrap().as_str(), "chat");

    let unknown = EndpointId::new("compiled_elsewhere").unwrap();
    let EndpointRegistryError::UnknownEndpoint { available, .. } =
        registry.resolve_factory(&unknown).unwrap_err()
    else {
        panic!("expected an unknown-endpoint diagnostic");
    };
    assert_eq!(
        available.iter().map(EndpointId::as_str).collect::<Vec<_>>(),
        ids
    );
}

#[test]
fn grpc_only_factories_follow_the_compiled_feature() {
    let registry = EndpointRegistry::builtin().unwrap();
    for (name, is_compiled) in [
        ("sglang_runtime_v1_generate", cfg!(feature = "grpc-sglang")),
        (
            "sglang_runtime_v1_text_generate",
            cfg!(feature = "grpc-sglang"),
        ),
        ("vllm_grpc_generate", cfg!(feature = "grpc-vllm")),
    ] {
        let id = EndpointId::new(name).unwrap();
        if is_compiled {
            assert!(registry.resolve_factory(&id).is_ok(), "{name}");
        } else {
            assert!(
                matches!(
                    registry.resolve_factory(&id),
                    Err(EndpointRegistryError::UnknownEndpoint { .. })
                ),
                "{name}"
            );
        }
    }
}

#[test]
fn http_provider_dialects_survive_reduced_builds_without_claiming_grpc() {
    let registry = EndpointRegistry::builtin().unwrap();
    let turns = [Turn {
        texts: vec![Media::new(vec!["hello".into()])],
        ..Default::default()
    }];
    for (name, has_grpc) in [
        ("kserve_v2_infer", cfg!(feature = "grpc-kserve")),
        ("riva_transform_text", cfg!(feature = "grpc-riva")),
    ] {
        let prepared = registry
            .prepare(
                &EndpointId::new(name).unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let body = plan_body(prepared.format_payload(&prepared_request(&turns)).unwrap());
        if name == "kserve_v2_infer" {
            assert_eq!(body["inputs"][0]["data"], json!(["hello"]));
        } else {
            assert_eq!(body["texts"], json!(["hello"]));
        }
        assert_eq!(prepared.supports_grpc_operation(), has_grpc);
        assert_eq!(prepared.supports_grpc_streaming(false), has_grpc);
        assert_eq!(prepared.supports_grpc_streaming(true), has_grpc);
    }
}

#[test]
fn duplicate_ids_and_aliases_fail_atomically() {
    let mut builder = EndpointRegistryBuilder::new();
    builder
        .register_factory(RegistrationOnlyFactory(&ALPHA))
        .unwrap();

    for descriptor in [
        &BETA_WITH_COLLIDING_ALIAS,
        &SHARED_CANONICAL,
        &INTERNAL_DUPLICATE,
    ] {
        let error = builder
            .register_factory(RegistrationOnlyFactory(descriptor))
            .unwrap_err();
        assert!(matches!(error, EndpointRegistryError::DuplicateName { .. }));
    }

    let registry = builder.freeze();
    assert_eq!(
        registry
            .canonical_ids()
            .map(EndpointId::as_str)
            .collect::<Vec<_>>(),
        ["alpha"]
    );
    for alias in ["alpha_v1", "shared"] {
        assert_eq!(
            registry
                .canonical_id(&EndpointId::new(alias).unwrap())
                .unwrap()
                .as_str(),
            "alpha"
        );
    }
}

#[test]
fn raw_config_has_no_identity_and_round_trips_through_v1_policy() {
    let raw = RawEndpointConfig {
        urls: vec!["https://example.test".into()],
        path: Some("/custom".into()),
        streaming: true,
        response_field: Some("answer.text".into()),
        headers: aiperf_core::model::exchange::headers::HeaderList::from([("x-test", "value")]),
        api_key: Some("secret".into()),
        extra: Some(serde_json::Map::from_iter([(
            "temperature".into(),
            json!(0.2),
        )])),
        ..RawEndpointConfig::default()
    };
    let serialized = serde_json::to_value(&raw).unwrap();
    assert!(serialized.get("type").is_none());
    assert!(serialized.get("endpoint_type").is_none());
    assert!(serialized.get("headers").is_none());
    assert!(serialized.get("api_key").is_none());

    let compatibility = EndpointConfig::from_raw(EndpointType::Messages, raw.clone());
    assert_eq!(compatibility.endpoint_type, EndpointType::Messages);
    assert_eq!(RawEndpointConfig::from(&compatibility), raw);
    assert_eq!(RawEndpointConfig::from(compatibility), raw);
}

#[test]
fn prepared_dispatch_uses_only_its_bound_config_and_dense_key() {
    let registry = EndpointRegistry::builtin().unwrap();
    let chat = EndpointId::new("chat").unwrap();
    let mut authored = RawEndpointConfig {
        streaming: true,
        use_server_token_count: true,
        ..RawEndpointConfig::default()
    };
    let prepared = registry.prepare(&chat, authored.clone()).unwrap();
    authored.streaming = false;
    authored.use_server_token_count = false;

    let turns = [Turn {
        texts: vec![Media::new(vec!["hello".into()])],
        ..Turn::default()
    }];
    let request = prepared_request(&turns);
    let payload = plan_body(prepared.format_payload(&request).unwrap());
    assert_eq!(payload["stream"], Value::Bool(true));
    assert_eq!(
        payload["stream_options"]["include_usage"],
        Value::Bool(true)
    );

    assert!(matches!(
        prepared.readiness_policy("model-a").unwrap(),
        ReadinessPolicy::Request(_)
    ));

    let mut table = PreparedEndpointTable::new();
    let key = table.push(prepared).unwrap();
    assert_eq!(key.index(), 0);
    assert_eq!(table.get(key).unwrap().descriptor().id, "chat");
}

#[test]
fn flexible_endpoints_compile_and_reuse_profile_state_during_preparation() {
    let registry = EndpointRegistry::builtin().unwrap();
    let template = EndpointId::new("template").unwrap();
    let error = registry
        .prepare(
            &template,
            RawEndpointConfig {
                template: Some(r#"{"broken": {{"#.into()),
                ..RawEndpointConfig::default()
            },
        )
        .unwrap_err();
    assert!(error.to_string().contains("compile payload template"));

    let prepared_template = registry
        .prepare(
            &template,
            RawEndpointConfig {
                template: Some(
                    r#"{"model": {{ model|tojson }}, "text": {{ text|tojson }}}"#.into(),
                ),
                response_field: Some("answer".into()),
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let turns = [Turn {
        texts: vec![Media::new(vec!["hello".into()])],
        ..Turn::default()
    }];
    let request = prepared_request(&turns);
    for _ in 0..2 {
        assert_eq!(
            plan_body(prepared_template.format_payload(&request).unwrap()),
            json!({"model":"model-a","text":"hello"})
        );
    }
    assert_eq!(
        prepared_template
            .parse_response(&ServerResponse::from_json(
                7,
                json!({"answer":"selected","text":"fallback"}),
            ))
            .unwrap()
            .unwrap()
            .data,
        Some(ResponseData::Text {
            text: "selected".into()
        })
    );

    let raw = EndpointId::new("raw").unwrap();
    let prepared_raw = registry
        .prepare(
            &raw,
            RawEndpointConfig {
                response_field: Some("[invalid".into()),
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    assert_eq!(
        prepared_raw
            .parse_response(&ServerResponse::from_json(8, json!({"text":"fallback"})))
            .unwrap()
            .unwrap()
            .data,
        Some(ResponseData::Text {
            text: "fallback".into()
        })
    );
}

#[test]
fn readiness_path_is_not_rendered_into_template_payload() {
    let registry = EndpointRegistry::builtin().unwrap();
    let template = EndpointId::new("template").unwrap();
    let prepared = registry
        .prepare(
            &template,
            RawEndpointConfig {
                template: Some(r#"{"text": {{ text|tojson }}}"#.into()),
                readiness_path: Some("/v1/health/ready".into()),
                extra: Some(serde_json::Map::from_iter([(
                    "readiness_path".into(),
                    json!("application-owned"),
                )])),
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let turns = [Turn {
        texts: vec![Media::new(vec!["hello".into()])],
        ..Turn::default()
    }];
    assert_eq!(
        plan_body(prepared.format_payload(&prepared_request(&turns)).unwrap()),
        json!({"text": "hello", "readiness_path": "application-owned"})
    );
}

#[test]
fn readiness_path_overrides_chat_readiness_with_an_authenticated_get() {
    let registry = EndpointRegistry::builtin().unwrap();
    let chat = EndpointId::new("chat").unwrap();
    let prepared = registry
        .prepare(
            &chat,
            RawEndpointConfig {
                readiness_path: Some("/v1/health/ready".into()),
                headers: aiperf_core::model::exchange::headers::HeaderList::from([(
                    "x-test", "value",
                )]),
                api_key: Some("secret".into()),
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let ReadinessPolicy::Request(request) = prepared.readiness_policy("model-a").unwrap() else {
        panic!("readiness path should prepare one request");
    };
    assert_eq!(request.method, ReadinessMethod::Get);
    assert_eq!(request.path, "/v1/health/ready");
    assert_eq!(request.body, None);
    assert_eq!(request.success, ReadinessSuccess::SuccessfulStatus);
    assert_eq!(request.headers.get("x-test"), Some(&"value".to_string()));
    assert_eq!(
        request.headers.get("Authorization"),
        Some(&"Bearer secret".to_string())
    );
}

#[test]
fn messages_readiness_uses_the_dedicated_anthropic_template() {
    let registry = EndpointRegistry::builtin().unwrap();
    let messages = EndpointId::new("messages").unwrap();
    let prepared = registry
        .prepare(
            &messages,
            RawEndpointConfig {
                api_key: Some("secret".into()),
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let ReadinessPolicy::Request(request) = prepared.readiness_policy("model-a").unwrap() else {
        panic!("messages readiness must prepare one request");
    };
    assert_eq!(request.method, ReadinessMethod::Post);
    assert_eq!(request.path, "/v1/messages");
    assert_eq!(
        request.body,
        Some(json!({
            "messages": [{"role": "user", "content": "Lo"}],
            "max_tokens": 1,
            "model": "model-a",
        })),
        "the oracle's Messages template carries max_tokens and the Lo prompt"
    );
    assert_eq!(request.success, ReadinessSuccess::NonServerError);
    assert_eq!(
        request.headers.get("x-api-key"),
        Some(&"secret".to_string())
    );
    assert_eq!(
        request.headers.get("anthropic-version"),
        Some(&"2023-06-01".to_string())
    );
}

#[test]
fn readiness_path_rejects_non_origin_relative_values() {
    let registry = EndpointRegistry::builtin().unwrap();
    let chat = EndpointId::new("chat").unwrap();
    for path in [
        "https://untrusted.example/ready",
        "//untrusted.example/ready",
        "ready",
        "/v1/health ready",
    ] {
        assert!(
            registry
                .prepare(
                    &chat,
                    RawEndpointConfig {
                        readiness_path: Some(path.into()),
                        ..RawEndpointConfig::default()
                    },
                )
                .is_err()
        );
    }
}

#[test]
fn adapter_descriptors_round_trip_closed_endpoint_types() {
    let registry = EndpointRegistry::builtin().unwrap();
    let endpoint_types = [
        EndpointType::AudioTranscription,
        EndpointType::Chat,
        EndpointType::Completions,
        EndpointType::Responses,
        EndpointType::Messages,
        EndpointType::Embeddings,
        EndpointType::ChatEmbeddings,
        EndpointType::NimEmbeddings,
        EndpointType::CohereRankings,
        EndpointType::HfTeiRankings,
        EndpointType::NimRankings,
        EndpointType::HuggingfaceGenerate,
        EndpointType::ImageGeneration,
        EndpointType::ImageEdit,
        EndpointType::VideoGeneration,
        EndpointType::ImageRetrieval,
        EndpointType::SolidoRag,
        EndpointType::Raw,
        EndpointType::Template,
    ];

    for endpoint_type in endpoint_types {
        let id = EndpointId::new(endpoint_type.canonical_id()).unwrap();
        let descriptor = registry.protocol_v1_descriptor(endpoint_type).unwrap();
        assert_eq!(descriptor.id, endpoint_type.canonical_id(), "{id}");
        assert_eq!(
            registry
                .legacy_endpoint_for_type(endpoint_type)
                .unwrap()
                .descriptor()
                .id,
            descriptor.id,
            "{id}"
        );
        assert!(!descriptor.description.is_empty(), "{id}");
        assert!(!descriptor.metrics_title.is_empty(), "{id}");
        assert!(!descriptor.service_kind.is_empty(), "{id}");
    }
}

/// The oracle resolves the model as `turn.model or primary_model_name`, so an
/// authored empty-string override is falsy and the primary model is sent. An
/// empty model name must never reach the wire on any dialect that carries one.
#[test]
fn empty_string_model_override_sends_the_primary_model() {
    let registry = EndpointRegistry::builtin().unwrap();
    let turns = [Turn {
        model: Some(String::new()),
        texts: vec![
            Media::new(vec!["hello".into()]),
            Media {
                name: "query".into(),
                contents: vec!["question".into()],
                uuids: vec![],
            },
            Media {
                name: "passages".into(),
                contents: vec!["passage".into()],
                uuids: vec![],
            },
        ],
        ..Turn::default()
    }];
    let request = prepared_request(&turns);

    for (id, field) in [
        ("chat", "model"),
        ("completions", "model"),
        ("responses", "model"),
        ("embeddings", "model"),
        ("nim_embeddings", "model"),
        ("nim_rankings", "model"),
        ("cohere_rankings", "model"),
        ("solido_rag", "inference_model"),
        ("messages", "model"),
    ] {
        let prepared = registry
            .prepare(&EndpointId::new(id).unwrap(), RawEndpointConfig::default())
            .unwrap();
        let payload = plan_body(prepared.format_payload(&request).unwrap());
        assert_eq!(payload[field], "model-a", "{id} sends the primary model");
    }
}

/// A nonempty override still wins, so the fallback only covers the empty case.
#[test]
fn nonempty_model_override_still_wins_over_the_primary_model() {
    let registry = EndpointRegistry::builtin().unwrap();
    let turns = [Turn {
        model: Some("override-model".into()),
        texts: vec![Media::new(vec!["hello".into()])],
        ..Turn::default()
    }];
    let request = prepared_request(&turns);

    for id in ["chat", "completions", "responses", "embeddings"] {
        let prepared = registry
            .prepare(&EndpointId::new(id).unwrap(), RawEndpointConfig::default())
            .unwrap();
        let payload = plan_body(prepared.format_payload(&request).unwrap());
        assert_eq!(payload["model"], "override-model", "{id}");
    }
}

/// The template dialect renders `model` from the same resolved value, so an
/// empty override must not render an empty string into the authored body.
#[test]
fn empty_string_model_override_renders_the_primary_model_in_a_template() {
    let registry = EndpointRegistry::builtin().unwrap();
    let prepared = registry
        .prepare(
            &EndpointId::new("template").unwrap(),
            RawEndpointConfig {
                template: Some(r#"{"model":"{{ model }}"}"#.to_string()),
                ..RawEndpointConfig::default()
            },
        )
        .unwrap();
    let turns = [Turn {
        model: Some(String::new()),
        texts: vec![Media::new(vec!["hello".into()])],
        ..Turn::default()
    }];

    let payload = plan_body(prepared.format_payload(&prepared_request(&turns)).unwrap());

    assert_eq!(payload["model"], "model-a");
}

/// The token-native dialect carries `model` in its body plan too.
#[test]
fn empty_string_model_override_sends_the_primary_model_for_vllm_generate() {
    let registry = EndpointRegistry::builtin().unwrap();
    let prepared = registry
        .prepare(
            &EndpointId::new("vllm_generate").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap();
    let turns = [Turn {
        model: Some(String::new()),
        raw_token_ids: Some(vec![1, 2, 3]),
        ..Turn::default()
    }];

    let payload = plan_body(prepared.format_payload(&prepared_request(&turns)).unwrap());

    assert_eq!(payload["model"], "model-a");
}

/// Selects only this suite's `register_endpoint!` registration.
struct TestOnlyRegistrationMarker;

#[derive(Debug)]
struct TestOnlyRegistrationFixture;

static TEST_ONLY_REGISTRATION_DESCRIPTOR: EndpointDescriptor = EndpointDescriptor {
    id: "fixture_test_only",
    aliases: &[],
    description: "Test-only register_endpoint! fixture",
    endpoint_path: Some("/v1/test-only"),
    streaming_path: None,
    supports_streaming: false,
    produces_tokens: false,
    tokenizes_input: true,
    requires_raw_token_ids: false,
    token_context_policy: aiperf_core::endpoints::TokenContextPolicy::None,
    requires_form_data: false,
    requires_polling: false,
    requires_inline_media: false,
    input_modalities: &[Modality::Text],
    output_modalities: &[Modality::Embeddings],
    metrics_title: "Fixture Metrics",
    service_kind: "fixture",
    consumes_system_message: false,
    supports_cache_bust: false,
    test_only: true,
};

impl EndpointFactory for TestOnlyRegistrationFixture {
    fn descriptor(&self) -> &'static EndpointDescriptor {
        &TEST_ONLY_REGISTRATION_DESCRIPTOR
    }

    fn prepare(
        &self,
        _config: EffectiveEndpointConfig,
    ) -> EndpointResult<Box<dyn PreparedEndpoint>> {
        unreachable!("the test-only fixture is registered, never prepared")
    }
}

aiperf_core::register_endpoint!(aiperf_core::endpoints::EndpointRegistration {
    bundle_type_id: || std::any::TypeId::of::<TestOnlyRegistrationMarker>(),
    origin: aiperf_core::endpoints::DeclarationOrigin {
        module: module_path!(),
        implementation: "TestOnlyRegistrationFixture",
    },
    descriptor: &TEST_ONLY_REGISTRATION_DESCRIPTOR,
    v1_type: None,
    register: |builder, _| builder.register_factory(TestOnlyRegistrationFixture),
});

/// `register_endpoint!` invoked from a crate that depends on the owner links
/// its registration, and the descriptor's `test_only` flag reaches the frozen
/// registry; every built-in endpoint stays user-facing.
#[test]
fn register_endpoint_from_a_dependent_crate_carries_the_test_only_flag() {
    let registration = aiperf_core::endpoints::ENDPOINT_REGISTRATIONS
        .iter()
        .find(|registration| registration.descriptor.id == "fixture_test_only")
        .expect("register_endpoint! links the registration into the slice");
    assert!(registration.descriptor.test_only);

    let mut builder = EndpointRegistryBuilder::new();
    aiperf_core::endpoints::apply_endpoint_bundle::<TestOnlyRegistrationMarker>(
        &mut builder,
        &aiperf_core::endpoints::EndpointFactoryBindings,
    )
    .unwrap();
    let registry = builder.freeze();
    assert_eq!(
        registry
            .canonical_ids()
            .map(EndpointId::as_str)
            .collect::<Vec<_>>(),
        ["fixture_test_only"]
    );
    let factory = registry
        .resolve_factory(&EndpointId::new("fixture_test_only").unwrap())
        .unwrap();
    assert!(factory.descriptor().test_only);

    assert!(
        EndpointRegistry::builtin()
            .unwrap()
            .descriptors()
            .all(|descriptor| !descriptor.test_only)
    );
}
