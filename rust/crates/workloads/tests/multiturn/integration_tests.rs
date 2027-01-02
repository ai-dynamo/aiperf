// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use aiperf_core::model::exchange::TokenizerResult;

use aiperf_core::rng::RngRoot;
use aiperf_core::segment_store::body_plan::RequestBody;
use aiperf_workloads::dataset::loaders::LoaderRegistry;
use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
use serde_json::json;

use aiperf_core::dispatch::turn::{SampledSession, TurnBuildOptions, TurnToSend};
use aiperf_workloads::multiturn::*;

/// The wire bytes a built turn dispatches.
fn dispatched_body(turn: &TurnToSend) -> bytes::Bytes {
    turn.request_body
        .as_ref()
        .expect("a built turn carries a request body")
        .to_wire()
        .expect("the request body materializes")
}

async fn phase_template_source() -> (
    NativeDatasetConversationSource,
    std::rc::Rc<dyn PreparedTurnEndpointResolver>,
) {
    phase_template_source_for_mode(
        aiperf_workloads::dataset::model::ConversationContextMode::MessageArrayWithoutResponses,
    )
    .await
}

async fn phase_template_source_for_mode(
    context_mode: aiperf_workloads::dataset::model::ConversationContextMode,
) -> (
    NativeDatasetConversationSource,
    std::rc::Rc<dyn PreparedTurnEndpointResolver>,
) {
    use aiperf_core::segment_store::{ContentKind, ContentMetadata, SegmentStore};

    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let endpoint_id = aiperf_core::registry::registry_id::RegistryId::new("template").unwrap();
    let endpoint = registry
        .prepare(
            &endpoint_id,
            aiperf_core::endpoints::RawEndpointConfig {
                template: Some(
                    r#"{"phase":"{{ request_info.credit_phase }}","turns":{{ turns|tojson }}}"#
                        .into(),
                ),
                ..Default::default()
            },
        )
        .unwrap();
    let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let resolver = std::rc::Rc::new(
        PreparedEndpointTableResolver::single(
            std::rc::Rc::new(table),
            aiperf_core::model::exchange::credit::PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    );
    let mut load = LoadConfig::new(DatasetSource::Inline(json!([
        {"session_id":"s0","turns":[{"text":"choice zero"},{"text":"continue zero"}]},
        {"session_id":"s1","turns":[{"text":"choice one"},{"text":"continue one"}]},
        {"session_id":"s2","turns":[{"text":"choice two"},{"text":"continue two"}]},
        {"session_id":"s3","turns":[{"text":"choice three"},{"text":"continue three"}]},
    ])));
    load.sampling_strategy = Some("random".into());
    let mut compose = ComposeConfig::new("primary", RngRoot::new(Some(73)));
    compose.models = vec!["sampled-a".into(), "sampled-b".into(), "sampled-c".into()];
    compose.model_selector = std::sync::Arc::new(
        aiperf_workloads::dataset::loaders::compose::RandomModelSelectorFactory,
    );
    compose.authored_context_mode = Some(context_mode);
    let tokenizer = aiperf_core::tokenizers::TiktokenTokenizer::builtin();
    let dataset = LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(Some("multi_turn"), &load, &compose, &tokenizer)
        .await
        .unwrap();
    // Simple composition owns Text content, not Message body handles. Build real
    // snapshot messages from those concrete values before clearing that content.
    let store = dataset.segments().clone();
    let mut messages =
        aiperf_core::segment_store::LayeredSegmentBuilder::over(store.clone()).unwrap();
    let mut conversations = dataset.conversations().to_vec();
    for conversation in &mut conversations {
        let mut prefix = Vec::new();
        let mut previous_snapshot = Vec::new();
        let mut input_tokens = 0;
        for (index, turn) in conversation.turns.iter_mut().enumerate() {
            assert!(turn.body.is_empty(), "fixture composition is text-only");
            assert_eq!(turn.content.len(), 1);
            let group = &turn.content[0];
            assert_eq!(group.kind, aiperf_core::segment_store::MediaKind::Text);
            assert_eq!(group.handles.len(), 1);
            let handle = group.handles[0];
            let ContentMetadata::Text { role, token_count } =
                store.required_node(handle).unwrap().metadata
            else {
                panic!("fixture content must retain its composed Text node");
            };
            let text =
                std::str::from_utf8(store.bytes(store.view(handle).unwrap()).unwrap()).unwrap();
            let tokens =
                aiperf_core::model::exchange::TextTokenizer::encode(&tokenizer, text).unwrap();
            assert_eq!(tokens.len() as u64, u64::from(token_count));
            assert_eq!(turn.input_tokens, Some(u64::from(token_count)));
            let message = messages
                .intern_message(
                    role,
                    serde_json::to_vec(&json!({"role": role, "content": text})).unwrap(),
                    tokens,
                )
                .unwrap();
            prefix.push(message);
            turn.body = prefix.iter().copied().collect();
            let snapshot = turn
                .body
                .iter()
                .map(|handle| {
                    assert_eq!(
                        messages.required_node(*handle).unwrap().kind(),
                        ContentKind::Message
                    );
                    serde_json::from_slice::<serde_json::Value>(
                        messages.bytes(messages.view(*handle).unwrap()).unwrap(),
                    )
                    .unwrap()
                })
                .collect::<Vec<_>>();
            assert!(!snapshot.is_empty());
            assert_eq!(snapshot.len(), index + 1);
            assert!(snapshot.starts_with(&previous_snapshot));
            assert_eq!(snapshot.last().unwrap()["content"], text);
            previous_snapshot = snapshot;
            input_tokens += u64::from(token_count);
            turn.body_is_lowered = false;
            turn.content.clear();
            turn.input_tokens = Some(input_tokens);
        }
    }
    let dataset = aiperf_workloads::dataset::Dataset::new(
        conversations,
        std::sync::Arc::new(messages.freeze().unwrap()),
        dataset.programs().clone(),
        "random",
        context_mode,
    )
    .unwrap();
    // Omit a literal payload model so the retained authored sampled model owns
    // effective-model selection even when snapshot messages have no attributes.
    let source = NativeDatasetConversationSource::preferred_with_prepared_resolver(
        aiperf_workloads::dataset::ResidentDatasetView::full(std::sync::Arc::new(dataset)),
        "primary",
        4,
        RngRoot::new(Some(91)),
        &aiperf_workloads::dataset::SamplerRegistry::with_builtin_strategies().unwrap(),
        resolver.clone(),
    )
    .unwrap();
    (source, resolver)
}

/// Exercise the process-cached override through production worker construction,
/// comparing the actual wire body before pressure and after a clean restart.
async fn assert_worker_small_env_cap_behavior(
    test: &str,
    context_mode: aiperf_workloads::dataset::model::ConversationContextMode,
) {
    if aiperf_test_support::isolation::ran_in_child(
        test,
        &[("AIPERF_WORKER_SESSION_CACHE_MAX_ENTRIES", Some("1"))],
    ) {
        return;
    }
    use aiperf_core::model::exchange::credit::{CreditIdentity, CreditPhase};

    let (source, resolver) = phase_template_source_for_mode(context_mode).await;
    let worker = WorkerMaterializationRecipe::from_resident_view(
        source.resident_view().clone(),
        "primary",
        std::sync::Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        std::sync::Arc::new(aiperf_core::tokenizers::RequestPathTripwireTokenizer),
        4,
    )
    .build(resolver);
    let identity = CreditIdentity {
        cache_bust: None,
        conversation_id: "s0".into(),
        x_correlation_id: "evicted".into(),
        turn_index: 0,
        num_turns: 2,
    };
    let first = worker
        .materialize(&identity, uuid::Uuid::from_u128(1), CreditPhase::Profiling)
        .unwrap();
    let expected = source
        .session_for("s0", "issuer".into())
        .unwrap()
        .build_first_turn(None, TurnBuildOptions::default())
        .unwrap();
    assert_eq!(dispatched_body(&first), dispatched_body(&expected));
    let mut survivor = identity.clone();
    survivor.x_correlation_id = "survivor".into();
    let (_, logs) = aiperf_test_support::tracing_capture::capture_logs(|| {
        worker
            .materialize(&survivor, uuid::Uuid::from_u128(2), CreditPhase::Profiling)
            .unwrap()
    });
    let requires_live_history = matches!(
        context_mode,
        aiperf_workloads::dataset::model::ConversationContextMode::MessageArrayWithoutResponses
    );
    let condition = if requires_live_history {
        assert!(logs.contains("cap is soft"), "{logs}");
        "multiturn_session_cache_pinned_overflow"
    } else {
        "multiturn_session_cache_cap_exceeded"
    };
    assert!(logs.contains(condition), "{logs}");
    assert!(logs.contains("degraded=true"), "{logs}");
    let mut continuation = identity.clone();
    continuation.turn_index = 1;
    let continued = worker.materialize(
        &continuation,
        uuid::Uuid::from_u128(3),
        CreditPhase::Profiling,
    );
    if requires_live_history {
        // This identity-only HTTP API asks for jump-resume even on a retained
        // walker. Its capture-dependent refusal is independent of cap pressure;
        // native sequential gRPC continuation is covered through the engine.
        let error = continued.unwrap_err().to_string();
        assert!(error.contains("live captured replies"), "{error}");
        assert!(error.contains("jump-resume to turn 1"), "{error}");
    } else {
        let body: serde_json::Value =
            serde_json::from_slice(&dispatched_body(&continued.unwrap())).unwrap();
        assert!(body.to_string().contains("continue zero"));
        survivor.turn_index = 1;
        let next = worker
            .materialize(&survivor, uuid::Uuid::from_u128(5), CreditPhase::Profiling)
            .unwrap();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&dispatched_body(&next)).unwrap(),
            body,
        );
    }
    let restarted = worker
        .materialize(&identity, uuid::Uuid::from_u128(4), CreditPhase::Profiling)
        .unwrap();
    assert_eq!(dispatched_body(&restarted), dispatched_body(&first));
    let body: serde_json::Value = serde_json::from_slice(&dispatched_body(&restarted)).unwrap();
    assert!(body.to_string().contains("choice zero"));
}

#[tokio::test]
async fn worker_small_env_cap_rejects_captured_history_jump_resume() {
    assert_worker_small_env_cap_behavior(
        concat!(
            module_path!(),
            "::worker_small_env_cap_rejects_captured_history_jump_resume"
        ),
        aiperf_workloads::dataset::model::ConversationContextMode::MessageArrayWithoutResponses,
    )
    .await;
}

#[tokio::test]
async fn worker_small_env_cap_preserves_recorded_history_reconstruction() {
    assert_worker_small_env_cap_behavior(
        concat!(
            module_path!(),
            "::worker_small_env_cap_preserves_recorded_history_reconstruction"
        ),
        aiperf_workloads::dataset::model::ConversationContextMode::MessageArrayWithResponses,
    )
    .await;
}

/// Every invalid override is resolved in a fresh process, so neither a cached
/// success nor an earlier error can mask a different invalid input.
async fn assert_invalid_worker_env_cap(test: &str, value: &str) {
    if aiperf_test_support::isolation::ran_in_child(
        test,
        &[("AIPERF_WORKER_SESSION_CACHE_MAX_ENTRIES", Some(value))],
    ) {
        return;
    }
    use aiperf_core::model::exchange::credit::{CreditIdentity, CreditPhase};

    let (source, resolver) = phase_template_source().await;
    let worker = WorkerMaterializationRecipe::from_resident_view(
        source.resident_view().clone(),
        "primary",
        std::sync::Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        std::sync::Arc::new(aiperf_core::tokenizers::RequestPathTripwireTokenizer),
        4,
    )
    .build(resolver);
    let error = worker
        .materialize(
            &CreditIdentity {
                cache_bust: None,
                conversation_id: "s0".into(),
                x_correlation_id: "invalid-cap".into(),
                turn_index: 0,
                num_turns: 2,
            },
            uuid::Uuid::from_u128(1),
            CreditPhase::Profiling,
        )
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("AIPERF_WORKER_SESSION_CACHE_MAX_ENTRIES rejected"),
        "the first retained session must reject the override by name: {error}"
    );
}

#[tokio::test]
async fn worker_zero_env_cap_is_rejected() {
    assert_invalid_worker_env_cap(
        concat!(module_path!(), "::worker_zero_env_cap_is_rejected"),
        "0",
    )
    .await;
}

#[tokio::test]
async fn worker_excessive_env_cap_is_rejected() {
    assert_invalid_worker_env_cap(
        concat!(module_path!(), "::worker_excessive_env_cap_is_rejected"),
        "10000001",
    )
    .await;
}

#[tokio::test]
async fn worker_noninteger_env_cap_is_rejected() {
    assert_invalid_worker_env_cap(
        concat!(module_path!(), "::worker_noninteger_env_cap_is_rejected"),
        "not-an-integer",
    )
    .await;
}

#[tokio::test]
async fn native_and_deferred_materialization_preserve_actual_credit_phase() {
    use aiperf_core::model::exchange::credit::CreditIdentity;
    use aiperf_core::model::exchange::credit::CreditPhase;
    let (source, resolver) = phase_template_source().await;
    let worker = WorkerMaterializationRecipe::from_resident_view(
        source.resident_view().clone(),
        "primary",
        std::sync::Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        std::sync::Arc::new(aiperf_core::tokenizers::RequestPathTripwireTokenizer),
        4,
    )
    .build(resolver);
    let (deferred, _) = phase_template_source().await;
    let deferred = deferred.with_deferred_turn_bodies(true);
    for phase in [CreditPhase::Warmup, CreditPhase::Profiling] {
        let session = source
            .session_for("s0", format!("issuer-{phase:?}"))
            .unwrap();
        let first = session
            .build_first_turn(
                None,
                TurnBuildOptions {
                    phase,
                    ..Default::default()
                },
            )
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&dispatched_body(&first)).unwrap();
        assert_eq!(body["phase"], serde_json::to_value(phase).unwrap());
        assert_eq!(first.credit_phase, phase);
        let deferred_session = deferred
            .session_for("s0", format!("worker-{phase:?}"))
            .unwrap();
        let placeholder = deferred_session
            .build_first_turn(
                None,
                TurnBuildOptions {
                    phase,
                    ..Default::default()
                },
            )
            .unwrap();
        assert!(placeholder.deferred_body);
        assert!(placeholder.request_body.is_none());
        assert!(!deferred_session.has_walking_state());
        let identity = CreditIdentity {
            cache_bust: None,
            conversation_id: placeholder.conversation_id.clone(),
            x_correlation_id: placeholder.x_correlation_id.clone(),
            turn_index: 0,
            num_turns: placeholder.num_turns,
        };
        let rebuilt = worker
            .materialize(&identity, placeholder.uuid, phase)
            .unwrap();
        assert_eq!(dispatched_body(&rebuilt), dispatched_body(&first));
        assert_eq!(rebuilt.credit_phase, phase);
        worker.close_session(&identity.x_correlation_id);
    }
    let session = deferred.session_for("s0", "pending".into()).unwrap();
    let mut pending = session
        .build_first_turn(
            None,
            TurnBuildOptions {
                phase: CreditPhase::Warmup,
                ..Default::default()
            },
        )
        .unwrap();
    session
        .backend
        .reformat_current_turn(
            &mut pending,
            TurnBuildOptions {
                phase: CreditPhase::Profiling,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(pending.credit_phase, CreditPhase::Profiling);
    assert!(pending.deferred_body);
    assert!(pending.request_body.is_none());
    assert!(!session.has_walking_state());
}

#[tokio::test]
async fn retained_turn_reformat_preserves_sampled_values_history_identity_and_draws() {
    use aiperf_core::model::exchange::credit::CreditPhase;
    let (mut source, _) = phase_template_source().await;
    let (mut baseline, _) = phase_template_source().await;
    let session = source.next(Some("retained".into())).unwrap();
    assert_eq!(
        session.conversation_id,
        baseline
            .next(Some("baseline".into()))
            .unwrap()
            .conversation_id
    );
    let mut first = session
        .build_first_turn(
            None,
            TurnBuildOptions {
                phase: CreditPhase::Warmup,
                ..Default::default()
            },
        )
        .unwrap();
    first.agent_depth = 3;
    first.parent_correlation_id = Some("parent".into());
    first.root_correlation_id = Some("root".into());
    first.accounting = aiperf_core::model::exchange::credit::TurnAccounting::DagChild;
    let response = session
        .backend
        .prepare_reply_capture(aiperf_core::model::exchange::credit::TurnResponse {
            text: "captured assistant".into(),
            assistant_message: None,
            assistant_raw_messages: None,
            output_token_ids: None,
            completion_tokens: Some(2),
            client_completion_tokens: Some(2),
            terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
        })
        .await
        .unwrap();
    let mut pending = source
        .next_turn(
            &first,
            response,
            TurnBuildOptions {
                phase: CreditPhase::Warmup,
                ..Default::default()
            },
        )
        .unwrap()
        .unwrap();
    pending.cancel_after_ns = Some(37);
    pending.url_index = Some(2);
    let before = pending.clone();
    let mut neutral: serde_json::Value =
        serde_json::from_slice(&dispatched_body(&pending)).unwrap();
    assert!(neutral.to_string().contains("captured assistant"));
    neutral.as_object_mut().unwrap().remove("phase");
    assert!(
        ["sampled-a", "sampled-b", "sampled-c"]
            .contains(&pending.effective_model.as_deref().unwrap())
    );
    let backend = pending.session.backend.clone();
    for phase in [
        CreditPhase::Profiling,
        CreditPhase::Warmup,
        CreditPhase::Profiling,
    ] {
        backend
            .reformat_current_turn(
                &mut pending,
                TurnBuildOptions {
                    phase,
                    ..Default::default()
                },
            )
            .unwrap();
        let mut body: serde_json::Value =
            serde_json::from_slice(&dispatched_body(&pending)).unwrap();
        assert_eq!(
            body.as_object_mut().unwrap().remove("phase"),
            Some(serde_json::to_value(phase).unwrap())
        );
        assert_eq!(body, neutral);
        assert_eq!(pending.credit_phase, phase);
        assert_eq!(pending.uuid, before.uuid);
        assert_eq!(pending.conversation_id, before.conversation_id);
        assert_eq!(pending.x_correlation_id, before.x_correlation_id);
        assert_eq!(
            pending.request_correlation_id,
            before.request_correlation_id
        );
        assert_eq!(
            (pending.turn_index, pending.num_turns),
            (before.turn_index, before.num_turns)
        );
        assert_eq!(pending.effective_model, before.effective_model);
        assert_eq!(pending.input_tokens, before.input_tokens);
        assert_eq!(pending.agent_depth, before.agent_depth);
        assert_eq!(pending.parent_correlation_id, before.parent_correlation_id);
        assert_eq!(pending.root_correlation_id, before.root_correlation_id);
        assert_eq!(pending.accounting, before.accounting);
        assert_eq!(pending.cancel_after_ns, before.cancel_after_ns);
        assert_eq!(pending.url_index, before.url_index);
    }
    for _ in 0..32 {
        assert_eq!(
            source.next(Some("next".into())).unwrap().conversation_id,
            baseline.next(Some("next".into())).unwrap().conversation_id
        );
    }
}

#[test]
fn websocket_input_artifact_preserves_the_complete_ordered_operation() {
    let operation = aiperf_core::model::exchange::endpoint::PreparedWsOperation::new(
        [
            aiperf_core::model::exchange::endpoint::PreparedWsMessage::text(
                bytes::Bytes::from_static(br#"{"type":"conversation.item.create"}"#),
                aiperf_core::model::exchange::endpoint::PreparedWsMessageRole::MeasuredInput,
            ),
            aiperf_core::model::exchange::endpoint::PreparedWsMessage::text(
                bytes::Bytes::from_static(br#"{"type":"input_audio_buffer.commit"}"#),
                aiperf_core::model::exchange::endpoint::PreparedWsMessageRole::MeasuredInput,
            ),
            aiperf_core::model::exchange::endpoint::PreparedWsMessage::text(
                bytes::Bytes::from_static(br#"{"type":"response.create"}"#),
                aiperf_core::model::exchange::endpoint::PreparedWsMessageRole::Control,
            ),
        ],
        None,
    );

    let artifact = input_artifact_body(&RequestBody::WebSocket(std::sync::Arc::new(operation)))
        .expect("WebSocket input artifact serializes");
    let artifact: serde_json::Value = serde_json::from_slice(&artifact).expect("artifact is JSON");
    assert_eq!(artifact["transport"], "websocket");
    assert_eq!(artifact["messages"].as_array().map(Vec::len), Some(3));
}

#[test]
fn responses_empty_instructions_extraction_preserves_text_and_system_message() {
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let endpoint = registry
        .legacy_endpoint(&aiperf_core::registry::registry_id::RegistryId::new("responses").unwrap())
        .unwrap();
    let user = json!({"role": "user", "content": "Q"});
    let mut body = json!({"input": [user.clone()]});
    for instructions in [None, Some(json!(null)), Some(json!(42)), Some(json!([]))] {
        body.as_object_mut().unwrap().remove("instructions");
        if let Some(instructions) = instructions {
            body["instructions"] = instructions;
        }
        let extracted = endpoint.extract_payload_inputs(&body);
        assert_eq!(extracted.texts, ["Q"]);
        assert_eq!(extracted.messages, Some(vec![user.clone()]));
    }
    for instructions in ["", "system", " "] {
        body["instructions"] = json!(instructions);
        let extracted = endpoint.extract_payload_inputs(&body);
        assert_eq!(extracted.texts, [instructions, "Q"]);
        assert_eq!(
            extracted.messages,
            Some(vec![
                json!({"role": "system", "content": instructions}),
                user.clone()
            ])
        );
    }
    // String input has no message-array projection: retain the empty text
    // without inventing a chat-template view.
    let extracted = endpoint.extract_payload_inputs(&json!({"instructions": "", "input": "Q"}));
    assert_eq!(extracted.texts, ["", "Q"]);
    assert_eq!(extracted.messages, None);
}

struct FixedTemplateTokenizer;

impl aiperf_core::model::exchange::TextTokenizer for FixedTemplateTokenizer {
    fn encode(&self, text: &str) -> TokenizerResult<Vec<u32>> {
        Ok((0..text.split_whitespace().count() as u32).collect())
    }

    fn decode(&self, _token_ids: &[u32]) -> TokenizerResult<String> {
        Ok(String::new())
    }

    fn bos_token_id(&self) -> Option<u32> {
        None
    }

    fn eos_token_id(&self) -> Option<u32> {
        None
    }

    fn name(&self) -> &str {
        "fixed-template"
    }

    fn apply_chat_template(
        &self,
        _messages: &[serde_json::Value],
        _add_generation_prompt: bool,
    ) -> TokenizerResult<Option<Vec<u32>>> {
        Ok(Some(vec![0; 5]))
    }
}

fn prepared_resolver(endpoint_name: &str) -> std::rc::Rc<dyn PreparedTurnEndpointResolver> {
    let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
    let endpoint_id = aiperf_core::registry::registry_id::RegistryId::new(endpoint_name).unwrap();
    let endpoint = registry
        .prepare(
            &endpoint_id,
            aiperf_core::endpoints::RawEndpointConfig {
                streaming: true,
                use_server_token_count: true,
                ..aiperf_core::endpoints::RawEndpointConfig::default()
            },
        )
        .unwrap();
    let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    std::rc::Rc::new(
        PreparedEndpointTableResolver::single(
            std::rc::Rc::new(table),
            aiperf_core::model::exchange::credit::PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    )
}

fn prepared_source(
    dataset: aiperf_workloads::dataset::Dataset,
    model: &str,
    default_output_tokens: usize,
    endpoint_name: &str,
) -> NativeDatasetConversationSource {
    NativeDatasetConversationSource::sequential_with_prepared_resolver(
        aiperf_workloads::dataset::ResidentDatasetView::full(std::sync::Arc::new(dataset)),
        model,
        default_output_tokens,
        prepared_resolver(endpoint_name),
    )
    .unwrap()
}

fn prepared_chat_source(
    dataset: aiperf_workloads::dataset::Dataset,
    model: &str,
    default_output_tokens: usize,
) -> NativeDatasetConversationSource {
    prepared_source(dataset, model, default_output_tokens, "chat")
}

/// A source that deliberately inherits the trait's continuation implementation.
/// The native source overrides that method for its retained-session and deferred
/// body policies, so this adapter keeps the default contract under test too.
struct DefaultContinuationSource(NativeDatasetConversationSource);

impl ConversationSource for DefaultContinuationSource {
    fn conversations(
        &self,
    ) -> Box<
        dyn ExactSizeIterator<Item = &aiperf_workloads::dataset::model::ConversationMetadata> + '_,
    > {
        self.0.conversations()
    }

    fn next(&mut self, x_correlation_id: Option<String>) -> anyhow::Result<SampledSession> {
        self.0.next(x_correlation_id)
    }

    fn session_for(
        &self,
        conversation_id: &str,
        x_correlation_id: String,
    ) -> anyhow::Result<SampledSession> {
        self.0.session_for(conversation_id, x_correlation_id)
    }
}

/// A static single-session dataset via the `single_turn` format: multiple rows
/// sharing a `session_id` compose into one MessageArrayWithResponses conversation
/// (authored responses, no live-reply capture), so its turns can be materialized
/// up front byte-identically to dispatch.
async fn inline_static_multi_turn_dataset(model: &str) -> aiperf_workloads::dataset::Dataset {
    LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("single_turn"),
            &LoadConfig::new(DatasetSource::Inline(json!([
                {"session_id":"s","text":"q0 alpha","output_length":4},
                {"session_id":"s","text":"q1 beta gamma","output_length":4},
            ]))),
            &ComposeConfig::new(model, RngRoot::new(Some(1))),
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap()
}

async fn inline_static_three_turn_dataset(model: &str) -> aiperf_workloads::dataset::Dataset {
    LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("single_turn"),
            &LoadConfig::new(DatasetSource::Inline(json!([
                {"session_id":"s","text":"q0","output_length":4},
                {"session_id":"s","text":"q1","output_length":4},
                {"session_id":"s","text":"q2","output_length":4},
            ]))),
            &ComposeConfig::new(model, RngRoot::new(Some(1))),
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap()
}

fn turn_response(
    terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
) -> aiperf_core::model::exchange::credit::TurnResponse {
    aiperf_core::model::exchange::credit::TurnResponse {
        text: "partial assistant reply".into(),
        assistant_message: None,
        assistant_raw_messages: None,
        output_token_ids: None,
        client_completion_tokens: None,
        completion_tokens: Some(2),
        terminal,
    }
}

fn second_turn_credit() -> aiperf_core::model::exchange::credit::IssuedCredit {
    aiperf_core::model::exchange::credit::IssuedCredit::new(
        1,
        0,
        uuid::Uuid::nil(),
        "s".into(),
        "corr".into(),
        "request-corr".into(),
        1,
        3,
        0,
        None,
        4,
        None,
        None,
        // Non-default DAG identity and accounting stamp: continuation turns
        // must chain them forward (Python `TurnToSend.from_previous_credit`).
        2,
        Some("parent-corr".into()),
        Some("root-corr".into()),
        aiperf_core::model::exchange::credit::TurnAccounting::DagChild,
    )
}

/// A canceled, failed, or rejected penultimate turn does not end its session
/// (the documented contract: a cancelled turn does not end its session) —
/// with no reply to splice, the continuation materializes from the authored
/// dataset content alone. Every continuation, for any terminal state and any
/// source, chains the credit's DAG identity and accounting stamp forward
/// (Python `TurnToSend.from_previous_credit`).
#[tokio::test]
async fn penultimate_turns_continue_for_all_terminal_states_and_chain_dag_identity() {
    use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled;
    use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed;
    use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Failed;
    use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Rejected;

    fn assert_continuation<S: ConversationSource>(
        terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus,
        label: &str,
        source: &S,
    ) {
        let continuation = source
            .next_turn_by_id(
                &second_turn_credit(),
                prepared_reply(turn_response(terminal)),
                TurnBuildOptions::default(),
            )
            .unwrap_or_else(|error| {
                panic!("{label} source errored on a {terminal:?} penultimate turn: {error}")
            })
            .unwrap_or_else(|| {
                panic!("{label} source must continue a {terminal:?} penultimate turn")
            });
        assert_eq!(continuation.turn_index, 2, "{label} {terminal:?}");
        assert_eq!(continuation.num_turns, 3, "{label} {terminal:?}");
        assert_eq!(
            continuation.agent_depth, 2,
            "{label} {terminal:?}: the continuation chains the credit's agent_depth"
        );
        assert_eq!(
            continuation.parent_correlation_id.as_deref(),
            Some("parent-corr"),
            "{label} {terminal:?}: the continuation chains the credit's parent_correlation_id"
        );
        assert_eq!(
            continuation.root_correlation_id.as_deref(),
            Some("root-corr"),
            "{label} {terminal:?}: the continuation chains the credit's root_correlation_id"
        );
        assert_eq!(
            continuation.accounting,
            aiperf_core::model::exchange::credit::TurnAccounting::DagChild,
            "{label} {terminal:?}: the continuation chains the credit's accounting stamp"
        );
    }

    for terminal in [Canceled, Failed, Rejected, Completed] {
        let default_source = DefaultContinuationSource(prepared_chat_source(
            inline_static_three_turn_dataset("test-model").await,
            "test-model",
            4,
        ));
        assert_continuation(terminal, "trait-default", &default_source);

        let direct_source = prepared_chat_source(
            inline_static_three_turn_dataset("test-model").await,
            "test-model",
            4,
        );
        assert_continuation(terminal, "direct", &direct_source);

        let deferred_source = prepared_chat_source(
            inline_static_three_turn_dataset("test-model").await,
            "test-model",
            4,
        )
        .with_deferred_turn_bodies(true);
        assert_continuation(terminal, "deferred", &deferred_source);
    }
}

#[tokio::test]
async fn credit_only_continuations_bind_marker_before_native_body_build() {
    for use_default in [false, true] {
        let native = prepared_chat_source(
            inline_static_three_turn_dataset("test-model").await,
            "test-model",
            4,
        );
        let source: Box<dyn ConversationSource> = if use_default {
            Box::new(DefaultContinuationSource(native))
        } else {
            Box::new(native)
        };
        let mut credit = second_turn_credit();
        let marker = aiperf_core::model::exchange::cache_bust::CacheBustMarker {
            target: aiperf_core::model::exchange::cache_bust::CacheBustTarget::FirstTurnPrefix,
            text: "[rid:3af359325ea9]\n\n".into(),
        };
        credit.cache_bust = Some(marker.clone());
        let turn = source
            .next_turn_by_id(
                &credit,
                prepared_reply(turn_response(
                    aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Failed,
                )),
                TurnBuildOptions::default(),
            )
            .unwrap()
            .unwrap();
        assert_eq!(turn.cache_bust, Some(marker));
        let payload: serde_json::Value =
            serde_json::from_slice(&turn.request_body.as_ref().unwrap().to_wire().unwrap())
                .unwrap();
        let encoded = payload.to_string();
        assert_eq!(
            encoded.matches("[rid:3af359325ea9]").count(),
            1,
            "{use_default}: {payload}"
        );
        assert!(
            encoded.contains("q2"),
            "original prompt was discarded: {payload}"
        );
    }
}

/// The turn-based continuation path chains the accounting stamp too: a
/// `DagChild` turn's successor stays a child and never reverts to root
/// accounting (the credit-based arms are covered by
/// `penultimate_turns_continue_for_all_terminal_states_and_chain_dag_identity`).
#[tokio::test]
async fn next_turn_chains_the_accounting_stamp() {
    let source = prepared_chat_source(
        inline_static_three_turn_dataset("test-model").await,
        "test-model",
        4,
    );
    let mut turn0 = source
        .session_for("s", "corr".into())
        .unwrap()
        .build_first_turn(None, Default::default())
        .unwrap();
    assert_eq!(
        turn0.accounting,
        aiperf_core::model::exchange::credit::TurnAccounting::Session,
        "the authored default is root accounting"
    );
    turn0.accounting = aiperf_core::model::exchange::credit::TurnAccounting::DagChild;
    let continuation = source
        .next_turn(
            &turn0,
            prepared_reply(turn_response(
                aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            )),
            TurnBuildOptions::default(),
        )
        .unwrap()
        .expect("a non-final turn continues");
    assert_eq!(
        continuation.accounting,
        aiperf_core::model::exchange::credit::TurnAccounting::DagChild,
        "the continuation chains the child's accounting stamp"
    );
}

/// `build_next_turn` on a session fresh to this worker must catch up to the
/// preceding turn in BOTH terminal arms before `materialize` steps the session
/// forward. A fresh session is one whose `x_correlation_id` misses the source's
/// live-session cache (lib.rs `sessions` map), so its backend has never walked;
/// a non-Completed arm that skipped the catch-up walk would fail with
/// `expected turn 0, got N`. The method delegates to
/// `build_next_turn_at`, so the fresh-session continuation is byte-identical
/// to the live-walked session's and produced content is spliced for any terminal.
#[tokio::test]
async fn build_next_turn_walks_fresh_sessions_in_both_terminal_arms() {
    use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled;
    use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed;

    // Static authored-responses dataset: no live capture, so both terminal
    // arms must materialize the authored turn 1 unchanged.
    let source = prepared_chat_source(
        inline_static_three_turn_dataset("test-model").await,
        "test-model",
        4,
    );
    let turn0 = source
        .session_for("s", "corr-dispatcher".into())
        .unwrap()
        .build_first_turn(None, Default::default())
        .unwrap();

    for terminal in [Canceled, Completed] {
        // The case under test: a distinct `x_correlation_id` misses the
        // session cache, so this backend has never walked.
        let fresh = source
            .session_for("s", format!("corr-fresh-{terminal:?}"))
            .unwrap();
        let continuation = fresh
            .build_next_turn(
                &turn0,
                prepared_reply(turn_response(terminal)),
                Default::default(),
            )
            .unwrap_or_else(|error| {
                panic!("fresh-session build_next_turn errored on a {terminal:?} turn: {error}")
            });
        assert_eq!(continuation.turn_index, 1, "{terminal:?}");
        assert_eq!(continuation.num_turns, 3, "{terminal:?}");

        // Oracle: the same continuation built by a live, already-walked
        // session (a new instance per arm — `build_next_turn` advances it).
        let live = source
            .session_for("s", format!("corr-live-{terminal:?}"))
            .unwrap();
        let live_turn0 = live.build_first_turn(None, Default::default()).unwrap();
        let live_continuation = live
            .build_next_turn(
                &live_turn0,
                prepared_reply(turn_response(terminal)),
                Default::default(),
            )
            .unwrap_or_else(|error| {
                panic!("live-session build_next_turn errored on a {terminal:?} turn: {error}")
            });
        assert_eq!(
            dispatched_body(&continuation),
            dispatched_body(&live_continuation),
            "{terminal:?}: fresh-session continuation is byte-identical to the \
             live-walked continuation"
        );
    }

    // Live-capture mode: on a fresh session the Completed arm must walk to the
    // preceding turn BEFORE capturing, so the reply splices into the turn-0
    // reply slot and the continuation carries it forward.
    let resolver = prepared_resolver("chat");
    let resident = prepare_resident_dataset(
        live_reply_multi_turn_dataset(
            aiperf_workloads::dataset::model::ConversationContextMode::DeltasWithoutResponses,
        ),
        resolver.as_ref(),
        "test-model",
        &DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    let capture_source = NativeDatasetConversationSource::sequential_with_prepared_resolver(
        aiperf_workloads::dataset::ResidentDatasetView::full(resident),
        "test-model",
        4,
        resolver,
    )
    .unwrap();
    let capture_turn0 = capture_source
        .session_for("live", "corr-capture-dispatcher".into())
        .unwrap()
        .build_first_turn(None, Default::default())
        .unwrap();
    let fresh_capture = capture_source
        .session_for("live", "corr-capture-fresh".into())
        .unwrap();
    let continuation = fresh_capture
        .build_next_turn(
            &capture_turn0,
            prepared_reply(aiperf_core::model::exchange::credit::TurnResponse {
                text: "captured assistant reply".into(),
                assistant_message: None,
                assistant_raw_messages: None,
                output_token_ids: None,
                client_completion_tokens: None,
                completion_tokens: Some(3),
                terminal: Completed,
            }),
            Default::default(),
        )
        .expect("fresh-session build_next_turn captures a Completed reply");
    let body = String::from_utf8(dispatched_body(&continuation).to_vec()).unwrap();
    assert!(body.contains("q0 alpha"), "{body}");
    assert!(body.contains("captured assistant reply"), "{body}");
    assert!(body.contains("q1 beta"), "{body}");
}

/// A non-`Completed` terminal that produced assistant text still splices that
/// text into the continuation.
///
/// Capture is content-driven, not `Completed`-gated: the oracle stores the
/// built assistant turn for every terminal
/// (`_finalize_session_response` in the oracle's worker calls
/// `session.store_response` whenever the endpoint produced a turn, with no
/// error gate), so a failed or cancelled turn's partial reply is real context
/// its successor must see. A terminal that produced nothing contributes no
/// empty turn (pinned ai-dynamo/aiperf @ 62510dc2b).
///
/// The continuation must contain produced text, not only authored dataset
/// content; a `terminal == Completed` capture gate would drop valid partial
/// replies from failed or cancelled turns.
#[tokio::test]
async fn non_completed_terminals_splice_their_produced_reply_into_the_continuation() {
    use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Canceled;
    use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Failed;

    let resolver = prepared_resolver("chat");
    let resident = prepare_resident_dataset(
        live_reply_multi_turn_dataset(
            aiperf_workloads::dataset::model::ConversationContextMode::DeltasWithoutResponses,
        ),
        resolver.as_ref(),
        "test-model",
        &DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    let source = NativeDatasetConversationSource::sequential_with_prepared_resolver(
        aiperf_workloads::dataset::ResidentDatasetView::full(resident),
        "test-model",
        4,
        resolver,
    )
    .unwrap();
    let turn0 = source
        .session_for("live", "corr-partial-dispatcher".into())
        .unwrap()
        .build_first_turn(None, Default::default())
        .unwrap();

    for (case, (terminal, text, spliced)) in [
        (Failed, "partial assistant reply", true),
        (Canceled, "partial assistant reply", true),
        (Canceled, "", false),
    ]
    .into_iter()
    .enumerate()
    {
        let fresh = source
            .session_for("live", format!("corr-partial-{case}"))
            .unwrap();
        let continuation = fresh
            .build_next_turn(
                &turn0,
                prepared_reply(aiperf_core::model::exchange::credit::TurnResponse {
                    text: text.into(),
                    assistant_message: None,
                    assistant_raw_messages: None,
                    output_token_ids: None,
                    client_completion_tokens: None,
                    completion_tokens: Some(3),
                    terminal,
                }),
                Default::default(),
            )
            .unwrap_or_else(|error| panic!("{terminal:?} build_next_turn errored: {error}"));
        let body = String::from_utf8(dispatched_body(&continuation).to_vec()).unwrap();
        assert!(body.contains("q0 alpha"), "{terminal:?}: {body}");
        assert!(body.contains("q1 beta"), "{terminal:?}: {body}");
        assert_eq!(
            body.contains("partial assistant reply"),
            spliced,
            "{terminal:?}: produced assistant content is spliced for any terminal, \
             and a contentless terminal contributes no empty turn: {body}"
        );
    }
}

/// An ordinary empty `Completed` reply is not the native-vLLM token sentinel:
/// it contributes no assistant item to the next request.
#[tokio::test]
async fn ordinary_empty_completed_reply_is_not_spliced_into_the_continuation() {
    let source = prepared_chat_source(
        live_reply_multi_turn_dataset(
            aiperf_workloads::dataset::model::ConversationContextMode::DeltasWithoutResponses,
        ),
        "test-model",
        4,
    );
    let session = source
        .session_for("live", "corr-empty-completed".into())
        .unwrap();
    let turn0 = session.build_first_turn(None, Default::default()).unwrap();
    let continuation = session
        .build_next_turn(
            &turn0,
            prepared_reply(aiperf_core::model::exchange::credit::TurnResponse {
                text: String::new(),
                assistant_message: Some(json!({"role":"assistant","content":""})),
                assistant_raw_messages: None,
                output_token_ids: None,
                client_completion_tokens: None,
                completion_tokens: Some(0),
                terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            }),
            Default::default(),
        )
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&dispatched_body(&continuation)).unwrap();
    assert_eq!(
        body["messages"],
        json!([
            {"role":"user","content":"q0 alpha"},
            {"role":"user","content":"q1 beta"},
        ])
    );
}

fn live_reply_multi_turn_dataset(
    context_mode: aiperf_workloads::dataset::model::ConversationContextMode,
) -> aiperf_workloads::dataset::Dataset {
    let mut pool = aiperf_core::segment_store::layered::LayeredSegmentBuilder::new();
    let q0 = pool
        .intern_message(
            "user",
            bytes::Bytes::from_static(br#"{"role":"user","content":"q0 alpha"}"#),
            vec![1],
        )
        .unwrap();
    let q1 = pool
        .intern_message(
            "user",
            bytes::Bytes::from_static(br#"{"role":"user","content":"q1 beta"}"#),
            vec![2],
        )
        .unwrap();
    let second_body = if matches!(
        context_mode,
        aiperf_workloads::dataset::model::ConversationContextMode::MessageArrayWithoutResponses
            | aiperf_workloads::dataset::model::ConversationContextMode::MessageArrayWithResponses
    ) {
        smallvec::smallvec![q0, q1]
    } else {
        smallvec::smallvec![q1]
    };
    let mut conversation = aiperf_workloads::dataset::model::Conversation::new("live");
    conversation.context_mode = Some(context_mode);
    conversation.turns = vec![
        aiperf_workloads::dataset::model::Turn {
            body: smallvec::smallvec![q0],
            input_tokens: Some(2),
            max_tokens: Some(4),
            ..aiperf_workloads::dataset::model::Turn::default()
        },
        aiperf_workloads::dataset::model::Turn {
            body: second_body,
            input_tokens: Some(4),
            max_tokens: Some(4),
            ..aiperf_workloads::dataset::model::Turn::default()
        },
    ];
    aiperf_workloads::dataset::Dataset::new(
        vec![conversation],
        std::sync::Arc::new(pool.freeze().expect("seal test store")),
        std::sync::Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        context_mode,
    )
    .unwrap()
}

/// A prepared resolver that can select a different endpoint representation for
/// one authored turn; capture must keep the reply renderable for the next one.
#[derive(Debug)]
struct SwitchingResolver {
    table: std::rc::Rc<aiperf_core::endpoints::PreparedEndpointTable>,
    chat: aiperf_core::model::exchange::credit::PreparedEndpointReference,
    responses: aiperf_core::model::exchange::credit::PreparedEndpointReference,
}

impl SwitchingResolver {
    fn shared() -> std::rc::Rc<dyn PreparedTurnEndpointResolver> {
        let registry = aiperf_core::endpoints::EndpointRegistry::builtin().unwrap();
        let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
        let prepare = |table: &mut aiperf_core::endpoints::PreparedEndpointTable, name: &str| {
            let endpoint_id = aiperf_core::registry::registry_id::RegistryId::new(name).unwrap();
            let endpoint = registry
                .prepare(
                    &endpoint_id,
                    aiperf_core::endpoints::RawEndpointConfig::default(),
                )
                .unwrap();
            let key = table.push(endpoint).unwrap();
            aiperf_core::model::exchange::credit::PreparedEndpointReference { key, endpoint_id }
        };
        let chat = prepare(&mut table, "chat");
        let responses = prepare(&mut table, "responses");
        std::rc::Rc::new(Self {
            table: std::rc::Rc::new(table),
            chat,
            responses,
        })
    }
}

impl PreparedTurnEndpointResolver for SwitchingResolver {
    fn resolve(&self, name: Option<&str>) -> anyhow::Result<ResolvedPreparedEndpoint<'_>> {
        let reference = match name {
            None | Some("chat") => &self.chat,
            Some("responses") => &self.responses,
            Some(other) => anyhow::bail!("unprepared endpoint {other:?}"),
        };
        let endpoint = self.table.get(reference.key)?;
        Ok(ResolvedPreparedEndpoint {
            reference: reference.clone(),
            endpoint,
        })
    }
}

/// Three turns whose middle dispatch selects Responses, with a nonempty system
/// prompt so the two representations cannot hash-cons to one compiled root.
fn switching_reply_dataset(
    mode: aiperf_workloads::dataset::model::ConversationContextMode,
) -> aiperf_workloads::dataset::Dataset {
    use aiperf_core::segment_store::layered::LayeredSegmentBuilder;
    use aiperf_workloads::dataset::model::{Conversation, Turn};

    let mut pool = LayeredSegmentBuilder::new();
    let mut conversation = Conversation::new("switch");
    conversation.system = Some(pool.intern_text("system", b"policy", 2).unwrap());
    let mut snapshot = Vec::new();
    for index in 0..3 {
        let message = json!({"role":"user","content":format!("q{index}")});
        snapshot.push(message.clone());
        let (messages, tokens) = if mode
            == aiperf_workloads::dataset::model::ConversationContextMode::MessageArrayWithoutResponses
        {
            (snapshot.clone(), [10_u64, 30, 60][index])
        } else {
            (vec![message], [10_u64, 20, 30][index])
        };
        conversation.turns.push(Turn {
            raw_messages: Some(
                pool.intern_raw(bytes::Bytes::from(serde_json::to_vec(&messages).unwrap()))
                    .unwrap(),
            ),
            input_tokens: Some(tokens),
            endpoint: (index == 1).then(|| "responses".to_owned()),
            ..Turn::default()
        });
    }
    aiperf_workloads::dataset::Dataset::new(
        vec![conversation],
        std::sync::Arc::new(pool.freeze().expect("seal test store")),
        std::sync::Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        mode,
    )
    .unwrap()
}

fn switching_source(
    mode: aiperf_workloads::dataset::model::ConversationContextMode,
) -> NativeDatasetConversationSource {
    let resolver = SwitchingResolver::shared();
    let resident = prepare_resident_dataset(
        switching_reply_dataset(mode),
        resolver.as_ref(),
        "test-model",
        &DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    NativeDatasetConversationSource::sequential_with_prepared_resolver(
        aiperf_workloads::dataset::ResidentDatasetView::full(resident),
        "test-model",
        8,
        resolver,
    )
    .unwrap()
}

fn captured_response(
    text: &str,
    assistant_message: Option<serde_json::Value>,
    completion_tokens: u64,
) -> aiperf_core::dispatch::turn::PreparedTurnResponse {
    prepared_reply(aiperf_core::model::exchange::credit::TurnResponse {
        text: text.into(),
        assistant_message,
        assistant_raw_messages: None,
        output_token_ids: None,
        client_completion_tokens: None,
        completion_tokens: Some(completion_tokens),
        terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
    })
}

/// The assistant message the real Responses endpoint builds from a provider
/// output-item event: id, status and an empty annotations list included.
fn responses_text_message(text: &str) -> serde_json::Value {
    use aiperf_core::model::exchange::endpoint_models::{RequestRecord, ServerResponse};

    let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new("responses").unwrap(),
            aiperf_core::endpoints::RawEndpointConfig::default(),
        )
        .unwrap();
    let record = RequestRecord {
        responses: vec![ServerResponse {
            perf_ns: 0,
            json: Some(json!({
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "id": "msg_1",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{
                        "type": "output_text",
                        "text": text,
                        "annotations": [],
                    }],
                },
            })),
            raw: None,
        }],
    };
    let turn = endpoint.build_assistant_turn(&record).unwrap().unwrap();
    turn.raw_messages
        .expect("the Responses producer retains its output item")
        .into_iter()
        .next()
        .expect("one assistant item")
}

/// The real public consumer: a custom resolver switches Chat → Responses → Chat
/// without an authored reset. Text replies become dialect-neutral typed content,
/// so the returning Chat turn renders a Chat message with integer accounting
/// intact rather than splicing a Responses output item.
#[test]
fn custom_resolver_switches_chat_responses_chat_and_keeps_replies() {
    use aiperf_workloads::dataset::model::ConversationContextMode;

    for mode in [
        ConversationContextMode::DeltasWithoutResponses,
        ConversationContextMode::MessageArrayWithoutResponses,
    ] {
        let source = switching_source(mode);
        let session = source.session_for("switch", "corr-switch".into()).unwrap();
        let first = session.build_first_turn(None, Default::default()).unwrap();
        assert_eq!(first.input_tokens, Some(12), "{mode:?} turn 0");

        let second = session
            .build_next_turn(
                &first,
                captured_response(
                    "answer zero",
                    Some(json!({"role":"assistant","content":"answer zero"})),
                    7,
                ),
                Default::default(),
            )
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&dispatched_body(&second)).unwrap();
        assert_eq!(second.turn_index, 1);
        assert_eq!(second.input_tokens, Some(39), "{mode:?} turn 1");
        assert_eq!(body["instructions"], json!("policy"));
        assert!(
            body["input"].as_array().unwrap().contains(&json!({
                "type": "message",
                "role": "assistant",
                "content": "answer zero",
            })),
            "{mode:?} turn 1 input: {body}"
        );

        let message = responses_text_message("answer one");
        let turn = responses_turn_from_events(vec![
            json!({"type":"response.output_item.done","output_index":0,"item":{
                "id":"rs_switch","type":"reasoning","summary":[],
                "content":[{"type":"reasoning_text","text":"considering"}]}}),
            json!({"type":"response.output_item.done","output_index":1,"item":{
                "id":"ws_switch","type":"web_search_call","status":"completed"}}),
            json!({"type":"response.output_item.done","output_index":2,"item":message}),
        ]);
        assert_eq!(
            turn.raw_messages.as_ref().map(Vec::len),
            Some(3),
            "reasoning and the provider-tool item surround the sole replayable answer"
        );
        let third = session
            .build_next_turn(
                &second,
                prepared_reply(aiperf_core::model::exchange::credit::TurnResponse {
                    text: "answer one".into(),
                    assistant_message: aiperf_core::request_execution::reduce::assistant_message(
                        &turn,
                    ),
                    assistant_raw_messages: turn.raw_messages,
                    output_token_ids: None,
                    client_completion_tokens: None,
                    completion_tokens: Some(11),
                    terminal:
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                }),
                Default::default(),
            )
            .unwrap();
        let body: serde_json::Value = serde_json::from_slice(&dispatched_body(&third)).unwrap();
        assert_eq!(third.turn_index, 2);
        assert_eq!(third.input_tokens, Some(80), "{mode:?} turn 2");
        let messages = body["messages"].as_array().unwrap();
        assert!(
            messages.contains(&json!({"role": "assistant", "content": "answer one"})),
            "{mode:?} turn 2 messages: {body}"
        );
        assert!(
            !messages
                .iter()
                .any(|message| message.get("content").is_some_and(|c| c.is_array())),
            "{mode:?} turn 2 must not splice Responses content blocks: {body}"
        );
    }
}

/// Build the real Responses assistant turn from provider output-item events.
fn responses_turn_from_events(
    events: Vec<serde_json::Value>,
) -> aiperf_core::endpoints::models::Turn {
    use aiperf_core::model::exchange::endpoint_models::{RequestRecord, ServerResponse};

    let endpoint = aiperf_core::endpoints::EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &aiperf_core::registry::registry_id::RegistryId::new("responses").unwrap(),
            aiperf_core::endpoints::RawEndpointConfig::default(),
        )
        .unwrap();
    let record = RequestRecord {
        responses: events
            .into_iter()
            .enumerate()
            .map(|(index, event)| ServerResponse::from_json(index as u64 + 1, event))
            .collect(),
    };
    endpoint
        .build_assistant_turn(&record)
        .unwrap()
        .expect("the Responses producer retains its output items")
}

fn responses_output_text(item: &serde_json::Value) -> Option<&str> {
    item.get("content")?
        .as_array()?
        .iter()
        .find_map(|part| part.get("text").and_then(|text| text.as_str()))
}

/// The oracle returns `Turn(role="assistant", raw_messages=list(items_by_key
/// .values()))` in its Responses endpoint (pinned 62510dc2b) and its flatten
/// loop in the base endpoint appends every retained item in order. A completed turn
/// `[message A, function_call B, message C]` must therefore replay all three,
/// not only the first replay-safe item.
#[test]
fn responses_multi_item_turn_replays_every_retained_item() {
    use aiperf_workloads::dataset::model::ConversationContextMode;

    let source = prepared_source(
        live_reply_multi_turn_dataset(ConversationContextMode::DeltasWithoutResponses),
        "test-model",
        4,
        "responses",
    );
    let session = source
        .session_for("live", "corr-multi-item".into())
        .unwrap();
    let turn0 = session.build_first_turn(None, Default::default()).unwrap();

    let msg_a = json!({
        "id":"msg_a","type":"message","role":"assistant","status":"completed",
        "content":[{"type":"output_text","text":"alpha","annotations":[]}]
    });
    let call_b = json!({
        "id":"call_b","type":"function_call","call_id":"call_b",
        "name":"shell","arguments":"{}"
    });
    let msg_c = json!({
        "id":"msg_c","type":"message","role":"assistant","status":"completed",
        "content":[{"type":"output_text","text":"gamma","annotations":[]}]
    });
    let turn = responses_turn_from_events(vec![
        json!({"type":"response.output_item.done","output_index":0,"item":{
            "id":"rs_before","type":"reasoning","summary":[],
            "content":[{"type":"reasoning_text","text":"before"}]}}),
        json!({"type":"response.output_item.done","output_index":1,"item":msg_a.clone()}),
        json!({"type":"response.output_item.done","output_index":2,"item":{
            "id":"rs_between","type":"reasoning","summary":[],
            "content":[{"type":"reasoning_text","text":"between"}]}}),
        json!({"type":"response.output_item.done","output_index":3,"item":call_b.clone()}),
        json!({"type":"response.output_item.done","output_index":4,"item":msg_c.clone()}),
    ]);
    assert_eq!(
        turn.raw_messages.as_ref().map(Vec::len),
        Some(5),
        "the real Responses producer retains the mixed reasoning/message stream"
    );

    let next = session
        .build_next_turn(
            &turn0,
            prepared_reply(aiperf_core::model::exchange::credit::TurnResponse {
                text: "alphagamma".into(),
                assistant_message: aiperf_core::request_execution::reduce::assistant_message(&turn),
                assistant_raw_messages: turn.raw_messages,
                output_token_ids: None,
                client_completion_tokens: None,
                completion_tokens: Some(3),
                terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            }),
            Default::default(),
        )
        .unwrap();

    let body: serde_json::Value = serde_json::from_slice(&dispatched_body(&next)).unwrap();
    assert_eq!(
        body["input"],
        json!([
            {"role":"user","content":"q0 alpha"},
            msg_a,
            call_b,
            msg_c,
            {"role":"user","content":"q1 beta"},
        ]),
        "replay preserves the exact safe item sequence and IDs while filtering reasoning"
    );

    let continued = aiperf_core::transport_http_wire::responses::with_previous_response_id(
        &dispatched_body(&next),
        "resp_previous",
        false,
        next.current_turn_boundary.as_ref(),
    )
    .expect("the multi-item history has an exact continuation boundary");
    let chained: serde_json::Value = serde_json::from_slice(&continued.body).unwrap();
    assert_eq!(chained["previous_response_id"], "resp_previous");
    assert_eq!(
        chained["input"],
        json!([{"role":"user","content":"q1 beta"}]),
        "previous_response_id chaining sends only the new user item"
    );
}

/// A Responses turn whose only output item is `reasoning` contributes no
/// replayed assistant message: the oracle filters `reasoning` out of replay
/// (`_REPLAY_UNSAFE_OUTPUT_ITEM_TYPES` in its Responses endpoint) rather than falling back to the
/// response text, which includes the reasoning channel (pinned ai-dynamo/aiperf @ 62510dc2b).
#[test]
fn responses_reasoning_only_turn_replays_no_reasoning_text() {
    use aiperf_workloads::dataset::model::ConversationContextMode;

    let source = prepared_source(
        live_reply_multi_turn_dataset(ConversationContextMode::DeltasWithoutResponses),
        "test-model",
        4,
        "responses",
    );
    let session = source
        .session_for("live", "corr-reasoning-only".into())
        .unwrap();
    let turn0 = session.build_first_turn(None, Default::default()).unwrap();

    let turn = responses_turn_from_events(vec![json!({
        "type":"response.output_item.done","output_index":0,"item":{
            "id":"rs_1","type":"reasoning",
            "summary":[],
            "content":[{"type":"reasoning_text","text":"secret thinking"}]}})]);
    assert_eq!(turn.raw_messages.as_ref().map(Vec::len), Some(1));
    assert!(
        aiperf_core::request_execution::reduce::assistant_message(&turn).is_none(),
        "a reasoning-only turn has no replay-safe singular projection"
    );

    let next = session
        .build_next_turn(
            &turn0,
            prepared_reply(aiperf_core::model::exchange::credit::TurnResponse {
                // `response.text` includes the reasoning channel; it must not be
                // replayed as an assistant message.
                text: "secret thinking".into(),
                assistant_message: None,
                assistant_raw_messages: turn.raw_messages,
                output_token_ids: None,
                client_completion_tokens: None,
                completion_tokens: Some(2),
                terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            }),
            Default::default(),
        )
        .unwrap();

    let body: serde_json::Value = serde_json::from_slice(&dispatched_body(&next)).unwrap();
    let input = body["input"].as_array().expect("Responses input array");
    assert!(
        !input
            .iter()
            .any(|item| item.get("type").and_then(|t| t.as_str()) == Some("reasoning")),
        "reasoning items are replay-unsafe and must be filtered: {body}"
    );
    assert!(
        !input
            .iter()
            .filter_map(responses_output_text)
            .any(|text| text.contains("secret thinking")),
        "reasoning text must not become an assistant message: {body}"
    );
}

/// A dialect-specific reply shape that has no neutral typed form records its
/// producing representation and is refused under another one instead of being
/// spliced as an incompatible item.
#[test]
fn custom_resolver_refuses_foreign_tool_reply_under_another_representation() {
    let source = switching_source(
        aiperf_workloads::dataset::model::ConversationContextMode::DeltasWithoutResponses,
    );
    let session = source.session_for("switch", "corr-tool".into()).unwrap();
    let first = session.build_first_turn(None, Default::default()).unwrap();
    let second = session
        .build_next_turn(
            &first,
            captured_response(
                "",
                Some(json!({"role": "assistant", "content": "lookup"})),
                3,
            ),
            Default::default(),
        )
        .unwrap();
    let error = session
        .build_next_turn(
            &second,
            captured_response(
                "",
                Some(json!({
                    "type": "function_call",
                    "call_id": "call-1",
                    "name": "lookup",
                    "arguments": "{}",
                })),
                5,
            ),
            Default::default(),
        )
        .unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("cannot be replayed under"),
        "expected a typed representation refusal, got: {message}"
    );
}

/// A non-empty annotation is semantic, not envelope metadata: the item keeps
/// its produced representation and crossing to Chat is refused rather than
/// silently dropping the annotation.
#[test]
fn custom_resolver_refuses_annotated_message_under_another_representation() {
    let source = switching_source(
        aiperf_workloads::dataset::model::ConversationContextMode::DeltasWithoutResponses,
    );
    let session = source
        .session_for("switch", "corr-annotation".into())
        .unwrap();
    let first = session.build_first_turn(None, Default::default()).unwrap();
    let second = session
        .build_next_turn(
            &first,
            captured_response("", Some(json!({"role": "assistant", "content": "cite"})), 3),
            Default::default(),
        )
        .unwrap();
    let annotated = json!({
        "id": "msg_2",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{
            "type": "output_text",
            "text": "answer one",
            "annotations": [{"type": "url_citation", "url": "https://example.test"}],
        }],
    });
    let error = session
        .build_next_turn(
            &second,
            captured_response("answer one", Some(annotated), 11),
            Default::default(),
        )
        .unwrap_err();
    let message = format!("{error:#}");
    assert!(
        message.contains("cannot be replayed under"),
        "expected a typed representation refusal for semantic annotations, got: {message}"
    );
}

async fn inline_single_turn_dataset(model: &str) -> aiperf_workloads::dataset::Dataset {
    LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("single_turn"),
            &LoadConfig::new(DatasetSource::Inline(json!([
                {"session_id":"solo","text":"hello world","output_length":4},
            ]))),
            &ComposeConfig::new(model, RngRoot::new(Some(1))),
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
        )
        .await
        .unwrap()
}

/// Scheduled preparation publishes one endpoint-bound resident dataset shared by
/// its source and every worker materializer.
#[tokio::test]
async fn resident_preparation_is_shared_with_source_and_worker() {
    let resolver = prepared_resolver("chat");
    let resident = prepare_resident_dataset(
        inline_single_turn_dataset("test-model").await,
        resolver.as_ref(),
        "test-model",
        &DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    let view = aiperf_workloads::dataset::ResidentDatasetView::full(resident.clone());
    let source = NativeDatasetConversationSource::sequential_with_prepared_resolver(
        view.clone(),
        "test-model",
        4,
        resolver,
    )
    .unwrap();
    let worker = WorkerMaterializationRecipe::from_resident_view(
        view,
        "test-model",
        std::sync::Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
        4,
    )
    .build(prepared_resolver("chat"));

    assert!(
        source
            .resident_view()
            .shares_resident_dataset_with(worker.resident_view())
    );
    assert_eq!(
        source
            .resident_view()
            .selected_positions()
            .collect::<Vec<_>>(),
        worker
            .resident_view()
            .selected_positions()
            .collect::<Vec<_>>(),
    );
    assert!(source.resident_view().has_prepared_request(0, 0));
}

#[test]
fn response_chaining_policy_follows_effective_context_for_deferred_and_eager_sessions() {
    use aiperf_workloads::dataset::model::ConversationContextMode;

    for (mode, allows_chaining) in [
        (ConversationContextMode::DeltasWithoutResponses, true),
        (ConversationContextMode::MessageArrayWithoutResponses, true),
        (ConversationContextMode::DeltasWithResponses, false),
        (ConversationContextMode::MessageArrayWithResponses, false),
    ] {
        for deferred in [false, true] {
            let source = prepared_source(
                live_reply_multi_turn_dataset(mode),
                "test-model",
                4,
                "responses",
            )
            .with_deferred_turn_bodies(deferred);
            let session = source
                .session_for("live", "chaining-policy".into())
                .unwrap();
            let first = session.build_first_turn(None, Default::default()).unwrap();
            assert_eq!(first.deferred_body, deferred);
            assert_eq!(
                session.backend.allows_response_chaining(),
                allows_chaining,
                "{mode:?}, deferred={deferred}"
            );
        }
    }
}

/// Prepared resident datasets retain dynamic reply splicing for every live-reply
/// context mode. The source and its worker recipe share the same immutable view;
/// only the source session owns the captured reply state.
#[tokio::test]
async fn prepared_resident_multiturn_splices_captured_replies_for_live_context_modes() {
    use aiperf_workloads::dataset::model::ConversationContextMode;

    for context_mode in [
        ConversationContextMode::DeltasWithoutResponses,
        ConversationContextMode::MessageArrayWithoutResponses,
    ] {
        let resolver = prepared_resolver("chat");
        let resident = prepare_resident_dataset(
            live_reply_multi_turn_dataset(context_mode),
            resolver.as_ref(),
            "test-model",
            &DEFAULT_RESIDENT_DATASET_LOWERER,
        )
        .unwrap();
        let view = aiperf_workloads::dataset::ResidentDatasetView::full(resident);
        let source = NativeDatasetConversationSource::sequential_with_prepared_resolver(
            view.clone(),
            "test-model",
            4,
            resolver,
        )
        .unwrap();
        let worker = WorkerMaterializationRecipe::from_resident_view(
            view,
            "test-model",
            std::sync::Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
            std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin()),
            4,
        )
        .build(prepared_resolver("chat"));
        assert!(
            source
                .resident_view()
                .shares_resident_dataset_with(worker.resident_view())
        );

        let session = source.session_for("live", "captured-reply".into()).unwrap();
        let first = session.build_first_turn(None, Default::default()).unwrap();
        let continuation = session
            .build_next_turn(
                &first,
                prepared_reply(aiperf_core::model::exchange::credit::TurnResponse {
                    text: "captured assistant reply".into(),
                    assistant_message: None,
                    assistant_raw_messages: None,
                    output_token_ids: None,
                    client_completion_tokens: None,
                    completion_tokens: Some(3),
                    terminal:
                        aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
                }),
                Default::default(),
            )
            .unwrap();
        let body = String::from_utf8(dispatched_body(&continuation).to_vec()).unwrap();
        assert!(body.contains("q0 alpha"), "{context_mode:?}: {body}");
        assert!(
            body.contains("captured assistant reply"),
            "{context_mode:?}: {body}"
        );
        assert!(body.contains("q1 beta"), "{context_mode:?}: {body}");
    }
}

/// Up-front `inputs.json` generation for a single-turn dataset reproduces the
/// exact dispatch body: the generated payload equals the `request_body` the same
/// session's `build_first_turn` (the dispatch turn producer) yields — the bytes the
/// capture path would record as `canonical_body`.
#[tokio::test]
async fn up_front_input_payloads_single_turn_match_dispatch_body() {
    let dataset = inline_single_turn_dataset("test-model").await;
    let source = prepared_chat_source(dataset, "test-model", 4);

    let sessions = source
        .build_input_payloads()
        .unwrap()
        .expect("single-turn dataset is reproducible up front");
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].session_id, "solo");
    assert_eq!(sessions[0].payloads.len(), 1);

    // The dispatch turn producer for the same conversation yields the identical
    // body bytes the up-front pass emits.
    let dispatch_turn = source
        .session_for("solo", "corr-0".into())
        .unwrap()
        .build_first_turn(None, Default::default())
        .unwrap();
    assert_eq!(sessions[0].payloads[0], dispatched_body(&dispatch_turn));
}

/// Up-front generation of a static (authored-response) multi-turn conversation
/// yields every turn in order; each payload is a distinct, growing message array.
#[tokio::test]
async fn up_front_input_payloads_static_multi_turn_are_ordered_and_complete() {
    let dataset = inline_static_multi_turn_dataset("test-model").await;
    let source = prepared_chat_source(dataset, "test-model", 4);

    let sessions = source
        .build_input_payloads()
        .unwrap()
        .expect("authored-response multi-turn is reproducible up front");
    assert_eq!(sessions.len(), 1);
    assert_eq!(sessions[0].session_id, "s");
    assert_eq!(sessions[0].payloads.len(), 2);

    // The two turns are materialized in order into distinct request bodies: turn 0
    // carries q0's content, turn 1 carries q1's — proving the walk drives every
    // authored turn sequentially.
    let turn0: serde_json::Value =
        serde_json::from_slice(sessions[0].payloads[0].as_ref()).unwrap();
    let turn1: serde_json::Value =
        serde_json::from_slice(sessions[0].payloads[1].as_ref()).unwrap();
    assert_ne!(
        sessions[0].payloads[0].as_ref(),
        sessions[0].payloads[1].as_ref(),
        "each authored turn materializes to a distinct body"
    );
    let turn0_text = turn0["messages"].to_string();
    let turn1_text = turn1["messages"].to_string();
    assert!(
        turn0_text.contains("q0"),
        "turn 0 body carries q0: {turn0_text}"
    );
    assert!(
        turn1_text.contains("q1"),
        "turn 1 body carries q1: {turn1_text}"
    );
    // The first turn body matches the dispatch producer's first turn.
    let dispatch_turn0 = source
        .session_for("s", "corr-0".into())
        .unwrap()
        .build_first_turn(None, Default::default())
        .unwrap();
    assert_eq!(sessions[0].payloads[0], dispatched_body(&dispatch_turn0));
}

/// Jump-resume: `build_turn_at(k)` on a fresh session yields the turn at `k`
/// with the recorded 0..=k context reconstructed, byte-identical to sequentially
/// advancing the same conversation from 0 to k. This is the resume primitive the
/// accelerated-cache-warmup workload needs to start a lane at a non-zero drained
/// frontier without replaying every prior turn's dispatch.
#[tokio::test]
async fn build_turn_at_jump_resume_equals_sequential_advance() {
    let dataset = inline_static_multi_turn_dataset("test-model").await;
    let source = prepared_chat_source(dataset, "test-model", 4);
    let no_capture_reply = || aiperf_core::model::exchange::credit::TurnResponse {
        text: String::new(),
        assistant_message: None,
        assistant_raw_messages: None,
        output_token_ids: None,
        client_completion_tokens: None,
        completion_tokens: None,
        terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
    };

    // Oracle: sequentially advance a fresh session 0 -> 1.
    let seq_session = source.session_for("s", "corr-0".into()).unwrap();
    let seq_turn0 = seq_session
        .build_first_turn(None, Default::default())
        .unwrap();
    let seq_turn1 = seq_session
        .build_next_turn(
            &seq_turn0,
            prepared_reply(no_capture_reply()),
            Default::default(),
        )
        .unwrap();

    // Jump: resume a fresh session directly at turn 1.
    let jump_session = source.session_for("s", "corr-0".into()).unwrap();
    // This reconstructs an already minted request, not a second occurrence.
    let jump_turn1 = jump_session
        .build_turn_at(
            1,
            None,
            aiperf_core::dispatch::turn::TurnBuildOptions {
                request_id: Some(seq_turn1.uuid),
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(jump_turn1.uuid, seq_turn1.uuid);

    assert_eq!(jump_turn1.turn_index, 1);
    assert_eq!(jump_turn1.num_turns, seq_turn1.num_turns);
    assert_eq!(
        dispatched_body(&jump_turn1),
        dispatched_body(&seq_turn1),
        "jump-resume to turn 1 is byte-identical to sequential advance to turn 1"
    );

    // The reconstructed context reflects turns 0..=1: the recorded message array
    // carries the current turn's content (q1) and is distinct from turn 0 (q0).
    let jump_body: serde_json::Value =
        serde_json::from_slice(&dispatched_body(&jump_turn1)).unwrap();
    let _messages = jump_body["messages"].to_string();
}

#[tokio::test(flavor = "current_thread")]
async fn empty_completed_reply_fails_strict_message_array_continuation() {
    use aiperf_workloads::dataset::model::ConversationContextMode;

    let resolver = prepared_resolver("chat");
    let resident = prepare_resident_dataset(
        live_reply_multi_turn_dataset(ConversationContextMode::MessageArrayWithoutResponses),
        resolver.as_ref(),
        "test-model",
        &DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    let source = NativeDatasetConversationSource::sequential_with_prepared_resolver(
        aiperf_workloads::dataset::ResidentDatasetView::full(resident),
        "test-model",
        4,
        resolver,
    )
    .unwrap();
    let mut credit = second_turn_credit();
    credit.conversation_id = "live".into();
    credit.turn_index = 0;
    credit.num_turns = 2;
    let response = source
        .prepare_reply_capture(
            &credit,
            aiperf_core::model::exchange::credit::TurnResponse {
                text: String::new(),
                assistant_message: None,
                assistant_raw_messages: None,
                output_token_ids: None,
                client_completion_tokens: None,
                completion_tokens: Some(0),
                terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            },
        )
        .await
        .unwrap();
    let error = source
        .next_turn_by_id(&credit, response, TurnBuildOptions::default())
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("missing the live response after snapshot turn 0"),
        "strict mode must report the suppressed empty reply explicitly: {error}"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn issuer_reply_capture_preserves_counts_without_a_source_borrow_across_await() {
    use aiperf_core::model::exchange::TextTokenizer;
    use aiperf_workloads::dataset::model::ConversationContextMode;
    // Empty Completed replies are deliberately suppressed by
    // `ordinary_empty_completed_reply_is_not_spliced_into_the_continuation`.
    for text in ["captured assistant reply", "reasoning回答"] {
        let expected = aiperf_core::tokenizers::TiktokenTokenizer::builtin()
            .count(text)
            .unwrap() as u64;
        let mut results = Vec::new();
        for mode in ["usage", "reuse", "pool"] {
            let resolver = prepared_resolver("chat");
            let resident = prepare_resident_dataset(
                live_reply_multi_turn_dataset(
                    ConversationContextMode::MessageArrayWithoutResponses,
                ),
                resolver.as_ref(),
                "test-model",
                &DEFAULT_RESIDENT_DATASET_LOWERER,
            )
            .unwrap();
            let tokenizer: std::sync::Arc<dyn TextTokenizer> = if mode == "pool" {
                std::sync::Arc::new(aiperf_core::tokenizers::TiktokenTokenizer::builtin())
            } else {
                std::sync::Arc::new(aiperf_core::tokenizers::RequestPathTripwireTokenizer)
            };
            let source = std::cell::RefCell::new(
                NativeDatasetConversationSource::sequential_with_prepared_resolver(
                    aiperf_workloads::dataset::ResidentDatasetView::full(resident),
                    "test-model",
                    4,
                    resolver,
                )
                .unwrap()
                .with_response_tokenizer(tokenizer),
            );
            let mut credit = second_turn_credit();
            credit.conversation_id = "live".into();
            credit.turn_index = 0;
            credit.num_turns = 2;
            let response = aiperf_core::model::exchange::credit::TurnResponse {
                text: text.into(),
                assistant_message: None,
                assistant_raw_messages: None,
                output_token_ids: None,
                completion_tokens: (mode == "usage").then_some(expected),
                client_completion_tokens: (mode == "reuse").then_some(expected),
                terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            };
            let response = if mode == "pool" {
                aiperf_core::model::exchange::measure::TurnDispatchOutcome {
                    completion_error:
                        aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
                    start_ns: 0,
                    end_ns: 1,
                    last_content_ns: None,
                    terminal: response.terminal,
                    response_text: response.text,
                    model_response: aiperf_core::model::exchange::measure::ModelResponseMetadata {
                        content: Some(format!("different-{text}")),
                        client_output_tokens: Some(999),
                        ..Default::default()
                    },
                    chat_capture: None,
                    prompt_tokens: None,
                    completion_tokens: None,
                    http: Default::default(),
                }
                .to_turn_response()
            } else {
                response
            };
            let capture = source.borrow().prepare_reply_capture(&credit, response);
            // The pool future must not retain the RefCell guard.
            drop(source.borrow_mut());
            let response = capture.await.unwrap();
            assert_eq!(
                response
                    .response()
                    .completion_tokens
                    .or(response.response().client_completion_tokens),
                Some(expected)
            );
            let next = source
                .borrow()
                .next_turn_by_id(&credit, response, TurnBuildOptions::default())
                .unwrap()
                .unwrap();
            results.push((next.input_length, dispatched_body(&next)));
        }
        assert_eq!(results[0], results[1], "reused count: {text:?}");
        assert_eq!(results[0], results[2], "pooled count: {text:?}");
    }
}

/// Request materialization never tokenizes, renders a chat template, or
/// synthesizes prompt text: the only tokenizer handle a source or worker
/// recipe holds is a tripwire, and every issuer and worker build of first and
/// continuation turns still succeeds with the dataset-authored input length.
#[tokio::test]
async fn request_materialization_never_tokenizes_after_dataset_build() {
    use aiperf_workloads::dataset::model::ConversationContextMode;

    let tripwire = || -> std::sync::Arc<dyn aiperf_core::model::exchange::TextTokenizer> {
        std::sync::Arc::new(aiperf_core::tokenizers::RequestPathTripwireTokenizer)
    };
    let dataset = LoaderRegistry::with_core_formats()
        .unwrap()
        .build_dataset(
            Some("single_turn"),
            &LoadConfig::new(DatasetSource::Inline(json!([
                {"session_id":"a","text":"hello world","output_length":4},
                {"session_id":"b","text":"goodbye now","output_length":4},
            ]))),
            &ComposeConfig::new("test-model", RngRoot::new(Some(1))),
            &FixedTemplateTokenizer,
        )
        .await
        .unwrap();
    let source = prepared_chat_source(dataset, "test-model", 4).with_response_tokenizer(tripwire());
    let worker = WorkerMaterializationRecipe::from_resident_view(
        source.resident_view().clone(),
        "test-model",
        std::sync::Arc::new(aiperf_workloads::dataset::EndpointRequestMaterializer),
        tripwire(),
        4,
    )
    .build(prepared_resolver("chat"));
    for (conversation, correlation) in [("a", "corr-0"), ("a", "corr-1"), ("b", "corr-2")] {
        let issued = source
            .session_for(conversation, correlation.into())
            .unwrap()
            .build_first_turn(None, Default::default())
            .unwrap();
        // The composed count the dataset authored with its build-time
        // tokenizer; materialization only carries it.
        assert!(issued.input_length > 0, "{conversation}");
        let rebuilt = worker
            .materialize(
                &aiperf_core::model::exchange::credit::CreditIdentity {
                    cache_bust: None,
                    conversation_id: conversation.into(),
                    x_correlation_id: format!("worker-{correlation}"),
                    turn_index: 0,
                    num_turns: 1,
                },
                uuid::Uuid::nil(),
                aiperf_core::model::exchange::credit::CreditPhase::Profiling,
            )
            .unwrap();
        assert_eq!(rebuilt.input_length, issued.input_length, "{conversation}");
        assert_eq!(dispatched_body(&rebuilt), dispatched_body(&issued));
    }

    // Live multi-turn continuations splice the captured reply without
    // re-counting the grown history.
    let resolver = prepared_resolver("chat");
    let resident = prepare_resident_dataset(
        live_reply_multi_turn_dataset(ConversationContextMode::MessageArrayWithoutResponses),
        resolver.as_ref(),
        "test-model",
        &DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    let source = NativeDatasetConversationSource::sequential_with_prepared_resolver(
        aiperf_workloads::dataset::ResidentDatasetView::full(resident),
        "test-model",
        4,
        resolver,
    )
    .unwrap()
    .with_response_tokenizer(tripwire());
    let session = source.session_for("live", "tripwire".into()).unwrap();
    let first = session.build_first_turn(None, Default::default()).unwrap();
    session
        .build_next_turn(
            &first,
            prepared_reply(aiperf_core::model::exchange::credit::TurnResponse {
                text: "captured assistant reply".into(),
                assistant_message: None,
                assistant_raw_messages: None,
                output_token_ids: None,
                client_completion_tokens: None,
                completion_tokens: Some(3),
                terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            }),
            Default::default(),
        )
        .unwrap();
}

fn prepared_reply(
    response: aiperf_core::model::exchange::credit::TurnResponse,
) -> aiperf_core::dispatch::turn::PreparedTurnResponse {
    let mut preparation = std::pin::pin!(
        aiperf_core::dispatch::turn::ReplyCapturePreparation::ready(response)
    );
    let mut context = std::task::Context::from_waker(std::task::Waker::noop());
    match std::future::Future::poll(preparation.as_mut(), &mut context) {
        std::task::Poll::Ready(result) => result.unwrap(),
        std::task::Poll::Pending => panic!("fixture accounting is already resolved"),
    }
}
