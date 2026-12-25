// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Inline compose-time lowering parity: wires rendered during
//! composition must be byte-identical to text composition plus resident
//! lowering at dispatch, across endpoints, context modes, phases, prompts, and
//! plan caching. Archives lacking `Turn::body_is_lowered` retain their
//! external wire interpretation.

use std::sync::Arc;

use aiperf_core::endpoints::models::{Media, Turn as EndpointTurn};
use aiperf_core::endpoints::{
    EndpointRegistry, PreparedEndpoint, RawEndpointConfig, ShapeLowerer, TurnMessageLowerer,
};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_core::rng::RngRoot;
use aiperf_core::tokenizers::TiktokenTokenizer;
use serde_json::{Value, json};

use crate::dataset::Dataset;
use crate::dataset::loader::{DatasetSource, LoadConfig};
use crate::dataset::loaders::compose::ComposeConfig;
use crate::dataset::loaders::{
    DatasetFormatRegistration, LoaderRegistry, MooncakeTraceComposer, MooncakeTraceDatasetLoader,
};
use crate::dataset::model::{ConversationContextMode, SessionId};
use crate::dataset::request::{ConversationSession, EndpointRequestMaterializer};

fn prepare(id: &str) -> Box<dyn PreparedEndpoint> {
    EndpointRegistry::builtin()
        .unwrap()
        .prepare(&EndpointId::new(id).unwrap(), RawEndpointConfig::default())
        .unwrap()
}

fn rows() -> Value {
    json!([
        {"session_id":"a","timestamp":0,"text_input":"hello \"q\" \\ back \n nl \t tab é ✓ \u{1} </script>","output_length":4},
        {"session_id":"a","timestamp":10,"input_length":700,"hash_ids":[1,2],"output_length":4,"extra":{"temperature":0.25}},
        {"session_id":"a","timestamp":20,"input_length":37,"output_length":4},
        {"session_id":"a","timestamp":30,"text_input":"fourth turn of a","output_length":4,"delay":5.0},
        {"session_id":"b","timestamp":5,"input_length":900,"hash_ids":[1,3],"output_length":3},
        {"session_id":"b","timestamp":15,"text_input":"second b","output_length":3,"extra":{"top_p":0.5,"messages":[{"role":"user","content":"x"}]}},
        {"session_id":"c","timestamp":7,"text_input":"solo","output_length":2}
    ])
}

#[derive(Clone, Copy, Debug)]
enum Prompts {
    None,
    SharedSystemAndUserContext,
    Verbatim,
}

async fn build(
    lowerer: Option<ShapeLowerer>,
    mode: ConversationContextMode,
    prompts: Prompts,
) -> crate::dataset::Result<Dataset> {
    let mut registry = LoaderRegistry::new();
    registry
        .register(DatasetFormatRegistration::new(
            Arc::new(MooncakeTraceDatasetLoader),
            Arc::new(MooncakeTraceComposer),
        ))
        .unwrap();
    let mut compose = ComposeConfig::new("model", RngRoot::new(Some(9)));
    compose.authored_context_mode = Some(mode);
    compose.inline_message_lowerer =
        lowerer.map(|lowerer| Arc::new(lowerer) as Arc<dyn TurnMessageLowerer>);
    match prompts {
        Prompts::None => {}
        Prompts::SharedSystemAndUserContext => {
            compose.shared_system_prompt = Some("shared system \"sys\"".into());
            compose.user_context_prompts = vec!["ctx a".into(), "ctx b".into(), "ctx c".into()];
        }
        Prompts::Verbatim => compose.verbatim_system_prompt = Some("verbatim sys".into()),
    }
    registry
        .build_dataset(
            Some("mooncake_trace"),
            &LoadConfig::new(DatasetSource::Inline(rows())),
            &compose,
            &TiktokenTokenizer::builtin(),
        )
        .await
}

fn reply(endpoint: &dyn PreparedEndpoint, index: usize) -> EndpointTurn {
    let mut reply = EndpointTurn {
        role: Some("assistant".into()),
        texts: vec![Media::new(vec![format!("reply {index}")])],
        ..EndpointTurn::default()
    };
    if let Some(lowerer) = ShapeLowerer::for_descriptor_id(endpoint.descriptor().id) {
        reply.lowered = Some(lowerer.lower_turn(&reply).unwrap());
    }
    reply
}

/// Dispatch one turn; returns body bytes plus reported metadata, or the error.
fn dispatch(
    dataset: Arc<Dataset>,
    endpoint: &dyn PreparedEndpoint,
    session_id: &str,
    turn_index: usize,
    phase: CreditPhase,
) -> String {
    let mut session = match ConversationSession::new(dataset, SessionId::from(session_id)) {
        Ok(session) => session,
        Err(error) => return format!("ERR new: {error}"),
    };
    for index in 0..=turn_index {
        if let Err(error) = session.advance_to(index) {
            return format!("ERR advance: {error}");
        }
        if index < turn_index && session.should_capture_response() {
            session
                .capture_response(reply(endpoint, index), 3, Some(0))
                .unwrap();
        }
    }
    let authored = session
        .materialize_authored_input_prepared(endpoint, "primary-model")
        .map(|body| String::from_utf8(body.to_wire().unwrap().to_vec()).unwrap())
        .unwrap_or_else(|error| format!("ERR authored: {error}"));
    match session.materialize_prepared(
        &EndpointRequestMaterializer,
        endpoint,
        "primary-model",
        phase,
        &Overrides::new(),
        None,
    ) {
        Ok(request) => {
            let wire = request.body.to_wire().unwrap();
            let payload: Value = serde_json::from_slice(&wire).unwrap();
            let extracted = endpoint.extract_payload_inputs(&payload);
            // Compare the final transport count, not whether preparation already
            // established it. A reported count must still match the actual body.
            let image_count = if extracted.owns_image_count {
                if let Some(count) = request.image_count {
                    assert_eq!(
                        count, extracted.image_count,
                        "prepared image count differs from emitted body"
                    );
                }
                Some(extracted.image_count)
            } else {
                request.image_count
            };
            format!(
                "body={} | input_tokens={:?} max_tokens={:?} model={} image_count={:?} | inputs_json={}",
                String::from_utf8(wire.to_vec()).unwrap(),
                request.input_tokens,
                request.max_tokens,
                request.model,
                image_count,
                authored,
            )
        }
        Err(error) => format!("ERR materialize: {error} | inputs_json={authored}"),
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn inline_vs_resident_dispatch_parity() {
    let mut mismatches = Vec::new();
    let mut compared = 0usize;
    let mut errors_equal = 0usize;
    for endpoint_id in ["chat", "kserve_chat", "responses", "messages"] {
        let endpoint = prepare(endpoint_id);
        let lowerer = ShapeLowerer::for_descriptor_id(endpoint.descriptor().id).unwrap();
        for mode in [
            ConversationContextMode::DeltasWithoutResponses,
            ConversationContextMode::DeltasWithResponses,
            ConversationContextMode::MessageArrayWithResponses,
            ConversationContextMode::MessageArrayWithoutResponses,
        ] {
            for prompts in [
                Prompts::None,
                Prompts::SharedSystemAndUserContext,
                Prompts::Verbatim,
            ] {
                let deferred = build(None, mode, prompts).await;
                let inline = build(Some(lowerer), mode, prompts).await;
                let (mut deferred, mut inline) = match (deferred, inline) {
                    (Ok(deferred), Ok(inline)) => (deferred, inline),
                    (Err(left), Err(right)) => {
                        assert_eq!(left.to_string(), right.to_string());
                        errors_equal += 1;
                        continue;
                    }
                    (left, right) => {
                        mismatches.push(format!(
                            "build divergence {endpoint_id} {mode:?} {prompts:?}: deferred={:?} inline={:?}",
                            left.err().map(|e| e.to_string()),
                            right.err().map(|e| e.to_string())
                        ));
                        continue;
                    }
                };
                // Inline turns must carry no composed text and a lowered body.
                for conversation in inline.conversations() {
                    for turn in &conversation.turns {
                        assert!(turn.content.is_empty(), "inline turn kept content");
                        assert!(turn.body_is_lowered, "inline turn not flagged");
                    }
                }
                let deferred_uncached = Arc::new(deferred.clone());
                let inline_uncached = Arc::new(inline.clone());
                deferred
                    .lower_programs(endpoint.as_ref(), "primary-model")
                    .unwrap();
                inline
                    .lower_programs(endpoint.as_ref(), "primary-model")
                    .unwrap();
                let deferred = Arc::new(deferred);
                let inline = Arc::new(inline);
                for (session_id, turns) in [("a", 4), ("b", 2), ("c", 1)] {
                    for turn_index in 0..turns {
                        let plan_presence = (
                            deferred.has_prepared_request(&SessionId::from(session_id), turn_index),
                            inline.has_prepared_request(&SessionId::from(session_id), turn_index),
                        );
                        if plan_presence.0 != plan_presence.1 {
                            mismatches.push(format!(
                                "cache presence {endpoint_id} {mode:?} {prompts:?} {session_id}/{turn_index}: {plan_presence:?}"
                            ));
                        }
                        for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
                            for (label, left, right) in [
                                ("cached", deferred.clone(), inline.clone()),
                                (
                                    "uncached",
                                    deferred_uncached.clone(),
                                    inline_uncached.clone(),
                                ),
                                (
                                    "deferred-cached-vs-inline-uncached",
                                    deferred.clone(),
                                    inline_uncached.clone(),
                                ),
                            ] {
                                let left = dispatch(
                                    left,
                                    endpoint.as_ref(),
                                    session_id,
                                    turn_index,
                                    phase,
                                );
                                let right = dispatch(
                                    right,
                                    endpoint.as_ref(),
                                    session_id,
                                    turn_index,
                                    phase,
                                );
                                compared += 1;
                                if left != right {
                                    mismatches.push(format!(
                                        "{label} {endpoint_id} {mode:?} {prompts:?} {phase:?} {session_id}/{turn_index}\n  deferred={left}\n  inline={right}"
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    eprintln!(
        "probe: compared={compared} build-errors-equal={errors_equal} mismatches={}",
        mismatches.len()
    );
    for mismatch in mismatches.iter().take(40) {
        eprintln!("MISMATCH {mismatch}");
    }
    assert!(mismatches.is_empty(), "{} mismatches", mismatches.len());
}

/// Stored wire-bearing turns preserve their external archive semantics.
/// The fixture is authored independently of the compiler under test; the
/// reference contains only content.
#[tokio::test(flavor = "multi_thread")]
async fn wire_bearing_message_archives_match_authored_wire_and_metadata() {
    use crate::dataset::model::{Conversation, Turn};
    use aiperf_core::segment_store::LayeredSegmentBuilder;
    use bytes::Bytes;
    for endpoint_id in ["chat", "kserve_chat", "responses", "messages"] {
        let endpoint = prepare(endpoint_id);
        let wire = match endpoint_id {
            "chat" => br#"{"role":"user","content":"hello"}"#.as_slice(),
            "responses" => br#"{"role":"user","content":"hello","type":"message"}"#.as_slice(),
            _ => br#"{"role":"user","content":"hello"}"#.as_slice(),
        };
        for mode in [
            ConversationContextMode::DeltasWithoutResponses,
            ConversationContextMode::DeltasWithResponses,
            ConversationContextMode::MessageArrayWithResponses,
            ConversationContextMode::MessageArrayWithoutResponses,
        ] {
            let mut reference_resolutions = None;
            for flagged in [false, true] {
                let mut resolutions = Vec::new();
                let mut store = LayeredSegmentBuilder::new();
                let text = store.intern_text("user", b"hello", 1).unwrap();
                let message = store
                    .intern_message("user", Bytes::copy_from_slice(wire), vec![1])
                    .unwrap();
                let mut conversation = Conversation::new("archive-fixture");
                conversation.turns = vec![
                    Turn {
                        content: smallvec::smallvec![crate::dataset::model::ContentGroup {
                            kind: aiperf_core::segment_store::segment::MediaKind::Text,
                            name: "".into(),
                            handles: smallvec::smallvec![text],
                            uuids: smallvec::smallvec![],
                            intentional_empty: false,
                        }],
                        role: Some("user".into()),
                        input_tokens: Some(1),
                        ..Turn::default()
                    };
                    2
                ];
                let frozen = Arc::new(store.freeze().unwrap());
                let authored = Arc::new(
                    Dataset::new(
                        vec![conversation.clone()],
                        frozen.clone(),
                        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                        "sequential",
                        mode,
                    )
                    .unwrap(),
                );
                for turn in &mut conversation.turns {
                    turn.body = smallvec::smallvec![message];
                    turn.body_is_lowered = flagged;
                }
                let wire_bearing = Dataset::new(
                    vec![conversation],
                    frozen,
                    Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
                    "sequential",
                    mode,
                )
                .unwrap();
                let encoded =
                    crate::dataset::snapshot::PreparedDatasetSnapshot::from_dataset(&wire_bearing)
                        .unwrap()
                        .encode()
                        .unwrap();
                let mut restored =
                    crate::dataset::snapshot::PreparedDatasetSnapshot::decode(&encoded)
                        .unwrap()
                        .restore()
                        .unwrap();
                assert_eq!(
                    restored.conversations()[0].turns[0].body_is_lowered,
                    flagged
                );
                let restored_turn = &restored.conversations()[0].turns[0];
                let resolved = crate::dataset::request::resolve_turn_for_preparation(
                    restored.segments().as_ref(),
                    restored_turn,
                    true,
                )
                .unwrap();
                assert!(
                    resolved.lowered.is_some(),
                    "archive messages retain their stored-wire route"
                );
                assert!(
                    resolved.raw_messages.is_none(),
                    "false flag must not select snapshot parsing"
                );
                restored
                    .lower_programs(endpoint.as_ref(), "primary-model")
                    .unwrap();
                let restored = Arc::new(restored);
                for index in 0..2 {
                    for phase in [CreditPhase::Profiling, CreditPhase::Warmup] {
                        let expected = dispatch(
                            authored.clone(),
                            endpoint.as_ref(),
                            "archive-fixture",
                            index,
                            phase,
                        );
                        crate::dataset::request::COMPOSED_CONTENT_RESOLUTIONS
                            .with(|count| count.set(0));
                        let actual = dispatch(
                            restored.clone(),
                            endpoint.as_ref(),
                            "archive-fixture",
                            index,
                            phase,
                        );
                        assert_eq!(
                            actual, expected,
                            "{endpoint_id} {mode:?} flagged={flagged} {phase:?} index={index}"
                        );
                        resolutions.push(
                            crate::dataset::request::COMPOSED_CONTENT_RESOLUTIONS
                                .with(|count| count.get()),
                        );
                    }
                }
                if let Some(expected) = &reference_resolutions {
                    assert_eq!(
                        &resolutions, expected,
                        "archive flag must not change composed-content resolutions"
                    );
                } else {
                    reference_resolutions = Some(resolutions);
                }
            }
        }
    }
}
