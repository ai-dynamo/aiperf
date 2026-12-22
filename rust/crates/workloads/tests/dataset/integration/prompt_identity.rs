// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dataset admission rejects ambiguous identities before endpoint materialization.

use std::sync::Arc;

use aiperf_core::endpoints::{EndpointRegistry, RawEndpointConfig};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::{ProgramBuilder, PromptItem};
use aiperf_workloads::dataset::Dataset;
use aiperf_workloads::dataset::error::DatasetError;
use aiperf_workloads::dataset::model::{Conversation, ConversationContextMode, SessionId, Turn};
use aiperf_workloads::dataset::request::{ConversationSession, TraceHashAwareRequestMaterializer};

const RAW: &[u8] = b"{ \"prompt\": [11,22], \"opaque\": true }\n";

fn dataset(trace: bool, tokens: bool, raw: bool) -> Result<Dataset, DatasetError> {
    let mut store = LayeredSegmentBuilder::new();
    let mut programs = ProgramBuilder::new();
    let trace_hash_ids = if trace {
        let hashes = store.intern_trace_hash_ids([7_i64], 2).unwrap();
        Some(
            programs
                .node(None, &[PromptItem::TraceHashIds(hashes)], 0, 0, &store)
                .unwrap(),
        )
    } else {
        None
    };
    let token_ids = tokens.then(|| store.intern_token_ids([11_u32, 22]).unwrap());
    let raw_body = raw.then(|| store.intern_raw(RAW).unwrap());
    let mut conversation = Conversation::new("identity");
    conversation.turns.push(Turn {
        body: Turn::dispatch_body(raw_body, token_ids, &[]),
        trace_hash_ids,
        input_tokens: Some(2),
        max_tokens: Some(3),
        ..Turn::default()
    });
    Dataset::new(
        vec![conversation],
        Arc::new(store.freeze().unwrap()),
        programs.finish(),
        "sequential",
        ConversationContextMode::DeltasWithoutResponses,
    )
}

#[test]
fn conflicting_prompt_identity_refuses_before_materialization() {
    // A projected wire body does not resolve ambiguity between two identities.
    for raw in [false, true] {
        let error = dataset(true, true, raw).unwrap_err();
        assert!(matches!(
            &error,
            DatasetError::ConflictingPromptIdentity { context }
                if context == "conversation \"identity\" turn 0"
        ));
        assert!(
            error
                .to_string()
                .starts_with("conversation \"identity\" turn 0 declares both"),
            "{error}"
        );
    }
}

#[test]
fn nonconflicting_prompt_identities_still_materialize() {
    for (trace, tokens, raw) in [
        (true, false, false),
        (true, false, true),
        (false, true, false),
        (false, true, true),
        (false, false, true),
        (false, false, false),
    ] {
        let data = Arc::new(dataset(trace, tokens, raw).unwrap());
        assert_eq!(
            data.conversations()[0].turns[0].trace_hash_ids.is_some(),
            trace
        );
        let mut session = ConversationSession::new(data, SessionId::from("identity")).unwrap();
        session.advance_to(0).unwrap();
        let endpoint = EndpointRegistry::builtin()
            .unwrap()
            .prepare(
                &RegistryId::new(if tokens { "vllm_generate" } else { "chat" }).unwrap(),
                RawEndpointConfig::default(),
            )
            .unwrap();
        let request = session
            .materialize_prepared(
                &TraceHashAwareRequestMaterializer,
                endpoint.as_ref(),
                "model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();
        assert_eq!(request.raw_token_ids.is_some(), tokens);
        assert_eq!(request.input_tokens, Some(2));
        if trace || tokens {
            // The simulator-aware materializer keeps authored identities
            // separate from HTTP projections; the native adapter consumes them.
            assert!(request.body.to_wire().unwrap().is_empty());
        } else if raw {
            assert_eq!(request.body.to_wire().unwrap().as_ref(), RAW);
        } else {
            let body: serde_json::Value =
                serde_json::from_slice(&request.body.to_wire().unwrap()).unwrap();
            assert_eq!(body["model"], "model");
            assert!(body["messages"].is_array());
        }
    }
}
