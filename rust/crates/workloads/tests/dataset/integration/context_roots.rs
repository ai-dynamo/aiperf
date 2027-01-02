// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Executable witnesses for immutable context-root lineage, through public APIs
//! only: a prepared dataset survives the archive roundtrip (restore, recompute,
//! materialize) with byte/token/image-exact window-scoped requests dispatched
//! through compiled program emission, and window-scoped captured tool-call
//! identity coexists with full-history tool-token lookup. Runtime-only lineage
//! metadata never moves the archive format, and old-format archives stay
//! refused.

use std::sync::Arc;

use aiperf_core::endpoints::models::Turn as EndpointTurn;
use aiperf_core::endpoints::{
    EndpointRegistry, PreparedEndpoint, RawEndpointConfig, ShapeLowerer, TurnMessageLowerer,
};
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::registry::registry_id::RegistryId;
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::body_plan::RequestBody;
use aiperf_workloads::dataset::model::{Conversation, ConversationContextMode, SessionId, Turn};
use aiperf_workloads::dataset::request::{
    ConversationSession, EndpointRequestMaterializer, MaterializedRequest,
};
use aiperf_workloads::dataset::{Dataset, PreparedDatasetSnapshot, ResidentDatasetView};
use bytes::Bytes;

const IMAGE_URL: &str = "data:image/png;base64,AAAA";

fn user_turn(
    builder: &mut LayeredSegmentBuilder,
    content: &str,
    input_tokens: u64,
    reset: bool,
    with_tools: bool,
) -> Turn {
    let messages = serde_json::json!([{"role": "user", "content": content}]);
    let raw_messages = builder
        .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
        .unwrap();
    let tools = with_tools.then(|| {
        let definitions = serde_json::json!([{
            "type": "function",
            "function": {
                "name": "lookup",
                "description": "lookup",
                "parameters": {"type": "object", "properties": {}}
            }
        }]);
        builder
            .intern_raw(Bytes::from(serde_json::to_vec(&definitions).unwrap()))
            .unwrap()
    });
    Turn {
        raw_messages: Some(raw_messages),
        input_tokens: Some(input_tokens),
        reset_context: reset,
        tools,
        tool_tokens: if with_tools { 7 } else { 0 },
        ..Turn::default()
    }
}

/// A user turn whose message content carries one image part, so window-scoped
/// authored image counts have a nonzero value to pin.
fn image_user_turn(builder: &mut LayeredSegmentBuilder, content: &str, input_tokens: u64) -> Turn {
    let messages = serde_json::json!([{
        "role": "user",
        "content": [
            {"type": "text", "text": content},
            {"type": "image_url", "image_url": {"url": IMAGE_URL}}
        ]
    }]);
    Turn {
        raw_messages: Some(
            builder
                .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                .unwrap(),
        ),
        input_tokens: Some(input_tokens),
        ..Turn::default()
    }
}

fn tool_result_turn(builder: &mut LayeredSegmentBuilder, call_id: &str, input_tokens: u64) -> Turn {
    let messages =
        serde_json::json!([{"role": "tool", "tool_call_id": call_id, "content": "result"}]);
    Turn {
        raw_messages: Some(
            builder
                .intern_raw(Bytes::from(serde_json::to_vec(&messages).unwrap()))
                .unwrap(),
        ),
        input_tokens: Some(input_tokens),
        ..Turn::default()
    }
}

fn assistant_tool_call(call_id: &str) -> EndpointTurn {
    EndpointTurn {
        raw_messages: Some(vec![serde_json::json!({
            "role": "assistant",
            "content": "calling",
            "tool_calls": [{
                "id": call_id,
                "type": "function",
                "function": {"name": "lookup", "arguments": "{}"}
            }]
        })]),
        ..EndpointTurn::default()
    }
}

/// Capture one assistant reply as pre-lowered wires with an honest image count
/// — the shape a cached continuation program requires to stay selected. An
/// unlowered or image-unknown reply forces the live formatter fallback.
fn capture_reply(
    session: &mut ConversationSession,
    lowerer: &ShapeLowerer,
    message: serde_json::Value,
    tokens: u64,
    images: u32,
) {
    let mut reply = EndpointTurn {
        raw_messages: Some(vec![message]),
        ..EndpointTurn::default()
    };
    let wires = lowerer.lower_turn(&reply).unwrap();
    reply.lowered = Some(wires);
    session
        .capture_response(reply, tokens, Some(images))
        .unwrap();
}

fn chat_endpoint() -> Box<dyn PreparedEndpoint> {
    EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &RegistryId::new("chat").unwrap(),
            RawEndpointConfig::default(),
        )
        .unwrap()
}

fn chat_lowerer() -> ShapeLowerer {
    ShapeLowerer::for_descriptor_id("chat").unwrap()
}

fn windowed_dataset(builder: LayeredSegmentBuilder, conversation: Conversation) -> Dataset {
    Dataset::new(
        vec![conversation],
        Arc::new(builder.freeze().unwrap()),
        Arc::new(aiperf_core::segment_store::program::ProgramArena::default()),
        "sequential",
        ConversationContextMode::DeltasWithoutResponses,
    )
    .unwrap()
}

#[derive(Debug, PartialEq)]
struct Dispatched {
    wire: Vec<u8>,
    input_tokens: Option<u64>,
    image_count: Option<u32>,
}

/// Record the exact dispatch outcome, requiring the compiled program path:
/// byte equality alone could pass with both legs silently on the fallback.
fn assert_views(request: &MaterializedRequest, turn: usize) -> Dispatched {
    assert!(
        matches!(&request.body, RequestBody::Views(_)),
        "turn {turn} must dispatch through the compiled program, not the formatter fallback"
    );
    Dispatched {
        wire: request.body.to_wire().unwrap().as_ref().to_vec(),
        input_tokens: request.input_tokens,
        image_count: request.image_count,
    }
}

/// The reply captured after `turn`: reply-0 carries one image part so
/// window-scoped reply image accounting has a nonzero value to pin.
fn reply_fixture(turn: usize) -> (serde_json::Value, u32) {
    if turn == 0 {
        (
            serde_json::json!({
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "reply-0"},
                    {"type": "image_url", "image_url": {"url": IMAGE_URL}}
                ]
            }),
            1,
        )
    } else {
        (
            serde_json::json!({"role": "assistant", "content": format!("reply-{turn}")}),
            0,
        )
    }
}

/// Drive the five-turn, three-window conversation (`reset_context` at turns 2
/// and 4), capturing a lowered reply after every turn but the last, and record
/// each turn's exact materialized body, input tokens, and image count.
fn dispatch_windowed(
    dataset: Arc<Dataset>,
    endpoint: &dyn PreparedEndpoint,
    lowerer: &ShapeLowerer,
) -> Vec<Dispatched> {
    let mut session = ConversationSession::new(dataset, SessionId::from("windowed")).unwrap();
    let mut dispatched = Vec::new();
    for index in 0..5 {
        session.advance_to(index).unwrap();
        let request = session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint,
                "model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();
        dispatched.push(assert_views(&request, index));
        if index < 4 {
            let (message, images) = reply_fixture(index);
            capture_reply(&mut session, lowerer, message, 5, images);
        }
    }
    dispatched
}

#[test]
fn prepared_archive_roundtrip_preserves_window_scoped_materialization_exactly() {
    let endpoint = chat_endpoint();
    let lowerer = chat_lowerer();
    let mut original = {
        let mut builder = LayeredSegmentBuilder::new();
        let mut conversation = Conversation::new("windowed");
        conversation
            .turns
            .push(user_turn(&mut builder, "first", 10, false, true));
        conversation
            .turns
            .push(user_turn(&mut builder, "second", 20, false, false));
        conversation
            .turns
            .push(user_turn(&mut builder, "third", 30, true, false));
        conversation
            .turns
            .push(image_user_turn(&mut builder, "fourth", 40));
        conversation
            .turns
            .push(user_turn(&mut builder, "fifth", 50, true, false));
        windowed_dataset(builder, conversation)
    };
    original.lower_programs(endpoint.as_ref(), "model").unwrap();

    // Current archive contract: context-root lineage is runtime-only session
    // metadata recomputed by `lower_programs`, so the archive format itself
    // stays at version 4.
    assert_eq!(PreparedDatasetSnapshot::FORMAT_VERSION, 4);
    let snapshot = PreparedDatasetSnapshot::from_dataset(&original).unwrap();
    let bytes = snapshot.encode().unwrap();
    let decoded = PreparedDatasetSnapshot::decode(&bytes).unwrap();
    let mut restored = decoded.restore().unwrap();
    restored.lower_programs(endpoint.as_ref(), "model").unwrap();
    let restored = Arc::new(restored);
    let restored_view = ResidentDatasetView::full(Arc::clone(&restored));
    for index in 0..5 {
        assert!(
            restored_view.has_prepared_request(0, index),
            "restore must recompute a compiled request for turn {index}"
        );
    }

    let expected = dispatch_windowed(Arc::new(original), endpoint.as_ref(), &lowerer);
    let actual = dispatch_windowed(restored, endpoint.as_ref(), &lowerer);
    assert_eq!(actual, expected);

    // Window-scoped authored sums + window-local captured replies (5 tokens
    // each) + the full-history tool-token carry (7, authored on turn 0):
    //   t0: 10 + 0 replies + 7 = 17
    //   t1: (10+20) + reply-0 (5) + 7 = 42
    //   t2: 30 + 0 (new window sees no earlier replies) + 7 = 37
    //   t3: (30+40) + reply-2 (5) + 7 = 82
    //   t4: 50 + 0 (another new window) + 7 = 57
    let expected_tokens = [17, 42, 37, 82, 57];
    // Window-scoped authored images + window-local reply images: reply-0
    // carries one image into turn 1; turn 3 authors one in its own window.
    let expected_images = [0, 1, 0, 1, 0];
    let user = |content: &str| serde_json::json!({"role": "user", "content": content});
    let image_content = |text: &str| {
        serde_json::json!([
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": IMAGE_URL}}
        ])
    };
    // The exact per-turn message arrays: verbatim authored turn wires plus the
    // lowered reply wires each window captured, in splice order. Turn-scoped
    // exclusion is proven by t2/t4 carrying neither earlier turns nor replies.
    let expected_messages = [
        serde_json::json!([user("first")]),
        serde_json::json!([
            user("first"),
            serde_json::json!({"role": "assistant", "content": image_content("reply-0")}),
            user("second")
        ]),
        serde_json::json!([user("third")]),
        serde_json::json!([
            user("third"),
            serde_json::json!({"role": "assistant", "content": "reply-2"}),
            serde_json::json!({"role": "user", "content": image_content("fourth")})
        ]),
        serde_json::json!([user("fifth")]),
    ];
    for (index, dispatched) in expected.iter().enumerate() {
        assert_eq!(
            dispatched.input_tokens,
            Some(expected_tokens[index]),
            "turn {index}"
        );
        assert_eq!(
            dispatched.image_count,
            Some(expected_images[index]),
            "turn {index}"
        );
        let body: serde_json::Value = serde_json::from_slice(&dispatched.wire).unwrap();
        assert_eq!(body["messages"], expected_messages[index], "turn {index}");
        assert_eq!(body["model"], "model", "turn {index}");
    }

    // An unknown archive format version is refused. Set the little-endian
    // version field after the 8-byte magic and reseal the BLAKE3 footer so the version
    // check, not the integrity check, establishes the refusal.
    let mut old_format = bytes.clone();
    old_format[8..12].copy_from_slice(&3u32.to_le_bytes());
    let payload_end = old_format.len() - 32;
    let digest = blake3::hash(&old_format[..payload_end]);
    old_format[payload_end..].copy_from_slice(digest.as_bytes());
    let error = PreparedDatasetSnapshot::decode(&old_format).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("unsupported dataset snapshot format version"),
        "{error}"
    );
}

#[test]
fn captured_call_ids_stay_window_scoped_while_tool_tokens_span_history() {
    let endpoint = chat_endpoint();
    let build = || {
        let mut builder = LayeredSegmentBuilder::new();
        let mut conversation = Conversation::new("tools");
        conversation
            .turns
            .push(user_turn(&mut builder, "question one", 10, false, true));
        conversation
            .turns
            .push(tool_result_turn(&mut builder, "call-old", 20));
        conversation
            .turns
            .push(user_turn(&mut builder, "question two", 30, true, false));
        conversation
            .turns
            .push(tool_result_turn(&mut builder, "call-new", 40));
        conversation
            .turns
            .push(tool_result_turn(&mut builder, "call-old", 50));
        windowed_dataset(builder, conversation)
    };

    // `prepared` selects the compiled-lineage root with cached recorded
    // results; `!prepared` exercises the authored-boundary fallback and
    // on-demand recorded-result compile.
    let exercise = |prepared: bool| {
        let mut dataset = build();
        if prepared {
            dataset.lower_programs(endpoint.as_ref(), "model").unwrap();
        }
        let mut session =
            ConversationSession::new(Arc::new(dataset), SessionId::from("tools")).unwrap();
        session.advance_to(0).unwrap();
        session
            .capture_response(assistant_tool_call("call-old"), 5, None)
            .unwrap();
        session.advance_to(1).unwrap();
        // The window-1 emission answers its own result turn.
        session.validate_tool_result_call_ids().unwrap();
        session.advance_to(2).unwrap();
        // Tool-token lookup is full-history: the window-2 root still counts
        // turn 0's 7 tool tokens (30 authored + 7 carried).
        let request = session
            .materialize_prepared(
                &EndpointRequestMaterializer,
                endpoint.as_ref(),
                "model",
                CreditPhase::Profiling,
                &Overrides::new(),
                None,
            )
            .unwrap();
        assert_eq!(request.input_tokens, Some(37));
        if prepared {
            assert!(
                matches!(&request.body, RequestBody::Views(_)),
                "the prepared window-2 root must dispatch through its compiled lineage"
            );
        } else {
            assert!(
                matches!(&request.body, RequestBody::Wire(_)),
                "the unprepared window-2 root must fall back to live formatting"
            );
        }
        session
            .capture_response(assistant_tool_call("call-new"), 5, None)
            .unwrap();
        session.advance_to(3).unwrap();
        // The new window's captured id is accepted.
        session.validate_tool_result_call_ids().unwrap();
        session.advance_to(4).unwrap();
        // The preceding root's id is hidden once the new root captures
        // different ids.
        let error = session.validate_tool_result_call_ids().unwrap_err();
        assert!(
            error.to_string().contains("unknown call_id(s): call-old"),
            "{error}"
        );
        assert!(error.to_string().contains("call-new"), "{error}");
    };
    exercise(true);
    exercise(false);
}
