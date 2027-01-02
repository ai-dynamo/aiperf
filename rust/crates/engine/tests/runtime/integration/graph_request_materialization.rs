// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public behavior coverage for typed graph request materialization.

use std::collections::BTreeMap;
use std::sync::Arc;

use aiperf_core::model::graph::model::{GraphRecord, LlmNode, LlmRequestSpec};
use aiperf_core::segment_store::LayeredSegmentBuilder;
use aiperf_core::segment_store::program::{ByteView, ProgramBuilder, PromptItem};
use aiperf_workloads::graph::materialize::{
    GraphPrompt, GraphRequestMaterializer, PromptMaterializer, SegmentItemsMaterializer,
};
use bytes::Bytes;
use serde_json::json;

#[test]
fn materializer_keeps_typed_request_fields_and_message_wires() {
    let mut pool = LayeredSegmentBuilder::new();
    let tools = pool
        .intern_raw(Bytes::from_static(
            br#"[{"type":"function","function":{"name":"bash"}}]"#,
        ))
        .expect("tools segment");
    let additional_body = pool
        .intern_raw(Bytes::from_static(
            br#"{"temperature":0.7,"parallel_tool_calls":true}"#,
        ))
        .expect("additional-body segment");
    let message = pool
        .intern_raw(Bytes::from_static(
            br#"{"role":"user","content":"keep-me"}"#,
        ))
        .expect("message segment");
    let store = Arc::new(pool.freeze().expect("seal test store"));
    let mut builder = ProgramBuilder::default();
    let program = builder
        .node(
            None,
            &[PromptItem::Seg(
                ByteView::new(store.as_ref(), message).unwrap(),
            )],
            0,
            0,
            store.as_ref(),
        )
        .unwrap();
    let graph = GraphRecord {
        programs: builder.finish(),
        ..GraphRecord::default()
    };
    let materializer = SegmentItemsMaterializer::new(store);
    let node = LlmNode {
        output: "reply".into(),
        streaming: true,
        inputs: Vec::new(),
        min_start_delay_us: None,
        max_tokens: Some(8),
        program: Default::default(),
        request: Some(LlmRequestSpec::new(
            Some(tools),
            Some("selected-model".into()),
            Some(additional_body),
        )),
        recorded_assistant_response: None,
        current_turn_messages: None,
        metadata: BTreeMap::new(),
    };
    let node = LlmNode { program, ..node };
    let prompt = materializer
        .build(&graph, &node, BTreeMap::new())
        .expect("bound prompt");
    let request = materializer
        .materialize(&node, prompt)
        .expect("materialized request");

    assert_eq!(
        request.prompt.message_array().unwrap(),
        Bytes::from_static(br#"[{"role":"user","content":"keep-me"}]"#)
    );
    assert_eq!(
        request.tools,
        Some(Bytes::from_static(
            br#"[{"type":"function","function":{"name":"bash"}}]"#
        ))
    );
    assert_eq!(request.model.as_deref(), Some("selected-model"));
    assert_eq!(
        request.additional_body,
        Some(Bytes::from_static(
            br#"{"temperature":0.7,"parallel_tool_calls":true}"#
        ))
    );
    assert_eq!(request.max_tokens, Some(8));
    assert!(request.streaming);
}

#[test]
fn materializer_rejects_reserved_extra_body_keys() {
    let mut pool = LayeredSegmentBuilder::new();
    let additional_body = pool
        .intern_raw(Bytes::from(
            serde_json::to_vec(&json!({"messages": []})).expect("JSON"),
        ))
        .expect("additional-body segment");
    let materializer =
        SegmentItemsMaterializer::new(Arc::new(pool.freeze().expect("seal test store")));
    let node = LlmNode {
        output: "reply".into(),
        streaming: true,
        inputs: Vec::new(),
        min_start_delay_us: None,
        max_tokens: Some(8),
        program: Default::default(),
        request: Some(LlmRequestSpec::new(None, None, Some(additional_body))),
        recorded_assistant_response: None,
        current_turn_messages: None,
        metadata: BTreeMap::new(),
    };

    assert!(
        materializer
            .materialize(&node, GraphPrompt::empty())
            .is_err()
    );
}
