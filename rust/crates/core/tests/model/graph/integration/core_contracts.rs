// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::sync::Arc;

use aiperf_core::model::exchange::wire::OpenAiChatMessage;
use aiperf_core::model::graph::body::{decode_additional_body_wire, validate_additional_body};
use aiperf_core::model::graph::driver::{
    AgentContinuationSpec, TraceDelegationSpec, TraceDriverSpec,
};
use aiperf_core::model::graph::input::{
    ConcurrentWindow, GraphInputBundle, GraphInputMetadata, GraphInputWarning,
};
use aiperf_core::model::graph::model::GraphRecord;
use aiperf_core::model::graph::segment::intern_message;
use aiperf_core::model::graph::timing::{
    TimingRangeError, checked_add_microseconds, validate_microseconds,
};
use aiperf_core::model::graph::validate::{validate, validate_detailed};
use aiperf_core::segment_store::LayeredSegmentStore;
use aiperf_core::segment_store::{LayeredSegmentBuilder, SegmentStore};
use serde_json::{Map, Value, json};

#[test]
fn driver_wire_rejects_unknown_fields_and_omits_trusted_provenance() {
    let error = serde_json::from_value::<TraceDriverSpec>(json!({
        "kind": "static_graph",
        "unknown": true
    }))
    .expect_err("unknown driver fields must fail closed");
    assert!(error.to_string().contains("unknown field `unknown`"));

    let spec = TraceDriverSpec::static_graph().with_source_provenance(
        "source".into(),
        b"snapshot",
        "projection".into(),
        "control".into(),
    );
    assert_eq!(
        serde_json::to_value(&spec).unwrap(),
        json!({
            "kind": "static_graph",
            "data": {},
            "continuation": {"kind": "fresh"},
            "delegation": "none"
        })
    );
    assert!(!spec.is_static_graph());
    assert!(
        !TraceDriverSpec::static_graph()
            .with_continuation(AgentContinuationSpec::Load {
                trajectory: "t".into()
            })
            .is_static_graph()
    );
    assert!(
        !TraceDriverSpec::static_graph()
            .with_delegation()
            .is_static_graph()
    );
    assert_eq!(TraceDelegationSpec::default(), TraceDelegationSpec::None);
}

#[test]
fn compiler_bundle_preserves_warning_order_and_concurrent_window_meaning() {
    let segments: Arc<dyn SegmentStore> = Arc::new(LayeredSegmentStore::default());
    let warnings = vec![
        GraphInputWarning::new("first", BTreeMap::from([("index".into(), "1".into())])),
        GraphInputWarning::new("second", BTreeMap::new()),
    ];
    let bundle = GraphInputBundle {
        programs: Vec::new(),
        segments: Arc::clone(&segments),
        metadata: GraphInputMetadata {
            format: "fixture".into(),
            root_count: 0,
            node_count: 0,
            warning_facts: warnings.clone(),
        },
        concurrent_windows: Some(Vec::new()),
    };
    assert_eq!(bundle.metadata.warning_facts, warnings);
    assert!(
        bundle
            .concurrent_windows
            .as_ref()
            .is_some_and(Vec::is_empty)
    );

    let window = ConcurrentWindow {
        window_index: 7,
        segments,
        partial_graph: GraphRecord::default(),
    };
    let rendered = format!("{window:?}");
    assert!(rendered.contains("\"Arc<dyn SegmentStore>\""));
    assert!(rendered.contains("window_index: 7"));
}

#[test]
fn finite_timing_and_structural_diagnostics_keep_stable_order_and_codes() {
    assert_eq!(
        validate_microseconds(f64::NAN),
        Err(TimingRangeError::NonFinite)
    );
    assert_eq!(
        checked_add_microseconds(5.0e15, 5.0e15),
        Err(TimingRangeError::OutsideI64Nanoseconds)
    );

    let mut graph: GraphRecord = serde_json::from_value(json!({
        "state": {"out": {}},
        "nodes": {"n": {"output": "out"}},
        "edges": [
            {"source": "START", "target": "n"},
            {"source": "n", "target": "n"}
        ]
    }))
    .unwrap();
    graph.edges[0].delay_after_predecessor_us = Some(f64::NAN);

    let issues = validate_detailed(&graph);
    assert_eq!(
        issues
            .iter()
            .map(|issue| issue.code.as_str())
            .collect::<Vec<_>>(),
        vec!["graph-cycle", "non-finite-timing"]
    );
    assert_eq!(issues[0].location.as_deref(), Some("graph.edges"));
    assert!(
        validate(&graph)
            .iter()
            .any(|error| error.0 == issues[0].message)
    );
}

#[test]
fn additional_body_validation_preserves_wire_and_protected_field_errors() {
    let wire = br#"{ "temperature": 0.25, "metadata": {"tag":"x"} }"#;
    let decoded = decode_additional_body_wire(wire, "additional body").unwrap();
    assert_eq!(decoded["temperature"], json!(0.25));
    assert_eq!(decoded["metadata"], json!({"tag": "x"}));

    assert_eq!(
        decode_additional_body_wire(b"[]", "additional body")
            .unwrap_err()
            .to_string(),
        "additional body must be a JSON object"
    );
    assert!(
        decode_additional_body_wire(b"{", "additional body")
            .unwrap_err()
            .to_string()
            .starts_with("additional body is not JSON:")
    );

    for field in [
        "api_base",
        "api_key",
        "custom_llm_provider",
        "max_tokens",
        "messages",
        "model",
        "stream",
        "stream_options",
        "timeout",
        "tools",
    ] {
        let body = Map::from_iter([(field.to_string(), Value::Null)]);
        assert_eq!(
            validate_additional_body(&body, "recorded request")
                .unwrap_err()
                .to_string(),
            format!("recorded request may not override protected request field {field:?}")
        );
    }
}

/// Deterministic byte tokenizer: segment identity does not depend on which
/// tokenizer produced the token ids, only on their determinism.
struct ByteTokenizer;

impl aiperf_core::model::exchange::TextTokenizer for ByteTokenizer {
    fn encode(&self, text: &str) -> aiperf_core::model::exchange::TokenizerResult<Vec<u32>> {
        Ok(text.bytes().map(u32::from).collect())
    }
    fn decode(&self, token_ids: &[u32]) -> aiperf_core::model::exchange::TokenizerResult<String> {
        Ok(token_ids
            .iter()
            .filter_map(|id| char::from_u32(*id))
            .collect())
    }
    fn bos_token_id(&self) -> Option<u32> {
        None
    }
    fn eos_token_id(&self) -> Option<u32> {
        None
    }
    fn name(&self) -> &str {
        "byte"
    }
}

#[test]
fn prompt_segment_construction_keeps_prefix_sensitive_identity() {
    let tokenizer = ByteTokenizer;
    let mut store = LayeredSegmentBuilder::new();
    let system = intern_message(
        &mut store,
        &OpenAiChatMessage::new("system", "S"),
        &tokenizer,
    )
    .unwrap();
    let child = intern_message(
        &mut store,
        &OpenAiChatMessage::new("user", "hi"),
        &tokenizer,
    )
    .unwrap();
    let duplicate = intern_message(
        &mut store,
        &OpenAiChatMessage::new("user", "hi"),
        &tokenizer,
    )
    .unwrap();
    let root = intern_message(
        &mut store,
        &OpenAiChatMessage::new("user", "hi"),
        &tokenizer,
    )
    .unwrap();
    assert_eq!(child, duplicate);
    assert_eq!(child, root);

    // Pin the serialized bytes independently of the message implementation.
    use aiperf_core::model::exchange::TextTokenizer;
    let mut golden = LayeredSegmentBuilder::new();
    let system_wire = br#"{"role":"system","content":"S"}"#;
    let user_wire = br#"{"role":"user","content":"hi"}"#;
    let golden_system = golden
        .intern_message(
            "system",
            system_wire.as_slice(),
            tokenizer
                .encode(std::str::from_utf8(system_wire).unwrap())
                .unwrap(),
        )
        .unwrap();
    let golden_child = golden
        .intern_message(
            "user",
            user_wire.as_slice(),
            tokenizer
                .encode(std::str::from_utf8(user_wire).unwrap())
                .unwrap(),
        )
        .unwrap();
    let golden_root = golden
        .intern_message(
            "user",
            user_wire.as_slice(),
            tokenizer
                .encode(std::str::from_utf8(user_wire).unwrap())
                .unwrap(),
        )
        .unwrap();
    let actual = store.freeze().unwrap();
    let golden = golden.freeze().unwrap();
    for (handle, expected) in [
        (system, golden_system),
        (child, golden_child),
        (root, golden_root),
    ] {
        assert_eq!(
            actual.canonical_id(handle).unwrap(),
            golden.canonical_id(expected).unwrap()
        );
        assert_eq!(
            actual.bytes(actual.view(handle).unwrap()).unwrap(),
            golden.bytes(golden.view(expected).unwrap()).unwrap()
        );
        assert_eq!(
            actual.required_node(handle).unwrap().metadata,
            golden.required_node(expected).unwrap().metadata,
        );
    }
}
