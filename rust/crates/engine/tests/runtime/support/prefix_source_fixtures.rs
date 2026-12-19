// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Original authored AgentX source and independent prefix-ratio fixtures.

use aiperf_core::endpoints::{EndpointRegistry, PreparedEndpointTable, RawEndpointConfig};
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::metrics::AccumulatorSummary;
use aiperf_core::model::report::metric_tag::MetricTagId;
use aiperf_core::registry::EndpointId;
use aiperf_workloads::agentx::{
    loader::{ReconstructedConversation, ReconstructedTurn},
    synth::ChatMessage,
};
use aiperf_workloads::multiturn::{
    ConversationSource, NativeDatasetConversationSource, PreparedEndpointTableResolver,
    prepare_resident_dataset,
};
use std::rc::Rc;

pub fn conversations() -> Vec<ReconstructedConversation> {
    let timing = [
        (0.0, None),
        (10.0, Some(9.0)),
        (20.0, Some(9.0)),
        (30.0, Some(9.0)),
        (1031.0, Some(1000.0)),
        (1035.0, Some(3.0)),
        (3036.0, Some(2000.0)),
    ];
    vec![ReconstructedConversation {
        session_id: "root".into(),
        replay_scope_id: "root".into(),
        parent_conversation_id: None,
        turns: timing
            .into_iter()
            .enumerate()
            .map(|(index, (timestamp_ms, delay_ms))| ReconstructedTurn {
                timestamp_ms: Some(timestamp_ms),
                delay_ms,
                api_time_ms: Some(1.0),
                source_trace_id: "pair03-source".into(),
                // Source coordinates deliberately differ from original Vec positions.
                source_outer_idx: 90 + index as i64,
                source_inner_idx: None,
                source_kind: "weka_main".into(),
                model: "test-model".into(),
                max_tokens: 1,
                raw_messages: vec![ChatMessage::plain("user", format!("turn-{index}"))],
                reset_context: false,
                theoretical_prefix_cache_hit_blocks: 0,
                theoretical_prefix_cache_total_blocks: 1,
                input_kind: None,
                spawn_branch: Vec::new(),
                join_prerequisite: Vec::new(),
            })
            .collect(),
    }]
}

pub fn native_source_from_dataset(
    dataset: aiperf_workloads::dataset::Dataset,
) -> Box<dyn ConversationSource> {
    let endpoint_id = EndpointId::new("chat").unwrap();
    let endpoint = EndpointRegistry::builtin()
        .unwrap()
        .prepare(
            &endpoint_id,
            RawEndpointConfig {
                streaming: true,
                use_server_token_count: true,
                ..Default::default()
            },
        )
        .unwrap();
    let mut table = PreparedEndpointTable::new();
    let key = table.push(endpoint).unwrap();
    let resolver = Rc::new(
        PreparedEndpointTableResolver::single(
            Rc::new(table),
            PreparedEndpointReference { key, endpoint_id },
        )
        .unwrap(),
    );
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        "test-model",
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .unwrap();
    Box::new(
        NativeDatasetConversationSource::sequential_with_prepared_resolver(
            aiperf_workloads::dataset::ResidentDatasetView::full(resident),
            "test-model",
            1,
            resolver,
        )
        .unwrap(),
    )
}

pub fn assert_ratio(summary: &AccumulatorSummary, hits: u64, total: u64) {
    let result = summary
        .result(MetricTagId::TheoreticalPrefixCacheHit)
        .unwrap();
    let aiperf_core::model::metrics::MetricResultData::Ratio(stats) = &result.data else {
        panic!("expected block ratio, got {result:?}");
    };
    assert_eq!(result.unit, "%");
    assert_eq!(stats.sum, hits);
    assert_eq!(stats.count, total);
    assert_eq!(stats.avg.as_f64(), Some(100.0 * hits as f64 / total as f64));
}
