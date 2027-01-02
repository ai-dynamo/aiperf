// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authored native capture fixtures.

use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::TurnAccounting;
use std::rc::Rc;
use uuid::Uuid;

/// A minimal dispatch-ready turn whose DAG identity the caller overrides
/// (every field the metadata builder does not read stays at its default).
pub fn dag_turn(agent_depth: u32, parent: Option<&str>, root: Option<&str>) -> TurnToSend {
    TurnToSend {
        cache_bust: None,
        is_spawn: false,
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        uuid: Uuid::from_u128(0xDA6),
        effective_model: None,
        conversation_id: "conversation".to_string(),
        x_correlation_id: "session".to_string(),
        request_correlation_id: "session".to_string(),
        turn_index: 1,
        num_turns: 3,
        input_length: 4,
        input_tokens: Some(4),
        max_output_tokens: 2,
        max_output_tokens_authored: true,
        messages: Vec::new(),
        request_body: None,
        request_headers: aiperf_core::model::exchange::headers::HeaderList::new(),
        request_parameters: aiperf_core::model::exchange::query::QueryParams::new(),
        endpoint_path: None,
        endpoint: aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
            aiperf_core::model::exchange::credit::PreparedEndpointReference {
                key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                endpoint_id: aiperf_core::registry::EndpointId::new("kserve_v2_infer").unwrap(),
            },
        ),
        streaming: false,
        audio_duration_seconds: None,
        image_count: None,
        num_choices: None,
        timestamp_ms: None,
        delay_ms: None,
        trace_hash_ids: None,
        raw_token_ids: None,
        data_policy: aiperf_core::model::exchange::credit::TurnDataPolicy::ordinary(),
        response_capture: aiperf_core::model::exchange::transport::ResponseCapture::Auto,
        cancel_after_ns: None,
        url_index: None,
        deferred_body: false,
        session: aiperf_core::dispatch::turn::SampledSession {
            conversation_id: "conversation".to_string(),
            x_correlation_id: "session".to_string(),
            backend: Rc::new(aiperf_workloads::multiturn::AuthoredTurnBackend {
                planned_turns: 3,
                is_owner_managed: false,
            }),
        },
        generate: None,
        source_kind: None,
        replay_source: None,
        agent_depth,
        parent_correlation_id: parent.map(str::to_string),
        root_correlation_id: root.map(str::to_string),
        // Metadata-export helper, not a delegate child: root accounting,
        // matching the agentic-replay divergence (`agent_depth > 0` turns
        // keep `Session`).
        accounting: TurnAccounting::Session,
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        current_turn_boundary: None,
    }
}
