// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual turn, report and control fixtures for native cancellation accounting.

use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::exchange::credit::PreparedEndpointReference;
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::registry::EndpointId;
use aiperf_core::request_execution::dispatch::{RequestExecutor, RequestReportDelivery};
use std::{rc::Rc, sync::Arc};
use tokio::sync::mpsc;
use uuid::Uuid;

pub(crate) fn control_policy() -> aiperf_core::request_execution::dispatch::OperationControlPolicy {
    aiperf_core::request_execution::dispatch::OperationControlPolicy {
        context_overflow_substrings: Arc::from([]),
        classify_context_overflow: aiperf_workloads::agentx::scenario::is_context_overflow_response,
    }
}

pub(crate) fn report_channel(
    executor: &dyn RequestExecutor,
    origin: i64,
) -> mpsc::UnboundedReceiver<RequestReportDelivery> {
    let (sender, receiver) = mpsc::unbounded_channel();
    executor
        .configure_measurement(MetricsConfig::default(), origin, sender)
        .unwrap();
    receiver
}

pub(crate) async fn accept_reports(
    receiver: &mut mpsc::UnboundedReceiver<RequestReportDelivery>,
    expected: usize,
) -> Vec<aiperf_core::request_execution::dispatch::ReadyRequestReport> {
    let mut seen = std::collections::HashSet::new();
    let mut reports = Vec::with_capacity(expected);
    for _ in 0..expected {
        let delivery = receiver
            .recv()
            .await
            .expect("accepted report was delivered");
        assert!(
            seen.insert(delivery.uuid),
            "report UUID was delivered twice"
        );
        let receipt = delivery
            .result
            .as_ref()
            .map(|ready| ready.receipt)
            .map_err(Clone::clone);
        delivery
            .accepted
            .send(receipt)
            .expect("backend retained report acknowledgement");
        reports.push(delivery.result.expect("request report completed"));
    }
    reports
}

pub(crate) fn scheduled_turn() -> TurnToSend {
    TurnToSend {
        cache_bust: None,
        is_spawn: false,
        credit_phase: aiperf_core::model::exchange::credit::CreditPhase::Profiling,
        uuid: Uuid::new_v4(),
        effective_model: None,
        conversation_id: "conversation".to_string(),
        x_correlation_id: "session".to_string(),
        request_correlation_id: "session".to_string(),
        turn_index: 0,
        num_turns: 1,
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
            PreparedEndpointReference {
                key: EndpointKey::from_index(0),
                endpoint_id: EndpointId::new("chat").unwrap(),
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
                planned_turns: 1,
                is_owner_managed: false,
            }),
        },
        generate: None,
        source_kind: None,
        replay_source: None,
        agent_depth: 0,
        parent_correlation_id: None,
        root_correlation_id: None,
        accounting: aiperf_core::model::exchange::credit::TurnAccounting::Session,
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        current_turn_boundary: None,
    }
}
