// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Autonomous two-group capture -> records codec -> controller merge regression.
//! This drives real issue-slot assignment and retained capture, not an HTTP or
//! process-launch test. The two captures have explicit, independent issuers.

use std::{collections::HashMap, rc::Rc};

use aiperf_core::clock::SimClock;
use aiperf_core::dispatch::turn::TurnToSend;
use aiperf_core::model::distributed::{DistributedAutonomousIssuer, ModuloWorkerGroupPartition};
use aiperf_core::model::exchange::{
    credit::{CreditPhase, IssuedCredit, TurnAccounting},
    dispatch::TurnRecordProcessor,
};
use aiperf_core::model::metrics::{ExportContext, MetricsConfig, Phase, RecordIngest};
use aiperf_core::protocol::protocol_dto::PhaseSpec;
use aiperf_engine::capture::execute::{
    capture::{CapturePhaseProcessor, RunCapture},
    capture_service::RunCapturePolicy,
};
use aiperf_engine::distributed::shard::{
    RecordsMergeError, RecordsShardPartition, merge_records_in_global_order,
};
use aiperf_engine::phase::sharded_scheduled::compute_phase_ordinal_bases;
use aiperf_workloads::scheduled_phase::policy::metrics_phase;
use aiperf_workloads::scheduling::phase_identity::phase_identities;
use serde_json::json;
use uuid::Uuid;

fn turn(uuid: Uuid) -> TurnToSend {
    TurnToSend {
        cache_bust: None,
        is_spawn: false,
        credit_phase: CreditPhase::Profiling,
        uuid,
        effective_model: None,
        conversation_id: "conversation".into(),
        x_correlation_id: "session".into(),
        request_correlation_id: "request".into(),
        turn_index: 0,
        num_turns: 1,
        input_length: 4,
        input_tokens: Some(4),
        max_output_tokens: 2,
        max_output_tokens_authored: true,
        messages: Vec::new(),
        request_body: None,
        request_headers: Default::default(),
        request_parameters: Default::default(),
        endpoint_path: None,
        endpoint: aiperf_core::model::exchange::credit::TurnEndpoint::Prepared(
            aiperf_core::model::exchange::credit::PreparedEndpointReference {
                key: aiperf_core::model::exchange::endpoint_models::EndpointKey::from_index(0),
                endpoint_id: aiperf_core::registry::EndpointId::new("chat").unwrap(),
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
            conversation_id: "conversation".into(),
            x_correlation_id: "session".into(),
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
        accounting: TurnAccounting::Session,
        cache_bust_marker: None,
        cache_bust_target: None,
        outside_slice: false,
        slice_lane: None,
        output_token_limit_override: None,
        current_turn_boundary: None,
    }
}

#[test]
fn shared_role_captures_tile_and_merge_in_authored_order_and_reject_duplicates() {
    let phases: Vec<PhaseSpec> = serde_json::from_value(json!([
        {"type": "concurrency", "name": "warmup", "exclude_from_results": true, "requests": 4, "concurrency": 1},
        {"type": "concurrency", "name": "profiling", "exclude_from_results": false, "requests": 6, "concurrency": 1},
        {"type": "concurrency", "name": "recovery", "exclude_from_results": true, "requests": 4, "concurrency": 1}
    ]))
    .unwrap();
    let identities = phase_identities(&phases, &[]);
    assert_eq!(metrics_phase(&phases[0]).unwrap(), Phase::Warmup);
    assert_eq!(metrics_phase(&phases[2]).unwrap(), Phase::Warmup);
    let bases = compute_phase_ordinal_bases(&phases).unwrap();
    assert_eq!(bases["warmup"], 0);
    assert_eq!(bases["profiling"], 4);
    assert_eq!(bases["recovery"], 10);
    let mut partitions = Vec::new();
    for group in 0..2 {
        let capture = Rc::new(RunCapture::from_policy(
            Rc::new(SimClock::new()),
            0,
            MetricsConfig::default(),
            RunCapturePolicy {
                is_raw_enabled: false,
                needs_live_record: false,
                needs_adaptive_record: false,
                is_exact_fold: false,
                drops_agentic_overflow_records: false,
            },
            Rc::new(DistributedAutonomousIssuer::new(
                ModuloWorkerGroupPartition::new(group, 2).unwrap(),
            )),
            bases.clone(),
        ));
        let mut drained = Vec::new();
        let mut issued = HashMap::new();
        for (phase, identity) in phases.iter().zip(&identities) {
            let role = metrics_phase(phase).unwrap();
            let processor = CapturePhaseProcessor {
                capture: capture.clone(),
                phase: role,
                identity: identity.clone(),
                has_credit_timestamp: true,
                fanout: None,
            };
            for within in 0..phase.common().requests.unwrap() / 2 {
                let uuid = Uuid::from_u128(
                    1 + u128::from(group) * 100
                        + identity.phase_index as u128 * 10
                        + u128::from(within),
                );
                let credit = IssuedCredit::new(
                    within,
                    0,
                    uuid,
                    "conversation".into(),
                    "session".into(),
                    "request".into(),
                    0,
                    1,
                    4,
                    Some(4),
                    2,
                    None,
                    None,
                    0,
                    None,
                    None,
                    TurnAccounting::Session,
                );
                processor.on_issue(&credit);
                capture.begin(&turn(uuid));
                issued.insert(uuid, 0);
                let mut record = RecordIngest::minimal(0, 1, role);
                record.phase_index = Some(identity.phase_index);
                record.phase_name = Some(identity.phase_name.clone());
                drained.push((uuid, record));
            }
        }
        let records: Vec<_> = capture
            .finish(&issued, drained)
            .unwrap()
            .into_iter()
            .map(|record| record.ingest)
            .collect();
        let expected: Vec<_> = [0, 2, 4, 6, 8, 10, 12]
            .into_iter()
            .map(|base| Some(base + group as usize))
            .collect();
        assert_eq!(
            records
                .iter()
                .map(|r| r.global_dispatch_index)
                .collect::<Vec<_>>(),
            expected
        );
        // Carry the actual captured records through the production wire codec.
        let sent = RecordsShardPartition::new(group, records);
        partitions.push(RecordsShardPartition::from_bytes(&sent.to_bytes().unwrap()).unwrap());
    }
    // Validate the raw incoming identity space, before merge can re-densify gaps.
    let mut incoming: Vec<_> = partitions
        .iter()
        .flat_map(|p| p.records())
        .map(|r| r.global_dispatch_index.unwrap())
        .collect();
    incoming.sort_unstable();
    assert_eq!(incoming, (0..14).collect::<Vec<_>>());
    let merged =
        merge_records_in_global_order(MetricsConfig::default(), partitions.clone()).unwrap();
    assert_eq!(merged.column_store().ingested_count(), 14);
    for (index, range) in [0..4, 4..10, 10..14].into_iter().enumerate() {
        let mut context = ExportContext::phase(metrics_phase(&phases[index]).unwrap());
        context.phase_index = Some(index);
        let rows: Vec<_> = merged
            .column_store()
            .mask_for(&context)
            .into_iter()
            .enumerate()
            .filter_map(|(row, selected)| selected.then_some(row))
            .collect();
        assert_eq!(rows, range.collect::<Vec<_>>());
    }
    // A corrupt peer must still be rejected, not silently re-numbered by merge.
    let mut duplicate = partitions[1].records().to_vec();
    duplicate[0].request_index = Some(0);
    duplicate[0].global_dispatch_index = Some(0);
    let error = merge_records_in_global_order(
        MetricsConfig::default(),
        vec![
            partitions.remove(0),
            RecordsShardPartition::new(1, duplicate),
        ],
    )
    .unwrap_err();
    assert_eq!(error, RecordsMergeError::DuplicateOrdinal(0));
}
