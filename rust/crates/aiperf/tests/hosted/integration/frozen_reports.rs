// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Engine terminals freeze through the live report lifecycle and serialize raw rows.

use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::credit::CreditPhase;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_core::model::metrics::observer_metadata::{
    NativeResponseMetadata, RequestMetricMetadata,
};
use aiperf_core::request_execution::dispatch::{
    IngestDemand, MeasuredContext, OperationControlPolicy, PendingRequestReport, ReportDemand,
};
use aiperf_core::request_execution::measure::{begin_measured_request, complete_request_report};
use aiperf_results::metrics::observer::NativeMetricsObserver;
use uuid::Uuid;

use crate::hosted_integration::{
    RejectionCause, SimInstant, TerminalStatus, binding::freeze_terminal,
};

#[tokio::test]
async fn typed_context_overflow_rejects_empty_substring_policy() {
    assert_control_mismatch(RejectionCause::ContextOverflow, &[], true, false).await;
}

#[tokio::test]
async fn typed_kv_capacity_rejects_colliding_substring_policy() {
    // Uppercase proves this uses the case-insensitive product matcher.
    assert_control_mismatch(RejectionCause::KvCapacity, &["CAPACITY"], false, true).await;
}

async fn assert_control_mismatch(
    cause: RejectionCause,
    needles: &[&str],
    expected: bool,
    actual: bool,
) {
    let clock = Rc::new(SimClock::new());
    let observer = NativeMetricsObserver::new(clock, 0, MetricsConfig::default());
    let policy = OperationControlPolicy {
        context_overflow_substrings: needles.iter().map(|needle| (*needle).to_owned()).collect(),
        classify_context_overflow: aiperf_workloads::agentx::scenario::is_context_overflow_response,
    };
    let demand = ReportDemand {
        ingest: IngestDemand::Consume,
        raw_exchange: false,
        response_capture: false,
    };
    let mut pending = PendingRequestReport::new(Uuid::from_u128(42), demand, policy);
    let result = freeze_terminal(
        &observer,
        &mut pending,
        TerminalStatus::Rejected,
        Some(cause),
        None,
        SimInstant::from_nanos(5),
    );
    let error = result.expect_err("typed rejection and text policy disagree; freezing must fail");
    assert_eq!(
        error.to_string(),
        format!(
            "engine terminal control mismatch: typed context_overflow={expected}, policy context_overflow={actual}"
        )
    );
    assert!(
        pending.settlement.is_none(),
        "mismatched classification must not settle a report"
    );
    assert!(
        complete_request_report(&observer, &mut pending)
            .await
            .is_err()
    );
}

#[tokio::test]
async fn stand_in_engine_freezes_every_terminal_and_preserves_raw_rows() {
    let clock = Rc::new(SimClock::new());
    let observer = NativeMetricsObserver::new(clock.clone(), 0, MetricsConfig::default());
    let demand = ReportDemand {
        ingest: IngestDemand::Consume,
        raw_exchange: false,
        response_capture: false,
    };
    let policy = OperationControlPolicy {
        context_overflow_substrings: Arc::from(["MAXIMUM CONTEXT LENGTH".to_owned()]),
        classify_context_overflow: aiperf_workloads::agentx::scenario::is_context_overflow_response,
    };
    let workload = [
        (TerminalStatus::Completed, None),
        (
            TerminalStatus::Rejected,
            Some(RejectionCause::ContextOverflow),
        ),
        (TerminalStatus::Rejected, Some(RejectionCause::KvCapacity)),
        (TerminalStatus::Rejected, None),
        (TerminalStatus::Canceled, None),
        (TerminalStatus::Failed, None),
        (TerminalStatus::Canceled, None),
    ];
    let mut raw_jsonl = String::new();
    for (index, (status, cause)) in workload.into_iter().enumerate() {
        let id = Uuid::from_u128(index as u128 + 1);
        let arrival = index as i64 * 100;
        clock.advance_to(arrival);
        begin_measured_request(
            &observer,
            id,
            &MeasuredContext {
                credit_phase: CreditPhase::Profiling,
                arrival_ns: arrival,
                input_length: 2,
                requested_output_length: 1,
                metadata: RequestMetricMetadata {
                    use_server_token_count: Some(false),
                    ..Default::default()
                },
                report: demand,
                control_policy: policy.clone(),
            },
        );
        let mut pending = PendingRequestReport::new(id, demand, policy.clone());
        if status == TerminalStatus::Completed {
            observer.on_admit(id, arrival + 1, 0);
            observer.on_token(id, arrival + 2);
        }
        let end = arrival + 5;
        pending.native_response = Some(NativeResponseMetadata {
            start_ns: Some(arrival),
            end_ns: Some(end),
            last_content_ns: (status == TerminalStatus::Completed).then_some(arrival + 2),
            cancellation_ns: (status == TerminalStatus::Canceled).then_some(end),
            ..Default::default()
        });
        clock.advance_to(end);
        freeze_terminal(
            &observer,
            &mut pending,
            status,
            cause,
            // The shared contract maps configured cancellation to Failed/499;
            // workload cancellation remains Canceled without that diagnostic.
            matches!(status, TerminalStatus::Canceled).then_some(if index == 6 {
                crate::hosted_integration::binding::CancelReason::Configured
            } else {
                crate::hosted_integration::binding::CancelReason::Workload
            }),
            SimInstant::from_nanos(end),
        )
        .unwrap();
        assert_eq!(
            pending.control.unwrap().context_overflow,
            cause == Some(RejectionCause::ContextOverflow)
        );
        let ready = complete_request_report(&observer, &mut pending)
            .await
            .unwrap();
        let row = ready.ingest.unwrap();
        raw_jsonl.push_str(&serde_json::to_string(&row).unwrap());
        raw_jsonl.push('\n');
    }
    // Inspect the actual serialized per-request records, not a summary or a
    // parallel fixture that could accidentally hide an InvalidLifecycle error.
    let rows: Vec<serde_json::Value> = raw_jsonl
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    assert_eq!(rows.len(), 7);
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row["end_ns"], index as i64 * 100 + 5);
        assert_eq!(row["canceled"], index == 4);
        assert_eq!(row["context_overflow"], index == 1);
        assert_eq!(row["errored"], matches!(index, 1..=3 | 5..=6));
    }
    assert_eq!(rows[6]["error_details"]["code"], 499);
    assert_eq!(rows[6]["cancellation_observed_ns"], 605);
    assert!(rows[0]["error_details"].is_null());
    assert_eq!(rows[0]["first_token_ns"], 2);
    assert_eq!(
        rows[1]["error_details"]["message"],
        "maximum context length exceeded"
    );
    assert_eq!(
        rows[2]["error_details"]["message"],
        "simulated engine KV capacity exhausted"
    );
    assert_eq!(
        rows[3]["error_details"]["message"],
        "simulated engine rejected request"
    );
    assert!(
        rows[4]["error_details"].is_null(),
        "a workload cancellation settles as Canceled without a cancellation error"
    );
    assert_eq!(
        rows[5]["error_details"]["message"],
        "simulated engine failed request"
    );
    assert!(observer.finish_with_records().records.is_empty());
}
