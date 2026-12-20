// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Terminal freezing against the native metrics observer.

use crate::hosted::binding::*;
use crate::hosted::*;
use aiperf_core::clock::SimClock;
use aiperf_core::model::exchange::dispatch::{ReplayTerminalStatus, RequestObserver};
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::metrics::observer_metadata::RequestMetricMetadata;
use aiperf_core::request_execution::dispatch::{
    IngestDemand, OperationControlPolicy, PendingRequestReport, ReportDemand,
};
use aiperf_results::metrics::observer::NativeMetricsObserver;
use std::rc::Rc;

fn frozen_error(reason: Option<CancelReason>) -> Option<ErrorDetails> {
    let observer = NativeMetricsObserver::new(
        Rc::new(SimClock::new()),
        0,
        aiperf_core::model::metrics::MetricsConfig::default(),
    );
    let uuid = uuid::Uuid::from_bytes([1; 16]);
    observer.register_metadata(uuid, RequestMetricMetadata::default());
    let mut report = PendingRequestReport::new(
        uuid,
        ReportDemand {
            ingest: IngestDemand::Consume,
            raw_exchange: false,
            response_capture: false,
        },
        OperationControlPolicy {
            context_overflow_substrings: std::sync::Arc::from(
                ["maximum context length".to_owned()],
            ),
            classify_context_overflow:
                aiperf_workloads::agentx::scenario::is_context_overflow_response,
        },
    );
    freeze_terminal(
        &observer,
        &mut report,
        TerminalStatus::Canceled,
        None,
        reason,
        SimInstant::from_nanos(10),
    )
    .expect("a canceled terminal freezes without a rejection cause");
    assert_eq!(
        report.settlement.unwrap().terminal,
        match reason {
            Some(CancelReason::Workload) => ReplayTerminalStatus::Canceled,
            Some(CancelReason::Configured) | None => ReplayTerminalStatus::Failed,
        },
        "typed cancellation reason selects the shared normalized settlement"
    );
    report.error_details
}

/// Configured cancellation is Failed/499; workload cancellation stays
/// Canceled with no configured-cancellation diagnostic.
#[test]
fn only_a_configured_cancellation_carries_the_cancellation_error() {
    let configured = frozen_error(Some(CancelReason::Configured))
        .expect("a configured cancellation is the request-cancellation error");
    assert_eq!(configured.code, Some(499), "{configured:?}");
    assert_eq!(
        configured.kind,
        aiperf_core::model::exchange::measure::ErrorKind::Cancelled,
        "{configured:?}"
    );
    assert!(
        frozen_error(Some(CancelReason::Workload)).is_none(),
        "a workload cancellation must not carry an error"
    );
}
