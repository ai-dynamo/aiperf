// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Measurement observer backed by a worker-local [`TraceCollector`].
//!
//! The observer is a pure recorder — it does not own a clock. Callers supply
//! millisecond timestamps from one shared time source so arrival, admission,
//! and token events use the same timeline.

use std::{cell::RefCell, rc::Rc};

use uuid::Uuid;

use super::collector::{ReplayTerminalStatus, TraceCollector, TraceSimulationReport};
use crate::model::exchange::dispatch::{
    ObservedEndpointMetrics, ObservedLoadReport, ObservedRoundTripMetrics,
    ObservedSpecDecodeAcceptance, ObservedTokenKind, ObservedTransportRoute, ObservedUsage,
    RequestObserver,
};
use crate::model::metrics::observer_metadata::{NativeResponseMetadata, RequestMetricMetadata};

/// Collects measurement events from any sink into one `TraceCollector`.
pub struct CollectorObserver {
    inner: RefCell<TraceCollector>,
}

impl CollectorObserver {
    /// Create an observer. When `capture_records` is true, the collector retains
    /// per-request detail for later record emission.
    pub fn new(capture_records: bool) -> Self {
        let mut collector = TraceCollector::default();
        collector.set_capture_per_request(capture_records);
        Self {
            inner: RefCell::new(collector),
        }
    }

    /// Produce the report, draining the accumulated collector. `wall_ms` is the
    /// total run duration in milliseconds on the shared timeline.
    pub fn finish(&self, wall_ms: f64) -> TraceSimulationReport {
        self.take().finish().with_wall_time_ms(wall_ms)
    }

    /// Drain the collector, leaving a fresh empty one in its place.
    pub fn take(&self) -> TraceCollector {
        std::mem::take(&mut *self.inner.borrow_mut())
    }
}

/// Convert a run-relative observer nanosecond to the millisecond the
/// [`TraceCollector`](crate::dispatch::collector::TraceCollector) reports in.
///
/// The observer trait carries integer nanoseconds. This collector's
/// own output format is milliseconds, so the conversion happens once here, at
/// the boundary of the one consumer that wants it, rather than on the seam
/// every transport and observer shares.
#[inline]
fn to_ms(ns: i64) -> f64 {
    ns as f64 / 1_000_000.0
}

impl RequestObserver for CollectorObserver {
    fn on_arrival(&self, u: Uuid, a: i64, i: usize, o: usize) {
        self.inner.borrow_mut().on_arrival(u, to_ms(a), i, o);
    }
    fn on_admit(&self, u: Uuid, a: i64, r: usize) {
        self.inner.borrow_mut().on_admit(u, to_ms(a), r);
    }
    fn on_token(&self, u: Uuid, at: i64) {
        self.inner.borrow_mut().on_token(u, to_ms(at));
    }
    fn on_output_tokens(&self, u: Uuid, at_ns: i64, tokens: u64) {
        let Ok(tokens) = usize::try_from(tokens) else {
            return;
        };
        self.inner
            .borrow_mut()
            .on_counted_frame(u, to_ms(at_ns), tokens);
    }
    fn on_empty_content_frame(&self, u: Uuid, at_ns: i64) {
        self.inner.borrow_mut().on_counted_frame(u, to_ms(at_ns), 0);
    }
    fn on_terminal(&self, u: Uuid, s: ReplayTerminalStatus) {
        self.inner.borrow_mut().on_terminal(u, s);
    }
    fn on_terminal_at(&self, u: Uuid, s: ReplayTerminalStatus, at_ns: i64) {
        self.inner.borrow_mut().on_terminal_at(u, to_ms(at_ns), s);
    }
}

/// Local-loop fan-out that delivers each observer callback to every delegate.
pub struct ObserverTee {
    delegates: Vec<Rc<dyn RequestObserver>>,
}

impl ObserverTee {
    /// Creates a fan-out observer in deterministic delegate order.
    pub fn new(delegates: Vec<Rc<dyn RequestObserver>>) -> Self {
        Self { delegates }
    }
}

impl RequestObserver for ObserverTee {
    fn on_arrival(&self, uuid: Uuid, at_ns: i64, input: usize, output: usize) {
        for delegate in &self.delegates {
            delegate.on_arrival(uuid, at_ns, input, output);
        }
    }

    fn on_admit(&self, uuid: Uuid, at_ns: i64, reused_input_tokens: usize) {
        for delegate in &self.delegates {
            delegate.on_admit(uuid, at_ns, reused_input_tokens);
        }
    }

    fn on_token(&self, uuid: Uuid, at_ns: i64) {
        for delegate in &self.delegates {
            delegate.on_token(uuid, at_ns);
        }
    }

    fn on_classified_token(&self, uuid: Uuid, at_ns: i64, kind: ObservedTokenKind) {
        for delegate in &self.delegates {
            delegate.on_classified_token(uuid, at_ns, kind);
        }
    }

    fn on_output_tokens(&self, uuid: Uuid, at_ns: i64, tokens: u64) {
        for delegate in &self.delegates {
            delegate.on_output_tokens(uuid, at_ns, tokens);
        }
    }

    fn on_server_token_count(&self, uuid: Uuid) {
        for delegate in &self.delegates {
            delegate.on_server_token_count(uuid);
        }
    }

    fn on_empty_content_frame(&self, uuid: Uuid, at_ns: i64) {
        for delegate in &self.delegates {
            delegate.on_empty_content_frame(uuid, at_ns);
        }
    }

    fn on_usage(&self, uuid: Uuid, usage: ObservedUsage) {
        for delegate in &self.delegates {
            delegate.on_usage(uuid, usage);
        }
    }

    fn on_spec_decode_acceptance(&self, uuid: Uuid, acceptance: &ObservedSpecDecodeAcceptance) {
        for delegate in &self.delegates {
            delegate.on_spec_decode_acceptance(uuid, acceptance);
        }
    }

    fn on_spec_decode_zero_step(&self, uuid: Uuid) {
        for delegate in &self.delegates {
            delegate.on_spec_decode_zero_step(uuid);
        }
    }

    fn on_load_report(&self, uuid: Uuid, report: &ObservedLoadReport) {
        for delegate in &self.delegates {
            delegate.on_load_report(uuid, report);
        }
    }

    fn on_token_eligibility(&self, uuid: Uuid, input_token_eligible: bool, produces_tokens: bool) {
        for delegate in &self.delegates {
            delegate.on_token_eligibility(uuid, input_token_eligible, produces_tokens);
        }
    }

    fn on_endpoint_metrics(&self, uuid: Uuid, metrics: ObservedEndpointMetrics) {
        for delegate in &self.delegates {
            delegate.on_endpoint_metrics(uuid, metrics);
        }
    }

    fn on_round_trip_metrics(&self, uuid: Uuid, metrics: ObservedRoundTripMetrics) {
        for delegate in &self.delegates {
            delegate.on_round_trip_metrics(uuid, metrics);
        }
    }

    fn on_transport_route(&self, uuid: Uuid, route: ObservedTransportRoute) {
        for delegate in &self.delegates {
            delegate.on_transport_route(uuid, route);
        }
    }

    fn on_visible_output_tokens(
        &self,
        uuid: Uuid,
        output_tokens: Option<usize>,
        reasoning_tokens: Option<usize>,
    ) {
        for delegate in &self.delegates {
            delegate.on_visible_output_tokens(uuid, output_tokens, reasoning_tokens);
        }
    }

    fn on_input_tokens(&self, uuid: Uuid, input_tokens: Option<usize>) {
        for delegate in &self.delegates {
            delegate.on_input_tokens(uuid, input_tokens);
        }
    }

    fn on_operation_settled(
        &self,
        uuid: Uuid,
        terminal: ReplayTerminalStatus,
        original_start_ns: i64,
        original_end_ns: i64,
    ) {
        for delegate in &self.delegates {
            delegate.on_operation_settled(uuid, terminal, original_start_ns, original_end_ns);
        }
    }

    fn on_response_settled(&self, uuid: Uuid) {
        for delegate in &self.delegates {
            delegate.on_response_settled(uuid);
        }
    }

    fn is_response_settled(&self, uuid: Uuid) -> bool {
        self.delegates
            .iter()
            .any(|delegate| delegate.is_response_settled(uuid))
    }

    fn on_terminal(&self, uuid: Uuid, status: ReplayTerminalStatus) {
        for delegate in &self.delegates {
            delegate.on_terminal(uuid, status);
        }
    }

    fn on_terminal_at(&self, uuid: Uuid, status: ReplayTerminalStatus, at_ns: i64) {
        for delegate in &self.delegates {
            delegate.on_terminal_at(uuid, status, at_ns);
        }
    }

    fn register_metadata(&self, uuid: Uuid, metadata: RequestMetricMetadata) {
        for delegate in &self.delegates {
            delegate.register_metadata(uuid, metadata.clone());
        }
    }

    fn record_response(&self, uuid: Uuid, response: NativeResponseMetadata) {
        for delegate in &self.delegates {
            delegate.record_response(uuid, response.clone());
        }
    }

    fn retains_record_dimensions(&self) -> bool {
        self.delegates
            .iter()
            .any(|delegate| delegate.retains_record_dimensions())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn live_observer_emits_supported_fields_and_compatibility_defaults() {
        let observer = CollectorObserver::new(true);
        let request = Uuid::from_u128(1);
        let observer_api: &dyn RequestObserver = &observer;

        observer_api.on_arrival(request, 10000000, 8, 2);
        observer_api.on_admit(request, 12000000, 3);
        observer_api.on_token(request, 15000000);
        observer_api.on_token(request, 20000000);
        observer_api.on_terminal(request, ReplayTerminalStatus::Completed);

        let report = observer.finish(25.0);
        let summary = serde_json::to_value(&report).expect("report must serialize");
        let record = serde_json::to_value(&report.per_request[0]).expect("record must serialize");

        assert_eq!(summary["completed_requests"], 1);
        assert_eq!(summary["total_input_tokens"], 8);
        assert_eq!(summary["total_output_tokens"], 2);
        assert_eq!(summary["prefill_worker_seconds"], 0.0);
        assert_eq!(summary["decode_worker_seconds"], 0.0);
        assert_eq!(summary["prefill_gpus_per_worker"], 0);
        assert_eq!(summary["decode_gpus_per_worker"], 0);
        assert_eq!(summary["gpu_hours"], 0.0);
        assert_eq!(record["first_admit_ms"], 12.0);
        assert_eq!(record["reused_input_tokens"], 3);
        assert!(record["prefill_worker_idx"].is_null());
        assert!(record["decode_worker_idx"].is_null());
        assert!(record["prefill_admit_ms"].is_null());
        assert!(record["source_held_ms"].is_null());
        assert!(record["destination_reserved_ms"].is_null());
        assert!(record["destination_activated_ms"].is_null());
        assert!(record["decode_admit_ms"].is_null());
        assert!(record["source_released_ms"].is_null());
        assert!(record["decode_reused_input_tokens"].is_null());
        assert!(record["prefill_route_overlap_tokens"].is_null());
        assert!(record["decode_route_overlap_tokens"].is_null());
    }

    #[test]
    fn empty_first_content_frame_anchors_ttft_without_output_tokens() {
        let observer = CollectorObserver::new(true);
        let request = Uuid::from_u128(2);
        let observer_api: &dyn RequestObserver = &observer;

        observer_api.on_arrival(request, 0, 8, 1);
        observer_api.on_admit(request, 0, 0);
        observer_api.on_empty_content_frame(request, 5_000_000);
        observer_api.on_output_tokens(request, 10_000_000, 1);
        observer_api.on_terminal(request, ReplayTerminalStatus::Completed);

        let report = observer.finish(25.0);
        let record = &report.per_request[0];
        assert_eq!(record.first_token_ms, Some(5.0));
        assert_eq!(record.ttft_ms, Some(5.0));
        assert_eq!(record.ttst_ms, Some(5.0));
        assert_eq!(record.itl_ms, Some(5.0));
        assert_eq!(record.e2e_latency_ms, Some(10.0));
        assert_eq!(record.output_length, 1);
        assert_eq!(report.request_counts.total_output_tokens, 1);
    }

    #[test]
    fn empty_content_placeholder_extends_compatibility_timing() {
        let observer = CollectorObserver::new(true);
        let request = Uuid::from_u128(3);
        let observer_api: &dyn RequestObserver = &observer;

        observer_api.on_arrival(request, 0, 8, 1);
        observer_api.on_admit(request, 0, 0);
        observer_api.on_output_tokens(request, 10_000_000, 1);
        observer_api.on_empty_content_frame(request, 35_000_000);
        observer_api.on_terminal(request, ReplayTerminalStatus::Completed);

        let report = observer.finish(50.0);
        let record = &report.per_request[0];
        assert_eq!(record.first_token_ms, Some(10.0));
        assert_eq!(record.last_token_ms, Some(35.0));
        assert_eq!(record.ttft_ms, Some(10.0));
        assert_eq!(record.ttst_ms, Some(25.0));
        assert_eq!(record.itl_ms, Some(25.0));
        assert_eq!(record.e2e_latency_ms, Some(35.0));
        assert_eq!(record.output_length, 1);
        assert_eq!(report.request_counts.total_output_tokens, 1);
    }

    #[test]
    fn true_keepalives_do_not_create_compatibility_content_frames() {
        let observer = CollectorObserver::new(true);
        let request = Uuid::from_u128(4);
        let observer_api: &dyn RequestObserver = &observer;

        observer_api.on_arrival(request, 0, 8, 2);
        observer_api.on_admit(request, 0, 0);
        observer_api.on_output_tokens(request, 10_000_000, 1);
        // An SSE comment keepalive at 20ms emits no RequestObserver callback.
        observer_api.on_output_tokens(request, 35_000_000, 1);
        observer_api.on_terminal(request, ReplayTerminalStatus::Completed);

        let report = observer.finish(50.0);
        let record = &report.per_request[0];
        assert_eq!(record.first_token_ms, Some(10.0));
        assert_eq!(record.last_token_ms, Some(35.0));
        assert_eq!(record.ttft_ms, Some(10.0));
        assert_eq!(record.ttst_ms, Some(25.0));
        assert_eq!(record.itl_ms, Some(25.0));
        assert_eq!(record.e2e_latency_ms, Some(35.0));
        assert_eq!(record.output_length, 2);
        assert_eq!(report.request_counts.total_output_tokens, 2);
    }
}
