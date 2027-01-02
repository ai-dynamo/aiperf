// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native results implementation of the core server-metrics factory contract.

use std::collections::BTreeMap;

use aiperf_core::model::metrics::server_metrics::ServerMetricsRecord;
use aiperf_core::model::metrics::server_metrics_factory::{
    NativeServerMetricsAccumulator, NativeServerMetricsAccumulatorFactory,
    NativeServerMetricsError, NativeServerMetricsPhase, NativeServerMetricsWindow,
};

use crate::server_metrics::accumulator::{
    ServerMetricsAccumulator, ServerMetricsHistoryError, ServerMetricsPhaseBoundary,
};

struct NativeAccumulator(ServerMetricsAccumulator);

fn native_error(error: ServerMetricsHistoryError) -> NativeServerMetricsError {
    Box::new(error)
}

impl NativeServerMetricsAccumulator for NativeAccumulator {
    fn ingest_record(
        &mut self,
        record: ServerMetricsRecord,
    ) -> Result<(), NativeServerMetricsError> {
        self.0.ingest_record(record).map_err(native_error)
    }

    fn records(&self) -> Result<Vec<ServerMetricsRecord>, NativeServerMetricsError> {
        self.0
            .records()
            .map_err(native_error)?
            .collect::<Result<Vec<_>, _>>()
            .map_err(native_error)
    }

    fn phase_window(
        &self,
        window: &NativeServerMetricsWindow<'_>,
    ) -> Result<NativeServerMetricsPhase, NativeServerMetricsError> {
        let mut accumulator = ServerMetricsAccumulator::with_max_series(self.0.max_series());
        let mut start_records = BTreeMap::new();
        let mut end_records = BTreeMap::new();
        for source in self.0.records().map_err(native_error)? {
            let mut sample = source.map_err(native_error)?;
            if sample.timestamp_ns < window.start_ns || sample.timestamp_ns > window.end_ns {
                continue;
            }
            sample.benchmark_phase = Some(window.kind);
            sample.phase_index = Some(window.phase_index);
            sample.profiling_index = window.profiling_index;
            sample.phase_name = Some(window.name.to_owned());
            sample.phase_kind = Some(window.kind);
            if sample.timestamp_ns == window.start_ns {
                start_records.insert(window.endpoint_url.to_owned(), sample.clone());
            }
            if sample.timestamp_ns == window.end_ns {
                end_records.insert(window.endpoint_url.to_owned(), sample.clone());
            }
            // Every series was already admitted to the same-size global
            // budget. This subset cannot exceed it.
            accumulator.ingest_record(sample).map_err(native_error)?;
        }
        let mut limitations = Vec::new();
        if start_records.is_empty() {
            limitations
                .push("no exact-timestamp start scrape; no substitute baseline was invented");
        }
        if end_records.is_empty() {
            limitations
                .push("no exact-timestamp end scrape; no substitute final snapshot was invented");
        }
        accumulator
            .set_phase_boundary(ServerMetricsPhaseBoundary {
                phase: window.kind,
                start_ns: window.start_ns,
                end_ns: window.end_ns,
                start_records,
                end_records,
            })
            .map_err(native_error)?;
        let summary = accumulator.summarize_phase(window.kind, None);
        let metadata = accumulator
            .phase_report_metadata(&[window.endpoint_url.to_owned()], &summary)
            .map_err(native_error)?;
        Ok(NativeServerMetricsPhase {
            metrics: summary.sidecar_metrics().clone(),
            metadata,
            limitations,
        })
    }
}

struct NativeFactory;

impl NativeServerMetricsAccumulatorFactory for NativeFactory {
    fn create(&self) -> Box<dyn NativeServerMetricsAccumulator> {
        Box::new(NativeAccumulator(ServerMetricsAccumulator::default()))
    }
}

static NATIVE_SERVER_METRICS_ACCUMULATOR_FACTORY: NativeFactory = NativeFactory;

/// The native accumulation implementation, for explicit host composition.
///
/// Returning the implementation through this ordinary function keeps the
/// results crate linked without registration calls or linker-specific anchors.
pub fn native_server_metrics_accumulator_factory()
-> &'static dyn NativeServerMetricsAccumulatorFactory {
    &NATIVE_SERVER_METRICS_ACCUMULATOR_FACTORY
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::metrics::Phase;

    fn record(timestamp_ns: i64) -> ServerMetricsRecord {
        ServerMetricsRecord {
            endpoint_url: "simulated://engine/metrics".to_owned(),
            timestamp_ns,
            endpoint_latency_ns: None,
            request_sent_ns: None,
            first_byte_ns: None,
            is_duplicate: false,
            benchmark_phase: None,
            phase_index: None,
            profiling_index: None,
            phase_name: None,
            phase_kind: None,
            metrics: BTreeMap::new(),
        }
    }

    fn window(start_ns: i64, end_ns: i64) -> NativeServerMetricsWindow<'static> {
        NativeServerMetricsWindow {
            endpoint_url: "simulated://engine/metrics",
            phase_index: 2,
            name: "profiling",
            kind: Phase::Profiling,
            profiling_index: Some(0),
            start_ns,
            end_ns,
        }
    }

    #[test]
    fn factory_preserves_inclusive_windows_and_exact_boundaries() {
        let mut accumulator = native_server_metrics_accumulator_factory().create();
        for timestamp in [10, 15, 20, 25] {
            accumulator.ingest_record(record(timestamp)).unwrap();
        }

        let exact = accumulator.phase_window(&window(10, 20)).unwrap();
        assert!(exact.limitations.is_empty());
        let range = exact.metadata.profiling.unwrap();
        assert_eq!((range.start_ns, range.end_ns), (10, 20));

        let substituted = accumulator.phase_window(&window(11, 19)).unwrap();
        assert_eq!(substituted.limitations.len(), 2);
        assert!(substituted.limitations[0].contains("start scrape"));
        assert!(substituted.limitations[1].contains("end scrape"));
        assert_eq!(accumulator.records().unwrap().len(), 4);
        assert!(
            accumulator
                .records()
                .unwrap()
                .iter()
                .all(|record| record.benchmark_phase.is_none())
        );
    }
}
