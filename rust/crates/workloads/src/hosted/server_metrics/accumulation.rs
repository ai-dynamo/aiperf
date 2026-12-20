// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native accumulation with exact, synchronously observed phase windows.

use crate::hosted::{EmbedError, MetricFamilyValue, SimInstant, executor::State};
use crate::scheduling::phase_sidecar::ScheduledPhaseSidecar;
use aiperf_core::model::metrics::Phase;
use aiperf_core::model::metrics::server_metrics_factory::{
    NativeServerMetricsAccumulator, NativeServerMetricsWindow,
};
use std::{cell::RefCell, collections::BTreeMap, rc::Rc};

/// Engine-reported scrapes and the phase windows that slice them.
pub struct HostedServerMetrics {
    /// The native accumulator explicitly supplied by results composition.
    pub accumulator: Box<dyn NativeServerMetricsAccumulator>,
    pub phases: BTreeMap<usize, PhaseWindow>,
}

pub struct PhaseWindow {
    pub name: String,
    pub kind: Phase,
    pub profiling_index: Option<usize>,
    pub start_ns: i64,
    pub end_ns: Option<i64>,
}

impl HostedServerMetrics {
    /// Accumulate into `accumulator`, with no phase window open yet.
    pub fn new(accumulator: Box<dyn NativeServerMetricsAccumulator>) -> Self {
        Self {
            accumulator,
            phases: BTreeMap::new(),
        }
    }

    pub fn observe(
        &mut self,
        at: SimInstant,
        families: &[MetricFamilyValue],
    ) -> Result<(), EmbedError> {
        let record = super::record(at, families)?;
        self.accumulator
            .ingest_record(record)
            .map_err(EmbedError::Lowering)
    }

    pub fn report(&self) -> serde_json::Value {
        let records = match self.accumulator.records() {
            Ok(records) => match serde_json::to_value(records) {
                Ok(records) => records,
                Err(error) => {
                    return serde_json::json!({"simulated": true, "error": error.to_string()});
                }
            },
            Err(error) => {
                return serde_json::json!({"simulated": true, "error": error.to_string()});
            }
        };
        let mut phases = Vec::new();
        for (index, window) in &self.phases {
            let Some(end_ns) = window.end_ns else {
                phases.push(serde_json::json!({
                    "phase_index": index, "name": window.name,
                    "start_ns": window.start_ns, "end_ns": null,
                    "limitations": ["phase has no observed end boundary"],
                }));
                continue;
            };
            // Reuse the live accumulator and its atlas, histogram statistics,
            // counter deltas and timeslice machinery, not a hosted estimator.
            let summary = match self.accumulator.phase_window(&NativeServerMetricsWindow {
                endpoint_url: super::ENDPOINT,
                phase_index: *index,
                name: &window.name,
                kind: window.kind,
                profiling_index: window.profiling_index,
                start_ns: window.start_ns,
                end_ns,
            }) {
                Ok(summary) => summary,
                Err(error) => {
                    return serde_json::json!({"simulated": true, "error": error.to_string()});
                }
            };
            phases.push(serde_json::json!({
                "phase_index": index, "name": window.name, "kind": window.kind,
                "profiling_index": window.profiling_index,
                "start_ns": window.start_ns, "end_ns": end_ns,
                "metrics": summary.metrics, "metadata": summary.metadata,
                "limitations": summary.limitations,
            }));
        }
        serde_json::json!({
            "simulated": true,
            "source": "engine-reported (not AIPerf ledger-derived)",
            "records": records,
            "phases": phases,
            "comparison": {
                "status": "unavailable",
                "reason": "no explicit backend counter-to-ledger scope mapping; backend counters are preserved, client counts remain in ledger",
            },
            "limitations": ["scrapes do not suspend phase issuance or finalization; only exact-timestamp observations establish boundary snapshots", "server windows describe global engine traffic, not exclusive phase-owned requests"],
        })
    }
}

/// Hooks record lifecycle facts even for an empty phase. They never suspend
/// issuance or finalization waiting for a host response.
pub struct MetricsPhaseSidecar {
    pub metrics: Rc<RefCell<HostedServerMetrics>>,
    pub state: Rc<RefCell<State>>,
    pub index: usize,
    pub name: String,
    pub kind: Phase,
    pub profiling_index: Option<usize>,
}

impl MetricsPhaseSidecar {
    pub fn new(
        metrics: Rc<RefCell<HostedServerMetrics>>,
        state: Rc<RefCell<State>>,
        index: usize,
        name: String,
        kind: Phase,
        profiling_index: Option<usize>,
    ) -> Self {
        Self {
            metrics,
            state,
            index,
            name,
            kind,
            profiling_index,
        }
    }
}

impl ScheduledPhaseSidecar for MetricsPhaseSidecar {
    fn start(&self) -> crate::timing::LocalPhaseFuture<anyhow::Result<()>> {
        Box::pin(async { Ok(()) })
    }

    fn on_phase_start(&self, timestamp_ns: i64) {
        self.metrics.borrow_mut().phases.insert(
            self.index,
            PhaseWindow {
                name: self.name.clone(),
                kind: self.kind,
                profiling_index: self.profiling_index,
                start_ns: timestamp_ns,
                end_ns: None,
            },
        );
        self.state.borrow_mut().scrape = true;
    }

    fn on_phase_end(&self, timestamp_ns: i64) {
        if let Some(window) = self.metrics.borrow_mut().phases.get_mut(&self.index) {
            window.end_ns = Some(timestamp_ns);
        }
        self.state.borrow_mut().scrape = true;
    }

    fn finish(&self) -> crate::timing::LocalPhaseFuture<anyhow::Result<()>> {
        Box::pin(async { Ok(()) })
    }
}
