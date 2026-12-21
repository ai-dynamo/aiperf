// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Graph async-dataflow workload driver.
//!
//! Runs a DAG of chat requests with fan-out/fan-in dependencies and firing-gate
//! timing: nodes fire when their input channels are ready, dispatch through the
//! extensible [`sink::GraphSink`] (for example, HTTP or an in-process engine), and
//! measurement flows to `aiperf_core::dispatch`'s shared `TraceCollector`. Prompts are
//! materialized from a content-addressed `segment::SegmentStore` plus dynamic
//! predecessor replies.
//!
//! The injected clock owns timing; this crate stays independent of application
//! backends and measures both real-clock and virtual-clock execution.

pub mod cache_bust;
pub mod channel_store;
pub mod channels;
pub mod context;
pub mod credit_work;
pub mod dag_source;
pub mod driver;
pub mod encoded_message_forms;
pub mod errors;
pub mod events;
pub mod execution;
pub mod executor;
pub mod flat;
pub mod input;
pub mod inspect;
pub mod loop_plan;
mod lowering;
pub mod materialize;
pub mod native_graph_evidence;
pub mod native_graph_plan;
#[cfg(any(test, feature = "test-util"))]
#[doc(hidden)]
pub mod partial_inputs;
pub mod placement;
pub mod policy;
pub mod reducers;

pub mod report;
pub mod request_identity;
pub mod run;
pub mod scheduler;

pub mod sink;
pub mod snapshot;
mod static_readiness;
pub mod stream_source;
pub mod supplement;

mod trace_router;
pub mod tstar;
pub mod validate;
pub mod warmup_handoff;

pub mod aiperf_trace;
pub mod conditional;
pub mod dynamo_trace;
pub mod generated_agent;
pub mod phase;
pub mod phase_runtime;
pub mod recorded_agent;
pub mod recorded_trace;
pub mod replay;
pub mod tools;
pub mod weka_trace;
pub mod workload;

#[cfg(test)]
mod report_tests {
    use super::report::GraphRpsReport;

    fn report(wall_secs: f64) -> GraphRpsReport {
        GraphRpsReport {
            completed: 12,
            errors: 1,
            output_tokens: 36,
            wall_secs,
            ttft_p50_ms: 10.0,
            ttft_p90_ms: 20.0,
            ttft_p99_ms: 30.0,
            ttft_mean_ms: 15.0,
            native_metrics: aiperf_core::model::metrics::AccumulatorSummary::new(),
        }
    }

    #[test]
    fn neutral_graph_report_derives_rates_and_rejects_zero_duration_division() {
        let metered = report(2.0);
        assert_eq!(metered.rps(), 6.0);
        assert_eq!(metered.output_tps(), 18.0);

        let no_duration = report(0.0);
        assert_eq!(no_duration.rps(), 0.0);
        assert_eq!(no_duration.output_tps(), 0.0);
    }
}
