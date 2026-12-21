// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Hosted placement adaptation for the workload-owned graph phase driver.

use std::rc::Rc;
use std::sync::Arc;

use aiperf_core::model::exchange::dispatch::ObservedRequestScalars;
use aiperf_core::model::metrics::Phase;
use aiperf_core::request_execution::dispatch::{OperationControlFacts, OperationSettlement};
use anyhow::Result;
use uuid::Uuid;

use crate::graph::errors::TraceError;
use crate::graph::events::{GraphExecutionEvent, GraphExecutionEventSink, GraphNodeFinished};
use crate::graph::execution::TracePlacement;
use crate::graph::loop_plan::GraphLoopPlan;
use crate::graph::phase_runtime::{
    GraphPartitionAuthority, GraphPhaseBackendConfig, GraphPhaseBackendFactory,
    PreparedGraphPhaseBackend,
};
use crate::graph::placement::PreparedGraphAllocation;
use crate::graph::policy::{DagChildStopConfig, GraphCancellationConfig};
use crate::input::graph_input::LazyGraphTraceSourceFactory;

/// The seam's per-phase whole-trace backends.
pub trait HostedGraphBackends {
    /// The run's AgentPerf v2 loop plan, when its scenario lays one out.
    fn loop_plan(&self) -> Option<Arc<GraphLoopPlan>>;
    /// The run's authored-origin map, one entry per executed phase; `None`
    /// marks the loop's synthesized WARMUP. Empty means every phase is
    /// authored in execution order.
    fn authored_phase_indices(&self) -> &[Option<usize>];
    /// The phase's lazily planned trace source, when its input carries one.
    fn lazy_trace_source(&self) -> Option<Rc<dyn LazyGraphTraceSourceFactory>>;
    /// Prepare one phase's single placement.
    fn prepare_backend(
        &self,
        config: HostedGraphPhaseConfig,
    ) -> anyhow::Result<Rc<dyn TracePlacement>>;
}

/// The phase-owned inputs a hosted graph backend is prepared with.
pub struct HostedGraphPhaseConfig {
    /// The phase's execution position in the run's phase list.
    pub phase_index: usize,
    pub metrics_phase: Phase,
    pub prefill_concurrency: Option<usize>,
    pub cancellation: Option<GraphCancellationConfig>,
    pub dag_child_stop: Option<DagChildStopConfig>,
    /// The phase coordinator's ordered event intake.
    pub events: Arc<dyn HostedGraphEvents>,
}

/// The graph events a hosted backend reports to the phase coordinator.
pub trait HostedGraphEvents: Send + Sync {
    /// One wire node was issued.
    fn node_issued(&self, trace_id: Arc<str>, node_id: String) -> Result<(), TraceError>;
    /// A node's first token arrived.
    fn first_token(&self, trace_id: String, uuid: Uuid) -> Result<(), TraceError>;
    /// A node's operation reached its terminal.
    fn node_finished(
        &self,
        trace_id: String,
        node_id: Option<String>,
        finished: HostedNodeFinished,
    ) -> Result<(), TraceError>;
}

/// One graph request's original operation terminal and observation authority.
#[derive(Clone, Copy, Debug)]
pub struct HostedNodeFinished {
    pub uuid: Uuid,
    pub phase: Phase,
    pub request_started_ns: i64,
    pub latency_started_ns: i64,
    pub run_origin_ns: i64,
    pub settlement: OperationSettlement,
    pub control: OperationControlFacts,
    pub observations: Option<ObservedRequestScalars>,
    pub has_response: bool,
}

/// The hosted refusal of a `dag_jsonl` fixed schedule.
pub(super) const HOSTED_DAG_FIXED_SCHEDULE_REFUSAL: &str = "hosted graph execution cannot \
     replay a dag_jsonl recorded timeline: its backends apply no recorded-timeline floors, \
     so run the dag_jsonl fixed_schedule on the online runtime or author the phase as a \
     concurrency or rate phase";

/// Refuse a timeline hosted backends cannot replay without collapsing it.
pub(super) fn refuse_hosted_dag_fixed_schedule(
    format: &str,
    phases: &[aiperf_core::protocol::protocol_dto::PhaseSpec],
) -> Result<()> {
    anyhow::ensure!(
        format != "dag_jsonl"
            || !phases.iter().any(|phase| matches!(
                phase,
                aiperf_core::protocol::protocol_dto::PhaseSpec::FixedSchedule { .. }
            )),
        HOSTED_DAG_FIXED_SCHEDULE_REFUSAL
    );
    Ok(())
}

/// Adapt the hosted run's simulated placements to the neutral phase factory.
pub(super) struct PhaseBackends<'a>(pub &'a dyn HostedGraphBackends);

impl GraphPhaseBackendFactory for PhaseBackends<'_> {
    fn prepare_backend(
        &self,
        config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        let placement = self.0.prepare_backend(HostedGraphPhaseConfig {
            phase_index: config.phase_index,
            metrics_phase: config.metrics_phase,
            prefill_concurrency: config.prefill_concurrency,
            cancellation: config.cancellation,
            dag_child_stop: config.dag_child_stop,
            events: Arc::new(Events(config.events)),
        })?;
        Ok(PreparedGraphPhaseBackend::new(
            PreparedGraphAllocation::new(1)?,
            placement,
            false,
        ))
    }

    fn partition_authority(&self) -> GraphPartitionAuthority {
        GraphPartitionAuthority::PreparedSingleGroup
    }

    fn lazy_trace_source(&self) -> Option<Rc<dyn LazyGraphTraceSourceFactory>> {
        self.0.lazy_trace_source()
    }

    fn loop_plan(&self) -> Option<Arc<GraphLoopPlan>> {
        self.0.loop_plan()
    }

    fn authored_phase_indices(&self) -> &[Option<usize>] {
        self.0.authored_phase_indices()
    }
}

/// Forward hosted request observations into the neutral ordered event intake.
struct Events(Arc<dyn GraphExecutionEventSink>);

impl HostedGraphEvents for Events {
    fn node_issued(&self, trace_id: Arc<str>, node_id: String) -> Result<(), TraceError> {
        self.0.emit(GraphExecutionEvent::NodeIssued {
            trace_id,
            node_id,
            issue: None,
        })
    }

    fn first_token(&self, trace_id: String, uuid: uuid::Uuid) -> Result<(), TraceError> {
        self.0
            .emit(GraphExecutionEvent::FirstToken { trace_id, uuid })
    }

    fn node_finished(
        &self,
        trace_id: String,
        node_id: Option<String>,
        finished: HostedNodeFinished,
    ) -> Result<(), TraceError> {
        self.0.emit(GraphExecutionEvent::NodeFinished {
            trace_id,
            node_id,
            issue: None,
            finished: GraphNodeFinished {
                uuid: finished.uuid,
                phase: finished.phase,
                request_started_ns: finished.request_started_ns,
                latency_started_ns: finished.latency_started_ns,
                run_origin_ns: finished.run_origin_ns,
                settlement: finished.settlement,
                control: finished.control,
                observations: finished.observations,
                has_response: finished.has_response,
            },
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::cache_bust;
    use aiperf_core::clock::Clock;
    use aiperf_core::protocol::protocol_dto::PhaseSpec;

    /// Count phase backends and refuse each, so an admitted run stops before dispatch.
    struct CountingBackends(std::cell::Cell<usize>);

    impl HostedGraphBackends for CountingBackends {
        fn loop_plan(&self) -> Option<Arc<GraphLoopPlan>> {
            None
        }

        fn authored_phase_indices(&self) -> &[Option<usize>] {
            &[]
        }

        fn lazy_trace_source(&self) -> Option<Rc<dyn LazyGraphTraceSourceFactory>> {
            None
        }

        fn prepare_backend(
            &self,
            _config: HostedGraphPhaseConfig,
        ) -> Result<Rc<dyn crate::graph::execution::TracePlacement>> {
            self.0.set(self.0.get() + 1);
            anyhow::bail!("counting hosted backend reached")
        }
    }

    async fn hosted_outcome(format: &str, phase: serde_json::Value) -> (String, usize) {
        use crate::dataset::graph_input_config::GraphInputConfig;
        use crate::dataset::{DatasetSource, LoadConfig};
        use aiperf_core::tokenizers::TiktokenTokenizer;

        let mut input = crate::graph::input::compile_dag_jsonl_input(
            GraphInputConfig {
                load: LoadConfig::new(DatasetSource::Inline(serde_json::json!([
                    {"session_id": "a", "turns": [
                        {"messages": [{"role": "user", "content": "a0"}], "timestamp": 4_000},
                        {"messages": [{"role": "user", "content": "a1"}], "timestamp": 6_000}
                    ]}
                ]))),
                root_limit: None,
            },
            &TiktokenTokenizer::builtin(),
        )
        .await
        .expect("compile the corpus");
        input.metadata.format = format.into();
        let phases = [serde_json::from_value::<PhaseSpec>(phase).unwrap()];
        let backends = CountingBackends(std::cell::Cell::new(0));
        let artifacts = tempfile::tempdir().expect("artifact directory");
        let clock: Rc<dyn Clock> = Rc::new(aiperf_core::clock::SimClock::new());
        let error = tokio::task::LocalSet::new()
            .run_until(async {
                refuse_hosted_dag_fixed_schedule(&input.metadata.format, &phases)?;
                let phase_backends = PhaseBackends(&backends);
                crate::graph::phase_runtime::run_graph_phases(
                    &phases,
                    "hosted-dag-fixed-schedule",
                    artifacts.path(),
                    &input,
                    clock,
                    None,
                    aiperf_core::rng::RngRoot::new(Some(7)),
                    false,
                    false,
                    crate::graph::tstar::TStarWindow::default(),
                    vec![Vec::new()],
                    &phase_backends,
                    aiperf_core::config::failure::OnFailure::Abort,
                    None,
                    None,
                    Rc::new(crate::timing::NoopPhaseObserver),
                    None,
                    None,
                    None,
                )
                .await
            })
            .await
            .err()
            .expect("every case stops before dispatch");
        (format!("{error:#}"), backends.0.get())
    }

    /// The hosted seam applies no recorded-timeline floors, so it refuses a
    /// `dag_jsonl` fixed schedule before preparing any backend rather than
    /// replaying the timeline collapsed. Controls retain their existing behavior.
    #[tokio::test(flavor = "current_thread")]
    async fn hosted_seam_refuses_a_dag_jsonl_fixed_schedule_before_any_backend() {
        let fixed = serde_json::json!({
            "type": "fixed_schedule", "name": "profiling", "exclude_from_results": false,
            "auto_offset": true,
        });
        let (error, backends) = hosted_outcome("dag_jsonl", fixed.clone()).await;
        assert_eq!(backends, 0, "{error}");
        assert!(error.contains(HOSTED_DAG_FIXED_SCHEDULE_REFUSAL), "{error}");
        for (format, phase) in [
            (
                "dag_jsonl",
                serde_json::json!({
                    "type": "concurrency", "name": "profiling", "exclude_from_results": false,
                    "concurrency": 1,
                }),
            ),
            ("weka_trace", fixed),
        ] {
            let (error, backends) = hosted_outcome(format, phase).await;
            assert_eq!(backends, 1, "{format}: {error}");
            assert!(error.contains("counting hosted backend reached"), "{error}");
        }
    }

    #[test]
    fn cache_bust_marker_uses_the_neutral_owner() {
        let marker = cache_bust::GraphCacheBust {
            benchmark_id: "benchmark".into(),
            target: crate::input::graph_input::CacheBustTarget::WarmupIsolationSystem,
            prefix_hex_digits: cache_bust::GRAPH_CACHE_BUST_HEX_DIGITS,
            media_uuids: false,
        }
        .marker("session")
        .expect("warmup isolation has a marker");
        let mut messages = vec![serde_json::json!({"role": "system", "content": "prompt"})];
        assert!(cache_bust::prepend_cache_bust_marker(
            &mut messages,
            &marker,
            crate::input::graph_input::CacheBustTarget::WarmupIsolationSystem,
        ));
    }
}
