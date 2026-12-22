// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Online graph phase backend factory wiring.

use aiperf_core::config::failure::OnFailure;
use aiperf_core::model::metrics::MetricsConfig;
use aiperf_workloads::graph::executor::RecordedSchedule;
use aiperf_workloads::input::graph_input::LazyGraphTraceSourceFactory;
use anyhow::Context;
use anyhow::Result;
#[cfg(test)]
use anyhow::ensure;
use std::{path::PathBuf, rc::Rc, sync::Arc};
use {
    crate::graph::execution::GraphBackendFactory,
    crate::graph::execution::GraphBackendFactoryConfig,
    crate::graph::execution::GraphEndpointRuntimeFactory,
    crate::graph::execution::GraphPlacementFactory,
    crate::graph::phase_runtime::GraphPhaseBackendFactory,
    crate::graph::phase_runtime::PreparedGraphPhaseBackend,
    aiperf_workloads::graph::phase_runtime::GraphPhaseBackendConfig,
};
use {aiperf_core::clock::Clock, aiperf_core::clock::RealClockAnchor};

struct NoWorkGraphEvents;

impl aiperf_workloads::graph::events::GraphExecutionEventSink for NoWorkGraphEvents {
    fn emit(
        &self,
        _event: aiperf_workloads::graph::events::GraphExecutionEvent,
    ) -> std::result::Result<(), aiperf_workloads::graph::errors::TraceError> {
        Err(aiperf_workloads::graph::errors::TraceError::Other(
            "completed replay placement must not emit execution events".into(),
        ))
    }
}

pub struct OnlineGraphPhaseBackendFactory<'a> {
    pub placement: &'a dyn GraphPlacementFactory,
    pub trace_driver: Arc<dyn aiperf_workloads::graph::tools::TraceProgramDriverFactory>,
    pub worker_count: usize,
    /// The run's injected clock, handed to the placement so a single-reactor
    /// (virtual) run drives its backend on the `SimClock` rather than a
    /// reconstructed `RealClock`.
    pub clock: Rc<dyn Clock>,
    pub real_clock_anchor: RealClockAnchor,
    pub run_origin_ns: i64,
    pub model: String,
    pub default_max_tokens: usize,
    /// Bind the resolved dataset output fallback to the request body's
    /// generation slot for a node that authored no per-node limit. Set only when
    /// the route lowers an authored graph, the dataset is `public`, and it
    /// authors `osl`. A recorded public dataset shares the `public`
    /// discriminator but replays a corpus whose compiler already emits a
    /// per-node limit, so no dataset fallback is bound into its body.
    pub bind_default_output_tokens: bool,
    /// Verbatim conversation system prompt carried into every graph request.
    pub system_message: Option<Arc<str>>,
    pub endpoint_runtime_factory: Arc<dyn GraphEndpointRuntimeFactory>,
    pub segments: Arc<dyn aiperf_core::segment_store::segment::SegmentStore>,
    /// The growable catalog a lazily planned source publishes per-tree layers
    /// into; `None` when the phase input is fully lowered up front.
    pub catalog: Option<aiperf_core::segment_store::catalog::SegmentCatalog>,
    /// The lazily planned trace source this run's phases install instead of the
    /// programs in `input`. `None` when the input is fully lowered up front.
    pub lazy_source: Option<Rc<dyn LazyGraphTraceSourceFactory>>,
    pub replay_run_identity: Option<aiperf_workloads::graph::replay::ReplayRunIdentity>,
    pub metrics: MetricsConfig,
    pub raw_enabled: bool,
    pub on_failure: OnFailure,
    pub cache_bust: Option<aiperf_workloads::graph::cache_bust::GraphCacheBust>,
    pub ignore_trace_delays: bool,
    /// The format's recorded starts are always absolute (`weka_trace`,
    /// `tracelab`): node offsets use the trace's profiling origin in every
    /// phase. The recorded fixed schedule itself is per phase
    /// ([`GraphPhaseBackendConfig::recorded_schedule`]).
    pub absolute_start_offsets: bool,
    /// The source format this run resolved (`input.metadata.format`). The
    /// static-graph terminal supplement is emitted only for the formats that
    /// accept it; see
    /// `crate::graph::execution::emits_static_graph_terminal_supplement`.
    pub trace_format: String,
    pub system_idle_gap_cap_seconds: Option<f64>,
    /// Runtime per-tree profiling idle cap, without dataset time rewriting.
    pub trace_idle_gap_cap_seconds: Option<f64>,
    pub playback_output: Option<PathBuf>,
    /// Authorized preparation facts; each worker owns its processor.
    pub selected_outputs: Option<crate::kernel::selected_outputs::SelectedOutputsWorkerInput>,
    /// The AgentPerf v2 loop plan of a loop-scenario run; `None` otherwise.
    pub loop_plan: Option<Arc<aiperf_workloads::graph::loop_plan::GraphLoopPlan>>,
    /// The run's authored-origin map (`RunRequest::authored_phase_indices`);
    /// empty when every phase is authored in execution order.
    pub authored_phase_indices: Vec<Option<usize>>,
}

impl GraphPhaseBackendFactory for OnlineGraphPhaseBackendFactory<'_> {
    fn lazy_trace_source(&self) -> Option<Rc<dyn LazyGraphTraceSourceFactory>> {
        self.lazy_source.clone()
    }

    fn loop_plan(&self) -> Option<Arc<aiperf_workloads::graph::loop_plan::GraphLoopPlan>> {
        self.loop_plan.clone()
    }

    fn authored_phase_indices(&self) -> &[Option<usize>] {
        &self.authored_phase_indices
    }

    fn prepare_backend(
        &self,
        config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        let phase_idle = if let Some(cap) = self
            .system_idle_gap_cap_seconds
            .filter(|cap| cap.is_finite() && *cap >= 0.0)
        {
            let state = config
                .dag_child_stop
                .as_ref()
                .map(|stop| stop.run_state.clone())
                .context("graph system idle cap requires the phase runner's actual start clock")?;
            Some(
                aiperf_workloads::timing::replay_idle::PhaseIdleWatchdog::new(
                    (cap * 1_000_000_000.0) as i64,
                    self.worker_count,
                    aiperf_workloads::timing::replay_idle::PhaseIdleOrigin::Tracked(state),
                ),
            )
        } else {
            None
        };
        self.prepare_placement(config, phase_idle)
    }
}

impl OnlineGraphPhaseBackendFactory<'_> {
    /// Prepare the real ready roster for a completed resume without admitting
    /// traces or activating phase timing, cancellation, or sidecar producers.
    pub fn prepare_no_work(&self) -> Result<PreparedGraphPhaseBackend> {
        self.prepare_placement(
            GraphPhaseBackendConfig {
                // No requests are admitted on this readiness-only path.
                run_seed: 0,
                rng_root: aiperf_core::rng::RngRoot::new(None),
                phase_index: 0,
                identity_partition: None,
                metrics_phase: aiperf_core::model::metrics::Phase::Profiling,
                prefill_concurrency: None,
                cancellation: None,
                events: Arc::new(NoWorkGraphEvents),
                dag_child_stop: None,
                recorded_schedule: RecordedSchedule::Off,
            },
            None,
        )
    }

    fn prepare_placement(
        &self,
        config: GraphPhaseBackendConfig,
        phase_idle: Option<Arc<aiperf_workloads::timing::replay_idle::PhaseIdleWatchdog>>,
    ) -> Result<PreparedGraphPhaseBackend> {
        // One handoff per worker. Requested width bounds the admitted roster;
        // inline placements admit one worker even when more were requested.
        let (selected_shard_tx, mut selected_shard_rx) = self
            .selected_outputs
            .as_ref()
            .map(|_| std::sync::mpsc::sync_channel(self.worker_count))
            .unzip();
        let worker_factory = Arc::new(GraphBackendFactory::new(GraphBackendFactoryConfig {
            run_seed: config.run_seed,
            rng_root: config.rng_root,
            phase_index: config.phase_index,
            identity_partition: config.identity_partition,
            real_clock_anchor: self.real_clock_anchor,
            run_origin_ns: self.run_origin_ns,
            model: self.model.clone(),
            default_max_tokens: self.default_max_tokens,
            bind_default_output_tokens: self.bind_default_output_tokens,
            system_message: self.system_message.clone(),
            endpoint_runtime_factory: self.endpoint_runtime_factory.clone(),
            segments: self.segments.clone(),
            catalog: self.catalog.clone(),
            replay_run_identity: self.replay_run_identity.clone(),
            metrics: self.metrics.clone(),
            phase: config.metrics_phase,
            prefill_concurrency: config.prefill_concurrency,
            cancellation: config.cancellation,
            raw_enabled: self.raw_enabled,
            events: config.events,
            on_failure: self.on_failure,
            cache_bust: self.cache_bust.clone(),
            ignore_trace_delays: self.ignore_trace_delays,
            absolute_start_offsets: self.absolute_start_offsets,
            recorded_schedule: config.recorded_schedule,
            trace_format: self.trace_format.clone(),
            phase_idle,
            trace_idle_gap_cap_seconds: self.trace_idle_gap_cap_seconds,
            trace_driver: self.trace_driver.clone(),
            dag_child_stop: config.dag_child_stop,
            playback_output: self.playback_output.clone(),
            selected_outputs: self.selected_outputs.clone(),
            selected_shards: selected_shard_tx,
        }));
        let requires_node_records = self.placement.requires_node_records();
        let placement = self
            .placement
            .build(self.worker_count, worker_factory, self.clock.clone())
            .map_err(|error| {
                crate::graph::phase_runtime::selected_outputs::GraphSelectedSetupFailure::wrap(
                    error.into(),
                    None,
                    self.worker_count,
                    selected_shard_rx.take(),
                )
            })?;
        Ok(PreparedGraphPhaseBackend {
            placement: placement.placement,
            allocation: placement.allocation,
            requires_node_records,
            selected_shards: selected_shard_rx,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use {
        crate::graph::execution::GraphEndpointDispatch,
        crate::graph::execution::GraphEndpointRequest,
        crate::graph::execution::GraphEndpointRuntime,
        crate::graph::execution::InlineGraphPlacementFactory,
    };

    struct UnusedEndpoint(Arc<AtomicUsize>);

    impl Drop for UnusedEndpoint {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    impl GraphEndpointRuntime for UnusedEndpoint {
        fn materialize(&self, _input: GraphEndpointRequest) -> Result<GraphEndpointDispatch> {
            panic!("completed replay must not dispatch a request");
        }

        fn transport_label(&self) -> &'static str {
            "no-work-test"
        }
    }

    struct EndpointFactory {
        ready: Arc<AtomicUsize>,
        dropped: Arc<AtomicUsize>,
        fail: bool,
    }

    impl GraphEndpointRuntimeFactory for EndpointFactory {
        fn prepare_worker(
            &self,
            _clock: Rc<dyn Clock>,
            _run_origin_ns: i64,
            _model: &str,
        ) -> Result<Rc<dyn GraphEndpointRuntime>> {
            ensure!(!self.fail, "intentional ready-roster failure");
            self.ready.fetch_add(1, Ordering::SeqCst);
            Ok(Rc::new(UnusedEndpoint(self.dropped.clone())))
        }
    }

    fn backends(
        endpoint_runtime_factory: Arc<dyn GraphEndpointRuntimeFactory>,
    ) -> OnlineGraphPhaseBackendFactory<'static> {
        OnlineGraphPhaseBackendFactory {
            placement: &InlineGraphPlacementFactory,
            trace_driver: Arc::new(
                aiperf_workloads::graph::tools::StaticGraphTraceProgramDriverFactory,
            ),
            worker_count: 8,
            clock: Rc::new(aiperf_core::clock::SimClock::new()),
            real_clock_anchor: RealClockAnchor::now(),
            run_origin_ns: 0,
            model: "no-work-test".into(),
            default_max_tokens: 1,
            bind_default_output_tokens: false,
            system_message: None,
            endpoint_runtime_factory,
            segments: Arc::new(aiperf_core::segment_store::layered::LayeredSegmentStore::default()),
            catalog: None,
            lazy_source: None,
            replay_run_identity: None,
            metrics: MetricsConfig::default(),
            raw_enabled: false,
            on_failure: OnFailure::Abort,
            cache_bust: None,
            ignore_trace_delays: false,
            absolute_start_offsets: false,
            // These placement-only tests execute no trace, so no source format
            // applies and the static-graph supplement is never consulted.
            trace_format: String::new(),
            system_idle_gap_cap_seconds: Some(0.0),
            trace_idle_gap_cap_seconds: None,
            playback_output: None,
            selected_outputs: None,
            loop_plan: None,
            authored_phase_indices: Vec::new(),
        }
    }

    #[test]
    fn completed_replay_prepares_actual_ready_allocation_without_requests() {
        let ready = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        let backends = backends(Arc::new(EndpointFactory {
            ready: ready.clone(),
            dropped: dropped.clone(),
            fail: false,
        }));
        let prepared = backends.prepare_no_work().unwrap();
        assert_eq!(backends.worker_count, 8);
        assert_eq!(prepared.allocation.width(), 1);
        assert_eq!(ready.load(Ordering::SeqCst), 1);
        assert_eq!(dropped.load(Ordering::SeqCst), 0);
        drop(prepared);
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
    }

    #[test]
    fn completed_replay_preparation_failure_is_not_reported_as_success() {
        let ready = Arc::new(AtomicUsize::new(0));
        let backends = backends(Arc::new(EndpointFactory {
            ready: ready.clone(),
            dropped: Arc::new(AtomicUsize::new(0)),
            fail: true,
        }));
        let error = match backends.prepare_no_work() {
            Ok(_) => panic!("a failed ready roster must refuse the no-op report"),
            Err(error) => error,
        };
        assert!(
            error
                .to_string()
                .contains("intentional ready-roster failure")
        );
        assert_eq!(ready.load(Ordering::SeqCst), 0);
    }

    fn selected_capture(
        root: Arc<aiperf_core::fsio::results_root::PreparedResultsRoot>,
        output: crate::kernel::output_worker::OutputWorkerHandle,
    ) -> Rc<crate::kernel::selected_outputs::SelectedOutputCapture> {
        crate::kernel::selected_outputs::SelectedOutputCapture::prepare(
            Some(root),
            &aiperf_core::protocol::protocol_dto::ArtifactSpec {
                profile_contract: Some(
                    aiperf_core::model::report::profile_contract::ProfileArtifactContract::AgentX1_0_12,
                ),
                outputs_path: Some("outputs.json".into()),
                ..Default::default()
            },
            None,
            MetricsConfig::default(),
            true,
            aiperf_results::records::selected_outputs::FragmentPresence::Present,
            output,
        )
        .unwrap()
        .unwrap()
    }

    #[tokio::test(flavor = "current_thread")]
    async fn selected_no_work_enrolls_actual_inline_worker_not_requested_width() {
        let dir = tempfile::tempdir().unwrap();
        let root = Arc::new(
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(dir.path()).unwrap(),
        );
        let output = crate::kernel::output_worker::OutputWorker::start_for_clock(true).unwrap();
        let selected = selected_capture(root.clone(), output.handle());
        let ready = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        let mut backends = backends(Arc::new(EndpointFactory {
            ready: ready.clone(),
            dropped: dropped.clone(),
            fail: false,
        }));
        backends.selected_outputs = Some(selected.worker_input());
        let prepared = backends.prepare_no_work().unwrap();
        assert_eq!(backends.worker_count, 8);
        assert_eq!(prepared.allocation.width(), 1);
        let intake = prepared.selected_shards.unwrap();
        drop(prepared.placement);
        let drained =
            crate::graph::phase_runtime::selected_outputs::collect_selected_shards(vec![(
                1, intake,
            )])
            .drain()
            .await
            .unwrap();
        assert_eq!(drained.len(), 1);
        assert_eq!(ready.load(Ordering::SeqCst), 1);
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
        for worker in drained {
            assert_eq!(worker.receipt.accepted_records, 0);
            selected.absorb_shard(worker).await.unwrap();
        }
        assert!(selected.finish().await.unwrap().is_none());
        assert!(!root.path().join("outputs.json").exists());
        output.shutdown().await.unwrap();
    }

    #[tokio::test(flavor = "current_thread")]
    async fn worker_selected_collision_still_fails_before_any_trace() {
        let dir = tempfile::tempdir().unwrap();
        let root = Arc::new(
            aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(dir.path()).unwrap(),
        );
        let output = crate::kernel::output_worker::OutputWorker::start_for_clock(true).unwrap();
        let selected = selected_capture(root.clone(), output.handle());
        std::fs::write(root.path().join("outputs.json"), b"existing artifact").unwrap();
        let ready = Arc::new(AtomicUsize::new(0));
        let dropped = Arc::new(AtomicUsize::new(0));
        let mut backends = backends(Arc::new(EndpointFactory {
            ready: ready.clone(),
            dropped: dropped.clone(),
            fail: false,
        }));
        backends.selected_outputs = Some(selected.worker_input());
        let error = backends
            .prepare_no_work()
            .err()
            .expect("worker preparation must reject the collision");
        let error =
            crate::graph::phase_runtime::selected_outputs::drain_selected_setup_failure(error)
                .await;
        assert!(format!("{error:#}").contains("already exists"));
        assert_eq!(ready.load(Ordering::SeqCst), 1);
        assert_eq!(dropped.load(Ordering::SeqCst), 1);
        assert_eq!(
            std::fs::read(root.path().join("outputs.json")).unwrap(),
            b"existing artifact"
        );
        let pending = selected.close_shard().unwrap();
        pending.drain().await.unwrap();
        output.shutdown().await.unwrap();
    }
}
