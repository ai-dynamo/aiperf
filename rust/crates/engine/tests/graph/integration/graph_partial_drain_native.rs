// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native census and trace-terminal drain ordering proofs.

use aiperf_core::clock::Clock;
use aiperf_core::config::failure::OnFailure;
use aiperf_core::model::graph::model::GraphTraceProgram;
use aiperf_core::protocol::{protocol_dto::PhaseSpec, runner_v2::event::MemoryInventoryPointV2};
use aiperf_core::rng::RngRoot;
use aiperf_workloads::adaptive::SlotPool;
use aiperf_workloads::graph::events::GraphReportSessionSequence;
use aiperf_workloads::graph::partial_inputs;
use aiperf_workloads::graph::tstar::TStarWindow;
use aiperf_workloads::graph::{
    errors::TraceError,
    execution::{TraceCompletion, TracePlacement},
    supplement::GraphPhaseSupplement,
    workload::{GraphTraceInstanceSequence, GraphWorkloadReport},
};
use aiperf_workloads::scheduling::memory_inventory::{
    MemoryCensusTrigger, MemoryInventoryPublication,
};
use aiperf_workloads::timing::{
    NoopPhaseObserver, PhaseConfig, PhaseContext, PhaseExecution, PhaseExecutionFactory,
};
use anyhow::Result;
use partial_inputs::*;
use std::{
    cell::{Cell, RefCell},
    collections::{BTreeMap, HashMap, HashSet},
    path::Path,
    rc::Rc,
    sync::Arc,
};
use tokio::sync::Notify;
use {
    aiperf_engine::graph::execution::SelectedShardHandoff,
    aiperf_workloads::graph::events::GraphExecutionEvent,
    aiperf_workloads::graph::events::GraphExecutionEventSink,
};
use {
    aiperf_engine::graph::phase_runtime::GraphPhaseBackendFactory as NativeGraphPhaseBackendFactory,
    aiperf_engine::graph::phase_runtime::PreparedGraphPhaseBackend as NativePreparedGraphPhaseBackend,
    aiperf_engine::graph::phase_runtime::run_graph_phases,
    aiperf_workloads::graph::phase_runtime::GraphPhaseBackendConfig,
    aiperf_workloads::graph::phase_runtime::GraphPhaseBackendFactory,
    aiperf_workloads::graph::phase_runtime::PreparedGraphPhaseBackend,
};
use {
    aiperf_engine::graph::phase_runtime::integration_support::PreparedBackendInputs,
    aiperf_engine::graph::phase_runtime::phase_ownership::GraphPhaseRunFailure,
    aiperf_workloads::graph::phase_runtime::integration_support::PrepareGraphPhaseInputs,
    aiperf_workloads::graph::phase_runtime::integration_support::phase_config,
    aiperf_workloads::graph::phase_runtime::integration_support::prepare_graph_phase,
    aiperf_workloads::graph::phase_runtime::phase_ownership::GraphMeasuredTraceCells,
    aiperf_workloads::graph::phase_runtime::phase_ownership::GraphPhaseExecutionFactory,
};

/// Regression fixture: a phase placement whose trace execution
/// fails (driving the partial-error path), whose on-demand census walk
/// stays in flight until the test's releaser opens `gate` after that
/// failure, and which holds its phase's selected-shard sender until
/// placement teardown, delivering the one stopped worker handoff at drop
/// — the production terminal-handoff contract.
struct GatedCensusFailurePlacement {
    gate: Rc<CensusReleaseGate>,
    failed: Rc<Cell<bool>>,
    admission_walked: Cell<bool>,
    shard: RefCell<
        Option<(
            std::sync::mpsc::SyncSender<SelectedShardHandoff>,
            aiperf_engine::kernel::output_worker::OutputProducer,
        )>,
    >,
}

/// Shared release for a gated on-demand census. `released` is set before
/// `notify_waiters` so every placement walk of the census proceeds once
/// the gate opens, regardless of subscription order.
#[derive(Default)]
struct CensusReleaseGate {
    released: Cell<bool>,
    waiting: Cell<bool>,
    notify: Notify,
}

impl Drop for GatedCensusFailurePlacement {
    fn drop(&mut self) {
        // The worker handoff contract: one cleanly closed producer per
        // admitted worker, delivered when the placement tears down; the
        // sender disconnects with it.
        if let Some((sender, producer)) = self.shard.get_mut().take() {
            let handoff = producer
                .close()
                .map_err(|error| format!("closing selected outputs worker producer: {error}"));
            let _ = sender.send(handoff);
        }
    }
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for GatedCensusFailurePlacement {
    async fn execute_trace(
        &self,
        _program: GraphTraceProgram,
        _cancellation: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        self.failed.set(true);
        Err(TraceError::Other("gated census trace refused".into()))
    }

    async fn memory_census(
        &self,
        _clock: Rc<dyn Clock>,
        _budget_ns: i64,
    ) -> Vec<aiperf_workloads::graph::execution::WorkerMemoryCensusEntry> {
        if self.admission_walked.replace(true) {
            // The on-demand census stays in flight until the releaser
            // opens the gate after the phase failure, so the runtime's
            // final drain is what completes it before placement teardown.
            self.gate.waiting.set(true);
            while !self.gate.released.get() {
                self.gate.notify.notified().await;
            }
        }
        let mut tracker = aiperf_core::host_probe::memory_footprint::MemoryTracker::default();
        tracker.inline_value("root", self);
        self.record_memory(&mut tracker);
        vec![
            aiperf_workloads::graph::execution::WorkerMemoryCensusEntry {
                worker_id: "worker_0".to_owned(),
                result: Ok(tracker.finish()),
            },
        ]
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> aiperf_workloads::graph::execution::TraceFinalization {
        // The refused trace has no report tail; execution already retired it.
        aiperf_workloads::graph::execution::TraceFinalization::reportless(execution)
    }
}

/// Two-phase factory: phase 0 carries the selected-shard channel and
/// fails its trace; phase 1 prepares but never starts. Both placements
/// share the census gate.
struct GatedCensusBackendFactory {
    gate: Rc<CensusReleaseGate>,
    failed: Rc<Cell<bool>>,
    output: aiperf_engine::kernel::output_worker::OutputWorker,
    scratch_dir: std::path::PathBuf,
    prepared: Cell<usize>,
}

impl NativeGraphPhaseBackendFactory for GatedCensusBackendFactory {
    fn prepare_backend(
        &self,
        _config: GraphPhaseBackendConfig,
    ) -> Result<NativePreparedGraphPhaseBackend> {
        let index = self.prepared.replace(self.prepared.get() + 1);
        let (shard, selected_shards) = if index == 0 {
            let (sender, receiver) = std::sync::mpsc::sync_channel(1);
            let root =
                aiperf_core::fsio::results_root::PreparedResultsRoot::prepare(&self.scratch_dir)
                    .expect("scratch results root");
            let producer = self
                .output
                .handle()
                .adopt_selected(
                    aiperf_results::records::selected_outputs::SelectedOutputsSpool::new(
                        aiperf_engine::kernel::results_marker::selected_outputs_scratch(&root)
                            .expect("distinct empty scratch files"),
                        aiperf_results::records::selected_outputs::FragmentPresence::Present,
                    ),
                    aiperf_core::model::metrics::MetricsConfig::default(),
                    None,
                )
                .expect("test producer adoption");
            (Some((sender, producer)), Some(receiver))
        } else {
            (None, None)
        };
        Ok(PreparedBackendInputs {
            allocation: aiperf_workloads::graph::placement::PreparedGraphAllocation::new(1)
                .unwrap(),
            placement: Rc::new(GatedCensusFailurePlacement {
                gate: self.gate.clone(),
                failed: self.failed.clone(),
                admission_walked: Cell::new(false),
                shard: RefCell::new(shard),
            }),
            requires_node_records: true,
            selected_shards,
        }
        .into_prepared_backend())
    }
}

struct ConcurrentTerminalGate {
    entered: tokio::sync::Semaphore,
    fail: tokio::sync::Semaphore,
    peer_cleanup: tokio::sync::Semaphore,
    finished: tokio::sync::Semaphore,
    ordinal: std::sync::atomic::AtomicUsize,
    acknowledgements: std::sync::atomic::AtomicUsize,
    late_refusals: std::sync::atomic::AtomicUsize,
    hold_peer: bool,
}

struct TerminalGateCleanup(Arc<ConcurrentTerminalGate>);

impl Drop for TerminalGateCleanup {
    fn drop(&mut self) {
        self.0.fail.add_permits(1);
        self.0.peer_cleanup.add_permits(1);
    }
}

struct ConcurrentTerminalFactory {
    gate: Arc<ConcurrentTerminalGate>,
    events: Arc<dyn GraphExecutionEventSink>,
}

impl aiperf_workloads::graph::placement::TracePlacementFactory for ConcurrentTerminalFactory {
    fn create_backend(
        &self,
        _: usize,
        _: Option<Rc<dyn Clock>>,
    ) -> Result<Rc<dyn TracePlacement>, aiperf_workloads::graph::placement::GraphPlacementError>
    {
        Ok(Rc::new(ConcurrentTerminalPlacement {
            gate: self.gate.clone(),
            events: self.events.clone(),
        }))
    }
}

struct ConcurrentTerminalPlacement {
    gate: Arc<ConcurrentTerminalGate>,
    events: Arc<dyn GraphExecutionEventSink>,
}

#[async_trait::async_trait(?Send)]
impl TracePlacement for ConcurrentTerminalPlacement {
    async fn execute_trace(
        &self,
        program: GraphTraceProgram,
        _: Option<aiperf_workloads::graph::execution::TraceCancellation>,
    ) -> Result<TraceCompletion, TraceError> {
        use std::sync::atomic::Ordering;
        let ordinal = self.gate.ordinal.fetch_add(1, Ordering::SeqCst);
        self.gate.entered.add_permits(1);
        if ordinal == 0 {
            self.gate.fail.acquire().await.unwrap().forget();
        } else if self.gate.hold_peer {
            self.gate.peer_cleanup.acquire().await.unwrap().forget();
        }
        let mut record = graph_phase_record(&program.profiling.trace.id, false, false);
        record.ingest.last_content_ns = Some(1);
        let sent = emit_fixture_report(
            self.events.as_ref(),
            GraphExecutionEvent::Record {
                trace_id: program.profiling.trace.id.clone(),
                record: Box::new(record),
                node_id: Some("n_0".into()),
                issue: None,
                provider_origin: None,
            },
        );
        if sent.is_err() {
            self.gate.late_refusals.fetch_add(1, Ordering::SeqCst);
        }
        self.gate.finished.add_permits(1);
        sent?;
        if ordinal == 0 {
            Err(TraceError::Other("first trace refused successor".into()))
        } else {
            Ok(TraceCompletion::Exhausted)
        }
    }
    fn cancel_inflight(&self) -> Result<(), TraceError> {
        self.gate
            .acknowledgements
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        // Deliberately acknowledge without releasing the peer's terminal cleanup.
        Ok(())
    }

    async fn finish_trace_reports(
        &self,
        _trace_id: &str,
        execution: Result<TraceCompletion, TraceError>,
    ) -> aiperf_workloads::graph::execution::TraceFinalization {
        // These fixture operations publish synchronously and own no report tail.
        aiperf_workloads::graph::execution::TraceFinalization::reportless(execution)
    }
}

struct ConcurrentTerminalBackend {
    gate: Arc<ConcurrentTerminalGate>,
    threaded: bool,
    pool: RefCell<Option<Rc<dyn TracePlacement>>>,
}

impl GraphPhaseBackendFactory for ConcurrentTerminalBackend {
    fn prepare_backend(
        &self,
        config: GraphPhaseBackendConfig,
    ) -> Result<PreparedGraphPhaseBackend> {
        use aiperf_workloads::graph::placement::TracePlacementFactory;
        let factory = Arc::new(ConcurrentTerminalFactory {
            gate: self.gate.clone(),
            events: config.events,
        });
        let placement: Rc<dyn TracePlacement> = if self.threaded {
            Rc::new(
                aiperf_engine::graph::placement::threads::ThreadPerCoreTracePlacement::new(
                    2, factory,
                )?,
            )
        } else {
            factory.create_backend(0, None)?
        };
        *self.pool.borrow_mut() = Some(placement.clone());
        Ok(PreparedGraphPhaseBackend::new(
            aiperf_workloads::graph::placement::PreparedGraphAllocation::new(if self.threaded {
                2
            } else {
                1
            })?,
            placement,
            true,
        ))
    }
}

struct CaptureGraphExecutionFactory {
    delegate: Rc<GraphPhaseExecutionFactory>,
    created: RefCell<Option<Rc<dyn PhaseExecution>>>,
}

impl PhaseExecutionFactory for CaptureGraphExecutionFactory {
    fn create(&self, config: &PhaseConfig, context: PhaseContext) -> Rc<dyn PhaseExecution> {
        let execution = self.delegate.create(config, context);
        *self.created.borrow_mut() = Some(execution.clone());
        execution
    }
}

/// An on-demand census still in flight when a phase fails must
/// be drained before placement teardown, and the terminal observer must
/// release its census-observer placements before the selected-shard
/// intake is collected. A partial-error path that skips the drain and drops
/// `census_placements` while the terminal observer (and the undrained census
/// task) still hold placement handles fails the run with "sender retained
/// after placement teardown" instead of returning the real partial failure.
#[tokio::test(flavor = "current_thread")]
async fn partial_failure_drains_in_flight_census_before_placement_teardown() {
    let dir = tempfile::tempdir().unwrap();
    let mut input = wrap_policy_input(1);
    input.programs = vec![GraphTraceProgram::static_graph(two_turn_chain_plan())];
    let first = concurrency_phase(1, Some(1));
    let mut later = concurrency_phase(1, Some(1));
    if let PhaseSpec::Concurrency { common, .. } = &mut later {
        common.name = "later".into();
    }
    let recorded = Rc::new(RecordingInventorySink::default());
    let trigger = Arc::new(MemoryCensusTrigger::default());
    assert!(trigger.request(), "the on-demand request is accepted");
    let gate = Rc::new(CensusReleaseGate::default());
    let failed = Rc::new(Cell::new(false));
    let backend = GatedCensusBackendFactory {
        gate: gate.clone(),
        failed: failed.clone(),
        output: aiperf_engine::kernel::output_worker::OutputWorker::start()
            .expect("test output worker starts"),
        scratch_dir: dir.path().to_path_buf(),
        prepared: Cell::new(0),
    };
    let local = tokio::task::LocalSet::new();
    let result = local
        .run_until(async {
            let phases = [first, later];
            let run = run_graph_phases(
                &phases,
                "partial-census",
                Path::new("."),
                &input,
                Rc::new(aiperf_core::clock::SimClock::new()),
                None,
                RngRoot::new(Some(7)),
                false,
                false,
                TStarWindow::default(),
                vec![vec![], vec![]],
                &backend,
                OnFailure::Abort,
                None,
                None,
                Rc::new(NoopPhaseObserver),
                None,
                None,
                Some(MemoryInventoryPublication {
                    sink: recorded.clone(),
                    on_demand: Some(trigger),
                }),
            );
            tokio::pin!(run);
            // The census must be parked and the trace must have failed while
            // the run is still pending. No scheduler-duration margin can stand
            // in for this actual drain/teardown ordering witness.
            tokio::select! {
                _ = &mut run => panic!("run finished before census release"),
                () = async {
                    while !failed.get() || !gate.waiting.get() {
                        tokio::task::yield_now().await;
                    }
                } => {},
            }
            assert!(futures::poll!(&mut run).is_pending());
            gate.released.set(true);
            gate.notify.notify_waiters();
            run.await
        })
        .await;
    let failure = result
        .err()
        .expect("the phase failure must surface, not an intake error")
        .downcast::<GraphPhaseRunFailure>()
        .expect("no live census observer placement may survive into the shard intake");
    assert!(
        failure
            .source
            .to_string()
            .contains("gated census trace refused"),
        "the original phase failure is preserved: {}",
        failure.source,
    );
    assert_eq!(
        failure.partial.selected_output_count_for_probe(),
        1,
        "the started phase's worker handoff drained after placement teardown"
    );
    assert_eq!(
        recorded.0.borrow().as_slice(),
        &[
            MemoryInventoryPointV2::Admission,
            MemoryInventoryPointV2::OnDemand
        ],
        "the in-flight on-demand census drained and published before teardown; \
         the error path publishes no final census"
    );
    let GatedCensusBackendFactory { output, .. } = backend;
    output
        .shutdown()
        .await
        .expect("every completion receiver was reconciled");
}

#[tokio::test(flavor = "current_thread")]
async fn partial_drain_requires_real_peer_terminal_after_ack_inline_and_threaded() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    for threaded in [false, true] {
        for hold_peer in [false, true] {
            tokio::task::LocalSet::new().run_until(async {
                let gate = Arc::new(ConcurrentTerminalGate {
                    entered: tokio::sync::Semaphore::new(0), fail: tokio::sync::Semaphore::new(0),
                    peer_cleanup: tokio::sync::Semaphore::new(0), finished: tokio::sync::Semaphore::new(0),
                    ordinal: AtomicUsize::new(0), acknowledgements: AtomicUsize::new(0),
                    late_refusals: AtomicUsize::new(0), hold_peer,
                });
                let backend = ConcurrentTerminalBackend { gate: gate.clone(), threaded, pool: RefCell::new(None) };
                let _cleanup = TerminalGateCleanup(gate.clone());
                let mut input = wrap_policy_input(2);
                input.programs = ["first", "peer"].map(|id|
                    GraphTraceProgram::static_graph(pressure_one_node_plan(id))).to_vec();
                let phase = concurrency_phase(2, Some(2));
                let config = phase_config(&phase, false).unwrap();
                let clock = Rc::new(aiperf_core::clock::SimClock::new());
                let prepared = prepare_graph_phase(PrepareGraphPhaseInputs {
phase_index: 0,
profiling_index: Some(0),
phase: &phase,
run_phases: std::slice::from_ref(&phase),
benchmark_id: "terminal-proof",
artifact_dir: Path::new("."),
input: &input,
clock: clock.clone(),
rng_root: RngRoot::new(Some(7)),
t_star: TStarWindow::default(),
trace_instances: GraphTraceInstanceSequence::default(),
report_sessions: GraphReportSessionSequence::new(None),
session_slots: Some(Rc::new(SlotPool::new(2))),
backends: &backend,
on_failure: OnFailure::Abort,
dag_child_stop: None,
controller_lane: None,
has_warmup_phase: false,
}).unwrap();
                let captured = Rc::new(RefCell::new(vec![]));
                let completions = Rc::new(RefCell::new(BTreeMap::new()));
                let outcome = Rc::new(RefCell::new(GraphWorkloadReport::default()));
                let delegate = Rc::new(GraphPhaseExecutionFactory {
                    placements: vec![prepared.placement_for_probe()],
                    phases: RefCell::new(HashMap::from([(0, prepared)])),
                    completions: completions.clone(), sidecars: RefCell::new(HashMap::new()),
                    captured: captured.clone(), supplement: Rc::new(RefCell::new(GraphPhaseSupplement::new())),
                    terminal_callback: None, record_callback: None, outcome: outcome.clone(),
                    measured: Rc::new(GraphMeasuredTraceCells::default()),
                    warmup_failed_trace_ids: Rc::new(RefCell::new(vec![])),
                    warmup_lane_ledger: Rc::new(RefCell::new(None)), warmup_handoff: Rc::new(RefCell::new(None)),
                    ordinary_full_pass_warmups: HashSet::new(),
                    branch_tally: Rc::new(RefCell::new(None)),
                });
                let factory = Rc::new(CaptureGraphExecutionFactory { delegate, created: RefCell::new(None) });
                // Obtain a real runner-owned context, then exercise the execution
                // adapter directly so the ack/terminal ordering has no timer race.
                let _runner = aiperf_workloads::timing::ClockPhaseRunner::new(
                    config.clone(), clock, Rc::new(NoopPhaseObserver), factory.clone(),
                ).unwrap();
                let execution = factory.created.borrow_mut().take().unwrap();
                execution.configure(&config).unwrap();
                execution.setup().await.unwrap();
                execution.start_ramps().unwrap();
                let work = tokio::task::spawn_local(execution.execute());
                gate.entered.acquire_many(2).await.unwrap().forget();
                if !hold_peer {
                    // The workload outcome is settled only by consumed TraceComplete,
                    // unlike request/session return counters or cancellation acks.
                    while outcome.borrow().completed == 0 {
                        tokio::task::yield_now().await;
                    }
                }
                gate.fail.add_permits(1);
                assert!(work.await.unwrap().is_err());
                execution.cancel_inflight().await.unwrap();
                assert!(gate.acknowledgements.load(Ordering::SeqCst) >= if threaded { 2 } else { 1 });
                assert!(execution.finalize(false).await.is_err());
                let completion = completions.borrow().get(&0).unwrap().clone();
                assert!(completion.started_for_probe() && completion.execution_failed_for_probe());
                assert!(!completion.forced_for_probe());
                assert_eq!(completion.drained_for_probe(), !hold_peer,
                    "threaded={threaded}, pending peer={hold_peer}: proxy joins cannot certify terminal drain");
                assert_eq!(captured.borrow().len(), if hold_peer { 1 } else { 2 });
                assert_eq!(outcome.borrow().failed, 1);
                assert_eq!(outcome.borrow().completed, u64::from(!hold_peer));
                // The fixture owns the pool beyond finalization; releasing cleanup
                // only now proves an ack did not make its missing terminal safe.
                gate.peer_cleanup.add_permits(1);
                if threaded || !hold_peer {
                    gate.finished.acquire_many(2).await.unwrap().forget();
                }
                if threaded && hold_peer {
                    assert_eq!(gate.late_refusals.load(Ordering::SeqCst), 1);
                }
            }).await;
        }
    }
}
