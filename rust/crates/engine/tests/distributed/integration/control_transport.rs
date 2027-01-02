// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real connection-attributed control transport proofs.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Duration;

use futures::StreamExt as _;

use aiperf_core::model::distributed::heartbeat::HeartbeatAccumulator;
use aiperf_core::model::metrics::accumulator::MetricsConfig;
use aiperf_core::model::metrics::captured::CapturedRecord;
use aiperf_core::model::metrics::ingest::RecordIngest;
use aiperf_core::model::metrics::window::Phase;
use aiperf_core::protocol::controller::PrivateBootstrapMaterial;
use aiperf_core::protocol::controller::join::TrustMode;
use aiperf_core::protocol::controller::join::projection::SecretFreeRun;
use aiperf_engine::distributed::admitted_session::AdmittedSessionGuard;
use aiperf_engine::distributed::credit::protocol::{
    ControllerCreditCommand, RoutedCreditCommand, WorkerGroupCreditEvent, WorkerGroupCreditFrame,
    worker_group_worker_id,
};
use aiperf_engine::distributed::credit::transport::{
    CreditCommandSink, CreditEventSource, WorkerGroupCreditClient as _,
};
use aiperf_engine::distributed::join::{MemberId, mac::MacPurpose};
use aiperf_engine::distributed::phaser::{GateArrivalRejection, PhaseTransition};
use aiperf_engine::distributed::shard::{ColumnStorePartition, RecordsShardPartition};
use aiperf_engine::distributed::transport::WorkerGroupPhaseSignal;
use aiperf_engine::distributed::transport::connect::probe::{
    RegistrationDeadline, connect_controller_until,
};
use aiperf_engine::distributed::transport::connect::{BindSpec, build_velo};
use aiperf_engine::distributed::transport::velo_transport::probe::{
    ControlDrain as WorkerGroupControlDrain, PROCESS_FINALIZED_GATE_ID, START_GATE_ID,
    join_admitted_fixture as join_worker, prepare_admitted_fixture,
    request_checkpoint_session_for_probe,
};
use aiperf_engine::distributed::transport::velo_transport::{
    FinalizationReplyFault, VeloControllerTransport, VeloWorkerGroupClient,
};
use aiperf_engine::distributed::transport::*;
use aiperf_engine::distributed::worker_group::live::WorkerGroupLiveSnapshotV2;
use aiperf_engine::distributed::worker_group::live::{
    WorkerGroupControlReadyV2, WorkerGroupControlV2,
};
use aiperf_results::metrics::accumulator::MetricsAccumulator;
use aiperf_results::records::OutputsWallClock;
use aiperf_results::records::request_checkpoint::RequestCheckpointSink as _;
use bytes::Bytes;
use std::sync::Arc;
use tokio::sync::oneshot;
use velo::{Context, Handler, PeerInfo, Velo};

const REJECTION_CHILD_ENV: &str = "AIPERF_ADMITTED_SESSION_REJECTION_CHILD";
const REJECTION_TEST: &str = concat!(
    module_path!(),
    "::",
    "unauthenticated_and_foreign_frames_never_reach_the_application"
);

/// Count default-visible diagnostics; debug rejection traces are opt-in.
struct WarningCountingSubscriber(Arc<AtomicUsize>);

impl tracing::Subscriber for WarningCountingSubscriber {
    fn enabled(&self, _: &tracing::Metadata<'_>) -> bool {
        true
    }

    fn new_span(&self, _: &tracing::span::Attributes<'_>) -> tracing::span::Id {
        tracing::span::Id::from_u64(1)
    }

    fn record(&self, _: &tracing::span::Id, _: &tracing::span::Record<'_>) {}

    fn record_follows_from(&self, _: &tracing::span::Id, _: &tracing::span::Id) {}

    fn event(&self, event: &tracing::Event<'_>) {
        if event.metadata().target().starts_with("aiperf")
            && *event.metadata().level() <= tracing::Level::WARN
        {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn enter(&self, _: &tracing::span::Id) {}

    fn exit(&self, _: &tracing::span::Id) {}
}

fn test_run(benchmark_id: &str) -> aiperf_core::config::model::BenchmarkRun {
    use aiperf_core::config::model::BenchmarkConfig;
    aiperf_core::config::model::BenchmarkRun {
        benchmark_id: benchmark_id.into(),
        artifact_dir: "/tmp/admitted-session-fixture".into(),
        cfg: BenchmarkConfig::default(),
        cli_command: None,
        label: String::new(),
        random_seed: Some(42),
        planned_replay_traces: Default::default(),
        authored_corpus_bounds: None,
        sweep_id: None,
        trial: 0,
        variation: None,
        variables: Default::default(),
    }
}

/// One bound controller: the frozen admission plan plus the application
/// transport on one real TCP loopback host.
struct AdmittedController {
    velo: Arc<Velo>,
    coordinate: String,
    transport: VeloControllerTransport,
    material: PrivateBootstrapMaterial,
    slots: aiperf_core::protocol::controller::join::projection::LocalSecretSlots,
    trust: TrustMode,
}

/// One admitted worker group: its velo instance, client, and committed guard.
struct AdmittedWorker {
    client: VeloWorkerGroupClient,
    guard: Arc<AdmittedSessionGuard>,
}

impl AdmittedController {
    async fn bind(worker_group_count: u32, trust: TrustMode) -> Self {
        let run = test_run("bm-1");
        let (projection, slots) = SecretFreeRun::extract_with_inventory(
            &run,
            &aiperf_core::model::exchange::redact::SecretValues::new([]),
        )
        .expect("secret-free projection");
        let material =
            PrivateBootstrapMaterial::generate(trust, slots.clone()).expect("bootstrap material");
        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind listener");
        let coordinate = format!("tcp://{}", listener.local_addr().expect("listener address"));
        let velo = build_velo(BindSpec::TcpListener(listener))
            .await
            .expect("controller velo");
        let guard =
            AdmittedSessionGuard::controller(trust, worker_group_count).expect("controller guard");
        let transport = prepare_admitted_fixture(
            Arc::clone(&velo),
            &material,
            &projection,
            Arc::clone(&guard),
            worker_group_count,
        )
        .expect("frozen admission plan and bound controller");
        transport
            .install_receipt_delay_for_probe(|| {
                Box::pin(tokio::time::sleep(Duration::from_secs(2)))
            })
            .expect("authored lost-reply delay");
        Self {
            velo,
            coordinate,
            transport,
            material,
            slots,
            trust,
        }
    }

    fn controller_peer(&self) -> PeerInfo {
        self.velo.messenger().peer_info()
    }

    /// Build a worker client before its join (the guard is still
    /// uncommitted), run the real admission exchange, and return the
    /// committed worker.
    async fn admit_worker(&self, worker_group_id: u32) -> AdmittedWorker {
        let (client, guard, connected, velo) = self.prejoin_worker(worker_group_id).await;
        let material = self
            .material
            .for_worker(self.slots.clone())
            .expect("worker bootstrap material");
        join_worker(
            &velo,
            &connected,
            &material,
            &guard,
            None,
            RegistrationDeadline::after(Duration::from_secs(10)),
        )
        .await
        .expect("join worker");
        AdmittedWorker { client, guard }
    }

    /// A worker whose client exists before admission: the state the
    /// tokenizer-ready receiver is installed into.
    async fn prejoin_worker(
        &self,
        worker_group_id: u32,
    ) -> (
        VeloWorkerGroupClient,
        Arc<AdmittedSessionGuard>,
        aiperf_engine::distributed::transport::connect::probe::ConnectedController,
        Arc<Velo>,
    ) {
        let velo = build_velo(BindSpec::TcpLoopback)
            .await
            .expect("worker velo");
        let connected = connect_controller_until(
            &velo,
            &self.coordinate,
            RegistrationDeadline::after(Duration::from_secs(10)),
        )
        .await
        .expect("connect controller");
        let guard =
            AdmittedSessionGuard::worker(self.trust, worker_group_id).expect("worker guard");
        let client = VeloWorkerGroupClient::new(
            Arc::clone(&velo),
            connected.peer().clone(),
            Arc::clone(&guard),
        )
        .expect("worker client");
        (client, guard, connected, velo)
    }
}

#[tokio::test]
async fn marker_agreement_token_and_mac_resolve_actual_unequal_widths() {
    use aiperf_core::model::distributed::marker_frontier::MarkerPhaseBudget;
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(2, trust).await;
        fixture
            .transport
            .configure_marker_floors_for_probe(
                "bm-1",
                vec![MarkerPhaseBudget {
                    requests: None,
                    sessions: Some(2),
                }],
            )
            .unwrap();
        let first = fixture.admit_worker(0).await;
        let second = fixture.admit_worker(1).await;
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        let (a, b) = tokio::time::timeout(Duration::from_secs(5), async {
            tokio::join!(
                first.client.resolve_marker_floors_for_probe(
                    "bm-1".into(),
                    0,
                    3,
                    cancellation.clone()
                ),
                second.client.resolve_marker_floors_for_probe(
                    "bm-1".into(),
                    1,
                    1,
                    cancellation.clone()
                ),
            )
        })
        .await
        .unwrap();
        let resolved = a.unwrap();
        assert_eq!(resolved, b.unwrap());
        assert_eq!(resolved.widths, [3, 1]);
        assert_eq!(resolved.floors, [0, 7]);
        assert_eq!(
            first
                .client
                .resolve_marker_floors_for_probe("bm-1".into(), 0, 3, cancellation.clone())
                .await
                .unwrap(),
            resolved
        );
        for (benchmark, group, width) in [("other", 0, 3), ("bm-1", 0, 0), ("bm-1", 0, 2)] {
            assert!(
                first
                    .client
                    .resolve_marker_floors_for_probe(
                        benchmark.into(),
                        group,
                        width,
                        cancellation.clone()
                    )
                    .await
                    .is_err()
            );
        }
    }
}

#[tokio::test]
async fn marker_agreement_malformed_foreign_and_oversized_declarations_are_rejected() {
    use aiperf_core::model::distributed::marker_frontier::MarkerPhaseBudget;
    use aiperf_engine::distributed::transport::HANDLER_MARKER_FLOORS;
    use aiperf_engine::distributed::transport::marker_floors::MarkerFloorDeclaration;
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(2, trust).await;
        fixture
            .transport
            .configure_marker_floors_for_probe(
                "bm-1",
                vec![MarkerPhaseBudget {
                    requests: Some(2),
                    sessions: None,
                }],
            )
            .unwrap();
        let worker = fixture.admit_worker(0).await;
        let foreign = rmp_serde::to_vec(&MarkerFloorDeclaration {
            benchmark_id: "bm-1".into(),
            worker_group_id: 1,
            worker_slots: 1,
        })
        .unwrap();
        let oversized = rmp_serde::to_vec(&MarkerFloorDeclaration {
            benchmark_id: "x".repeat(MacPurpose::MarkerFloorRequest.max_payload_bytes()),
            worker_group_id: 0,
            worker_slots: 1,
        })
        .unwrap();
        assert!(rmp_serde::from_slice::<MarkerFloorDeclaration>(&oversized).is_ok());
        for (body, expected_submit) in [
            (Bytes::from(foreign), true),
            (Bytes::from_static(b"invalid"), true),
            // Token mode reaches the receiver's explicit purpose bound;
            // MAC mode separately refuses the oversized sender frame.
            (Bytes::from(oversized), trust == TrustMode::Token),
        ] {
            let submitted = std::sync::atomic::AtomicBool::new(false);
            let result = worker
                .guard
                .submit_worker(MacPurpose::MarkerFloorRequest, body, |peer, wire| {
                    submitted.store(true, Ordering::SeqCst);
                    let velo = worker.client.velo().clone();
                    async move {
                        velo.unary(HANDLER_MARKER_FLOORS)
                            .unwrap()
                            .raw_payload(wire)
                            .instance(peer.instance_id())
                            .send()
                            .await
                    }
                })
                .await;
            assert!(!matches!(result, Ok(Ok(_))));
            assert_eq!(submitted.load(Ordering::SeqCst), expected_submit);
        }
        assert_eq!(
            fixture
                .transport
                .declare_marker_floors_for_probe(&MarkerFloorDeclaration {
                    benchmark_id: "bm-1".into(),
                    worker_group_id: 0,
                    worker_slots: 1
                }),
            aiperf_engine::distributed::transport::marker_floors::MarkerFloorStatus::Pending
        );
    }
}

#[tokio::test]
async fn marker_agreement_original_deadline_is_not_extended_by_pending_members() {
    use aiperf_core::model::distributed::marker_frontier::MarkerPhaseBudget;
    use aiperf_engine::distributed::transport::marker_floors::MarkerFloorDeclaration;
    let fixture = AdmittedController::bind(2, TrustMode::Mac).await;
    fixture
        .transport
        .configure_marker_floors_for_probe(
            "bm-1",
            vec![MarkerPhaseBudget {
                requests: Some(2),
                sessions: None,
            }],
        )
        .unwrap();
    let worker = fixture.admit_worker(0).await;
    tokio::time::pause();
    let deadline = RegistrationDeadline::after(Duration::from_secs(1));
    let expires = deadline.instant();
    let waiting = worker.client.resolve_marker_floors_until_for_probe(
        MarkerFloorDeclaration {
            benchmark_id: "bm-1".into(),
            worker_group_id: 0,
            worker_slots: 1,
        },
        deadline,
        aiperf_core::clock::cancellation::RunCancellation::new(),
    );
    tokio::pin!(waiting);
    for expected in 1..=3 {
        // Velo's I/O tasks also use timers. Advance those explicitly while
        // retaining the original deadline and proving each consumed receipt.
        let observed = async {
            while tokio::time::Instant::now() < expires {
                for _ in 0..100 {
                    if worker
                        .client
                        .marker_pending_receipts_for_probe()
                        .load(Ordering::SeqCst)
                        >= expected
                    {
                        return;
                    }
                    tokio::task::yield_now().await;
                }
                tokio::time::advance(Duration::from_millis(1)).await;
            }
            panic!("authenticated Pending receipt was not consumed before the original deadline");
        };
        tokio::select! {
            result = &mut waiting => panic!("agreement ended before Pending control: {result:?}"),
            () = observed => {},
        }
    }
    assert_eq!(
        worker
            .client
            .marker_pending_receipts_for_probe()
            .load(Ordering::SeqCst),
        3
    );
    // Await an independent timer so the driver processes the original
    // deadline's millisecond tick without polling the agreement to completion.
    tokio::time::sleep_until(expires).await;
    assert!(tokio::time::Instant::now() <= expires + Duration::from_millis(1));
    let std::task::Poll::Ready(Err(error)) = futures::poll!(&mut waiting) else {
        panic!("Pending receipts extended the original marker agreement deadline");
    };
    assert!(error.to_string().contains("deadline elapsed"));
}

#[tokio::test]
async fn marker_agreement_missing_member_is_cancellable_in_token_and_mac_modes() {
    use aiperf_core::model::distributed::marker_frontier::MarkerPhaseBudget;
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(2, trust).await;
        fixture
            .transport
            .configure_marker_floors_for_probe(
                "bm-1",
                vec![MarkerPhaseBudget {
                    requests: Some(2),
                    sessions: None,
                }],
            )
            .unwrap();
        let worker = fixture.admit_worker(0).await;
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        let waiting = worker.client.resolve_marker_floors_for_probe(
            "bm-1".into(),
            0,
            1,
            cancellation.clone(),
        );
        tokio::pin!(waiting);
        assert!(futures::poll!(&mut waiting).is_pending());
        cancellation.cancel();
        assert!(waiting.await.unwrap_err().to_string().contains("cancelled"));
    }
}

/// Drive a production-built inventory through authenticated receipt admission
/// and the caller's actual controller accounting, including exact retries.
pub(crate) async fn exercise_phase_signal_inventory(
    trust: TrustMode,
    phases: Vec<String>,
    signals: &[(&str, WorkerGroupPhaseSignal, bool, bool)],
    mut account: impl AsyncFnMut(u32, &str, WorkerGroupPhaseSignal) -> anyhow::Result<()>,
) {
    let mut fixture = AdmittedController::bind(2, trust).await;
    fixture
        .transport
        .configure_phase_signals_for_probe(phases)
        .unwrap();
    let mut workers = [fixture.admit_worker(0).await, fixture.admit_worker(1).await];
    for &(phase, signal, admitted, expected_commit) in signals {
        for (group, worker) in workers.iter_mut().enumerate() {
            let message = WorkerGroupMessage::PhaseSignal {
                worker_group_id: group as u32,
                phase: phase.to_owned(),
                signal,
            };
            tokio::time::timeout(Duration::from_secs(5), async {
                if !admitted {
                    worker
                        .client
                        .send(&message)
                        .await
                        .expect_err("unplanned phase refused");
                    return;
                }
                {
                    let send = worker.client.send(&message);
                    tokio::pin!(send);
                    let received = tokio::select! {
                        result = &mut send => {
                            panic!("receipt completed before accounting: {result:?}")
                        },
                        received = fixture.transport.recv() => received.unwrap().unwrap(),
                    };
                    let WorkerGroupMessage::PhaseSignal {
                        worker_group_id,
                        phase: received_phase,
                        signal: received_signal,
                    } = received.payload()
                    else {
                        panic!("expected admitted phase signal");
                    };
                    assert_eq!(*worker_group_id, group as u32);
                    assert_eq!(received_phase, phase);
                    assert_eq!(*received_signal, signal);
                    let accounting =
                        account(*worker_group_id, received_phase, *received_signal).await;
                    assert_eq!(
                        accounting.is_ok(),
                        expected_commit,
                        "independent accounting expectation for \
                         {received_phase}/{received_signal:?}: {accounting:?}"
                    );
                    fixture
                        .transport
                        .finish_phase_signal_for_probe(&received, expected_commit)
                        .unwrap();
                    assert_eq!(send.await.is_ok(), expected_commit, "original receipt");
                }
                // An identical terminal retry returns its stored disposition,
                // never another controller event or another gate arrival.
                assert_eq!(worker.client.send(&message).await.is_ok(), expected_commit);
            })
            .await
            .expect("bounded phase receipt exchange");
            assert_no_controller_message(&mut fixture.transport);
        }
    }
}

fn rmp<T: serde::Serialize>(value: &T) -> Bytes {
    Bytes::from(rmp_serde::to_vec(value).expect("encode test frame"))
}

/// Seal one application payload under this worker's committed session
/// without sending it, so a test can ship bytes naming another group.
async fn seal_worker_frame(
    guard: &Arc<AdmittedSessionGuard>,
    purpose: MacPurpose,
    body: Bytes,
) -> Bytes {
    guard
        .submit_worker(purpose, body, |_, wire| async move { wire })
        .await
        .expect("seal worker frame")
}

async fn send_unary(
    worker_group: &Velo,
    controller: &PeerInfo,
    handler: &str,
    body: Bytes,
) -> anyhow::Result<Bytes> {
    worker_group
        .unary(handler)?
        .raw_payload(body)
        .instance(controller.instance_id())
        .send()
        .await
}

fn assert_no_controller_message(controller: &mut VeloControllerTransport) {
    // These callers have consumed authenticated replies. The handler has
    // already decided whether to enqueue; a quiet-time margin proves no more.
    assert!(
        matches!(
            controller.receiver_for_probe().try_recv(),
            Err(tokio::sync::mpsc::error::TryRecvError::Empty)
        ),
        "an invalid or duplicate frame reached the controller application channel"
    );
}

fn sample_partition(worker_group_id: u32) -> RecordsShardPartition {
    let mut record = RecordIngest::minimal(1_000, 5_000, Phase::Profiling);
    record.request_index = Some(worker_group_id as usize);
    RecordsShardPartition::new(worker_group_id, vec![record]).with_graph_allocation(Some(
        aiperf_workloads::graph::placement::PreparedGraphAllocation::new(2).unwrap(),
    ))
}

fn sample_store_partition(worker_group_id: u32) -> ColumnStorePartition {
    let mut accumulator = MetricsAccumulator::new();
    accumulator.process_record(&RecordIngest::minimal(1_000, 5_000, Phase::Profiling));
    ColumnStorePartition::from_accumulator(worker_group_id, &accumulator).with_graph_allocation(
        Some(aiperf_workloads::graph::placement::PreparedGraphAllocation::new(2).unwrap()),
    )
}

fn sample_chunk(worker_group_id: u32) -> aiperf_engine::distributed::BoundedChunkV1 {
    aiperf_engine::distributed::BoundedChunkV1 {
        worker_group_id,
        chunk_index: 0,
        total_chunks: 1,
        byte_offset: 0,
        byte_length: 0,
        digest: [0u8; 32],
        is_terminal: true,
        bytes: Vec::new(),
    }
}

fn sample_bundle(
    worker_group_id: u32,
) -> aiperf_engine::distributed::capture::WorkerGroupCaptureBundleV1 {
    aiperf_engine::distributed::capture::WorkerGroupCaptureBundleV1 {
        worker_group_id,
        exact_chunk_count: 0,
        exact_byte_length: 0,
        folded_metrics: aiperf_engine::distributed::capture::FoldedProjection::Absent,
        folded_summary: aiperf_engine::distributed::capture::FoldedProjection::Absent,
        replay_terminal_evidence: None,
    }
}

fn sample_heartbeat() -> aiperf_core::model::distributed::heartbeat::MetricsHeartbeat {
    let mut accumulator = HeartbeatAccumulator::new();
    accumulator.observe(Some(20.0), Some(5.0), Some(50.0));
    accumulator.snapshot(1, Default::default(), Default::default())
}

fn sample_live_snapshot(worker_group_id: u32) -> WorkerGroupLiveSnapshotV2 {
    use aiperf_core::protocol::runner_v2::{PhaseKindV2, PhaseLifecycleStateV2};

    WorkerGroupLiveSnapshotV2 {
        protocol_version: 2,
        benchmark_id: "bm-1".to_string(),
        worker_group_id,
        revision: 0,
        observed_at_ns: 1,
        phases: vec![
            aiperf_engine::distributed::worker_group::live::WorkerGroupPhaseStateV2 {
                phase_index: 0,
                phase_name: "profiling".to_string(),
                phase_kind: PhaseKindV2::Profiling,
                revision: 0,
                state: PhaseLifecycleStateV2::Started,
                observed_at_ns: 1,
                completion_reason: None,
                progress: None,
            },
        ],
        accumulator: aiperf_engine::distributed::worker_group::live::MergeableAccumulatorV2 {
            schema_version: 1,
            heartbeat: sample_heartbeat(),
        },
        health: None,
        gpus: Vec::new(),
        stream_chunks_received: None,
        records_folded: None,
        memory: None,
    }
}

async fn receive_live_snapshot(
    transport: &mut VeloControllerTransport,
) -> WorkerGroupLiveSnapshotV2 {
    let message = tokio::time::timeout(Duration::from_secs(2), transport.recv())
        .await
        .expect("live controller recv deadline")
        .expect("live controller recv")
        .expect("live frame");
    match message.payload().clone() {
        WorkerGroupMessage::LiveSnapshot(snapshot) => *snapshot,
        other => panic!("expected live snapshot, got {other:?}"),
    }
}

fn assert_sample_checkpoint_totals(latest: &WorkerGroupLiveSnapshotV2) {
    let checkpoint =
        aiperf_engine::distributed::partial_checkpoint::build_checkpoint_snapshot([latest], 1, 0);
    let raw = serde_json::to_value(checkpoint).expect("checkpoint JSON");
    assert_eq!(raw["successful_request_count"].as_u64(), Some(4));
    assert_eq!(raw["error_request_count"].as_u64(), Some(1));
    assert_eq!(raw["total_records"].as_u64(), Some(5));
}

/// Rejection drive behind one warning-counting isolated child: refused
/// frames cannot reach the application channel or move a barrier.
/// Unauthenticated floods emit no warnings; authenticated role mismatch
/// diagnostics contain only bounded identity fields, never raw payloads.
#[test]
fn unauthenticated_and_foreign_frames_never_reach_the_application() {
    if std::env::var_os(REJECTION_CHILD_ENV).is_none() {
        aiperf_test_support::isolation::run_isolated_child_test(
            REJECTION_TEST,
            REJECTION_CHILD_ENV,
            |command| {
                command.env("RUST_TEST_THREADS", "1");
            },
        );
        return;
    }

    let trace_events = Arc::new(AtomicUsize::new(0));
    tracing::subscriber::set_global_default(WarningCountingSubscriber(Arc::clone(&trace_events)))
        .expect("install isolated trace subscriber");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(4)
        .enable_all()
        .build()
        .expect("rejection runtime");
    runtime.block_on(async {
        for trust in [TrustMode::Token, TrustMode::Mac] {
            rejection_drive(Arc::clone(&trace_events), trust).await;
        }
    });
}

async fn rejection_drive(trace_events: Arc<AtomicUsize>, trust: TrustMode) {
    let mut fixture = AdmittedController::bind(2, trust).await;
    let worker = fixture.admit_worker(0).await;
    let controller_peer = fixture.controller_peer();
    // The join's own traces precede the baseline; rejection must add none.
    let baseline = trace_events.load(Ordering::Relaxed);

    // An unjoined peer's raw frames are refused by every application route.
    let outsider = build_velo(BindSpec::TcpLoopback)
        .await
        .expect("outsider velo");
    outsider
        .register_peer(controller_peer.clone())
        .expect("register controller peer");
    for (handler, body) in [
        (
            HANDLER_PREFLIGHT,
            rmp(&WorkerGroupMessage::Preflight {
                worker_group_id: 0,
                result: Ok(()),
            }),
        ),
        (
            HANDLER_PHASE_SIGNAL,
            rmp(&WorkerGroupMessage::PhaseSignal {
                worker_group_id: 0,
                phase: "profiling".to_owned(),
                signal: WorkerGroupPhaseSignal::Complete,
            }),
        ),
        (
            HANDLER_HEARTBEAT,
            rmp(&WorkerGroupMessage::Heartbeat {
                worker_group_id: 0,
                heartbeat: Box::new(sample_heartbeat()),
            }),
        ),
        (
            HANDLER_LIVE_SNAPSHOT,
            rmp(&WorkerGroupMessage::LiveSnapshot(Box::new(
                sample_live_snapshot(0),
            ))),
        ),
        (
            HANDLER_PARTITION,
            rmp(&WorkerGroupPartitionShip {
                worker_group_id: 0,
                partition: sample_partition(0),
            }),
        ),
        (
            HANDLER_STORE_PARTITION,
            rmp(&WorkerGroupStorePartitionShip {
                worker_group_id: 0,
                partition: sample_store_partition(0),
            }),
        ),
        (HANDLER_CAPTURE_CHUNK, rmp(&sample_chunk(0))),
        (HANDLER_CAPTURE_BUNDLE, rmp(&sample_bundle(0))),
        (
            HANDLER_OTEL_DRAIN_COMPLETE,
            rmp(&OtelDrainComplete { worker_group_id: 0 }),
        ),
        (
            HANDLER_WORKER_GROUP_FINALIZED,
            rmp(&WorkerGroupFinalized {
                worker_group_id: 0,
                exit_code: 0,
                interrupted_by_sigterm: false,
            }),
        ),
        (
            HANDLER_CONTROL_READY,
            rmp(&WorkerGroupControlReadyV2 {
                protocol_version: 2,
                benchmark_id: "bm-1".into(),
                worker_group_id: 0,
                peer: rmp_serde::to_vec(&outsider.messenger().peer_info()).expect("outsider peer"),
            }),
        ),
    ] {
        let rejection = send_unary(&outsider, &controller_peer, handler, body)
            .await
            .expect_err("an unjoined frame must be rejected");
        assert!(
            rejection.to_string().contains("AdmissionRejected"),
            "{handler} did not use the constant admission rejection: {rejection}"
        );
    }

    let flood_frame = rmp(&WorkerGroupMessage::Heartbeat {
        worker_group_id: 0,
        heartbeat: Box::new(sample_heartbeat()),
    });
    futures::stream::iter(0..10_000)
        .for_each_concurrent(Some(16), |_| {
            let body = flood_frame.clone();
            let outsider = &outsider;
            let controller_peer = &controller_peer;
            async move {
                let error = send_unary(outsider, controller_peer, HANDLER_HEARTBEAT, body)
                    .await
                    .expect_err("unjoined heartbeat flood must be rejected");
                assert!(error.to_string().contains("AdmissionRejected"));
            }
        })
        .await;
    assert_eq!(trace_events.load(Ordering::Relaxed), baseline);

    // A committed worker group cannot speak in another group's name: the
    // payload's identity claim is checked against the admitted session's
    // member, never trusted.
    let foreign: &[(MacPurpose, &'static str, Bytes)] = &[
        (
            MacPurpose::Preflight,
            HANDLER_PREFLIGHT,
            rmp(&WorkerGroupMessage::Preflight {
                worker_group_id: 1,
                result: Ok(()),
            }),
        ),
        (
            MacPurpose::Heartbeat,
            HANDLER_HEARTBEAT,
            rmp(&WorkerGroupMessage::Heartbeat {
                worker_group_id: 1,
                heartbeat: Box::new(sample_heartbeat()),
            }),
        ),
        (
            MacPurpose::PhaseSignal,
            HANDLER_PHASE_SIGNAL,
            rmp(&WorkerGroupMessage::PhaseSignal {
                worker_group_id: 1,
                phase: "profiling".to_owned(),
                signal: WorkerGroupPhaseSignal::Complete,
            }),
        ),
        (
            MacPurpose::LiveSnapshot,
            HANDLER_LIVE_SNAPSHOT,
            rmp(&WorkerGroupMessage::LiveSnapshot(Box::new(
                sample_live_snapshot(1),
            ))),
        ),
        (
            MacPurpose::Partition,
            HANDLER_PARTITION,
            rmp(&WorkerGroupPartitionShip {
                worker_group_id: 1,
                partition: sample_partition(1),
            }),
        ),
        (
            MacPurpose::StorePartition,
            HANDLER_STORE_PARTITION,
            rmp(&WorkerGroupStorePartitionShip {
                worker_group_id: 1,
                partition: sample_store_partition(1),
            }),
        ),
        (
            MacPurpose::CaptureChunk,
            HANDLER_CAPTURE_CHUNK,
            rmp(&sample_chunk(1)),
        ),
        (
            MacPurpose::CaptureBundle,
            HANDLER_CAPTURE_BUNDLE,
            rmp(&sample_bundle(1)),
        ),
        (
            MacPurpose::OtelDrainComplete,
            HANDLER_OTEL_DRAIN_COMPLETE,
            rmp(&OtelDrainComplete { worker_group_id: 1 }),
        ),
        (
            MacPurpose::WorkerGroupFinalized,
            HANDLER_WORKER_GROUP_FINALIZED,
            rmp(&WorkerGroupFinalized {
                worker_group_id: 1,
                exit_code: 0,
                interrupted_by_sigterm: false,
            }),
        ),
        (
            MacPurpose::ControlReady,
            HANDLER_CONTROL_READY,
            rmp(&WorkerGroupControlReadyV2 {
                protocol_version: 2,
                benchmark_id: "bm-1".into(),
                worker_group_id: 1,
                peer: rmp_serde::to_vec(&worker.client.local_peer()).expect("worker peer"),
            }),
        ),
    ];
    for (purpose, handler, body) in foreign {
        let wire = seal_worker_frame(&worker.guard, *purpose, body.clone()).await;
        let rejection = send_unary(worker.client.velo(), &controller_peer, handler, wire)
            .await
            .expect_err("a foreign-group frame must be rejected");
        assert!(
            rejection.to_string().contains("AdmissionRejected"),
            "{handler} did not use the constant admission rejection: {rejection}"
        );
    }

    assert_no_controller_message(&mut fixture.transport);

    // The admitted session and outer ship both name group 0. Reject the
    // independently forged partition owner even after those checks pass.
    for (purpose, handler, body) in [
        (
            MacPurpose::Partition,
            HANDLER_PARTITION,
            rmp(&WorkerGroupPartitionShip {
                worker_group_id: 0,
                partition: sample_partition(1),
            }),
        ),
        (
            MacPurpose::StorePartition,
            HANDLER_STORE_PARTITION,
            rmp(&WorkerGroupStorePartitionShip {
                worker_group_id: 0,
                partition: sample_store_partition(1),
            }),
        ),
    ] {
        let wire = seal_worker_frame(&worker.guard, purpose, body).await;
        let rejection = send_unary(worker.client.velo(), &controller_peer, handler, wire)
            .await
            .expect_err("a foreign inner partition owner must be rejected");
        assert!(
            rejection.to_string().contains("AdmissionRejected"),
            "{handler} did not reject the foreign inner partition owner: {rejection}"
        );
        assert_no_controller_message(&mut fixture.transport);
    }

    assert!(
        fixture
            .transport
            .control_channel()
            .finalized_groups_for_probe()
            .is_empty()
    );
    assert_eq!(
        fixture
            .transport
            .admission_for_probe()
            .phaser()
            .gate_status(PROCESS_FINALIZED_GATE_ID)
            .unwrap()
            .arrived,
        0
    );
    assert!(
        fixture
            .transport
            .admission_for_probe()
            .phaser()
            .gate_status(START_GATE_ID)
            .is_some_and(|status| !status.ready),
        "a foreign preflight must not advance the START gate"
    );
    assert!(
        fixture
            .transport
            .control_channel()
            .wait_for_planned_worker_group_finalization_for_probe(Duration::from_millis(50))
            .await
            .is_err(),
        "a foreign finalize must not release the barrier"
    );
    assert!(
        fixture.transport.control_routes_for_probe().lock()[1].is_none(),
        "a foreign control route must not register"
    );
    assert_eq!(
        trace_events.load(Ordering::Relaxed),
        baseline + 1,
        "only the authenticated heartbeat role mismatch may warn"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn worker_group_registers_ships_heartbeat_and_partition() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = AdmittedController::bind(4, trust).await;
        let mut worker = fixture.admit_worker(3).await;
        assert!(
            worker
                .client
                .send(&WorkerGroupMessage::Heartbeat {
                    worker_group_id: 0,
                    heartbeat: Box::new(sample_heartbeat()),
                })
                .await
                .is_err(),
            "client must refuse to speak for another group"
        );

        worker
            .client
            .send(&WorkerGroupMessage::Heartbeat {
                worker_group_id: 3,
                heartbeat: Box::new(sample_heartbeat()),
            })
            .await
            .expect("ship heartbeat");
        worker
            .client
            .send(&WorkerGroupMessage::Partition(Box::new(sample_partition(
                3,
            ))))
            .await
            .expect("ship partition");

        // Both authenticated replies prove enqueue, not merely submission:
        // the heartbeat must already precede the partition with no waiting.
        assert!(matches!(
            fixture
                .transport
                .receiver_for_probe()
                .try_recv()
                .expect("heartbeat enqueued")
                .expect("heartbeat")
                .payload(),
            WorkerGroupMessage::Heartbeat {
                worker_group_id: 3,
                ..
            }
        ));
        assert!(matches!(
            fixture.transport.receiver_for_probe().try_recv().expect("partition enqueued").expect("partition").payload(),
            WorkerGroupMessage::Partition(partition)
                if partition.worker_group_id() == 3 && partition.len() == 1
                    && partition.graph_allocation().unwrap().width() == 2
        ));
        fixture.transport.receiver_for_probe().close();
        assert!(
            worker
                .client
                .send(&WorkerGroupMessage::Heartbeat {
                    worker_group_id: 3,
                    heartbeat: Box::new(sample_heartbeat()),
                })
                .await
                .is_err(),
            "a closed collection channel must not acknowledge a heartbeat"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn terminal_lost_receipts_dedup_exact_bytes_and_refuse_conflicts() {
    use aiperf_engine::distributed::BoundedChunkV1;
    use aiperf_engine::distributed::capture::{FoldedProjection, WorkerGroupCaptureBundleV1};
    for trust in [TrustMode::Token, TrustMode::Mac] {
        // Each frame uses a fresh fixture so records/store share one terminal slot.
        for kind in 0..5 {
            let mut fixture = AdmittedController::bind(1, trust).await;
            let mut worker = fixture.admit_worker(0).await;
            let message = match kind {
                0 => WorkerGroupMessage::Heartbeat {
                    worker_group_id: 0,
                    heartbeat: Box::new(sample_heartbeat()),
                },
                1 => WorkerGroupMessage::Partition(Box::new(sample_partition(0))),
                2 => WorkerGroupMessage::StorePartition(Box::new(
                    ColumnStorePartition::from_accumulator(0, &MetricsAccumulator::new()),
                )),
                3 => WorkerGroupMessage::CaptureChunk(Box::new(BoundedChunkV1 {
                    worker_group_id: 0,
                    chunk_index: 0,
                    total_chunks: 1,
                    byte_offset: 0,
                    byte_length: 1,
                    digest: *blake3::hash(b"a").as_bytes(),
                    is_terminal: true,
                    bytes: b"a".to_vec(),
                })),
                _ => WorkerGroupMessage::CaptureBundle(Box::new(WorkerGroupCaptureBundleV1 {
                    worker_group_id: 0,
                    exact_chunk_count: 0,
                    exact_byte_length: 0,
                    folded_metrics: FoldedProjection::Absent,
                    folded_summary: FoldedProjection::Absent,
                    replay_terminal_evidence: None,
                })),
            };
            fixture
                .transport
                .terminal_reply_fault_for_probe(FinalizationReplyFault::DelayOnce);
            tokio::time::timeout(Duration::from_secs(5), worker.client.send(&message))
                .await
                .expect("bounded recovery")
                .expect("lost receipt recovers");
            worker.client.send(&message).await.expect("exact re-ship");
            let received = fixture
                .transport
                .receiver_for_probe()
                .try_recv()
                .expect("one delivery")
                .unwrap();
            assert_eq!(
                rmp_serde::to_vec(received.payload()).unwrap(),
                rmp_serde::to_vec(&message).unwrap()
            );
            assert!(
                fixture.transport.receiver_for_probe().try_recv().is_err(),
                "retry must not reach accounting"
            );
            if kind == 1 {
                let other_kind = WorkerGroupMessage::StorePartition(Box::new(
                    ColumnStorePartition::from_accumulator(0, &MetricsAccumulator::new()),
                ));
                assert!(
                    worker.client.send(&other_kind).await.is_err(),
                    "partition kind cannot change"
                );
            }
            // Retrying the original after a conflict must still return the first
            // receipt rather than replacing the immutable fingerprint.
            let original = rmp_serde::to_vec(&message).unwrap();
            let mut changed = message;
            match &mut changed {
                WorkerGroupMessage::Heartbeat { heartbeat, .. } => {
                    heartbeat.counters.completed += 1;
                }
                WorkerGroupMessage::Partition(partition) => {
                    **partition = sample_partition(0).with_graph_allocation(Some(
                        aiperf_workloads::graph::placement::PreparedGraphAllocation::new(3)
                            .unwrap(),
                    ));
                }
                WorkerGroupMessage::StorePartition(partition) => {
                    **partition =
                        ColumnStorePartition::from_accumulator(0, &MetricsAccumulator::new())
                            .with_graph_allocation(Some(
                                aiperf_workloads::graph::placement::PreparedGraphAllocation::new(3)
                                    .unwrap(),
                            ));
                }
                WorkerGroupMessage::CaptureChunk(chunk) => {
                    chunk.bytes[0] = b'b';
                    chunk.digest = *blake3::hash(&chunk.bytes).as_bytes();
                }
                WorkerGroupMessage::CaptureBundle(bundle) => {
                    bundle.folded_summary =
                        FoldedProjection::Present(serde_json::json!({"changed": true}));
                }
                _ => unreachable!(),
            }
            // Returned refusals must finish promptly, not spend the 30-second budget.
            assert!(
                tokio::time::timeout(Duration::from_secs(2), worker.client.send(&changed))
                    .await
                    .expect("permanent refusal is not retried")
                    .is_err()
            );
            assert!(
                fixture.transport.receiver_for_probe().try_recv().is_err(),
                "conflict cannot replace or enqueue"
            );
            let original: WorkerGroupMessage = rmp_serde::from_slice(&original).unwrap();
            worker
                .client
                .send(&original)
                .await
                .expect("conflict did not replace original");
            assert!(fixture.transport.receiver_for_probe().try_recv().is_err());
            fixture.transport.receiver_for_probe().close();
            assert!(
                worker.client.send(&original).await.is_err(),
                "even exact retry refuses closed collection"
            );
            assert!(
                worker.client.send(&changed).await.is_err(),
                "closed collection refuses"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_checkpoint_frames_cannot_claim_an_admitted_siblings_identity() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        for forged in [
            WorkerGroupMessage::RequestCheckpointChunk(Box::new(
                aiperf_engine::distributed::transport::RequestCheckpointChunk {
                    worker_group_id: 1,
                    sequence: 0,
                    bytes: b"{\"row\":1}\n".to_vec(),
                },
            )),
            WorkerGroupMessage::RequestCheckpointBundle(Box::new(
                aiperf_engine::distributed::transport::RequestCheckpointBundle {
                    worker_group_id: 1,
                    chunk_count: 0,
                    row_count: 0,
                    byte_length: 0,
                },
            )),
        ] {
            // Fresh authenticated purposes/connections for each negative, so a
            // previous rejection cannot stand in for the next frame's guard.
            let mut fixture = AdmittedController::bind(2, trust).await;
            let mut worker = fixture.admit_worker(0).await;
            let _sibling = fixture.admit_worker(1).await;
            let valid = WorkerGroupMessage::RequestCheckpointChunk(Box::new(
                aiperf_engine::distributed::transport::RequestCheckpointChunk {
                    worker_group_id: 0,
                    sequence: 0,
                    bytes: b"{\"row\":1}\n".to_vec(),
                },
            ));
            worker
                .client
                .send(&valid)
                .await
                .expect("valid checkpoint control");
            assert!(matches!(
                fixture
                    .transport
                    .recv()
                    .await
                    .unwrap()
                    .as_ref()
                    .map(|frame| frame.payload()),
                Some(WorkerGroupMessage::RequestCheckpointChunk(_))
            ));
            assert!(
                worker.client.send(&forged).await.is_err(),
                "sibling identity must be rejected"
            );
            assert!(
                fixture.transport.receiver_for_probe().try_recv().is_err(),
                "no forged receipt is enqueued"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_checkpoint_frames_are_acknowledged_and_closed_queues_refuse() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = AdmittedController::bind(1, trust).await;
        let mut worker = fixture.admit_worker(0).await;
        let chunk = WorkerGroupMessage::RequestCheckpointChunk(Box::new(
            aiperf_engine::distributed::transport::RequestCheckpointChunk {
                worker_group_id: 0,
                sequence: 0,
                bytes: b"{\"row\":1}\n".to_vec(),
            },
        ));
        worker.client.send(&chunk).await.expect("checkpoint chunk");
        let bundle = WorkerGroupMessage::RequestCheckpointBundle(Box::new(
            aiperf_engine::distributed::transport::RequestCheckpointBundle {
                worker_group_id: 0,
                chunk_count: 1,
                row_count: 1,
                byte_length: 10,
            },
        ));
        worker
            .client
            .send(&bundle)
            .await
            .expect("checkpoint bundle");
        assert_eq!(
            rmp_serde::to_vec(
                &fixture
                    .transport
                    .receiver_for_probe()
                    .try_recv()
                    .expect("chunk delivery")
                    .unwrap()
                    .payload(),
            )
            .unwrap(),
            rmp_serde::to_vec(&chunk).unwrap()
        );
        assert_eq!(
            rmp_serde::to_vec(
                &fixture
                    .transport
                    .receiver_for_probe()
                    .try_recv()
                    .expect("bundle delivery")
                    .unwrap()
                    .payload(),
            )
            .unwrap(),
            rmp_serde::to_vec(&bundle).unwrap()
        );
        fixture.transport.receiver_for_probe().close();
        assert!(worker.client.send(&chunk).await.is_err());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn request_checkpoint_large_canonical_rows_cross_real_velo_from_two_workers() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = AdmittedController::bind(2, trust).await;
        let mut sessions = Vec::new();
        for worker_group_id in 0..2_u32 {
            let worker = fixture.admit_worker(worker_group_id).await;
            sessions.push(request_checkpoint_session_for_probe(worker.client).unwrap());
        }
        let mut expected = std::collections::BTreeMap::new();
        let directory = tempfile::tempdir().unwrap();
        let mut chunks = std::collections::BTreeMap::<u32, Vec<_>>::new();
        let mut bundles = std::collections::BTreeMap::new();
        let (receipt, failure) = tokio::time::timeout(Duration::from_secs(30), async {
            for (worker_group_id, session) in sessions.iter().enumerate() {
                let worker_group_id = worker_group_id as u32;
                let mut ingest = RecordIngest::minimal(1_000_000, 2_000_000, Phase::Profiling);
                ingest.request_index = Some(worker_group_id as usize);
                ingest.global_dispatch_index = Some(worker_group_id as usize);
                ingest.first_token_ns = Some(1_000_000);
                ingest.last_token_ns = Some(2_000_000);
                let captured = CapturedRecord {
                    uuid: uuid::Uuid::from_u128(u128::from(worker_group_id) + 1),
                    x_correlation_id: "x".repeat(
                        aiperf_engine::distributed::DEFAULT_CHUNK_BYTES
                            + if worker_group_id == 0 { 17 } else { 31 },
                    ),
                    output: Default::default(),
                    raw: None,
                    ingest,
                };
                let mut row = Vec::new();
                assert!(
                    aiperf_results::records::write_record_jsonl_row(
                        &mut row,
                        &captured,
                        &MetricsConfig::default(),
                        false,
                        &OutputsWallClock::Virtual,
                    )
                    .unwrap()
                );
                let write_session = session.clone();
                let write_captured = captured.clone();
                // A synchronous write runs off the async driver, inside the outer
                // whole-journey watchdog, so a blocking mutant cannot stall it.
                tokio::task::spawn_blocking(move || {
                    write_session.write(
                        &write_captured,
                        &MetricsConfig::default(),
                        None,
                        false,
                        &OutputsWallClock::Virtual,
                    )
                })
                .await
                .unwrap()
                .unwrap();
                tokio::time::timeout(Duration::from_secs(5), session.finish())
                    .await
                    .expect("worker checkpoint close timed out")
                    .unwrap();
                expected.insert(worker_group_id, (captured.uuid.to_string(), row));
            }

            let mut writer =
                aiperf_engine::distributed::controller::probe::RequestCheckpointWriter::new(
                    directory.path().to_path_buf(),
                    std::path::PathBuf::from("records.jsonl"),
                    i64::MAX,
                    2,
                )
                .await;
            while bundles.len() < 2 {
                let message = tokio::time::timeout(
                    Duration::from_secs(5),
                    fixture.transport.receiver_for_probe().recv(),
                )
                .await
                .expect("checkpoint delivery timed out")
                .expect("checkpoint channel closed")
                .unwrap()
                .payload()
                .clone();
                match &message {
                    WorkerGroupMessage::RequestCheckpointChunk(chunk) => {
                        chunks
                            .entry(chunk.worker_group_id)
                            .or_default()
                            .push((chunk.sequence, chunk.bytes.clone()));
                    }
                    WorkerGroupMessage::RequestCheckpointBundle(bundle) => {
                        bundles.insert(bundle.worker_group_id, bundle.clone());
                    }
                    other => panic!("unexpected checkpoint message: {other:?}"),
                }
                writer.accept(message, 0).unwrap();
            }
            writer.close().await
        })
        .await
        .expect("complete checkpoint write/finish/close journey timed out");
        assert_eq!(failure, None);
        let receipt = receipt.expect("real controller checkpoint receipt");
        assert!(receipt.degraded.is_none());
        assert_eq!(receipt.row_count, 2);
        assert_eq!(
            receipt.byte_length,
            expected
                .values()
                .map(|(_, row)| row.len() as u64)
                .sum::<u64>()
        );
        for (worker_group_id, (_, row)) in &expected {
            let worker_chunks = &chunks[worker_group_id];
            assert!(worker_chunks.len() >= 2);
            let sequences = worker_chunks
                .iter()
                .map(|(sequence, _)| *sequence)
                .collect::<Vec<_>>();
            assert_eq!(sequences, (0..sequences.len() as u64).collect::<Vec<_>>());
            let reassembled = worker_chunks
                .iter()
                .flat_map(|(_, bytes)| bytes.clone())
                .collect::<Vec<_>>();
            assert_eq!(&reassembled, row);
            let bundle = &bundles[worker_group_id];
            assert_eq!(bundle.chunk_count, worker_chunks.len() as u64);
            assert_eq!(bundle.row_count, 1);
            assert_eq!(bundle.byte_length, row.len() as u64);
        }
        let final_bytes = std::fs::read(&receipt.output_path).unwrap();
        let mut final_rows = std::collections::BTreeMap::new();
        for row in final_bytes.split_inclusive(|byte| *byte == b'\n') {
            let value: serde_json::Value = serde_json::from_slice(row).unwrap();
            final_rows.insert(
                value["metadata"]["x_request_id"]
                    .as_str()
                    .unwrap()
                    .to_owned(),
                row.to_vec(),
            );
        }
        let expected_rows = expected
            .into_values()
            .collect::<std::collections::BTreeMap<_, _>>();
        assert_eq!(final_rows, expected_rows);
        fixture.transport.receiver_for_probe().close();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn terminal_silence_exhausts_one_retry_budget_without_reenqueue() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = AdmittedController::bind(1, trust).await;
        let worker = fixture.admit_worker(0).await;
        fixture
            .transport
            .terminal_reply_fault_for_probe(FinalizationReplyFault::DelayAll);
        let body = Bytes::from(
            rmp_serde::to_vec(&WorkerGroupMessage::Heartbeat {
                worker_group_id: 0,
                heartbeat: Box::new(sample_heartbeat()),
            })
            .unwrap(),
        );
        let result = tokio::time::timeout(
            Duration::from_secs(4),
            worker.client.submit_terminal_until_for_probe(
                MacPurpose::Heartbeat,
                HANDLER_HEARTBEAT,
                body,
                tokio::time::Instant::now() + Duration::from_millis(1500),
            ),
        )
        .await
        .expect("logical deadline is bounded");
        assert!(
            result
                .unwrap_err()
                .to_string()
                .contains("retry deadline elapsed")
        );
        assert!(fixture.transport.receiver_for_probe().try_recv().is_ok());
        assert!(fixture.transport.receiver_for_probe().try_recv().is_err());
    }
}

fn sample_phase_lifecycle(
    origin_utc_ns: Option<i64>,
) -> aiperf_core::model::metrics::phase_lifecycle::TerminalPhaseLifecycleFacts {
    use aiperf_core::model::metrics::phase_lifecycle::{
        TerminalPhaseLifecycleFact, TerminalPhaseLifecycleFacts,
    };
    TerminalPhaseLifecycleFacts {
        origin_utc_ns,
        request_report_tail_throttled: false,
        phases: vec![TerminalPhaseLifecycleFact {
            phase_index: 0,
            phase_id: "profiling".to_owned(),
            phase_kind: aiperf_core::model::metrics::Phase::Profiling,
            start_ns: Some(0),
            sent_end_ns: Some(500),
            requests_end_ns: Some(900),
            was_cancelled: false,
        }],
    }
}

fn sample_phase_errors() -> Vec<aiperf_core::model::metrics::phase_errors::TerminalPhaseErrorGroup>
{
    vec![
        aiperf_core::model::metrics::phase_errors::TerminalPhaseErrorGroup {
            phase_index: 0,
            code: Some(500),
            error_type: "NativeRequestError".to_owned(),
            message: "boom".to_owned(),
            cause: Some("root".to_owned()),
            cause_chain: None,
            count: 2,
            representative_end_ns: 900,
            representative_global_dispatch_index: Some(3),
            representative_uuid: uuid::Uuid::from_u128(7),
        },
    ]
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn media_distributions_validate_on_authenticated_terminal_handlers() {
    use aiperf_core::model::metrics::media_fetch::MediaFetchDistributions;
    let distribution = |tag, sample| {
        aiperf_core::model::metrics::linear_distribution(tag, vec![sample], f64::NAN, 1)
    };
    let measured = MediaFetchDistributions {
        time_to_media_fetch: distribution("time_to_media_fetch", 300.0),
        media_serving_latency: distribution("media_serving_latency", 40.0),
        media_time_to_first_byte: distribution("media_time_to_first_byte", 20.0),
        media_transfer_duration: distribution("media_transfer_duration", 10.0),
        media_bytes_served: distribution("media_bytes_served", 100.0),
        media_fetch_count: distribution("media_fetch_count", 1.0),
    };
    let mut virtual_measured = measured.clone();
    virtual_measured.time_to_media_fetch = None;
    for trust in [TrustMode::Token, TrustMode::Mac] {
        for distributions in [
            None,
            Some(MediaFetchDistributions::default()),
            Some(measured.clone()),
            Some(virtual_measured.clone()),
        ] {
            let counters = distributions.as_ref().map(|value| {
                aiperf_core::model::metrics::report::MediaFetchCounters {
                    total_fetches: u64::from(value.media_serving_latency.is_some()),
                    completed_fetches: u64::from(value.media_serving_latency.is_some()),
                    incomplete_fetches: 0,
                    unmatched: 0,
                    negative_ttmf: 0,
                }
            });
            // A worker group ships exactly one terminal partition kind, so the
            // records and store shapes each ride their own admitted run.
            let mut records_fixture = AdmittedController::bind(2, trust).await;
            let mut records_worker = records_fixture.admit_worker(0).await;
            let records = sample_partition(0)
                .with_media_counters(counters)
                .with_phase_lifecycle(Some(sample_phase_lifecycle(Some(1000))))
                .with_phase_errors(Some(sample_phase_errors()))
                .with_media_distributions(distributions.clone());
            records_worker
                .client
                .send(&WorkerGroupMessage::Partition(Box::new(records)))
                .await
                .unwrap();
            let WorkerGroupMessage::Partition(restored) = records_fixture
                .transport
                .receiver_for_probe()
                .try_recv()
                .unwrap()
                .unwrap()
                .payload()
                .clone()
            else {
                panic!("records")
            };
            assert_eq!(restored.media_distributions(), distributions.as_ref());
            assert_eq!(restored.phase_errors().map(<[_]>::len), Some(1));
            assert_eq!(
                restored.phase_lifecycle().unwrap().origin_utc_ns,
                Some(1000)
            );

            let mut store_fixture = AdmittedController::bind(2, trust).await;
            let mut store_worker = store_fixture.admit_worker(0).await;
            let store = sample_store_partition(0)
                .with_media_counters(counters)
                .with_phase_lifecycle(Some(sample_phase_lifecycle(Some(1000))))
                .with_phase_errors(Some(sample_phase_errors()))
                .with_media_distributions(distributions.clone());
            store_worker
                .client
                .send(&WorkerGroupMessage::StorePartition(Box::new(store)))
                .await
                .unwrap();
            let WorkerGroupMessage::StorePartition(restored) = store_fixture
                .transport
                .receiver_for_probe()
                .try_recv()
                .unwrap()
                .unwrap()
                .payload()
                .clone()
            else {
                panic!("store")
            };
            assert_eq!(restored.media_distributions(), distributions.as_ref());
            assert_eq!(restored.phase_errors().map(<[_]>::len), Some(1));
        }
        // Validation refusals and the forged-owner check ride their own admitted run.
        let mut fixture = AdmittedController::bind(2, trust).await;
        let mut worker = fixture.admit_worker(0).await;
        for mutation in 0..8 {
            let mut invalid = measured.clone();
            let stats = invalid.time_to_media_fetch.as_mut().unwrap();
            match mutation {
                0 => stats.tag = "foreign".into(),
                1 => stats.count = 0,
                2 => stats.avg = aiperf_core::model::metrics::MetricValue::PosInf,
                3 => stats.min = aiperf_core::model::metrics::MetricValue::Finite(-1.0),
                4 => stats.std = Some(f64::NAN),
                5 => {
                    stats.percentiles.remove(&99);
                }
                6 => stats.std = Some(f64::INFINITY),
                _ => {
                    invalid.media_bytes_served = None;
                }
            }
            assert!(
                worker
                    .client
                    .send(&WorkerGroupMessage::Partition(Box::new(
                        sample_partition(0).with_media_distributions(Some(invalid.clone()))
                    )))
                    .await
                    .is_err()
            );
            assert_no_controller_message(&mut fixture.transport);
            assert!(
                worker
                    .client
                    .send(&WorkerGroupMessage::StorePartition(Box::new(
                        sample_store_partition(0).with_media_distributions(Some(invalid))
                    )))
                    .await
                    .is_err()
            );
            assert_no_controller_message(&mut fixture.transport);
        }
        let controller_peer = fixture.controller_peer();
        let body = rmp(&WorkerGroupPartitionShip {
            worker_group_id: 0,
            partition: sample_partition(1).with_media_distributions(Some(measured.clone())),
        });
        let wire = seal_worker_frame(&worker.guard, MacPurpose::Partition, body).await;
        send_unary(
            worker.client.velo(),
            &controller_peer,
            HANDLER_PARTITION,
            wire,
        )
        .await
        .expect_err("forged inner owner");
        assert_no_controller_message(&mut fixture.transport);
        let body = rmp(&WorkerGroupStorePartitionShip {
            worker_group_id: 0,
            partition: sample_store_partition(1).with_media_distributions(Some(measured.clone())),
        });
        let wire = seal_worker_frame(&worker.guard, MacPurpose::StorePartition, body).await;
        send_unary(
            worker.client.velo(),
            &controller_peer,
            HANDLER_STORE_PARTITION,
            wire,
        )
        .await
        .expect_err("forged inner store owner");
        assert_no_controller_message(&mut fixture.transport);
    }
}

/// The terminal phase lifecycle carrier rides the same admitted
/// Token/Mac partition carriage as the prepared allocation: a `Some`
/// carrier roundtrips on both partition shapes, and a carrier-bearing
/// partition with a forged inner owner is still refused before any
/// application enqueue.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn phase_lifecycle_carriers_ride_the_admitted_partition_carriage() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = AdmittedController::bind(2, trust).await;
        let mut worker = fixture.admit_worker(1).await;

        let partition = sample_partition(1).with_phase_lifecycle(Some(sample_phase_lifecycle(
            Some(1_700_000_000_000_000_000),
        )));
        let partition = partition.with_phase_errors(Some(sample_phase_errors()));
        worker
            .client
            .send(&WorkerGroupMessage::Partition(Box::new(partition)))
            .await
            .expect("ship partition");
        let WorkerGroupMessage::Partition(partition) = fixture
            .transport
            .receiver_for_probe()
            .try_recv()
            .expect("partition enqueued")
            .expect("partition")
            .payload()
            .clone()
        else {
            panic!("expected a records partition");
        };
        assert_eq!(
            partition.phase_lifecycle().map(|facts| facts.origin_utc_ns),
            Some(Some(1_700_000_000_000_000_000)),
            "the carrier survives the authenticated records wire"
        );
        assert_eq!(
            partition.phase_errors().map(<[_]>::len),
            Some(1),
            "the error groups survive the authenticated records wire"
        );

        // A worker group ships exactly one terminal partition kind, so the store
        // shape rides its own admitted run.
        let mut store_fixture = AdmittedController::bind(2, trust).await;
        let mut store_worker = store_fixture.admit_worker(1).await;
        let store_partition = sample_store_partition(1)
            .with_phase_lifecycle(Some(sample_phase_lifecycle(Some(
                1_700_000_000_000_000_000,
            ))))
            .with_phase_errors(Some(sample_phase_errors()));
        store_worker
            .client
            .send(&WorkerGroupMessage::StorePartition(Box::new(
                store_partition,
            )))
            .await
            .expect("ship store partition");
        let WorkerGroupMessage::StorePartition(partition) = store_fixture
            .transport
            .receiver_for_probe()
            .try_recv()
            .expect("store partition enqueued")
            .expect("store partition")
            .payload()
            .clone()
        else {
            panic!("expected a store partition");
        };
        assert_eq!(
            partition.phase_lifecycle().map(|facts| facts.origin_utc_ns),
            Some(Some(1_700_000_000_000_000_000)),
            "the carrier survives the authenticated store wire"
        );
        assert_eq!(
            partition.phase_errors().map(<[_]>::len),
            Some(1),
            "the error groups survive the authenticated store wire"
        );

        // A carrier-bearing partition from a forged inner owner is refused
        // exactly like any other: no application enqueue.
        let controller_peer = fixture.controller_peer();
        let body = rmp(&WorkerGroupPartitionShip {
            worker_group_id: 0,
            partition: sample_partition(1).with_phase_lifecycle(Some(sample_phase_lifecycle(
                Some(1_700_000_000_000_000_000),
            ))),
        });
        let wire = seal_worker_frame(&worker.guard, MacPurpose::Partition, body).await;
        send_unary(
            worker.client.velo(),
            &controller_peer,
            HANDLER_PARTITION,
            wire,
        )
        .await
        .expect_err("a foreign inner partition owner must be rejected");
        assert_no_controller_message(&mut fixture.transport);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn two_worker_live_senders_wait_for_authenticated_controller_receipts() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = AdmittedController::bind(2, trust).await;
        for worker_group_id in 0..2 {
            let mut worker = fixture.admit_worker(worker_group_id).await;
            let snapshot = sample_live_snapshot(worker_group_id);
            if worker_group_id == 0 {
                assert!(
                    worker
                        .client
                        .send(&WorkerGroupMessage::LiveSnapshot(Box::new(
                            snapshot.clone()
                        )))
                        .await
                        .is_err(),
                    "unbound live ingress must fail closed"
                );
                fixture
                    .transport
                    .bind_live_benchmark_id("bm-1")
                    .expect("bind live identity");
            }
            tokio::time::timeout(
                Duration::from_secs(5),
                worker
                    .client
                    .send(&WorkerGroupMessage::LiveSnapshot(Box::new(snapshot))),
            )
            .await
            .expect("live receipt deadline")
            .expect("authenticated controller receipt");
            if worker_group_id == 0 {
                let mut wrong_run = sample_live_snapshot(0);
                wrong_run.benchmark_id = "stale-benchmark".into();
                assert!(
                    worker
                        .client
                        .send(&WorkerGroupMessage::LiveSnapshot(Box::new(wrong_run)))
                        .await
                        .is_err(),
                    "a snapshot from the wrong benchmark must not be acknowledged"
                );
            }
            // The client drops immediately after its receipt, as the production
            // one-shot sender does. Both frames must already be in the controller channel.
        }
        for expected in 0..2 {
            let message = tokio::time::timeout(Duration::from_secs(2), fixture.transport.recv())
                .await
                .expect("controller recv deadline")
                .expect("controller recv")
                .expect("live frame");
            assert!(
                matches!(message.payload(), WorkerGroupMessage::LiveSnapshot(snapshot)
                if snapshot.worker_group_id == expected)
            );
        }
        assert_no_controller_message(&mut fixture.transport);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn repeated_phase_identity_is_refused_before_live_receipt_enqueue_and_merge() {
    use aiperf_core::protocol::runner_v2::event::PhaseProgressStatsV2;
    use aiperf_engine::distributed::controller::ControllerLiveMerger;
    use aiperf_engine::kernel::event_writer::Sequencer;

    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = AdmittedController::bind(1, trust).await;
        fixture
            .transport
            .bind_live_benchmark_id("bm-1")
            .expect("bind live identity");
        let mut worker = fixture.admit_worker(0).await;
        let mut valid = sample_live_snapshot(0);
        valid.revision = 7;
        valid.phases[0].progress = Some(PhaseProgressStatsV2 {
            success_records: 4,
            error_records: 1,
            ..Default::default()
        });

        tokio::time::timeout(
            Duration::from_secs(5),
            worker
                .client
                .send(&WorkerGroupMessage::LiveSnapshot(Box::new(valid.clone()))),
        )
        .await
        .expect("initial live receipt deadline")
        .expect("initial live receipt");
        let mut latest = receive_live_snapshot(&mut fixture.transport).await;
        let mut merger = ControllerLiveMerger::new("bm-1", 1);
        assert!(merger.ingest(latest.clone(), 100));
        let assert_merger_totals = |merger: &ControllerLiveMerger, expected_revision: u64| {
            let groups = merger.group_snapshots_for_test().collect::<Vec<_>>();
            assert_eq!(groups.len(), 1);
            let (_, stored, _) = groups[0];
            assert_eq!(stored.revision, expected_revision);
            assert_eq!(stored.phases.len(), 1);
            assert_sample_checkpoint_totals(stored);
        };
        assert_merger_totals(&merger, 7);

        // A new incarnation re-offering its last revision refreshes liveness but
        // remains one latest snapshot, never another cumulative contribution.
        drop(worker);
        let mut worker = fixture.admit_worker(0).await;
        tokio::time::timeout(
            Duration::from_secs(5),
            worker
                .client
                .send(&WorkerGroupMessage::LiveSnapshot(Box::new(valid.clone()))),
        )
        .await
        .expect("reconnect live receipt deadline")
        .expect("reconnect live receipt");
        let reconnected = receive_live_snapshot(&mut fixture.transport).await;
        assert_eq!(reconnected, valid);
        assert!(!merger.ingest(reconnected, 200));
        assert_merger_totals(&merger, 7);
        let sequencer = Sequencer::new();
        let reconnect_publication = merger
            .publish(&sequencer, 250, 75)
            .expect("full coverage after reconnect");
        assert!(
            reconnect_publication
                .coverage
                .stale_worker_groups
                .is_empty()
        );

        let mut malformed = valid.clone();
        malformed.phases.push(malformed.phases[0].clone());
        for revision in [7, 8] {
            malformed.revision = revision;
            tokio::time::timeout(
                Duration::from_secs(5),
                worker
                    .client
                    .send(&WorkerGroupMessage::LiveSnapshot(Box::new(
                        malformed.clone(),
                    ))),
            )
            .await
            .expect("malformed live refusal deadline")
            .expect_err("a repeated phase identity must not be acknowledged");
            assert_no_controller_message(&mut fixture.transport);
        }

        // Neither the same-revision nor advancing malformed frame refreshed the
        // last valid receipt at 200 or replaced the checkpoint-producing state.
        let refused_publication = merger
            .publish(&sequencer, 350, 75)
            .expect("last valid state remains available");
        assert_eq!(refused_publication.coverage.stale_worker_groups, vec![0]);
        assert_merger_totals(&merger, 7);

        // Revision 8 was never occupied by the refused frame: a genuine advance
        // still replaces the latest snapshot and cannot sum either malformed copy.
        valid.revision = 8;
        tokio::time::timeout(
            Duration::from_secs(5),
            worker
                .client
                .send(&WorkerGroupMessage::LiveSnapshot(Box::new(valid.clone()))),
        )
        .await
        .expect("valid advance receipt deadline")
        .expect("valid advance receipt");
        latest = receive_live_snapshot(&mut fixture.transport).await;
        assert!(merger.ingest(latest.clone(), 400));
        assert_merger_totals(&merger, 8);
        let advanced_publication = merger
            .publish(&sequencer, 450, 75)
            .expect("valid advance refreshes liveness");
        assert!(advanced_publication.coverage.stale_worker_groups.is_empty());
        assert_no_controller_message(&mut fixture.transport);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn worker_group_finalize_releases_the_controller_completion_barrier() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(2, trust).await;
        let mut workers = Vec::new();
        for worker_group_id in 0..2 {
            workers.push(fixture.admit_worker(worker_group_id).await);
        }

        // Group 0 finalizes before the waiter attaches. The phaser retains
        // its arrival; duplicate receipts cannot count another member.
        tokio::time::timeout(
            Duration::from_secs(2),
            workers[0]
                .client
                .send_finalized_for_probe(0, tokio::time::Instant::now() + Duration::from_secs(10)),
        )
        .await
        .expect("finalize send deadline")
        .expect("finalize send");

        tokio::time::timeout(
            Duration::from_secs(2),
            workers[0]
                .client
                .send_finalized_for_probe(0, tokio::time::Instant::now() + Duration::from_secs(10)),
        )
        .await
        .expect("duplicate finalize deadline")
        .expect("duplicate finalize receipt");
        let first = fixture
            .transport
            .admission_for_probe()
            .phaser()
            .gate_status(PROCESS_FINALIZED_GATE_ID)
            .unwrap();
        assert_eq!(first.arrived, 1);
        assert!(first.completed.is_none());
        let cleanup_channel = fixture.transport.control_channel();
        let barrier = cleanup_channel
            .wait_for_planned_worker_group_finalization_for_probe(Duration::from_secs(2));
        let (barrier_result, _) = tokio::join!(barrier, async {
            tokio::time::timeout(
                Duration::from_secs(2),
                workers[1].client.send_finalized_for_probe(
                    1,
                    tokio::time::Instant::now() + Duration::from_secs(10),
                ),
            )
            .await
            .expect("finalize send deadline")
            .expect("finalize send");
        });
        barrier_result.expect("finalize barrier");
        let completed = fixture
            .transport
            .admission_for_probe()
            .phaser()
            .gate_status(PROCESS_FINALIZED_GATE_ID)
            .unwrap();
        assert_eq!(completed.arrived, 2);
        assert!(completed.completed.is_some());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn process_finalization_gate_refuses_generic_wire_arrivals() {
    use aiperf_engine::distributed::transport::phaser_velo::PhaserServer;
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(1, trust).await;
        let worker = fixture.admit_worker(0).await;
        let _server = PhaserServer::bind_for_probe(
            fixture.velo.clone(),
            fixture.transport.admission_for_probe().phaser().clone(),
            fixture.transport.admission_for_probe().guard().clone(),
        )
        .unwrap();
        let rejection = tokio::time::timeout(
            Duration::from_secs(3),
            crate::distributed_integration::phaser_wire_arrival::arrive(
                worker.client.velo(),
                &fixture.controller_peer(),
                &worker.guard,
                PROCESS_FINALIZED_GATE_ID,
                aiperf_engine::distributed::transport::connect::probe::RegistrationDeadline::for_registration(),
            ),
        )
        .await
        .expect("wire arrival deadline")
        .expect_err("raw writer evidence cannot be bypassed");
        assert!(
            matches!(rejection.downcast_ref::<GateArrivalRejection>(), Some(GateArrivalRejection::HookedGate { gate }) if *gate == PROCESS_FINALIZED_GATE_ID)
        );
        assert_eq!(
            fixture
                .transport
                .admission_for_probe()
                .phaser()
                .gate_status(PROCESS_FINALIZED_GATE_ID)
                .unwrap()
                .arrived,
            0
        );
        assert!(
            fixture
                .transport
                .control_channel()
                .finalized_groups_for_probe()
                .is_empty()
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn generic_phaser_done_cannot_release_process_finalization() {
    let fixture = AdmittedController::bind(1, TrustMode::Token).await;
    fixture.transport.admission_for_probe().phaser().finalize();
    let channel = fixture.transport.control_channel();
    let error = tokio::time::timeout(
        Duration::from_secs(1),
        channel.wait_for_planned_worker_group_finalization_for_probe(Duration::from_secs(1)),
    )
    .await
    .unwrap()
    .expect_err("Done is not writer completion");
    assert!(
        error
            .to_string()
            .contains("phaser closed before process finalization")
    );
    assert!(
        fixture
            .transport
            .admission_for_probe()
            .phaser()
            .gate_status(PROCESS_FINALIZED_GATE_ID)
            .unwrap()
            .completed
            .is_none()
    );
    assert!(channel.finalized_groups_for_probe().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finalization_lost_receipt_retries_fresh_without_recounting() {
    use aiperf_engine::distributed::phaser::MemberExcusal;
    for trust in [TrustMode::Token, TrustMode::Mac] {
        for terminal in 0..3 {
            let fixture = AdmittedController::bind(1, trust).await;
            let worker = fixture.admit_worker(0).await;
            let phaser = fixture.transport.admission_for_probe().phaser();
            if terminal == 1 {
                phaser.finalize();
            } else if terminal == 2 {
                phaser.advance(PhaseTransition::Started);
                phaser
                    .exclude_member(0, MemberExcusal::CancelTermination)
                    .unwrap();
                phaser.complete_gate(PROCESS_FINALIZED_GATE_ID);
            }
            fixture
                .transport
                .finalization_reply_for_probe()
                .lock()
                .fault = FinalizationReplyFault::DelayOnce;
            worker
                .client
                .send_finalized_for_probe(0, tokio::time::Instant::now() + Duration::from_secs(5))
                .await
                .unwrap();
            let gate = phaser.gate_status(PROCESS_FINALIZED_GATE_ID).unwrap();
            assert_eq!(gate.arrived, u32::from(terminal == 0));
            assert_eq!(gate.completed.is_some(), terminal != 1);
            {
                let test = fixture.transport.finalization_reply_for_probe().lock();
                assert_eq!(test.requests.len(), 2);
                if trust == TrustMode::Mac {
                    assert_ne!(
                        test.requests[0], test.requests[1],
                        "retries must not replay MAC frames"
                    );
                }
            }
            // The delayed original receipt arrives after the newer trial.
            // It must not poison a later submission or re-publish completion.
            tokio::time::sleep(Duration::from_millis(1100)).await;
            worker
                .client
                .send_finalized_for_probe(0, tokio::time::Instant::now() + Duration::from_secs(2))
                .await
                .unwrap();
            let after = phaser.gate_status(PROCESS_FINALIZED_GATE_ID).unwrap();
            assert_eq!(after.arrived, gate.arrived);
            assert_eq!(after.completed, gate.completed);
            assert_eq!(
                fixture
                    .transport
                    .control_channel()
                    .finalized_groups_for_probe(),
                [0].into_iter().collect()
            );
        }
    }
}

/// The worker's exit code decides the run only when its frame arrived while it
/// was still a live participant. A failure finalized before a later exclusion
/// (for example a cancellation that outlives the exited worker) stays judged; a
/// frame from an already-excused member is recorded as writer evidence but is
/// never a verdict, so the outcome cannot depend on arrival timing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finalization_exit_code_is_judged_only_when_it_arrives_before_excusal() {
    use aiperf_engine::distributed::phaser::MemberExcusal;
    for trust in [TrustMode::Token, TrustMode::Mac] {
        for excused_first in [false, true] {
            let fixture = AdmittedController::bind(1, trust).await;
            let worker = fixture.admit_worker(0).await;
            let phaser = fixture.transport.admission_for_probe().phaser();
            phaser.advance(PhaseTransition::Started);
            if excused_first {
                phaser
                    .exclude_member(0, MemberExcusal::CancelTermination)
                    .unwrap();
            }
            worker
                .client
                .send_finalized_with_exit_for_probe(
                    0,
                    1,
                    tokio::time::Instant::now() + Duration::from_secs(5),
                )
                .await
                .unwrap();
            if !excused_first {
                // Excluding the member after its frame landed (the cancel
                // arm's late exclusion) must not erase the verdict.
                phaser
                    .exclude_member(0, MemberExcusal::CancelTermination)
                    .unwrap();
            }
            let channel = fixture.transport.control_channel();
            assert_eq!(
                channel.finalized_groups_for_probe(),
                [0].into_iter().collect(),
                "writer evidence is retained either way ({trust:?}, excused_first={excused_first})"
            );
            let judged = channel.judged_exit_codes_for_probe();
            if excused_first {
                assert!(judged.is_empty(), "{judged:?}");
            } else {
                assert_eq!(judged, [(0, 1)].into_iter().collect(), "{judged:?}");
            }
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finalization_refusal_and_invalid_receipt_are_not_retried() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        for fault in [
            FinalizationReplyFault::Reject,
            FinalizationReplyFault::Nonempty,
            FinalizationReplyFault::Unauthenticated,
        ] {
            let fixture = AdmittedController::bind(1, trust).await;
            let worker = fixture.admit_worker(0).await;
            fixture
                .transport
                .finalization_reply_for_probe()
                .lock()
                .fault = fault;
            assert!(
                worker
                    .client
                    .send_finalized_for_probe(
                        0,
                        tokio::time::Instant::now() + Duration::from_secs(3)
                    )
                    .await
                    .is_err()
            );
            assert_eq!(
                fixture
                    .transport
                    .finalization_reply_for_probe()
                    .lock()
                    .requests
                    .len(),
                1
            );
            let arrived = fixture
                .transport
                .admission_for_probe()
                .phaser()
                .gate_status(PROCESS_FINALIZED_GATE_ID)
                .unwrap()
                .arrived;
            assert_eq!(
                arrived,
                u32::from(!matches!(fault, FinalizationReplyFault::Reject))
            );
            assert_eq!(
                fixture
                    .transport
                    .control_channel()
                    .finalized_groups_for_probe()
                    .len(),
                arrived as usize
            );
        }
    }
}

#[tokio::test]
async fn finalization_silence_exhausts_one_absolute_deadline() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(2, trust).await;
        let worker = fixture.admit_worker(0).await;
        fixture
            .transport
            .finalization_reply_for_probe()
            .lock()
            .fault = FinalizationReplyFault::DelayAll;
        // Admission stays live. Freeze only the retry journey, explicitly
        // witnessing each real-socket request before advancing its timers.
        tokio::time::pause();
        let start = tokio::time::Instant::now();
        let deadline = start + Duration::from_millis(1300);
        let send = worker.client.send_finalized_for_probe(0, deadline);
        tokio::pin!(send);
        let live_deadline = std::time::Instant::now() + Duration::from_secs(3);
        for expected in 1..=2 {
            if expected == 2 {
                // The first authenticated request proves its one-second
                // attempt timer is armed. Process its tick before polling the
                // sender to arm the 25ms retry backoff, then process that tick.
                tokio::time::sleep_until(start + Duration::from_secs(1)).await;
                assert!(futures::poll!(&mut send).is_pending());
                let backoff_tick = tokio::time::Instant::now() + Duration::from_millis(26);
                tokio::time::sleep_until(backoff_tick).await;
            }
            let handshake_at = tokio::time::Instant::now();
            tokio::select! {
                result = &mut send => panic!("receipt completed before its deadline: {result:?}"),
                () = async {
                    while fixture.transport.finalization_reply_for_probe().lock().requests.len() < expected {
                        assert!(std::time::Instant::now() < live_deadline,
                            "real socket request {expected} not observed within the live watchdog");
                        // Keep virtual time stationary while the socket's OS
                        // reactor runs; yield count is not an I/O completion.
                        tokio::task::yield_now().await;
                    }
                } => {},
            }
            assert_eq!(
                tokio::time::Instant::now(),
                handshake_at,
                "socket scheduling must not spend the virtual retry budget"
            );
        }
        assert!(futures::poll!(&mut send).is_pending());
        tokio::time::sleep_until(deadline).await;
        assert!(send.await.is_err());
        assert!(start.elapsed() <= Duration::from_millis(1301));
        tokio::time::resume();
        assert_eq!(
            fixture
                .transport
                .finalization_reply_for_probe()
                .lock()
                .requests
                .len(),
            2
        );
        let gate = fixture
            .transport
            .admission_for_probe()
            .phaser()
            .gate_status(PROCESS_FINALIZED_GATE_ID)
            .unwrap();
        assert_eq!(gate.arrived, 1);
        assert!(
            gate.completed.is_none(),
            "missing member cannot be invented on timeout"
        );
        assert_eq!(
            fixture
                .transport
                .control_channel()
                .finalized_groups_for_probe(),
            [0].into_iter().collect()
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn finalization_caller_cancellation_preserves_committed_retry() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(1, trust).await;
        let worker = fixture.admit_worker(0).await;
        fixture
            .transport
            .finalization_reply_for_probe()
            .lock()
            .fault = FinalizationReplyFault::DelayOnce;
        {
            let send = worker
                .client
                .send_finalized_for_probe(0, tokio::time::Instant::now() + Duration::from_secs(5));
            tokio::pin!(send);
            tokio::select! {
                result = &mut send => panic!("receipt must remain held: {result:?}"),
                result = tokio::time::timeout(Duration::from_secs(1), async {
                    while fixture.transport.control_channel().finalized_groups_for_probe().is_empty() {
                        tokio::task::yield_now().await;
                    }
                }) => result.unwrap(),
            }
        }
        let committed = fixture
            .transport
            .admission_for_probe()
            .phaser()
            .gate_status(PROCESS_FINALIZED_GATE_ID)
            .unwrap()
            .completed;
        worker
            .client
            .send_finalized_for_probe(0, tokio::time::Instant::now() + Duration::from_secs(2))
            .await
            .unwrap();
        let after = fixture
            .transport
            .admission_for_probe()
            .phaser()
            .gate_status(PROCESS_FINALIZED_GATE_ID)
            .unwrap();
        assert_eq!(after.arrived, 1);
        assert_eq!(after.completed, committed);
        let test = fixture.transport.finalization_reply_for_probe().lock();
        assert_eq!(test.requests.len(), 2);
        if trust == TrustMode::Mac {
            assert_ne!(test.requests[0], test.requests[1]);
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn aborted_late_finalization_records_evidence_without_reopening_gate() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(1, trust).await;
        let worker = fixture.admit_worker(0).await;
        fixture.transport.admission_for_probe().phaser().finalize();
        tokio::time::timeout(
            Duration::from_secs(2),
            worker
                .client
                .send_finalized_for_probe(0, tokio::time::Instant::now() + Duration::from_secs(10)),
        )
        .await
        .unwrap()
        .expect("post-abort raw evidence acknowledged");
        let channel = fixture.transport.control_channel();
        assert_eq!(
            channel.finalized_groups_for_probe(),
            [0].into_iter().collect()
        );
        let gate = fixture
            .transport
            .admission_for_probe()
            .phaser()
            .gate_status(PROCESS_FINALIZED_GATE_ID)
            .unwrap();
        assert_eq!(gate.arrived, 0);
        assert!(gate.completed.is_none());
        assert!(
            channel
                .wait_for_planned_worker_group_finalization_for_probe(Duration::from_secs(1))
                .await
                .is_err()
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn excused_late_finalization_remains_raw_writer_evidence() {
    use aiperf_engine::distributed::phaser::MemberExcusal;
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(2, trust).await;
        let first = fixture.admit_worker(0).await;
        let late = fixture.admit_worker(1).await;
        fixture
            .transport
            .admission_for_probe()
            .phaser()
            .advance(PhaseTransition::Started);
        tokio::time::timeout(
            Duration::from_secs(2),
            first
                .client
                .send_finalized_for_probe(0, tokio::time::Instant::now() + Duration::from_secs(10)),
        )
        .await
        .unwrap()
        .unwrap();
        fixture
            .transport
            .admission_for_probe()
            .phaser()
            .exclude_member(1, MemberExcusal::CancelTermination)
            .unwrap();
        assert!(
            fixture
                .transport
                .admission_for_probe()
                .phaser()
                .complete_gate(PROCESS_FINALIZED_GATE_ID)
                .is_some()
        );
        let channel = fixture.transport.control_channel();
        channel
            .wait_for_planned_worker_group_finalization_for_probe(Duration::from_secs(1))
            .await
            .unwrap();
        assert_eq!(
            channel.finalized_groups_for_probe(),
            [0].into_iter().collect()
        );
        tokio::time::timeout(
            Duration::from_secs(2),
            late.client
                .send_finalized_for_probe(1, tokio::time::Instant::now() + Duration::from_secs(10)),
        )
        .await
        .unwrap()
        .expect("late excused evidence acknowledged");
        assert_eq!(
            channel.finalized_groups_for_probe(),
            [0, 1].into_iter().collect()
        );
        assert_eq!(
            fixture
                .transport
                .admission_for_probe()
                .phaser()
                .gate_status(PROCESS_FINALIZED_GATE_ID)
                .unwrap()
                .arrived,
            1
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn worker_group_finalize_barrier_times_out_and_names_missing_groups() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(2, trust).await;
        let worker = fixture.admit_worker(0).await;
        let _joined = fixture.admit_worker(1).await;

        worker
            .client
            .send_finalized_for_probe(0, tokio::time::Instant::now() + Duration::from_secs(10))
            .await
            .expect("finalize send");
        let error = fixture
            .transport
            .control_channel()
            .wait_for_planned_worker_group_finalization_for_probe(Duration::from_millis(200))
            .await
            .expect_err("finalize barrier must time out with a group missing");
        let message = error.to_string();
        assert!(
            message.contains("missing: [1]"),
            "timeout must name the missing group, got: {message}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn worker_group_finalize_cannot_claim_another_registered_group() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(2, trust).await;
        let worker = fixture.admit_worker(0).await;
        let _other = fixture.admit_worker(1).await;
        let wire = seal_worker_frame(
            &worker.guard,
            MacPurpose::WorkerGroupFinalized,
            rmp(&WorkerGroupFinalized {
                worker_group_id: 1,
                exit_code: 0,
                interrupted_by_sigterm: false,
            }),
        )
        .await;
        let rejection = send_unary(
            worker.client.velo(),
            &fixture.controller_peer(),
            HANDLER_WORKER_GROUP_FINALIZED,
            wire,
        )
        .await
        .expect_err("a registered group cannot finalize another group");
        assert!(rejection.to_string().contains("AdmissionRejected"));
        assert!(
            fixture
                .transport
                .control_channel()
                .finalized_groups_for_probe()
                .is_empty()
        );
        assert_eq!(
            fixture
                .transport
                .admission_for_probe()
                .phaser()
                .gate_status(PROCESS_FINALIZED_GATE_ID)
                .unwrap()
                .arrived,
            0
        );
        assert!(
            fixture
                .transport
                .control_channel()
                .wait_for_planned_worker_group_finalization_for_probe(Duration::from_millis(50))
                .await
                .is_err(),
            "a foreign-group finalize released another group's barrier"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unjoined_worker_group_finalize_is_rejected() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(1, trust).await;
        // The client exists before the join (a legal state: the guard is
        // uncommitted), so every send fails closed before the wire.
        let (client, _guard, _connected, _velo) = fixture.prejoin_worker(0).await;
        assert!(
            client
                .send_finalized_for_probe(0, tokio::time::Instant::now() + Duration::from_secs(10))
                .await
                .is_err(),
            "a finalize from an unadmitted group must be rejected"
        );
        assert!(
            fixture
                .transport
                .control_channel()
                .finalized_groups_for_probe()
                .is_empty()
        );
        assert_eq!(
            fixture
                .transport
                .admission_for_probe()
                .phaser()
                .gate_status(PROCESS_FINALIZED_GATE_ID)
                .unwrap()
                .arrived,
            0
        );
        assert!(
            fixture
                .transport
                .control_channel()
                .wait_for_planned_worker_group_finalization_for_probe(Duration::from_millis(50))
                .await
                .is_err(),
            "a rejected finalize must not release the barrier"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn partition_with_an_invalid_network_rtt_is_rejected() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = AdmittedController::bind(1, trust).await;
        let worker = fixture.admit_worker(0).await;
        let partition = sample_partition(0).with_network_rtt_ns(Some(f64::NAN));
        let ship = WorkerGroupPartitionShip {
            worker_group_id: 0,
            partition,
        };
        let wire = seal_worker_frame(&worker.guard, MacPurpose::Partition, rmp(&ship)).await;
        let rejection = send_unary(
            worker.client.velo(),
            &fixture.controller_peer(),
            HANDLER_PARTITION,
            wire,
        )
        .await
        .expect_err("a partition with an invalid network RTT must be rejected");
        assert!(rejection.to_string().contains("AdmissionRejected"));
        assert_no_controller_message(&mut fixture.transport);
    }
}

// A metrics-only worker group ships a folded `StorePartition` through
// `WorkerGroupMessage::StorePartition` → rmp raw payload →
// `HANDLER_STORE_PARTITION` → ack, preserving its record count for append-merge.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn worker_group_ships_folded_store_partition() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = AdmittedController::bind(1, trust).await;
        let mut worker = fixture.admit_worker(0).await;

        // A folded store: a handful of completed records processed into an accumulator.
        let mut accumulator = MetricsAccumulator::new();
        for idx in 0..5u64 {
            let mut record =
                RecordIngest::minimal(1_000 + idx as i64 * 10, 5_000, Phase::Profiling);
            record.request_index = None;
            accumulator.process_record(&record);
        }
        let partition = ColumnStorePartition::from_accumulator(0, &accumulator)
            .with_graph_allocation(Some(
                aiperf_workloads::graph::placement::PreparedGraphAllocation::new(2).unwrap(),
            ));

        worker
            .client
            .send(&WorkerGroupMessage::StorePartition(Box::new(partition)))
            .await
            .expect("ship folded store");

        match fixture
            .transport
            .recv()
            .await
            .expect("recv")
            .expect("some")
            .payload()
            .clone()
        {
            WorkerGroupMessage::StorePartition(partition) => {
                assert_eq!(partition.worker_group_id(), 0);
                assert_eq!(partition.record_count(), 5);
                assert_eq!(partition.graph_allocation().unwrap().width(), 2);
            }
            other => panic!("expected store partition, got {other:?}"),
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn stopped_execution_receipts_are_negative_while_checkpoint_ingress_remains_live() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = AdmittedController::bind(1, trust).await;
        let mut worker = fixture.admit_worker(0).await;
        fixture
            .transport
            .configure_phase_signals_for_probe(["profiling".into()])
            .unwrap();
        let phase = WorkerGroupMessage::PhaseSignal {
            worker_group_id: 0,
            phase: "profiling".into(),
            signal: WorkerGroupPhaseSignal::Complete,
        };
        let received = tokio::time::timeout(Duration::from_secs(5), async {
            let send = worker.client.send(&phase);
            tokio::pin!(send);
            let received = tokio::select! {
                result = &mut send => panic!("phase receipt finished before stopping: {result:?}"),
                message = fixture.transport.recv() => message.unwrap().unwrap(),
            };
            assert!(matches!(
                received.payload(),
                WorkerGroupMessage::PhaseSignal { .. }
            ));
            fixture.transport.stop_execution_waiters_for_probe();
            fixture.transport.stop_execution_waiters_for_probe();
            assert!(send.await.is_err(), "a stopped phase cannot commit");
            received
        })
        .await
        .expect("stopped phase receipt deadline");
        assert!(
            worker.client.send(&phase).await.is_err(),
            "retry must remain stopped"
        );
        assert!(
            fixture
                .transport
                .finish_phase_signal_for_probe(&received, true)
                .is_err()
        );
        let chunk = WorkerGroupMessage::RequestCheckpointChunk(Box::new(
            aiperf_engine::distributed::transport::RequestCheckpointChunk {
                worker_group_id: 0,
                sequence: 0,
                bytes: b"{\"row\":1}\n".to_vec(),
            },
        ));
        worker
            .client
            .send(&chunk)
            .await
            .expect("checkpoint ingress remains authenticated and live");
        assert!(matches!(
            fixture
                .transport
                .recv()
                .await
                .unwrap()
                .as_ref()
                .map(|frame| frame.payload()),
            Some(WorkerGroupMessage::RequestCheckpointChunk(_))
        ));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn controller_receives_worker_group_phase_complete_notification() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = AdmittedController::bind(1, trust).await;
        let mut worker = fixture.admit_worker(0).await;

        fixture
            .transport
            .configure_phase_signals_for_probe(["profiling".into()])
            .unwrap();
        fixture
            .transport
            .phase_reply_loss_for_probe()
            .store(true, std::sync::atomic::Ordering::Release);
        let message = WorkerGroupMessage::PhaseSignal {
            worker_group_id: 0,
            phase: "profiling".to_owned(),
            signal: WorkerGroupPhaseSignal::Complete,
        };
        tokio::time::timeout(Duration::from_secs(5), async {
            let send = worker.client.send(&message);
            tokio::pin!(send);
            let received = tokio::select! {
                result = &mut send => panic!("phase send completed before accounting: {result:?}"),
                message = fixture.transport.recv() => message.unwrap().unwrap(),
            };
            assert!(matches!(
                received.payload(),
                WorkerGroupMessage::PhaseSignal {
                    worker_group_id: 0,
                    signal: WorkerGroupPhaseSignal::Complete,
                    ..
                }
            ));
            // Several authenticated Pending replies must not finish the send,
            // even across the one-second per-trial timeout interval.
            assert!(
                tokio::time::timeout(Duration::from_millis(1200), &mut send)
                    .await
                    .is_err()
            );
            fixture
                .transport
                .finish_phase_signal_for_probe(&received, true)
                .unwrap();
            send.await.expect("committed phase receipt");
        })
        .await
        .expect("phase accounting deadline");
        assert!(
            !fixture
                .transport
                .phase_reply_loss_for_probe()
                .load(std::sync::atomic::Ordering::Acquire),
            "committed reply loss was exercised"
        );
        tokio::time::timeout(Duration::from_secs(3), worker.client.send(&message))
            .await
            .expect("committed retry deadline")
            .expect("exact committed retry");
        assert!(
            tokio::time::timeout(Duration::from_millis(100), fixture.transport.recv())
                .await
                .is_err()
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failed_preflight_reports_without_touching_the_start_gate() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(1, trust).await;
        let mut worker = fixture.admit_worker(0).await;
        worker
            .client
            .send(&WorkerGroupMessage::Preflight {
                worker_group_id: 0,
                result: Err("replay sandbox image unavailable".to_owned()),
            })
            .await
            .expect("ship failed preflight");
        let error = tokio::time::timeout(
            Duration::from_secs(3),
            fixture.transport.await_all_preflight(),
        )
        .await
        .expect("preflight barrier resolves")
        .expect_err("a failed preflight reaches the controller barrier");
        assert!(
            error
                .to_string()
                .contains("replay sandbox image unavailable"),
            "the barrier reports the preflight failure: {error}"
        );
        assert!(
            fixture
                .transport
                .admission_for_probe()
                .phaser()
                .gate_status(START_GATE_ID)
                .is_some_and(|status| !status.ready),
            "a failed preflight must not advance the START gate"
        );
        assert_eq!(
            fixture
                .transport
                .admission_for_probe()
                .phaser()
                .complete_gate(START_GATE_ID),
            None
        );
        assert!(
            !fixture
                .transport
                .admission_for_probe()
                .phaser()
                .is_started()
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn committed_preflight_recovers_a_lost_reply_and_refuses_changed_reports() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(1, trust).await;
        let mut worker = fixture.admit_worker(0).await;
        fixture
            .transport
            .preflight_reply_loss_for_probe()
            .store(true, std::sync::atomic::Ordering::Release);
        let report = WorkerGroupMessage::Preflight {
            worker_group_id: 0,
            result: Ok(()),
        };
        tokio::time::timeout(Duration::from_secs(15), worker.client.send(&report))
            .await
            .expect("lost reply recovers")
            .expect("committed report acknowledged");
        let first = fixture
            .transport
            .admission_for_probe()
            .phaser()
            .gate_status(START_GATE_ID)
            .unwrap();
        tokio::time::timeout(Duration::from_secs(3), worker.client.send(&report))
            .await
            .expect("exact retry deadline")
            .expect("exact retry acknowledged");
        let second = fixture
            .transport
            .admission_for_probe()
            .phaser()
            .gate_status(START_GATE_ID)
            .unwrap();
        assert_eq!(format!("{first:?}"), format!("{second:?}"));
        assert!(second.ready);
        assert!(
            tokio::time::timeout(
                Duration::from_secs(3),
                worker.client.send(&WorkerGroupMessage::Preflight {
                    worker_group_id: 0,
                    result: Err("conflicting report".into()),
                }),
            )
            .await
            .expect("conflicting report deadline")
            .is_err()
        );
        tokio::time::timeout(
            Duration::from_secs(3),
            fixture.transport.await_all_preflight(),
        )
        .await
        .expect("preflight accounting deadline")
        .expect("original success retained");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cancelled_preflight_can_retry_after_controller_commit() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(1, trust).await;
        let mut worker = fixture.admit_worker(0).await;
        fixture
            .transport
            .preflight_reply_loss_for_probe()
            .store(true, std::sync::atomic::Ordering::Release);
        let report = WorkerGroupMessage::Preflight {
            worker_group_id: 0,
            result: Ok(()),
        };
        // Drop the real send while its committed reply is still withheld.
        // A retry must release purpose custody and reanswer the same report.
        tokio::time::timeout(Duration::from_secs(3), async {
            tokio::select! {
                result = worker.client.send(&report) => {
                    panic!("withheld receipt returned before cancellation: {result:?}");
                }
                _ = async {
                    while fixture.transport.preflight_reply_loss_for_probe().load(
                        std::sync::atomic::Ordering::Acquire,
                    ) {
                        tokio::task::yield_now().await;
                    }
                } => {}
            }
        })
        .await
        .expect("controller commit deadline");
        let first = fixture
            .transport
            .admission_for_probe()
            .phaser()
            .gate_status(START_GATE_ID)
            .unwrap();
        assert!(first.ready);
        tokio::time::timeout(Duration::from_secs(3), worker.client.send(&report))
            .await
            .expect("retry after cancellation deadline")
            .expect("committed report acknowledged after cancellation");
        let second = fixture
            .transport
            .admission_for_probe()
            .phaser()
            .gate_status(START_GATE_ID)
            .unwrap();
        assert_eq!(format!("{first:?}"), format!("{second:?}"));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn failed_preflight_cannot_be_replaced_with_success() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(1, trust).await;
        let mut worker = fixture.admit_worker(0).await;
        let failure = WorkerGroupMessage::Preflight {
            worker_group_id: 0,
            result: Err("fixture preflight failure".into()),
        };
        for _ in 0..2 {
            tokio::time::timeout(Duration::from_secs(3), worker.client.send(&failure))
                .await
                .expect("failed report receipt deadline")
                .expect("failed report is committed, not successful readiness");
        }
        assert!(
            tokio::time::timeout(
                Duration::from_secs(3),
                worker.client.send(&WorkerGroupMessage::Preflight {
                    worker_group_id: 0,
                    result: Ok(()),
                }),
            )
            .await
            .expect("replacement receipt deadline")
            .is_err()
        );
        assert!(
            tokio::time::timeout(
                Duration::from_secs(3),
                fixture.transport.await_all_preflight(),
            )
            .await
            .expect("failed accounting deadline")
            .is_err()
        );
        assert!(
            !fixture
                .transport
                .admission_for_probe()
                .phaser()
                .gate_status(START_GATE_ID)
                .unwrap()
                .ready
        );
        assert_eq!(
            fixture
                .transport
                .admission_for_probe()
                .phaser()
                .complete_gate(START_GATE_ID),
            None
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn successful_preflight_arrives_at_the_start_gate() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(1, trust).await;
        let mut worker = fixture.admit_worker(0).await;
        tokio::time::timeout(
            Duration::from_secs(3),
            fixture.transport.await_all_registered(),
        )
        .await
        .expect("all planned groups registered");
        worker
            .client
            .send(&WorkerGroupMessage::Preflight {
                worker_group_id: 0,
                result: Ok(()),
            })
            .await
            .expect("ship preflight");
        tokio::time::timeout(
            Duration::from_secs(3),
            fixture.transport.await_all_preflight(),
        )
        .await
        .expect("preflight barrier deadline")
        .expect("preflight barrier");
        assert!(
            fixture
                .transport
                .admission_for_probe()
                .phaser()
                .gate_status(START_GATE_ID)
                .is_some_and(|status| status.ready),
            "a successful preflight must cover the deferred START gate"
        );
        // The controller alone publishes START, after its readiness work.
        let generation = fixture
            .transport
            .admission_for_probe()
            .phaser()
            .complete_gate(START_GATE_ID)
            .expect("ready gate completes");
        assert!(
            fixture
                .transport
                .admission_for_probe()
                .phaser()
                .is_started()
        );
        assert_eq!(
            fixture
                .transport
                .admission_for_probe()
                .phaser()
                .complete_gate(START_GATE_ID),
            Some(generation),
            "gate completion is idempotent"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn report_commit_reaches_the_admitted_worker_and_drain_acks_after_release() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = AdmittedController::bind(1, trust).await;
        let mut worker = fixture.admit_worker(0).await;
        let released = worker
            .client
            .register_report_committed_handler_for_probe()
            .expect("register report commit handler");
        worker
            .client
            .send(&WorkerGroupMessage::Partition(Box::new(sample_partition(
                0,
            ))))
            .await
            .expect("ship terminal partition");
        assert!(matches!(
            fixture
                .transport
                .recv()
                .await
                .expect("recv")
                .as_ref()
                .map(|frame| frame.payload()),
            Some(WorkerGroupMessage::Partition(_))
        ));

        // A drain acknowledgement before the report release is refused by
        // the drain barrier; the worker's send surfaces that refusal.
        assert!(
            worker
                .client
                .send_otel_drain_complete_for_probe(0)
                .await
                .is_err(),
            "drain acknowledgement must follow the report release"
        );

        // Acknowledge immediately upon receipt, not after the controller's send
        // returns: the real worker's empty drain can finish in that window.
        tokio::time::timeout(Duration::from_secs(2), async {
            let (release, ()) = tokio::join!(
                fixture.transport.release_report_committed_for_probe(0),
                async {
                    released.await.expect("report commit delivery");
                    assert!(fixture.transport.otel_report_released_for_probe(0));
                    worker
                        .client
                        .send_otel_drain_complete_for_probe(0)
                        .await
                        .expect("ship OTLP drain completion");
                },
            );
            release.expect("release report commit");
        })
        .await
        .expect("report commit and immediate acknowledgement deadline");
        tokio::time::timeout(
            Duration::from_secs(2),
            fixture.transport.await_otel_drains_for_probe(),
        )
        .await
        .expect("OTLP drain completion deadline")
        .expect("OTLP drain completion");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tokenizer_ready_reaches_the_admitted_worker() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(1, trust).await;
        // The receiver installs before the join: the client constructor
        // accepts the uncommitted guard, and the handler rejects frames
        // until admission commits it.
        let (client, guard, connected, velo) = fixture.prejoin_worker(0).await;
        let ready = client
            .register_tokenizer_ready_handler_for_probe()
            .expect("register tokenizer-ready handler pre-join");
        let material = fixture
            .material
            .for_worker(fixture.slots.clone())
            .expect("worker bootstrap material");
        join_worker(
            &velo,
            &connected,
            &material,
            &guard,
            None,
            RegistrationDeadline::after(Duration::from_secs(10)),
        )
        .await
        .expect("join worker");

        let bundles = std::collections::BTreeMap::from([(
            "authored".to_owned(),
            "hub/resolved-repository".to_owned(),
        )]);
        assert!(
            fixture
                .transport
                .release_tokenizer_ready_for_probe(1, &bundles, &Default::default())
                .await
                .is_err(),
            "an unplanned member cannot receive the broadcast"
        );
        fixture
            .transport
            .release_tokenizer_ready_for_probe(0, &bundles, &Default::default())
            .await
            .expect("release tokenizer ready");
        let ready = tokio::time::timeout(Duration::from_secs(2), ready)
            .await
            .expect("tokenizer-ready deadline")
            .expect("tokenizer-ready channel")
            .expect("tokenizer-ready frame");
        assert_eq!(ready.worker_group_id, 0);
        assert_eq!(ready.bundles, bundles);
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tokenizer_decisions_replay_after_replacement_preflight() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(1, trust).await;
        let mut predecessor = fixture.admit_worker(0).await;
        let first_ready = predecessor
            .client
            .register_tokenizer_ready_handler_for_probe()
            .expect("predecessor tokenizer receiver");
        let preflight = WorkerGroupMessage::Preflight {
            worker_group_id: 0,
            result: Ok(()),
        };
        predecessor
            .client
            .send(&preflight)
            .await
            .expect("initial preflight");
        let bundles = std::collections::BTreeMap::from([
            ("online".to_owned(), "hub/resolved".to_owned()),
            ("offline".to_owned(), "hub/cached".to_owned()),
        ]);
        let decisions = std::collections::BTreeMap::from([
            ("online".to_owned(), Some("hub/resolved".to_owned())),
            ("offline".to_owned(), None),
        ]);
        fixture
            .transport
            .release_tokenizer_ready_for_probe(0, &bundles, &decisions)
            .await
            .expect("initial tokenizer publication");
        tokio::time::timeout(Duration::from_secs(3), first_ready)
            .await
            .expect("initial publication deadline")
            .expect("initial receiver")
            .expect("initial frame");
        fixture
            .transport
            .admission_for_probe()
            .phaser()
            .complete_gate(START_GATE_ID)
            .expect("release initial START");

        // Join a fresh process to the same logical slot after publication and
        // START. No second release call is allowed to supply its identity.
        let mut successor = fixture.admit_worker(0).await;
        let ready = successor
            .client
            .register_tokenizer_ready_handler_for_probe()
            .expect("successor tokenizer receiver");
        let mut ready = std::pin::pin!(ready);
        assert!(
            successor
                .client
                .send(&WorkerGroupMessage::Preflight {
                    worker_group_id: 0,
                    result: Err("conflicting report".to_owned()),
                })
                .await
                .is_err(),
            "a replacement cannot replace committed preflight facts"
        );
        assert!(
            std::future::poll_fn(|cx| std::task::Poll::Ready(ready.as_mut().poll(cx)))
                .await
                .is_pending(),
            "a conflicting report must not release tokenizer decisions"
        );
        successor
            .client
            .send(&preflight)
            .await
            .expect("replacement preflight");
        let replay = tokio::time::timeout(Duration::from_secs(3), ready)
            .await
            .expect("replay deadline")
            .expect("replay receiver")
            .expect("authenticated replay");
        assert_eq!(replay.worker_group_id, 0);
        assert_eq!(replay.bundles, bundles);
        assert_eq!(replay.name_or_path, decisions);

        // The replay remains immutable even if a later publisher attempts to
        // replace an explicit offline decision with an online guess.
        let mut changed = decisions.clone();
        changed.insert("offline".to_owned(), Some("hub/cached".to_owned()));
        assert!(
            fixture
                .transport
                .release_tokenizer_ready_for_probe(0, &bundles, &changed)
                .await
                .is_err()
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn credit_lane_round_trips_between_admitted_peers() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = AdmittedController::bind(1, trust).await;
        let worker = fixture.admit_worker(0).await;
        let mut worker_lane = worker
            .client
            .bind_credit_lane_for_probe()
            .expect("bind credit lane");
        let (mut sink, mut source) = fixture
            .transport
            .take_credit_lane_for_probe()
            .expect("the controller's credit lane");
        assert!(
            fixture.transport.take_credit_lane_for_probe().is_none(),
            "the controller credit lane is taken exactly once"
        );

        let frame = WorkerGroupCreditFrame::new(
            0,
            0,
            WorkerGroupCreditEvent::Connected {
                worker: worker_group_worker_id(0),
                worker_slots: 2,
                at: aiperf_workloads::routing::ids::Tick(0),
            },
        );
        worker_lane
            .send(&frame.event.clone())
            .await
            .expect("ship credit event");
        assert_eq!(
            tokio::time::timeout(Duration::from_secs(2), source.recv())
                .await
                .expect("credit event deadline")
                .expect("credit event lane")
                .expect("a credit event frame"),
            frame
        );

        sink.send(&RoutedCreditCommand::new(
            0,
            ControllerCreditCommand::BeginGraphPhase { phase: 0 },
        ))
        .await
        .expect("ship credit command");
        let command = tokio::time::timeout(Duration::from_secs(2), worker_lane.recv())
            .await
            .expect("credit command deadline")
            .expect("credit command lane")
            .expect("a credit command frame");
        assert_eq!(command.worker_group_id, 0);
        assert!(
            matches!(
                command.command,
                ControllerCreditCommand::BeginGraphPhase { phase: 0 }
            ),
            "unexpected credit command: {command:?}"
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "serial real-clock tier; use make test-runtime-timing-serial"]
async fn authenticated_control_push_cancels_and_returns_strict_ack() {
    use aiperf_engine::distributed::controller::WorkerGroupControlChannel;

    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(1, trust).await;
        let worker = fixture.admit_worker(0).await;
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        let revisions = Arc::new(WorkerGroupControlDrain::default());
        revisions.begin_execution();
        let drain = revisions.clone();
        let cancelled = cancellation.clone();
        let (release_drain, await_drain) = oneshot::channel();
        tokio::spawn(async move {
            cancelled.cancelled().await;
            await_drain.await.expect("release in-flight phase drain");
            drain.observe(
                &[
                    aiperf_engine::distributed::worker_group::live::WorkerGroupPhaseStateV2 {
                        phase_index: 0,
                        phase_name: "profiling".into(),
                        phase_kind: aiperf_core::protocol::runner_v2::PhaseKindV2::Profiling,
                        revision: 7,
                        state: aiperf_core::protocol::runner_v2::PhaseLifecycleStateV2::Complete,
                        observed_at_ns: 0,
                        completion_reason: Some(
                            aiperf_core::protocol::runner_v2::PhaseCompletionReasonV2::Cancelled,
                        ),
                        progress: None,
                    },
                ],
                true,
            );
        });
        worker
            .client
            .register_control_push_handler_for_probe(
                "bm-1".into(),
                0,
                cancellation.clone(),
                revisions,
            )
            .expect("install control handler");
        let channel = fixture.transport.control_channel();
        let control = WorkerGroupControlV2 {
            protocol_version: 2,
            benchmark_id: "bm-1".into(),
            command_id: "cmd-1".into(),
            command: aiperf_core::protocol::runner_v2::ControlCommandV2::Cancel,
        };
        let sending_channel = channel.clone();
        let sending_control = control.clone();
        let mut ack_task = tokio::spawn(async move {
            sending_channel
                .send_and_await_ack(
                    0,
                    &sending_control,
                    Duration::from_millis(500),
                    Duration::from_secs(1),
                )
                .await
        });
        assert!(
            tokio::time::timeout(Duration::from_millis(50), &mut ack_task)
                .await
                .is_err(),
            "cancel must wait while the worker control receiver is starting"
        );
        tokio::time::sleep(Duration::from_millis(200)).await;
        worker
            .client
            .advertise_control_receiver_for_probe("bm-1", 0)
            .await
            .expect("advertise route");
        tokio::time::timeout(Duration::from_secs(5), cancellation.cancelled())
            .await
            .expect("control push must latch cancellation");
        assert!(!ack_task.is_finished(), "ack cannot precede phase drain");
        tokio::time::sleep(Duration::from_millis(850)).await;
        release_drain.send(()).expect("release phase drain");
        let ack = tokio::time::timeout(Duration::from_secs(5), ack_task)
            .await
            .expect("control deadline")
            .expect("control task")
            .expect("late route must retain the full ack budget");
        assert_eq!(
            ack.outcome,
            aiperf_core::protocol::runner_v2::ControlOutcomeV2::Accepted
        );
        assert_eq!(ack.final_phase_revisions["profiling"], 7);
        assert!(cancellation.is_cancelled());
        let repeated = channel
            .send_and_await_ack(0, &control, Duration::from_secs(5), Duration::from_secs(5))
            .await
            .expect("repeated ack");
        assert_eq!(
            repeated.outcome,
            aiperf_core::protocol::runner_v2::ControlOutcomeV2::AlreadyApplied
        );
        assert_eq!(repeated.final_phase_revisions["profiling"], 7);
        let wrong_benchmark = WorkerGroupControlV2 {
            benchmark_id: "wrong".into(),
            ..control.clone()
        };
        assert!(
            channel
                .send_and_await_ack(
                    0,
                    &wrong_benchmark,
                    Duration::from_secs(5),
                    Duration::from_secs(5),
                )
                .await
                .is_err()
        );
        assert!(
            channel
                .send_and_await_ack(1, &control, Duration::from_secs(5), Duration::from_secs(5))
                .await
                .is_err()
        );

        // In MAC mode the identical sealed frame cannot be replayed: the
        // first delivery consumes its per-purpose sequence, so the resend
        // fails authentication. Token mode deliberately authenticates the
        // channel, not the frame, and relies on command dedupe above.
        if trust == TrustMode::Mac {
            let body = Bytes::from(control.encode().expect("encode control"));
            let wire = fixture
                .transport
                .admission_for_probe()
                .guard()
                .submit_controller(
                    MemberId::WorkerGroup(0),
                    MacPurpose::ControlPush,
                    body,
                    |_, wire| async move { wire },
                )
                .await
                .expect("seal control push");
            let worker_peer = worker.client.local_peer();
            send_unary(
                &fixture.velo,
                &worker_peer,
                HANDLER_CONTROL_PUSH,
                wire.clone(),
            )
            .await
            .expect("first sealed frame accepted");
            let replay = send_unary(&fixture.velo, &worker_peer, HANDLER_CONTROL_PUSH, wire)
                .await
                .expect_err("the same sealed frame must be rejected as replay");
            assert!(replay.to_string().contains("AdmissionRejected"));
        }
    }
}

/// Route-ready expiry does not involve a socket once the admitted route is
/// absent. Virtualize Tokio's non-injectable transport timer independently of
/// the real push/drain exchange above.
#[tokio::test]
async fn absent_control_route_exhausts_only_the_route_ready_window() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(1, trust).await;
        let _worker = fixture.admit_worker(0).await;
        let channel = fixture.transport.control_channel();
        let route_deadline = Duration::from_millis(100);
        let ack_deadline = Duration::from_millis(300);
        tokio::time::pause();
        let started = tokio::time::Instant::now();
        let pending = aiperf_engine::distributed::controller::broadcast_cancel_and_await_acks(
            &channel,
            "bm-1",
            "cmd-no-route",
            1,
            route_deadline,
            ack_deadline,
        )
        .await;
        assert_eq!(pending, std::collections::BTreeSet::from([0]));
        assert!(started.elapsed() >= route_deadline);
        assert!(
            started.elapsed() <= route_deadline + Duration::from_millis(1),
            "the absent route must not consume the acknowledgement budget"
        );
        tokio::time::resume();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn unresponsive_admitted_worker_stays_pending_past_the_ack_deadline() {
    let fixture = AdmittedController::bind(1, TrustMode::Token).await;
    let worker = fixture.admit_worker(0).await;
    // The admitted worker installs a stalled receiver instead of the real
    // control handler, then advertises the route: the push is delivered but
    // never acknowledged, and the broadcast leaves the group pending.
    worker
        .client
        .velo()
        .register_handler(
            Handler::unary_handler_async(HANDLER_CONTROL_PUSH, |_ctx: Context| async move {
                std::future::pending::<anyhow::Result<Option<Bytes>>>().await
            })
            .build(),
        )
        .expect("register stalled handler");
    worker
        .client
        .advertise_control_receiver_for_probe("bm-1", 0)
        .await
        .expect("advertise route");
    let channel = fixture.transport.control_channel();
    let pending = aiperf_engine::distributed::controller::broadcast_cancel_and_await_acks(
        &channel,
        "bm-1",
        "cmd-unreachable",
        1,
        Duration::from_millis(100),
        Duration::from_millis(100),
    )
    .await;
    assert_eq!(pending, std::collections::BTreeSet::from([0]));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn pre_execution_cancel_acks_without_waiting_for_a_phase_that_never_started() {
    use aiperf_engine::distributed::controller::WorkerGroupControlChannel;

    for trust in [TrustMode::Token, TrustMode::Mac] {
        let fixture = AdmittedController::bind(1, trust).await;
        let worker = fixture.admit_worker(0).await;
        let cancellation = aiperf_core::clock::cancellation::RunCancellation::new();
        let drain = Arc::new(WorkerGroupControlDrain::default());
        worker
            .client
            .register_control_push_handler_for_probe("bm-1".into(), 0, cancellation.clone(), drain)
            .expect("control receiver");
        worker
            .client
            .advertise_control_receiver_for_probe("bm-1", 0)
            .await
            .expect("advertise");
        let command = WorkerGroupControlV2 {
            protocol_version: 2,
            benchmark_id: "bm-1".into(),
            command_id: "before-execute".into(),
            command: aiperf_core::protocol::runner_v2::ControlCommandV2::Cancel,
        };
        let ack = tokio::time::timeout(
            Duration::from_secs(2),
            fixture.transport.control_channel().send_and_await_ack(
                0,
                &command,
                Duration::from_secs(5),
                Duration::from_secs(5),
            ),
        )
        .await
        .expect("pre-execution ack deadline")
        .expect("authenticated ack");
        assert_eq!(
            ack.outcome,
            aiperf_core::protocol::runner_v2::ControlOutcomeV2::Accepted
        );
        assert!(ack.final_phase_revisions.is_empty());
        assert!(cancellation.is_cancelled());
    }
}

/// The terminal partition lanes carry dense 1-4 MiB payloads over the real
/// socket inside the 16 MiB frame: the sender's dynamic eager-budget check
/// (the actual target/handler envelope minus MAC framing) must admit them,
/// and the controller must decode byte-identical content.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn dense_terminal_partitions_roundtrip_over_the_mac_socket() {
    let mut fixture = AdmittedController::bind(1, TrustMode::Mac).await;
    let mut worker = fixture.admit_worker(0).await;

    // >1 MiB of dense exact records.
    let records: Vec<_> = (0..20_000u64)
        .map(|idx| {
            let mut record = RecordIngest::minimal(
                1_000 + idx as i64 * 10,
                5_000 + idx as i64 * 10,
                Phase::Profiling,
            );
            record.request_index = Some(idx as usize);
            record
        })
        .collect();
    let partition = RecordsShardPartition::new(0, records);
    let expected_ship = rmp(&WorkerGroupPartitionShip {
        worker_group_id: 0,
        partition: partition.clone(),
    });
    assert!(
        expected_ship.len() > 1024 * 1024,
        "the dense records partition must exceed 1 MiB: {} bytes",
        expected_ship.len()
    );
    let expected_digest = blake3::hash(&expected_ship);
    worker
        .client
        .send(&WorkerGroupMessage::Partition(Box::new(partition)))
        .await
        .expect("ship dense partition");
    match fixture
        .transport
        .recv()
        .await
        .expect("recv")
        .expect("some")
        .payload()
        .clone()
    {
        WorkerGroupMessage::Partition(partition) => {
            let received = rmp(&WorkerGroupPartitionShip {
                worker_group_id: partition.worker_group_id(),
                partition: (*partition).clone(),
            });
            assert_eq!(received.len(), expected_ship.len());
            assert_eq!(
                blake3::hash(&received),
                expected_digest,
                "the delivered records partition is not byte-identical"
            );
        }
        other => panic!("expected partition, got {other:?}"),
    }

    // >1 MiB folded store: distinct profiling-phase error messages make the
    // store's error summary dense, so the store lane proves the same budget.
    let mut accumulator = MetricsAccumulator::new();
    for idx in 0..20_000u64 {
        let mut record = RecordIngest::minimal(
            1_000 + idx as i64 * 10,
            5_000 + idx as i64 * 10,
            Phase::Profiling,
        );
        record.errored = true;
        record.error_details = Some(aiperf_core::model::exchange::measure::error::ErrorDetails {
            kind: aiperf_core::model::exchange::measure::error::ErrorKind::Timeout,
            code: None,
            message: format!("distinct-timeout-{idx}"),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        });
        accumulator.process_record(&record);
    }
    let store = ColumnStorePartition::from_accumulator(0, &accumulator);
    let expected_ship = rmp(&WorkerGroupStorePartitionShip {
        worker_group_id: 0,
        partition: store.clone(),
    });
    assert!(
        expected_ship.len() > 1024 * 1024,
        "the dense folded store must exceed 1 MiB: {} bytes",
        expected_ship.len()
    );
    let expected_digest = blake3::hash(&expected_ship);
    // A worker group ships exactly one terminal partition kind, so the dense
    // store lane rides its own admitted run.
    let mut store_fixture = AdmittedController::bind(1, TrustMode::Mac).await;
    let mut store_worker = store_fixture.admit_worker(0).await;
    store_worker
        .client
        .send(&WorkerGroupMessage::StorePartition(Box::new(store)))
        .await
        .expect("ship dense store");
    match store_fixture
        .transport
        .recv()
        .await
        .expect("recv")
        .expect("some")
        .payload()
    {
        WorkerGroupMessage::StorePartition(partition) => {
            assert_eq!(partition.record_count(), 20_000);
            let received = rmp(&WorkerGroupStorePartitionShip {
                worker_group_id: partition.worker_group_id(),
                partition: (**partition).clone(),
            });
            assert_eq!(received.len(), expected_ship.len());
            assert_eq!(
                blake3::hash(&received),
                expected_digest,
                "the delivered folded store is not byte-identical"
            );
        }
        other => panic!("expected store partition, got {other:?}"),
    }
}

/// A terminal partition larger than one eager frame ships as bounded chunks and
/// reassembles to the identical serialized body, so a supported record volume
/// always releases the controller's terminal barrier.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_oversized_terminal_partition_ships_as_chunks_and_reassembles() {
    let mut fixture = AdmittedController::bind(1, TrustMode::Mac).await;
    let mut worker = fixture.admit_worker(0).await;

    // Distinct, long profiling-phase error messages make the folded store's
    // error summary dense, so a supported record volume exceeds one eager frame.
    let mut accumulator = MetricsAccumulator::new();
    for idx in 0..150_000u64 {
        let mut record = RecordIngest::minimal(
            1_000 + idx as i64 * 10,
            5_000 + idx as i64 * 10,
            Phase::Profiling,
        );
        record.errored = true;
        record.error_details = Some(aiperf_core::model::exchange::measure::error::ErrorDetails {
            kind: aiperf_core::model::exchange::measure::error::ErrorKind::Timeout,
            code: None,
            message: format!("distinct-timeout-{idx}-{}", "x".repeat(180)),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        });
        accumulator.process_record(&record);
    }
    let store = ColumnStorePartition::from_accumulator(0, &accumulator);
    let expected_ship = rmp(&WorkerGroupStorePartitionShip {
        worker_group_id: 0,
        partition: store.clone(),
    });
    let budget = fixture
        .velo
        .messenger()
        .effective_eager_payload(
            fixture.controller_peer().instance_id(),
            HANDLER_STORE_PARTITION,
            None,
        )
        .saturating_sub(worker.guard.framing_overhead());
    assert!(
        expected_ship.len() > budget,
        "the fixture must exceed the eager budget: {} bytes vs {budget}",
        expected_ship.len()
    );

    worker
        .client
        .send(&WorkerGroupMessage::StorePartition(Box::new(store)))
        .await
        .expect("an oversized terminal partition must ship, not be refused");

    let mut reassembled = Vec::new();
    // Deliberately uninitialized: the loop's only exit assigns it first, so an
    // initial `None` would be an assignment no read ever observes.
    let mut declared_total;
    let mut received_chunks = 0u32;
    loop {
        match tokio::time::timeout(Duration::from_secs(30), fixture.transport.recv())
            .await
            .expect("controller recv deadline")
            .expect("controller recv")
            .expect("some message")
            .payload()
            .clone()
        {
            WorkerGroupMessage::TerminalPartitionChunk(frame) => {
                let frame = *frame;
                assert_eq!(
                    frame.kind,
                    aiperf_engine::distributed::TerminalPartitionKind::Store
                );
                assert_eq!(frame.chunk.worker_group_id, 0);
                declared_total = Some(frame.chunk.total_chunks);
                received_chunks += 1;
                reassembled.extend_from_slice(&frame.chunk.bytes);
                if frame.chunk.is_terminal {
                    break;
                }
            }
            other => panic!("expected a terminal partition chunk, got {other:?}"),
        }
    }
    assert_eq!(declared_total, Some(received_chunks));
    assert!(
        received_chunks > 1,
        "an oversized body must actually split: {received_chunks} chunk(s)"
    );
    assert_eq!(
        blake3::hash(&reassembled),
        blake3::hash(&expected_ship),
        "the reassembled body is not byte-identical to the single-frame body"
    );
    let restored: WorkerGroupStorePartitionShip =
        rmp_serde::from_slice(&reassembled).expect("reassembled body decodes as the ship");
    assert_eq!(restored.worker_group_id, 0);
    assert_eq!(restored.partition.record_count(), 150_000);
}
