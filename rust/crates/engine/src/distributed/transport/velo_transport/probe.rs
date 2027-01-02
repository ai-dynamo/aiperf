// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Timing-free access to actual control transport owners.

use super::*;

/// The actual controller START gate identity.
pub const START_GATE_ID: crate::distributed::phaser::GateId =
    crate::distributed::run_admission::START_GATE_ID;

/// The actual controller process-finalization gate identity.
pub const PROCESS_FINALIZED_GATE_ID: crate::distributed::phaser::GateId =
    crate::distributed::phaser::PROCESS_FINALIZED_GATE_ID;

/// Shared access to the production worker's final phase observation.
#[derive(Default)]
pub struct ControlDrain(Arc<WorkerGroupControlDrain>);

impl ControlDrain {
    /// Mark entry into the actual execution lane.
    pub fn begin_execution(&self) {
        self.0.begin_execution();
    }

    /// Publish actual final phase observations to the control receiver.
    pub fn observe(
        &self,
        phases: &[crate::distributed::worker_group::live::WorkerGroupPhaseStateV2],
        final_observation: bool,
    ) {
        self.0.observe(phases, final_observation);
    }

    /// Release only a worker that has not entered execution.
    pub fn complete_if_idle(&self) {
        self.0.complete_if_idle();
    }
}

/// Fields observed from the actual tokenizer-ready receipt.
pub struct TokenizerReadyObservation {
    /// Worker group addressed by the authenticated receipt.
    pub worker_group_id: u32,
    /// Controller-resolved repositories carried by the receipt.
    pub bundles: std::collections::BTreeMap<String, String>,
    /// Controller class-selection decisions, including explicit offline loads.
    pub name_or_path: std::collections::BTreeMap<String, Option<String>>,
}

/// The actual endpoint's synchronized authenticated route inventory.
pub type ControlRoutes = parking_lot::Mutex<Box<[Option<(String, PeerInfo)>]>>;

/// Borrowed observation of the production admission's phaser and committed guard.
pub struct AdmissionProbe<'a>(&'a ControllerAdmission);

impl<'a> AdmissionProbe<'a> {
    /// The actual admission phaser, including raw finalization evidence.
    pub fn phaser(&self) -> &'a Phaser {
        self.0.phaser()
    }
    /// The actual committed-roster guard used by every application handler.
    pub fn guard(&self) -> &'a Arc<AdmittedSessionGuard> {
        self.0.guard()
    }
}

/// Construct the same frozen controller admission used by real socket fixtures.
pub fn prepare_admitted_fixture(
    velo: Arc<Velo>,
    material: &aiperf_core::protocol::controller::PrivateBootstrapMaterial,
    projection: &aiperf_core::protocol::controller::join::projection::SecretFreeRun,
    guard: Arc<AdmittedSessionGuard>,
    worker_group_count: u32,
) -> anyhow::Result<VeloControllerTransport> {
    let admission = ControllerAdmission::prepare(
        material,
        projection,
        vec![projection.clone(); worker_group_count as usize],
        guard,
        crate::distributed::run_admission::AdmissionResources {
            phaser: Phaser::with_planned_membership(worker_group_count),
            registrar: None,
            dataset_delivery:
                crate::distributed::run_admission::ControllerDatasetDelivery::Authored,
            streaming_capability: None,
            recorded_corpus_digest: None,
            credit_flows: None,
            registered: Arc::new(Notify::new()),
            replaced_incarnations: crate::distributed::run_admission::ReplacedIncarnations::default(
            ),
            phase_ordinal_bases: Default::default(),
            phase_draw_bases: Default::default(),
        },
    )?;
    VeloControllerTransport::bind_controller(velo, admission).map_err(Into::into)
}

/// Exercise the actual join exchange with the integration-authored absolute bound.
pub async fn join_admitted_fixture(
    velo: &Arc<Velo>,
    connected: &super::super::connect::probe::ConnectedController,
    material: &aiperf_core::protocol::controller::PrivateBootstrapMaterial,
    guard: &Arc<AdmittedSessionGuard>,
    artifact_digest: Option<[u8; 32]>,
    deadline: super::super::connect::probe::RegistrationDeadline,
) -> anyhow::Result<()> {
    crate::distributed::run_admission::join_worker(
        velo,
        &connected.0,
        material,
        guard,
        artifact_digest,
        deadline.0,
        &mut crate::distributed::startup::AdmissionStartup::default(),
    )
    .await
    .map(|_| ())
}

impl VeloControllerTransport {
    /// Install the fixture's authored delay; the probe never constructs a timer.
    pub fn install_receipt_delay_for_probe(
        &self,
        pause: impl Fn() -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>>
        + Send
        + Sync
        + 'static,
    ) -> anyhow::Result<()> {
        self.receipt_delay
            .set(Arc::new(pause))
            .map_err(|_| anyhow::anyhow!("fixture receipt delay already installed"))
    }
    /// Observe the actual admission owner without exposing its construction authority.
    pub fn admission_for_probe(&self) -> AdmissionProbe<'_> {
        AdmissionProbe(&self.admission)
    }
    /// Submit a declaration to the actual controller agreement state.
    pub fn declare_marker_floors_for_probe(
        &self,
        declaration: &super::super::marker_floors::MarkerFloorDeclaration,
    ) -> super::super::marker_floors::MarkerFloorStatus {
        self.marker_floors.declare(declaration)
    }

    /// Observe the actual authenticated control routes.
    pub fn control_routes_for_probe(&self) -> &ControlRoutes {
        &self.control_routes
    }
    /// Access the actual received-message queue for enqueue/close proof.
    pub fn receiver_for_probe(
        &mut self,
    ) -> &mut mpsc::Receiver<Result<Inbound<WorkerGroupMessage>, WorkerGroupTransportError>> {
        &mut self.receiver
    }
    /// Observe and author feature-only finalization reply faults on this endpoint.
    pub fn finalization_reply_for_probe(&self) -> &parking_lot::Mutex<FinalizationReplyTest> {
        &self.finalization_reply_test
    }
    /// Author terminal heartbeat receipt loss after enqueue/dedup.
    pub fn terminal_reply_fault_for_probe(&self, fault: FinalizationReplyFault) {
        *self.terminal_receipts.reply_fault.lock() = fault;
    }
    /// Observe and author one lost preflight reply on this endpoint.
    pub fn preflight_reply_loss_for_probe(&self) -> &std::sync::atomic::AtomicBool {
        &self.drop_preflight_reply
    }
    /// Observe and author one lost phase reply on this endpoint.
    pub fn phase_reply_loss_for_probe(&self) -> &std::sync::atomic::AtomicBool {
        &self.drop_phase_reply
    }
    /// Observe the actual report-release bit, not a fixture-side copy.
    pub fn otel_report_released_for_probe(&self, worker_group_id: usize) -> bool {
        self.otel_drains.released.lock()[worker_group_id]
    }
}

/// Build the real checkpoint chunker over fresh authenticated clients per send.
/// The runtime lives on the checkpoint transport thread; no client or lock guard
/// is shared across its await.
pub fn request_checkpoint_session_for_probe(
    client: VeloWorkerGroupClient,
) -> anyhow::Result<Arc<crate::distributed::request_checkpoint::WorkerGroupRequestCheckpointSession>>
{
    use crate::distributed::WorkerGroupClient as _;
    use anyhow::Context as _;

    let worker_group_id = client
        .guard
        .worker_group_id()
        .context("checkpoint probe requires an admitted worker")?;
    let velo = client.velo.clone();
    let controller = client.controller.clone();
    let guard = client.guard.clone();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .context("building checkpoint probe runtime")?;
    Ok(crate::distributed::request_checkpoint::WorkerGroupRequestCheckpointSession::new_with_sender(
        worker_group_id,
        move |message| {
            let mut fresh = VeloWorkerGroupClient::new(
                velo.clone(),
                controller.clone(),
                guard.clone(),
            )?;
            runtime.block_on(fresh.send(&message)).map_err(|error| {
                anyhow::anyhow!("worker group {worker_group_id} checkpoint probe send: {error}")
            })
        },
    ))
}

impl VeloWorkerGroupClient {
    /// Submit to the production terminal retry loop under an authored deadline.
    pub async fn submit_terminal_until_for_probe(
        &self,
        purpose: MacPurpose,
        handler: &'static str,
        body: Bytes,
        deadline: tokio::time::Instant,
    ) -> Result<Bytes, WorkerGroupTransportError> {
        self.submit_terminal_until(purpose, handler, body, deadline)
            .await
    }

    /// Resolve with the integration-authored original absolute deadline.
    pub async fn resolve_marker_floors_until_for_probe(
        &self,
        declaration: super::super::marker_floors::MarkerFloorDeclaration,
        deadline: super::super::connect::probe::RegistrationDeadline,
        cancellation: aiperf_core::clock::cancellation::RunCancellation,
    ) -> Result<
        aiperf_core::model::distributed::marker_frontier::ResolvedMarkerFloors,
        WorkerGroupTransportError,
    > {
        self.resolve_marker_floors_until(declaration, deadline.0, cancellation)
            .await
    }

    /// Observe actual pending marker receipts on this client.
    pub fn marker_pending_receipts_for_probe(&self) -> &std::sync::atomic::AtomicUsize {
        &self.marker_pending_receipts
    }
}

impl VeloControllerTransport {
    /// Delegate to the production take_credit_lane owner without adding waits or assertions.
    pub fn take_credit_lane_for_probe(
        &mut self,
    ) -> Option<(VeloCreditCommandSink, VeloCreditEventSource)> {
        self.take_credit_lane()
    }
    /// Delegate to the production release_report_committed owner without adding waits or assertions.
    pub async fn release_report_committed_for_probe(
        &self,
        worker_group_id: u32,
    ) -> Result<(), WorkerGroupTransportError> {
        self.release_report_committed(worker_group_id).await
    }
    /// Delegate to the production release_tokenizer_ready owner without adding waits or assertions.
    pub async fn release_tokenizer_ready_for_probe(
        &self,
        worker_group_id: u32,
        bundles: &std::collections::BTreeMap<String, String>,
        name_or_path: &std::collections::BTreeMap<String, Option<String>>,
    ) -> Result<(), WorkerGroupTransportError> {
        self.release_tokenizer_ready(worker_group_id, bundles, name_or_path)
            .await
    }
    /// Delegate to the production await_otel_drains owner without adding waits or assertions.
    pub async fn await_otel_drains_for_probe(&self) -> Result<(), WorkerGroupTransportError> {
        self.await_otel_drains().await
    }
    /// Delegate to the production configure_marker_floors owner without adding waits or assertions.
    pub fn configure_marker_floors_for_probe(
        &self,
        benchmark_id: &str,
        phases: Vec<aiperf_core::model::distributed::marker_frontier::MarkerPhaseBudget>,
    ) -> anyhow::Result<()> {
        self.configure_marker_floors(benchmark_id, phases)
    }
    /// Delegate to the production configure_phase_signals owner without adding waits or assertions.
    pub fn configure_phase_signals_for_probe(
        &self,
        phases: impl IntoIterator<Item = String>,
    ) -> anyhow::Result<()> {
        self.configure_phase_signals(phases)
    }
    /// Stop execution waiters while retaining the authenticated receipt queue.
    pub fn stop_execution_waiters_for_probe(&self) {
        self.stop_execution_waiters();
    }
    /// Delegate to the production finish_phase_signal owner without adding waits or assertions.
    pub fn finish_phase_signal_for_probe(
        &self,
        input: &Inbound<WorkerGroupMessage>,
        succeeded: bool,
    ) -> anyhow::Result<()> {
        let WorkerGroupMessage::PhaseSignal {
            worker_group_id,
            phase,
            signal,
        } = input.payload()
        else {
            anyhow::bail!("phase completion requires a phase signal input");
        };
        self.finish_phase_signal(
            *worker_group_id,
            phase,
            *signal,
            input.incarnation(),
            succeeded,
        )
    }
}

impl VeloWorkerGroupControlChannel {
    /// Delegate to the production finalized_groups owner without adding waits or assertions.
    pub fn finalized_groups_for_probe(&self) -> std::collections::BTreeSet<u32> {
        self.finalized_groups()
    }
    /// Delegate to the production judged_exit_codes owner without adding waits or assertions.
    pub fn judged_exit_codes_for_probe(&self) -> std::collections::BTreeMap<u32, i32> {
        self.judged_exit_codes()
    }
    /// Delegate to the production wait_for_planned_worker_group_finalization owner without adding waits or assertions.
    pub async fn wait_for_planned_worker_group_finalization_for_probe(
        &self,
        timeout: Duration,
    ) -> Result<(), WorkerGroupTransportError> {
        self.wait_for_planned_worker_group_finalization(timeout)
            .await
    }
}

impl VeloWorkerGroupClient {
    /// Delegate to the production resolve_marker_floors owner without adding waits or assertions.
    pub async fn resolve_marker_floors_for_probe(
        &self,
        benchmark_id: String,
        worker_group_id: u32,
        worker_slots: u32,
        cancellation: aiperf_core::clock::cancellation::RunCancellation,
    ) -> Result<
        aiperf_core::model::distributed::marker_frontier::ResolvedMarkerFloors,
        WorkerGroupTransportError,
    > {
        self.resolve_marker_floors(benchmark_id, worker_group_id, worker_slots, cancellation)
            .await
    }
    /// Delegate to the production register_control_push_handler owner without adding waits or assertions.
    pub fn register_control_push_handler_for_probe(
        &self,
        benchmark_id: String,
        worker_group_id: u32,
        cancellation: aiperf_core::clock::cancellation::RunCancellation,
        phase_revisions: Arc<ControlDrain>,
    ) -> Result<(), WorkerGroupTransportError> {
        self.register_control_push_handler(
            benchmark_id,
            worker_group_id,
            cancellation,
            phase_revisions.0.clone(),
        )
    }
    /// Delegate to the production send_finalized owner without adding waits or assertions.
    pub async fn send_finalized_for_probe(
        &self,
        worker_group_id: u32,
        deadline: tokio::time::Instant,
    ) -> Result<(), WorkerGroupTransportError> {
        self.send_finalized(worker_group_id, 0, false, deadline)
            .await
    }
    /// Delegate to the production send_finalized owner with an explicit worker exit code.
    pub async fn send_finalized_with_exit_for_probe(
        &self,
        worker_group_id: u32,
        exit_code: i32,
        deadline: tokio::time::Instant,
    ) -> Result<(), WorkerGroupTransportError> {
        self.send_finalized(worker_group_id, exit_code, false, deadline)
            .await
    }
    /// Delegate to the production advertise_control_receiver owner without adding waits or assertions.
    pub async fn advertise_control_receiver_for_probe(
        &self,
        benchmark_id: &str,
        worker_group_id: u32,
    ) -> Result<(), WorkerGroupTransportError> {
        self.advertise_control_receiver(benchmark_id, worker_group_id)
            .await
    }
    /// Delegate to the production register_report_committed_handler owner without adding waits or assertions.
    pub fn register_report_committed_handler_for_probe(
        &self,
    ) -> Result<oneshot::Receiver<()>, WorkerGroupTransportError> {
        self.register_report_committed_handler()
    }
    /// Delegate to the production register_tokenizer_ready_handler owner without adding waits or assertions.
    pub fn register_tokenizer_ready_handler_for_probe(
        &self,
    ) -> Result<
        impl std::future::Future<
            Output = Result<
                Result<TokenizerReadyObservation, WorkerGroupTransportError>,
                oneshot::error::RecvError,
            >,
        > + Send
        + use<>,
        WorkerGroupTransportError,
    > {
        let ready = self.register_tokenizer_ready_handler()?;
        Ok(async move {
            ready.await.map(|result| {
                result.map(|ready| TokenizerReadyObservation {
                    worker_group_id: ready.worker_group_id,
                    bundles: ready.bundles,
                    name_or_path: ready.name_or_path,
                })
            })
        })
    }
    /// Delegate to the production bind_credit_lane owner without adding waits or assertions.
    pub fn bind_credit_lane_for_probe(
        &self,
    ) -> Result<VeloWorkerGroupCreditClient, WorkerGroupTransportError> {
        self.bind_credit_lane()
    }
    /// Delegate to the production send_otel_drain_complete owner without adding waits or assertions.
    pub async fn send_otel_drain_complete_for_probe(
        &self,
        worker_group_id: u32,
    ) -> Result<(), WorkerGroupTransportError> {
        self.send_otel_drain_complete(worker_group_id).await
    }
}

#[cfg(test)]
mod inbound_identity_tests {
    use super::*;
    use crate::distributed::join::{
        BuildIdentity, CompatibilityDescriptor, JOIN_VERSION, JoinAuthority, JoinRequest,
        RUN_PROTOCOL_VERSION, binding::RegistrationBinding, mac::SessionKeys,
    };
    use crate::distributed::transport::connect::{BindSpec, build_velo, connect_controller};
    use crate::distributed::transport::{RequestCheckpointBundle, RequestCheckpointChunk};
    use aiperf_core::protocol::controller::join::{RunToken, TrustMode};

    const CAPTURE_CONTEXT: &str = "aiperf.test.capture_context";
    const MEMBER: MemberId = MemberId::WorkerGroup(0);

    // Derive real directional keys through the public challenge/proof contract.
    fn keys(trust: TrustMode, generation: u8) -> (Option<SessionKeys>, Option<SessionKeys>) {
        if trust == TrustMode::Token {
            return (None, None);
        }
        let token = RunToken::parse("00112233445566778899aabbccddeeff").unwrap();
        let compatibility = CompatibilityDescriptor {
            join_version: JOIN_VERSION,
            run_protocol_version: RUN_PROTOCOL_VERSION,
            build: BuildIdentity {
                source_tree: [1; 32],
                lockfile: [2; 32],
                features: [3; 32],
            },
            capabilities: 1,
            config_digest: [4; 32],
            credit_flow: false,
        };
        let authority =
            JoinAuthority::new([7; 16], trust, token.clone(), compatibility.clone()).unwrap();
        let request = JoinRequest {
            run_id: [7; 16],
            member: MEMBER,
            session_id: [8; 16],
            client_nonce: [generation; 32],
            incarnation: u64::from(generation),
            trust,
            registration_binding: RegistrationBinding::new(
                &[1; 16],
                b"worker",
                &[2; 16],
                b"controller",
                None,
            )
            .unwrap(),
            compatibility,
        };
        let challenge = authority.mac_challenge(&request).unwrap();
        let (proof, worker_keys) = challenge.respond(&token, &request).unwrap();
        let (_, controller_keys) = authority
            .authenticate_mac(request, &challenge, &proof)
            .unwrap();
        (Some(controller_keys), Some(worker_keys))
    }

    struct ContextFixture {
        controller: Arc<Velo>,
        coordinate: String,
        worker: Arc<Velo>,
        guard: Arc<AdmittedSessionGuard>,
        worker_guard: Arc<AdmittedSessionGuard>,
        contexts: mpsc::UnboundedReceiver<Context>,
        trust: TrustMode,
        generation: u8,
    }

    impl ContextFixture {
        async fn new(trust: TrustMode) -> Self {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let coordinate = format!("tcp://{}", listener.local_addr().unwrap());
            let controller = build_velo(BindSpec::TcpListener(listener)).await.unwrap();
            let worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
            connect_controller(&worker, &coordinate).await.unwrap();
            let (send_context, contexts) = mpsc::unbounded_channel();
            controller
                .register_handler(
                    Handler::unary_handler_async(CAPTURE_CONTEXT, move |ctx: Context| {
                        let send_context = send_context.clone();
                        async move {
                            send_context
                                .send(ctx)
                                .map_err(|_| anyhow::anyhow!("test context receiver closed"))?;
                            Ok(Some(Bytes::new()))
                        }
                    })
                    .build(),
                )
                .unwrap();
            let guard = AdmittedSessionGuard::controller(trust, 1).unwrap();
            let worker_guard = AdmittedSessionGuard::worker(trust, 0).unwrap();
            let (controller_keys, worker_keys) = keys(trust, 1);
            guard
                .prepare(
                    MEMBER,
                    [8; 16],
                    worker.messenger().peer_info(),
                    controller_keys,
                )
                .unwrap()
                .commit();
            worker_guard
                .prepare(
                    MEMBER,
                    [8; 16],
                    controller.messenger().peer_info(),
                    worker_keys,
                )
                .unwrap()
                .commit();
            Self {
                controller,
                coordinate,
                worker,
                guard,
                worker_guard,
                contexts,
                trust,
                generation: 1,
            }
        }

        async fn opened(
            &mut self,
            purpose: MacPurpose,
            message: &WorkerGroupMessage,
        ) -> AdmittedPayload {
            self.opened_bytes(purpose, Bytes::from(rmp_serde::to_vec(message).unwrap()))
                .await
        }

        async fn opened_bytes(&mut self, purpose: MacPurpose, body: Bytes) -> AdmittedPayload {
            let worker = self.worker.clone();
            self.worker_guard
                .submit_worker(purpose, body, |peer, wire| async move {
                    worker
                        .unary(CAPTURE_CONTEXT)
                        .unwrap()
                        .raw_payload(wire)
                        .instance(peer.instance_id())
                        .send()
                        .await
                        .unwrap()
                })
                .await
                .unwrap();
            // This is an actual connection-attributed Context, not a synthetic sender claim.
            self.guard
                .open_worker(purpose, &self.contexts.recv().await.unwrap())
                .unwrap()
        }

        async fn replace(&mut self) {
            self.generation += 1;
            if self.trust == TrustMode::Token {
                // Raw token bytes cannot distinguish fresh same-peer incarnations.
                // Supported token recovery uses a fresh transport peer instead.
                self.worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
                connect_controller(&self.worker, &self.coordinate)
                    .await
                    .unwrap();
            }
            let (controller_keys, worker_keys) = keys(self.trust, self.generation);
            self.guard
                .prepare_replacement_for_test(
                    MEMBER,
                    [8; 16],
                    self.worker.messenger().peer_info(),
                    controller_keys,
                )
                .unwrap()
                .0
                .commit();
            self.worker_guard = AdmittedSessionGuard::worker(self.trust, 0).unwrap();
            self.worker_guard
                .prepare(
                    MEMBER,
                    [8; 16],
                    self.controller.messenger().peer_info(),
                    worker_keys,
                )
                .unwrap()
                .commit();
        }
    }

    fn checkpoint() -> WorkerGroupMessage {
        WorkerGroupMessage::RequestCheckpointChunk(Box::new(RequestCheckpointChunk {
            worker_group_id: 0,
            sequence: 0,
            bytes: b"{}\n".to_vec(),
        }))
    }

    fn heartbeat() -> crate::distributed::heartbeat::MetricsHeartbeat {
        aiperf_core::model::distributed::heartbeat::HeartbeatAccumulator::new().snapshot(
            1,
            Default::default(),
            Default::default(),
        )
    }

    fn receipt_messages() -> Vec<(u32, MacPurpose, WorkerGroupMessage)> {
        vec![
            (
                0,
                MacPurpose::Heartbeat,
                WorkerGroupMessage::Heartbeat {
                    worker_group_id: 0,
                    heartbeat: Box::new(heartbeat()),
                },
            ),
            (
                1,
                MacPurpose::Partition,
                WorkerGroupMessage::Partition(Box::new(
                    crate::distributed::shard::RecordsShardPartition::new(0, vec![]),
                )),
            ),
            (
                3,
                MacPurpose::CaptureChunk,
                WorkerGroupMessage::CaptureChunk(Box::new(
                    crate::distributed::chunk::BoundedChunkV1 {
                        worker_group_id: 0,
                        chunk_index: 0,
                        total_chunks: 1,
                        byte_offset: 0,
                        byte_length: 1,
                        digest: *blake3::hash(b"x").as_bytes(),
                        is_terminal: true,
                        bytes: b"x".to_vec(),
                    },
                )),
            ),
        ]
    }

    #[tokio::test]
    async fn actual_context_terminal_receipts_are_incarnation_qualified() {
        for trust in [TrustMode::Token, TrustMode::Mac] {
            let mut fixture = ContextFixture::new(trust).await;
            for (slot, purpose, message) in receipt_messages() {
                let receipts = TerminalReceipts::default();
                let (sender, mut receiver) = mpsc::channel(4);
                let old = fixture.opened(purpose, &message).await;
                receipts
                    .enqueue((0, slot), &fixture.guard, &old, message.clone(), &sender)
                    .await
                    .unwrap();
                receipts
                    .enqueue((0, slot), &fixture.guard, &old, message.clone(), &sender)
                    .await
                    .unwrap();
                let conflict = fixture
                    .opened_bytes(
                        purpose,
                        Bytes::from(rmp_serde::to_vec_named(&message).unwrap()),
                    )
                    .await;
                assert!(
                    receipts
                        .enqueue(
                            (0, slot),
                            &fixture.guard,
                            &conflict,
                            message.clone(),
                            &sender
                        )
                        .await
                        .is_err()
                );
                fixture.replace().await;
                let fresh = fixture
                    .opened_bytes(
                        purpose,
                        Bytes::from(rmp_serde::to_vec_named(&message).unwrap()),
                    )
                    .await;
                assert!(!conflict.incarnation.same(&fresh.incarnation));
                // A different successor candidate must not collide with the old slot's fingerprint.
                assert!(
                    receipts
                        .enqueue(
                            (0, slot),
                            &fixture.guard,
                            &conflict,
                            message.clone(),
                            &sender
                        )
                        .await
                        .is_err()
                );
                receipts
                    .enqueue((0, slot), &fixture.guard, &fresh, message, &sender)
                    .await
                    .unwrap();
                let old_input = receiver.try_recv().unwrap().unwrap();
                let fresh_input = receiver.try_recv().unwrap().unwrap();
                assert!(old_input.incarnation().unwrap().same(&conflict.incarnation));
                assert!(
                    !old_input
                        .incarnation()
                        .unwrap()
                        .same(fresh_input.incarnation().unwrap())
                );
                assert!(fresh_input.incarnation().unwrap().same(&fresh.incarnation));
                assert!(receiver.try_recv().is_err(), "exact retry enqueued twice");
            }
        }
    }

    #[tokio::test]
    async fn actual_context_terminal_capacity_wait_is_fenced_before_receipt_registration() {
        for trust in [TrustMode::Token, TrustMode::Mac] {
            let mut fixture = ContextFixture::new(trust).await;
            for (slot, purpose, message) in receipt_messages() {
                let receipts = TerminalReceipts::default();
                let (sender, mut receiver) = mpsc::channel(1);
                sender
                    .try_send(Ok(Inbound::scripted(checkpoint())))
                    .unwrap();
                let old = fixture.opened(purpose, &message).await;
                let guard = fixture.guard.clone();
                let enqueue = receipts.enqueue((0, slot), &guard, &old, message, &sender);
                tokio::pin!(enqueue);
                assert!(futures::poll!(&mut enqueue).is_pending());
                fixture.replace().await;
                receiver.try_recv().unwrap().unwrap();
                assert!(enqueue.await.is_err());
                assert!(
                    receipts.fingerprints.lock().is_empty(),
                    "fenced work registered a receipt"
                );
                assert!(
                    receiver.try_recv().is_err(),
                    "fenced work acquired queue custody"
                );
            }
        }
    }

    #[tokio::test]
    async fn actual_context_checkpoint_capacity_wait_never_stamps_successor_identity() {
        for trust in [TrustMode::Token, TrustMode::Mac] {
            let mut fixture = ContextFixture::new(trust).await;
            for (purpose, message) in [
                (MacPurpose::RequestCheckpointChunk, checkpoint()),
                (
                    MacPurpose::RequestCheckpointBundle,
                    WorkerGroupMessage::RequestCheckpointBundle(Box::new(
                        RequestCheckpointBundle {
                            worker_group_id: 0,
                            chunk_count: 1,
                            row_count: 1,
                            byte_length: 3,
                        },
                    )),
                ),
            ] {
                let (sender, mut receiver) = mpsc::channel(1);
                sender
                    .try_send(Ok(Inbound::scripted(checkpoint())))
                    .unwrap();
                let old = fixture.opened(purpose, &message).await;
                let guard = fixture.guard.clone();
                let enqueue = enqueue_current(
                    &guard,
                    old.member,
                    &old.incarnation,
                    message.clone(),
                    &sender,
                );
                tokio::pin!(enqueue);
                assert!(futures::poll!(&mut enqueue).is_pending());
                fixture.replace().await;
                receiver.try_recv().unwrap().unwrap();
                assert!(enqueue.await.is_err());
                assert!(receiver.try_recv().is_err());
                let fresh = fixture.opened(purpose, &message).await;
                enqueue_current(
                    &fixture.guard,
                    fresh.member,
                    &fresh.incarnation,
                    message,
                    &sender,
                )
                .await
                .unwrap();
                let input = receiver.try_recv().unwrap().unwrap();
                assert!(!input.incarnation().unwrap().same(&old.incarnation));
                assert!(input.incarnation().unwrap().same(&fresh.incarnation));
            }
        }
    }

    #[tokio::test]
    async fn actual_context_pending_phase_replacement_fences_stale_completion() {
        use crate::distributed::transport::WorkerGroupPhaseSignal;
        use crate::distributed::transport::phase_receipts::{Disposition, PhaseReceipts};

        for trust in [TrustMode::Token, TrustMode::Mac] {
            let mut fixture = ContextFixture::new(trust).await;
            let receipts = PhaseReceipts::default();
            receipts.configure(1, ["profiling".into()]).unwrap();
            let (sender, mut receiver) = mpsc::channel(1);
            let message = WorkerGroupMessage::PhaseSignal {
                worker_group_id: 0,
                phase: "profiling".into(),
                signal: WorkerGroupPhaseSignal::Ready,
            };
            let guard = fixture.guard.clone();
            let admit = |opened: &AdmittedPayload| {
                guard.with_current_incarnation(opened.member, &opened.incarnation, || {
                    receipts.admit(
                        message.clone(),
                        *blake3::hash(&opened.payload).as_bytes(),
                        opened.incarnation.clone(),
                        &sender,
                    )
                })
            };
            let old = fixture.opened(MacPurpose::PhaseSignal, &message).await;
            assert_eq!(admit(&old).unwrap(), Disposition::Pending);
            fixture.replace().await;
            let fresh = fixture.opened(MacPurpose::PhaseSignal, &message).await;
            assert_eq!(admit(&fresh).unwrap(), Disposition::Busy);
            assert!(
                receipts
                    .finish(
                        0,
                        "profiling",
                        WorkerGroupPhaseSignal::Ready,
                        Some(&fresh.incarnation),
                        true
                    )
                    .is_err(),
                "Busy must not replace pending custody"
            );
            let displaced = receiver.try_recv().unwrap().unwrap();
            assert!(displaced.incarnation().unwrap().same(&old.incarnation));
            assert_eq!(admit(&fresh).unwrap(), Disposition::Pending);
            assert_eq!(admit(&fresh).unwrap(), Disposition::Pending);
            let conflict = fixture
                .opened_bytes(
                    MacPurpose::PhaseSignal,
                    Bytes::from(rmp_serde::to_vec_named(&message).unwrap()),
                )
                .await;
            assert_eq!(admit(&conflict).unwrap(), Disposition::Rejected);
            assert!(
                receipts
                    .finish(
                        0,
                        "profiling",
                        WorkerGroupPhaseSignal::Ready,
                        Some(&old.incarnation),
                        true
                    )
                    .is_err(),
                "stale completion must not commit the successor's pending slot"
            );
            receipts
                .finish(
                    0,
                    "profiling",
                    WorkerGroupPhaseSignal::Ready,
                    Some(&fresh.incarnation),
                    true,
                )
                .unwrap();
            let current = receiver.try_recv().unwrap().unwrap();
            assert!(current.incarnation().unwrap().same(&fresh.incarnation));
            assert!(
                receiver.try_recv().is_err(),
                "same-incarnation exact retry enqueued twice"
            );
            fixture.replace().await;
            let latest = fixture.opened(MacPurpose::PhaseSignal, &message).await;
            assert_eq!(
                admit(&latest).unwrap(),
                Disposition::Committed,
                "a committed run-wide fact must not replay phase effects"
            );
            assert!(receiver.try_recv().is_err());
        }
    }

    #[tokio::test]
    async fn actual_context_live_low_revision_preserves_fresh_identity() {
        use crate::distributed::worker_group::live::{
            MergeableAccumulatorV2, WorkerGroupLiveSnapshotV2,
        };
        let snapshot = |revision| {
            WorkerGroupMessage::LiveSnapshot(Box::new(WorkerGroupLiveSnapshotV2 {
                protocol_version: 2,
                benchmark_id: "identity-test".into(),
                worker_group_id: 0,
                revision,
                observed_at_ns: 1,
                phases: vec![],
                accumulator: MergeableAccumulatorV2 {
                    schema_version: 1,
                    heartbeat: heartbeat(),
                },
                health: None,
                gpus: vec![],
                stream_chunks_received: None,
                records_folded: None,
                memory: None,
            }))
        };
        for trust in [TrustMode::Token, TrustMode::Mac] {
            let mut fixture = ContextFixture::new(trust).await;
            let (sender, mut receiver) = mpsc::channel(2);
            let old = fixture
                .opened(MacPurpose::LiveSnapshot, &snapshot(100))
                .await;
            try_enqueue_current(
                &fixture.guard,
                old.member,
                &old.incarnation,
                snapshot(100),
                &sender,
            )
            .unwrap();
            fixture.replace().await;
            assert!(
                try_enqueue_current(
                    &fixture.guard,
                    old.member,
                    &old.incarnation,
                    snapshot(101),
                    &sender
                )
                .is_err()
            );
            let fresh = fixture.opened(MacPurpose::LiveSnapshot, &snapshot(1)).await;
            try_enqueue_current(
                &fixture.guard,
                fresh.member,
                &fresh.incarnation,
                snapshot(1),
                &sender,
            )
            .unwrap();
            let predecessor = receiver.try_recv().unwrap().unwrap();
            let successor = receiver.try_recv().unwrap().unwrap();
            assert!(predecessor.incarnation().unwrap().same(&old.incarnation));
            assert!(successor.incarnation().unwrap().same(&fresh.incarnation));
            assert!(
                !predecessor
                    .incarnation()
                    .unwrap()
                    .same(successor.incarnation().unwrap())
            );
            assert!(
                matches!(successor.payload(), WorkerGroupMessage::LiveSnapshot(value) if value.revision == 1)
            );
        }
    }
}
