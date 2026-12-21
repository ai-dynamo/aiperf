// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Real TCP/MAC carriage behind a deliberately saturated transport admission gate.
//! This injects admission pressure; it does not model kernel socket saturation.

use std::num::NonZeroU16;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use futures::future::BoxFuture;
use prometheus::Registry;
use velo::observability::VeloMetrics;
use velo::transports::tcp::TcpTransportBuilder;
use velo_ext::{
    AdmissionError, AdmissionGate, HealthCheckError, InstanceId, MessageType, SendOutcome,
    Transport, TransportAdapter, TransportError, TransportErrorHandler, TransportKey,
    TransportObservability, WorkerAddress,
};

use crate::distributed_integration::credit_lane::{CreditLaneFixture, next_command};
use aiperf_core::clock::real_clock::RealClock;
use aiperf_core::protocol::controller::join::TrustMode;
use aiperf_engine::distributed::credit::issuer::{
    ControllerCreditIssuer, CorpusConversationCursor,
};
use aiperf_engine::distributed::credit::protocol::{
    ControllerCreditCommand, ShutdownReason, WorkerGroupCreditEvent, WorkerGroupCreditFrame,
    worker_group_worker_id,
};
use aiperf_engine::distributed::credit::protocol::{CreditDispatch, RoutedCreditCommand};
use aiperf_engine::distributed::credit::router::ControllerCreditRouter;
use aiperf_engine::distributed::credit::transport::probe::OfferedFailure as _;
use aiperf_engine::distributed::credit::transport::{
    ControllerCreditDispatcher, WorkerGroupCreditClient,
};
use aiperf_engine::distributed::credit::transport::{CreditCommandSink, CreditEventSource};
use aiperf_workloads::routing::ids::CreditId;
use aiperf_workloads::routing::ids::{CorrelationId, Tick};
use bytes::Bytes;
use std::{sync::Arc, time::Duration};
use velo::{PeerInfo, Velo};

struct Frame {
    peer: InstanceId,
    lane: u16,
    header: Bytes,
    payload: Bytes,
    kind: MessageType,
    on_error: Arc<dyn TransportErrorHandler>,
}

struct GatedTcp {
    inner: Arc<dyn Transport>,
    held_peer: Mutex<Option<InstanceId>>,
    gate: AdmissionGate<Option<Frame>>,
    receiver: Mutex<Option<flume::Receiver<Option<Frame>>>>,
    forwarding: Mutex<Option<tokio::task::JoinHandle<()>>>,
    pending: AtomicUsize,
}

impl GatedTcp {
    fn new() -> Arc<Self> {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let inner = Arc::new(
            TcpTransportBuilder::new()
                .from_listener(listener)
                .unwrap()
                .build()
                .unwrap(),
        );
        let (sender, receiver) = flume::bounded(1);
        let gate = AdmissionGate::new(sender, tokio::runtime::Handle::current());
        assert!(gate.send(None).is_admitted());
        Arc::new(Self {
            inner,
            held_peer: Mutex::new(None),
            gate,
            receiver: Mutex::new(Some(receiver)),
            forwarding: Mutex::new(None),
            pending: AtomicUsize::new(0),
        })
    }

    fn arm(&self, peer: InstanceId) {
        assert!(self.held_peer.lock().unwrap().replace(peer).is_none());
    }

    fn release(&self) {
        let receiver = self.receiver.lock().unwrap().take().unwrap();
        assert!(receiver.try_recv().unwrap().is_none());
        let inner = self.inner.clone();
        let task = tokio::spawn(async move {
            while let Ok(Some(frame)) = receiver.recv_async().await {
                let outcome = inner.send_message_on_lane(
                    frame.peer,
                    frame.lane,
                    frame.header.clone(),
                    frame.payload.clone(),
                    frame.kind,
                    frame.on_error.clone(),
                );
                if let SendOutcome::Pending(admission) = outcome
                    && let Err(error) = admission.await
                {
                    frame
                        .on_error
                        .on_error(frame.header, frame.payload, error.to_string());
                }
            }
        });
        *self.forwarding.lock().unwrap() = Some(task);
    }
}

impl Transport for GatedTcp {
    fn key(&self) -> TransportKey {
        self.inner.key()
    }
    fn address(&self) -> WorkerAddress {
        self.inner.address()
    }
    fn register(&self, peer: PeerInfo) -> Result<(), TransportError> {
        self.inner.register(peer)
    }
    fn unregister(&self, peer: InstanceId) {
        self.inner.unregister(peer);
    }
    fn lanes(&self, peer: InstanceId) -> NonZeroU16 {
        self.inner.lanes(peer)
    }
    fn identifies_connections(&self) -> bool {
        self.inner.identifies_connections()
    }
    fn max_message_size(&self, peer: InstanceId) -> Option<usize> {
        self.inner.max_message_size(peer)
    }
    fn send_message(
        &self,
        peer: InstanceId,
        header: Bytes,
        payload: Bytes,
        kind: MessageType,
        on_error: Arc<dyn TransportErrorHandler>,
    ) -> SendOutcome {
        self.send_message_on_lane(peer, 0, header, payload, kind, on_error)
    }
    fn send_message_on_lane(
        &self,
        peer: InstanceId,
        lane: u16,
        header: Bytes,
        payload: Bytes,
        kind: MessageType,
        on_error: Arc<dyn TransportErrorHandler>,
    ) -> SendOutcome {
        if *self.held_peer.lock().unwrap() == Some(peer) && matches!(kind, MessageType::Message) {
            let outcome = self.gate.send(Some(Frame {
                peer,
                lane,
                header,
                payload,
                kind,
                on_error,
            }));
            if matches!(&outcome, SendOutcome::Pending(_)) {
                self.pending.fetch_add(1, Ordering::Relaxed);
            }
            outcome
        } else {
            self.inner
                .send_message_on_lane(peer, lane, header, payload, kind, on_error)
        }
    }
    fn start(
        &self,
        peer: InstanceId,
        channels: TransportAdapter,
        rt: tokio::runtime::Handle,
    ) -> BoxFuture<'_, anyhow::Result<()>> {
        self.inner.start(peer, channels, rt)
    }
    fn set_observability(&self, metrics: Arc<dyn TransportObservability>) {
        self.inner.set_observability(metrics);
    }
    fn begin_drain(&self) {
        self.inner.begin_drain();
    }
    fn shutdown(&self) {
        self.gate.fail_all(AdmissionError::ChannelClosed);
        if let Some(task) = self.forwarding.lock().unwrap().take() {
            task.abort();
        }
        self.inner.shutdown();
    }
    fn closed(&self) -> BoxFuture<'_, ()> {
        self.inner.closed()
    }
    fn check_health(
        &self,
        peer: InstanceId,
        timeout: Duration,
    ) -> BoxFuture<'_, Result<(), HealthCheckError>> {
        self.inner.check_health(peer, timeout)
    }
}

fn metric(registry: &Registry, name: &str, is_gauge: bool) -> f64 {
    let family = registry
        .gather()
        .into_iter()
        .find(|family| family.name() == name)
        .unwrap();
    let metric = &family.get_metric()[0];
    if is_gauge {
        metric.get_gauge().value()
    } else {
        metric.get_counter().value()
    }
}

fn offer(member: u32, ordinal: u64) -> RoutedCreditCommand {
    RoutedCreditCommand::new(
        member,
        ControllerCreditCommand::Credit(Box::new(CreditDispatch {
            execution_phase: 0,
            profiling: true,
            cache_bust: None,
            credit: CreditId(ordinal),
            x_correlation_id: CorrelationId::from("pressure"),
            parent_correlation_id: None,
            conversation_index: ordinal,
            turn_index: 0,
            is_final_turn: true,
            has_forks: false,
            dispatch_ordinal: ordinal,
            phase_credit_index: ordinal,
            dispatched_at: Tick(0),
            dispatched_utc_ns: None,
            agentic: None,
            graph_loop: None,
        })),
    )
}

async fn gated_fixture() -> (Arc<GatedTcp>, Registry, CreditLaneFixture) {
    let gate = GatedTcp::new();
    let registry = Registry::new();
    let metrics = Arc::new(VeloMetrics::register(&registry).unwrap());
    let controller = Velo::builder()
        .add_transport(gate.clone())
        .metrics(metrics)
        .install_rendezvous_handlers(false)
        .large_payload_staging(velo::TransparentStaging::Disabled)
        .build()
        .await
        .unwrap();
    let fixture = CreditLaneFixture::start_on(controller.clone(), 2, TrustMode::Mac, None).await;
    for worker in &fixture.clients {
        controller
            .messenger()
            .available_handlers(worker.instance_id())
            .await
            .unwrap();
    }
    gate.arm(fixture.clients[0].instance_id());
    (gate, registry, fixture)
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn real_mac_tcp_offers_outgrow_response_slots_behind_pending_admission() {
    tokio::time::timeout(
        Duration::from_secs(120),
        tokio::task::LocalSet::new().run_until(async {
            let (gate, registry, mut fixture) = gated_fixture().await;
            let (raw_sink, raw_source) = fixture.controller.take_credit_lane().unwrap();
            let (mut sink, source) =
                aiperf_engine::distributed::credit::transport::probe::offered_lane(
                    raw_sink, raw_source, 2,
                );
            for ordinal in 0..70_000 {
                sink.send(&offer(0, ordinal)).await.unwrap();
            }
            assert_eq!(
                gate.pending.load(Ordering::Relaxed),
                1,
                "one actual raw admission, not one per semantic offer"
            );
            assert_eq!(
                metric(&registry, "velo_messenger_pending_responses", true),
                1.0
            );
            assert_eq!(
                metric(
                    &registry,
                    "velo_messenger_response_slot_exhausted_total",
                    false
                ),
                0.0
            );
            let mut healthy = fixture.lanes.pop().unwrap();
            sink.send(&offer(1, 70_000)).await.unwrap();
            let ping = RoutedCreditCommand::new(1, ControllerCreditCommand::Ping { at: Tick(0) });
            sink.send(&ping).await.unwrap();
            assert!(matches!(
                next_command(&mut healthy).await.command,
                ControllerCreditCommand::Credit(_)
            ));
            assert!(matches!(
                next_command(&mut healthy).await.command,
                ControllerCreditCommand::Ping { .. }
            ));
            let mut pressured = fixture.lanes.pop().unwrap();
            let receiver = tokio::task::spawn_local(async move {
                for ordinal in 0..70_000 {
                    let frame = WorkerGroupCreditClient::recv(&mut pressured)
                        .await
                        .unwrap()
                        .unwrap();
                    assert_eq!(frame.sequence, ordinal);
                    let ControllerCreditCommand::Credit(credit) = frame.command else {
                        panic!("ordered credit")
                    };
                    assert_eq!(credit.dispatch_ordinal, ordinal);
                }
                let cancel = next_command(&mut pressured).await;
                assert_eq!(cancel.sequence, 70_000);
                assert!(matches!(
                    cancel.command,
                    ControllerCreditCommand::Cancel { .. }
                ));
            });
            gate.release();
            sink.send(&RoutedCreditCommand::new(
                0,
                ControllerCreditCommand::Cancel {
                    credits: vec![],
                    at: Tick(0),
                },
            ))
            .await
            .unwrap();
            receiver.await.unwrap();
            assert_eq!(
                metric(
                    &registry,
                    "velo_messenger_response_slot_exhausted_total",
                    false
                ),
                0.0
            );
            assert!(source.submission_failure().is_none());
        }),
    )
    .await
    .expect("bounded real transport pressure proof");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn real_pending_admission_failure_keeps_healthy_shutdown_deliverable() {
    tokio::time::timeout(
        Duration::from_secs(15),
        tokio::task::LocalSet::new().run_until(async {
            let (gate, _registry, mut fixture) = gated_fixture().await;
            let (raw_sink, raw_source) = fixture.controller.take_credit_lane().unwrap();
            let (mut sink, mut source) =
                aiperf_engine::distributed::credit::transport::probe::offered_lane(
                    raw_sink, raw_source, 2,
                );
            sink.send(&offer(1, 1)).await.unwrap();
            sink.send(&offer(0, 0)).await.unwrap();
            while gate.pending.load(Ordering::Relaxed) == 0 {
                tokio::task::yield_now().await;
            }
            gate.gate.fail_all(AdmissionError::ConnectionReplaced);
            assert!(source.recv().await.is_err());
            assert!(sink.send(&offer(1, 2)).await.is_err());
            let clock = RealClock::new();
            let mut dispatcher = ControllerCreditDispatcher::new(
                ControllerCreditRouter::new(2, clock.clone()),
                sink,
            );
            for group in 0..2 {
                dispatcher
                    .apply_event(&WorkerGroupCreditFrame::new(
                        group,
                        0,
                        WorkerGroupCreditEvent::Connected {
                            worker: worker_group_worker_id(group),
                            worker_slots: 1,
                            at: Tick(0),
                        },
                    ))
                    .unwrap();
            }
            let mut issuer = ControllerCreditIssuer::new(
                dispatcher,
                CorpusConversationCursor::uniform(1, 1),
                clock,
            );
            issuer
                .shutdown(&mut source, ShutdownReason::ControllerFailure)
                .await;
            let mut healthy = fixture.lanes.pop().unwrap();
            assert!(matches!(
                next_command(&mut healthy).await.command,
                ControllerCreditCommand::Credit(_)
            ));
            assert!(matches!(
                next_command(&mut healthy).await.command,
                ControllerCreditCommand::Shutdown {
                    reason: ShutdownReason::ControllerFailure
                }
            ));
            assert!(
                source.submission_failure().is_some(),
                "cleanup cannot consume the fatal cause"
            );
        }),
    )
    .await
    .expect("bounded real admission failure cleanup");
}
