// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real credit-lane transport, admission and receipt proofs.

use std::time::Duration;

use aiperf_core::clock::real_clock::RealClock;
use aiperf_core::model::distributed::credit_flow::{DirectionBudget, WindowBudget};
use aiperf_workloads::routing::events::{CreditReturnEvent, CreditReturnKind};
use aiperf_workloads::routing::ids::{CorrelationId, Tick};

use crate::distributed_integration::credit_admission::admit_pair;
use aiperf_core::model::distributed::credit_flow::OperationBudget;
use aiperf_core::protocol::controller::join::TrustMode;
use aiperf_engine::distributed::admitted_session::AdmittedSessionGuard;
use aiperf_engine::distributed::credit::issuer::{
    ControllerCreditIssuer, CorpusConversationCursor, IssuerPhase,
};
use aiperf_engine::distributed::credit::protocol::ShutdownReason;
use aiperf_engine::distributed::credit::protocol::eager::{self, EagerBudget};
use aiperf_engine::distributed::credit::protocol::flow::NegotiatedFlow;
use aiperf_engine::distributed::credit::protocol::{
    ControllerCreditCommand, WorkerGroupCreditEvent, worker_group_worker_id,
};
use aiperf_engine::distributed::credit::protocol::{
    ControllerCreditFrame, HANDLER_CREDIT_COMMAND, HANDLER_CREDIT_EVENT, RoutedCreditCommand,
    WorkerGroupCreditFrame,
};
use aiperf_engine::distributed::credit::router::{
    ControllerCreditRouter, CreditEventOutcome, IssueCredit,
};
use aiperf_engine::distributed::credit::transport::ControllerCreditDispatcher;
use aiperf_engine::distributed::credit::transport::{
    CreditCommandSink, CreditEventSource, CreditTransportError, WorkerGroupCreditClient,
    WorkerGroupEventSink,
};
use aiperf_engine::distributed::credit::velo::probe::{
    CreditEventHold, RetryTimer, Window as FlowWindow, WindowCharge as Charge, admitted_budget,
    eager_capacity, register_controller_credit_event_handler,
    register_controller_credit_event_handler_with_dispatch, submit_raw,
};
use aiperf_engine::distributed::credit::velo::{
    VeloCreditCommandSink, VeloCreditEventSource, VeloWorkerGroupCreditClient,
};
use aiperf_engine::distributed::join::{MemberId, mac::MacPurpose};
use aiperf_engine::distributed::transport::connect::{BindSpec, build_velo};
use bytes::Bytes;
use std::sync::Arc;
use velo::{PeerInfo, Velo};

/// A deterministic retry timer: each sleep pends until the test releases
/// one tick, so resend/backoff behavior is driven, never wall-clock racy.
#[derive(Clone)]
struct TestRetryTimer {
    ticks: Arc<tokio::sync::Notify>,
    requests: Arc<tokio::sync::Semaphore>,
}

impl Default for TestRetryTimer {
    fn default() -> Self {
        Self {
            ticks: Arc::new(tokio::sync::Notify::new()),
            requests: Arc::new(tokio::sync::Semaphore::new(0)),
        }
    }
}

impl TestRetryTimer {
    fn tick(&self) {
        self.ticks.notify_one();
    }

    async fn tick_when_requested(&self) {
        self.requests.acquire().await.unwrap().forget();
        self.tick();
    }
}

impl RetryTimer for TestRetryTimer {
    fn sleep(
        &self,
        _duration: std::time::Duration,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()> + Send>> {
        let timer = self.clone();
        Box::pin(async move {
            let notified = timer.ticks.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            timer.requests.add_permits(1);
            notified.await;
        })
    }
}

pub(crate) struct FixtureController {
    lane: Option<(VeloCreditCommandSink, VeloCreditEventSource)>,
}

impl FixtureController {
    pub(crate) fn take_credit_lane(
        &mut self,
    ) -> Option<(VeloCreditCommandSink, VeloCreditEventSource)> {
        self.lane.take()
    }
}

/// Real connection-attributed token/MAC carriage; full startup is tested by its owner.
pub(crate) struct CreditLaneFixture {
    pub(crate) controller: FixtureController,
    pub(crate) guard: Arc<AdmittedSessionGuard>,
    pub(crate) worker_guards: Vec<Arc<AdmittedSessionGuard>>,
    pub(crate) clients: Vec<Arc<Velo>>,
    pub(crate) lanes: Vec<VeloWorkerGroupCreditClient>,
    pub(crate) controller_peer: PeerInfo,
}

impl CreditLaneFixture {
    async fn start(worker_group_count: u32) -> Self {
        Self::start_with_trust(worker_group_count, TrustMode::Token).await
    }

    async fn start_with_trust(worker_group_count: u32, trust: TrustMode) -> Self {
        Self::start_with_grant(worker_group_count, trust, None).await
    }

    async fn start_with_grant(
        worker_group_count: u32,
        trust: TrustMode,
        grant: Option<&NegotiatedFlow>,
    ) -> Self {
        let controller_velo = build_velo(BindSpec::TcpLoopback).await.unwrap();
        Self::start_on(controller_velo, worker_group_count, trust, grant).await
    }

    pub(crate) async fn start_on(
        controller_velo: Arc<Velo>,
        worker_group_count: u32,
        trust: TrustMode,
        grant: Option<&NegotiatedFlow>,
    ) -> Self {
        Self::start_on_with_dispatch(controller_velo, worker_group_count, trust, grant, false).await
    }

    async fn start_on_with_dispatch(
        controller_velo: Arc<Velo>,
        worker_group_count: u32,
        trust: TrustMode,
        grant: Option<&NegotiatedFlow>,
        is_spawn_control: bool,
    ) -> Self {
        let controller_peer = controller_velo.messenger().peer_info();
        let guard = AdmittedSessionGuard::controller(trust, worker_group_count).unwrap();
        let source = if is_spawn_control {
            register_controller_credit_event_handler_with_dispatch(
                &controller_velo,
                Arc::clone(&guard),
                true,
            )
        } else {
            register_controller_credit_event_handler(&controller_velo, Arc::clone(&guard))
        }
        .unwrap();
        let sink =
            VeloCreditCommandSink::new_for_probe(Arc::clone(&controller_velo), Arc::clone(&guard));
        let mut clients = Vec::new();
        let mut lanes = Vec::new();
        let mut worker_guards = Vec::new();
        for group in 0..worker_group_count {
            let worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
            let worker_guard = admit_pair(
                &controller_velo,
                &worker,
                &guard,
                group,
                trust,
                grant,
                false,
            )
            .unwrap();
            lanes.push(
                VeloWorkerGroupCreditClient::bind_for_probe(
                    Arc::clone(&worker),
                    Arc::clone(&worker_guard),
                )
                .unwrap(),
            );
            worker_guards.push(worker_guard);
            clients.push(worker);
        }
        Self {
            controller: FixtureController {
                lane: Some((sink, source)),
            },
            guard,
            worker_guards,
            clients,
            lanes,
            controller_peer,
        }
    }

    async fn ship_event_body(&self, group: u32, body: Vec<u8>) {
        self.worker_guards[group as usize]
            .submit_worker(MacPurpose::CreditEvent, Bytes::from(body), |peer, bytes| {
                submit_raw(
                    &self.clients[group as usize],
                    peer,
                    HANDLER_CREDIT_EVENT,
                    bytes,
                )
            })
            .await
            .unwrap()
            .unwrap();
    }

    /// Bypass semantic identity validation, not connection admission.
    async fn ship_raw_event(&self, sender_id: u32, frame: &WorkerGroupCreditFrame) {
        let body = eager::encode_worker_group_batches(
            std::slice::from_ref(frame),
            EagerBudget::new(0, 0, 1).unwrap(),
        )
        .unwrap()
        .remove(0);
        self.ship_event_body(sender_id, body).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn cached_advertised_peer_bytes_bind_both_groups_in_both_trust_modes() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = CreditLaneFixture::start_with_trust(2, trust).await;
        let (mut sink, mut source) = fixture.controller.take_credit_lane().unwrap();
        for group in 0..2 {
            let index = group as usize;
            let advertised = fixture.clients[index].messenger().peer_info();
            for _ in 0..16 {
                assert_eq!(fixture.clients[index].messenger().peer_info(), advertised);
            }
            assert_eq!(
                fixture.guard.peer(MemberId::WorkerGroup(group)),
                Some(advertised.clone())
            );
            fixture.lanes[index].send(&connected(group)).await.unwrap();
            let event = next_event(&mut source).await;
            assert_eq!(event.worker_group_id, group);
            assert_eq!(event.event, connected(group));
            sink.send(&RoutedCreditCommand::new(
                group,
                ControllerCreditCommand::Ping { at: Tick(17) },
            ))
            .await
            .unwrap();
            let command = next_command(&mut fixture.lanes[index]).await;
            assert_eq!(command.worker_group_id, group);
            assert!(matches!(
                command.command,
                ControllerCreditCommand::Ping { at: Tick(17) }
            ));
            assert_eq!(
                fixture.guard.peer(MemberId::WorkerGroup(group)),
                Some(advertised)
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mac_credit_carriage_checks_real_connections_and_rejects_replay() {
    let mut fixture = CreditLaneFixture::start_with_trust(1, TrustMode::Mac).await;
    let (mut sink, mut source) = fixture.controller.take_credit_lane().unwrap();
    fixture.lanes[0].send(&connected(0)).await.unwrap();
    assert!(matches!(
        next_event(&mut source).await.event,
        WorkerGroupCreditEvent::Connected { .. }
    ));
    sink.send(&RoutedCreditCommand::new(
        0,
        ControllerCreditCommand::Ping { at: Tick(9) },
    ))
    .await
    .unwrap();
    assert!(matches!(
        next_command(&mut fixture.lanes[0]).await.command,
        ControllerCreditCommand::Ping { at: Tick(9) }
    ));
    let body = eager::encode_worker_group_batches(
        &[WorkerGroupCreditFrame::new(0, 1, connected(0))],
        EagerBudget::new(0, 0, 1).unwrap(),
    )
    .unwrap()
    .remove(0);
    let wire = fixture.worker_guards[0]
        .submit_worker(
            MacPurpose::CreditEvent,
            Bytes::from(body),
            |_, bytes| async move { bytes },
        )
        .await
        .unwrap();
    let mut corrupted = wire.to_vec();
    *corrupted.last_mut().unwrap() ^= 1;
    submit_raw(
        &fixture.clients[0],
        fixture.controller_peer.clone(),
        HANDLER_CREDIT_EVENT,
        Bytes::from(corrupted),
    )
    .await
    .unwrap();
    assert!(
        tokio::time::timeout(Duration::from_millis(100), source.recv())
            .await
            .is_err()
    );
    submit_raw(
        &fixture.clients[0],
        fixture.controller_peer.clone(),
        HANDLER_CREDIT_EVENT,
        wire.clone(),
    )
    .await
    .unwrap();
    assert_eq!(next_event(&mut source).await.sequence, 1);
    submit_raw(
        &fixture.clients[0],
        fixture.controller_peer.clone(),
        HANDLER_CREDIT_EVENT,
        wire,
    )
    .await
    .unwrap();
    assert!(
        tokio::time::timeout(Duration::from_millis(100), source.recv())
            .await
            .is_err()
    );
}

/// Hold the first authenticated frame while the same sender's later AMs
/// arrive: ordered dispatch keeps readiness behind Connected without a
/// startup buffer or grant; the spawned control detects overtaking.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn ordered_startup_am_dispatch_holds_readiness_behind_connected() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        for is_spawn_control in [false, true] {
            let controller = build_velo(BindSpec::TcpLoopback).await.unwrap();
            let mut fixture = CreditLaneFixture::start_on_with_dispatch(
                controller,
                1,
                trust,
                None,
                is_spawn_control,
            )
            .await;
            let (_sink, mut source) = fixture.controller.take_credit_lane().unwrap();
            let hold = CreditEventHold::default();
            source.install_event_hold_for_probe(&hold).unwrap();
            let events = [
                connected(0),
                WorkerGroupCreditEvent::Dispatchable {
                    worker: worker_group_worker_id(0),
                    dispatchable: false,
                    at: Tick(1),
                },
                WorkerGroupCreditEvent::GraphPhaseReady {
                    worker: worker_group_worker_id(0),
                    phase: 0,
                    at: Tick(2),
                },
            ];
            // Each semantic send encodes and submits its own eager AM. No
            // batching or source receive can serialize the three callbacks.
            fixture.lanes[0].send(&events[0]).await.unwrap();
            tokio::time::timeout(Duration::from_secs(5), hold.entered().notified())
                .await
                .expect("first authenticated frame entered the hold");
            fixture.lanes[0].send(&events[1]).await.unwrap();
            fixture.lanes[0].send(&events[2]).await.unwrap();
            let while_held = tokio::time::timeout(Duration::from_secs(5), source.recv()).await;
            if is_spawn_control {
                // A passing negative control: the same no-delivery oracle
                // detects actual overtaking when only dispatch is spawned.
                let first = while_held
                    .expect("Spawn must expose overtaking")
                    .expect("credit event lane")
                    .expect("overtaking event");
                let second = next_event(&mut source).await;
                let mut observed = [first, second];
                observed.sort_by_key(|frame| frame.sequence);
                for (frame, sequence) in observed.iter().zip([1_u64, 2]) {
                    assert_eq!(frame.sequence, sequence);
                    assert_eq!(frame.worker_group_id, 0);
                    assert_eq!(frame.event, events[sequence as usize]);
                }
                hold.release().notify_one();
                let connected = next_event(&mut source).await;
                assert_eq!(connected.sequence, 0);
                assert_eq!(connected.event, events[0]);
                eprintln!(
                    "STARTUP_ORDER trust={trust:?} dispatch=Spawn detected_before_connected=1,2 connected_last=0"
                );
            } else {
                assert!(
                    while_held.is_err(),
                    "ordered handler delivered past held Connected: {while_held:?}"
                );
                hold.release().notify_one();
                for (sequence, event) in events.iter().enumerate() {
                    let frame = next_event(&mut source).await;
                    assert_eq!(frame.sequence, sequence as u64);
                    assert_eq!(frame.worker_group_id, 0);
                    assert_eq!(&frame.event, event);
                }
                eprintln!(
                    "STARTUP_ORDER trust={trust:?} dispatch=Ordered held_empty=true delivered=0,1,2"
                );
            }
            assert!(
                tokio::time::timeout(Duration::from_millis(50), source.recv())
                    .await
                    .is_err(),
                "three submitted AMs must yield exactly three events"
            );
        }
    }
}

fn connected(worker_group_id: u32) -> WorkerGroupCreditEvent {
    WorkerGroupCreditEvent::Connected {
        worker: worker_group_worker_id(worker_group_id),
        worker_slots: 2,
        at: Tick(0),
    }
}

async fn next_event(source: &mut VeloCreditEventSource) -> WorkerGroupCreditFrame {
    tokio::time::timeout(Duration::from_secs(5), source.recv())
        .await
        .expect("credit event deadline")
        .expect("credit event lane")
        .expect("a credit event frame")
}

fn test_grant() -> NegotiatedFlow {
    let direction = DirectionBudget {
        ordinary: WindowBudget {
            items: 8,
            bytes: 1 << 20,
            messages: 8,
        },
        reserved: WindowBudget {
            items: 2,
            bytes: 1 << 16,
            messages: 2,
        },
        max_message_bytes: 1 << 16,
        max_batch_items: 2,
    };
    NegotiatedFlow {
        plan_digest: [7; 32],
        commands: direction,
        events: direction,
        operations: OperationBudget { ping: 2 },
    }
}

async fn wait_for_settled_window(window: FlowWindow<'_>) {
    let changes = window.changes();
    loop {
        let notified = changes.notified();
        tokio::pin!(notified);
        notified.as_mut().enable();
        assert!(
            !window.is_aborted(),
            "receipt settlement aborted the window"
        );
        if window.census().1 == 0 {
            return;
        }
        notified.await;
    }
}

/// Without an admitted grant nothing changes: sends use the bounded lane
/// alone and no conserved window is built.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn without_a_grant_no_window_is_built() {
    let mut fixture = CreditLaneFixture::start(1).await;
    let (mut sink, mut source) = fixture.controller.take_credit_lane().unwrap();
    fixture.lanes[0].send(&connected(0)).await.unwrap();
    assert!(matches!(
        next_event(&mut source).await.event,
        WorkerGroupCreditEvent::Connected { .. }
    ));
    sink.send(&RoutedCreditCommand::new(
        0,
        ControllerCreditCommand::Ping { at: Tick(9) },
    ))
    .await
    .unwrap();
    assert!(matches!(
        next_command(&mut fixture.lanes[0]).await.command,
        ControllerCreditCommand::Ping { at: Tick(9) }
    ));
    assert!(sink.command_window_census_for_probe(0).is_none());
}

/// With an admitted grant, a command's charge is held until the worker's
/// authenticated ingress-dequeue receipt settles it — the local handoff
/// alone releases nothing.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn granted_batches_settle_capacity_only_at_authenticated_ingress_dequeue() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = CreditLaneFixture::start_with_grant(1, trust, Some(&test_grant())).await;
        let (mut sink, mut source) = fixture.controller.take_credit_lane().unwrap();
        fixture.lanes[0].send(&connected(0)).await.unwrap();
        assert!(matches!(
            next_event(&mut source).await.event,
            WorkerGroupCreditEvent::Connected { .. }
        ));
        sink.send(&RoutedCreditCommand::new(
            0,
            ControllerCreditCommand::Ping { at: Tick(9) },
        ))
        .await
        .unwrap();
        let (charges, pending) = sink.command_window_census_for_probe(0).unwrap();
        assert_eq!(
            charges[0].items, 1,
            "enqueue must not release transport custody"
        );
        assert_eq!(pending, 1);
        assert!(matches!(
            next_command(&mut fixture.lanes[0]).await.command,
            ControllerCreditCommand::Ping { at: Tick(9) }
        ));
        wait_for_settled_window(sink.command_window_for_probe(0).unwrap()).await;
    }
}

/// An ingress drop reports Aborted and never replenishes the charge: the
/// window poisons and later sends fail closed.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_aborted_ingress_receipt_poisons_the_window_without_replenishing() {
    let mut fixture =
        CreditLaneFixture::start_with_grant(1, TrustMode::Token, Some(&test_grant())).await;
    let (mut sink, mut source) = fixture.controller.take_credit_lane().unwrap();
    fixture.lanes[0].send(&connected(0)).await.unwrap();
    assert!(matches!(
        next_event(&mut source).await.event,
        WorkerGroupCreditEvent::Connected { .. }
    ));
    sink.send(&RoutedCreditCommand::new(
        0,
        ControllerCreditCommand::Ping { at: Tick(1) },
    ))
    .await
    .unwrap();
    // The command is unread, whether already queued or still forwarding.
    // Closing its lane must abort ownership, never acknowledge consumption.
    drop(fixture.lanes.remove(0));
    sink.command_window_for_probe(0)
        .unwrap()
        .wait_for_abort()
        .await;
    assert!(
        sink.send(&RoutedCreditCommand::new(
            0,
            ControllerCreditCommand::Ping { at: Tick(2) },
        ))
        .await
        .is_err(),
        "an aborted receipt must poison subsequent sends"
    );
}

/// A granted per-message item cap splits one burst instead of rejecting it:
/// three ordinary commands under a two-item grant cross as a 2+1 split with
/// contiguous sequences, each charge settling at the worker's authenticated
/// ingress-dequeue receipt.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_granted_item_cap_splits_batches_instead_of_poisoning() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let grant = NegotiatedFlow {
            commands: DirectionBudget {
                ordinary: WindowBudget {
                    items: 2,
                    bytes: 1 << 20,
                    messages: 4,
                },
                ..test_grant().commands
            },
            ..test_grant()
        };
        let mut fixture = CreditLaneFixture::start_with_grant(1, trust, Some(&grant)).await;
        let (mut sink, mut source) = fixture.controller.take_credit_lane().unwrap();
        fixture.lanes[0].send(&connected(0)).await.unwrap();
        assert!(matches!(
            next_event(&mut source).await.event,
            WorkerGroupCreditEvent::Connected { .. }
        ));
        let commands = [
            RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(1) }),
            RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(2) }),
            RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(3) }),
        ];
        let frames = send_and_drain_commands(&mut sink, &mut fixture.lanes[0], &commands).await;
        for (sequence, command) in (0..3).zip(frames) {
            assert_eq!(
                command.sequence, sequence,
                "contiguous across the split batches"
            );
        }
        wait_for_settled_window(sink.command_window_for_probe(0).unwrap()).await;
    }
}

/// One sequenced Grant transfers multiple authority items. Its receipt
/// releases the original weight once, not the number of wire frames.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_grant_keeps_frame_identity_distinct_from_authority_weight() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let grant = NegotiatedFlow {
            commands: DirectionBudget {
                ordinary: WindowBudget {
                    items: 2,
                    ..test_grant().commands.ordinary
                },
                ..test_grant().commands
            },
            ..test_grant()
        };
        let mut fixture = CreditLaneFixture::start_with_grant(1, trust, Some(&grant)).await;
        let (mut sink, _) = fixture.controller.take_credit_lane().unwrap();
        let timer = TestRetryTimer::default();
        sink.set_retry_timer_for_probe(Arc::new(timer.clone()));
        fixture.lanes[0]
            .dropped_receipts_for_probe()
            .store(usize::MAX, std::sync::atomic::Ordering::SeqCst);
        let command = ControllerCreditCommand::Grant {
            lease: aiperf_engine::distributed::credit::lease::LeaseId {
                epoch: 0,
                member: 0,
                ordinal: 1,
            },
            phase: 0,
            expires_in_ns: None,
            concurrency_cap: 1,
            prefill_budget: None,
            max_retained_bytes: 1 << 20,
            records: (0..2)
                .map(
                    |id| aiperf_engine::distributed::credit::protocol::CreditDispatch {
                        execution_phase: 0,
                        profiling: true,
                        cache_bust: None,
                        credit: aiperf_workloads::routing::ids::CreditId(id),
                        x_correlation_id: CorrelationId::from(format!("grant-{id}").as_str()),
                        parent_correlation_id: None,
                        conversation_index: id,
                        turn_index: 0,
                        is_final_turn: true,
                        has_forks: false,
                        dispatch_ordinal: id,
                        phase_credit_index: id,
                        dispatched_at: Tick(0),
                        dispatched_utc_ns: None,
                        agentic: None,
                        graph_loop: None,
                    },
                )
                .collect(),
        };
        sink.send(&RoutedCreditCommand::new(0, command.clone()))
            .await
            .expect("two authority items fit");
        let frame = next_command(&mut fixture.lanes[0]).await;
        assert_eq!(frame.sequence, 0);
        assert_eq!(frame.command, command);
        let (charges, pending) = sink.command_window_census_for_probe(0).unwrap();
        assert_eq!(charges[0].items, 2);
        assert_eq!(pending, 1);
        fixture.lanes[0]
            .dropped_receipts_for_probe()
            .store(0, std::sync::atomic::Ordering::SeqCst);
        let window = sink.command_window_for_probe(0).unwrap();
        let settled = wait_for_settled_window(window);
        tokio::pin!(settled);
        loop {
            tokio::select! {
                biased;
                () = &mut settled => break,
                () = timer.tick_when_requested() => {},
            }
        }
        assert_eq!(window.census().0[0].items, 0);
    }
}

/// A receipt lost on the wire is repaired by the sender's resend ticker:
/// the batch is re-sent under a fresh MAC seal with identical content, the
/// receiver's gate re-answers from the settled identity, and the window
/// drains — no lifetime cap, no false terminal.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lost_receipt_is_repaired_by_the_bounded_resend() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = CreditLaneFixture::start_with_grant(1, trust, Some(&test_grant())).await;
        // The resend ticker under test drives the injected timer, not
        // wall-clock sleeps.
        let timer = TestRetryTimer::default();
        let (mut sink, mut source) = fixture.controller.take_credit_lane().unwrap();
        sink.set_retry_timer_for_probe(Arc::new(timer.clone()));
        fixture.lanes[0].send(&connected(0)).await.unwrap();
        assert!(matches!(
            next_event(&mut source).await.event,
            WorkerGroupCreditEvent::Connected { .. }
        ));
        // The Connected's own receipt settles first; only then arm the
        // loss hook, so the dropped receipt is the command batch's.
        wait_for_settled_window(fixture.lanes[0].event_window_for_probe().unwrap()).await;
        // The first receipt emission after this is lost on the wire.
        fixture.lanes[0]
            .dropped_receipts_for_probe()
            .store(1, std::sync::atomic::Ordering::SeqCst);
        sink.send(&RoutedCreditCommand::new(
            0,
            ControllerCreditCommand::Ping { at: Tick(9) },
        ))
        .await
        .unwrap();
        assert!(matches!(
            next_command(&mut fixture.lanes[0]).await.command,
            ControllerCreditCommand::Ping { .. }
        ));
        // One deterministic ticker cycle fires the parked resend; the
        // re-answer then settles the window on real time.
        timer.tick();
        // The command window drains only once the resend's re-answer settles it.
        wait_for_settled_window(sink.command_window_for_probe(0).unwrap()).await;
    }
}

/// A fresh same-session successor inherits the pending batch's resend and
/// receipt ownership. Admission authenticates its fresh `PeerInfo`; the
/// existing window settles the receipt without retaining the fenced peer or
/// resetting charges.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_successor_receipt_settles_the_predecessors_pending_batch() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = CreditLaneFixture::start_with_grant(1, trust, Some(&test_grant())).await;
        let timer = TestRetryTimer::default();
        let (mut sink, _source) = fixture.controller.take_credit_lane().unwrap();
        sink.set_retry_timer_for_probe(Arc::new(timer.clone()));
        // Settle an earlier batch first so the pending successor replay is
        // nonzero and the authenticated resume base advances past it.
        sink.send(&RoutedCreditCommand::new(
            0,
            ControllerCreditCommand::Ping { at: Tick(8) },
        ))
        .await
        .unwrap();
        let settled = next_command(&mut fixture.lanes[0]).await;
        assert_eq!(settled.sequence, 0);
        wait_for_settled_window(sink.command_window_for_probe(0).unwrap()).await;
        fixture.lanes[0]
            .dropped_receipts_for_probe()
            .store(1, std::sync::atomic::Ordering::SeqCst);
        sink.send(&RoutedCreditCommand::new(
            0,
            ControllerCreditCommand::Ping { at: Tick(9) },
        ))
        .await
        .unwrap();
        let original = next_command(&mut fixture.lanes[0]).await;
        assert_eq!(original.sequence, 1);
        assert_eq!(
            sink.command_window_census_for_probe(0).unwrap().1,
            1,
            "the dropped predecessor receipt leaves the nonzero batch pending"
        );

        let controller = Arc::clone(sink.velo());
        let successor = build_velo(BindSpec::TcpLoopback).await.unwrap();
        let successor_guard = admit_pair(
            controller.as_ref(),
            &successor,
            &fixture.guard,
            0,
            trust,
            Some(&test_grant()),
            true,
        )
        .unwrap();
        let mut successor_lane =
            VeloWorkerGroupCreditClient::bind_for_probe(Arc::clone(&successor), successor_guard)
                .unwrap();
        let admitted = fixture.guard.peer(MemberId::WorkerGroup(0)).unwrap();
        assert_eq!(admitted.instance_id(), successor.instance_id());
        assert_ne!(admitted.instance_id(), fixture.clients[0].instance_id());

        // The successor starts at the authenticated high-water of two. The
        // retained sequence-one batch must replay for actual dequeue, not be
        // rejected as a gap or blindly acknowledged as predecessor-delivered.
        timer.tick();
        let resent = next_command(&mut successor_lane).await;
        assert_eq!(resent.sequence, 1);
        assert_eq!(resent.command, original.command);
        tokio::time::timeout(
            Duration::from_secs(5),
            wait_for_settled_window(sink.command_window_for_probe(0).unwrap()),
        )
        .await
        .expect("the authenticated successor receipt must settle the pending batch");
    }
}

/// The recycling counterexample as a live run: a four-batch burst where the
/// FIRST batch's receipt is lost, later batches settle around it, and the
/// resend of the still-pending first batch is re-answered from its own
/// identity — no retained-history assumption can strand it.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_lost_first_receipt_recycles_later_batches_without_stranding() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let grant = NegotiatedFlow {
            commands: DirectionBudget {
                ordinary: WindowBudget {
                    items: 4,
                    bytes: 1 << 20,
                    messages: 2,
                },
                ..test_grant().commands
            },
            ..test_grant()
        };
        let mut fixture = CreditLaneFixture::start_with_grant(1, trust, Some(&grant)).await;
        // The resend ticker under test drives the injected timer, not
        // wall-clock sleeps.
        let timer = TestRetryTimer::default();
        let (mut sink, mut source) = fixture.controller.take_credit_lane().unwrap();
        sink.set_retry_timer_for_probe(Arc::new(timer.clone()));
        fixture.lanes[0].send(&connected(0)).await.unwrap();
        assert!(matches!(
            next_event(&mut source).await.event,
            WorkerGroupCreditEvent::Connected { .. }
        ));
        // The Connected's own receipt settles first; only then arm the
        // loss hook, so the dropped receipt is the first command batch's.
        wait_for_settled_window(fixture.lanes[0].event_window_for_probe().unwrap()).await;
        fixture.lanes[0]
            .dropped_receipts_for_probe()
            .store(1, std::sync::atomic::Ordering::SeqCst);
        // One item per batch: four batches, two pending at most.
        sink.send_batch(&[
            RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(1) }),
            RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(2) }),
            RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(3) }),
            RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(4) }),
        ])
        .await
        .unwrap();
        for sequence in 0..4 {
            let command = next_command(&mut fixture.lanes[0]).await;
            assert_eq!(command.sequence, sequence, "in order, never re-forwarded");
        }
        // One deterministic ticker cycle fires the parked resend of the
        // first batch; the re-answer then settles it.
        timer.tick();
        wait_for_settled_window(sink.command_window_for_probe(0).unwrap()).await;
    }
}

/// The custody-holding reserve-wait loop is the repair of record while the
/// producer is blocked: TWO consecutive receipt losses for the same batch
/// (the original emission and the first re-answer) are each re-sent and
/// re-asked until one lands, the full ordinary window frees, and the
/// reserved cancel queued behind it still flows in admitted order. The
/// idle ticker cannot hold the custody the producer holds, so without this
/// loop the second loss would strand the window permanently.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_full_window_reserve_wait_resend_survives_repeated_receipt_loss() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let grant = NegotiatedFlow {
            commands: DirectionBudget {
                // One ping per batch and a one-message ordinary window: the
                // second ping's reserve parks behind the first's receipt.
                ordinary: WindowBudget {
                    items: 1,
                    bytes: 1 << 20,
                    messages: 1,
                },
                max_batch_items: 1,
                ..test_grant().commands
            },
            ..test_grant()
        };
        let mut fixture = CreditLaneFixture::start_with_grant(1, trust, Some(&grant)).await;
        // The reserve-wait resend loop under test drives the injected
        // timer, not wall-clock sleeps.
        let timer = TestRetryTimer::default();
        let (mut sink, mut source) = fixture.controller.take_credit_lane().unwrap();
        sink.set_retry_timer_for_probe(Arc::new(timer.clone()));
        fixture.lanes[0].send(&connected(0)).await.unwrap();
        assert!(matches!(
            next_event(&mut source).await.event,
            WorkerGroupCreditEvent::Connected { .. }
        ));
        // The Connected's own receipt settles first; only then arm the
        // loss hook, so the dropped receipts are the first batch's.
        wait_for_settled_window(fixture.lanes[0].event_window_for_probe().unwrap()).await;
        // Drop the original receipt AND the first re-answer: the blocked
        // producer's reserve-wait loop must re-ask more than once.
        fixture.lanes[0]
            .dropped_receipts_for_probe()
            .store(2, std::sync::atomic::Ordering::SeqCst);
        // The producer's resend-loop sleeps pend on the injected timer;
        // drive ticks from a side task while send_batch holds custody.
        let driver = {
            let timer = timer.clone();
            tokio::spawn(async move {
                loop {
                    timer.tick_when_requested().await;
                }
            })
        };
        let commands = [
            RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(1) }),
            RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(2) }),
            RoutedCreditCommand::new(
                0,
                ControllerCreditCommand::Cancel {
                    credits: vec![],
                    at: Tick(3),
                },
            ),
        ];
        let mut frames = send_and_drain_commands(&mut sink, &mut fixture.lanes[0], &commands)
            .await
            .into_iter();
        driver.abort();
        assert!(driver.await.unwrap_err().is_cancelled());
        // In order, exactly once each: the resends were duplicates the
        // gate dropped or re-answered, never re-forwarded.
        for sequence in 0..2 {
            let command = frames.next().unwrap();
            assert_eq!(command.sequence, sequence);
            assert!(matches!(
                command.command,
                ControllerCreditCommand::Ping { .. }
            ));
        }
        let cancel = frames.next().unwrap();
        assert_eq!(cancel.sequence, 2, "admitted order is preserved");
        assert!(matches!(
            cancel.command,
            ControllerCreditCommand::Cancel { .. }
        ));
        // The command window drains once the surviving re-answer lands.
        wait_for_settled_window(sink.command_window_for_probe(0).unwrap()).await;
    }
}

/// A reserved cancel behind a full ordinary window is not stranded by
/// unadmitted pending work: admitted order is preserved, and the cancel
/// flows as soon as the earlier batch's receipt does.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_reserved_cancel_follows_admitted_order_without_stranding() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let grant = NegotiatedFlow {
            commands: DirectionBudget {
                // One ping per batch and a one-message ordinary window: the
                // second ping's reserve parks behind the first's receipt,
                // and the reserved cancel must follow the admitted order —
                // never strand behind it.
                ordinary: WindowBudget {
                    items: 1,
                    bytes: 1 << 20,
                    messages: 1,
                },
                max_batch_items: 1,
                ..test_grant().commands
            },
            ..test_grant()
        };
        let mut fixture = CreditLaneFixture::start_with_grant(1, trust, Some(&grant)).await;
        let (mut sink, mut source) = fixture.controller.take_credit_lane().unwrap();
        fixture.lanes[0].send(&connected(0)).await.unwrap();
        assert!(matches!(
            next_event(&mut source).await.event,
            WorkerGroupCreditEvent::Connected { .. }
        ));
        let commands = [
            RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(1) }),
            RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(2) }),
            RoutedCreditCommand::new(
                0,
                ControllerCreditCommand::Cancel {
                    credits: vec![],
                    at: Tick(3),
                },
            ),
        ];
        let mut frames = send_and_drain_commands(&mut sink, &mut fixture.lanes[0], &commands)
            .await
            .into_iter();
        for sequence in 0..2 {
            let command = frames.next().unwrap();
            assert_eq!(command.sequence, sequence);
            assert!(matches!(
                command.command,
                ControllerCreditCommand::Ping { .. }
            ));
        }
        let cancel = frames.next().unwrap();
        assert_eq!(cancel.sequence, 2, "admitted order is preserved");
        assert!(matches!(
            cancel.command,
            ControllerCreditCommand::Cancel { .. }
        ));
    }
}

/// A granted sealed-message byte cap tightens the encoding budget so a
/// burst splits per message; a single command that can never fit refuses
/// BEFORE any sequence commits, so the direction is not poisoned and the
/// next valid send continues the sequence.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_granted_sealed_byte_cap_splits_and_an_unsplittable_send_does_not_poison() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        // Size one sealed Ping batch under this trust mode's exact framing.
        let probe = AdmittedSessionGuard::controller(trust, 1).unwrap();
        let ping_frame =
            ControllerCreditFrame::new(0, 0, ControllerCreditCommand::Ping { at: Tick(1) });
        let ping_batch_len =
            eager::encode_controller_batches(&[ping_frame], EagerBudget::new(0, 0, 1).unwrap())
                .unwrap()
                .remove(0)
                .len();
        let sealed_ping = (ping_batch_len + probe.framing_overhead()) as u32;
        let direction = DirectionBudget {
            ordinary: WindowBudget {
                items: 4,
                bytes: 4 * u64::from(sealed_ping),
                messages: 4,
            },
            reserved: WindowBudget {
                items: 4,
                bytes: 4 * u64::from(sealed_ping),
                messages: 2,
            },
            max_message_bytes: sealed_ping,
            max_batch_items: 4,
        };
        let grant = NegotiatedFlow {
            commands: direction,
            // Connected uses the independently admitted event budget;
            // only commands have a Ping-sized ceiling in this test.
            ..test_grant()
        };
        let mut fixture = CreditLaneFixture::start_with_grant(1, trust, Some(&grant)).await;
        let (mut sink, mut source) = fixture.controller.take_credit_lane().unwrap();
        fixture.lanes[0].send(&connected(0)).await.unwrap();
        assert!(matches!(
            next_event(&mut source).await.event,
            WorkerGroupCreditEvent::Connected { .. }
        ));
        sink.send_batch(&[
            RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(1) }),
            RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(2) }),
            RoutedCreditCommand::new(0, ControllerCreditCommand::Ping { at: Tick(3) }),
        ])
        .await
        .expect("each command exceeds no limit only after the byte-cap split");
        for sequence in 0..3 {
            let command = next_command(&mut fixture.lanes[0]).await;
            assert_eq!(command.sequence, sequence, "one message per sealed ping");
        }
        // A single command whose encoded size exceeds the granted sealed
        // message cap cannot split: it must refuse before any sequence
        // commits...
        let oversized = ControllerCreditCommand::Credit(Box::new(
            aiperf_engine::distributed::credit::protocol::CreditDispatch {
                execution_phase: 0,
                profiling: true,
                cache_bust: None,
                credit: aiperf_workloads::routing::ids::CreditId(3),
                x_correlation_id: CorrelationId::from("x".repeat(1 << 18).as_str()),
                parent_correlation_id: None,
                conversation_index: 0,
                turn_index: 0,
                is_final_turn: true,
                has_forks: false,
                dispatch_ordinal: 3,
                phase_credit_index: 3,
                dispatched_at: Tick(9),
                dispatched_utc_ns: None,
                agentic: None,
                graph_loop: None,
            },
        ));
        let error = sink
            .send(&RoutedCreditCommand::new(0, oversized))
            .await
            .expect_err("an unsplittable command must refuse");
        assert!(
            error.to_string().contains("eager payload budget"),
            "the refusal names the byte budget, not a poisoned lane: {error}"
        );
        // ... and the direction is not poisoned: the next valid send
        // continues the sequence instead of failing on an unresolved
        // submission.
        sink.send(&RoutedCreditCommand::new(
            0,
            ControllerCreditCommand::Ping { at: Tick(4) },
        ))
        .await
        .expect("a clean refusal leaves the direction usable");
        let command = next_command(&mut fixture.lanes[0]).await;
        assert_eq!(command.sequence, 3, "no sequence was consumed or reused");
    }
}

/// A command that fits the raw eager ceiling but exceeds the GRANT's sealed
/// message cap is refused by the folded budget before any sequence commits:
/// the granted ceiling, not the transport's, is the binding one. The window
/// was initialized but never charged, and the direction stays usable.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_command_over_the_grant_sealed_ceiling_but_under_raw_eager_refuses_cleanly() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        // 64 KiB grant ceiling: a Ping batch fits; a ~96 KiB correlation id
        // exceeds the grant while staying under the raw 240 KiB eager
        // ceiling, isolating the grant fold from the transport limit.
        let direction = DirectionBudget {
            ordinary: WindowBudget {
                items: 4,
                bytes: 4 << 16,
                messages: 4,
            },
            reserved: WindowBudget {
                items: 4,
                bytes: 2 << 16,
                messages: 2,
            },
            max_message_bytes: 1 << 16,
            max_batch_items: 4,
        };
        let grant = NegotiatedFlow {
            commands: direction,
            events: direction,
            ..test_grant()
        };
        let mut fixture = CreditLaneFixture::start_with_grant(1, trust, Some(&grant)).await;
        let (mut sink, mut source) = fixture.controller.take_credit_lane().unwrap();
        fixture.lanes[0].send(&connected(0)).await.unwrap();
        assert!(matches!(
            next_event(&mut source).await.event,
            WorkerGroupCreditEvent::Connected { .. }
        ));
        let oversized = ControllerCreditCommand::Credit(Box::new(
            aiperf_engine::distributed::credit::protocol::CreditDispatch {
                execution_phase: 0,
                profiling: true,
                cache_bust: None,
                credit: aiperf_workloads::routing::ids::CreditId(0),
                x_correlation_id: CorrelationId::from("x".repeat(96 * 1024).as_str()),
                parent_correlation_id: None,
                conversation_index: 0,
                turn_index: 0,
                is_final_turn: true,
                has_forks: false,
                dispatch_ordinal: 0,
                phase_credit_index: 0,
                dispatched_at: Tick(9),
                dispatched_utc_ns: None,
                agentic: None,
                graph_loop: None,
            },
        ));
        let error = sink
            .send(&RoutedCreditCommand::new(0, oversized))
            .await
            .expect_err("over the granted sealed ceiling, under raw eager: must refuse");
        assert!(
            error.to_string().contains("eager payload budget"),
            "the refusal names the folded budget, not a poisoned lane: {error}"
        );
        assert_eq!(
            sink.command_window_census_for_probe(0),
            Some(([Charge::default(), Charge::default()], 0)),
            "a clean refusal charges nothing"
        );
        sink.send(&RoutedCreditCommand::new(
            0,
            ControllerCreditCommand::Ping { at: Tick(4) },
        ))
        .await
        .expect("a clean refusal leaves the direction usable");
        let command = next_command(&mut fixture.lanes[0]).await;
        assert_eq!(command.sequence, 0, "no sequence was consumed or reused");
    }
}

/// The Events direction honors its own granted item cap: three lossless
/// terminal events from the worker cross as a 2+1 split, in order.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn granted_event_batches_split_under_the_item_cap() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let grant = NegotiatedFlow {
            events: DirectionBudget {
                ordinary: WindowBudget {
                    items: 2,
                    bytes: 1 << 20,
                    messages: 4,
                },
                ..test_grant().events
            },
            ..test_grant()
        };
        let mut fixture = CreditLaneFixture::start_with_grant(1, trust, Some(&grant)).await;
        let (_sink, mut source) = fixture.controller.take_credit_lane().unwrap();
        let events = [0, 1, 2].map(|credit| returned_frame(credit).event);
        tokio::time::timeout(Duration::from_secs(10), async {
            let send = fixture.lanes[0].send_batch(&events);
            let receive = async {
                for sequence in 0..3 {
                    let frame = next_event(&mut source).await;
                    assert_eq!(frame.sequence, sequence, "contiguous across the split");
                    assert!(
                        matches!(frame.event, WorkerGroupCreditEvent::Return(_)),
                        "every lossless event arrives"
                    );
                }
            };
            let (sent, ()) = tokio::join!(send, receive);
            sent.expect("a burst over the granted item cap splits instead of refusing");
        })
        .await
        .expect("the producer and actual event consumer progress across the finite window");
    }
}

fn returned_frame(credit: u64) -> WorkerGroupCreditFrame {
    WorkerGroupCreditFrame::new(
        0,
        credit,
        WorkerGroupCreditEvent::Return(CreditReturnEvent {
            worker: worker_group_worker_id(0),
            credit: aiperf_workloads::routing::ids::CreditId(credit),
            kind: CreditReturnKind::Normal,
            at: Tick(credit),
            context_overflow: false,
            completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
            end_conversation_on_truncation: false,
        }),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn heartbeat_flood_has_one_latest_slot_and_preserves_lossless_event_order() {
    use aiperf_workloads::routing::events::CreditHeartbeatEvent;
    use aiperf_workloads::routing::ids::CreditId;
    let mut fixture = CreditLaneFixture::start(1).await;
    let (_sink, mut source) = fixture.controller.take_credit_lane().unwrap();
    let worker = worker_group_worker_id(0);
    let mut events = (0..512)
        .map(|index| {
            WorkerGroupCreditEvent::Heartbeat(CreditHeartbeatEvent {
                worker: worker.clone(),
                credit: CreditId(index),
                at: Tick(index),
            })
        })
        .collect::<Vec<_>>();
    let lossless = vec![
        connected(0),
        WorkerGroupCreditEvent::FirstToken(CreditHeartbeatEvent {
            worker: worker.clone(),
            credit: CreditId(9),
            at: Tick(513),
        }),
        WorkerGroupCreditEvent::Return(CreditReturnEvent {
            worker: worker.clone(),
            credit: CreditId(9),
            kind: CreditReturnKind::Normal,
            at: Tick(514),
            context_overflow: false,
            completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
            end_conversation_on_truncation: false,
        }),
        adaptive_samples(0),
        WorkerGroupCreditEvent::GraphWindowFlushed {
            worker,
            phase: 7,
            at: Tick(515),
        },
    ];
    events.extend(lossless.clone());
    let budget = admitted_budget(
        &fixture.clients[0],
        &fixture.worker_guards[0],
        &fixture.controller_peer,
        HANDLER_CREDIT_EVENT,
        None,
    )
    .unwrap();
    let frames = events
        .iter()
        .enumerate()
        .map(|(sequence, event)| WorkerGroupCreditFrame::new(0, sequence as u64, event.clone()))
        .collect::<Vec<_>>();
    assert_eq!(
        eager::encode_worker_group_batches(&frames, budget)
            .unwrap()
            .len(),
        1
    );
    fixture.lanes[0].send_batch(&events).await.unwrap();
    // Submission only admits the send locally. Wait for its first lossless
    // member: ingress publishes every heartbeat in this one eager batch
    // before forwarding that member. A heartbeat consumer polling earlier
    // could legitimately observe an intermediate latest value.
    let first = tokio::time::timeout(Duration::from_secs(5), source.recv_lossless_for_probe())
        .await
        .expect("lossless acceptance deadline")
        .expect("credit event lane")
        .expect("valid first lossless frame");
    assert_eq!(first.event, lossless[0]);
    let mut observed = vec![first.event];
    let mut heartbeats = 0;
    for _ in 0..lossless.len() {
        let frame = next_event(&mut source).await;
        if matches!(frame.event, WorkerGroupCreditEvent::Heartbeat(_)) {
            assert_eq!(frame.sequence, 511);
            heartbeats += 1;
        } else {
            observed.push(frame.event);
        }
    }
    assert_eq!(heartbeats, 1);
    assert_eq!(observed, lossless);
    assert!(
        tokio::time::timeout(Duration::from_millis(100), source.recv())
            .await
            .is_err()
    );
}

/// The whole lane over two real Velo instances: the worker group reports
/// its lane up, the controller's router places a credit and the command
/// crosses to that group, and the group's terminal return crosses back and
/// settles it. Both directions use real connection-attributed admission.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_credit_and_its_return_cross_real_velo_in_both_directions() {
    let mut fixture = CreditLaneFixture::start(1).await;
    let (sink, mut source) = fixture
        .controller
        .take_credit_lane()
        .expect("the controller's one credit lane");
    assert!(
        fixture.controller.take_credit_lane().is_none(),
        "the merged inbound half must not be handed out twice"
    );

    fixture.lanes[0]
        .send(&connected(0))
        .await
        .expect("report the lane up");
    let registered = next_event(&mut source).await;
    let mut router =
        ControllerCreditRouter::new(1, std::rc::Rc::new(aiperf_core::clock::SimClock::new()));
    assert_eq!(
        router.apply_event(&registered).expect("registers"),
        CreditEventOutcome::Registered
    );

    let mut dispatcher = ControllerCreditDispatcher::new(router, sink);
    assert_eq!(
        dispatcher
            .issue(&IssueCredit {
                cache_bust: None,
                x_correlation_id: CorrelationId::from("session-a"),
                parent_correlation_id: None,
                conversation_index: 3,
                turn_index: 0,
                is_final_turn: true,
                has_forks: false,
                dispatch_ordinal: 0,
                phase_credit_index: 0,
                no_request: false,
                agentic: None,
                graph_loop: None,
            })
            .await
            .expect("issues")
            .expect("dispatched")
            .worker_group_id,
        0
    );

    let command = tokio::time::timeout(Duration::from_secs(5), fixture.lanes[0].recv())
        .await
        .expect("credit command deadline")
        .expect("credit command lane")
        .expect("a credit command frame");
    assert_eq!(command.worker_group_id, 0);
    let credit = match &command.command {
        ControllerCreditCommand::Credit(dispatch) => {
            assert_eq!(dispatch.x_correlation_id.as_str(), "session-a");
            assert_eq!(dispatch.conversation_index, 3);
            dispatch.credit
        }
        other => panic!("expected a credit dispatch, got {other:?}"),
    };
    assert_eq!(
        dispatcher.router().active_credits(0).expect("registered"),
        1
    );

    fixture.lanes[0]
        .send(&WorkerGroupCreditEvent::Return(CreditReturnEvent {
            worker: worker_group_worker_id(0),
            credit,
            kind: CreditReturnKind::Normal,
            at: Tick(1),
            context_overflow: false,
            completion_error: aiperf_workloads::routing::events::CompletionEvidence::Unreported,
            end_conversation_on_truncation: false,
        }))
        .await
        .expect("return the credit");
    let returned = next_event(&mut source).await;
    assert_eq!(
        dispatcher.apply_event(&returned).expect("applies"),
        CreditEventOutcome::Settled {
            kind: CreditReturnKind::Normal
        }
    );
    assert_eq!(
        dispatcher.router().active_credits(0).expect("registered"),
        0
    );
}

/// Event traffic from another instance cannot replace an admitted process route.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn an_unadmitted_second_instance_cannot_replace_the_committed_credit_route() {
    let mut fixture = CreditLaneFixture::start(1).await;
    let (mut sink, mut source) = fixture.controller.take_credit_lane().unwrap();
    let rogue = build_velo(BindSpec::TcpLoopback).await.unwrap();
    rogue
        .register_peer(fixture.controller_peer.clone())
        .unwrap();
    assert_ne!(
        rogue.messenger().peer_info().instance_id(),
        fixture.clients[0].messenger().peer_info().instance_id()
    );
    let frame = WorkerGroupCreditFrame::new(0, 0, connected(0));
    let body = eager::encode_worker_group_batches(&[frame], EagerBudget::new(0, 0, 1).unwrap())
        .unwrap()
        .remove(0);
    submit_raw(
        &rogue,
        fixture.controller_peer.clone(),
        HANDLER_CREDIT_EVENT,
        Bytes::from(body),
    )
    .await
    .unwrap();
    assert!(
        tokio::time::timeout(Duration::from_millis(250), source.recv())
            .await
            .is_err()
    );
    sink.send(&RoutedCreditCommand::new(
        0,
        ControllerCreditCommand::Ping { at: Tick(1) },
    ))
    .await
    .unwrap();
    assert!(matches!(
        next_command(&mut fixture.lanes[0]).await.command,
        ControllerCreditCommand::Ping { at: Tick(1) }
    ));
    assert_eq!(
        fixture.guard.peer(MemberId::WorkerGroup(0)).unwrap(),
        fixture.clients[0].messenger().peer_info()
    );
}

/// The frame's claimed worker group is checked against the *authenticated*
/// sender, not just against the identity embedded in the payload. A
/// admitted connection cannot use a payload to drain another group's credits.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_registered_group_cannot_report_a_credit_event_for_another_group() {
    let mut fixture = CreditLaneFixture::start(2).await;
    let (_sink, mut source) = fixture.controller.take_credit_lane().expect("credit lane");

    // Group 0's actual connection carries an internally valid group 1 frame.
    fixture
        .ship_raw_event(
            0,
            &WorkerGroupCreditFrame::new(
                1,
                0,
                WorkerGroupCreditEvent::Dispatchable {
                    worker: worker_group_worker_id(1),
                    dispatchable: false,
                    at: Tick(0),
                },
            ),
        )
        .await;
    // A legitimate event from group 1, shipped after the spoof, is the
    // ordering barrier: if it arrives first, the spoof was refused.
    fixture.lanes[1]
        .send(&connected(1))
        .await
        .expect("report the lane up");

    let delivered = next_event(&mut source).await;
    assert_eq!(delivered.worker_group_id, 1);
    assert!(
        matches!(delivered.event, WorkerGroupCreditEvent::Connected { .. }),
        "the spoofed frame was delivered ahead of the legitimate one"
    );
    // Two sealed frames were shipped and exactly one was delivered; the
    // spoof is not merely late.
    assert!(
        tokio::time::timeout(Duration::from_millis(250), source.recv())
            .await
            .is_err(),
        "the spoofed frame was delivered after the legitimate one"
    );
}

/// Defence in depth on the receiving side: a command is refused by a group
/// it was not addressed to even if it is delivered there, so a
/// misaddressed push cannot make a group execute another group's credit.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_command_addressed_to_another_group_is_refused_by_the_receiver() {
    let mut fixture = CreditLaneFixture::start(2).await;
    let (sink, mut source) = fixture.controller.take_credit_lane().expect("credit lane");

    // Group 0 reports through its already committed route; this event
    // cannot create or replace a peer.
    fixture.lanes[0]
        .send(&connected(0))
        .await
        .expect("report the lane up");
    assert_eq!(next_event(&mut source).await.worker_group_id, 0);

    // Sealed for group 1 but pushed at group 0's instance.
    let frame = ControllerCreditFrame::new(1, 0, ControllerCreditCommand::Ping { at: Tick(0) });
    let body = eager::encode_controller_batches(&[frame], EagerBudget::new(0, 0, 1).unwrap())
        .unwrap()
        .remove(0);
    let sealed = body;
    let victim = fixture.clients[0].messenger().peer_info().instance_id();
    sink.velo()
        .am_send(HANDLER_CREDIT_COMMAND)
        .expect("am_send builder")
        .raw_payload(Bytes::from(sealed))
        .instance(victim)
        .send()
        .await
        .expect("ships");

    assert!(
        tokio::time::timeout(Duration::from_millis(250), fixture.lanes[0].recv())
            .await
            .is_err(),
        "a command sealed for another worker group reached this one's lane"
    );

    // The same lane, same route, correctly addressed: proves the refusal
    // above was the identity check rather than a lane that never worked.
    let mut sink = sink;
    sink.send(&RoutedCreditCommand::new(
        0,
        ControllerCreditCommand::Ping { at: Tick(1) },
    ))
    .await
    .expect("ship a correctly addressed command");
    let delivered = tokio::time::timeout(Duration::from_secs(5), fixture.lanes[0].recv())
        .await
        .expect("credit command deadline")
        .expect("credit command lane")
        .expect("a credit command frame");
    assert_eq!(delivered.worker_group_id, 0);
    assert!(matches!(
        delivered.command,
        ControllerCreditCommand::Ping { .. }
    ));
}

/// Drive the real consumer while a producer crosses a finite window. A
/// sequential send-then-drain fixture cannot replenish dequeue ownership.
async fn send_and_drain_commands(
    sink: &mut VeloCreditCommandSink,
    lane: &mut VeloWorkerGroupCreditClient,
    commands: &[RoutedCreditCommand],
) -> Vec<ControllerCreditFrame> {
    tokio::time::timeout(Duration::from_secs(10), async {
        let receive = async {
            let mut frames = Vec::new();
            for _ in 0..commands.len() {
                frames.push(next_command(lane).await);
            }
            frames
        };
        let (sent, frames) = tokio::join!(sink.send_batch(commands), receive);
        sent.expect("finite window progresses with its real consumer");
        frames
    })
    .await
    .expect("send and dequeue deadline")
}

pub(crate) async fn next_command(lane: &mut VeloWorkerGroupCreditClient) -> ControllerCreditFrame {
    tokio::time::timeout(Duration::from_secs(5), lane.recv())
        .await
        .unwrap()
        .unwrap()
        .unwrap()
}

fn adaptive_samples(count: usize) -> WorkerGroupCreditEvent {
    use aiperf_engine::distributed::credit::protocol::{
        AdaptiveRequestSample, AdaptiveWindowReport,
    };
    WorkerGroupCreditEvent::AdaptiveWindow(Box::new(AdaptiveWindowReport {
        worker: worker_group_worker_id(0),
        phase: 7,
        successful_requests: (0..count)
            .map(|index| AdaptiveRequestSample {
                request_latency_ns: index as i64,
                ttft_ns: Some(index as i64),
                inter_token_latency_ns: Some(index as f64 / 2.0),
                output_sequence_length: Some(index as u32),
            })
            .collect(),
        errors: 5,
        cancelled: 3,
        start_ns: 100,
        end_ns: 200,
    }))
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn actual_token_and_mac_frames_fit_their_effective_eager_budgets() {
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let mut fixture = CreditLaneFixture::start_with_trust(1, trust).await;
        let (sink, _source) = fixture.controller.take_credit_lane().unwrap();
        let peer = fixture.clients[0].messenger().peer_info();
        let command_budget = admitted_budget(
            sink.velo(),
            &fixture.guard,
            &peer,
            HANDLER_CREDIT_COMMAND,
            None,
        )
        .unwrap();
        let event_budget = admitted_budget(
            &fixture.clients[0],
            &fixture.worker_guards[0],
            &fixture.controller_peer,
            HANDLER_CREDIT_EVENT,
            None,
        )
        .unwrap();
        for len in [0, 1, 127, 128, command_budget.payload_limit()] {
            let wire = fixture
                .guard
                .submit_controller(
                    MemberId::WorkerGroup(0),
                    MacPurpose::CreditCommand,
                    Bytes::from(vec![255; len]),
                    |_, wire| async move { wire },
                )
                .await
                .unwrap();
            assert_eq!(wire.len(), len + fixture.guard.framing_overhead());
            assert!(wire.len() <= eager_capacity(sink.velo(), &peer, HANDLER_CREDIT_COMMAND));
        }
        for len in [0, 1, 127, 128, event_budget.payload_limit()] {
            let wire = fixture.worker_guards[0]
                .submit_worker(
                    MacPurpose::CreditEvent,
                    Bytes::from(vec![255; len]),
                    |_, wire| async move { wire },
                )
                .await
                .unwrap();
            assert_eq!(
                wire.len(),
                len + fixture.worker_guards[0].framing_overhead()
            );
            assert!(
                wire.len()
                    <= eager_capacity(
                        &fixture.clients[0],
                        &fixture.controller_peer,
                        HANDLER_CREDIT_EVENT
                    )
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn huge_cancel_crosses_real_velo_as_lossless_nonempty_eager_chunks() {
    use aiperf_workloads::routing::ids::CreditId;
    let mut fixture = CreditLaneFixture::start(1).await;
    let (mut sink, mut source) = fixture.controller.take_credit_lane().unwrap();
    fixture.lanes[0].send(&connected(0)).await.unwrap();
    next_event(&mut source).await;
    let ids = (0..33_000).map(CreditId).collect::<Vec<_>>();
    sink.send(&RoutedCreditCommand::new(
        0,
        ControllerCreditCommand::Cancel {
            credits: ids.clone(),
            at: Tick(91),
        },
    ))
    .await
    .unwrap();
    let mut by_sequence = std::collections::BTreeMap::new();
    let mut received = 0;
    while received < ids.len() {
        let frame = next_command(&mut fixture.lanes[0]).await;
        let ControllerCreditCommand::Cancel { credits, at } = frame.command else {
            panic!("not cancel")
        };
        assert!(!credits.is_empty());
        assert_eq!(at, Tick(91));
        received += credits.len();
        assert!(by_sequence.insert(frame.sequence, credits).is_none());
    }
    // Current spawned dispatch can reorder AMs. Check logical submission
    // sequence/fidelity here, not arrival order (the upgrade gate is below).
    let chunks = by_sequence.len();
    assert_eq!(
        by_sequence.keys().copied().collect::<Vec<_>>(),
        (0..chunks as u64).collect::<Vec<_>>()
    );
    assert_eq!(by_sequence.into_values().flatten().collect::<Vec<_>>(), ids);
    sink.send(&RoutedCreditCommand::new(
        0,
        ControllerCreditCommand::Cancel {
            credits: vec![],
            at: Tick(92),
        },
    ))
    .await
    .unwrap();
    let all = next_command(&mut fixture.lanes[0]).await;
    assert_eq!(all.sequence, chunks as u64);
    assert!(
        matches!(all.command, ControllerCreditCommand::Cancel { credits, at: Tick(92) } if credits.is_empty())
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adaptive_8192_samples_split_exactly_and_keep_flush_submission_after_samples() {
    let mut fixture = CreditLaneFixture::start(1).await;
    let (_sink, mut source) = fixture.controller.take_credit_lane().unwrap();
    let original = adaptive_samples(8192);
    fixture.lanes[0]
        .send_batch(&[
            original.clone(),
            WorkerGroupCreditEvent::GraphWindowFlushed {
                worker: worker_group_worker_id(0),
                phase: 7,
                at: Tick(201),
            },
        ])
        .await
        .unwrap();
    let mut by_sequence = std::collections::BTreeMap::new();
    let mut samples = 0;
    let mut flushed = false;
    while samples < 8192 || !flushed {
        let frame = next_event(&mut source).await;
        match &frame.event {
            WorkerGroupCreditEvent::AdaptiveWindow(report) => {
                samples += report.successful_requests.len()
            }
            WorkerGroupCreditEvent::GraphWindowFlushed { .. } => flushed = true,
            _ => panic!("unexpected event"),
        }
        assert!(by_sequence.insert(frame.sequence, frame.event).is_none());
    }
    let mut restored = Vec::new();
    let mut errors = 0;
    let mut cancelled = 0;
    let last = by_sequence.len() - 1;
    for (index, (sequence, event)) in by_sequence.into_iter().enumerate() {
        assert_eq!(sequence, index as u64);
        match event {
            WorkerGroupCreditEvent::AdaptiveWindow(report) => {
                assert!(index < last);
                assert_eq!(
                    (report.phase, report.start_ns, report.end_ns),
                    (7, 100, 200)
                );
                if index != 0 {
                    assert_eq!((report.errors, report.cancelled), (0, 0));
                }
                errors += report.errors;
                cancelled += report.cancelled;
                restored.extend(report.successful_requests);
            }
            WorkerGroupCreditEvent::GraphWindowFlushed { phase, .. } => {
                assert_eq!(index, last);
                assert_eq!(phase, 7);
            }
            _ => unreachable!(),
        }
    }
    let WorkerGroupCreditEvent::AdaptiveWindow(original) = original else {
        unreachable!()
    };
    assert_eq!(restored, original.successful_requests);
    assert_eq!((errors, cancelled), (5, 3));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn one_real_velo_mixed_batch_preserves_sample_then_graph_flush_delivery() {
    let mut fixture = CreditLaneFixture::start(1).await;
    let (_sink, mut source) = fixture.controller.take_credit_lane().unwrap();
    fixture.lanes[0]
        .send_batch(&[
            adaptive_samples(2),
            WorkerGroupCreditEvent::GraphWindowFlushed {
                worker: worker_group_worker_id(0),
                phase: 7,
                at: Tick(201),
            },
        ])
        .await
        .unwrap();
    assert!(matches!(
        next_event(&mut source).await.event,
        WorkerGroupCreditEvent::AdaptiveWindow(_)
    ));
    assert!(matches!(
        next_event(&mut source).await.event,
        WorkerGroupCreditEvent::GraphWindowFlushed { .. }
    ));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn malformed_late_mixed_batch_items_are_atomic_in_both_real_velo_directions() {
    let mut fixture = CreditLaneFixture::start(1).await;
    let (mut sink, mut source) = fixture.controller.take_credit_lane().unwrap();
    fixture.lanes[0].send(&connected(0)).await.unwrap();
    next_event(&mut source).await;
    let frames = [
        WorkerGroupCreditFrame::new(0, 1, connected(0)),
        WorkerGroupCreditFrame::new(
            0,
            2,
            WorkerGroupCreditEvent::Dispatchable {
                worker: worker_group_worker_id(0),
                dispatchable: false,
                at: Tick(5),
            },
        ),
    ];
    let first_len = frames[0].encode().unwrap().len();
    let mut body = eager::encode_worker_group_batches(&frames, EagerBudget::new(0, 0, 1).unwrap())
        .unwrap()
        .remove(0);
    body[11 + 4 + first_len + 4 + 19] = 255;
    fixture.ship_event_body(0, body).await;
    assert!(matches!(
        tokio::time::timeout(Duration::from_secs(5), source.recv())
            .await
            .unwrap(),
        Err(CreditTransportError::Protocol(_))
    ));
    assert!(
        tokio::time::timeout(Duration::from_millis(100), source.recv())
            .await
            .is_err(),
        "valid prefix leaked"
    );
    let frames = [
        ControllerCreditFrame::new(0, 0, ControllerCreditCommand::Ping { at: Tick(10) }),
        ControllerCreditFrame::new(0, 1, ControllerCreditCommand::PhaseComplete { phase: 7 }),
    ];
    let first_len = frames[0].encode().unwrap().len();
    let mut body = eager::encode_controller_batches(&frames, EagerBudget::new(0, 0, 1).unwrap())
        .unwrap()
        .remove(0);
    body[11 + 4 + first_len + 4 + 19] = 255;
    let sealed = body;
    sink.velo()
        .am_send(HANDLER_CREDIT_COMMAND)
        .unwrap()
        .raw_payload(Bytes::from(sealed))
        .instance(fixture.clients[0].messenger().peer_info().instance_id())
        .send()
        .await
        .unwrap();
    assert!(matches!(
        tokio::time::timeout(Duration::from_secs(5), fixture.lanes[0].recv())
            .await
            .unwrap(),
        Err(CreditTransportError::Protocol(_))
    ));
    assert!(
        tokio::time::timeout(Duration::from_millis(100), fixture.lanes[0].recv())
            .await
            .is_err(),
        "valid command prefix leaked"
    );
    sink.send(&RoutedCreditCommand::new(
        0,
        ControllerCreditCommand::Ping { at: Tick(11) },
    ))
    .await
    .unwrap();
    assert!(matches!(
        next_command(&mut fixture.lanes[0]).await.command,
        ControllerCreditCommand::Ping { at: Tick(11) }
    ));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn splitting_client_into_sink_keeps_the_event_sequence_authority() {
    let mut fixture = CreditLaneFixture::start(1).await;
    let (_sink, mut source) = fixture.controller.take_credit_lane().unwrap();
    let mut lane = fixture.lanes.remove(0);
    lane.send(&connected(0)).await.unwrap();
    assert_eq!(next_event(&mut source).await.sequence, 0);
    let (_commands, mut events) = lane.split_for_probe();
    events
        .send(&WorkerGroupCreditEvent::GraphWindowFlushed {
            worker: worker_group_worker_id(0),
            phase: 1,
            at: Tick(1),
        })
        .await
        .unwrap();
    assert_eq!(next_event(&mut source).await.sequence, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "PENDING Velo ordered eager handlers: cross-AM receive order is not proven by sender serialization; cross-lane ordering proof for the ordered eager-only credit lane is open"]
async fn ordered_upgrade_gate_final_adaptive_batches_precede_graph_flush_across_operations() {
    let mut fixture = CreditLaneFixture::start(1).await;
    let (_sink, mut source) = fixture.controller.take_credit_lane().unwrap();
    fixture.lanes[0]
        .send(&adaptive_samples(8192))
        .await
        .unwrap();
    fixture.lanes[0]
        .send(&WorkerGroupCreditEvent::GraphWindowFlushed {
            worker: worker_group_worker_id(0),
            phase: 7,
            at: Tick(201),
        })
        .await
        .unwrap();
    let mut samples = 0;
    let mut sequence = 0;
    loop {
        let frame = next_event(&mut source).await;
        assert_eq!(
            frame.sequence, sequence,
            "cross-AM receiver reordered a submitted frame"
        );
        sequence += 1;
        match frame.event {
            WorkerGroupCreditEvent::AdaptiveWindow(report) => {
                samples += report.successful_requests.len()
            }
            WorkerGroupCreditEvent::GraphWindowFlushed { .. } => {
                assert_eq!(samples, 8192);
                break;
            }
            _ => panic!("unexpected event"),
        }
    }
}

/// One credit as a worker group observed it: the group, the session, the
/// turn, and whether it was flagged final.
type ObservedCredit = (u32, String, u32, bool);

/// A worker group that answers every credit it is handed on the real
/// authenticated lane, recording what it saw.
///
/// This fixture echoes credits instead of executing request bodies; every frame in
/// both directions is sealed, shipped over TCP, verified, and decoded.
async fn echo_credits_over_velo(
    worker_group_id: u32,
    mut lane: VeloWorkerGroupCreditClient,
    log: std::rc::Rc<std::cell::RefCell<Vec<ObservedCredit>>>,
) {
    if lane.send(&connected(worker_group_id)).await.is_err() {
        return;
    }
    let mut sequence = 1_u64;
    while let Ok(Some(frame)) = lane.recv().await {
        match &frame.command {
            ControllerCreditCommand::Credit(dispatch) => {
                log.borrow_mut().push((
                    worker_group_id,
                    dispatch.x_correlation_id.to_string(),
                    dispatch.turn_index,
                    dispatch.is_final_turn,
                ));
                let event = WorkerGroupCreditFrame::new(
                    worker_group_id,
                    sequence,
                    WorkerGroupCreditEvent::Return(CreditReturnEvent {
                        worker: worker_group_worker_id(worker_group_id),
                        credit: dispatch.credit,
                        kind: CreditReturnKind::Normal,
                        at: Tick(0),
                        context_overflow: false,
                        completion_error:
                            aiperf_workloads::routing::events::CompletionEvidence::Unreported,
                        end_conversation_on_truncation: false,
                    }),
                );
                sequence += 1;
                if lane.send(&event.event).await.is_err() {
                    return;
                }
            }
            ControllerCreditCommand::Shutdown { .. } => return,
            _ => {}
        }
    }
}

/// A real conversation corpus of `conversations` sessions × `turns` turns,
/// addressed by absolute position because the controller owns selection.
async fn corpus(
    conversations: usize,
    turns: usize,
) -> Box<dyn aiperf_workloads::multiturn::ConversationSource> {
    use aiperf_workloads::dataset::loaders::LoaderRegistry;
    use aiperf_workloads::dataset::loaders::compose::ComposeConfig;
    use aiperf_workloads::dataset::{DatasetSource, LoadConfig};
    use aiperf_workloads::multiturn::{
        NativeDatasetConversationSource, PreparedEndpointTableResolver,
        PreparedTurnEndpointResolver, prepare_resident_dataset,
    };

    const MODEL: &str = "fixture-model";
    let authored = (0..conversations)
        .map(|index| {
            serde_json::json!({
                "session_id": format!("corpus_{index:04}"),
                "turns": (0..turns.max(1))
                    .map(|turn| serde_json::json!({
                        "text": format!("conversation {index} turn {turn}"),
                        "output_length": 2,
                    }))
                    .collect::<Vec<_>>(),
            })
        })
        .collect::<Vec<_>>();
    let dataset = LoaderRegistry::with_core_formats()
        .expect("loader registry")
        .build_dataset(
            Some("multi_turn"),
            &LoadConfig::new(DatasetSource::Inline(serde_json::json!(authored))),
            &ComposeConfig::new(MODEL, aiperf_core::rng::RngRoot::new(Some(1))),
            &aiperf_core::tokenizers::TiktokenTokenizer::builtin(),
        )
        .await
        .expect("dataset");
    let endpoint_id = aiperf_core::registry::EndpointId::new("chat").expect("endpoint id");
    let prepared = aiperf_core::endpoints::EndpointRegistry::builtin()
        .expect("endpoint registry")
        .prepare(
            &endpoint_id,
            aiperf_core::endpoints::RawEndpointConfig {
                streaming: true,
                ..aiperf_core::endpoints::RawEndpointConfig::default()
            },
        )
        .expect("prepared endpoint");
    let mut table = aiperf_core::endpoints::PreparedEndpointTable::new();
    let key = table.push(prepared).expect("endpoint key");
    let resolver: std::rc::Rc<dyn PreparedTurnEndpointResolver> = std::rc::Rc::new(
        PreparedEndpointTableResolver::single(
            std::rc::Rc::new(table),
            aiperf_core::model::exchange::credit::PreparedEndpointReference { key, endpoint_id },
        )
        .expect("resolver"),
    );
    let resident = prepare_resident_dataset(
        dataset,
        resolver.as_ref(),
        MODEL,
        &aiperf_workloads::multiturn::DEFAULT_RESIDENT_DATASET_LOWERER,
    )
    .expect("resident dataset");
    Box::new(
        NativeDatasetConversationSource::whole_corpus_position_addressed_with_prepared_resolver(
            aiperf_workloads::dataset::ResidentDatasetView::full(resident),
            MODEL,
            2,
            resolver,
            None,
        )
        .expect("whole-corpus position-addressed source"),
    )
}

/// What one worker group's dispatcher actually sent.
#[derive(Clone, Debug)]
struct ExecutedTurn {
    worker_group_id: u32,
    x_correlation_id: String,
    turn_index: usize,
    /// The dataset conversation this turn was built from. Together with the
    /// session name (`session-{draw}`, whose `conversation_index` is
    /// `draw % corpus_len`) this is how a test tells "executed the
    /// conversation the controller NAMED" from "executed something".
    conversation_id: String,
    /// The compiled request body, so the assertion reaches the authored
    /// prompt bytes rather than stopping at an identifier.
    body: String,
}

/// A worker group's transport, recording every turn it was given and
/// answering with a model reply a continuation can splice.
///
/// In-process rather than HTTP on purpose: this test's subject is the
/// controller-to-worker-group half. That the driver drives a real HTTP
/// transport and produces real records is proved on the runtime side
/// (`aiperf_workloads::scheduling::credit_work`'s own tests).
struct RecordingDispatcher {
    worker_group_id: u32,
    log: std::rc::Rc<std::cell::RefCell<Vec<ExecutedTurn>>>,
    clock: std::rc::Rc<dyn aiperf_core::clock::Clock>,
}

#[async_trait::async_trait(?Send)]
impl aiperf_workloads::scheduling::scheduled::TurnDispatcher for RecordingDispatcher {
    async fn dispatch_turn(
        &self,
        turn: aiperf_core::dispatch::turn::TurnToSend,
        _observer: &dyn aiperf_core::model::exchange::dispatch::RequestObserver,
        on_first_token: &dyn Fn(i64),
    ) -> anyhow::Result<aiperf_core::model::exchange::measure::TurnDispatchOutcome> {
        let start_ns = self.clock.now_ns();
        self.log.borrow_mut().push(ExecutedTurn {
            worker_group_id: self.worker_group_id,
            x_correlation_id: turn.x_correlation_id.clone(),
            turn_index: turn.turn_index,
            conversation_id: turn.conversation_id.clone(),
            // The compiled body may be pinned views (zero-copy); the
            // assertion needs the authored bytes, so materialize them.
            // `to_wire` is an inherent method, so no segment-store
            // dependency edge is needed here.
            body: turn
                .request_body
                .as_ref()
                .map(|body| {
                    body.to_wire()
                        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
                        .unwrap_or_else(|error| format!("<unmaterializable body: {error}>"))
                })
                .unwrap_or_default(),
        });
        on_first_token(1_000);
        Ok(aiperf_core::model::exchange::measure::TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::Unknown,
            chat_capture: None,
            start_ns,
            end_ns: self.clock.now_ns(),
            last_content_ns: None,
            terminal: aiperf_core::model::exchange::dispatch::ReplayTerminalStatus::Completed,
            response_text: format!("reply to {}", turn.x_correlation_id),
            model_response: aiperf_core::model::exchange::measure::ModelResponseMetadata::default(),
            prompt_tokens: None,
            completion_tokens: None,
            http: aiperf_core::model::exchange::measure::RequestTrace::default(),
        })
    }
}

/// Both halves of controller-owned routing, joined over real Velo: the
/// production issuer places credits through the real sticky router, each
/// crosses an authenticated TCP lane, and a real
/// [`ControllerCreditWorkload`](aiperf_workloads::scheduling::credit_work::ControllerCreditWorkload)
/// on the far side executes it against a real dataset and reports its
/// terminal back.
///
/// The worker groups execute the credits, rather than answering without
/// running anything.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn worker_groups_execute_controller_issued_credits_over_real_velo() {
    use aiperf_workloads::scheduling::credit_work::{
        ControllerCreditWorkload, ControllerOrdinalLedger,
    };

    const BUDGET: u64 = 16;
    const TURNS: u32 = 2;
    const GROUPS: u32 = 2;

    let mut fixture = CreditLaneFixture::start(GROUPS).await;
    let (sink, mut source) = fixture
        .controller
        .take_credit_lane()
        .expect("the controller's one credit lane");
    let lanes = std::mem::take(&mut fixture.lanes);

    tokio::task::LocalSet::new()
        .run_until(async move {
            let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> = RealClock::new();
            let log = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            let mut ledgers = Vec::new();
            let mut drivers = Vec::new();

            for (worker_group_id, lane) in lanes.into_iter().enumerate() {
                let worker_group_id = worker_group_id as u32;
                let (commands, events) = lane.split_for_probe();
                let work_source = std::rc::Rc::new(
                    aiperf_engine::distributed::credit::consumer::CreditLaneWorkSource::new(
                        worker_group_id,
                        2,
                        clock.clone(),
                        commands,
                        *events,
                    ),
                );
                let ledger = std::rc::Rc::new(ControllerOrdinalLedger::new());
                ledgers.push(ledger.clone());
                let workload = std::rc::Rc::new(
                    ControllerCreditWorkload::new(
                        work_source,
                        corpus(8, TURNS as usize).await,
                        ledger,
                        clock.clone(),
                        0,
                    )
                    .expect("a whole-corpus source is accepted"),
                );
                let dispatcher = std::rc::Rc::new(RecordingDispatcher {
                    worker_group_id,
                    log: log.clone(),
                    clock: clock.clone(),
                });
                let clock_for_driver = clock.clone();
                drivers.push(tokio::task::spawn_local(async move {
                    aiperf_engine::phase::phase_runtime::run_scheduled_workload(
                        workload,
                        clock_for_driver.clone(),
                        clock_for_driver.now_ns(),
                        dispatcher,
                        aiperf_workloads::timing::StopConfig::default(),
                        false,
                    )
                    .await
                    .expect("the credit-driven phase completes")
                }));
            }

            let router = ControllerCreditRouter::new(GROUPS, clock.clone());
            let mut issuer = ControllerCreditIssuer::new(
                ControllerCreditDispatcher::new(router, sink),
                CorpusConversationCursor::uniform(8, TURNS),
                clock,
            );
            tokio::time::timeout(
                Duration::from_secs(10),
                issuer.await_worker_groups(&mut source, GROUPS, 10_000_000_000),
            )
            .await
            .expect("registration deadline")
            .expect("both worker groups report their credit lanes up");

            let outcome = tokio::time::timeout(
                Duration::from_secs(30),
                issuer.run(
                    &mut source,
                    &[IssuerPhase {
                        // `run_scheduled_workload` builds a profiling phase.
                        profiling: true,
                        requests: Some(BUDGET),
                        concurrency: Some(4),
                        ..IssuerPhase::default()
                    }],
                ),
            )
            .await
            .expect("phase deadline")
            .expect("the phase completes over real velo");

            assert_eq!(outcome.issued, BUDGET);
            assert_eq!(
                outcome.terminals.normal, BUDGET,
                "every credit came back Normal from a group that ran it: {:?}",
                outcome.terminals
            );

            issuer
                .shutdown(&mut source, ShutdownReason::RunComplete)
                .await;
            for driver in drivers {
                tokio::time::timeout(Duration::from_secs(10), driver)
                    .await
                    .expect("driver deadline")
                    .expect("driver task");
            }

            // The work is real: one executed turn per issued credit, each
            // carrying a prompt the worker group built from its own dataset
            // at the conversation index the controller named.
            let executed = log.borrow().clone();
            assert_eq!(
                executed.len(),
                BUDGET as usize,
                "a credit crossed the wire without being executed"
            );
            for turn in &executed {
                let draw: u64 = turn
                    .x_correlation_id
                    .strip_prefix("session-")
                    .and_then(|draw| draw.parse().ok())
                    .unwrap_or_else(|| panic!("unexpected session name: {turn:?}"));
                assert_eq!(
                    turn.conversation_id,
                    format!("corpus_{:04}", draw % 8),
                    "the worker group executed a conversation the controller did not \
                     name: {turn:?}"
                );
                assert!(
                    turn.body.contains(&format!("turn {}", turn.turn_index)),
                    "the compiled request body does not carry this turn's authored \
                     prompt: {turn:?}"
                );
            }

            // Sticky placement held across the network, and every
            // continuation was spliced from the reply its predecessor
            // produced on the SAME group.
            let mut by_session: std::collections::BTreeMap<String, Vec<(u32, usize)>> =
                std::collections::BTreeMap::new();
            for turn in &executed {
                by_session
                    .entry(turn.x_correlation_id.clone())
                    .or_default()
                    .push((turn.worker_group_id, turn.turn_index));
            }
            for (session, turns) in &by_session {
                let placed = turns[0].0;
                assert!(
                    turns.iter().all(|(group, _)| *group == placed),
                    "{session} migrated worker groups mid-conversation: {turns:?}"
                );
                assert_eq!(
                    turns.iter().map(|(_, turn)| *turn).collect::<Vec<_>>(),
                    (0..turns.len()).collect::<Vec<_>>(),
                    "{session} executed its turns out of order"
                );
            }
            assert!(
                by_session
                    .values()
                    .any(|turns| turns.len() == TURNS as usize),
                "no session ran to its final turn, so the parked-continuation \
                 path was never exercised"
            );

            // The ordinal invariant the record merge depends on: under
            // DYNAMIC least-loaded placement the union of the groups'
            // recorded ordinals is still exactly the controller's dense
            // 0..BUDGET span, with no gap and no collision.
            let mut stamped: Vec<usize> = ledgers
                .iter()
                .flat_map(|ledger| (0..ledger.len()).filter_map(|index| ledger.get(index)))
                .collect();
            assert_eq!(stamped.len(), BUDGET as usize);
            stamped.sort_unstable();
            assert_eq!(stamped, (0..BUDGET as usize).collect::<Vec<_>>());
            assert!(
                ledgers.iter().all(|ledger| !ledger.is_empty()),
                "placement must have used both worker groups"
            );
        })
        .await;
}

/// A whole controller-owned phase over two real Velo instances: the issuer
/// waits for both worker groups' lanes, spends an exact request budget
/// under a concurrency cap, routes every multi-turn session to one group,
/// settles every credit from the returns that cross back, and retires both
/// groups.
///
/// This is the issuer half of controller-owned routing running against the
/// production transport rather than an in-process lane. The worker groups here return credits without executing requests, so this
/// fixture does not prove worker execution.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a_controller_issued_phase_completes_over_real_velo() {
    const BUDGET: u64 = 24;
    const TURNS: u32 = 2;

    let mut fixture = CreditLaneFixture::start(2).await;
    let (sink, mut source) = fixture
        .controller
        .take_credit_lane()
        .expect("the controller's one credit lane");
    let lanes = std::mem::take(&mut fixture.lanes);

    tokio::task::LocalSet::new()
        .run_until(async move {
            let log = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
            for (worker_group_id, lane) in lanes.into_iter().enumerate() {
                tokio::task::spawn_local(echo_credits_over_velo(
                    worker_group_id as u32,
                    lane,
                    log.clone(),
                ));
            }

            let clock: std::rc::Rc<dyn aiperf_core::clock::Clock> = RealClock::new();
            let router = ControllerCreditRouter::new(2, clock.clone());
            let mut issuer = ControllerCreditIssuer::new(
                ControllerCreditDispatcher::new(router, sink),
                CorpusConversationCursor::uniform(16, TURNS),
                clock,
            );

            tokio::time::timeout(
                Duration::from_secs(10),
                issuer.await_worker_groups(&mut source, 2, 10_000_000_000),
            )
            .await
            .expect("registration deadline")
            .expect("both worker groups report their credit lanes up");

            let outcome = tokio::time::timeout(
                Duration::from_secs(30),
                issuer.run(
                    &mut source,
                    &[IssuerPhase {
                        requests: Some(BUDGET),
                        concurrency: Some(4),
                        ..IssuerPhase::default()
                    }],
                ),
            )
            .await
            .expect("phase deadline")
            .expect("the phase completes over real velo");

            assert_eq!(outcome.issued, BUDGET);
            assert_eq!(
                outcome.terminals.normal, BUDGET,
                "every credit that crossed the wire came back exactly once: {:?}",
                outcome.terminals
            );
            assert_eq!(outcome.placements.values().sum::<u64>(), BUDGET);
            assert_eq!(
                outcome.placements.len(),
                2,
                "least-loaded placement must use both worker groups"
            );

            let mut by_session: std::collections::BTreeMap<String, Vec<(u32, u32, bool)>> =
                std::collections::BTreeMap::new();
            {
                // Scoped so the borrow is released before the shutdown
                // below awaits; the echo tasks share this cell.
                let observed = log.borrow();
                assert_eq!(observed.len(), BUDGET as usize);
                for (worker_group_id, session, turn_index, is_final) in observed.iter() {
                    by_session.entry(session.clone()).or_default().push((
                        *worker_group_id,
                        *turn_index,
                        *is_final,
                    ));
                }
            }
            for (session, turns) in &by_session {
                let placed = turns[0].0;
                assert!(
                    turns.iter().all(|(group, _, _)| *group == placed),
                    "{session} migrated worker groups mid-conversation across real \
                     velo: {turns:?}"
                );
                assert_eq!(
                    turns.iter().map(|(_, turn, _)| *turn).collect::<Vec<_>>(),
                    (0..turns.len() as u32).collect::<Vec<_>>(),
                    "{session} turns arrived out of order"
                );
            }
            assert!(
                by_session
                    .values()
                    .any(|turns| turns.len() == TURNS as usize),
                "no session ran to its final turn, so multi-turn stickiness was \
                 never exercised"
            );

            let final_outcome = issuer
                .shutdown(&mut source, ShutdownReason::RunComplete)
                .await;
            assert_eq!(
                final_outcome.terminals.total(),
                BUDGET,
                "retiring both groups must not mint terminals for credits that \
                 already returned"
            );
            for group in 0..2 {
                assert!(!issuer.dispatcher().router().is_registered(group));
            }
        })
        .await;
}
