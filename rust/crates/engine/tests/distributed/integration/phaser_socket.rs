// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Real phaser replay, push, arrival and pump-lifetime proofs.

use crate::distributed_integration::phaser_wire_arrival::{PhaserArriveReply, PhaserArriveRequest};
use aiperf_core::protocol::controller::join::TrustMode;
use aiperf_engine::distributed::admitted_session::AdmittedSessionGuard;
use aiperf_engine::distributed::broadcast::BroadcastEvent;
use aiperf_engine::distributed::join::MemberId;
use aiperf_engine::distributed::join::mac::MacPurpose;
use aiperf_engine::distributed::phaser::PhaseTransition;
use aiperf_engine::distributed::phaser::{GateId, Phaser, RecoveryPullBudget};
use aiperf_engine::distributed::transport::connect::probe::RegistrationDeadline;
use aiperf_engine::distributed::transport::connect::{BindSpec, build_velo};
use aiperf_engine::distributed::transport::phaser_velo::probe::snapshot_pull_until_for_probe as snapshot_pull_until;
use aiperf_engine::distributed::transport::phaser_velo::{
    HANDLER_PHASER_ARRIVE, PhaserClient, PhaserServer,
};
use bytes::Bytes;
use std::{sync::Arc, time::Duration};
use velo::{Context, Handler, PeerInfo, Velo};

/// The worker-side guard with its controller session committed.
fn worker_guard(controller_peer: &PeerInfo, worker_group_id: u32) -> Arc<AdmittedSessionGuard> {
    let guard =
        AdmittedSessionGuard::worker(TrustMode::Token, worker_group_id).expect("worker guard");
    guard
        .prepare(
            MemberId::WorkerGroup(worker_group_id),
            [7; 16],
            controller_peer.clone(),
            None,
        )
        .expect("prepare controller session")
        .commit();
    guard
}

/// A controller with a committed-roster guard serving the phaser over a real
/// loopback listener.
struct Rig {
    phaser: Phaser,
    server: PhaserServer,
    controller_velo: Arc<Velo>,
    controller_peer: PeerInfo,
    controller_guard: Arc<AdmittedSessionGuard>,
}

impl Rig {
    /// Admit one worker: build its velo, commit its peer into the
    /// controller's roster and messenger registry (the production join's
    /// handshake does both), and build its worker-side guard.
    async fn worker(&self, worker_group_id: u32) -> (Arc<Velo>, Arc<AdmittedSessionGuard>) {
        let worker_velo = build_velo(BindSpec::TcpLoopback)
            .await
            .expect("worker velo");
        let peer = worker_velo.messenger().peer_info();
        // The admitted-session guard reads the peer through the messenger's
        // registry (a committed session pins the instance, but the frame's
        // provenance check reads the registry), so the fixture registers the
        // peer on the controller the way the join handshake would.
        self.controller_velo
            .register_peer(peer.clone())
            .expect("register worker on the controller messenger");
        self.controller_guard
            .prepare(MemberId::WorkerGroup(worker_group_id), [7; 16], peer, None)
            .expect("prepare worker session")
            .commit();
        let guard = worker_guard(&self.controller_peer, worker_group_id);
        (worker_velo, guard)
    }
}

/// The controller rig: `roster` admitted slots serving a phaser with
/// `planned` gate members (they differ only in the unplanned-member test).
async fn controller_rig(roster: u32, planned: u32) -> Rig {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let controller_velo = build_velo(BindSpec::TcpListener(listener))
        .await
        .expect("controller velo");
    let phaser = Phaser::with_planned_membership(planned);
    let controller_guard =
        AdmittedSessionGuard::controller(TrustMode::Token, roster).expect("controller guard");
    let server = PhaserServer::bind_for_probe(
        controller_velo.clone(),
        phaser.clone(),
        controller_guard.clone(),
    )
    .expect("bind");
    let controller_peer = controller_velo.messenger().peer_info();
    Rig {
        phaser,
        server,
        controller_velo,
        controller_peer,
        controller_guard,
    }
}

// End-to-end over two in-process velo instances: the controller advances the phaser
// and a worker group subscribing over velo observes the full generation sequence — replay
// for what preceded its subscribe, live for what follows.
#[tokio::test]
async fn worker_group_observes_replay_then_live_generations_over_velo() {
    let rig = controller_rig(1, 1).await;

    // Advance twice BEFORE the worker group subscribes — these must arrive as replay.
    rig.phaser.advance(PhaseTransition::Started);
    rig.phaser.advance(PhaseTransition::ShardsAvailable(4));

    let (worker_velo, guard) = rig.worker(0).await;
    let mut sub = PhaserClient::subscribe_for_probe(worker_velo, &rig.controller_peer, 0, &guard)
        .await
        .expect("subscribe");

    sub.await_generation(2).await.expect("replayed to gen 2");
    assert!(sub.seen_generation() >= 2);

    rig.phaser
        .advance(PhaseTransition::PhaseAdvance("profiling".into())); // gen 3
    rig.phaser
        .advance(PhaseTransition::PhaseAdvance("drain".into())); // gen 4
    sub.await_generation(4).await.expect("live to gen 4");
    assert!(sub.seen_generation() >= 4);
}

/// Bounded-wait until the tracked pump task reports finished.
async fn wait_for_pump_finished(pump: &tokio::task::AbortHandle) {
    for _ in 0..400 {
        if pump.is_finished() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
    panic!("pump task did not finish within 2s");
}

/// The ordering the server's Drop contract claims: a pump that has
/// forwarded the broadcast's terminal event has already self-terminated
/// (its own terminal-event break), so the server's later drop aborts only
/// finished handles — the drop never cuts a terminal delivery.
#[tokio::test]
async fn finalized_pump_self_terminates_before_server_drop() {
    let rig = controller_rig(1, 1).await;
    let (worker_velo, guard) = rig.worker(0).await;
    let mut sub = PhaserClient::subscribe_for_probe(worker_velo, &rig.controller_peer, 0, &guard)
        .await
        .expect("subscribe");
    assert_eq!(rig.server.tracked_pump_count_for_probe(), 1);
    let pump = rig
        .server
        .pumps_for_probe()
        .into_iter()
        .next()
        .expect("one tracked pump");

    rig.phaser.finalize();
    // Drain to the terminal event: next() returns None once the pushed
    // Finalized is recorded.
    while sub.next().await.is_some() {}
    wait_for_pump_finished(&pump).await;

    // The drop's abort is a no-op on the finished task: terminal delivery
    // completed on the pump's own break, not on the drop.
    drop(rig.server);
    assert!(pump.is_finished());
}

/// The cleanup half of the Drop contract: a pump still live pre-terminal
/// (the run is tearing down before finalization) is aborted by the
/// server's drop instead of being detached.
#[tokio::test]
async fn server_drop_aborts_a_live_pre_terminal_pump() {
    let rig = controller_rig(1, 1).await;
    let (worker_velo, guard) = rig.worker(0).await;
    let _sub = PhaserClient::subscribe_for_probe(worker_velo, &rig.controller_peer, 0, &guard)
        .await
        .expect("subscribe");
    let pump = rig
        .server
        .pumps_for_probe()
        .into_iter()
        .next()
        .expect("one tracked pump");
    assert!(
        !pump.is_finished(),
        "nothing terminal has been forwarded yet"
    );

    drop(rig.server);
    wait_for_pump_finished(&pump).await;
}

#[tokio::test]
async fn worker_group_awaits_named_phase_advances_from_replay_and_live_over_velo() {
    let rig = controller_rig(1, 1).await;

    rig.phaser.advance(PhaseTransition::Started);
    rig.phaser
        .advance(PhaseTransition::PhaseAdvance("warmup".into()));

    let (worker_velo, guard) = rig.worker(0).await;
    let mut sub = PhaserClient::subscribe_for_probe(worker_velo, &rig.controller_peer, 0, &guard)
        .await
        .expect("subscribe");

    assert_eq!(
        sub.await_phase_advance("warmup")
            .await
            .expect("replayed warmup"),
        2
    );

    rig.phaser
        .advance(PhaseTransition::PhaseAdvance("profiling".into()));
    assert_eq!(
        sub.await_phase_advance("profiling")
            .await
            .expect("live profiling"),
        3
    );
}

/// Gate arrivals over the real velo plane: two planned members complete the
/// gate exactly once, a duplicate re-acks the cached completion without
/// counting, and an unplanned member is acknowledged-rejected (no retry).
#[tokio::test]
async fn gate_arrivals_over_velo_complete_once_and_reject_unplanned() {
    // The roster admits three workers; the phaser's planned membership is
    // two, so worker 2 is admitted but unplanned.
    let rig = controller_rig(3, 2).await;
    rig.phaser
        .open_gate(GateId(0), PhaseTransition::PhaseAdvance("warmup".into()))
        .expect("open gate");
    let deadline = || RegistrationDeadline::after(Duration::from_secs(5));

    let (velo0, guard0) = rig.worker(0).await;
    let first = crate::distributed_integration::phaser_wire_arrival::arrive(
        &velo0,
        &rig.controller_peer,
        &guard0,
        GateId(0),
        deadline(),
    )
    .await
    .expect("arrive 0");
    assert!(first.newly_counted);
    assert!(!first.ready, "member 1 still owes the gate");

    let (velo1, guard1) = rig.worker(1).await;
    let second = crate::distributed_integration::phaser_wire_arrival::arrive(
        &velo1,
        &rig.controller_peer,
        &guard1,
        GateId(0),
        deadline(),
    )
    .await
    .expect("arrive 1");
    assert!(second.newly_counted);
    assert!(second.ready);
    let completed = second.completed_generation.expect("completed generation");

    let dup = crate::distributed_integration::phaser_wire_arrival::arrive(
        &velo1,
        &rig.controller_peer,
        &guard1,
        GateId(0),
        deadline(),
    )
    .await
    .expect("duplicate re-ack");
    assert!(!dup.newly_counted);
    assert!(!dup.ready);
    assert_eq!(dup.completed_generation, Some(completed));
    assert_eq!(
        rig.phaser.gate_status(GateId(0)).expect("status").arrived,
        2
    );

    // Admitted by the roster but outside the phaser's planned membership: an
    // acknowledged rejection, not a retriable transport failure.
    let (velo2, guard2) = rig.worker(2).await;
    let error = crate::distributed_integration::phaser_wire_arrival::arrive(
        &velo2,
        &rig.controller_peer,
        &guard2,
        GateId(0),
        deadline(),
    )
    .await
    .expect_err("unplanned member must be rejected, not retried");
    assert!(error.to_string().contains("unplanned member"), "{error:#}");
    assert_eq!(
        rig.phaser.gate_status(GateId(0)).expect("status").arrived,
        2
    );
}

/// A deferred gate is hook-owned by the controller's in-process phase wiring:
/// a wire arrival is acknowledged-rejected without consuming its readiness,
/// and the in-process arrive-then-complete flow still publishes in hook order.
#[tokio::test]
async fn deferred_gate_wire_arrival_is_rejected_without_consuming_readiness() {
    let rig = controller_rig(1, 1).await;
    rig.phaser
        .open_gate_deferred(GateId(0), PhaseTransition::PhaseAdvance("profiling".into()))
        .expect("open deferred gate");

    let (velo0, guard0) = rig.worker(0).await;
    let error = crate::distributed_integration::phaser_wire_arrival::arrive(
        &velo0,
        &rig.controller_peer,
        &guard0,
        GateId(0),
        RegistrationDeadline::after(Duration::from_secs(5)),
    )
    .await
    .expect_err("a wire arrival at a hook-owned gate is rejected");
    assert!(error.to_string().contains("controller-owned"), "{error:#}");
    let status = rig.phaser.gate_status(GateId(0)).expect("status");
    assert!(!status.ready, "the rejected arrival consumed no readiness");
    assert_eq!(status.arrived, 0);

    // The in-process path (the controller's on_signal wiring) arrives, runs
    // its hook, and only then publishes.
    let arrival = rig.phaser.arrive(GateId(0), 0).expect("in-process arrive");
    assert!(arrival.ready);
    assert_eq!(arrival.completed_generation, None);
    assert_eq!(rig.phaser.complete_gate(GateId(0)), Some(1));
}

/// A lost arrival frame retries until acknowledged under the caller's
/// non-resetting deadline, and the retried arrival still counts once.
#[tokio::test]
async fn lost_arrival_retries_until_ack_and_counts_once() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
    let controller_velo = build_velo(BindSpec::TcpListener(listener))
        .await
        .expect("controller velo");
    let phaser = Phaser::with_planned_membership(1);
    phaser
        .open_gate(GateId(0), PhaseTransition::PhaseAdvance("x".into()))
        .expect("open gate");
    let controller_guard =
        AdmittedSessionGuard::controller(TrustMode::Token, 1).expect("controller guard");
    // Fault injection: the first arrival frame errors (a dropped reply); the
    // second is served for real. No PhaserServer::bind — this handler replaces it.
    let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let handler_attempts = attempts.clone();
    let handler_phaser = phaser.clone();
    let handler_guard = controller_guard.clone();
    controller_velo
        .register_handler(
            Handler::unary_handler_async(HANDLER_PHASER_ARRIVE, move |ctx: Context| {
                let attempts = handler_attempts.clone();
                let phaser = handler_phaser.clone();
                let guard = handler_guard.clone();
                async move {
                    if attempts.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                        anyhow::bail!("injected dropped reply");
                    }
                    let admitted = guard
                        .open_worker(MacPurpose::PhaseSignal, &ctx)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let request: PhaserArriveRequest = rmp_serde::from_slice(&admitted.payload)
                        .map_err(|_| anyhow::anyhow!("AdmissionRejected"))?;
                    let MemberId::WorkerGroup(worker_group_id) = admitted.member;
                    let reply = match phaser.arrive(request.gate, worker_group_id) {
                        Ok(arrival) => PhaserArriveReply::Accepted(arrival),
                        Err(rejection) => PhaserArriveReply::Rejected(rejection),
                    };
                    let bytes = rmp_serde::to_vec(&reply)
                        .map_err(|error| anyhow::anyhow!("encode reply: {error}"))?;
                    guard
                        .submit_controller(
                            admitted.member,
                            MacPurpose::PhaserArrivalReply,
                            Bytes::from(bytes),
                            |_peer, framed| async move { framed },
                        )
                        .await
                        .map(Some)
                        .map_err(|error| anyhow::anyhow!("frame reply: {error}"))
                }
            })
            .build(),
        )
        .expect("register flaky arrive handler");

    let worker_velo = build_velo(BindSpec::TcpLoopback)
        .await
        .expect("worker velo");
    let peer = controller_velo.messenger().peer_info();
    controller_guard
        .prepare(
            MemberId::WorkerGroup(0),
            [7; 16],
            worker_velo.messenger().peer_info(),
            None,
        )
        .expect("prepare worker session")
        .commit();
    let guard = worker_guard(&peer, 0);
    let arrival = crate::distributed_integration::phaser_wire_arrival::arrive(
        &worker_velo,
        &peer,
        &guard,
        GateId(0),
        RegistrationDeadline::after(Duration::from_secs(5)),
    )
    .await
    .expect("arrive after one dropped reply");
    assert!(arrival.newly_counted);
    assert!(arrival.completed_generation.is_some());
    assert_eq!(
        attempts.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "the first frame was dropped, the second committed"
    );
    assert_eq!(phaser.gate_status(GateId(0)).expect("status").arrived, 1);
}

/// The snapshot unary serves the bounded suffix: past generations only, and
/// the terminal marker once the producer has sealed.
#[tokio::test]
async fn snapshot_pull_serves_bounded_suffix_and_terminal_over_velo() {
    let rig = controller_rig(1, 1).await;
    rig.phaser.advance(PhaseTransition::Started); // 1
    rig.phaser
        .advance(PhaseTransition::PhaseAdvance("warmup".into())); // 2
    rig.phaser
        .advance(PhaseTransition::PhaseAdvance("profiling".into())); // 3

    let (worker_velo, guard) = rig.worker(0).await;
    let suffix = snapshot_pull_until(
        worker_velo.clone(),
        rig.controller_peer.clone(),
        guard.clone(),
        1,
        RegistrationDeadline::after(Duration::from_secs(5)),
        RecoveryPullBudget::Full,
    )
    .await
    .expect("suffix after 1");
    assert_eq!(suffix.len(), 2, "no terminal marker before finalize");
    assert!(matches!(&suffix[0], BroadcastEvent::Item(event) if event.generation == 2));

    rig.phaser.finalize(); // 4 = Done, sealed
    let terminal = snapshot_pull_until(
        worker_velo,
        rig.controller_peer.clone(),
        guard,
        3,
        RegistrationDeadline::after(Duration::from_secs(5)),
        RecoveryPullBudget::Full,
    )
    .await
    .expect("suffix after 3");
    assert!(
        matches!(terminal.last(), Some(BroadcastEvent::Finalized)),
        "the sealed suffix carries the terminal marker: {terminal:?}"
    );
}

/// A worker group's re-subscribe (e.g. after reconnect) aborts and replaces
/// its previous pump: the server tracks exactly one pump for it, the new
/// instance receives the live tail, and the old instance is not driven.
#[tokio::test]
async fn resubscribe_replaces_the_pump_without_task_leak_or_double_delivery() {
    let rig = controller_rig(1, 1).await;
    let (worker_velo, guard) = rig.worker(0).await;

    let mut sub_a =
        PhaserClient::subscribe_for_probe(worker_velo.clone(), &rig.controller_peer, 0, &guard)
            .await
            .expect("subscribe A");
    assert_eq!(rig.server.tracked_pump_count_for_probe(), 1);
    rig.phaser.advance(PhaseTransition::Started); // 1, pushed to subscription A
    sub_a.await_started().await.expect("A observes START");

    // Re-subscribe after a transport-level reconnect: the process-lifetime
    // worker instance is the same, so the committed session still admits it.
    let mut sub_b = PhaserClient::subscribe_for_probe(worker_velo, &rig.controller_peer, 0, &guard)
        .await
        .expect("subscribe B");
    assert_eq!(
        rig.server.tracked_pump_count_for_probe(),
        1,
        "the re-subscribe replaced the pump — no task leak"
    );
    rig.phaser
        .advance(PhaseTransition::PhaseAdvance("profiling".into())); // 2, pushed to B
    sub_b
        .await_generation(2)
        .await
        .expect("B observes replay + live");
    assert_eq!(
        sub_a.seen_generation(),
        1,
        "the aborted pump drives the old subscription no further"
    );
}

/// Post-START excusal over the wire: the missing planned member's exclusion
/// releases the open gate and the waiting worker group observes the published
/// transition live.
#[tokio::test]
async fn open_gate_eviction_releases_the_waiter_over_velo() {
    let rig = controller_rig(2, 2).await;
    rig.phaser
        .open_gate(GateId(0), PhaseTransition::PhaseAdvance("profiling".into()))
        .expect("open gate");
    rig.phaser.advance(PhaseTransition::Started); // excusal requires START

    let (velo0, guard0) = rig.worker(0).await;
    let mut sub =
        PhaserClient::subscribe_for_probe(velo0.clone(), &rig.controller_peer, 0, &guard0)
            .await
            .expect("subscribe");
    let arrival = crate::distributed_integration::phaser_wire_arrival::arrive(
        &velo0,
        &rig.controller_peer,
        &guard0,
        GateId(0),
        RegistrationDeadline::after(Duration::from_secs(5)),
    )
    .await
    .expect("arrive 0");
    assert!(!arrival.ready, "member 1 has not arrived");

    // The controller's liveness exclusion removes member 1: the open gate
    // completes rather than deadlocking, and the transition publishes.
    let outcome = rig
        .phaser
        .exclude_member(
            1,
            aiperf_engine::distributed::phaser::MemberExcusal::Liveness,
        )
        .expect("excuse member 1");
    assert!(outcome.newly_excused);
    let generation = sub
        .await_phase_advance("profiling")
        .await
        .expect("gate completion pushed live");
    assert_eq!(generation, 2);
}

/// A missing planned member blocks its gate; finalization closes the waiter
/// without ever publishing the gate's transition.
#[tokio::test]
async fn missing_planned_member_blocks_the_gate_until_finalize() {
    let rig = controller_rig(2, 2).await;
    rig.phaser
        .open_gate(GateId(0), PhaseTransition::PhaseAdvance("profiling".into()))
        .expect("open gate");
    rig.phaser.advance(PhaseTransition::Started);

    let (velo0, guard0) = rig.worker(0).await;
    let mut sub =
        PhaserClient::subscribe_for_probe(velo0.clone(), &rig.controller_peer, 0, &guard0)
            .await
            .expect("subscribe");
    crate::distributed_integration::phaser_wire_arrival::arrive(
        &velo0,
        &rig.controller_peer,
        &guard0,
        GateId(0),
        RegistrationDeadline::after(Duration::from_secs(5)),
    )
    .await
    .expect("arrive 0");

    rig.phaser.finalize();
    assert_eq!(
        sub.await_phase_advance("profiling").await,
        Err(aiperf_engine::distributed::phaser::PhaserClosed),
        "the waiter fails closed; the gate never published"
    );
    assert_eq!(
        rig.phaser.gate_status(GateId(0)).expect("status").completed,
        None
    );
}
