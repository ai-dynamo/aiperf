// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for the custom staged-byte pull engine, over real Velo
//! loopback connections.
//!
//! The Velo instances are built in the factory shape the experiment runs on:
//! no built-in `_rv_*` rendezvous handlers and eager large payloads. The engine
//! frames under the registry's allocated pull purposes (37–42). The `Pair`
//! fixture runs the guard in token mode; the `*_under_mac` tests run real MAC
//! sessions — keys derived through the actual challenge/proof handshake — and
//! cover round trips, a foreign caller, replay, and tamper.

use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize};
use std::time::Duration;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::protocol::controller::join::{RunToken, TrustMode};
use aiperf_engine::distributed::admitted_session::AdmittedSessionGuard;
use aiperf_engine::distributed::join::binding::RegistrationBinding;
use aiperf_engine::distributed::join::mac::{
    MacFrame, MacPurpose, MacPurposeReceiver, MacPurposeSender, SessionKeys, SessionSide,
};
use aiperf_engine::distributed::join::{
    BuildIdentity, CompatibilityDescriptor, JOIN_VERSION, JoinAuthority, JoinRequest, MemberId,
    RUN_PROTOCOL_VERSION,
};
use aiperf_engine::distributed::rendezvous_pull::{
    HANDLER_CHUNK, HANDLER_METADATA, HANDLER_RELEASE, PullEngine, PullError, PullLimits,
    TransferDescriptor, TransferKind,
};
use bytes::Bytes;
use velo::Velo;
use velo::transports::tcp::TcpTransportBuilder;

/// A node in the factory shape: no bare rendezvous routes, eager payloads.
/// Two lanes so the concurrency test can run a control send beside a pull.
async fn node() -> Arc<Velo> {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let transport = TcpTransportBuilder::new()
        .from_listener(listener)
        .unwrap()
        .lanes(2)
        .build()
        .unwrap();
    Velo::builder()
        .add_transport(Arc::new(transport))
        .install_rendezvous_handlers(false)
        .large_payload_staging(velo::TransparentStaging::Disabled)
        .build()
        .await
        .unwrap()
}

/// Mint a real MAC session key pair for one worker group through the actual
/// challenge/proof handshake — the same deterministic derivation the join
/// exchange performs, driven directly so the factory shape stays minimal.
/// Returns the session id, the worker-side keys, and the controller-side keys.
/// The derivation is deterministic per request, so a second call with the same
/// group yields an identical key stream — the replay tests use that to mint a
/// competing sender. The registration binding is synthetic (fixed addresses):
/// this fixture proves crypto, purpose, and replay, not the full wire join.
fn mac_session(group: u32) -> ([u8; 16], SessionKeys, SessionKeys) {
    fn compatibility() -> CompatibilityDescriptor {
        CompatibilityDescriptor {
            join_version: JOIN_VERSION,
            run_protocol_version: RUN_PROTOCOL_VERSION,
            build: BuildIdentity {
                source_tree: [1; 32],
                lockfile: [2; 32],
                features: [3; 32],
            },
            capabilities: 7,
            config_digest: [4; 32],
            credit_flow: false,
        }
    }
    let mut session_id = [0; 16];
    session_id[..4].copy_from_slice(&(group + 1).to_le_bytes());
    let token = RunToken::parse("0123456789abcdef0123456789abcdef").unwrap();
    let request = JoinRequest {
        run_id: [1; 16],
        member: MemberId::WorkerGroup(group),
        session_id,
        client_nonce: [3; 32],
        incarnation: 1,
        trust: TrustMode::Mac,
        registration_binding: RegistrationBinding::new(
            &[1; 16],
            b"worker",
            &[2; 16],
            b"controller",
            None,
        )
        .unwrap(),
        compatibility: compatibility(),
    };
    let authority =
        JoinAuthority::new([1; 16], TrustMode::Mac, token.clone(), compatibility()).unwrap();
    let challenge = authority.mac_challenge(&request).unwrap();
    let (proof, worker_keys) = challenge.respond(&token, &request).unwrap();
    let (_verified, controller_keys) = authority
        .authenticate_mac(request, &challenge, &proof)
        .unwrap();
    (session_id, worker_keys, controller_keys)
}

/// One controller/worker pair with committed sessions on both sides.
struct Pair {
    controller_velo: Arc<Velo>,
    worker_velo: Arc<Velo>,
    controller_guard: Arc<AdmittedSessionGuard>,
    controller: Rc<PullEngine>,
    worker: Rc<PullEngine>,
    controller_clock: Rc<SimClock>,
}

impl Pair {
    async fn new() -> Self {
        Self::with_trust(TrustMode::Token).await
    }

    async fn with_trust(trust: TrustMode) -> Self {
        let controller_velo = node().await;
        let worker_velo = node().await;
        controller_velo
            .register_peer(worker_velo.messenger().peer_info())
            .unwrap();
        worker_velo
            .register_peer(controller_velo.messenger().peer_info())
            .unwrap();

        let controller_guard = AdmittedSessionGuard::controller(trust, 2).unwrap();
        let worker_guard = AdmittedSessionGuard::worker(trust, 0).unwrap();
        let (session_id, worker_keys, controller_keys) = match trust {
            TrustMode::Token => ([1; 16], None, None),
            TrustMode::Mac => {
                let (id, worker, controller) = mac_session(0);
                (id, Some(worker), Some(controller))
            }
        };
        controller_guard
            .prepare(
                MemberId::WorkerGroup(0),
                session_id,
                worker_velo.messenger().peer_info(),
                controller_keys,
            )
            .unwrap()
            .commit();
        worker_guard
            .prepare(
                MemberId::WorkerGroup(0),
                session_id,
                controller_velo.messenger().peer_info(),
                worker_keys,
            )
            .unwrap()
            .commit();

        let controller_clock = Rc::new(SimClock::new());
        let worker_clock = Rc::new(SimClock::new());
        let controller = Rc::new(
            PullEngine::new(
                Arc::clone(&controller_velo),
                Arc::clone(&controller_guard),
                Rc::clone(&controller_clock) as Rc<dyn Clock>,
                PullLimits::default(),
            )
            .unwrap(),
        );
        let worker = Rc::new(
            PullEngine::new(
                Arc::clone(&worker_velo),
                worker_guard,
                Rc::clone(&worker_clock) as Rc<dyn Clock>,
                PullLimits::default(),
            )
            .unwrap(),
        );
        Self {
            controller_velo,
            worker_velo,
            controller_guard,
            controller,
            worker,
            controller_clock,
        }
    }

    async fn shutdown(self) {
        self.controller_velo
            .shutdown(velo::ShutdownPolicy::Timeout(Duration::from_secs(1)))
            .await;
        self.worker_velo
            .shutdown(velo::ShutdownPolicy::Timeout(Duration::from_secs(1)))
            .await;
    }
}

/// A worker group with no session at the controller: a foreign caller.
async fn foreign_worker(controller_velo: &Velo, trust: TrustMode) -> (Arc<Velo>, Rc<PullEngine>) {
    let rogue_velo = node().await;
    rogue_velo
        .register_peer(controller_velo.messenger().peer_info())
        .unwrap();
    controller_velo
        .register_peer(rogue_velo.messenger().peer_info())
        .unwrap();
    // The rogue's own guard holds a session to the controller's address, but
    // the controller never admitted it. Under MAC its keys are honestly
    // derived for its own session; the refusal is the missing admission.
    let rogue_guard = AdmittedSessionGuard::worker(trust, 0).unwrap();
    let (session_id, keys) = match trust {
        TrustMode::Token => ([9; 16], None),
        TrustMode::Mac => {
            let (id, worker, _controller) = mac_session(9);
            (id, Some(worker))
        }
    };
    rogue_guard
        .prepare(
            MemberId::WorkerGroup(0),
            session_id,
            controller_velo.messenger().peer_info(),
            keys,
        )
        .unwrap()
        .commit();
    let clock = Rc::new(SimClock::new());
    let rogue = Rc::new(
        PullEngine::new(
            Arc::clone(&rogue_velo),
            rogue_guard,
            clock,
            PullLimits::default(),
        )
        .unwrap(),
    );
    (rogue_velo, rogue)
}

#[tokio::test(flavor = "current_thread")]
async fn a_dataset_pull_round_trips_byte_exact() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::new().await;
            let body = Bytes::from((0..200_000u32).map(|i| (i % 251) as u8).collect::<Vec<_>>());
            let descriptor = pair
                .controller
                .stage_dataset(body.clone(), pair.worker_velo.instance_id())
                .unwrap();

            let pulled = pair.worker.pull(&descriptor).await.unwrap();
            assert_eq!(pulled, body, "the body must arrive byte-identical");
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_foreign_caller_is_refused_before_any_work() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::new().await;
            let (rogue_velo, rogue) = foreign_worker(&pair.controller_velo, TrustMode::Token).await;
            let body = Bytes::from_static(b"admitted content");
            let descriptor = pair
                .controller
                .stage_dataset(body.clone(), pair.worker_velo.instance_id())
                .unwrap();
            let err = rogue
                .pull(&descriptor)
                .await
                .expect_err("a caller the owner never admitted must fail");
            // The actual cause is the admission refusal at the owner's guard —
            // never a generic network error standing in as an auth proof.
            assert!(
                err.to_string().contains("admission") || err.to_string().contains("uthentication"),
                "unexpected error: {err}"
            );
            // The refused foreign call touched nothing: the legitimate
            // consumer still pulls.
            let pulled = pair.worker.pull(&descriptor).await.unwrap();
            assert_eq!(pulled, body);
            rogue_velo
                .shutdown(velo::ShutdownPolicy::Timeout(Duration::from_secs(1)))
                .await;
            pair.shutdown().await;
        })
        .await;
}

/// A second admitted worker (group 1) with sessions committed on both sides.
async fn second_worker(pair: &Pair, trust: TrustMode) -> (Arc<Velo>, Rc<PullEngine>) {
    let other_velo = node().await;
    other_velo
        .register_peer(pair.controller_velo.messenger().peer_info())
        .unwrap();
    pair.controller_velo
        .register_peer(other_velo.messenger().peer_info())
        .unwrap();
    let other_guard = AdmittedSessionGuard::worker(trust, 1).unwrap();
    let (session_id, worker_keys, controller_keys) = match trust {
        TrustMode::Token => ([2; 16], None, None),
        TrustMode::Mac => {
            let (id, worker, controller) = mac_session(1);
            (id, Some(worker), Some(controller))
        }
    };
    other_guard
        .prepare(
            MemberId::WorkerGroup(1),
            session_id,
            pair.controller_velo.messenger().peer_info(),
            worker_keys,
        )
        .unwrap()
        .commit();
    pair.controller_guard
        .prepare(
            MemberId::WorkerGroup(1),
            session_id,
            other_velo.messenger().peer_info(),
            controller_keys,
        )
        .unwrap()
        .commit();
    let clock = Rc::new(SimClock::new());
    let other = Rc::new(
        PullEngine::new(
            Arc::clone(&other_velo),
            other_guard,
            clock,
            PullLimits::default(),
        )
        .unwrap(),
    );
    (other_velo, other)
}

#[tokio::test(flavor = "current_thread")]
async fn the_wrong_consumer_is_refused() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::new().await;
            let (other_velo, other) = second_worker(&pair, TrustMode::Token).await;

            let body = Bytes::from_static(b"for the first worker only");
            let descriptor = pair
                .controller
                .stage_dataset(body.clone(), pair.worker_velo.instance_id())
                .unwrap();
            let err = other
                .pull(&descriptor)
                .await
                .expect_err("a different admitted consumer must not read it");
            // The refusal is the sealed Refused reply, not a transport error.
            assert!(
                matches!(&err, PullError::Admission(cause) if cause == "refused"),
                "unexpected error: {err}"
            );
            // The refusal mutated nothing: the legitimate consumer still pulls.
            let pulled = pair.worker.pull(&descriptor).await.unwrap();
            assert_eq!(pulled, body);
            other_velo
                .shutdown(velo::ShutdownPolicy::Timeout(Duration::from_secs(1)))
                .await;
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn an_artifact_pull_round_trips_in_the_reverse_direction() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::new().await;
            let body = Bytes::from((0..150_000u32).map(|i| (i % 239) as u8).collect::<Vec<_>>());
            // The worker owns artifacts; the controller pulls.
            let descriptor = pair
                .worker
                .stage_artifact(body.clone(), pair.controller_velo.instance_id())
                .unwrap();
            let pulled = pair.controller.pull(&descriptor).await.unwrap();
            assert_eq!(pulled, body);
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn an_expired_transfer_is_reclaimed_without_a_release() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::new().await;
            let body = Bytes::from_static(b"unread");
            let descriptor = pair
                .controller
                .stage_dataset(body, pair.worker_velo.instance_id())
                .unwrap();
            // Causal ordering, not a fixed number of yields: the reaper must
            // be parked on its first virtual sleep BEFORE the clock moves.
            // Clock::sleep takes a relative duration, so a sleep scheduled
            // only after the advance would measure the TTL from the advanced
            // now and never fire here.
            for _ in 0..100 {
                if pair.controller_clock.has_sleepers() {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert!(
                pair.controller_clock.has_sleepers(),
                "the reaper never parked on its virtual sleep"
            );
            // Advance exactly to the TTL: advance_to wakes sleepers whose
            // deadline is <= now, and the sweep reclaims entries with
            // now - staged_at >= ttl.
            pair.controller_clock.advance_to(300_000_000_000);
            // The reclaim must actually happen before the pull: yield until
            // the staged entry is observed gone.
            for _ in 0..100 {
                if pair
                    .controller
                    .handle()
                    .staged_descriptor(MemberId::WorkerGroup(0))
                    .is_none()
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert!(
                pair.controller
                    .handle()
                    .staged_descriptor(MemberId::WorkerGroup(0))
                    .is_none(),
                "the reaper never reclaimed the expired transfer"
            );
            // The staged entry is gone, so a pull is refused at metadata with
            // the sealed Refused reply — not a transport error.
            let err = pair
                .worker
                .pull(&descriptor)
                .await
                .expect_err("an expired transfer must not be served");
            assert!(
                matches!(&err, PullError::Admission(cause) if cause == "refused"),
                "unexpected error: {err}"
            );
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn release_is_idempotent() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::new().await;
            let body = Bytes::from_static(b"staged");
            let descriptor = pair
                .controller
                .stage_dataset(body, pair.worker_velo.instance_id())
                .unwrap();
            pair.worker.release(&descriptor).await.unwrap();
            // A replayed release is a successful no-op.
            pair.worker.release(&descriptor).await.unwrap();
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_descriptor_mismatch_is_rejected_before_the_body_moves() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::new().await;
            let body = Bytes::from_static(b"real content");
            let mut descriptor = pair
                .controller
                .stage_dataset(body, pair.worker_velo.instance_id())
                .unwrap();
            descriptor.checksum[0] ^= 0xFF;
            let err = pair
                .worker
                .pull(&descriptor)
                .await
                .expect_err("a tampered descriptor must fail at metadata");
            assert!(
                matches!(err, PullError::DescriptorMismatch),
                "unexpected error: {err}"
            );
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn two_pulls_serialize_per_operation_and_both_complete() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::new().await;
            let body_a = Bytes::from((0..80_000u32).map(|i| (i % 251) as u8).collect::<Vec<_>>());
            let body_b = Bytes::from((0..80_000u32).map(|i| (i % 239) as u8).collect::<Vec<_>>());
            let first = pair
                .controller
                .stage_dataset(body_a.clone(), pair.worker_velo.instance_id())
                .unwrap();
            let second = pair
                .controller
                .stage_dataset(body_b.clone(), pair.worker_velo.instance_id())
                .unwrap();
            // Two concurrent pulls of different transfers both complete; the
            // per-operation custody keeps each RPC in flight alone.
            let (a, b) = tokio::join!(pair.worker.pull(&first), pair.worker.pull(&second));
            assert_eq!(a.unwrap(), body_a);
            assert_eq!(b.unwrap(), body_b);
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_second_stage_never_destroys_the_first_transfer() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::new().await;
            let first_body = Bytes::from_static(b"the original transfer");
            let first = pair
                .controller
                .stage_dataset(first_body.clone(), pair.worker_velo.instance_id())
                .unwrap();
            // A second stage for the same consumer, then a failed oversize
            // stage: neither may destroy the original.
            let _second = pair
                .controller
                .stage_dataset(
                    Bytes::from_static(b"the second transfer"),
                    pair.worker_velo.instance_id(),
                )
                .unwrap();
            let oversize = Bytes::from(vec![0u8; 65 * 1024 * 1024]);
            let err = pair
                .controller
                .stage_dataset(oversize, pair.worker_velo.instance_id());
            assert!(err.is_err(), "the oversize stage must be refused");
            let pulled = pair.worker.pull(&first).await.unwrap();
            assert_eq!(pulled, first_body, "the original must still pull");
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn teardown_stops_the_reaper_without_advancing_the_clock() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::new().await;
            let body = Bytes::from_static(b"staged and abandoned");
            let _descriptor = pair
                .controller
                .stage_dataset(body, pair.worker_velo.instance_id())
                .unwrap();
            // The reaper must have parked its first virtual sleep before we
            // tear down, or this test proves nothing about the cancel path.
            tokio::task::yield_now().await;
            assert!(
                pair.controller_clock.has_sleepers(),
                "the reaper never started its virtual sleep"
            );
            // Teardown cancels the reaper; shutdown awaits its exit. The
            // injected clock never advances, so this returning at all proves
            // the reaper did not wait out its virtual sleep. The wall-clock
            // timeout is only the safety net against a hung task.
            tokio::time::timeout(Duration::from_secs(5), pair.controller.shutdown())
                .await
                .expect("the reaper must exit on cancellation, promptly");
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_pull_does_not_interfere_with_a_concurrent_control_send() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::new().await;
            pair.worker_velo
                .register_handler(
                    velo::Handler::unary_handler("control_echo", |ctx| Ok(Some(ctx.payload)))
                        .build(),
                )
                .unwrap();
            let body = Bytes::from((0..120_000u32).map(|i| (i % 241) as u8).collect::<Vec<_>>());
            let descriptor = pair
                .controller
                .stage_dataset(body.clone(), pair.worker_velo.instance_id())
                .unwrap();
            // A concurrent send on the other lane: neither the pull nor the
            // control echo may disturb the other.
            let control = pair
                .controller_velo
                .unary("control_echo")
                .unwrap()
                .raw_payload(Bytes::from_static(b"lane1"))
                .instance(pair.worker_velo.instance_id())
                .lane(1)
                .send();
            let (pulled, echoed) = tokio::join!(pair.worker.pull(&descriptor), control);
            assert_eq!(pulled.unwrap(), body);
            assert_eq!(echoed.unwrap(), Bytes::from_static(b"lane1"));
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_dataset_pull_round_trips_byte_exact_under_mac() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::with_trust(TrustMode::Mac).await;
            let body = Bytes::from((0..200_000u32).map(|i| (i % 251) as u8).collect::<Vec<_>>());
            let descriptor = pair
                .controller
                .stage_dataset(body.clone(), pair.worker_velo.instance_id())
                .unwrap();

            let pulled = pair.worker.pull(&descriptor).await.unwrap();
            assert_eq!(pulled, body, "the body must arrive byte-identical");
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn an_artifact_pull_round_trips_in_the_reverse_direction_under_mac() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::with_trust(TrustMode::Mac).await;
            let body = Bytes::from((0..150_000u32).map(|i| (i % 239) as u8).collect::<Vec<_>>());
            let descriptor = pair
                .worker
                .stage_artifact(body.clone(), pair.controller_velo.instance_id())
                .unwrap();
            let pulled = pair.controller.pull(&descriptor).await.unwrap();
            assert_eq!(pulled, body);
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_foreign_caller_is_refused_before_any_work_under_mac() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::with_trust(TrustMode::Mac).await;
            let (rogue_velo, rogue) = foreign_worker(&pair.controller_velo, TrustMode::Mac).await;
            let body = Bytes::from_static(b"admitted content");
            let descriptor = pair
                .controller
                .stage_dataset(body.clone(), pair.worker_velo.instance_id())
                .unwrap();
            let err = rogue
                .pull(&descriptor)
                .await
                .expect_err("a caller the owner never admitted must fail");
            // The actual cause is the admission refusal at the owner's guard —
            // never a generic network error standing in as an auth proof.
            assert!(
                err.to_string().contains("admission") || err.to_string().contains("uthentication"),
                "unexpected error: {err}"
            );
            // The refused foreign call touched nothing: the legitimate
            // consumer still pulls.
            let pulled = pair.worker.pull(&descriptor).await.unwrap();
            assert_eq!(pulled, body);
            rogue_velo
                .shutdown(velo::ShutdownPolicy::Timeout(Duration::from_secs(1)))
                .await;
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_replayed_metadata_frame_is_refused() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::with_trust(TrustMode::Mac).await;
            let descriptor = pair
                .controller
                .stage_dataset(
                    Bytes::from_static(b"replay target"),
                    pair.worker_velo.instance_id(),
                )
                .unwrap();
            // A wire replay needs a second sender over the SAME key stream:
            // the derivation is deterministic per request, so a fresh copy of
            // the worker's keys mints a sender whose sequence restarts at 0.
            let (_session, attacker_keys, _controller_keys) = mac_session(0);
            let mut channels = attacker_keys.into_channels(SessionSide::Worker);
            let mut sender = channels
                .take_sender(MacPurpose::PullMetadataRequest)
                .unwrap();
            let mut sealed = None;
            sender
                .submit(&descriptor.transfer_id.to_be_bytes(), |frame| {
                    sealed = Some(frame.encode());
                    async {}
                })
                .await
                .unwrap();
            let sealed = sealed.unwrap();
            // The fresh frame authenticates and is served...
            pair.worker_velo
                .unary(HANDLER_METADATA)
                .unwrap()
                .raw_payload(Bytes::from(sealed.clone()))
                .instance(pair.controller_velo.instance_id())
                .send()
                .await
                .expect("a fresh authenticated frame is served");
            // ...and its verbatim replay is refused by the purpose window.
            let replayed = pair
                .worker_velo
                .unary(HANDLER_METADATA)
                .unwrap()
                .raw_payload(Bytes::from(sealed))
                .instance(pair.controller_velo.instance_id())
                .send()
                .await;
            assert!(replayed.is_err(), "a replayed frame must be refused");
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_tampered_frame_is_refused_before_any_work() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::with_trust(TrustMode::Mac).await;
            let body = Bytes::from_static(b"integrity checked");
            let descriptor = pair
                .controller
                .stage_dataset(body.clone(), pair.worker_velo.instance_id())
                .unwrap();
            let (_session, attacker_keys, _controller_keys) = mac_session(0);
            let mut channels = attacker_keys.into_channels(SessionSide::Worker);
            let mut sender = channels
                .take_sender(MacPurpose::PullMetadataRequest)
                .unwrap();
            let mut sealed = None;
            sender
                .submit(&descriptor.transfer_id.to_be_bytes(), |frame| {
                    sealed = Some(frame.encode());
                    async {}
                })
                .await
                .unwrap();
            let mut tampered = sealed.unwrap();
            // Flip one payload byte (past the fixed header): the frame's
            // authenticator covers the payload, so the open fails before
            // decode, lookup, or allocation.
            let last = tampered.len() - 1;
            tampered[last] ^= 0xFF;
            let result = pair
                .worker_velo
                .unary(HANDLER_METADATA)
                .unwrap()
                .raw_payload(Bytes::from(tampered))
                .instance(pair.controller_velo.instance_id())
                .send()
                .await;
            assert!(
                result.is_err(),
                "a tampered frame fails authentication before any work"
            );
            // The refused frame consumed nothing: the legitimate pull works.
            let pulled = pair.worker.pull(&descriptor).await.unwrap();
            assert_eq!(pulled, body);
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn the_wrong_consumer_is_refused_under_mac() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::with_trust(TrustMode::Mac).await;
            let (other_velo, other) = second_worker(&pair, TrustMode::Mac).await;

            let body = Bytes::from_static(b"for the first worker only");
            let descriptor = pair
                .controller
                .stage_dataset(body.clone(), pair.worker_velo.instance_id())
                .unwrap();
            let err = other
                .pull(&descriptor)
                .await
                .expect_err("a different admitted consumer must not read it");
            // The refusal is the sealed Refused reply, not a transport error —
            // proof the single authentication at entry survives the semantic
            // refusal under MAC.
            assert!(
                matches!(&err, PullError::Admission(cause) if cause == "refused"),
                "unexpected error: {err}"
            );
            // The refusal mutated nothing: the legitimate consumer still pulls.
            let pulled = pair.worker.pull(&descriptor).await.unwrap();
            assert_eq!(pulled, body);
            other_velo
                .shutdown(velo::ShutdownPolicy::Timeout(Duration::from_secs(1)))
                .await;
            pair.shutdown().await;
        })
        .await;
}

/// The release authorization boundary: an admitted peer that is not the
/// transfer's consumer gets the sealed refusal as an explicit error — a denied
/// action is never acknowledged as success — and nothing is freed: the entry
/// stays staged and the legitimate consumer's pull still completes.
async fn wrong_consumer_release_case(trust: TrustMode) {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::with_trust(trust).await;
            let (other_velo, other) = second_worker(&pair, trust).await;
            let body = Bytes::from_static(b"not yours to release");
            let descriptor = pair
                .controller
                .stage_dataset(body.clone(), pair.worker_velo.instance_id())
                .unwrap();
            let err = other
                .release(&descriptor)
                .await
                .expect_err("a denied release must not be acknowledged as success");
            assert!(
                matches!(&err, PullError::Admission(cause) if cause == "release refused"),
                "the sealed refusal must surface: {err}"
            );
            // No counter or store mutation: the entry is still staged...
            assert!(
                pair.controller
                    .handle()
                    .staged_descriptor(MemberId::WorkerGroup(0))
                    .is_some(),
                "an unauthorized release must not free the transfer"
            );
            // ...and the legitimate consumer still pulls (which releases it).
            let pulled = pair.worker.pull(&descriptor).await.unwrap();
            assert_eq!(pulled, body);
            assert!(
                pair.controller
                    .handle()
                    .staged_descriptor(MemberId::WorkerGroup(0))
                    .is_none(),
                "the legitimate pull releases the transfer"
            );
            other_velo
                .shutdown(velo::ShutdownPolicy::Timeout(Duration::from_secs(1)))
                .await;
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn the_wrong_consumer_cannot_release_anothers_transfer() {
    wrong_consumer_release_case(TrustMode::Token).await;
}

#[tokio::test(flavor = "current_thread")]
async fn the_wrong_consumer_cannot_release_anothers_transfer_under_mac() {
    wrong_consumer_release_case(TrustMode::Mac).await;
}

/// A raw purpose sender and the matching reply receiver over a second copy of
/// the worker's key stream (the derivation is deterministic per request).
fn attacker_channels(
    request: MacPurpose,
    reply: MacPurpose,
) -> (MacPurposeSender, MacPurposeReceiver) {
    let (_session, worker_keys, _controller_keys) = mac_session(0);
    let mut channels = worker_keys.into_channels(SessionSide::Worker);
    let sender = channels.take_sender(request).unwrap();
    let receiver = channels.take_receiver(reply).unwrap();
    (sender, receiver)
}

/// Seal `body` under the request purpose, send it raw on the worker's admitted
/// connection, and open the sealed reply with the matching receiver. An
/// authenticated request ALWAYS gets a sealed reply — a handler error here
/// means the refusal path failed to frame it.
async fn raw_round_trip(
    pair: &Pair,
    sender: &mut MacPurposeSender,
    receiver: &mut MacPurposeReceiver,
    handler: &'static str,
    body: &[u8],
) -> Vec<u8> {
    let mut sealed = None;
    sender
        .submit(body, |frame| {
            sealed = Some(frame.encode());
            async {}
        })
        .await
        .unwrap();
    let reply = pair
        .worker_velo
        .unary(handler)
        .unwrap()
        .raw_payload(Bytes::from(sealed.unwrap()))
        .instance(pair.controller_velo.instance_id())
        .send()
        .await
        .expect("an authenticated request always gets a sealed reply");
    receiver.open(MacFrame::decode(&reply).unwrap()).unwrap()
}

#[tokio::test(flavor = "current_thread")]
async fn a_malformed_metadata_request_gets_a_sealed_refusal_under_mac() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::with_trust(TrustMode::Mac).await;
            let descriptor = pair
                .controller
                .stage_dataset(
                    Bytes::from_static(b"shape checked"),
                    pair.worker_velo.instance_id(),
                )
                .unwrap();
            let (mut sender, mut receiver) = attacker_channels(
                MacPurpose::PullMetadataRequest,
                MacPurpose::PullMetadataReply,
            );
            // A three-byte body is authenticated but malformed: the refusal is
            // a sealed Refused reply...
            let refused = raw_round_trip(
                &pair,
                &mut sender,
                &mut receiver,
                HANDLER_METADATA,
                &[1, 2, 3],
            )
            .await;
            assert_eq!(refused, vec![0], "the malformed request is refused");
            // ...and the single open per request leaves the purpose's sequence
            // stream intact: the legitimate follow-up is served.
            let ready = raw_round_trip(
                &pair,
                &mut sender,
                &mut receiver,
                HANDLER_METADATA,
                &descriptor.transfer_id.to_be_bytes(),
            )
            .await;
            assert_eq!(
                ready.first(),
                Some(&1),
                "the legitimate follow-up is served"
            );
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_malformed_chunk_request_gets_a_sealed_refusal_under_mac() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::with_trust(TrustMode::Mac).await;
            let descriptor = pair
                .controller
                .stage_dataset(
                    Bytes::from_static(b"chunked content for the malformed test"),
                    pair.worker_velo.instance_id(),
                )
                .unwrap();
            let (mut sender, mut receiver) =
                attacker_channels(MacPurpose::PullChunkRequest, MacPurpose::PullChunkReply);
            // A five-byte body is authenticated but malformed (a chunk request
            // is exactly 12 bytes): sealed refusal, then a valid chunk follows.
            let refused = raw_round_trip(
                &pair,
                &mut sender,
                &mut receiver,
                HANDLER_CHUNK,
                &[1, 2, 3, 4, 5],
            )
            .await;
            assert_eq!(refused, vec![0], "the malformed chunk request is refused");
            let mut valid = descriptor.transfer_id.to_be_bytes().to_vec();
            valid.extend_from_slice(&0u32.to_be_bytes());
            let data =
                raw_round_trip(&pair, &mut sender, &mut receiver, HANDLER_CHUNK, &valid).await;
            assert_eq!(data.first(), Some(&1), "the legitimate chunk is served");
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_malformed_release_request_gets_a_sealed_refusal_under_mac() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::with_trust(TrustMode::Mac).await;
            let descriptor = pair
                .controller
                .stage_dataset(
                    Bytes::from_static(b"release shape checked"),
                    pair.worker_velo.instance_id(),
                )
                .unwrap();
            let (mut sender, mut receiver) =
                attacker_channels(MacPurpose::PullReleaseRequest, MacPurpose::PullReleaseReply);
            // Malformed (not 8 bytes): sealed not-freed reply; the transfer
            // stays staged. The valid follow-up frees it.
            let refused = raw_round_trip(
                &pair,
                &mut sender,
                &mut receiver,
                HANDLER_RELEASE,
                &[7, 7, 7],
            )
            .await;
            assert_eq!(refused, vec![0], "the malformed release is refused");
            assert!(
                pair.controller
                    .handle()
                    .staged_descriptor(MemberId::WorkerGroup(0))
                    .is_some(),
                "a malformed release frees nothing"
            );
            let freed = raw_round_trip(
                &pair,
                &mut sender,
                &mut receiver,
                HANDLER_RELEASE,
                &descriptor.transfer_id.to_be_bytes(),
            )
            .await;
            assert_eq!(freed, vec![1], "the legitimate follow-up frees it");
            pair.shutdown().await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn an_expired_transfer_is_refused_with_a_sealed_reply_under_mac() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::with_trust(TrustMode::Mac).await;
            let descriptor = pair
                .controller
                .stage_dataset(
                    Bytes::from_static(b"unread"),
                    pair.worker_velo.instance_id(),
                )
                .unwrap();
            // Causal expiry, as in the token test: the reaper parks first,
            // the clock advances to the TTL, the reclaim is observed.
            for _ in 0..100 {
                if pair.controller_clock.has_sleepers() {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert!(
                pair.controller_clock.has_sleepers(),
                "the reaper never parked on its virtual sleep"
            );
            pair.controller_clock.advance_to(300_000_000_000);
            for _ in 0..100 {
                if pair
                    .controller
                    .handle()
                    .staged_descriptor(MemberId::WorkerGroup(0))
                    .is_none()
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
            let err = pair
                .worker
                .pull(&descriptor)
                .await
                .expect_err("an expired transfer must not be served");
            assert!(
                matches!(&err, PullError::Admission(cause) if cause == "refused"),
                "the expired transfer must be a sealed refusal: {err}"
            );
            pair.shutdown().await;
        })
        .await;
}

// ── Descriptor and wire-length bounds ───────────────────────────────────────

#[tokio::test(flavor = "current_thread")]
async fn malformed_descriptors_are_refused_before_any_rpc() {
    tokio::task::LocalSet::new()
        .run_until(async {
            let pair = Pair::new().await;
            let body = Bytes::from_static(b"small but real");
            let descriptor = pair
                .controller
                .stage_dataset(body.clone(), pair.worker_velo.instance_id())
                .unwrap();

            let mut zero_chunk_len = descriptor.clone();
            zero_chunk_len.chunk_len = 0;
            assert!(
                matches!(
                    pair.worker.pull(&zero_chunk_len).await,
                    Err(PullError::Limit(_))
                ),
                "a zero chunk_len must be refused before any RPC"
            );

            let mut count_overflow = descriptor.clone();
            count_overflow.chunk_count = u32::MAX;
            assert!(
                matches!(
                    pair.worker.pull(&count_overflow).await,
                    Err(PullError::DescriptorMismatch)
                ),
                "a chunk_count that cannot follow from the total is refused"
            );

            let mut inconsistent = descriptor.clone();
            inconsistent.chunk_count += 1;
            assert!(
                matches!(
                    pair.worker.pull(&inconsistent).await,
                    Err(PullError::DescriptorMismatch)
                ),
                "a chunk_count off by one is refused"
            );

            let mut oversize = descriptor.clone();
            oversize.total_len = PullLimits::default().max_staged_bytes as u64 + 1;
            assert!(
                matches!(pair.worker.pull(&oversize).await, Err(PullError::Limit(_))),
                "a total over the staged-bytes cap is refused"
            );

            // None of the refused pulls touched the staged transfer...
            assert!(
                pair.controller
                    .handle()
                    .staged_descriptor(MemberId::WorkerGroup(0))
                    .is_some(),
                "a refused pull must not free the transfer"
            );
            // ...and the legitimate descriptor still pulls.
            let pulled = pair.worker.pull(&descriptor).await.unwrap();
            assert_eq!(pulled, body);
            pair.shutdown().await;
        })
        .await;
}

/// A fake token-mode owner serving crafted chunk replies over the real wire.
/// The metadata reply is consistent with the descriptor the test pulls, so
/// the pull fails exactly at the client-side chunk-length check — and the
/// call counter proves it stopped there. `chunk0_len` is the dishonest first
/// chunk's length (a full chunk is 64).
async fn chunk_length_case(chunk0_len: usize) {
    tokio::task::LocalSet::new()
        .run_until(async {
            let owner_velo = node().await;
            let worker_velo = node().await;
            worker_velo
                .register_peer(owner_velo.messenger().peer_info())
                .unwrap();

            // A 100-byte body, honestly chunked 64 + 36.
            let body: Vec<u8> = (0..100u32).map(|i| (i % 251) as u8).collect();
            let checksum = *blake3::hash(&body).as_bytes();
            let chunk_calls = Arc::new(AtomicUsize::new(0));
            let honest = Arc::new(AtomicBool::new(false));

            let mut metadata = Vec::with_capacity(49);
            metadata.push(1);
            metadata.extend_from_slice(&100u64.to_be_bytes());
            metadata.extend_from_slice(&64u32.to_be_bytes());
            metadata.extend_from_slice(&2u32.to_be_bytes());
            metadata.extend_from_slice(&checksum);
            owner_velo
                .register_handler(
                    velo::Handler::unary_handler(HANDLER_METADATA, move |_ctx| {
                        Ok(Some(Bytes::from(metadata.clone())))
                    })
                    .build(),
                )
                .unwrap();
            {
                let chunk_calls = Arc::clone(&chunk_calls);
                let honest = Arc::clone(&honest);
                let body = body.clone();
                owner_velo
                    .register_handler(
                        velo::Handler::unary_handler(HANDLER_CHUNK, move |ctx| {
                            use std::sync::atomic::Ordering;
                            chunk_calls.fetch_add(1, Ordering::AcqRel);
                            let index =
                                u32::from_be_bytes(ctx.payload[8..12].try_into().unwrap()) as usize;
                            let mut reply = vec![1];
                            let start = index * 64;
                            let end = (start + 64).min(body.len());
                            let slice = if !honest.load(Ordering::Acquire) && index == 0 {
                                &body[..chunk0_len]
                            } else {
                                &body[start..end]
                            };
                            reply.extend_from_slice(slice);
                            Ok(Some(Bytes::from(reply)))
                        })
                        .build(),
                    )
                    .unwrap();
            }
            owner_velo
                .register_handler(
                    velo::Handler::unary_handler(HANDLER_RELEASE, |_ctx| {
                        Ok(Some(Bytes::from_static(&[1])))
                    })
                    .build(),
                )
                .unwrap();

            let worker_guard = AdmittedSessionGuard::worker(TrustMode::Token, 0).unwrap();
            worker_guard
                .prepare(
                    MemberId::WorkerGroup(0),
                    [1; 16],
                    owner_velo.messenger().peer_info(),
                    None,
                )
                .unwrap()
                .commit();
            let clock = Rc::new(SimClock::new());
            let worker = PullEngine::new(
                Arc::clone(&worker_velo),
                worker_guard,
                clock,
                PullLimits::default(),
            )
            .unwrap();

            let descriptor = TransferDescriptor {
                transfer_id: 1,
                kind: TransferKind::Dataset,
                owner_group: None,
                total_len: 100,
                chunk_len: 64,
                chunk_count: 2,
                checksum,
                consumer: worker_velo.instance_id(),
            };
            let err = worker
                .pull(&descriptor)
                .await
                .expect_err("a wrong-length chunk must be rejected");
            assert!(
                matches!(err, PullError::DescriptorMismatch),
                "unexpected error: {err}"
            );
            assert_eq!(
                chunk_calls.load(std::sync::atomic::Ordering::Acquire),
                1,
                "the client stopped at the first bad chunk"
            );

            // The honest follow-up pull completes byte-exact.
            honest.store(true, std::sync::atomic::Ordering::Release);
            let pulled = worker.pull(&descriptor).await.unwrap();
            assert_eq!(pulled.as_ref(), body.as_slice());
            worker_velo
                .shutdown(velo::ShutdownPolicy::Timeout(Duration::from_secs(1)))
                .await;
            owner_velo
                .shutdown(velo::ShutdownPolicy::Timeout(Duration::from_secs(1)))
                .await;
        })
        .await;
}

#[tokio::test(flavor = "current_thread")]
async fn a_short_chunk_is_rejected_at_the_wire() {
    // One byte short of the full 64-byte first chunk.
    chunk_length_case(63).await;
}

#[tokio::test(flavor = "current_thread")]
async fn an_oversized_chunk_is_rejected_at_the_wire() {
    // One byte past the full 64-byte first chunk: the buffer must never grow
    // past the declared total.
    chunk_length_case(65).await;
}
