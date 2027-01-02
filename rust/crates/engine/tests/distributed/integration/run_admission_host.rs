// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual process, socket and lifecycle integration proof.

use aiperf_core::protocol::controller::PrivateBootstrapMaterial;
use aiperf_core::protocol::controller::join::TrustMode;
use aiperf_core::protocol::controller::join::projection::SecretFreeRun;
use aiperf_engine::distributed::admission_probe::{
    Admission, Startup, connection_startup, join_worker,
};
use aiperf_engine::distributed::admitted_session::AdmittedSessionGuard;
use aiperf_engine::distributed::join::MemberId;
use aiperf_engine::distributed::transport::connect::probe::{
    RegistrationDeadline, connect_controller_until,
};
use std::sync::Arc;
use std::time::Duration;

fn credentialed_run() -> aiperf_core::config::model::BenchmarkRun {
    use aiperf_core::config::model::{BenchmarkConfig, endpoint::Endpoint};
    let mut endpoint = Endpoint::materialized("chat", vec!["https://one.test/v1".into()]);
    endpoint.api_key = Some("admission-api-key-canary".into());
    endpoint
        .headers
        .insert("X-Tenant".into(), "admission-benign-header-canary".into());
    aiperf_core::config::model::BenchmarkRun {
        benchmark_id: "admission-fixture".into(),
        artifact_dir: "/tmp/admission-fixture".into(),
        cfg: BenchmarkConfig {
            endpoint: Some(endpoint),
            ..Default::default()
        },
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

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn twenty_worker_groups_admit_concurrently_before_start() {
    use aiperf_engine::distributed::transport::connect::{BindSpec, build_velo};
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let run = credentialed_run();
        let (projection, slots) = SecretFreeRun::extract(&run).unwrap();
        let material = PrivateBootstrapMaterial::generate(trust, slots.clone()).unwrap();
        let worker_material = material.for_worker(slots).unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let coordinate = format!("tcp://{}", listener.local_addr().unwrap());
        let server = build_velo(BindSpec::TcpListener(listener)).await.unwrap();
        let guard = AdmittedSessionGuard::controller(trust, 20).unwrap();
        let state = Admission::prepare(
            &material,
            &projection,
            vec![projection.clone(); 20],
            Arc::clone(&guard),
            aiperf_engine::distributed::phaser::Phaser::with_planned_membership(20),
            None,
        )
        .unwrap();
        state.install(&server).unwrap();
        let workers = futures::future::join_all((0..20).map(|id| {
            let coordinate = &coordinate;
            let worker_material = &worker_material;
            async move {
                let worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
                let deadline = RegistrationDeadline::after(Duration::from_secs(10));
                let connected = connect_controller_until(&worker, coordinate, deadline)
                    .await
                    .unwrap();
                let worker_guard = AdmittedSessionGuard::worker(trust, id).unwrap();
                let mut startup = Startup::default();
                // Loopback workers offer a bearer digest before learning whether
                // the controller has an artifact server. This no-server run must
                // admit both that unused offer and workers with no digest.
                let artifact_digest = (id % 2 == 0).then_some([0x42; 32]);
                let result = join_worker(
                    &worker,
                    &connected,
                    worker_material,
                    &worker_guard,
                    artifact_digest,
                    deadline,
                    &mut startup,
                )
                .await;
                assert!(
                    result.is_ok(),
                    "group {id}: {:?}; {startup:?}",
                    result.err()
                );
                (worker, worker_guard)
            }
        }))
        .await;
        assert_eq!(state.admitted_count(), 20);
        assert_eq!(guard.admitted_peers().len(), 20);
        for (worker, worker_guard) in workers {
            assert_eq!(worker_guard.admitted_peers().len(), 1);
            worker.shutdown(velo::ShutdownPolicy::WaitForever).await;
        }
        server.shutdown(velo::ShutdownPolicy::WaitForever).await;
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn actual_host_admits_both_modes_and_restores_independent_benign_secrets() {
    use aiperf_engine::distributed::transport::connect::{BindSpec, build_velo};
    for trust in [TrustMode::Token, TrustMode::Mac] {
        let run = credentialed_run();
        let inventory = aiperf_core::model::exchange::redact::SecretValues::new([
            "admission-benign-header-canary".into(),
        ]);
        let (projection, slots) = SecretFreeRun::extract_with_inventory(&run, &inventory).unwrap();
        let raw = projection.encode().unwrap();
        assert!(!String::from_utf8(raw).unwrap().contains("canary"));
        let material = PrivateBootstrapMaterial::generate(trust, slots.clone()).unwrap();
        let worker_material = material.for_worker(slots).unwrap();
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let coordinate = format!("tcp://{}", listener.local_addr().unwrap());
        let server = build_velo(BindSpec::TcpListener(listener)).await.unwrap();
        let guard = AdmittedSessionGuard::controller(trust, 1).unwrap();
        let state = Admission::prepare(
            &material,
            &projection,
            vec![projection.clone()],
            Arc::clone(&guard),
            aiperf_engine::distributed::phaser::Phaser::with_planned_membership(1),
            None,
        )
        .unwrap();
        state.install(&server).unwrap();
        let worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
        let connected = connect_controller_until(
            &worker,
            &coordinate,
            RegistrationDeadline::after(Duration::from_secs(3)),
        )
        .await
        .unwrap();
        let worker_guard = AdmittedSessionGuard::worker(trust, 0).unwrap();
        let mut startup = Startup::default();
        let restored = join_worker(
            &worker,
            &connected,
            &worker_material,
            &worker_guard,
            None,
            RegistrationDeadline::after(Duration::from_secs(3)),
            &mut startup,
        )
        .await
        .unwrap();
        assert!(
            connection_startup(&connected).resolve_ns.is_some()
                && connection_startup(&connected).hello_ns.is_some()
        );
        assert!(
            startup.snapshot().metadata_ns.is_some() && startup.snapshot().admission_ns.is_some()
        );
        assert!(
            startup.snapshot().restore_ns.is_some() && startup.snapshot().handler_wait_ns.is_some()
        );
        assert!(
            startup.snapshot().metadata_attempts > 0 && startup.snapshot().admission_attempts > 0
        );
        assert_eq!(
            startup.snapshot().challenge_ns.is_some(),
            trust == TrustMode::Mac
        );
        for (total, wait, refreshes, refresh) in [
            (
                startup.snapshot().metadata_ns,
                startup.snapshot().metadata_handler_wait_ns,
                startup.snapshot().metadata_refresh_attempts,
                startup.snapshot().metadata_refresh_ns,
            ),
            (
                startup.snapshot().challenge_ns,
                startup.snapshot().challenge_handler_wait_ns,
                startup.snapshot().challenge_refresh_attempts,
                startup.snapshot().challenge_refresh_ns,
            ),
            (
                startup.snapshot().admission_ns,
                startup.snapshot().admission_handler_wait_ns,
                startup.snapshot().admission_refresh_attempts,
                startup.snapshot().admission_refresh_ns,
            ),
        ] {
            assert_eq!(wait.is_some(), total.is_some());
            assert_eq!(refresh.is_some(), refreshes != 0);
            if let Some(wait) = wait {
                assert!(wait <= total.unwrap());
                assert!(refresh.unwrap_or(0) <= wait);
            }
        }
        assert_eq!(
            startup.snapshot().handler_wait_ns,
            Some(
                [
                    startup.snapshot().metadata_handler_wait_ns,
                    startup.snapshot().challenge_handler_wait_ns,
                    startup.snapshot().admission_handler_wait_ns,
                ]
                .into_iter()
                .flatten()
                .fold(0u64, u64::saturating_add)
            )
        );
        assert!(!format!("{:?}", startup).contains("canary"));
        let endpoint = restored.run.cfg.endpoint.as_ref().unwrap();
        assert_eq!(
            endpoint.api_key.as_deref(),
            Some("admission-api-key-canary")
        );
        assert_eq!(
            endpoint.headers["X-Tenant"],
            "admission-benign-header-canary"
        );
        assert!(
            restored
                .secret_values
                .contains_text("admission-benign-header-canary")
        );
        assert!(!format!("{:?}", restored.secret_values).contains("canary"));
        assert_eq!(state.admitted_count(), 1);
        assert_eq!(guard.admitted_peers().len(), 1);
        assert_eq!(worker_guard.admitted_peers().len(), 1);
        let original_reply = guard
            .cached_join_reply(MemberId::WorkerGroup(0), restored.admission.session_id)
            .unwrap();
        let _phaser_server =
            aiperf_engine::distributed::transport::phaser_velo::PhaserServer::bind_for_probe(
                server.clone(),
                state.phaser().clone(),
                guard.clone(),
            )
            .unwrap();
        let mut subscription =
            aiperf_engine::distributed::transport::phaser_velo::PhaserClient::subscribe_for_probe(
                worker.clone(),
                connected.peer(),
                0,
                &worker_guard,
            )
            .await
            .unwrap();
        state
            .phaser()
            .advance(aiperf_engine::distributed::phaser::PhaseTransition::Started);
        tokio::time::timeout(Duration::from_secs(3), subscription.await_started())
            .await
            .unwrap()
            .unwrap();

        // The same member identity joining from a NEW process (fresh
        // instance, guard and client nonce) is a restarted incarnation:
        // the controller re-admits it over the committed slot rather than
        // deadlocking against the dead predecessor. Refusal is reserved for
        // a claimant that cannot reproduce the member's derived session
        // identity (covered by the ledger tests).
        let duplicate = build_velo(BindSpec::TcpLoopback).await.unwrap();
        let duplicate_controller = connect_controller_until(
            &duplicate,
            &coordinate,
            RegistrationDeadline::after(Duration::from_secs(3)),
        )
        .await
        .unwrap();
        let duplicate_guard = AdmittedSessionGuard::worker(trust, 0).unwrap();
        let deadline = RegistrationDeadline::after(Duration::from_secs(30));
        let mut rejoin_startup = Startup::default();
        let rejoined = tokio::time::timeout(
            Duration::from_secs(3),
            join_worker(
                &duplicate,
                &duplicate_controller,
                &worker_material,
                &duplicate_guard,
                None,
                deadline,
                &mut rejoin_startup,
            ),
        )
        .await
        .expect("a restarted incarnation re-admits within the registration window")
        .expect("a restarted incarnation of the same member is re-admitted");
        // Same derived session identity, fresh retry bytes: the committed
        // reply was replaced, not replayed.
        assert_eq!(rejoined.admission.session_id, restored.admission.session_id);
        assert_ne!(
            rejoined.admission.request_digest,
            restored.admission.request_digest
        );
        assert_eq!(state.admitted_count(), 1);
        assert_eq!(guard.admitted_peers().len(), 1);
        assert_eq!(duplicate_guard.admitted_peers().len(), 1);
        // The replaced incarnation's route is fenced: the member's admitted
        // peer is now the successor's instance, and the successor's reply —
        // not the stale one — is what the shared session identity caches.
        assert_eq!(
            guard.peer(MemberId::WorkerGroup(0)).unwrap().instance_id(),
            duplicate.instance_id()
        );
        assert_ne!(
            guard
                .cached_join_reply(MemberId::WorkerGroup(0), restored.admission.session_id,)
                .unwrap(),
            original_reply
        );
    }
}
