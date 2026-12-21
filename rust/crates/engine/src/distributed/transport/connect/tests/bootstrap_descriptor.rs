// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Provisional `_hello` responses must never become admission-binding custody.

use super::*;
use std::cell::Cell;

fn messenger_only(peer: &PeerInfo) -> PeerInfo {
    let endpoint = peer.worker_address().get_entry("tcp").unwrap().unwrap();
    let entries = std::collections::BTreeMap::from([("tcp", endpoint.to_vec())]);
    PeerInfo::new(
        peer.instance_id(),
        velo_ext::WorkerAddress::from_encoded(rmp_serde::to_vec(&entries).unwrap()),
    )
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn provisional_hello_is_redialled_before_admission_binding_is_pinned() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let controller = build_velo(BindSpec::TcpListener(listener)).await.unwrap();
    let worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
    let advertised = controller.messenger().peer_info();
    let provisional = messenger_only(&advertised);
    let worker_peer = worker.messenger().peer_info();
    assert_ne!(
        crate::distributed::admitted_session::registration_binding(
            &worker_peer,
            &provisional,
            None
        )
        .unwrap(),
        crate::distributed::admitted_session::registration_binding(&worker_peer, &advertised, None)
            .unwrap(),
        "the early hello would otherwise permanently fail authenticated admission"
    );
    let attempts = Cell::new(0);
    let connected = connect_complete_controller_until(
        &worker,
        RegistrationDeadline::after(Duration::from_secs(3)),
        || {
            let attempt = attempts.get();
            attempts.set(attempt + 1);
            let worker = worker.clone();
            let provisional = provisional.clone();
            async move {
                if attempt > 0 {
                    assert!(
                        worker
                            .messenger()
                            .registered_peer_info(provisional.instance_id())
                            .is_none(),
                        "provisional cache must be discarded before redial"
                    );
                }
                let complete = worker.connect(Endpoint::Tcp(address)).await?;
                if attempt == 0 {
                    // Reproduce both the reply and the already-registered cache
                    // state of a hello answered before stream advertisement.
                    worker.unregister_peer(complete.instance_id());
                    worker.register_peer(provisional.clone())?;
                    assert_eq!(
                        worker
                            .messenger()
                            .registered_peer_info(provisional.instance_id())
                            .unwrap()
                            .worker_address()
                            .as_bytes(),
                        provisional.worker_address().as_bytes()
                    );
                    Ok(provisional)
                } else {
                    Ok(complete)
                }
            }
        },
    )
    .await
    .unwrap();
    assert_eq!(attempts.get(), 2);
    assert_eq!(
        worker
            .messenger()
            .registered_peer_info(advertised.instance_id())
            .unwrap()
            .worker_address()
            .as_bytes(),
        advertised.worker_address().as_bytes(),
    );
    assert_eq!(
        connected.peer().worker_address().as_bytes(),
        advertised.worker_address().as_bytes()
    );
    assert_eq!(
        crate::distributed::admitted_session::registration_binding(
            &worker_peer,
            connected.peer(),
            None
        )
        .unwrap(),
        crate::distributed::admitted_session::registration_binding(&worker_peer, &advertised, None)
            .unwrap(),
    );
}

#[tokio::test]
async fn permanently_provisional_hello_retains_the_original_connect_deadline() {
    let controller = build_velo(BindSpec::TcpLoopback).await.unwrap();
    let worker = build_velo(BindSpec::TcpLoopback).await.unwrap();
    let provisional = messenger_only(&controller.messenger().peer_info());
    let attempts = Cell::new(0);
    let deadline = RegistrationDeadline::after(Duration::from_millis(20));
    let result = connect_complete_controller_until(&worker, deadline, || {
        attempts.set(attempts.get() + 1);
        std::future::ready(Ok(provisional.clone()))
    })
    .await;
    let error = result
        .err()
        .expect("provisional descriptor must not escape");
    assert!(error.to_string().contains("connection deadline elapsed"));
    assert!(
        error
            .to_string()
            .contains("descriptor is not fully advertised")
    );
    assert_eq!(attempts.get(), 1);
}
