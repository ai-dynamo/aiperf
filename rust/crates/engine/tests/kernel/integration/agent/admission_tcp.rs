// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0

//! Native TCP reachability proof.

use aiperf_core::clock::Clock;
use aiperf_engine::kernel::agent::admission::tcp_connect_probe;
use std::rc::Rc;

#[tokio::test(flavor = "current_thread")]
async fn the_tcp_probe_passes_on_a_listener_and_fails_on_a_closed_port() {
    let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind");
    let port = listener.local_addr().expect("addr").port();
    let probe = tcp_connect_probe(clock.clone(), "127.0.0.1".to_owned(), port);
    assert!(probe().await, "a listening port accepts");
    drop(listener);
    assert!(!probe().await, "a closed port refuses");
}
