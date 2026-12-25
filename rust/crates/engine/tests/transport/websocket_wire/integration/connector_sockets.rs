// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native ordered DNS and WebSocket upgrade proof.

use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_engine::transport::websocket_wire::connector::{probe_connect_attempt, request};
use url::Url;

struct OrderedLookup {
    calls: std::cell::Cell<usize>,
    addresses: Vec<std::net::SocketAddr>,
}

#[async_trait::async_trait(?Send)]
impl aiperf_core::transport_sdk::resolver::HostLookup for OrderedLookup {
    async fn lookup(
        &self,
        _host: &str,
        _port: u16,
    ) -> Result<Vec<std::net::SocketAddr>, ErrorDetails> {
        self.calls.set(self.calls.get() + 1);
        Ok(self.addresses.clone())
    }
}

#[test]
fn ordered_dns_fallback_reaches_ipv4_websocket_and_reuses_full_cache() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let remote = listener.local_addr().unwrap();
        let server = tokio::task::spawn_local(async move {
            for _ in 0..2 {
                let (socket, _) = listener.accept().await.unwrap();
                tokio_tungstenite::accept_async(socket).await.unwrap();
            }
        });
        let lookup = std::rc::Rc::new(OrderedLookup {
            calls: std::cell::Cell::new(0),
            addresses: vec![
                std::net::SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], remote.port())),
                remote,
            ],
        });
        // `Auto` keeps both families so the ordered fallback across them is
        // what this test exercises.
        let resolver = aiperf_core::transport_sdk::resolver::CachingDnsResolver::with_family(
            lookup.clone(),
            aiperf_core::transport_sdk::resolver::IpVersion::Auto,
        );
        let client = aiperf_core::transport_http_wire::config::ClientConfig {
            connect_timeout_ns: Some(5_000_000_000),
            ..Default::default()
        };
        let url = Url::parse(&format!("ws://ordered.test:{}/", remote.port())).unwrap();
        for _ in 0..2 {
            probe_connect_attempt(
                &url,
                request(
                    &url,
                    &aiperf_core::model::exchange::headers::HeaderList::new(),
                )
                .unwrap(),
                &client,
                tokio_tungstenite::tungstenite::protocol::WebSocketConfig::default(),
                aiperf_core::clock::RealClock::new(),
                None,
                &resolver,
            )
            .await
            .unwrap();
        }
        server.await.unwrap();
        assert_eq!(lookup.calls.get(), 1);
    });
}

/// The address-family policy reaches the WebSocket dial: a hostname whose only
/// address is IPv4 cannot be reached under `IpVersion::V6`, and the failure is
/// a resolution failure rather than a silent fall back to unrestricted OS
/// resolution (which is what an empty address list would produce).
#[test]
fn address_family_policy_rejects_the_excluded_family() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let remote = listener.local_addr().unwrap();
        let lookup = std::rc::Rc::new(OrderedLookup {
            calls: std::cell::Cell::new(0),
            addresses: vec![remote],
        });
        let resolver = aiperf_core::transport_sdk::resolver::CachingDnsResolver::with_family(
            lookup,
            aiperf_core::transport_sdk::resolver::IpVersion::V6,
        );
        let client = aiperf_core::transport_http_wire::config::ClientConfig {
            connect_timeout_ns: Some(5_000_000_000),
            ..Default::default()
        };
        let url = Url::parse(&format!("ws://ordered.test:{}/", remote.port())).unwrap();
        let error = match probe_connect_attempt(
            &url,
            request(
                &url,
                &aiperf_core::model::exchange::headers::HeaderList::new(),
            )
            .unwrap(),
            &client,
            tokio_tungstenite::tungstenite::protocol::WebSocketConfig::default(),
            aiperf_core::clock::RealClock::new(),
            None,
            &resolver,
        )
        .await
        {
            Ok(_) => panic!("the IPv6 family must not dial the IPv4-only address"),
            Err(error) => error,
        };
        assert!(
            error.to_string().contains("IP family 6"),
            "the failure is the family-exhausted resolution, not a silent OS fallback: {error}"
        );
        assert_eq!(
            error.kind(),
            aiperf_core::model::exchange::measure::ErrorKind::Connect,
            "a resolution failure stays a connect-phase failure"
        );
    });
}
