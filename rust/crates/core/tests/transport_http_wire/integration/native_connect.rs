// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native socket connection and resolver recovery proofs.

use crate::transport_http_wire_integration::connect_resolver::FlakyResolver;
use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_core::transport_http_wire::client::connection::establish_with_resolver;
#[cfg(unix)]
use aiperf_core::transport_http_wire::client::connection::{
    LocalExec, Sender, TimedBody, establish,
};
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::HttpVersion;
use async_trait::async_trait;
use std::{cell::Cell, net::SocketAddr, rc::Rc};

#[cfg(unix)]
async fn establish_over_uds(http_version: HttpVersion, serve_h2: bool) -> Sender {
    use std::convert::Infallible;

    use bytes::Bytes;
    use http_body_util::Full;
    use hyper::service::service_fn;
    use hyper_util::rt::TokioIo;
    use tokio::net::UnixListener;

    let directory = tempfile::tempdir().expect("temporary UDS directory");
    let path = directory.path().join("aiperf.sock");
    let listener = UnixListener::bind(&path).expect("bind UDS listener");
    tokio::task::spawn_local(async move {
        let (stream, _) = listener.accept().await.expect("accept UDS client");
        let service = service_fn(|_| async {
            Ok::<_, Infallible>(hyper::Response::new(Full::new(Bytes::new())))
        });
        let io = TokioIo::new(stream);
        if serve_h2 {
            let _ = hyper::server::conn::http2::Builder::new(LocalExec)
                .serve_connection(io, service)
                .await;
        } else {
            let _ = hyper::server::conn::http1::Builder::new()
                .serve_connection(io, service)
                .await;
        }
    });

    let cfg = ClientConfig {
        http_version,
        uds_path: Some(path.to_string_lossy().into_owned()),
        ..ClientConfig::default()
    };
    let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
    let url = url::Url::parse("http://localhost/").expect("valid request URL");
    let mut trace = TraceData::default();
    let mut sender = establish(&url, &cfg, clock.clone(), &mut trace)
        .await
        .expect("UDS connection establishes")
        .0;
    let body = TimedBody::new(Bytes::new(), clock, Rc::new(Cell::new(None)));
    sender
        .send(
            hyper::Request::builder()
                .uri("/")
                .body(body)
                .expect("build UDS request"),
        )
        .await
        .expect("UDS listener accepts the selected HTTP protocol");
    sender
}

#[cfg(unix)]
#[test]
fn uds_prior_knowledge_handshakes_http2() {
    let sender = run_local(establish_over_uds(HttpVersion::Http2PriorKnowledge, true));
    assert!(matches!(sender, Sender::H2(..)));
}

#[cfg(unix)]
#[test]
fn uds_http1_only_handshakes_http1() {
    let sender = run_local(establish_over_uds(HttpVersion::Http1Only, false));
    assert!(matches!(sender, Sender::H1(..)));
}

#[cfg(unix)]
fn run_local<F: std::future::Future>(future: F) -> F::Output {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    tokio::task::LocalSet::new().block_on(&runtime, future)
}

struct OrderedLookup {
    calls: Cell<usize>,
    addresses: Vec<SocketAddr>,
}

#[async_trait(?Send)]
impl aiperf_core::transport_sdk::resolver::HostLookup for OrderedLookup {
    async fn lookup(&self, _host: &str, _port: u16) -> Result<Vec<SocketAddr>, ErrorDetails> {
        self.calls.set(self.calls.get() + 1);
        Ok(self.addresses.clone())
    }
}

#[test]
fn ordered_dns_fallback_uses_actual_peer_and_caches_all_addresses() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    tokio::task::LocalSet::new().block_on(&runtime, async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let remote = listener.local_addr().unwrap();
        let lookup = Rc::new(OrderedLookup {
            calls: Cell::new(0),
            addresses: vec![
                SocketAddr::from(([0, 0, 0, 0, 0, 0, 0, 1], remote.port())),
                remote,
            ],
        });
        // `Auto` keeps both families so the ordered fallback across them is
        // what this test exercises; the address-family policy is pinned
        // separately in `address_family`.
        let resolver = aiperf_core::transport_sdk::resolver::CachingDnsResolver::with_family(
            lookup.clone(),
            aiperf_core::transport_sdk::resolver::IpVersion::Auto,
        );
        let clock: Rc<dyn Clock> = aiperf_core::clock::RealClock::new();
        let url = url::Url::parse(&format!("http://ordered.test:{}/", remote.port())).unwrap();
        let config = ClientConfig {
            connect_timeout_ns: Some(5_000_000_000),
            ..ClientConfig::default()
        };
        for cached in [false, true] {
            let mut trace = TraceData::default();
            let (_sender, socket) =
                establish_with_resolver(&url, &config, clock.clone(), &mut trace, &resolver)
                    .await
                    .unwrap();
            let (_accepted, _) = listener.accept().await.unwrap();
            assert_eq!(socket.remote, remote);
            assert_eq!(trace.remote_ip.as_deref(), Some("127.0.0.1"));
            assert_eq!(trace.remote_port, Some(remote.port()));
            assert_eq!(trace.dns_cache_hit_ns.is_some(), cached);
            assert_eq!(trace.dns_lookup_start_ns.is_some(), !cached);
            assert!(trace.tcp_connect_start_ns.is_some());
            assert!(trace.tcp_connect_end_ns.is_some());
        }
        assert_eq!(lookup.calls.get(), 1);
    });
}

#[test]
fn connect_retry_recovers_after_transient_failures() {
    // A real cleartext HTTP/1 handshake succeeds as soon as the TCP
    // connection is accepted (hyper's client handshake needs no server
    // bytes), so a live listener lets us prove the *recovery* path: the
    // resolver refuses twice, then points establishment at the listener,
    // and the third trial establishes a real sender.
    use aiperf_core::clock::RealClock;
    use tokio::net::TcpListener;

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async move {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::task::spawn_local(async move {
            // Accept and hold connections so handshakes complete.
            loop {
                let _ = listener.accept().await;
            }
        });

        let clock: Rc<dyn Clock> = RealClock::new();
        let cfg = ClientConfig {
            max_connect_retries: 3,
            connect_retry_backoff_ns: 1_000,
            // A per-trial connect deadline must not defeat recovery.
            connect_timeout_ns: Some(5_000_000_000),
            http_version: HttpVersion::Http1Only,
            ..ClientConfig::default()
        };
        let resolver = FlakyResolver {
            calls: Cell::new(0),
            fail_first: 2,
            addr_port: port,
            kind: ErrorKind::Connect,
        };
        let url = url::Url::parse(&format!("http://127.0.0.1:{port}/")).unwrap();
        let mut trace = TraceData::default();
        let result = establish_with_resolver(&url, &cfg, clock, &mut trace, &resolver).await;
        assert!(result.is_ok(), "recovered after transient connect failures");
        assert_eq!(resolver.calls.get(), 3);
    });
}
