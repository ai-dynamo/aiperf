// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Oracle address-family selection (`AIPERF_HTTP_IP_VERSION`) on real sockets.
//!
//! The oracle maps `Environment.HTTP.IP_VERSION` to the `family=` argument of
//! every `aiohttp.TCPConnector` it creates (`transports/http_defaults.py:17-24`,
//! applied at `:167`), so the setting decides which family a hostname's
//! addresses are dialed in. These witnesses stand up an IPv4-only listener and
//! prove the selection reaches the socket: the IPv4 family connects, the IPv6
//! family cannot reach the same URL, and the environment variable drives the
//! production resolver rather than only an injected one.

use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_core::transport_http_wire::client::connection::{establish, establish_with_resolver};
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_sdk::resolver::{CachingDnsResolver, IpVersion, TokioHostLookup};
use tokio::net::TcpListener;
use url::Url;

const IP_VERSION_ENV: &str = "AIPERF_HTTP_IP_VERSION";

fn run_local<F: std::future::Future>(future: F) -> F::Output {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("test runtime builds");
    tokio::task::LocalSet::new().block_on(&runtime, future)
}

/// Bind an IPv4-only loopback listener and return it with the URL that names
/// it by hostname, so resolution — not an IP literal — chooses the address.
async fn ipv4_only_listener() -> (TcpListener, Url) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind IPv4 loopback");
    let port = listener.local_addr().expect("listener address").port();
    let url = Url::parse(&format!("http://localhost:{port}/")).expect("valid request URL");
    (listener, url)
}

fn real_clock() -> Rc<dyn Clock> {
    RealClock::new()
}

/// A lookup that returns one fixed address list.
///
/// The family filter's effect must not depend on what `localhost` happens to
/// resolve to on the host: a host with an AAAA record keeps an IPv6 address and
/// fails at connect instead of at resolution.
struct FixedLookup(Vec<std::net::SocketAddr>);

#[async_trait::async_trait(?Send)]
impl aiperf_core::transport_sdk::resolver::HostLookup for FixedLookup {
    async fn lookup(
        &self,
        _host: &str,
        _port: u16,
    ) -> Result<Vec<std::net::SocketAddr>, aiperf_core::model::exchange::measure::ErrorDetails>
    {
        Ok(self.0.clone())
    }
}

/// The IPv4 family dials an IPv4-only listener; the IPv6 family filters that
/// address out of resolution. The lookup is fixed to the listener's IPv4
/// address, so the outcome does not depend on what `localhost` resolves to on
/// the host.
#[test]
fn ipv4_family_dials_the_ipv4_listener_and_ipv6_family_cannot() {
    run_local(async {
        let (listener, url) = ipv4_only_listener().await;
        let address = listener.local_addr().expect("listener address");
        let cfg = ClientConfig::default();

        let mut trace = TraceData::default();
        let v4 =
            CachingDnsResolver::with_family(Rc::new(FixedLookup(vec![address])), IpVersion::V4);
        let (_sender, socket) = establish_with_resolver(&url, &cfg, real_clock(), &mut trace, &v4)
            .await
            .expect("the IPv4 family dials the IPv4-only listener");
        assert_eq!(socket.remote.ip().to_string(), "127.0.0.1");
        assert_eq!(trace.remote_ip.as_deref(), Some("127.0.0.1"));
        let (_accepted, _) = listener
            .accept()
            .await
            .expect("the IPv4-only listener accepted the IPv4 connection");

        let mut trace = TraceData::default();
        let v6 =
            CachingDnsResolver::with_family(Rc::new(FixedLookup(vec![address])), IpVersion::V6);
        let error = match establish_with_resolver(&url, &cfg, real_clock(), &mut trace, &v6).await {
            Ok(_) => panic!("the IPv6 family must not fall back to the IPv4 address"),
            Err(error) => error,
        };
        assert!(
            error.message.contains("no address in IP family 6"),
            "the IPv6 family must fail at resolution, not at connect: {}",
            error.message
        );
    });
}

/// `auto` keeps both families, so the same URL still connects: the IPv6
/// failure above is the filter's doing, not a broken listener.
#[test]
fn auto_family_still_dials_the_ipv4_listener() {
    run_local(async {
        let (listener, url) = ipv4_only_listener().await;
        let mut trace = TraceData::default();
        let auto = CachingDnsResolver::with_family(Rc::new(TokioHostLookup), IpVersion::Auto);
        establish_with_resolver(
            &url,
            &ClientConfig::default(),
            real_clock(),
            &mut trace,
            &auto,
        )
        .await
        .expect("auto keeps the IPv4 address");
        let (_accepted, _) = listener.accept().await.expect("accepted");
    });
}

/// The environment variable drives the production resolver: with
/// `AIPERF_HTTP_IP_VERSION=4` the same URL as the IPv6 witness connects.
#[test]
fn ip_version_env_v4_dials_the_ipv4_listener() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::ip_version_env_v4_dials_the_ipv4_listener"
        ),
        &[(IP_VERSION_ENV, Some("4"))],
    ) {
        return;
    }
    run_local(async {
        let (listener, url) = ipv4_only_listener().await;
        let mut trace = TraceData::default();
        establish(&url, &ClientConfig::default(), real_clock(), &mut trace)
            .await
            .expect("AIPERF_HTTP_IP_VERSION=4 dials the IPv4 listener");
        let (_accepted, _) = listener.accept().await.expect("accepted");
    });
}

/// The environment variable drives the production resolver: with
/// `AIPERF_HTTP_IP_VERSION=6` an IPv4-literal endpoint is refused rather than
/// dialed over IPv4.
///
/// The literal form is deliberate. A hostname would make the outcome depend on
/// whether the host's `localhost` has an AAAA record: with one, the filter keeps
/// it and the failure is a connect error, which cannot be told apart from the
/// failure the test exists to rule out.
#[test]
fn ip_version_env_v6_cannot_reach_the_ipv4_listener() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::ip_version_env_v6_cannot_reach_the_ipv4_listener"
        ),
        &[(IP_VERSION_ENV, Some("6"))],
    ) {
        return;
    }
    run_local(async {
        let (listener, _hostname_url) = ipv4_only_listener().await;
        let port = listener.local_addr().expect("listener address").port();
        let url = Url::parse(&format!("http://127.0.0.1:{port}/")).expect("valid request URL");
        let mut trace = TraceData::default();
        let error = match establish(&url, &ClientConfig::default(), real_clock(), &mut trace).await
        {
            Ok(_) => panic!("AIPERF_HTTP_IP_VERSION=6 must not dial the IPv4 address"),
            Err(error) => error,
        };
        assert!(
            error
                .message
                .contains("AIPERF_HTTP_IP_VERSION=6 was authored but 127.0.0.1 is an IPv4 literal"),
            "AIPERF_HTTP_IP_VERSION=6 must refuse the literal, not dial it: {}",
            error.message
        );
    });
}

/// A value outside the oracle's `Literal["4", "6", "auto"]` fails the request
/// instead of silently falling back to the default family.
#[test]
fn ip_version_env_invalid_fails_the_connection() {
    if aiperf_test_support::isolation::ran_in_child(
        concat!(
            module_path!(),
            "::ip_version_env_invalid_fails_the_connection"
        ),
        &[(IP_VERSION_ENV, Some("AUTO"))],
    ) {
        return;
    }
    run_local(async {
        let (_listener, url) = ipv4_only_listener().await;
        let mut trace = TraceData::default();
        let error = match establish(&url, &ClientConfig::default(), real_clock(), &mut trace).await
        {
            Ok(_) => panic!("a rejected setting must not dial anything"),
            Err(error) => error,
        };
        assert!(
            error.message.contains(IP_VERSION_ENV),
            "the diagnostic names the variable: {}",
            error.message
        );
    });
}
