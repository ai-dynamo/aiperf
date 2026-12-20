// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP connection policy owned by the Kubernetes operator.
//!
//! The port of the client half of the Python AIPerf operator's HTTP layer:
//! `AioHttpDefaults` + `SocketDefaults` become [`ConnectorPolicy`], and
//! [`build_client`] applies the policy to a pooled `hyper-util` client, which
//! is the Rust analogue of `create_tcp_connector()` + `aiohttp.ClientSession`.
//!
//! # Fidelity notes
//!
//! The wire behavior is identical; the socket tuning maps onto hyper-util's
//! connector where the option exists. Deliberate divergences from the aiohttp
//! connector, none of them wire-visible:
//!
//! - **`SO_RCVBUF`/`SO_SNDBUF` without the ENOBUFS halving fallback.** Linux
//!   clamps an over-large buffer to `rmem_max`/`wmem_max` instead of failing,
//!   so the Python fallback path is unreachable there; hyper-util surfaces a
//!   genuine setsockopt error as a connect failure.
//! - **`TCP_QUICKACK` is not set.** hyper-util does not expose it.
//! - **DNS caching is the connector's, not a 300 s TTL cache.** hyper
//!   re-resolves on connection establishment and reuses pooled idle
//!   connections; CoreDNS already caches in-cluster.
//! - **`AIPERF_HTTP_IP_VERSION` is enforced at the resolver** (Python's
//!   `family=AF_INET` socket creation): with the default `4`, AAAA results
//!   are filtered out of resolution; `6` filters A; `auto` passes both.
//! - **`AIPERF_HTTP_CONNECTION_LIMIT` is enforced as a cap on concurrent
//!   in-flight requests** per client, which is what aiohttp's connection
//!   `limit` amounts to for HTTP/1.1: no pipelining means each in-flight
//!   request holds a connection.
//! - **No env-proxy support.** `AIPERF_HTTP_TRUST_ENV` defaults to false;
//!   this stack never reads `HTTP_PROXY`/`HTTPS_PROXY`, which also keeps
//!   loopback traffic from using ambient proxies.
//! - **Plaintext HTTP only.** The controller surface is cluster-internal pod
//!   DNS; an `https://` chaos override is rejected at request build time
//!   rather than silently misdialed.

use std::collections::BTreeMap;
use std::time::Duration;

use bytes::Bytes;
use http_body_util::Full;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::TokioExecutor;

/// The operator's pooled HTTP client type.
pub type OperatorHttpClient = Client<HttpConnector<FamilyResolver>, Full<Bytes>>;

/// A resolver that filters `getaddrinfo` results to the configured address
/// family — `AIPERF_HTTP_IP_VERSION`, the `family=` side of the Python
/// connector.
#[derive(Clone, Debug)]
pub struct FamilyResolver {
    inner: hyper_util::client::legacy::connect::dns::GaiResolver,
    family: IpVersion,
}

impl tower_service::Service<hyper_util::client::legacy::connect::dns::Name> for FamilyResolver {
    type Response = std::vec::IntoIter<std::net::SocketAddr>;
    type Error = std::io::Error;
    type Future =
        std::pin::Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(
        &mut self,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Result<(), Self::Error>> {
        tower_service::Service::poll_ready(&mut self.inner, cx)
    }

    fn call(&mut self, name: hyper_util::client::legacy::connect::dns::Name) -> Self::Future {
        let family = self.family;
        let future = tower_service::Service::call(&mut self.inner, name);
        Box::pin(async move {
            let addrs = future.await?;
            Ok(addrs
                .filter(|addr| match family {
                    IpVersion::V4 => addr.is_ipv4(),
                    IpVersion::V6 => addr.is_ipv6(),
                    IpVersion::Auto => true,
                })
                .collect::<Vec<_>>()
                .into_iter())
        })
    }
}

/// `Environment.HTTP.IP_VERSION` (`AIPERF_HTTP_IP_VERSION`).
///
/// The vocabulary and its accepted spellings are owned by the shared
/// transport resolver, so one variable cannot read two ways. Parsed here for
/// configuration fidelity; see the module docs for why the value is not
/// enforced on the connector.
use aiperf_core::transport_sdk::resolver::IpVersion;

/// The operator's HTTP socket and connection configuration.
///
/// The port of `Environment.HTTP` (the oracle's environment settings,
/// prefix `AIPERF_HTTP_`) restricted to the fields the operator's connector
/// consumes. Values parse with the shared pydantic grammar from
/// `aiperf-operator-config` — the same grammar the operator process itself
/// applies, so one variable cannot read two ways inside a pod. Malformed or
/// out-of-range values keep the default (the sibling `ManifestEnvironment`
/// discipline: a bad tuning value must not stop the operator from serving),
/// and the value is never echoed into diagnostics.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConnectorPolicy {
    /// Maximum number of concurrent HTTP connections (aiohttp `limit`).
    pub connection_limit: u32,
    /// Connection keepalive timeout for pooling, seconds.
    pub keepalive_timeout: u32,
    /// Socket receive buffer size, bytes.
    pub so_rcvbuf: u32,
    /// Socket send buffer size, bytes.
    pub so_sndbuf: u32,
    /// Keepalive probes before the connection is considered dead.
    pub tcp_keepcnt: u32,
    /// Idle seconds before TCP keepalive probes start.
    pub tcp_keepidle: u32,
    /// Seconds between TCP keepalive probes.
    pub tcp_keepintvl: u32,
    /// `TCP_USER_TIMEOUT`, milliseconds (Linux).
    pub tcp_user_timeout: u32,
    /// DNS cache TTL, seconds (see module docs for the hyper equivalent).
    pub ttl_dns_cache: u32,
    /// Close connections after each request instead of pooling.
    pub force_close: bool,
    /// aiohttp's closed-SSL-cleanup toggle; carried for completeness, not
    /// applicable to this stack.
    pub enable_cleanup_closed: bool,
    /// DNS cache toggle (see module docs).
    pub use_dns_cache: bool,
    /// TLS certificate verification for `https://` targets (see module
    /// docs).
    pub ssl_verify: bool,
    /// Address family selection (see module docs).
    pub ip_version: IpVersion,
    /// Trust proxy environment variables (see module docs: never honored).
    pub trust_env: bool,
}

impl Default for ConnectorPolicy {
    fn default() -> Self {
        Self {
            connection_limit: 2500,
            keepalive_timeout: 300,
            so_rcvbuf: 10_485_760,
            so_sndbuf: 10_485_760,
            tcp_keepcnt: 1,
            tcp_keepidle: 60,
            tcp_keepintvl: 30,
            tcp_user_timeout: 30_000,
            ttl_dns_cache: 300,
            force_close: false,
            enable_cleanup_closed: false,
            use_dns_cache: true,
            ssl_verify: true,
            ip_version: IpVersion::V4,
            trust_env: false,
        }
    }
}

/// Parse a boolean with the shared pydantic twelve-spelling grammar, keeping
/// the default on an unrecognized spelling.
fn flag(env: &BTreeMap<String, String>, name: &str, default: bool) -> bool {
    env.get(name)
        .and_then(|text| aiperf_core::env::python_bool_spelling(text))
        .unwrap_or(default)
}

impl ConnectorPolicy {
    /// Read the policy from this process's environment.
    #[must_use]
    pub fn from_env() -> Self {
        let env: BTreeMap<String, String> = std::env::vars().collect();
        Self::from_map(&env)
    }

    /// Read the policy from an explicit environment map.
    #[must_use]
    pub fn from_map(env: &BTreeMap<String, String>) -> Self {
        let defaults = Self::default();
        // The operator deliberately keeps serving under a bad tuning value;
        // benchmark configuration uses the same parser without this fallback.
        let bounded = |env: &BTreeMap<String, String>, name: &'static str, default, min, max| {
            aiperf_core::env::parse_bounded_u32(
                env.get(name).map(String::as_str),
                name,
                default,
                min,
                max,
            )
            .unwrap_or(default)
        };
        Self {
            connection_limit: bounded(
                env,
                "AIPERF_HTTP_CONNECTION_LIMIT",
                defaults.connection_limit,
                1,
                65000,
            ),
            keepalive_timeout: bounded(
                env,
                "AIPERF_HTTP_KEEPALIVE_TIMEOUT",
                defaults.keepalive_timeout,
                0,
                10000,
            ),
            so_rcvbuf: bounded(
                env,
                "AIPERF_HTTP_SO_RCVBUF",
                defaults.so_rcvbuf,
                1024,
                u32::MAX,
            ),
            so_sndbuf: bounded(
                env,
                "AIPERF_HTTP_SO_SNDBUF",
                defaults.so_sndbuf,
                1024,
                u32::MAX,
            ),
            tcp_keepcnt: bounded(env, "AIPERF_HTTP_TCP_KEEPCNT", defaults.tcp_keepcnt, 1, 100),
            tcp_keepidle: bounded(
                env,
                "AIPERF_HTTP_TCP_KEEPIDLE",
                defaults.tcp_keepidle,
                1,
                100000,
            ),
            tcp_keepintvl: bounded(
                env,
                "AIPERF_HTTP_TCP_KEEPINTVL",
                defaults.tcp_keepintvl,
                1,
                100000,
            ),
            tcp_user_timeout: bounded(
                env,
                "AIPERF_HTTP_TCP_USER_TIMEOUT",
                defaults.tcp_user_timeout,
                1,
                1_000_000,
            ),
            ttl_dns_cache: bounded(
                env,
                "AIPERF_HTTP_TTL_DNS_CACHE",
                defaults.ttl_dns_cache,
                0,
                1_000_000,
            ),
            force_close: flag(env, "AIPERF_HTTP_FORCE_CLOSE", defaults.force_close),
            enable_cleanup_closed: flag(
                env,
                "AIPERF_HTTP_ENABLE_CLEANUP_CLOSED",
                defaults.enable_cleanup_closed,
            ),
            use_dns_cache: flag(env, "AIPERF_HTTP_USE_DNS_CACHE", defaults.use_dns_cache),
            ssl_verify: flag(env, "AIPERF_HTTP_SSL_VERIFY", defaults.ssl_verify),
            ip_version: env
                .get("AIPERF_HTTP_IP_VERSION")
                .and_then(|value| IpVersion::parse(value))
                .unwrap_or(defaults.ip_version),
            trust_env: flag(env, "AIPERF_HTTP_TRUST_ENV", defaults.trust_env),
        }
    }
}

/// Resolve the pool's idle-connection timeout from the keepalive policy.
///
/// The oracle passes `KEEPALIVE_TIMEOUT or None` to aiohttp
/// (`transports/http_defaults.py`, `get_default_kwargs`), so a configured `0`
/// disables the idle timeout entirely — aiohttp keeps released connections
/// pooled until the peer closes them. hyper-util reads `Some(Duration::ZERO)`
/// as "expire immediately" (`Expiration::expires` is `elapsed > timeout`), so
/// the zero case must become `None` here or the documented
/// `AIPERF_HTTP_KEEPALIVE_TIMEOUT=0` would invert the oracle's meaning and
/// disable pooling instead of the timeout.
fn pool_idle_timeout(policy: &ConnectorPolicy) -> Option<Duration> {
    (policy.keepalive_timeout > 0).then(|| Duration::from_secs(u64::from(policy.keepalive_timeout)))
}

/// Build a pooled HTTP client with the operator's socket policy applied.
///
/// This is the analogue of `create_tcp_connector()` + `ClientSession`: one
/// client per progress-client instance, shared by its requests and result
/// downloads, exactly as the Python download session shares the parent's
/// connector (`connector_owner=False`).
#[must_use]
pub fn build_client(policy: &ConnectorPolicy) -> OperatorHttpClient {
    let resolver = FamilyResolver {
        inner: hyper_util::client::legacy::connect::dns::GaiResolver::new(),
        family: policy.ip_version,
    };
    let mut connector = HttpConnector::new_with_resolver(resolver);
    // `SocketDefaults.apply_to_socket`: TCP_NODELAY and SO_KEEPALIVE always.
    connector.set_nodelay(true);
    connector.set_keepalive(Some(Duration::from_secs(u64::from(policy.tcp_keepidle))));
    connector.set_keepalive_interval(Some(Duration::from_secs(u64::from(policy.tcp_keepintvl))));
    connector.set_keepalive_retries(Some(policy.tcp_keepcnt));
    // Python applies the buffer sizing only off Windows (`IS_WINDOWS` gate).
    #[cfg(not(windows))]
    {
        connector.set_recv_buffer_size(Some(policy.so_rcvbuf as usize));
        connector.set_send_buffer_size(Some(policy.so_sndbuf as usize));
    }
    // `TCP_USER_TIMEOUT` exists only on Linux/Android/Fuchsia, matching the
    // Python `hasattr(socket, "TCP_USER_TIMEOUT")` gate.
    #[cfg(any(target_os = "android", target_os = "fuchsia", target_os = "linux"))]
    connector.set_tcp_user_timeout(Some(Duration::from_millis(u64::from(
        policy.tcp_user_timeout,
    ))));
    // Python sets `happy_eyeballs_delay=None` explicitly, which DISABLES
    // the staggered race in aiohttp; hyper-util's default is 300 ms. Mirror
    // the disable (also: hyper-util's stagger uses tokio timers, which the
    // injected-clock discipline forbids in sim runtimes).
    connector.set_happy_eyeballs_timeout(None);

    let mut builder = Client::builder(TokioExecutor::new());
    if policy.force_close {
        // No pooled idle connections: every request dials fresh.
        builder.pool_max_idle_per_host(0);
    } else {
        builder.pool_idle_timeout(pool_idle_timeout(policy));
    }
    builder.build(connector)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_the_python_settings() {
        let policy = ConnectorPolicy::default();
        assert_eq!(policy.connection_limit, 2500);
        assert_eq!(policy.keepalive_timeout, 300);
        assert_eq!(policy.so_rcvbuf, 10_485_760);
        assert_eq!(policy.so_sndbuf, 10_485_760);
        assert_eq!(policy.tcp_keepcnt, 1);
        assert_eq!(policy.tcp_keepidle, 60);
        assert_eq!(policy.tcp_keepintvl, 30);
        assert_eq!(policy.tcp_user_timeout, 30_000);
        assert_eq!(policy.ttl_dns_cache, 300);
        assert!(!policy.force_close);
        assert!(!policy.enable_cleanup_closed);
        assert!(policy.use_dns_cache);
        assert!(policy.ssl_verify);
        assert_eq!(policy.ip_version, IpVersion::V4);
        assert!(!policy.trust_env);
    }

    #[test]
    fn from_map_overrides_and_keeps_defaults_on_garbage() {
        let mut env = BTreeMap::new();
        env.insert("AIPERF_HTTP_TCP_KEEPIDLE".to_owned(), "5".to_owned());
        env.insert(
            "AIPERF_HTTP_SO_RCVBUF".to_owned(),
            "not-a-number".to_owned(),
        );
        env.insert("AIPERF_HTTP_CONNECTION_LIMIT".to_owned(), "0".to_owned());
        env.insert("AIPERF_HTTP_FORCE_CLOSE".to_owned(), "true".to_owned());
        env.insert("AIPERF_HTTP_IP_VERSION".to_owned(), "auto".to_owned());
        let policy = ConnectorPolicy::from_map(&env);
        assert_eq!(policy.tcp_keepidle, 5);
        assert_eq!(policy.so_rcvbuf, 10_485_760, "malformed keeps the default");
        assert_eq!(
            policy.connection_limit, 2500,
            "out of range keeps the default"
        );
        assert!(policy.force_close);
        assert_eq!(policy.ip_version, IpVersion::Auto);
    }

    #[test]
    fn from_map_uses_the_shared_pydantic_grammar() {
        let mut env = BTreeMap::new();
        // Pydantic's int coercion: trimmed whitespace, single underscores,
        // and a zero-valued fraction all parse; plain `str::parse` refused
        // each of these. The targets differ from the defaults so the
        // assertion cannot pass by falling back.
        env.insert("AIPERF_HTTP_TCP_KEEPCNT".to_owned(), "2.0".to_owned());
        env.insert("AIPERF_HTTP_TTL_DNS_CACHE".to_owned(), " 4_5 ".to_owned());
        // The twelve boolean spellings include the single letters a reduced
        // grammar would fall through to the default on.
        env.insert("AIPERF_HTTP_FORCE_CLOSE".to_owned(), "y".to_owned());
        env.insert("AIPERF_HTTP_SSL_VERIFY".to_owned(), "n".to_owned());
        // An unrecognized spelling still keeps the default.
        env.insert("AIPERF_HTTP_USE_DNS_CACHE".to_owned(), "maybe".to_owned());
        let policy = ConnectorPolicy::from_map(&env);
        assert_eq!(policy.tcp_keepcnt, 2);
        assert_eq!(policy.ttl_dns_cache, 45);
        assert!(policy.force_close);
        assert!(!policy.ssl_verify);
        assert!(policy.use_dns_cache, "unrecognized keeps the default");
    }

    #[test]
    fn build_client_constructs_with_pooling_and_with_force_close() {
        // Construction-only smoke: pooling versus force-close behavior is
        // proven by the loopback-server tests below, not here.
        let _client = build_client(&ConnectorPolicy::default());
        let closed = ConnectorPolicy {
            force_close: true,
            ..ConnectorPolicy::default()
        };
        let _client = build_client(&closed);
    }

    #[test]
    fn zero_keepalive_timeout_disables_the_idle_timeout() {
        // The oracle's `KEEPALIVE_TIMEOUT or None` makes 0 mean "no idle
        // timeout", not "expire immediately".
        let zero = ConnectorPolicy {
            keepalive_timeout: 0,
            ..ConnectorPolicy::default()
        };
        assert_eq!(pool_idle_timeout(&zero), None);
        let positive = ConnectorPolicy {
            keepalive_timeout: 45,
            ..ConnectorPolicy::default()
        };
        assert_eq!(pool_idle_timeout(&positive), Some(Duration::from_secs(45)));
    }

    /// Issues two sequential requests through a client built from `policy`
    /// against a real loopback server and returns how many TCP connections the
    /// server accepted.
    async fn connections_for_two_requests(policy: &ConnectorPolicy) -> usize {
        use std::sync::Arc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        use tokio::net::TcpListener;

        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let accepted = Arc::new(AtomicUsize::new(0));
        let accepted_task = accepted.clone();
        let server = tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                accepted_task.fetch_add(1, Ordering::SeqCst);
                tokio::spawn(async move {
                    let service = hyper::service::service_fn(|_request| async {
                        Ok::<_, std::convert::Infallible>(hyper::Response::new(Full::new(
                            Bytes::from_static(b"ok"),
                        )))
                    });
                    let _ = hyper::server::conn::http1::Builder::new()
                        .serve_connection(hyper_util::rt::TokioIo::new(stream), service)
                        .await;
                });
            }
        });

        let client = build_client(policy);
        let uri: hyper::Uri = format!("http://{address}/").parse().unwrap();
        for _ in 0..2 {
            let response = client.get(uri.clone()).await.unwrap();
            http_body_util::BodyExt::collect(response.into_body())
                .await
                .unwrap();
        }
        let connections = accepted.load(Ordering::SeqCst);
        server.abort();
        connections
    }

    /// With `AIPERF_HTTP_KEEPALIVE_TIMEOUT=0` (and `force_close` false) the
    /// second request must reuse the first connection instead of dialing again.
    #[tokio::test(flavor = "current_thread")]
    async fn zero_keepalive_timeout_keeps_idle_connections_pooled() {
        let policy = ConnectorPolicy {
            keepalive_timeout: 0,
            ..ConnectorPolicy::default()
        };
        assert_eq!(
            connections_for_two_requests(&policy).await,
            1,
            "keepalive_timeout=0 must keep the idle connection pooled"
        );
    }

    /// With `force_close` no idle connection is pooled, so every request dials
    /// a fresh connection.
    #[tokio::test(flavor = "current_thread")]
    async fn force_close_dials_a_fresh_connection_per_request() {
        let policy = ConnectorPolicy {
            force_close: true,
            ..ConnectorPolicy::default()
        };
        assert_eq!(
            connections_for_two_requests(&policy).await,
            2,
            "force_close must not reuse a pooled connection"
        );
    }
}
