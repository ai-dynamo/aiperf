// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP client and socket defaults.

use std::fmt::{self, Debug, Formatter};
use std::sync::Arc;

use rustls::pki_types::{CertificateDer, PrivateKeyDer, pem::PemObject};

use crate::model::exchange::endpoint::HttpEnvironmentDefaults;
use crate::transport_sdk::socket::SocketConfig;

/// Opaque, already validated TLS client policy injected by a provider.
///
/// This is deliberately not a serializable configuration surface. Callers can
/// construct it only from provider-resolved PEM entities, and its `Debug`
/// representation never exposes certificates or private-key bytes.
#[derive(Clone)]
pub struct PreparedTlsClientConfig {
    /// Offers `h2` then `http/1.1` in ALPN, for explicit HTTP/2.
    inner: Arc<rustls::ClientConfig>,
    /// The same policy offering only `http/1.1`.
    http1: Arc<rustls::ClientConfig>,
}

impl PreparedTlsClientConfig {
    /// Build a verifying rustls client policy from provider-held material.
    ///
    /// `trust_roots_pem = None` selects
    /// [`crate::transport_sdk::tls::native_root_cert_store`], including
    /// OpenSSL's `SSL_CERT_FILE`/`SSL_CERT_DIR` overrides. A supplied trust
    /// bundle replaces that set so a named private trust domain does not
    /// silently retain the ambient authority. Client certificate and private key
    /// must either both be supplied or both be absent.
    pub fn from_provider_pem(
        trust_roots_pem: Option<&[u8]>,
        client_certificate_chain_pem: Option<&[u8]>,
        client_private_key_pem: Option<&[u8]>,
    ) -> Result<Self, PreparedTlsClientConfigError> {
        let roots = match trust_roots_pem {
            Some(pem) => Arc::new(provider_roots(pem)?),
            None => crate::transport_sdk::tls::native_root_cert_store(),
        };
        let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
        let builder = rustls::ClientConfig::builder_with_provider(provider)
            .with_safe_default_protocol_versions()
            .map_err(|_| PreparedTlsClientConfigError::UnsupportedProtocolProfile)?
            .with_root_certificates(roots);
        let mut config = match (client_certificate_chain_pem, client_private_key_pem) {
            (None, None) => builder.with_no_client_auth(),
            (Some(chain_pem), Some(key_pem)) => {
                let chain = CertificateDer::pem_slice_iter(chain_pem)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| PreparedTlsClientConfigError::InvalidClientCertificate)?;
                if chain.is_empty() {
                    return Err(PreparedTlsClientConfigError::InvalidClientCertificate);
                }
                let key = PrivateKeyDer::from_pem_slice(key_pem)
                    .map_err(|_| PreparedTlsClientConfigError::InvalidClientPrivateKey)?;
                builder
                    .with_client_auth_cert(chain, key)
                    .map_err(|_| PreparedTlsClientConfigError::InvalidClientIdentity)?
            }
            _ => return Err(PreparedTlsClientConfigError::IncompleteClientIdentity),
        };
        // The two variants below share one rustls session cache, so a
        // connection on either can resume a session the other stored.
        config.alpn_protocols = vec![b"http/1.1".to_vec()];
        let http1 = Arc::new(config.clone());
        config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
        Ok(Self {
            inner: Arc::new(config),
            http1,
        })
    }

    pub(crate) fn rustls_config(&self, offer_h2: bool) -> Arc<rustls::ClientConfig> {
        Arc::clone(if offer_h2 { &self.inner } else { &self.http1 })
    }
}

impl Debug for PreparedTlsClientConfig {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str("PreparedTlsClientConfig([REDACTED])")
    }
}

impl PartialEq for PreparedTlsClientConfig {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.inner, &other.inner)
    }
}

impl Eq for PreparedTlsClientConfig {}

fn provider_roots(pem: &[u8]) -> Result<rustls::RootCertStore, PreparedTlsClientConfigError> {
    let certificates = CertificateDer::pem_slice_iter(pem)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|_| PreparedTlsClientConfigError::InvalidTrustRoots)?;
    if certificates.is_empty() {
        return Err(PreparedTlsClientConfigError::InvalidTrustRoots);
    }
    let mut roots = rustls::RootCertStore::empty();
    for certificate in certificates {
        roots
            .add(certificate)
            .map_err(|_| PreparedTlsClientConfigError::InvalidTrustRoots)?;
    }
    Ok(roots)
}

/// Stable, secret-free reason provider TLS material was rejected.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PreparedTlsClientConfigError {
    /// The trust provider did not return a non-empty valid certificate bundle.
    InvalidTrustRoots,
    /// The mTLS provider did not return a non-empty valid certificate chain.
    InvalidClientCertificate,
    /// The mTLS provider did not return a supported private-key PEM entity.
    InvalidClientPrivateKey,
    /// The certificate and private key do not form a usable rustls identity.
    InvalidClientIdentity,
    /// Exactly one half of the client identity was supplied.
    IncompleteClientIdentity,
    /// The linked crypto provider cannot implement the required TLS profile.
    UnsupportedProtocolProfile,
}

impl std::fmt::Display for PreparedTlsClientConfigError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::InvalidTrustRoots => "TLS trust provider returned invalid certificate material",
            Self::InvalidClientCertificate => {
                "mTLS provider returned invalid client certificate material"
            }
            Self::InvalidClientPrivateKey => {
                "mTLS provider returned invalid client private-key material"
            }
            Self::InvalidClientIdentity => {
                "mTLS provider returned an unusable client certificate identity"
            }
            Self::IncompleteClientIdentity => {
                "mTLS client certificate and private key must be supplied together"
            }
            Self::UnsupportedProtocolProfile => {
                "linked TLS provider cannot implement the required protocol profile"
            }
        })
    }
}

impl std::error::Error for PreparedTlsClientConfigError {}

use crate::transport_http_wire::models::HttpVersion;

/// A prepared target origin, without URL credentials, path, query or fragment.
///
/// This runtime-only fact bounds an environment-derived proxy decision to the
/// origins whose decisions were compared during endpoint preparation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AmbientProxyOrigin {
    scheme: String,
    host: String,
    port: Option<u16>,
}

impl AmbientProxyOrigin {
    /// Capture a parsed authored origin. Hostless targets cannot be authorized.
    pub fn from_url(url: &url::Url) -> Option<Self> {
        Some(Self {
            scheme: url.scheme().to_owned(),
            host: url.host_str()?.to_owned(),
            port: url.port_or_known_default(),
        })
    }

    pub(crate) fn matches(&self, url: &url::Url) -> bool {
        self.scheme == url.scheme()
            && Some(self.host.as_str()) == url.host_str()
            && self.port == url.port_or_known_default()
    }
}

/// Default end-to-end request deadline: six hours in clock-nanoseconds.
///
/// Matches the oracle's endpoint default (`EndpointDefaults.TIMEOUT = 6 * 60
/// * 60`, pinned oracle @ 62510dc2b), which every benchmark request carries as
/// `aiohttp.ClientTimeout(total=...)`. [`ClientConfig::default`] applies it so
/// a caller that never wires a deadline still fails a hung endpoint at the
/// oracle's horizon; callers that set the field — explicitly `Some` or
/// explicitly `None` — keep their own value.
pub const DEFAULT_TOTAL_TIMEOUT_NS: i64 = 21_600_000_000_000;

/// Client-wide configuration. Timeouts are clock-nanoseconds.
///
/// `connect_timeout_ns` is enforced in `client::connection::establish` (races
/// each DNS/TCP/TLS/handshake trial against a Clock timer, so with
/// `max_connect_retries` set it bounds a trial, not the call) and `request_timeout_ns`
/// is enforced in `client::http_client::HttpClient::dispatch` (races the
/// send + response phase). `total_timeout_ns` wraps connection acquisition,
/// send, and the complete response lifecycle with one deadline, matching
/// Config-v2's endpoint request timeout. `response_head_timeout_ns` races the
/// response-head read alone, which is the gap between the connect deadline
/// (which ends at the handshake) and the body idle deadline (which starts at the
/// first body chunk). For all four, `None` or a non-positive
/// value means "no deadline"; `total_timeout_ns` alone defaults to
/// [`DEFAULT_TOTAL_TIMEOUT_NS`] so an unwired caller still fails a hung
/// endpoint instead of waiting forever. An explicit value — including an
/// explicit `None` — always wins over the default.
///
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ClientConfig {
    /// Deadline for DNS, TCP, TLS, and HTTP handshake establishment.
    pub connect_timeout_ns: Option<i64>,
    /// Number of additional trials to (re)establish a connection after a
    /// connect-phase failure (DNS/TCP/TLS/handshake —
    /// [`crate::model::exchange::measure::ErrorKind::Connect`]).
    ///
    /// Retries apply *only* to the pre-response connect phase, before any
    /// request bytes are sent, so a request the server may have partially
    /// processed is never re-issued. Application HTTP errors, post-send
    /// failures, and connect *timeouts* are never retried. `0` (the default)
    /// fails a connect-phase failure immediately, with no retry.
    pub max_connect_retries: u32,
    /// Base linear backoff, in clock-nanoseconds, slept between connect
    /// retries. Trial `n` (1-based) waits `connect_retry_backoff_ns * n`
    /// before retrying, so successive waits grow linearly. The sleep is driven
    /// through the injected [`crate::clock::Clock`] so virtual-time replay
    /// stays deterministic. Non-positive (the default) disables the wait, so
    /// with the default zero retries the whole feature reads as "off".
    pub connect_retry_backoff_ns: i64,
    /// Deadline for request send plus the complete response body. Starts after
    /// the first connection acquisition and spans all redirect hops, including
    /// reacquisition between them; it does not reset on a 3xx.
    pub request_timeout_ns: Option<i64>,
    /// Maximum wait for the response head, counted from the moment the
    /// connection lease is handed to the request.
    ///
    /// This covers the response head independently of
    /// [`Self::connect_timeout_ns`] and [`Self::read_idle_timeout_ns`]:
    /// `establish` returns as soon as the HTTP handshake completes, and the
    /// body idle deadline is not reached until a head has arrived. Without
    /// either this fixed budget or [`Self::head_idle_timeout_ns`], a server
    /// that accepts the connection and never answers is bounded only by
    /// [`Self::total_timeout_ns`]. It is the native counterpart of aiohttp's
    /// per-read `sock_read`, which is armed on the connection protocol and
    /// therefore covers the head as well as every body chunk.
    ///
    /// The deadline is armed *after* connection acquisition, so connection-pool
    /// queueing is never charged to it. It does span everything
    /// `Sender::send` drives: waiting for the connection to accept the request,
    /// writing the request (including its body), and reading the head. A caller
    /// that sets it on a request with a large body is bounding the upload as
    /// well, not only the head.
    ///
    /// `None` or a non-positive value leaves this fixed head budget unraced,
    /// which is the existing behavior for every caller that does not set it;
    /// [`Self::head_idle_timeout_ns`] can still apply independently.
    pub response_head_timeout_ns: Option<i64>,
    /// One end-to-end request deadline including connection establishment.
    /// Defaults to [`DEFAULT_TOTAL_TIMEOUT_NS`] (the oracle's six-hour
    /// endpoint timeout); set `None` explicitly for no deadline.
    pub total_timeout_ns: Option<i64>,
    /// Maximum gap between response reads, on the injected clock. `None` or a
    /// non-positive value leaves read gaps unbounded.
    ///
    /// This is the **body** gap: the deadline between wire progress once the
    /// response head has arrived. Wire progress, not decoded output, resets it
    /// — empty frames, compressed input that has not decoded yet, and protocol
    /// framing bytes all count. Benchmark traffic maps Config-v2's
    /// `endpoint.readIdleTimeout` here in the endpoint-profile validator; its
    /// default is disabled and an authored positive value opts in. This
    /// struct's own default also stays `None` for unwired callers.
    pub read_idle_timeout_ns: Option<i64>,
    /// Maximum gap between wire progress while awaiting the response head, on
    /// the injected clock. `None` or a non-positive value leaves the head wait
    /// unbounded (the total deadline still applies).
    ///
    /// Separate from [`Self::read_idle_timeout_ns`] because a caller can bound
    /// the body without changing its head policy. The readiness preflight
    /// probe is that caller: it bounds a stalled body at 30 s but must keep
    /// its head wait inside its own 60 s total budget, so it clears this field
    /// and leaves the body bound set. Benchmark traffic sets both from the one
    /// authored `readIdleTimeout` value.
    pub head_idle_timeout_ns: Option<i64>,
    /// Maximum response-body bytes accepted per request.
    ///
    /// The bound is enforced on every received chunk for streaming, ordinary,
    /// and non-2xx bodies. `None` leaves the body unbounded.
    pub max_response_body_bytes: Option<u64>,
    /// Verify the server certificate and hostname for HTTPS connections.
    pub ssl_verify: bool,
    /// Whether transport construction loads the process trust store up front, so
    /// its blocking file reads happen during setup rather than inside the first
    /// measured TLS connect.
    ///
    /// Defaults to `true`. Endpoint validation clears it only for targets whose
    /// scheme never leaves plaintext (`ws://`, `grpc://`); plaintext HTTP keeps
    /// it because a redirect or a server-chosen video content URL (an `http://`
    /// endpoint with `download_video_content` can fetch `https://` content) can
    /// reach HTTPS inside a measured request.
    pub needs_trust_priming: bool,
    /// Resolved custom trust and optional mTLS identity.
    ///
    /// Populated from provider references or from endpoint-authored material
    /// paths (`ssl_ca_bundle_path` / `ssl_client_cert_path` /
    /// `ssl_client_key_path`; resolved fail-closed by the endpoint-profile
    /// validator). When present it is a fully verifying policy and replaces
    /// the native platform roots.
    pub prepared_tls: Option<PreparedTlsClientConfig>,
    /// HTTP protocol selection and cleartext prior-knowledge policy.
    pub http_version: HttpVersion,
    /// Maximum idle lifetime of a pooled connection. `None` disables expiry.
    pub keepalive_ns: Option<i64>,
    /// Maximum simultaneous HTTP/1 connections per origin under `Pooled` reuse.
    ///
    /// HTTP/2 uses one multiplexed connection per origin. Sticky sessions have
    /// one independent connection per correlation ID, and `Never` dials per
    /// request; those explicit reuse policies do not share the ordinary pool's
    /// accounting.
    pub max_connections_per_origin: usize,
    /// Whether hostname resolutions are cached by the transport. `false`
    /// bypasses the cache regardless of the configured TTL.
    pub use_dns_cache: bool,
    /// DNS cache lifetime while `use_dns_cache` is true. `None` disables caching;
    /// `Some(-1)` retains entries without expiration until the transport is dropped.
    pub dns_cache_ttl_ns: Option<i64>,
    /// Retain per-wire-chunk `(clock_ns, size_bytes)` trace vectors.
    ///
    /// Counts, byte totals, and first/last timestamps are always collected.
    pub collect_trace_chunks: bool,
    /// Error admission for collected inference SSE responses.
    /// Streaming decision and chat consumers retain their own Native policy.
    pub sse_error_policy: crate::model::exchange::measure::SseErrorPolicy,
    /// When set, connect over this Unix-domain socket path instead of TCP
    /// (co-located high-throughput: bypasses the TCP/IP loopback softirq tax).
    /// Explicit HTTP/2 prior knowledge is supported over UDS; otherwise it uses
    /// HTTP/1.1. The request URL still supplies the path + Host.
    pub uds_path: Option<String>,
    /// When set, tunnel TCP through this forward proxy via HTTP `CONNECT` before
    /// TLS. Dataset/tokenizer downloads set it from the proxy environment;
    /// benchmark traffic sets it only when `endpoint.proxy`/`endpoint.proxy_from_env`
    /// opted in, and otherwise leaves it `None` so its connect is unchanged.
    pub proxy: Option<crate::transport_http_wire::client::proxy::ProxyConfig>,
    /// Prepared origins allowed to consume a shared ambient proxy decision.
    ///
    /// Present even when that decision is direct (`proxy: None`). Absent for
    /// default-direct and explicit-proxy clients. HTTP dispatch checks this
    /// immutable policy before every acquisition, including reused connections.
    pub ambient_proxy_origins: Option<Arc<[AmbientProxyOrigin]>>,
    /// Resolve the ambient proxy environment (`HTTP_PROXY`/`HTTPS_PROXY`/
    /// `NO_PROXY`, loopback excluded) per request hop.
    ///
    /// The lane-level opt-in for callers that do not resolve a concrete
    /// `proxy` up front: the public-dataset download lane (unconditional), and
    /// media prefetch and the server-metrics and DCGM scrapes when
    /// `AIPERF_HTTP_TRUST_ENV` is true. Benchmark traffic leaves this `false`
    /// and resolves `endpoint.proxy`/`endpoint.proxy_from_env` into `proxy`
    /// plus `ambient_proxy_origins` at profile validation instead, so its
    /// prepared-origin gate stays authoritative.
    pub proxy_from_env: bool,
    /// Resolved benchmark socket tuning. `AIPERF_HTTP_SO_RCVBUF` opts out of
    /// the default kernel receive-buffer autotuning; the other socket settings
    /// retain their oracle defaults when unset. WebSocket/gRPC's `TcpDialer`
    /// path does not consult this HTTP-specific field.
    pub socket: SocketConfig,
    /// Close each connection after its response instead of returning it to the
    /// pool (`AIPERF_HTTP_FORCE_CLOSE`).
    pub force_close: bool,
    /// Cancellation safety net for a request body that has not finished sending.
    /// A positive total request timeout takes precedence over this fallback.
    pub request_cancellation_send_timeout_ns: i64,
}

impl Default for ClientConfig {
    fn default() -> Self {
        Self {
            connect_timeout_ns: None,
            max_connect_retries: 0,
            connect_retry_backoff_ns: 0,
            request_timeout_ns: None,
            response_head_timeout_ns: None,
            total_timeout_ns: Some(DEFAULT_TOTAL_TIMEOUT_NS),
            read_idle_timeout_ns: None,
            head_idle_timeout_ns: None,
            max_response_body_bytes: None,
            ssl_verify: true,
            needs_trust_priming: true,
            prepared_tls: None,
            http_version: HttpVersion::Http1Only,
            keepalive_ns: Some(i64::from(DEFAULT_KEEPALIVE_TIMEOUT_SECONDS) * 1_000_000_000),
            max_connections_per_origin: DEFAULT_CONNECTION_LIMIT as usize,
            use_dns_cache: DEFAULT_USE_DNS_CACHE,
            dns_cache_ttl_ns: Some(i64::from(DEFAULT_DNS_CACHE_TTL_SECONDS) * 1_000_000_000),
            collect_trace_chunks: false,
            sse_error_policy: crate::model::exchange::measure::SseErrorPolicy::StructuredEnvelopes,
            uds_path: None,
            proxy: None,
            ambient_proxy_origins: None,
            proxy_from_env: false,
            socket: SocketConfig::default(),
            force_close: DEFAULT_FORCE_CLOSE,
            request_cancellation_send_timeout_ns: environment_seconds_to_ns(
                DEFAULT_REQUEST_CANCELLATION_SEND_TIMEOUT_SECONDS,
            ),
        }
    }
}

/// @env type: integer (1..=65000)
/// @env default: const
/// @env description: Maximum simultaneous HTTP/1 connections per origin under Pooled reuse. HTTP/2 retains one multiplexed root; sticky and Never reuse have separate per-session/per-request lifecycles outside this cap. Invalid or out-of-range values fail configuration.
const CONNECTION_LIMIT_ENV: &str = "AIPERF_HTTP_CONNECTION_LIMIT";
const DEFAULT_CONNECTION_LIMIT: u32 = 2_500;
/// @env type: integer seconds (0..=10000)
/// @env default: const
/// @env description: Maximum idle lifetime of pooled benchmark connections. Zero disables idle expiration, matching aiohttp; this is distinct from the native endpoint keepalive_timeout=0 behavior. Invalid values fail configuration.
const KEEPALIVE_TIMEOUT_ENV: &str = "AIPERF_HTTP_KEEPALIVE_TIMEOUT";
const DEFAULT_KEEPALIVE_TIMEOUT_SECONDS: u32 = 300;
/// @env type: integer seconds (0..=1000000)
/// @env default: const
/// @env description: Lifetime of cached benchmark DNS resolutions while USE_DNS_CACHE is true. Zero retains entries without expiration. Invalid values fail configuration.
const TTL_DNS_CACHE_ENV: &str = "AIPERF_HTTP_TTL_DNS_CACHE";
const DEFAULT_DNS_CACHE_TTL_SECONDS: u32 = 300;
/// @env type: boolean
/// @env default: const
/// @env description: Enable benchmark DNS caching with pydantic's twelve boolean spellings. Invalid values fail configuration.
const USE_DNS_CACHE_ENV: &str = "AIPERF_HTTP_USE_DNS_CACHE";
const DEFAULT_USE_DNS_CACHE: bool = true;
/// @env type: boolean
/// @env default: const
/// @env description: Close every benchmark HTTP connection after its response instead of pooling it. Native deliberately permits a non-zero KEEPALIVE_TIMEOUT instead of raising Python AIPerf's force-close/non-None-keepalive error; set KEEPALIVE_TIMEOUT=0 for Python AIPerf combination. Invalid values fail configuration.
const FORCE_CLOSE_ENV: &str = "AIPERF_HTTP_FORCE_CLOSE";
const DEFAULT_FORCE_CLOSE: bool = false;
/// @env type: boolean (not applicable)
/// @env default: const
/// @env description: Not applicable to the native rustls/hyper transport: aiohttp's closed-SSL cleanup mechanism has no native equivalent. The value is validated at configuration but does not alter native behavior.
const ENABLE_CLEANUP_CLOSED_ENV: &str = "AIPERF_HTTP_ENABLE_CLEANUP_CLOSED";
const DEFAULT_ENABLE_CLEANUP_CLOSED: bool = false;
/// @env type: float seconds (10.0..=3600.0)
/// @env default: const
/// @env description: Fallback bound for a cancelled request whose body has not finished sending. A positive total request timeout takes precedence. Invalid values fail configuration.
const REQUEST_CANCELLATION_SEND_TIMEOUT_ENV: &str = "AIPERF_HTTP_REQUEST_CANCELLATION_SEND_TIMEOUT";
const DEFAULT_REQUEST_CANCELLATION_SEND_TIMEOUT_SECONDS: f64 = 300.0;
/// @env type: float seconds (1.0..=3600.0)
/// @env default: const
/// @env description: Maximum gap between metrics response chunks for server metrics and GPU telemetry, including the response head. It does not replace separately configured whole-scrape deadlines. Invalid values fail configuration.
const METRICS_SCRAPE_READ_TIMEOUT_ENV: &str = "AIPERF_HTTP_METRICS_SCRAPE_READ_TIMEOUT";
const DEFAULT_METRICS_SCRAPE_READ_TIMEOUT_SECONDS: f64 = 30.0;

fn environment_seconds_to_ns(value: f64) -> i64 {
    // Every caller bounds the finite value to 3600 seconds, exactly representable
    // in the Clock's i64 nanosecond domain.
    (value * 1_000_000_000.0).round() as i64
}

fn environment_bool(
    read: &mut impl FnMut(&'static str) -> Result<Option<String>, crate::env::EnvError>,
    name: &'static str,
    default: bool,
) -> Result<bool, crate::env::EnvError> {
    match read(name)? {
        Some(value) => {
            crate::env::parse_python_bool(name, &value, crate::env::BoolValueRedaction::Expose)
        }
        None => Ok(default),
    }
}

fn metrics_scrape_read_timeout(
    mut read: impl FnMut(&'static str) -> Result<Option<String>, crate::env::EnvError>,
) -> Result<i64, crate::env::EnvError> {
    let seconds = crate::env::parse_bounded_f64(
        read(METRICS_SCRAPE_READ_TIMEOUT_ENV)?.as_deref(),
        METRICS_SCRAPE_READ_TIMEOUT_ENV,
        DEFAULT_METRICS_SCRAPE_READ_TIMEOUT_SECONDS,
        1.0,
        3600.0,
    )?;
    Ok(environment_seconds_to_ns(seconds))
}

/// Resolve the metrics response-head and inter-chunk read bound from the
/// process environment.
pub fn metrics_scrape_read_timeout_from_env() -> Result<i64, crate::env::EnvError> {
    metrics_scrape_read_timeout(crate::env::read_raw)
}

/// Validate every process-global HTTP and metrics setting without applying it.
///
/// Command preambles call this even for dry-run and non-HTTP transports so a
/// malformed value fails before artifacts or execution, while only HTTP-family
/// consumers apply the resolved configuration to actual connections.
pub fn validate_http_environment() -> Result<(), crate::env::EnvError> {
    let _ = ClientConfig::from_env()?;
    let _ = metrics_scrape_read_timeout_from_env()?;
    Ok(())
}

impl ClientConfig {
    /// Resolve the process-global oracle HTTP settings over the native defaults.
    pub fn from_env() -> Result<Self, crate::env::EnvError> {
        Self::default().with_environment()
    }

    /// Resolve every process-global oracle HTTP default over this policy.
    /// Explicit endpoint profiles use [`Self::with_environment_defaults`] with
    /// their serialized inheritance provenance instead.
    pub fn with_environment(self) -> Result<Self, crate::env::EnvError> {
        self.with_environment_defaults(HttpEnvironmentDefaults::all())
    }

    /// Resolve only the environment defaults the authoring layer left unwritten.
    pub fn with_environment_defaults(
        self,
        defaults: HttpEnvironmentDefaults,
    ) -> Result<Self, crate::env::EnvError> {
        self.with_environment_read(defaults, crate::env::read_raw)
    }

    #[cfg(test)]
    pub(crate) fn with_environment_map(
        self,
        env: &std::collections::BTreeMap<String, String>,
    ) -> Result<Self, crate::env::EnvError> {
        self.with_environment_read(HttpEnvironmentDefaults::all(), |name| {
            Ok(env.get(name).cloned())
        })
    }

    fn with_environment_read(
        mut self,
        defaults: HttpEnvironmentDefaults,
        mut read: impl FnMut(&'static str) -> Result<Option<String>, crate::env::EnvError>,
    ) -> Result<Self, crate::env::EnvError> {
        self.socket = self.socket.with_read(&mut read)?;
        let connection_limit_raw = read(CONNECTION_LIMIT_ENV)?;
        if connection_limit_raw.is_some() {
            let connection_limit = crate::env::parse_bounded_u32(
                connection_limit_raw.as_deref(),
                CONNECTION_LIMIT_ENV,
                DEFAULT_CONNECTION_LIMIT,
                1,
                65_000,
            )?;
            if defaults.connection_limit {
                self.max_connections_per_origin = connection_limit as usize;
            }
        }
        let keepalive_raw = read(KEEPALIVE_TIMEOUT_ENV)?;
        if keepalive_raw.is_some() {
            let keepalive_seconds = crate::env::parse_bounded_u32(
                keepalive_raw.as_deref(),
                KEEPALIVE_TIMEOUT_ENV,
                DEFAULT_KEEPALIVE_TIMEOUT_SECONDS,
                0,
                10_000,
            )?;
            if defaults.keepalive_timeout {
                self.keepalive_ns =
                    (keepalive_seconds > 0).then_some(i64::from(keepalive_seconds) * 1_000_000_000);
            }
        }
        self.use_dns_cache = environment_bool(&mut read, USE_DNS_CACHE_ENV, self.use_dns_cache)?;
        let dns_ttl_raw = read(TTL_DNS_CACHE_ENV)?;
        if dns_ttl_raw.is_some() {
            let dns_ttl_seconds = crate::env::parse_bounded_u32(
                dns_ttl_raw.as_deref(),
                TTL_DNS_CACHE_ENV,
                DEFAULT_DNS_CACHE_TTL_SECONDS,
                0,
                1_000_000,
            )?;
            self.dns_cache_ttl_ns = Some(if dns_ttl_seconds == 0 {
                -1
            } else {
                i64::from(dns_ttl_seconds) * 1_000_000_000
            });
        }
        self.force_close = environment_bool(&mut read, FORCE_CLOSE_ENV, self.force_close)?;
        if self.force_close && defaults.http2 {
            // Only an unauthored protocol selection may inherit force-close's
            // HTTP/1 connection scope. Explicit HTTP/2 is rejected at profile
            // validation; direct programmatic force-close normalizes at transport.
            self.http_version = crate::transport_http_wire::models::HttpVersion::Http1Only;
        }
        // aiohttp's closed-SSL cleanup hook has no rustls/hyper equivalent. It
        // still participates in startup validation so an authored typo fails.
        let _ = environment_bool(
            &mut read,
            ENABLE_CLEANUP_CLOSED_ENV,
            DEFAULT_ENABLE_CLEANUP_CLOSED,
        )?;
        let cancellation_raw = read(REQUEST_CANCELLATION_SEND_TIMEOUT_ENV)?;
        if cancellation_raw.is_some() {
            let cancellation_seconds = crate::env::parse_bounded_f64(
                cancellation_raw.as_deref(),
                REQUEST_CANCELLATION_SEND_TIMEOUT_ENV,
                DEFAULT_REQUEST_CANCELLATION_SEND_TIMEOUT_SECONDS,
                10.0,
                3600.0,
            )?;
            self.request_cancellation_send_timeout_ns =
                environment_seconds_to_ns(cancellation_seconds);
        }
        Ok(self)
    }
}

impl ClientConfig {
    /// Drop the read-idle deadlines for a caller that has its own timeout
    /// policy — a readiness, control, or probe request rather than benchmark
    /// traffic.
    ///
    /// The endpoint-profile validator carries any authored benchmark bound
    /// (`validate_endpoint_profiles_v2`), so a caller that reuses that profile
    /// for a non-benchmark request must clear the bound explicitly instead of
    /// inheriting it. The readiness preflight probe is the one
    /// caller that keeps a body bound and clears only the head bound; it sets
    /// the fields directly.
    #[must_use]
    pub fn without_read_idle_deadline(mut self) -> Self {
        self.read_idle_timeout_ns = None;
        self.head_idle_timeout_ns = None;
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport_http_wire::models::HttpVersion;
    use crate::transport_sdk::socket::ReceiveBufferPolicy;

    /// The shipped default must leave the receive buffer to kernel autotuning;
    /// only an explicit opt-in may request the oracle's pinned 10 MiB.
    #[test]
    fn client_config_defaults_to_auto_receive_buffer() {
        assert_eq!(
            ClientConfig::default().socket.receive_buffer,
            ReceiveBufferPolicy::Auto
        );
    }

    #[test]
    fn ambient_origins_compare_normalized_authority_without_url_secrets() {
        for base in [
            "http://example.invalid",
            "http://[::1]",
            "https://example.invalid",
        ] {
            let url = url::Url::parse(base).unwrap();
            let origin = AmbientProxyOrigin::from_url(&url).unwrap();
            let mut equivalent = url.clone();
            equivalent.set_username("synthetic-user").unwrap();
            equivalent.set_password(Some("synthetic-secret")).unwrap();
            equivalent.set_path("/changed");
            equivalent.set_query(Some("private=value"));
            equivalent.set_fragment(Some("fragment"));
            equivalent.set_port(url.port_or_known_default()).unwrap();
            assert!(origin.matches(&equivalent));
            assert!(!format!("{origin:?}").contains("synthetic"));
            assert!(!format!("{origin:?}").contains("private"));
            equivalent.set_port(Some(18080)).unwrap();
            assert!(!origin.matches(&equivalent));
        }
        assert!(
            AmbientProxyOrigin::from_url(&url::Url::parse("file:///tmp/file").unwrap()).is_none()
        );
    }

    #[test]
    fn defaults_match_transport_policy() {
        let c = ClientConfig::default();
        assert!(c.ssl_verify);
        assert!(c.prepared_tls.is_none());
        assert_eq!(c.http_version, HttpVersion::Http1Only);
        assert_eq!(c.connect_timeout_ns, None);
        assert_eq!(c.max_connect_retries, 0);
        assert_eq!(c.connect_retry_backoff_ns, 0);
        assert_eq!(c.request_timeout_ns, None);
        assert_eq!(
            c.response_head_timeout_ns, None,
            "the head read stays un-raced unless a caller opts in"
        );
        assert_eq!(
            c.total_timeout_ns,
            Some(DEFAULT_TOTAL_TIMEOUT_NS),
            "the default carries the oracle's six-hour endpoint deadline"
        );
        assert_eq!(DEFAULT_TOTAL_TIMEOUT_NS, 21_600_000_000_000);
        assert_eq!(
            c.read_idle_timeout_ns, None,
            "the read-idle bound is authored per endpoint profile, not by the \
             unwired client default"
        );
        assert_eq!(
            c.head_idle_timeout_ns, None,
            "the head bound is authored per endpoint profile, not by the \
             unwired client default"
        );
        assert_eq!(c.max_response_body_bytes, None);
        assert_eq!(c.keepalive_ns, Some(300_000_000_000));
        assert_eq!(c.max_connections_per_origin, 2_500);
        assert!(c.use_dns_cache);
        assert_eq!(c.dns_cache_ttl_ns, Some(300_000_000_000));
        assert!(!c.collect_trace_chunks);
        assert_eq!(
            c.sse_error_policy,
            crate::model::exchange::measure::SseErrorPolicy::StructuredEnvelopes
        );
        assert!(c.ambient_proxy_origins.is_none());
    }

    #[test]
    fn unset_environment_preserves_explicit_native_pool_values() {
        let config = ClientConfig {
            keepalive_ns: Some(0),
            max_connections_per_origin: u32::MAX as usize + 1,
            dns_cache_ttl_ns: Some(42),
            socket: SocketConfig {
                receive_buffer: ReceiveBufferPolicy::Oracle,
                user_timeout_millis: 12_345,
                ..SocketConfig::default()
            },
            request_cancellation_send_timeout_ns: 123,
            ..ClientConfig::default()
        }
        .with_environment_map(&std::collections::BTreeMap::new())
        .unwrap();
        assert_eq!(config.keepalive_ns, Some(0));
        assert_eq!(config.max_connections_per_origin, u32::MAX as usize + 1);
        assert_eq!(config.dns_cache_ttl_ns, Some(42));
        assert_eq!(config.socket.receive_buffer, ReceiveBufferPolicy::Oracle);
        assert_eq!(config.socket.user_timeout_millis, 12_345);
        assert_eq!(config.request_cancellation_send_timeout_ns, 123);
    }

    #[test]
    fn explicit_endpoint_fields_do_not_hide_invalid_environment_values() {
        for name in [CONNECTION_LIMIT_ENV, KEEPALIVE_TIMEOUT_ENV] {
            let error = ClientConfig {
                max_connections_per_origin: 7,
                keepalive_ns: Some(42),
                ..ClientConfig::default()
            }
            .with_environment_read(HttpEnvironmentDefaults::default(), |key| {
                Ok((key == name).then(|| "bogus".to_owned()))
            })
            .expect_err(name);
            assert_eq!(error.var(), name);
        }
    }

    #[test]
    fn environment_resolves_pool_dns_cancellation_and_scrape_policies() {
        let mut env = std::collections::BTreeMap::new();
        for (name, value) in [
            (CONNECTION_LIMIT_ENV, "7"),
            (KEEPALIVE_TIMEOUT_ENV, "0"),
            (TTL_DNS_CACHE_ENV, "0"),
            (USE_DNS_CACHE_ENV, "false"),
            (FORCE_CLOSE_ENV, "y"),
            (ENABLE_CLEANUP_CLOSED_ENV, "true"),
            (REQUEST_CANCELLATION_SEND_TIMEOUT_ENV, "10.5"),
            ("AIPERF_HTTP_SO_RCVBUF", "2048"),
            ("AIPERF_HTTP_SO_SNDBUF", "4096"),
            ("AIPERF_HTTP_TCP_KEEPIDLE", "5"),
            ("AIPERF_HTTP_TCP_KEEPINTVL", "6"),
            ("AIPERF_HTTP_TCP_KEEPCNT", "7"),
            ("AIPERF_HTTP_TCP_USER_TIMEOUT", "900000"),
        ] {
            env.insert(name.to_owned(), value.to_owned());
        }
        let config = ClientConfig::default().with_environment_map(&env).unwrap();
        assert_eq!(config.max_connections_per_origin, 7);
        assert_eq!(config.keepalive_ns, None);
        assert_eq!(config.dns_cache_ttl_ns, Some(-1));
        assert!(!config.use_dns_cache);
        assert!(config.force_close);
        assert_eq!(config.request_cancellation_send_timeout_ns, 10_500_000_000);
        assert_eq!(
            config.socket.receive_buffer,
            ReceiveBufferPolicy::Explicit(2048)
        );
        assert_eq!(config.socket.send_buffer_bytes, 4096);
        assert_eq!(config.socket.keepalive_idle_secs, 5);
        assert_eq!(config.socket.keepalive_interval_secs, 6);
        assert_eq!(config.socket.keepalive_retries, 7);
        assert_eq!(config.socket.user_timeout_millis, 900_000);

        let scrape = metrics_scrape_read_timeout(|name| {
            Ok((name == METRICS_SCRAPE_READ_TIMEOUT_ENV).then(|| "1.25".to_owned()))
        })
        .unwrap();
        assert_eq!(scrape, 1_250_000_000);
    }

    #[test]
    fn environment_rejects_every_invalid_or_out_of_range_http_value() {
        for (name, values) in [
            (CONNECTION_LIMIT_ENV, &["0", "65001", "bogus"][..]),
            (KEEPALIVE_TIMEOUT_ENV, &["10001", "-1", "bogus"][..]),
            (TTL_DNS_CACHE_ENV, &["1000001", "-1", "bogus"][..]),
            (USE_DNS_CACHE_ENV, &["maybe", " true"][..]),
            (FORCE_CLOSE_ENV, &["maybe", "false "][..]),
            (ENABLE_CLEANUP_CLOSED_ENV, &["maybe", ""][..]),
            (
                REQUEST_CANCELLATION_SEND_TIMEOUT_ENV,
                &["9.9", "3600.1", "NaN", "inf", "bogus"][..],
            ),
            (
                METRICS_SCRAPE_READ_TIMEOUT_ENV,
                &["0.9", "3600.1", "NaN"][..],
            ),
        ] {
            for value in values {
                let mut env = std::collections::BTreeMap::new();
                env.insert(name.to_owned(), (*value).to_owned());
                let result = if name == METRICS_SCRAPE_READ_TIMEOUT_ENV {
                    metrics_scrape_read_timeout(|key| Ok(env.get(key).cloned())).map(|_| ())
                } else {
                    ClientConfig::default()
                        .with_environment_map(&env)
                        .map(|_| ())
                };
                let error = result.expect_err(name);
                assert_eq!(error.var(), name, "{name}={value:?}");
                assert!(error.to_string().contains(name), "{error}");
            }
        }
    }

    #[test]
    fn explicit_total_timeout_wins_over_the_default() {
        // The default is a backstop for unwired callers; any authored value
        // replaces it, and an explicit `None` still means "no deadline" (the
        // server-metrics scrape client relies on that, pairing
        // `read_idle_timeout_ns` with no total wrap).
        let explicit = ClientConfig {
            total_timeout_ns: Some(5_000_000_000),
            ..ClientConfig::default()
        };
        assert_eq!(explicit.total_timeout_ns, Some(5_000_000_000));
        let unbounded = ClientConfig {
            total_timeout_ns: None,
            ..ClientConfig::default()
        };
        assert_eq!(unbounded.total_timeout_ns, None);
    }
}
