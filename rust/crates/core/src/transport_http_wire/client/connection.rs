// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clock-injected DNS, TCP, TLS, and HTTP connection establishment.

use std::net::SocketAddr;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::OnceLock;

use std::cell::Cell;
use std::convert::Infallible;
use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

use bytes::{Buf, Bytes};
use http_body::{Body, Frame, SizeHint};
use http_body_util::Full;
use hyper::Response;
use hyper::body::Incoming;
use hyper_util::rt::TokioIo;
use tokio::sync::Notify;
use url::Url;

use crate::clock::Clock;
use crate::model::exchange::transport::body_views::WireBody;
use crate::transport_sdk::tls::NoCertificateVerification;

use crate::model::exchange::measure::ErrorDetails;
use crate::model::exchange::measure::ErrorKind;
use crate::model::exchange::measure::TraceData;
use crate::transport_http_wire::client::failure::{ClassifyFailure, ExchangePhase};
use crate::transport_http_wire::client::resolver::{CachingDnsResolver, DnsResolver};
use crate::transport_http_wire::client::socket_reads::{ReadCountingIo, SocketReads};
use crate::transport_http_wire::config::ClientConfig;
use crate::transport_http_wire::models::HttpVersion;

/// Drives `!Send` HTTP/2 connections on the current thread.
#[derive(Clone)]
pub struct LocalExec;

impl<F> hyper::rt::Executor<F> for LocalExec
where
    F: Future + 'static,
{
    fn execute(&self, fut: F) {
        tokio::task::spawn_local(async move {
            let _ = fut.await;
        });
    }
}

/// Shared send-completion signal stamped by [`TimedBody`].
///
/// Cancellation waits on this signal before arming its deadline. The timestamp
/// is retained so a woken task schedules against the actual send-complete
/// instant rather than the later instant at which the executor happened to poll
/// it.
pub struct SendCompletion {
    headers_ns: Cell<Option<i64>>,
    sent_ns: Rc<Cell<Option<i64>>>,
    notify: Notify,
}

impl SendCompletion {
    /// Create an untriggered signal.
    pub fn new() -> Self {
        Self {
            headers_ns: Cell::new(None),
            sent_ns: Rc::new(Cell::new(None)),
            notify: Notify::new(),
        }
    }

    fn with_cell(sent_ns: Rc<Cell<Option<i64>>>) -> Self {
        Self {
            headers_ns: Cell::new(None),
            sent_ns,
            notify: Notify::new(),
        }
    }

    fn mark_headers(&self, headers_ns: i64) {
        if self.headers_ns.get().is_none() {
            self.headers_ns.set(Some(headers_ns));
        }
    }

    fn mark(&self, sent_ns: i64) {
        if self.sent_ns.get().is_none() {
            self.sent_ns.set(Some(sent_ns));
            // One cancellation waiter exists per request. `notify_one` stores a
            // permit when that waiter has not yet polled, avoiding a lost wakeup.
            self.notify.notify_one();
        }
    }

    /// Return the captured timestamp when send completion has already fired.
    pub fn sent_ns(&self) -> Option<i64> {
        self.sent_ns.get()
    }

    /// Return the instant the encoder first requested the body, immediately
    /// after the request head was accepted for writing.
    ///
    /// Hyper exposes no request-head callback, so the first body poll is the
    /// closest observable lifecycle boundary.
    pub fn headers_ns(&self) -> Option<i64> {
        self.headers_ns.get()
    }

    /// Wait until the complete body has been handed to the HTTP transport and
    /// return that exact clock timestamp.
    pub async fn wait(&self) -> i64 {
        loop {
            // Register before checking the worker group so a mark between the check and
            // await cannot be lost.
            let notified = self.notify.notified();
            if let Some(sent_ns) = self.sent_ns.get() {
                return sent_ns;
            }
            notified.await;
        }
    }
}

impl Default for SendCompletion {
    fn default() -> Self {
        Self::new()
    }
}

/// Request body that records — via the [`Clock`] — the instant it is fully
/// written (end-of-stream). This is the "send complete" hook: hyper's
/// `send_request().await` resolves at *response headers*, so cancellation must
/// instead observe the body stream reaching its end.
pub struct TimedBody<D = Bytes> {
    inner: Full<D>,
    clock: Rc<dyn Clock>,
    completion: Rc<SendCompletion>,
}

impl<D: Buf> TimedBody<D> {
    /// Build a timed body that writes its timestamp into `sent_ns`.
    pub fn new(bytes: D, clock: Rc<dyn Clock>, sent_ns: Rc<Cell<Option<i64>>>) -> Self {
        Self::with_completion(bytes, clock, Rc::new(SendCompletion::with_cell(sent_ns)))
    }

    pub(crate) fn with_completion(
        bytes: D,
        clock: Rc<dyn Clock>,
        completion: Rc<SendCompletion>,
    ) -> Self {
        Self {
            inner: Full::new(bytes),
            clock,
            completion,
        }
    }
}

impl<D: Buf + Into<WireBody>> TimedBody<D> {
    /// Lift the body into the sender's [`WireBody`] type without changing its
    /// layout.
    ///
    /// Pinned views stay views on both protocols. HTTP/1 hands their slices to
    /// its vectored writer; HTTP/2 hands the same `Buf` to h2, which splits it
    /// into DATA frames with `Buf::take` and writes each frame's head and
    /// payload as one chained `Buf` (vectored when the IO supports it, one
    /// `chunk()` at a time otherwise). Neither encoder needs one contiguous
    /// slice, so no protocol pays a full-body copy here.
    fn into_wire_body(self) -> TimedBody<WireBody> {
        let inner = match self.inner.into_inner() {
            Some(data) => Full::new(data.into()),
            None => Full::default(),
        };
        TimedBody {
            inner,
            clock: self.clock,
            completion: self.completion,
        }
    }
}

impl<D: Buf + Unpin> Body for TimedBody<D> {
    type Data = D;
    type Error = Infallible;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<D>, Infallible>>> {
        let this = self.get_mut();
        // The stamp is first-wins, so a poll after it is set has nothing to
        // record: reading the clock for it would be a discarded sample on
        // every remaining poll of the body.
        if this.completion.headers_ns.get().is_none() {
            this.completion.mark_headers(this.clock.now_ns());
        }
        let r = Pin::new(&mut this.inner).poll_frame(cx);
        // Stamp the "send complete" instant once the body is fully handed to the
        // encoder: either an explicit end-of-stream, or the last data frame
        // (hyper skips the trailing `None` poll when `is_end_stream` is already
        // true, e.g. for a single-frame `Full` body).
        if this.completion.sent_ns().is_none() {
            let done = match &r {
                Poll::Ready(None) => true,
                Poll::Ready(Some(Ok(_))) => this.inner.is_end_stream(),
                _ => false,
            };
            if done {
                this.completion.mark(this.clock.now_ns());
            }
        }
        r
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.inner.size_hint()
    }
}

/// A protocol-specific request sender, with its connection's socket-read
/// counter.
pub enum Sender {
    H1(
        hyper::client::conn::http1::SendRequest<TimedBody<WireBody>>,
        SocketReads,
    ),
    H2(
        hyper::client::conn::http2::SendRequest<TimedBody<WireBody>>,
        SocketReads,
    ),
}

impl Sender {
    /// Whether this sender can carry concurrent independent streams.
    pub fn is_multiplexed(&self) -> bool {
        matches!(self, Sender::H2(..))
    }

    /// The connection's socket-read counter.
    ///
    /// The read-idle deadline's head wait uses it as its wire-progress
    /// boundary, so a response whose head arrives over several reads re-arms
    /// the deadline instead of being cut off mid-head. Only meaningful for a
    /// non-multiplexed connection: an HTTP/2 connection's reads are shared by
    /// every stream on it.
    pub fn reads(&self) -> SocketReads {
        match self {
            Sender::H1(_, reads) | Sender::H2(_, reads) => reads.clone(),
        }
    }

    /// Whether the sender currently accepts a request.
    pub fn is_ready(&self) -> bool {
        match self {
            Sender::H1(s, _) => s.is_ready(),
            Sender::H2(s, _) => s.is_ready(),
        }
    }
    /// True once the underlying connection has closed and cannot carry
    /// requests.
    pub fn is_closed(&self) -> bool {
        match self {
            Sender::H1(s, _) => s.is_closed(),
            Sender::H2(s, _) => s.is_closed(),
        }
    }
    /// Clone this sender for concurrent multiplexed requests over the same
    /// connection. HTTP/2 senders are cheaply clonable — each clone opens an
    /// independent stream — so this is how many in-flight requests share one
    /// connection. HTTP/1 has no multiplexing, so returns `None`.
    pub fn clone_multiplex(&self) -> Option<Sender> {
        match self {
            Sender::H2(s, reads) => Some(Sender::H2(s.clone(), reads.clone())),
            Sender::H1(..) => None,
        }
    }
    pub async fn send<D: Buf + Into<WireBody>>(
        &mut self,
        req: hyper::Request<TimedBody<D>>,
    ) -> Result<Response<Incoming>, ErrorDetails> {
        let req = req.map(TimedBody::into_wire_body);
        let ready = match self {
            Sender::H1(sender, _) => sender.ready().await,
            Sender::H2(sender, _) => sender.ready().await,
        };
        ready.map_err(|error| {
            ErrorDetails::other(format!("send readiness: {error}"))
                .caused_by("hyper::Error", &error)
                .classified_as(error.failure_class(ExchangePhase::Head))
        })?;
        let (r, reads) = match self {
            Sender::H1(s, reads) => {
                reads.begin_response();
                (s.send_request(req).await, reads)
            }
            Sender::H2(s, reads) => (s.send_request(req).await, reads),
        };
        let mut response = r.map_err(|e| {
            ErrorDetails::other(format!("send: {e}"))
                .caused_by("hyper::Error", &e)
                .classified_as(e.failure_class(ExchangePhase::Head))
        })?;
        response.extensions_mut().insert(reads.clone());
        Ok(response)
    }
}

/// Socket endpoint info captured for TraceData.
#[derive(Debug, Clone, Copy)]
pub struct SocketInfo {
    pub local: SocketAddr,
    pub remote: SocketAddr,
    // Read back before the stream moves into Hyper/TLS. This is a private
    // witness in Unix unit builds, not a new production metadata surface.
    #[cfg(all(test, unix))]
    receive_buffer_bytes: Option<usize>,
    #[cfg(all(test, target_os = "linux"))]
    user_timeout_millis: Option<u32>,
}

/// Build TLS policy for one transport.
///
/// `ssl_verify=false` disables certificate-chain and hostname validation while
/// retaining cryptographic handshake-signature verification.
fn rustls_config(client: &ClientConfig) -> Arc<rustls::ClientConfig> {
    // ALPN offers `h2` only under explicit HTTP/2; the default offers just
    // `http/1.1`, so a server cannot negotiate the run onto HTTP/2.
    rustls_config_for(
        client,
        matches!(client.http_version, HttpVersion::Http2PriorKnowledge),
    )
}

/// The transport's TLS policy for one ALPN offer.
///
/// `offer_h2` is the only axis the two entry points vary, so callers share one
/// cached `Arc` per variant rather than a rebuilt or cloned configuration.
/// Sharing that `Arc` also shares rustls' interior-mutable session cache, so a
/// later connection can resume a session an earlier one stored; that is the
/// transport's existing behaviour, not something the memoisation introduces.
/// For prepared TLS the two variants differ from each other in `alpn_protocols`
/// alone; for the non-prepared case the offer is the last input to
/// [`build_non_prepared_rustls_config`] as well.
fn rustls_config_for(client: &ClientConfig, offer_h2: bool) -> Arc<rustls::ClientConfig> {
    if let Some(prepared) = &client.prepared_tls {
        return prepared.rustls_config(offer_h2);
    }
    // The non-prepared config depends only on `ssl_verify` and the ALPN offer
    // (the process-native roots and provider are fixed), so memoize the four
    // variants instead of rebuilding the provider and native root store per
    // connection. Environment-based trust tests use a fresh child process.
    static CACHE: [OnceLock<Arc<rustls::ClientConfig>>; 4] = [
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
        OnceLock::new(),
    ];
    CACHE[usize::from(client.ssl_verify) * 2 + usize::from(offer_h2)]
        .get_or_init(|| build_non_prepared_rustls_config(client.ssl_verify, offer_h2))
        .clone()
}

/// Reuse the resolved HTTP trust and client-identity policy for a WebSocket
/// HTTP/1.1 upgrade. HTTP/2 ALPN is deliberately removed because RFC 6455 uses
/// an HTTP/1.1 upgrade on this connector.
///
/// An HTTP/1.1 client already resolves to the `offer_h2 = false` policy, so that
/// shared configuration is returned as-is and no `ClientConfig` clone — root
/// store included — is paid per WebSocket connection. A prepared policy's two
/// variants are clones of one configuration, so they share rustls' session
/// store and the `offer_h2 = false` variant is returned directly as well.
///
/// The remaining case is a non-prepared HTTP/2 client: its `offer_h2 = true`
/// cache entry and the `offer_h2 = false` entry are built independently and so
/// hold distinct session stores. Returning the `offer_h2 = false` entry would be
/// byte-identical in policy but would silently drop the resumption sharing the
/// previous clone provided. Clone the primary `offer_h2 = true` configuration
/// and replace `alpn_protocols` instead: a `ClientConfig` clone shares the
/// `Resumption` store, so a session either path stores can be resumed by the
/// other.
pub fn websocket_rustls_config(client: &ClientConfig) -> Arc<rustls::ClientConfig> {
    if client.prepared_tls.is_none()
        && matches!(client.http_version, HttpVersion::Http2PriorKnowledge)
    {
        let mut config = (*rustls_config(client)).clone();
        config.alpn_protocols = vec![b"http/1.1".to_vec()];
        Arc::new(config)
    } else {
        rustls_config_for(client, false)
    }
}

/// Build the non-prepared client TLS config for one `ssl_verify` mode.
#[expect(
    clippy::expect_used,
    reason = "invariant: the aws-lc provider supports rustls' safe default protocol versions"
)]
fn build_non_prepared_rustls_config(ssl_verify: bool, offer_h2: bool) -> Arc<rustls::ClientConfig> {
    let roots = if ssl_verify {
        crate::transport_sdk::tls::native_root_cert_store()
    } else {
        Arc::new(rustls::RootCertStore::empty())
    };
    // Feature unification links multiple crypto providers, so select one
    // explicitly instead of relying on rustls process-global inference.
    let provider = Arc::new(rustls::crypto::aws_lc_rs::default_provider());
    let mut cfg = rustls::ClientConfig::builder_with_provider(provider.clone())
        .with_safe_default_protocol_versions()
        .expect("aws-lc supports rustls safe default protocol versions")
        .with_root_certificates(roots)
        .with_no_client_auth();
    if !ssl_verify {
        cfg.dangerous()
            .set_certificate_verifier(Arc::new(NoCertificateVerification::new(provider)));
    }
    cfg.alpn_protocols = if offer_h2 {
        vec![b"h2".to_vec(), b"http/1.1".to_vec()]
    } else {
        vec![b"http/1.1".to_vec()]
    };
    Arc::new(cfg)
}

/// Race `fut` against a [`Clock`] timer of `timeout_ns`. If the future resolves
/// first its output is returned; if the timer fires first, `on_timeout()` builds
/// the error. A `None` / non-positive `timeout_ns` disables the timer entirely
/// (a pure pass-through — the un-raced hot path). The timer is driven through the
/// crate's [`Clock`] (SimClock in tests), never hardcoded `tokio::time`, so
/// virtual-time runs stay deterministic.
pub(crate) async fn with_timeout<T, E>(
    clock: Rc<dyn Clock>,
    timeout_ns: Option<i64>,
    fut: impl Future<Output = Result<T, E>>,
    on_timeout: impl FnOnce() -> E,
) -> Result<T, E> {
    match timeout_ns.filter(|&t| t > 0) {
        None => fut.await,
        Some(t) => {
            let timer = clock.sleep(t);
            futures::pin_mut!(fut);
            tokio::select! {
                biased;
                res = &mut fut => res,
                _ = timer => Err(on_timeout()),
            }
        }
    }
}

/// Establish a connection to `url`, enforcing `cfg.connect_timeout_ns` (when set
/// to a positive value) around each DNS -> TCP -> TLS -> handshake trial by
/// racing it against a [`Clock`] timer. A `None`/non-positive timeout means "no
/// deadline". Up to `cfg.max_connect_retries` further trials follow a
/// connect-phase failure, so that deadline bounds one trial and not the whole
/// call. `trace` is filled with connect timings.
pub async fn establish(
    url: &Url,
    cfg: &ClientConfig,
    clock: Rc<dyn Clock>,
    trace: &mut TraceData,
) -> Result<(Sender, SocketInfo), ErrorDetails> {
    let resolver = CachingDnsResolver::default();
    establish_with_resolver(url, cfg, clock, trace, &resolver).await
}

/// Establish using an injected DNS policy.
///
/// Connection managers reuse a resolver across connections so trace records can
/// distinguish cache hits from misses; standalone callers retain
/// [`establish`]'s request-local behavior.
pub async fn establish_with_resolver(
    url: &Url,
    cfg: &ClientConfig,
    clock: Rc<dyn Clock>,
    trace: &mut TraceData,
    resolver: &dyn DnsResolver,
) -> Result<(Sender, SocketInfo), ErrorDetails> {
    // One initial trial plus up to `max_connect_retries` further tries. Only
    // pre-send `ErrorKind::Connect` failures (DNS/TCP/TLS/handshake) are worth
    // retrying, because the request bytes never left the client and the server
    // cannot have observed a partial request. Connect timeouts and every
    // post-send outcome are handed back to the caller unchanged. The retry loop
    // and clock-driven linear backoff are shared with the gRPC transport via
    // `transport::retry::retry_connect`.
    crate::transport_sdk::retry_connect(
        &clock,
        cfg.max_connect_retries,
        cfg.connect_retry_backoff_ns,
        |err: &ErrorDetails| err.kind == ErrorKind::Connect,
        None,
        async || establish_once(url, cfg, &clock, trace, resolver).await,
    )
    .await
}

/// Establish a connection with the connect-phase deadline applied, but without
/// retry. `establish_with_resolver` layers retry-with-backoff on top of this.
async fn establish_once(
    url: &Url,
    cfg: &ClientConfig,
    clock: &Rc<dyn Clock>,
    trace: &mut TraceData,
    resolver: &dyn DnsResolver,
) -> Result<(Sender, SocketInfo), ErrorDetails> {
    let timeout_ns = cfg.connect_timeout_ns;
    with_timeout(
        clock.clone(),
        timeout_ns,
        establish_inner(url, cfg, clock.clone(), trace, resolver),
        || ErrorDetails::timeout_after("connect", timeout_ns.unwrap_or_default()),
    )
    .await
}

/// Map a shared-dial failure onto this transport's error vocabulary.
///
/// Every variant except a proxy refusal is [`ErrorKind::Connect`], which is
/// what `establish_with_resolver` retries: the request bytes never left the
/// client, so re-establishing cannot re-issue an observed request. A proxy
/// refusal keeps the proxy's own classification, so an HTTP 407 or a malformed
/// `CONNECT` response stays unretried exactly as before.
fn dial_error(
    error: crate::transport_sdk::dial::DialError,
    url: &Url,
    cfg: &ClientConfig,
) -> ErrorDetails {
    let errno = match &error {
        crate::transport_sdk::dial::DialError::Tcp { source, .. } => source.raw_os_error(),
        _ => None,
    };
    match (error, errno) {
        (crate::transport_sdk::dial::DialError::Refused(details), _) => details,
        (
            crate::transport_sdk::dial::DialError::Tcp {
                host,
                port,
                address,
                source,
            },
            Some(errno),
        ) if source.kind() == std::io::ErrorKind::ConnectionRefused
            && url.scheme() == "http"
            && cfg.ssl_verify
            && cfg.prepared_tls.is_none()
            && cfg.proxy.is_none() =>
        {
            use crate::cpython_compat::repr::python_repr_str;
            let host = crate::model::exchange::redact::redact_error_detail(&host);
            let socket = match address {
                std::net::SocketAddr::V4(address) => format!(
                    "({}, {})",
                    python_repr_str(&address.ip().to_string()),
                    address.port()
                ),
                // asyncio's IPv6 sockaddr includes flowinfo and scope id.
                std::net::SocketAddr::V6(address) => format!(
                    "({}, {}, {}, {})",
                    python_repr_str(&address.ip().to_string()),
                    address.port(),
                    address.flowinfo(),
                    address.scope_id()
                ),
            };
            let cause = format!(
                "ConnectionRefusedError({}, {})",
                errno,
                python_repr_str(&format!("Connect call failed {socket}"))
            );
            let repr = format!(
                "ClientConnectorError(ConnectionKey(host={}, port={port}, is_ssl=False, ssl=True, proxy=None, proxy_auth=None, proxy_headers_hash=None, server_hostname=None), {cause})",
                python_repr_str(&host)
            );
            ErrorDetails::from_exception_parts(
                ErrorKind::Connect,
                "ClientConnectorError",
                &repr,
                Some(&cause),
                vec![
                    "ClientConnectorError".to_owned(),
                    "ConnectionRefusedError".to_owned(),
                ],
            )
        }
        (other, _) => ErrorDetails {
            kind: ErrorKind::Connect,
            code: None,
            message: other.to_string(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        }
        .classified_as(other.failure_class()),
    }
}

async fn establish_inner(
    url: &Url,
    cfg: &ClientConfig,
    clock: Rc<dyn Clock>,
    trace: &mut TraceData,
    resolver: &dyn DnsResolver,
) -> Result<(Sender, SocketInfo), ErrorDetails> {
    // Unix-domain socket path: connect over UDS, bypassing the TCP/IP stack.
    // Cleartext HTTP/2 is used only for explicit prior knowledge; the request
    // URL still supplies the HTTP path + Host header.
    #[cfg(unix)]
    if let Some(path) = &cfg.uds_path {
        trace.tcp_connect_start_ns = Some(clock.now_ns());
        let stream = crate::transport_sdk::dial::dial_uds(path)
            .await
            .map_err(|error| dial_error(error, url, cfg))?;
        trace.tcp_connect_end_ns = Some(clock.now_ns());
        let sender = handshake(
            TokioIo::new(stream),
            matches!(cfg.http_version, HttpVersion::Http2PriorKnowledge),
        )
        .await?;
        let dummy = SocketAddr::from(([127, 0, 0, 1], 0));
        return Ok((
            sender,
            SocketInfo {
                local: dummy,
                remote: dummy,
                #[cfg(all(test, unix))]
                receive_buffer_bytes: None,
                #[cfg(all(test, target_os = "linux"))]
                user_timeout_millis: None,
            },
        ));
    }

    let host = url
        .host_str()
        .ok_or_else(|| ErrorDetails::other("missing host"))?;
    let is_tls = url.scheme() == "https";
    let port = url
        .port_or_known_default()
        .unwrap_or(if is_tls { 443 } else { 80 });

    // When a proxy is configured, tunnel via
    // HTTP CONNECT: the proxy resolves the origin, so we must not resolve it
    // locally. Otherwise resolve and connect to the origin directly, unchanged —
    // DNS stays outside the TCP-connect span exactly as before.
    // The dial itself is the shared `crate::transport_sdk::dial` primitives,
    // composed here rather than driven through `StreamDialer` so each phase
    // keeps its own clock bracket: that trait is deliberately clock-free, and
    // this transport records DNS, TCP, and TLS spans separately.
    let (tcp, remote) = if let Some(proxy) = &cfg.proxy {
        // The origin is the proxy's to resolve, but the *proxy host* is the
        // peer this client dials, so it goes through the same resolver: that is
        // where the oracle's connector applies its `family` to the proxy-host
        // lookup (`_create_proxy_connection` -> `_create_direct_connection`).
        let dns_cache_ttl_ns = cfg.use_dns_cache.then_some(cfg.dns_cache_ttl_ns).flatten();
        let proxy_addresses = resolver
            .resolve(&proxy.host, proxy.port, dns_cache_ttl_ns, &clock, trace)
            .await?;
        trace.tcp_connect_start_ns = Some(clock.now_ns());
        let stream = crate::transport_sdk::dial::dial_tcp_with_socket_config(
            host,
            port,
            &[],
            Some(proxy),
            &proxy_addresses,
            &cfg.socket,
        )
        .await
        .map_err(|error| dial_error(error, url, cfg))?;
        let peer = stream.peer_addr().map_err(ErrorDetails::from)?;
        (stream, peer)
    } else {
        // `use_dns_cache = false` and an absent TTL both mean "do not cache",
        // which is the one policy value the shared resolver takes.
        let dns_cache_ttl_ns = cfg.use_dns_cache.then_some(cfg.dns_cache_ttl_ns).flatten();
        let addresses = resolver
            .resolve(host, port, dns_cache_ttl_ns, &clock, trace)
            .await?;
        trace.tcp_connect_start_ns = Some(clock.now_ns());
        let stream = crate::transport_sdk::dial::dial_tcp_with_socket_config(
            host,
            port,
            &addresses,
            None,
            &[],
            &cfg.socket,
        )
        .await
        .map_err(|error| dial_error(error, url, cfg))?;
        let remote = stream.peer_addr().map_err(ErrorDetails::from)?;
        (stream, remote)
    };
    let local = tcp.local_addr().map_err(ErrorDetails::from)?;
    #[cfg(all(test, unix))]
    let receive_buffer_bytes = socket2::SockRef::from(&tcp).recv_buffer_size().ok();
    #[cfg(all(test, target_os = "linux"))]
    let user_timeout_millis = tcp_user_timeout_millis(&tcp).ok();

    let force_h2 = matches!(cfg.http_version, HttpVersion::Http2PriorKnowledge);

    let sender = if is_tls {
        trace.tls_connect_start_ns = Some(clock.now_ns());
        let tls = crate::transport_sdk::dial::wrap_tls(tcp, host, port, rustls_config(cfg))
            .await
            .map_err(|error| dial_error(error, url, cfg))?;
        let connected_ns = clock.now_ns();
        trace.tls_connect_end_ns = Some(connected_ns);
        // The public TCP span includes TLS while the dedicated TLS fields retain
        // the narrower handshake bracket.
        trace.tcp_connect_end_ns = Some(connected_ns);
        // HTTP/1.1 offers only `http/1.1` in ALPN, so only explicit HTTP/2
        // can have negotiated `h2`.
        //
        // A different selected ALPN protocol cannot carry an h2 preface on this
        // connection, even if the server also supports h2 but prefers HTTP/1.1.
        // Driving the h2 handshake anyway sends a preface the peer reads as
        // garbage, and the failure only surfaces much later as
        // an opaque `send: http2 error` with no hint that the protocol was
        // never agreed. Fail here instead, naming what was negotiated. A
        // server that returns no ALPN at all is left alone: it made no
        // declaration, and the prior-knowledge path is unchanged for it.
        if force_h2
            && let Some(negotiated) = tls.get_ref().1.alpn_protocol()
            && negotiated != b"h2"
        {
            return Err(dial_error(
                crate::transport_sdk::dial::DialError::Tls {
                    class: crate::model::exchange::measure::FailureClass::Tls,
                    message: format!(
                        "TLS handshake to {host}:{port} negotiated ALPN {:?}, but this run requires HTTP/2 (endpoint.http2 = true): configure the server to select h2 for this connection or disable endpoint.http2",
                        String::from_utf8_lossy(negotiated)
                    ),
                },
                url,
                cfg,
            ));
        }
        handshake(TokioIo::new(tls), force_h2).await?
    } else {
        trace.tcp_connect_end_ns = Some(clock.now_ns());
        let use_h2 = force_h2; // cleartext: h2 only via prior-knowledge
        handshake(TokioIo::new(tcp), use_h2).await?
    };

    trace.local_ip = Some(local.ip().to_string());
    trace.local_port = Some(local.port());
    trace.remote_ip = Some(remote.ip().to_string());
    trace.remote_port = Some(remote.port());

    Ok((
        sender,
        SocketInfo {
            local,
            remote,
            #[cfg(all(test, unix))]
            receive_buffer_bytes,
            #[cfg(all(test, target_os = "linux"))]
            user_timeout_millis,
        },
    ))
}

#[cfg(all(test, target_os = "linux"))]
fn tcp_user_timeout_millis(stream: &tokio::net::TcpStream) -> std::io::Result<u32> {
    let mut value: libc::c_uint = 0;
    let mut len = std::mem::size_of_val(&value) as libc::socklen_t;
    // SAFETY: `stream` owns a live descriptor for the whole call, and
    // `value`/`len` describe a writable `c_uint` option buffer.
    let result = unsafe {
        libc::getsockopt(
            std::os::fd::AsRawFd::as_raw_fd(stream),
            libc::IPPROTO_TCP,
            libc::TCP_USER_TIMEOUT,
            std::ptr::from_mut(&mut value).cast(),
            &mut len,
        )
    };
    if result == 0 {
        Ok(value)
    } else {
        Err(std::io::Error::last_os_error())
    }
}

/// Drive the client handshake over an already-established stream.
///
/// The injection point for a connection this module did not dial: a
/// `tokio::io::duplex` pair under a deterministic test, or any
/// non-TCP carrier. `establish_inner` reaches the same code through its own
/// dial path, so both share one handshake implementation.
pub async fn handshake_over_stream<I>(io: I, use_h2: bool) -> Result<Sender, ErrorDetails>
where
    I: hyper::rt::Read + hyper::rt::Write + Unpin + 'static,
{
    handshake(io, use_h2).await
}

#[cfg(all(test, unix))]
mod socket_policy_tests {
    use super::*;
    use crate::clock::SimClock;
    use crate::transport_sdk::proxy::ProxyConfig;
    use crate::transport_sdk::socket::{ReceiveBufferPolicy, SocketConfig, apply_socket_opts_with};
    use tokio::io::{AsyncReadExt, AsyncWriteExt};

    #[test]
    fn client_receive_buffer_policy_reaches_direct_and_proxy_sockets() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::client_receive_buffer_policy_reaches_direct_and_proxy_sockets"
            ),
            &[],
        ) {
            return;
        }
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        tokio::task::LocalSet::new().block_on(&runtime, async {
            for policy in [ReceiveBufferPolicy::Auto, ReceiveBufferPolicy::Oracle] {
                let socket = SocketConfig {
                    receive_buffer: policy,
                    ..SocketConfig::default()
                };
                // Derive the expected readback on this kernel, including its
                // clamp/doubling/fallback behavior, without assuming a sysctl.
                let reference = socket2::Socket::new(
                    socket2::Domain::IPV4,
                    socket2::Type::STREAM,
                    Some(socket2::Protocol::TCP),
                )
                .unwrap();
                apply_socket_opts_with(&socket2::SockRef::from(&reference), &socket).unwrap();
                let expected = reference.recv_buffer_size().unwrap();
                for via_proxy in [false, true] {
                    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                    let address = listener.local_addr().unwrap();
                    let (release_tx, release_rx) = tokio::sync::oneshot::channel();
                    let peer = tokio::task::spawn_local(async move {
                        let (mut stream, _) = listener.accept().await.unwrap();
                        if via_proxy {
                            let mut request = Vec::new();
                            while !request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                                let mut chunk = [0; 1024];
                                let read = stream.read(&mut chunk).await.unwrap();
                                assert!(read > 0 && request.len() < 8192);
                                request.extend_from_slice(&chunk[..read]);
                            }
                            assert!(request.starts_with(b"CONNECT origin.invalid:8000 "));
                            stream.write_all(b"HTTP/1.1 200 OK\r\n\r\n").await.unwrap();
                        }
                        release_rx.await.unwrap();
                        drop(stream);
                    });
                    let config = ClientConfig {
                        socket: socket.clone(),
                        proxy: via_proxy.then(|| ProxyConfig {
                            host: "127.0.0.1".to_owned(),
                            port: address.port(),
                            auth_header: None,
                        }),
                        ..ClientConfig::default()
                    };
                    let url = Url::parse(&if via_proxy {
                        "http://origin.invalid:8000".to_owned()
                    } else {
                        format!("http://{address}")
                    })
                    .unwrap();
                    let (sender, info) = establish(
                        &url,
                        &config,
                        Rc::new(SimClock::new()),
                        &mut TraceData::default(),
                    )
                    .await
                    .unwrap();
                    assert_eq!(
                        info.receive_buffer_bytes,
                        Some(expected),
                        "ClientConfig policy {policy:?}, proxy={via_proxy}"
                    );
                    assert_eq!(info.remote, address);
                    drop(sender);
                    release_tx.send(()).unwrap();
                    peer.await.unwrap();
                }
            }
        });
    }

    /// The AgentX public journeys supply these effective values. Prove that the
    /// real ClientConfig -> establish path applies them to its own dialed socket.
    #[cfg(target_os = "linux")]
    #[test]
    fn client_tcp_user_timeout_reaches_actual_direct_socket() {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        tokio::task::LocalSet::new().block_on(&runtime, async {
            for expected in [900_000, 450_000] {
                let env = std::collections::BTreeMap::from([(
                    "AIPERF_HTTP_TCP_USER_TIMEOUT".to_owned(),
                    expected.to_string(),
                )]);
                let config = ClientConfig::default().with_environment_map(&env).unwrap();
                assert_eq!(config.socket.user_timeout_millis, expected);

                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let address = listener.local_addr().unwrap();
                let (release_tx, release_rx) = tokio::sync::oneshot::channel();
                let peer = tokio::task::spawn_local(async move {
                    let (_stream, _) = listener.accept().await.unwrap();
                    release_rx.await.unwrap();
                });
                let url = Url::parse(&format!("http://{address}")).unwrap();
                let (sender, info) = establish(
                    &url,
                    &config,
                    Rc::new(SimClock::new()),
                    &mut TraceData::default(),
                )
                .await
                .unwrap();
                assert_eq!(info.user_timeout_millis, Some(expected));
                assert_eq!(info.remote, address);
                drop(sender);
                release_tx.send(()).unwrap();
                peer.await.unwrap();
            }
        });
    }
}

/// Name of the environment variable overriding h2's local reset-stream cap.
///
/// @env type: usize
/// @env default: null
/// @env description: Overrides hyper's h2 `max_concurrent_reset_streams` cap (h2 default 50) on the local end of each new HTTP/2 connection, for stress tests driving cancellation bursts large enough to purge and then receive a late frame for a purged stream (a connection-level protocol error). Unset, empty, non-numeric, and non-Unicode values are all silently ignored and leave hyper's built-in default in effect; there is no error path. Read fresh for every connection handshake (not cached).
const H2_MAX_RESET_STREAMS_ENV: &str = "AIPERF_H2_MAX_RESET_STREAMS";

/// Reads and parses [`H2_MAX_RESET_STREAMS_ENV`] for one handshake. Any
/// failure to read or parse the value is silently ignored (`None`): this is a
/// best-effort stress-test knob, not a validated setting, so it has no error
/// path.
fn h2_max_reset_streams_override() -> Option<usize> {
    crate::env::read_raw(H2_MAX_RESET_STREAMS_ENV)
        .ok()
        .flatten()
        .and_then(|value| value.parse::<usize>().ok())
}

async fn handshake<I>(io: I, use_h2: bool) -> Result<Sender, ErrorDetails>
where
    I: hyper::rt::Read + hyper::rt::Write + Unpin + 'static,
{
    let reads = SocketReads::default();
    let io = ReadCountingIo::new(io, reads.clone());
    if use_h2 {
        // h2 remembers only `max_concurrent_reset_streams` locally reset streams
        // (default 50); past that the oldest is purged, and a late frame for a
        // purged stream is a connection-level protocol error that terminates the
        // connection. Large cancellation bursts can hit that, so stress tests may
        // raise the cap with `AIPERF_H2_MAX_RESET_STREAMS`.
        let mut builder = hyper::client::conn::http2::Builder::new(LocalExec);
        if let Some(cap) = h2_max_reset_streams_override() {
            builder.max_concurrent_reset_streams(cap);
        }
        let (sender, conn) = builder.handshake(io).await.map_err(|e| {
            ErrorDetails {
                kind: ErrorKind::Connect,
                code: None,
                message: format!("h2 handshake: {e}"),
                cause: None,
                cause_chain: None,
                response_observation: None,
                timeout_deadline: None,
                report_type_override: None,
            }
            .caused_by("hyper::Error", &e)
            .classified_as(e.failure_class(ExchangePhase::Head))
        })?;
        tokio::task::spawn_local(async move {
            let _ = conn.await;
        });
        Ok(Sender::H2(sender, reads))
    } else {
        let (sender, conn) = hyper::client::conn::http1::handshake(io)
            .await
            .map_err(|e| {
                ErrorDetails {
                    kind: ErrorKind::Connect,
                    code: None,
                    message: format!("h1 handshake: {e}"),
                    cause: None,
                    cause_chain: None,
                    response_observation: None,
                    timeout_deadline: None,
                    report_type_override: None,
                }
                .caused_by("hyper::Error", &e)
                .classified_as(e.failure_class(ExchangePhase::Head))
            })?;
        tokio::task::spawn_local(async move {
            let _ = conn.await;
        });
        Ok(Sender::H1(sender, reads))
    }
}
