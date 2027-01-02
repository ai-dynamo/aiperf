// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The shared byte-stream dial seam.
//!
//! Every wire transport establishes a connection the same way -- retry, then a
//! connect deadline, then dial-and-upgrade -- and shares the first layer
//! already ([`crate::transport_sdk::retry::retry_connect`]). This module owns the third
//! layer's dial half, which is the only part that is genuinely common: the
//! upgrade above it produces a `hyper` sender, a `WebSocketStream`, or a tonic
//! `Channel`, three types with no useful common supertype and three different
//! reuse models.
//!
//! Two properties let one trait serve all three transports:
//!
//! - **Every dialed stream is `Send`.** gRPC's bounds are non-negotiable
//!   (`tonic::transport::Channel::connect` requires a `Send` connector whose
//!   response is `Send`), and `TcpStream`, `UnixStream`, `TlsStream`, and
//!   `DuplexStream` all satisfy it, so the strictest transport's requirement
//!   costs the other two nothing.
//! - **The seam is clock-free.** `Rc<dyn Clock>` is deliberately `!Send`, so
//!   nothing gRPC must hold can carry it. Deadlines, retry backoff, and trace
//!   stamping stay with the caller -- which is where all three transports
//!   already keep them.

use std::sync::Arc;

use crate::model::exchange::measure::FailureClass;
use tokio::net::TcpStream;

use crate::transport_sdk::proxy::ProxyConfig;

/// Whether this build can dial a Unix-domain socket.
///
/// [`TcpDialer`]'s UDS branch is `#[cfg(unix)]`, so on other targets a
/// [`DialTarget::uds_path`] is never dialed. Callers that accept a UDS path
/// must reject it on such targets rather than let it become a silent fallback
/// to TCP.
pub const UNIX_DOMAIN_SOCKET_SUPPORTED: bool = cfg!(unix);

/// What to dial, resolved from a transport's own configuration.
///
/// Carries no clock, no deadline, and no trace: those belong to the caller.
#[derive(Clone, Debug, Default)]
pub struct DialTarget {
    /// Host to connect to, and the TLS server name when `tls` is set.
    pub host: String,
    /// Port to connect to. Ignored for a Unix-domain dial.
    pub port: u16,
    /// Addresses the caller already resolved for `host`.
    ///
    /// Empty leaves resolution to the OS at dial time. A caller with its own
    /// resolution policy — a cache, a trace of lookup facts, a clock-timed
    /// deadline around the lookup — resolves first and passes the result here,
    /// because resolution needs a clock and this seam is deliberately
    /// clock-free.
    pub addrs: Vec<std::net::SocketAddr>,
    /// Connect over this Unix-domain socket path instead of TCP.
    pub uds_path: Option<String>,
    /// Reach the host through this proxy's `CONNECT` tunnel.
    pub proxy: Option<ProxyConfig>,
    /// Addresses the caller already resolved for the *proxy* host.
    ///
    /// Empty leaves the proxy-host resolution to the OS. A caller applying an
    /// address-family policy resolves the proxy host through its own resolver
    /// and passes the result here, because the proxy host — not the origin —
    /// is the TCP peer a `CONNECT` tunnel dials.
    pub proxy_addrs: Vec<std::net::SocketAddr>,
    /// Wrap the dialed stream in TLS using this client configuration.
    ///
    /// An `Arc<rustls::ClientConfig>` rather than a policy flag so the caller
    /// keeps ownership of verifier selection and configuration memoization.
    pub tls: Option<Arc<rustls::ClientConfig>>,
}

/// A dial failure, in the vocabulary every transport can map to its own error.
#[derive(Debug)]
pub enum DialError {
    /// The transport-level connect failed (DNS, TCP, UDS, or the proxy's own
    /// connect). A caller's connect fallback is authorized.
    Connect {
        /// Which connect failed, as the oracle names it.
        class: FailureClass,
        /// Diagnostic text naming the dialed target.
        message: String,
    },
    /// A resolved direct TCP dial failed. Retain the last attempted address
    /// and OS error so HTTP can project the real connector exception cause.
    Tcp {
        /// Authored host (which may differ from the resolved address).
        host: String,
        /// Authored port.
        port: u16,
        /// Last address tried by Tokio's ordered address loop.
        address: std::net::SocketAddr,
        /// Original error, not a diagnostic reconstructed from display text.
        source: std::io::Error,
    },
    /// The proxy answered and refused the tunnel. Distinct from
    /// [`Self::Connect`] because a refusal is not a transport-level failure a
    /// fallback should paper over, and it must not be retried as one.
    ///
    /// Carries the original `ErrorDetails` so a caller whose retry policy
    /// keys on `ErrorKind` sees the proxy's own classification (an HTTP 407,
    /// a malformed `CONNECT` response) rather than a flattened one.
    Refused(crate::model::exchange::measure::ErrorDetails),
    /// The TLS handshake failed, or the server name was not valid.
    Tls {
        /// [`FailureClass::Certificate`] for a rejected peer certificate,
        /// otherwise [`FailureClass::Tls`].
        class: FailureClass,
        /// Diagnostic text naming the dialed target.
        message: String,
    },
    /// The target could not be dialed as described.
    InvalidTarget(String),
}

impl std::fmt::Display for DialError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Connect { message, .. }
            | Self::Tls { message, .. }
            | Self::InvalidTarget(message) => formatter.write_str(message),
            Self::Tcp {
                host, port, source, ..
            } => {
                write!(formatter, "TCP connect to {host}:{port}: {source}")
            }
            Self::Refused(details) => formatter.write_str(&details.message),
        }
    }
}

impl std::error::Error for DialError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Tcp { source, .. } => Some(source),
            _ => None,
        }
    }
}

impl DialError {
    /// The oracle failure class this dial failure exports under, when the
    /// failure carries one (a proxy refusal carries its own details).
    pub fn failure_class(&self) -> Option<FailureClass> {
        match self {
            Self::Connect { class, .. } | Self::Tls { class, .. } => Some(*class),
            // A direct TCP dial failure is the oracle's connector class.
            Self::Tcp { .. } => Some(FailureClass::Connector),
            Self::Refused(_) | Self::InvalidTarget(_) => None,
        }
    }

    fn connect(class: FailureClass, message: String) -> Self {
        Self::Connect { class, message }
    }
}

/// Classify a TLS handshake failure: a rejected peer certificate is the
/// oracle's `ClientConnectorCertificateError`, anything else (a plaintext
/// peer, a protocol mismatch, an alert) its `ClientConnectorSSLError`.
fn tls_failure_class(error: &std::io::Error) -> FailureClass {
    match error
        .get_ref()
        .and_then(|inner| inner.downcast_ref::<rustls::Error>())
    {
        Some(rustls::Error::InvalidCertificate(_)) => FailureClass::Certificate,
        _ => FailureClass::Tls,
    }
}

/// One established byte stream.
///
/// An enum rather than a boxed trait object: a connection's every read and
/// write goes through this type, and a vtable hop per frame is not worth
/// paying to hide four known carriers. The `Memory` variant makes the
/// deterministic test carrier first-class rather than a bolt-on, which is what
/// lets one dialer serve the real and virtual paths alike.
#[derive(Debug)]
pub enum DialedStream {
    /// A plain TCP connection.
    Tcp(TcpStream),
    /// A TLS session over TCP.
    Tls(Box<tokio_rustls::client::TlsStream<TcpStream>>),
    /// A Unix-domain connection.
    #[cfg(unix)]
    Uds(tokio::net::UnixStream),
    /// An in-memory pipe, used by deterministic tests. It registers nothing
    /// with the OS IO reactor, which is what lets it work under a virtual
    /// clock driver that never parks the runtime.
    Memory(tokio::io::DuplexStream),
}

macro_rules! dispatch_stream {
    ($self:expr, $stream:ident => $body:expr) => {
        match $self.get_mut() {
            DialedStream::Tcp($stream) => $body,
            DialedStream::Tls($stream) => $body,
            #[cfg(unix)]
            DialedStream::Uds($stream) => $body,
            DialedStream::Memory($stream) => $body,
        }
    };
}

impl tokio::io::AsyncRead for DialedStream {
    fn poll_read(
        self: std::pin::Pin<&mut Self>,
        context: &mut std::task::Context<'_>,
        buffer: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        dispatch_stream!(self, stream => std::pin::Pin::new(stream).poll_read(context, buffer))
    }
}

impl tokio::io::AsyncWrite for DialedStream {
    fn poll_write(
        self: std::pin::Pin<&mut Self>,
        context: &mut std::task::Context<'_>,
        data: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        dispatch_stream!(self, stream => std::pin::Pin::new(stream).poll_write(context, data))
    }

    fn poll_flush(
        self: std::pin::Pin<&mut Self>,
        context: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        dispatch_stream!(self, stream => std::pin::Pin::new(stream).poll_flush(context))
    }

    fn poll_shutdown(
        self: std::pin::Pin<&mut Self>,
        context: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        dispatch_stream!(self, stream => std::pin::Pin::new(stream).poll_shutdown(context))
    }
}

/// Connect over a Unix-domain socket.
///
/// Carries none of the TCP tuning below, and TLS over a local socket has no
/// peer to authenticate.
#[cfg(unix)]
pub async fn dial_uds(path: &str) -> Result<tokio::net::UnixStream, DialError> {
    tokio::net::UnixStream::connect(path)
        .await
        .map_err(|error| {
            DialError::connect(
                FailureClass::UnixConnector,
                format!("UDS connect {path}: {error}"),
            )
        })
}

/// Connect over TCP — directly or through a proxy `CONNECT` tunnel — and apply
/// the shared socket options under the default socket configuration.
///
/// This is the entry point every caller that does not select a policy uses
/// (`TcpDialer`, and therefore WebSocket and gRPC); it is not a compatibility
/// wrapper. `addrs` is consulted first when non-empty, so a caller that
/// resolved with its own policy dials exactly what it resolved. `proxy_addrs`
/// is the same for the proxy host, which is the peer a tunnel actually dials.
pub async fn dial_tcp(
    host: &str,
    port: u16,
    addrs: &[std::net::SocketAddr],
    proxy: Option<&ProxyConfig>,
    proxy_addrs: &[std::net::SocketAddr],
) -> Result<TcpStream, DialError> {
    dial_tcp_with_socket_config(
        host,
        port,
        addrs,
        proxy,
        proxy_addrs,
        &crate::transport_sdk::socket::SocketConfig::default(),
    )
    .await
}

/// Connect over TCP — directly or through a proxy `CONNECT` tunnel — and apply
/// the shared socket options under an explicit resolved socket configuration.
///
/// `addrs` is consulted first when non-empty, so a caller that resolved with
/// its own policy dials exactly what it resolved. `proxy_addrs` is the same
/// for the proxy host, which is the peer a tunnel actually dials. Callers that
/// use the defaults pass [`crate::transport_sdk::socket::SocketConfig::default`].
pub async fn dial_tcp_with_socket_config(
    host: &str,
    port: u16,
    addrs: &[std::net::SocketAddr],
    proxy: Option<&ProxyConfig>,
    proxy_addrs: &[std::net::SocketAddr],
    socket_config: &crate::transport_sdk::socket::SocketConfig,
) -> Result<TcpStream, DialError> {
    let tcp = match proxy {
        Some(proxy) => {
            crate::transport_sdk::proxy::connect_via_proxy(proxy, host, port, proxy_addrs)
                .await
                .map_err(|error| {
                    // The proxy's own connect failure is retryable; a tunnel the
                    // proxy answered and refused is not.
                    if error.kind == crate::model::exchange::measure::ErrorKind::Connect {
                        DialError::connect(FailureClass::ProxyConnection, error.message)
                    } else {
                        DialError::Refused(error)
                    }
                })?
        }
        None if addrs.is_empty() => TcpStream::connect((host, port)).await.map_err(|error| {
            DialError::connect(
                FailureClass::Connector,
                format!("TCP connect to {host}:{port}: {error}"),
            )
        })?,
        None => TcpStream::connect(addrs).await.map_err(|source| {
            // This branch has at least one resolved address. Tokio returns
            // the last attempted address's error after exhausting the slice.
            match addrs.last() {
                Some(address) => DialError::Tcp {
                    host: host.to_owned(),
                    port,
                    address: *address,
                    source,
                },
                None => DialError::connect(
                    FailureClass::Connector,
                    format!("TCP connect to {host}:{port}: {source}"),
                ),
            }
        })?,
    };
    crate::transport_sdk::socket::apply_socket_opts_with(
        &socket2::SockRef::from(&tcp),
        socket_config,
    )
    .map_err(|error| {
        DialError::connect(
            FailureClass::Connector,
            format!("required TCP socket setup failed: {error}"),
        )
    })?;
    Ok(tcp)
}

/// Complete a TLS handshake over an established TCP connection.
///
/// `port` names the dialed target in the failure diagnostic, matching the
/// TCP connect message and the oracle's address-bearing connection errors.
pub async fn wrap_tls(
    tcp: TcpStream,
    server_name: &str,
    port: u16,
    tls: Arc<rustls::ClientConfig>,
) -> Result<tokio_rustls::client::TlsStream<TcpStream>, DialError> {
    let name =
        rustls::pki_types::ServerName::try_from(server_name.to_owned()).map_err(|error| {
            DialError::Tls {
                class: FailureClass::Tls,
                message: format!("invalid TLS server name: {error}"),
            }
        })?;
    tokio_rustls::TlsConnector::from(tls)
        .connect(name, tcp)
        .await
        .map_err(|error| DialError::Tls {
            class: tls_failure_class(&error),
            message: format!("TLS handshake to {server_name}:{port} failed: {error}"),
        })
}

/// Establishes the byte stream a transport then upgrades.
///
/// Implementations must not hold a clock or apply a deadline; see the module
/// documentation for why. The future is `Send` because tonic's connector
/// position requires it, which costs nothing: every carrier is `Send`.
///
/// A caller that needs to time individual dial phases composes [`dial_uds`],
/// [`dial_tcp_with_socket_config`], and [`wrap_tls`] directly instead,
/// bracketing each with its own clock. Both paths run the same code.
#[async_trait::async_trait]
pub trait StreamDialer: Send + Sync {
    /// Dial `target`, returning the established stream.
    async fn dial(&self, target: &DialTarget) -> Result<DialedStream, DialError>;
}

/// The production dialer: Unix-domain, proxy `CONNECT`, or plain TCP, each
/// with the shared socket options applied, optionally wrapped in TLS.
///
/// **Scoped decision:** this dialer uses
/// `dial_tcp`, so it always gets `ReceiveBufferPolicy::default()` (`Auto`) and
/// cannot request the oracle's pinned `SO_RCVBUF`. The policy is exposed only
/// through `crate::transport_http_wire::config::ClientConfig`, which the HTTP
/// transport reads; the WebSocket and gRPC transports dial through this type
/// and therefore have no receive-buffer opt-in. That is deliberate: neither
/// transport has a parity-sensitive large-response comparison today, and
/// plumbing a policy through `DialTarget` would add a field every consumer must
/// carry for a knob only the HTTP transport uses. This is an accepted tradeoff.
pub struct TcpDialer;

#[async_trait::async_trait]
impl StreamDialer for TcpDialer {
    async fn dial(&self, target: &DialTarget) -> Result<DialedStream, DialError> {
        #[cfg(unix)]
        if let Some(path) = &target.uds_path {
            return Ok(DialedStream::Uds(dial_uds(path).await?));
        }

        let tcp = dial_tcp(
            &target.host,
            target.port,
            &target.addrs,
            target.proxy.as_ref(),
            &target.proxy_addrs,
        )
        .await?;
        match &target.tls {
            None => Ok(DialedStream::Tcp(tcp)),
            Some(tls) => Ok(DialedStream::Tls(Box::new(
                wrap_tls(tcp, &target.host, target.port, tls.clone()).await?,
            ))),
        }
    }
}

/// A dialer handing out pre-established in-memory streams, for deterministic
/// tests.
///
/// One dialer serves every transport: each pops a client half here and
/// upgrades it with its own protocol, so the three wire crates share one
/// carrier instead of three near-identical duplex connectors.
///
/// The server halves are deliberately *not* driven here. A test server holds
/// the run's `Rc<SimClock>` and is therefore `!Send`, while this type must be
/// `Send` to sit in tonic's connector position — so the caller creates the
/// pair with [`DuplexDialer::pair`], spawns its own `!Send` server on the
/// server half, and hands the client half over.
pub struct DuplexDialer {
    // A Mutex rather than a RefCell because StreamDialer is Send + Sync:
    // tonic's connector position requires it. Contended only at dial time.
    // Each critical section is one `Vec::pop`, so it is non-poisoning.
    streams: parking_lot::Mutex<Vec<tokio::io::DuplexStream>>,
}

impl DuplexDialer {
    /// Default in-memory pipe capacity. Large enough that a test's frames are
    /// not fragmented by the buffer unless the test means them to be.
    pub const DEFAULT_BUFFER_BYTES: usize = 64 * 1024;

    /// Build a dialer that will hand out `client` halves in order.
    pub fn new(clients: Vec<tokio::io::DuplexStream>) -> Self {
        Self {
            streams: parking_lot::Mutex::new(clients.into_iter().rev().collect()),
        }
    }

    /// Create one in-memory pair as `(client, server)`.
    pub fn pair() -> (tokio::io::DuplexStream, tokio::io::DuplexStream) {
        tokio::io::duplex(Self::DEFAULT_BUFFER_BYTES)
    }
}

#[async_trait::async_trait]
impl StreamDialer for DuplexDialer {
    async fn dial(&self, _target: &DialTarget) -> Result<DialedStream, DialError> {
        self.streams
            .lock()
            .pop()
            .map(DialedStream::Memory)
            .ok_or_else(|| {
                DialError::connect(
                    FailureClass::Connector,
                    "duplex dialer is out of streams".to_owned(),
                )
            })
    }
}

/// The dial seam applies the shared socket policy to the socket it returns.
///
/// Every wire transport dials through [`dial_tcp`] or
/// [`dial_tcp_with_socket_config`] — `http-wire` calls the latter for
/// both the direct and the proxy case
/// (the core http-wire client connection module) — so
/// reading the options back from a socket this function returned proves the
/// policy reaches a real transport connection rather than only a test fake.
#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::os::fd::AsRawFd;

    fn int_option(stream: &tokio::net::TcpStream, level: libc::c_int, name: libc::c_int) -> i32 {
        let mut value: libc::c_int = 0;
        let mut len = std::mem::size_of_val(&value) as libc::socklen_t;
        // SAFETY: `stream` owns a live socket descriptor for the whole call,
        // and `value`/`len` describe a `c_int` option buffer.
        let result = unsafe {
            libc::getsockopt(
                stream.as_raw_fd(),
                level,
                name,
                std::ptr::from_mut(&mut value).cast(),
                &mut len,
            )
        };
        assert_eq!(
            result,
            0,
            "getsockopt({name}) failed: {}",
            std::io::Error::last_os_error()
        );
        value
    }

    #[tokio::test]
    async fn dialed_socket_carries_the_shared_socket_policy() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind a loopback listener");
        let port = listener
            .local_addr()
            .expect("read the listener address")
            .port();

        let stream = super::dial_tcp_with_socket_config(
            "127.0.0.1",
            port,
            &[],
            None,
            &[],
            &crate::transport_sdk::socket::SocketConfig {
                receive_buffer: crate::transport_sdk::socket::ReceiveBufferPolicy::Oracle,
                ..crate::transport_sdk::socket::SocketConfig::default()
            },
        )
        .await
        .expect("dial the loopback listener");

        assert_eq!(int_option(&stream, libc::IPPROTO_TCP, libc::TCP_NODELAY), 1);
        assert_eq!(int_option(&stream, libc::SOL_SOCKET, libc::SO_KEEPALIVE), 1);
        assert_eq!(
            int_option(&stream, libc::IPPROTO_TCP, libc::TCP_KEEPIDLE),
            60
        );
        assert_eq!(
            int_option(&stream, libc::IPPROTO_TCP, libc::TCP_KEEPINTVL),
            30
        );
        assert_eq!(int_option(&stream, libc::IPPROTO_TCP, libc::TCP_KEEPCNT), 1);
        assert_eq!(
            int_option(&stream, libc::IPPROTO_TCP, libc::TCP_USER_TIMEOUT),
            30_000
        );
        assert_eq!(
            int_option(&stream, libc::IPPROTO_TCP, libc::TCP_QUICKACK),
            1
        );
    }
}
