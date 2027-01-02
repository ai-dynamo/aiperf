// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Strict WebSocket URL, TCP/proxy, rustls, and upgrade establishment.

use std::fmt::{self, Display, Formatter};
use std::rc::Rc;

use tokio_tungstenite::WebSocketStream;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::protocol::WebSocketConfig;
use tokio_tungstenite::tungstenite::{Error as TungsteniteError, handshake::client::Request};
use url::Url;

use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_sdk::dial::{
    DialError, DialTarget, DialedStream, StreamDialer, TcpDialer,
};

use crate::transport::websocket_wire::driver::{FallbackReason, classify_upgrade_failure};

/// Concrete socket returned by the native connector.
///
/// Carried over the shared [`DialedStream`], so the WebSocket transport gains
/// every carrier the dialer supports -- including Unix-domain sockets.
pub type WebSocket = WebSocketStream<DialedStream>;

/// Typed connection failure retaining whether a fallback is authorized.
#[derive(Debug)]
pub struct ConnectFailure {
    message: String,
    kind: ErrorKind,
    fallback_reason: Option<FallbackReason>,
}

impl ConnectFailure {
    /// Failure category, independent of the existing pre-send fallback policy.
    pub const fn kind(&self) -> ErrorKind {
        self.kind
    }

    fn with_kind(mut self, kind: ErrorKind) -> Self {
        self.kind = kind;
        self
    }

    /// The pre-send fallback this failure authorizes, if any.
    pub fn fallback_reason(&self) -> Option<FallbackReason> {
        self.fallback_reason
    }

    /// An unclassified pre-send failure with no fallback authorization.
    /// Public so an external connection provider can report preparation faults.
    pub fn closed(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            kind: ErrorKind::Other,
            fallback_reason: None,
        }
    }

    /// A dial-phase failure, authorizing the caller's connect fallback.
    /// Public for the same reason as [`ConnectFailure::closed`].
    pub fn network(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            kind: ErrorKind::Connect,
            fallback_reason: Some(FallbackReason::NetworkConnect),
        }
    }
}

impl Display for ConnectFailure {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.message)
    }
}

impl std::error::Error for ConnectFailure {}

/// Connect with Clock-driven retry and one absolute operation deadline.
///
/// `resolver` is supplied by the caller so a long-lived dialer can hold one
/// cache across connections; the HTTP path does the same on its pool.
pub async fn connect(
    url: &Url,
    headers: &aiperf_core::model::exchange::headers::HeaderList,
    client: &ClientConfig,
    websocket: WebSocketConfig,
    clock: Rc<dyn Clock>,
    deadline_ns: Option<i64>,
    resolver: &dyn aiperf_core::transport_sdk::resolver::DnsResolver,
) -> Result<WebSocket, ConnectFailure> {
    let request = request(url, headers)?;
    aiperf_core::transport_sdk::retry_connect(
        &clock,
        client.max_connect_retries,
        client.connect_retry_backoff_ns,
        |error: &ConnectFailure| error.fallback_reason() == Some(FallbackReason::NetworkConnect),
        deadline_ns.map(|deadline_ns| {
            (
                deadline_ns,
                Box::new(|| {
                    ConnectFailure::network(
                        "websocket retry backoff reached the operation deadline",
                    )
                    .with_kind(ErrorKind::Timeout)
                }) as Box<dyn Fn() -> ConnectFailure>,
            )
        }),
        async || {
            connect_attempt(
                url,
                request.clone(),
                client,
                websocket,
                clock.clone(),
                deadline_ns,
                resolver,
            )
            .await
        },
    )
    .await
}

/// Build the upgrade request for `url`, applying the authored headers.
///
/// Rejects a non-`ws`/`wss` scheme and any header reserved for the handshake
/// itself. Public so a caller supplying its own stream to
/// [`connect_over_stream`] gets the same request construction the dial path
/// uses rather than assembling one by hand.
pub fn request(
    url: &Url,
    headers: &aiperf_core::model::exchange::headers::HeaderList,
) -> Result<Request, ConnectFailure> {
    if !matches!(url.scheme(), "ws" | "wss") {
        return Err(ConnectFailure::closed(format!(
            "websocket URL requires ws:// or wss://, got {:?}",
            url.scheme()
        )));
    }
    let mut request = url
        .as_str()
        .into_client_request()
        .map_err(|error| ConnectFailure::closed(format!("building websocket request: {error}")))?;
    for (name, value) in headers {
        let name = http::header::HeaderName::try_from(name.as_str()).map_err(|error| {
            ConnectFailure::closed(format!("invalid websocket header name {name:?}: {error}"))
        })?;
        if is_reserved_handshake_header(&name) {
            return Err(ConnectFailure::closed(format!(
                "websocket header {name:?} is reserved for the upgrade handshake"
            )));
        }
        let value = http::header::HeaderValue::try_from(value.as_str()).map_err(|error| {
            ConnectFailure::closed(format!(
                "invalid websocket header value for {name}: {error}"
            ))
        })?;
        request.headers_mut().insert(name, value);
    }
    Ok(request)
}

/// Establish one native connection with the supplied resolver and deadline.
#[cfg(feature = "test-util")]
#[doc(hidden)]
pub async fn probe_connect_attempt(
    url: &Url,
    request: Request,
    client: &ClientConfig,
    websocket: WebSocketConfig,
    clock: Rc<dyn Clock>,
    operation_deadline_ns: Option<i64>,
    resolver: &dyn aiperf_core::transport_sdk::resolver::DnsResolver,
) -> Result<WebSocket, ConnectFailure> {
    connect_attempt(
        url,
        request,
        client,
        websocket,
        clock,
        operation_deadline_ns,
        resolver,
    )
    .await
}

async fn connect_attempt(
    url: &Url,
    request: Request,
    client: &ClientConfig,
    websocket: WebSocketConfig,
    clock: Rc<dyn Clock>,
    operation_deadline_ns: Option<i64>,
    resolver: &dyn aiperf_core::transport_sdk::resolver::DnsResolver,
) -> Result<WebSocket, ConnectFailure> {
    let now_ns = clock.now_ns();
    let connect_deadline_ns = match (operation_deadline_ns, client.connect_timeout_ns) {
        (Some(operation), Some(timeout)) => Some(operation.min(now_ns.saturating_add(timeout))),
        (Some(operation), None) => Some(operation),
        (None, Some(timeout)) => Some(now_ns.saturating_add(timeout)),
        (None, None) => None,
    };
    let future = connect_attempt_inner(url, request, client, websocket, clock.clone(), resolver);
    match connect_deadline_ns {
        Some(deadline_ns) if now_ns >= deadline_ns => Err(ConnectFailure::network(
            "websocket connection reached its Clock deadline",
        )
        .with_kind(ErrorKind::Timeout)),
        Some(deadline_ns) => tokio::select! {
            result = future => result,
            () = clock.sleep(deadline_ns.saturating_sub(now_ns)) => {
                Err(ConnectFailure::network("websocket connection reached its Clock deadline").with_kind(ErrorKind::Timeout))
            }
        },
        None => future.await,
    }
}

async fn connect_attempt_inner(
    url: &Url,
    request: Request,
    client: &ClientConfig,
    websocket: WebSocketConfig,
    clock: Rc<dyn Clock>,
    resolver: &dyn aiperf_core::transport_sdk::resolver::DnsResolver,
) -> Result<WebSocket, ConnectFailure> {
    let host = url
        .host_str()
        .ok_or_else(|| ConnectFailure::closed("websocket URL has no host"))?;
    let port = url.port_or_known_default().ok_or_else(|| {
        ConnectFailure::closed("websocket URL has no explicit or scheme-default port")
    })?;
    // Resolution is a separate, clock-timed phase: the dial seam is
    // deliberately clock-free, so the caller resolves and passes the result.
    // This is also how the WebSocket transport reaches the caching,
    // trace-aware resolver.
    //
    // A proxy `CONNECT` tunnel dials the proxy, never the origin: the proxy
    // resolves the origin name. Resolving the origin here would be wasted work,
    // and its failure would abort a connection the proxy can serve — a name only
    // the proxy can resolve, or an origin reachable only as a family the local
    // resolver filters out. The address-family policy therefore applies to the
    // peer actually dialed, so the proxy is what gets resolved.
    let (addrs, proxy_addrs) = if client.uds_path.is_some() {
        (Vec::new(), Vec::new())
    } else if let Some(proxy) = client.proxy.as_ref() {
        let dns_cache_ttl_ns = client
            .use_dns_cache
            .then_some(client.dns_cache_ttl_ns)
            .flatten();
        let mut trace = aiperf_core::model::exchange::measure::TraceData::default();
        let proxy_addrs = resolver
            .resolve(
                &proxy.host,
                proxy.port,
                dns_cache_ttl_ns,
                &clock,
                &mut trace,
            )
            .await
            .map_err(websocket_resolve_failure)?;
        (Vec::new(), proxy_addrs)
    } else {
        let dns_cache_ttl_ns = client
            .use_dns_cache
            .then_some(client.dns_cache_ttl_ns)
            .flatten();
        let mut trace = aiperf_core::model::exchange::measure::TraceData::default();
        // A resolver failure must not become an empty address list: an empty
        // list makes the dialer fall back to unrestricted OS resolution, which
        // would silently discard the address-family policy (and an invalid
        // `AIPERF_HTTP_IP_VERSION`) instead of failing the connection.
        let addrs = resolver
            .resolve(host, port, dns_cache_ttl_ns, &clock, &mut trace)
            .await
            .map_err(websocket_resolve_failure)?;
        (addrs, Vec::new())
    };
    let target = DialTarget {
        host: host.to_owned(),
        port,
        addrs,
        uds_path: client.uds_path.clone(),
        proxy: client.proxy.clone(),
        proxy_addrs,
        tls: (url.scheme() == "wss").then(|| {
            aiperf_core::transport_http_wire::client::connection::websocket_rustls_config(client)
        }),
    };
    let stream = TcpDialer
        .dial(&target)
        .await
        .map_err(websocket_dial_failure)?;
    connect_over_stream(stream, request, websocket).await
}

/// Map a resolver failure onto the connector's failure vocabulary.
///
/// A lookup failure is the same transport-level connect failure the dialer
/// reports, so it keeps the resolver's own category and authorizes the same
/// retry/fallback policy. It is never downgraded to an empty address list.
fn websocket_resolve_failure(
    error: aiperf_core::model::exchange::measure::ErrorDetails,
) -> ConnectFailure {
    ConnectFailure::network(format!("websocket resolve failed: {}", error.message))
        .with_kind(error.kind)
}

/// Map a dial failure onto the connector's fallback authorization.
///
/// Only a transport-level connect failure authorizes the caller's fallback; a
/// refusal, a TLS failure, and an unusable target do not.
fn websocket_dial_failure(error: DialError) -> ConnectFailure {
    match error {
        DialError::Connect { message, .. } => {
            ConnectFailure::network(format!("websocket dial failed: {message}"))
        }
        error @ DialError::Tcp { .. } => {
            ConnectFailure::network(format!("websocket dial failed: {error}"))
        }
        DialError::Refused(details) => ConnectFailure::closed(format!(
            "websocket proxy tunnel failed: {}",
            details.message
        ))
        .with_kind(details.kind),
        DialError::Tls { message, .. } => {
            ConnectFailure::closed(format!("websocket dial failed: {message}"))
                .with_kind(ErrorKind::Connect)
        }
        DialError::InvalidTarget(message) => {
            ConnectFailure::closed(format!("websocket dial failed: {message}"))
        }
    }
}

/// Drive the WebSocket upgrade over an already-established stream.
///
/// The injection point for a connection this module did not dial: a
/// `tokio::io::duplex` pair under a deterministic test, or any non-TCP
/// carrier. `connect_attempt_inner` reaches the same code through its own
/// dial path, so both share one upgrade implementation and one failure
/// classification.
///
/// The caller supplies a [`Request`] built by [`request`], which is where the
/// URL scheme check and the reserved-header rejection live.
pub async fn connect_over_stream<S>(
    stream: S,
    request: Request,
    websocket: WebSocketConfig,
) -> Result<WebSocketStream<S>, ConnectFailure>
where
    S: tokio::io::AsyncRead + tokio::io::AsyncWrite + Unpin,
{
    tokio_tungstenite::client_async_with_config(request, stream, Some(websocket))
        .await
        .map(|(socket, _)| socket)
        .map_err(|error| ConnectFailure {
            kind: match &error {
                TungsteniteError::Http(_) => ErrorKind::Http,
                TungsteniteError::Io(_) | TungsteniteError::Tls(_) => ErrorKind::Connect,
                _ => ErrorKind::Protocol,
            },
            fallback_reason: classify_upgrade_failure(&error),
            message: upgrade_message(&error),
        })
}

fn is_reserved_handshake_header(name: &http::header::HeaderName) -> bool {
    matches!(name.as_str(), "host" | "connection" | "upgrade")
        || name.as_str().starts_with("sec-websocket-")
}

fn upgrade_message(error: &TungsteniteError) -> String {
    match error {
        TungsteniteError::Http(response) => {
            format!("websocket upgrade returned HTTP {}", response.status())
        }
        _ => format!("websocket upgrade failed: {error}"),
    }
}

#[cfg(test)]
mod tests {

    use url::Url;

    use super::{DialError, request, websocket_dial_failure};
    use aiperf_core::model::exchange::measure::ErrorDetails;
    use aiperf_core::model::exchange::measure::ErrorKind;
    use aiperf_core::model::exchange::measure::FailureClass;

    #[test]
    fn connect_failure_category_is_independent_of_fallback_authority() {
        let network = super::ConnectFailure::network("dial failed");
        assert_eq!(network.kind(), ErrorKind::Connect);
        assert_eq!(
            network.fallback_reason(),
            Some(crate::transport::websocket_wire::driver::FallbackReason::NetworkConnect)
        );
        let deadline = super::ConnectFailure::network("deadline").with_kind(ErrorKind::Timeout);
        assert_eq!(deadline.kind(), ErrorKind::Timeout);
        assert_eq!(deadline.fallback_reason(), network.fallback_reason());
        let preparation = super::ConnectFailure::closed("invalid request");
        assert_eq!(preparation.kind(), ErrorKind::Other);
        assert_eq!(preparation.fallback_reason(), None);
    }

    #[test]
    fn upgrade_request_preserves_authored_headers() {
        let mut headers = aiperf_core::model::exchange::headers::HeaderList::new();
        headers.insert("authorization".to_owned(), "Bearer test".to_owned());
        let url =
            Url::parse("wss://example.test/v1/realtime?model=test").expect("test URL is valid");

        let request = request(&url, &headers).expect("request is valid");

        assert_eq!(
            request.uri().path_and_query().map(|value| value.as_str()),
            Some("/v1/realtime?model=test")
        );
        assert_eq!(request.headers()["authorization"], "Bearer test");
    }

    #[test]
    fn upgrade_request_rejects_non_websocket_urls_and_invalid_headers() {
        let headers = aiperf_core::model::exchange::headers::HeaderList::new();
        let https = Url::parse("https://example.test/v1/realtime").expect("test URL is valid");
        assert!(request(&https, &headers).is_err());

        let mut invalid_headers = aiperf_core::model::exchange::headers::HeaderList::new();
        invalid_headers.insert("bad header".to_owned(), "value".to_owned());
        let websocket = Url::parse("wss://example.test/v1/realtime").expect("test URL is valid");
        assert!(request(&websocket, &invalid_headers).is_err());
    }

    #[test]
    fn upgrade_request_rejects_reserved_handshake_headers() {
        let url = Url::parse("wss://example.test/v1/responses").expect("test URL is valid");
        for name in ["Host", "connection", "Upgrade", "Sec-WebSocket-Key"] {
            let headers = aiperf_core::model::exchange::headers::HeaderList::from([(
                name.to_owned(),
                "authored".to_owned(),
            )]);
            let error = request(&url, &headers).expect_err("reserved header must be rejected");
            assert!(error.to_string().contains("reserved"));
        }
    }

    /// Proxy protocol and status failures must not authorize the connector's
    /// fallback; only a transport-level connect failure may. The dialer draws
    /// that line (`DialError::Refused` versus `DialError::Connect`); this
    /// asserts the connector maps it the same way.
    #[test]
    fn proxy_protocol_and_status_fail_closed_while_network_io_can_fallback() {
        let auth = websocket_dial_failure(DialError::Refused(ErrorDetails {
            kind: ErrorKind::Http,
            code: Some(407),
            message: "proxy authentication required".to_owned(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        }));
        assert_eq!(auth.fallback_reason(), None);

        let malformed = websocket_dial_failure(DialError::Refused(ErrorDetails {
            kind: ErrorKind::Protocol,
            code: None,
            message: "malformed CONNECT response".to_owned(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        }));
        assert_eq!(malformed.fallback_reason(), None);

        let tls = websocket_dial_failure(DialError::Tls {
            class: FailureClass::Tls,
            message: "handshake failed".to_owned(),
        });
        assert_eq!(tls.fallback_reason(), None);

        let network = websocket_dial_failure(DialError::Connect {
            class: FailureClass::Connector,
            message: "connection refused".to_owned(),
        });
        assert_eq!(
            network.fallback_reason(),
            Some(crate::transport::websocket_wire::driver::FallbackReason::NetworkConnect)
        );
    }
}
