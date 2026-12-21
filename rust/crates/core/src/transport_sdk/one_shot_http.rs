// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Shared one-shot HTTP/1 client for the two exporters that speak to their
//! tracking backend over a hand-rolled hyper connection:
//! `aiperf_results::export::mlflow` and `aiperf_results::export::wandb`.
//! `aiperf_results::export::otel` runs its own run-owned reusable OTLP/HTTP
//! connection instead and does not use this module.
//!
//! Two layers, not one. [`send_http`] does only the connect/handshake/
//! send/drain/status-free work over an already-running current-thread Tokio
//! runtime; [`send_one_shot`] additionally spawns the dedicated OS thread,
//! builds the throwaway runtime, and bounds the call with
//! [`OneShotHttpRequest::timeout`]. wandb makes exactly one call per upload
//! and uses `send_one_shot`. MLflow's `upload` wraps five chained REST calls
//! in one aggregate timeout on one dedicated thread, so it keeps that
//! scaffolding itself and calls `send_http` directly for each of the five,
//! preserving a single deadline for the whole conversation rather than five
//! independent ones.
//!
//! [`ConnectionDriverPolicy`] and [`BodyReadPolicy`] exist because the two
//! callers' post-handshake and body-read behavior differ and neither
//! difference may change: wandb spawns the connection-driver task and
//! `tracing::debug!`-logs a failure without aborting, and discards a body-read
//! error in favor of whatever bytes were already collected; MLflow keeps the
//! `JoinHandle` and `.abort()`s it right after the response body is collected,
//! and treats a body-read error as fatal. Each caller passes the policy that
//! matches its own behavior; `send_http` does not pick one for all callers.

use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::{Method, Request, StatusCode, Uri};
use hyper_util::rt::TokioIo;

/// One outbound HTTP/1 request. Owns all of its data (no lifetime
/// parameter) because [`send_one_shot`] moves it into a `'static` thread
/// closure.
pub struct OneShotHttpRequest {
    /// The HTTP method.
    pub method: Method,
    /// The absolute request URL (`http://` or `https://`).
    pub url: String,
    /// Extra request headers, beyond `Host`/`Content-Length` which
    /// `send_http` always sets.
    pub headers: Vec<(String, String)>,
    /// The request body.
    pub body: Vec<u8>,
    /// The deadline [`send_one_shot`] enforces around the whole call. Read
    /// only by layer 2 — `send_http` does not itself enforce a timeout.
    pub timeout: Duration,
    /// Whether an `https://` URL may proceed. `false` rejects `https://`
    /// with [`OneShotHttpError::HttpsNotAllowed`] before connecting.
    pub allow_https: bool,
    /// How to handle the connection-driver task once the response is in
    /// hand. See the module documentation for which caller selects each
    /// variant.
    pub connection_driver_policy: ConnectionDriverPolicy,
    /// How to handle a response-body read failure. See the module
    /// documentation for which caller selects each variant.
    pub on_body_read_error: BodyReadPolicy,
}

/// Connection-driver cleanup policy, selected per caller rather than unified:
/// no caller's observable behavior may change.
pub enum ConnectionDriverPolicy {
    /// Spawn the connection-driver task and let it end on its own; no log,
    /// no abort. No current caller selects this variant — wandb uses
    /// [`Self::DetachedWithDebugLog`] and MLflow [`Self::AbortAfterResponse`].
    Detached,
    /// Spawn; `tracing::debug!`-log any error the task returns; never abort.
    /// wandb's policy.
    DetachedWithDebugLog,
    /// Spawn, keep the `JoinHandle`, and `.abort()` it after the response
    /// body is collected; no log. MLflow's policy.
    AbortAfterResponse,
}

/// Body-read-error handling, selected per caller rather than unified.
pub enum BodyReadPolicy {
    /// Discard a body-read error and return whatever bytes were collected
    /// (empty if the collect itself failed before producing any). wandb's
    /// policy, matching its `let _ = ...collect().await;`.
    Ignore,
    /// Return [`OneShotHttpError::BodyRead`] on a body-read failure instead
    /// of collecting partial bytes. MLflow's policy, matching its
    /// `.collect().await.map_err(...)?`.
    Propagate,
}

/// A completed one-shot HTTP response. Status is never inspected by
/// `send_http`/`send_one_shot` — each caller keeps its own status-code
/// policy over this value.
pub struct OneShotHttpResponse {
    /// The response status code.
    pub status: StatusCode,
    /// The collected response body.
    pub body: Bytes,
}

/// Failures from [`send_http`] (connect/handshake/send/body-read) and the
/// three additional failures [`send_one_shot`] produces from its own
/// thread/runtime/timeout scaffolding.
///
/// Never a status-code judgment: a non-2xx response is a normal
/// `Ok(OneShotHttpResponse)`. `Display` text here is not user-facing; each
/// caller maps every variant back to that exporter's own message format.
#[derive(Debug)]
pub enum OneShotHttpError {
    /// `request.url` failed to parse as a URI.
    UrlParse(hyper::http::uri::InvalidUri),
    /// The parsed URL has no host component.
    NoHost,
    /// `request.url` is `https://` but `request.allow_https` is `false`.
    HttpsNotAllowed,
    /// The TLS server name (derived from the URL host) failed to parse.
    /// Carries the host string the three callers embed in their own message.
    TlsServerName {
        /// The host the server-name parse was attempted against.
        host: String,
        /// The underlying parse error.
        source: rustls::pki_types::InvalidDnsNameError,
    },
    /// TCP connect to the resolved authority failed. Carries the
    /// `host:port` authority the three callers embed in their own message.
    Connect {
        /// The `host:port` authority connect was attempted against.
        authority: String,
        /// The underlying I/O error.
        source: std::io::Error,
    },
    /// The TLS handshake failed.
    TlsHandshake(std::io::Error),
    /// Building the `hyper::Request` from `method`/`url`/`headers`/`body`
    /// failed.
    RequestBuild(hyper::http::Error),
    /// The HTTP/1 handshake failed.
    HttpHandshake(hyper::Error),
    /// Sending the request over the established connection failed.
    Send(hyper::Error),
    /// Reading the response body failed, under `BodyReadPolicy::Propagate`.
    BodyRead(hyper::Error),
    /// `send_one_shot` failed to build its throwaway current-thread runtime.
    RuntimeBuild(std::io::Error),
    /// `send_one_shot` could not start its dedicated OS thread.
    ThreadSpawn(std::io::Error),
    /// `send_one_shot`'s `request.timeout` elapsed before `send_http`
    /// completed.
    TimedOut,
    /// `send_one_shot`'s dedicated OS thread panicked.
    ThreadPanicked,
}

impl std::fmt::Display for OneShotHttpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UrlParse(error) => write!(f, "invalid URL: {error}"),
            Self::NoHost => write!(f, "URL has no host"),
            Self::HttpsNotAllowed => write!(f, "https is not allowed for this request"),
            Self::TlsServerName { host, source } => {
                write!(f, "invalid TLS server name {host}: {source}")
            }
            Self::Connect { authority, source } => write!(f, "connect {authority}: {source}"),
            Self::TlsHandshake(error) => write!(f, "TLS handshake failed: {error}"),
            Self::RequestBuild(error) => write!(f, "failed to build request: {error}"),
            Self::HttpHandshake(error) => write!(f, "HTTP handshake failed: {error}"),
            Self::Send(error) => write!(f, "send failed: {error}"),
            Self::BodyRead(error) => write!(f, "reading response body failed: {error}"),
            Self::RuntimeBuild(error) => write!(f, "failed to build runtime: {error}"),
            Self::ThreadSpawn(error) => write!(f, "failed to start request thread: {error}"),
            Self::TimedOut => write!(f, "timed out"),
            Self::ThreadPanicked => write!(f, "thread panicked"),
        }
    }
}

impl std::error::Error for OneShotHttpError {}

/// Perform the connect/handshake/send/drain work for one HTTP/1 request. No
/// thread spawn, no runtime construction, no timeout wrapping — callable
/// directly from any async context already running inside a current-thread
/// Tokio runtime. `request.timeout` is not enforced here; layer-2 callers
/// enforce it around this call.
pub async fn send_http(
    request: OneShotHttpRequest,
) -> Result<OneShotHttpResponse, OneShotHttpError> {
    let uri: Uri = request.url.parse().map_err(OneShotHttpError::UrlParse)?;
    let https = uri.scheme_str() == Some("https");
    if https && !request.allow_https {
        return Err(OneShotHttpError::HttpsNotAllowed);
    }
    // One conversion owns the two host spellings: the bracketed authority for
    // the `Host` header and the bare literal for `getaddrinfo`/TLS SNI
    // (`crate::uri_target`, the same rule the shared resolver applies at
    // `crate::resolver`'s lookup seam).
    let dial =
        crate::transport_sdk::uri_target::uri_dial_target(&uri, if https { 443 } else { 80 })
            .ok_or(OneShotHttpError::NoHost)?;
    let authority = dial.authority;
    let dial_host = dial.dial_host;
    let port = dial.port;
    let target = uri
        .path_and_query()
        .map(|pq| pq.as_str())
        .unwrap_or("/")
        .to_string();

    let mut builder = Request::builder()
        .method(request.method)
        .uri(target)
        .header(hyper::header::HOST, &authority);
    for (name, value) in &request.headers {
        builder = builder.header(name.as_str(), value.as_str());
    }
    let http_request = builder
        .body(Full::new(Bytes::from(request.body)))
        .map_err(OneShotHttpError::RequestBuild)?;

    let tcp = tokio::net::TcpStream::connect((dial_host.as_str(), port))
        .await
        .map_err(|source| OneShotHttpError::Connect {
            authority: authority.clone(),
            source,
        })?;

    if https {
        let connector = tokio_rustls::TlsConnector::from(tls_client_config());
        let server_name =
            rustls::pki_types::ServerName::try_from(dial_host.clone()).map_err(|source| {
                OneShotHttpError::TlsServerName {
                    host: dial_host.clone(),
                    source,
                }
            })?;
        let stream = connector
            .connect(server_name, tcp)
            .await
            .map_err(OneShotHttpError::TlsHandshake)?;
        drive(
            TokioIo::new(stream),
            http_request,
            &request.connection_driver_policy,
            request.on_body_read_error,
        )
        .await
    } else {
        drive(
            TokioIo::new(tcp),
            http_request,
            &request.connection_driver_policy,
            request.on_body_read_error,
        )
        .await
    }
}

async fn drive<I>(
    io: I,
    http_request: Request<Full<Bytes>>,
    connection_driver_policy: &ConnectionDriverPolicy,
    on_body_read_error: BodyReadPolicy,
) -> Result<OneShotHttpResponse, OneShotHttpError>
where
    I: hyper::rt::Read + hyper::rt::Write + Unpin + Send + 'static,
{
    let (mut sender, connection) = hyper::client::conn::http1::handshake(io)
        .await
        .map_err(OneShotHttpError::HttpHandshake)?;

    let driver = match connection_driver_policy {
        ConnectionDriverPolicy::Detached => {
            tokio::spawn(async move {
                let _ = connection.await;
            });
            None
        }
        ConnectionDriverPolicy::DetachedWithDebugLog => {
            tokio::spawn(async move {
                if let Err(error) = connection.await {
                    tracing::debug!(error = %error, "one-shot HTTP connection closed");
                }
            });
            None
        }
        ConnectionDriverPolicy::AbortAfterResponse => Some(tokio::spawn(async move {
            let _ = connection.await;
        })),
    };

    let response = sender
        .send_request(http_request)
        .await
        .map_err(OneShotHttpError::Send)?;
    let status = response.status();
    let body = match on_body_read_error {
        BodyReadPolicy::Ignore => {
            let collected = response.into_body().collect().await;
            collected.map(|c| c.to_bytes()).unwrap_or_default()
        }
        BodyReadPolicy::Propagate => response
            .into_body()
            .collect()
            .await
            .map_err(OneShotHttpError::BodyRead)?
            .to_bytes(),
    };

    if let Some(driver) = driver {
        driver.abort();
    }

    Ok(OneShotHttpResponse { status, body })
}

/// The one-shot client's TLS policy: the built-in WebPKI roots, no client
/// identity.
///
/// The policy depends on nothing, so it is built once per process instead of
/// per request. MLflow issues five REST calls per upload and wandb one, and
/// each call would otherwise re-extend the full WebPKI root store and rebuild the
/// rustls client configuration before dialing. Session resumption is made
/// impossible on the shared configuration: rustls keeps resumption state in an
/// interior-mutable cache, so sharing one configuration would let a later
/// request resume a session an earlier one stored. The memoisation exists for
/// the root-store rebuild, so
/// [`resumption_without_retention`](crate::transport_sdk::tls::resumption_without_retention)
/// keeps a shared policy's ClientHello identical to the fresh policy each call
/// used to build while preventing any resumption.
fn tls_client_config() -> Arc<rustls::ClientConfig> {
    static CONFIG: std::sync::OnceLock<Arc<rustls::ClientConfig>> = std::sync::OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let mut roots = rustls::RootCertStore::empty();
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            let mut config = rustls::ClientConfig::builder()
                .with_root_certificates(roots)
                .with_no_client_auth();
            config.resumption = crate::transport_sdk::tls::resumption_without_retention();
            Arc::new(config)
        })
        .clone()
}

/// Convenience wrapper for a single true one-shot request: spawns a
/// dedicated OS thread, builds a throwaway current-thread Tokio runtime, and
/// bounds the whole call by `request.timeout` via `tokio::time::timeout`.
/// Blocks the calling thread until done. For callers making exactly one
/// HTTP call per operation (wandb) — not for MLflow's multi-call
/// conversation, which keeps its own single aggregate deadline.
pub fn send_one_shot(request: OneShotHttpRequest) -> Result<OneShotHttpResponse, OneShotHttpError> {
    let timeout = request.timeout;
    std::thread::Builder::new()
        .name("aiperf-one-shot-http".to_owned())
        .spawn(move || {
            let runtime = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(OneShotHttpError::RuntimeBuild)?;
            runtime.block_on(async move {
                tokio::time::timeout(timeout, send_http(request))
                    .await
                    .map_err(|_| OneShotHttpError::TimedOut)?
            })
        })
        .map_err(OneShotHttpError::ThreadSpawn)?
        .join()
        .map_err(|_| OneShotHttpError::ThreadPanicked)?
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read as _, Write as _};

    /// An IPv6 literal endpoint must be dialable. `hyper::Uri::host()` keeps
    /// the literal's brackets (`[::1]`), which is the form the `Host` header
    /// needs but not the form `getaddrinfo` accepts: `TcpStream::connect`
    /// resolves the host string, and `getaddrinfo("[::1]")` fails with
    /// `EAI_NONAME`. The shared resolver strips the brackets before its
    /// lookup (`aiperf_core::transport_sdk::resolver`), so this
    /// dial must too.
    ///
    /// The conversion assertions run on **every** host and are the regression
    /// guard; the loopback dial below is the end-to-end proof and needs an
    /// IPv6 loopback, which some sandboxes and CI images disable. That part
    /// says so out loud when it cannot run instead of passing silently.
    #[tokio::test(flavor = "current_thread")]
    async fn send_http_dials_an_ipv6_loopback_literal() {
        let url = "http://[::1]:8080/v1/ingest";
        let uri: Uri = url.parse().expect("test URL parses");
        let dial = crate::transport_sdk::uri_target::uri_dial_target(&uri, 80)
            .expect("test URL has a host");
        assert_eq!(dial.dial_host, "::1", "the dial host must be bare");
        assert_eq!(
            dial.authority, "[::1]:8080",
            "the Host header must keep the brackets"
        );

        let Ok(listener) = std::net::TcpListener::bind("[::1]:0") else {
            eprintln!(
                "note: no IPv6 loopback on this host; the conversion assertions above ran, \
                 the end-to-end dial did not"
            );
            return;
        };
        let port = listener.local_addr().expect("ipv6 fixture address").port();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().expect("accept ipv6 fixture");
            let mut buffer = [0u8; 4096];
            let _ = stream.read(&mut buffer).expect("read the fixture request");
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok")
                .expect("write the fixture response");
            stream.flush().expect("flush the fixture response");
        });

        let response = send_http(OneShotHttpRequest {
            method: Method::POST,
            url: format!("http://[::1]:{port}/v1/ingest"),
            headers: Vec::new(),
            body: b"{}".to_vec(),
            timeout: Duration::from_secs(10),
            allow_https: false,
            connection_driver_policy: ConnectionDriverPolicy::DetachedWithDebugLog,
            on_body_read_error: BodyReadPolicy::Ignore,
        })
        .await
        .unwrap_or_else(|error| panic!("an IPv6 literal endpoint must be dialable: {error}"));

        server.join().expect("fixture server thread");
        assert_eq!(response.status, StatusCode::OK);
        assert_eq!(&response.body[..], b"ok");
    }
}
