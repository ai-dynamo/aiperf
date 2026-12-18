// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Progress client for fetching job status from controller pods.
//!
//! The port of the Python AIPerf operator's progress client: an async HTTP client
//! that queries the controller pod's health/progress API to retrieve
//! real-time job execution status and download benchmark result files, with
//! retry logic and exponential backoff for transient failures.
//!
//! # Contract
//!
//! Python parity is limited to the endpoint spellings, retry policy, error
//! envelopes, and storage layout listed below. Byte-exact claims apply only to
//! the stated spellings and envelopes, not to all wire or decode behavior:
//!
//! - endpoints `/api/progress`, `/healthz`, `/api/metrics`,
//!   `/api/shutdown`, `/api/results/list`, `/api/results/files/<path>`;
//! - the fixed retryable status set ([`is_retryable_status`]), retried with
//!   `PROGRESS.MAX_RETRIES` / `INITIAL_BACKOFF_SEC` / `BACKOFF_MULTIPLIER`
//!   and a 30 s delay cap;
//! - `get_progress` converts connection failures into a `connection_error`
//!   payload instead of raising, with matching message envelopes; a 200
//!   whose body is empty, whitespace-only, or a literal `null` (aiohttp's
//!   `response.json()` returning `None`) takes the same `connection_error`
//!   branch as an exhausted retryable status;
//! - `check_health`/`send_shutdown` deliberately do NOT retry;
//! - downloads advertise `Accept-Encoding: zstd, gzip, identity` and decode
//!   the wire encoding client-side (hyper never auto-decompresses, matching
//!   `auto_decompress=False`);
//! - `.json` exports stay raw on disk; other downloads are stored as `.zst`
//!   when `AIPERF_RESULTS_COMPRESS_ON_DISK` is on (read once from the
//!   resolved `OperatorConfig`, matching Python's import-time settings
//!   singleton).
//!
//! Download decoding intentionally differs from the oracle: native lowercases
//! `Content-Encoding` before exact matching (so `GZIP` decodes), processes all
//! concatenated gzip members, and refuses truncated streams or trailing bytes
//! (including zero padding) as [`DownloadError::Gzip`] without publishing them.
//! The oracle compares the raw coding value and uses a first-member-only gzip
//! decoder without an equivalent end-of-stream refusal, so it can publish
//! first-member or partial decoded bytes instead.
//!
//! Connection-error detail text also differs: the `{e}` segment inside
//! `connection_error` strings is the aiohttp exception's text in Python; here
//! it is the hyper error's `Display`. The constant envelope (`"<Type>
//! connecting to <host>:<port> - <detail>. Check if controller pod is running
//! and DNS is resolvable."`) and the exception *type names* are reproduced
//! exactly — including the URL-family split: an unparsable initial URL is
//! `InvalidUrlClientError`, an unparsable redirect `Location` is
//! `InvalidUrlRedirectClientError` (aiohttp's `_build_url` guard
//! and redirect loop).
//!
//! aiohttp's redirect loop (`allow_redirects=True`, `max_redirects=10`) is
//! reproduced by `send_following_redirects`: 301/302/303/307/308 with a
//! `Location` are followed, 301/302 after a POST and 303 after a non-HEAD
//! downgrade to GET, a 3xx without a location ends the loop with that
//! response, and the tenth hop is `TooManyRedirects`.
//!
//! Unlike the Python class, construction is enough — there is no
//! async-context-manager requirement, so the Python `RuntimeError` for
//! calling a method outside `async with` has no Rust analogue.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::operator::config::OperatorConfig;
use crate::operator::engine::client::MAX_RESPONSE_BYTES;
use crate::operator::objects::environment::ManifestEnvironment;
use aiperf_core::clock;
use aiperf_core::clock::Clock;
use aiperf_core::cpython_compat::repr::value_is_truthy;
use bytes::Bytes;
use futures::StreamExt as _;
use http_body_util::{BodyExt as _, Full};
use hyper::header::{ACCEPT, ACCEPT_ENCODING, CONTENT_ENCODING, CONTENT_TYPE};
use hyper::{Method, Request};
use indexmap::IndexMap;
use percent_encoding::{NON_ALPHANUMERIC, percent_decode_str, utf8_percent_encode};
use serde_json::Value;
use tokio::sync::SemaphorePermit;
use tracing::{debug, info, warn};

use crate::operator::http::connector::{ConnectorPolicy, OperatorHttpClient, build_client};
use crate::operator::http::progress_download::{
    DownloadWriteError, make_decompressor, save_decompressed, save_transcoded_zstd,
    save_zstd_passthrough,
};
use crate::operator::http::progress_models::{
    CombinedPhaseStats, ControllerAggregateWorkerStatus, JobProgress, SystemState,
    is_retryable_status, seconds_to_ns,
};
use crate::operator::http::retry::{Backoff, entropy_jitter, retry_with_backoff};

/// The progress endpoint path (`ProgressClient.PROGRESS_ENDPOINT`).
const PROGRESS_ENDPOINT: &str = "/api/progress";

/// The retry loop's delay cap: `retry_with_backoff`'s `max_delay` default
/// (30.0 s), which the progress client does not override.
const RETRY_MAX_DELAY_SECONDS: f64 = 30.0;

/// aiohttp's `ClientRequest.DEFAULT_HEADERS`: every request through the
/// session carries these unless the caller skips them. The locked operator
/// image has neither brotli nor backports.zstd importable, so the default
/// `Accept-Encoding` is exactly `gzip, deflate`.
const DEFAULT_REQUEST_HEADERS: [(hyper::header::HeaderName, &str); 2] =
    [(ACCEPT, "*/*"), (ACCEPT_ENCODING, "gzip, deflate")];

// `AIPERF_K8S_CONTROLLER_HTTP_URL_OVERRIDE` is the chaos-only hook
// (`K8sEnvironment.CONTROLLER_HTTP_URL_OVERRIDE`); its wire name is owned by
// `aiperf_core::kubernetes_contracts::vocabulary`.
/// `AIPERF_K8S_CONTROLLER_HTTP_URL_OVERRIDE`.
///
/// @env type: string (http(s) base URL)
/// @env default: null
/// @env description: Chaos-test hook, read by the operator's progress client at construction: when set, controller API-port requests (progress, metrics, shutdown) ignore each job's pod DNS and go to this one base URL (scheme, host and port; trailing slashes are trimmed), for example a toxiproxy front. The results-sidecar port keeps direct pod DNS so salvage can bypass API-port faults. Production must leave it unset: it collapses multi-job isolation because every job funnels through one URL. An empty value is unset; a value that is not an `http://` or `https://` URL with a host logs a warning and is ignored; a non-Unicode value is ignored.
pub const CONTROLLER_HTTP_URL_OVERRIDE_ENV: &str =
    aiperf_core::kubernetes_contracts::vocabulary::CONTROLLER_HTTP_URL_OVERRIDE_ENV;

/// Resolve the controller URL override from its raw environment value.
///
/// `Ok(None)` for an unset or empty value. The value must be an absolute
/// `http://` or `https://` URL with a host; anything else is an error naming
/// the problem, so the caller can warn instead of letting every controller
/// request fail later with an opaque invalid-URL error.
fn parse_controller_http_url_override(raw: Option<&str>) -> Result<Option<String>, String> {
    let Some(raw) = raw.filter(|value| !value.is_empty()) else {
        return Ok(None);
    };
    let trimmed = raw.trim_end_matches('/');
    let uri: hyper::Uri = trimmed
        .parse()
        .map_err(|_| format!("{CONTROLLER_HTTP_URL_OVERRIDE_ENV} is not a valid URL"))?;
    if !matches!(uri.scheme_str(), Some("http" | "https")) || uri.host().is_none() {
        return Err(format!(
            "{CONTROLLER_HTTP_URL_OVERRIDE_ENV} must be an http:// or https:// URL with a host"
        ));
    }
    Ok(Some(trimmed.to_owned()))
}

/// The override latched from the process environment. An invalid value is
/// reported by name and ignored, so a typo never silently redirects (or
/// blackholes) every controller call.
fn controller_http_url_override_from_env() -> Option<String> {
    let raw = aiperf_core::env::read_raw(CONTROLLER_HTTP_URL_OVERRIDE_ENV)
        .ok()
        .flatten();
    match parse_controller_http_url_override(raw.as_deref()) {
        Ok(value) => value,
        Err(message) => {
            warn!("{message}; the override is ignored");
            None
        }
    }
}

/// A failure from the progress client's JSON request surface.
///
/// The variants preserve the Python exception taxonomy, because the public
/// methods' behavior turns on it: the retry loop retries the
/// `aiohttp.ClientError`/`TimeoutError` classes only, and each caller decides
/// per class whether to convert to `connection_error`/`None`/`false` or let
/// the error propagate.
#[derive(Debug, thiserror::Error)]
pub enum ProgressRequestError {
    /// The request exceeded its total timeout (`asyncio.TimeoutError`).
    /// Retried, then propagates — the Python callers never catch it.
    #[error("request timed out")]
    Timeout,
    /// A transport-level failure (`aiohttp.ClientError` family: connect,
    /// DNS, read, disconnect).
    #[error("{0}")]
    Transport(String, &'static str),
    /// The URL could not be parsed: `aiohttp.InvalidUrlClientError` for the
    /// initial URL, `aiohttp.InvalidUrlRedirectClientError` for an
    /// unparsable redirect `Location`.
    #[error("invalid URL {0}")]
    InvalidUrl(String, &'static str),
    /// The response carried a refused status (`aiohttp.ClientResponseError`,
    /// from the retryable-status raise or `raise_for_status`), or a non-JSON
    /// mimetype (`aiohttp.ContentTypeError`). The Display matches aiohttp's
    /// `ClientResponseError.__str__`: `{status}, message={message!r},
    /// url={url!r}`.
    #[error("{status}, message='{message}', url='{url}'")]
    ResponseError {
        /// The HTTP status.
        status: u16,
        /// The error message (`Retryable status <n>` or the reason phrase).
        message: String,
        /// The `type(e).__name__` spelling used in `connection_error`.
        type_name: &'static str,
        /// The request URL (aiohttp's `request_info.real_url`).
        url: String,
    },
    /// The body was not valid JSON (`json.JSONDecodeError`). Never retried;
    /// propagates out of `get_progress` uncaught in Python.
    #[error("response body is not valid JSON: {0}")]
    BodyDecode(String),
    /// The payload's shape violated the model (`pydantic.ValidationError` /
    /// `AttributeError` from a non-object payload). Propagates uncaught.
    #[error("progress payload rejected: {0}")]
    Parse(String),
    /// The results listing could not be obtained: a transient status
    /// persisted through every retry, or the transport failed outright. The
    /// file set is UNKNOWN, not empty — a caller must never read this as
    /// "nothing to download". Only [`ProgressClient::get_results_list`]
    /// produces it, after the retry budget is spent; it is never fed back
    /// into the retry loop.
    #[error("results listing unavailable: {0}")]
    ListingUnavailable(String),
}

impl ProgressRequestError {
    /// The `type(e).__name__` spelling Python would put in a
    /// `connection_error` message for this failure.
    #[must_use]
    pub const fn type_name(&self) -> &'static str {
        match self {
            Self::Timeout => "TimeoutError",
            Self::Transport(_, type_name) => type_name,
            Self::InvalidUrl(_, type_name) => type_name,
            Self::ResponseError { type_name, .. } => type_name,
            Self::BodyDecode(_) => "JSONDecodeError",
            Self::Parse(_) => "ValidationError",
            Self::ListingUnavailable(_) => "ClientError",
        }
    }
}

/// Whether the retry loop retries this error class.
///
/// Python retries `TimeoutError`, `ApiException`, `aiohttp.ClientError`,
/// `ConnectionError`, and `OSError` — every variant here except the parse
/// failures (`BodyDecode` is `json.JSONDecodeError`, a `ValueError`;
/// `Parse` is `ValidationError`), which escape the retry loop immediately.
fn is_retryable(error: &ProgressRequestError) -> bool {
    !matches!(
        error,
        ProgressRequestError::BodyDecode(_)
            | ProgressRequestError::Parse(_)
            | ProgressRequestError::ListingUnavailable(_)
    )
}

/// The outcome of a retried JSON GET: the decoded payload, or the retryable
/// status that persisted through every attempt.
enum RetriedResponse {
    /// The request succeeded and the body decoded.
    Value(Value),
    /// A retryable status survived the whole retry budget.
    Exhausted { status: u16 },
}

/// Map a transport error to the `type(e).__name__` of the closest aiohttp
/// exception class.
fn transport_type_name(detail: &(dyn std::error::Error + 'static)) -> &'static str {
    let mut current: Option<&(dyn std::error::Error + 'static)> = Some(detail);
    while let Some(error) = current {
        if let Some(legacy) = error.downcast_ref::<hyper_util::client::legacy::Error>()
            && legacy.is_connect()
        {
            return "ClientConnectorError";
        }
        if let Some(hyper_error) = error.downcast_ref::<hyper::Error>() {
            if hyper_error.is_incomplete_message() {
                return "ClientPayloadError";
            }
            if hyper_error.is_closed() {
                return "ServerDisconnectedError";
            }
        }
        current = error.source();
    }
    "ClientError"
}

/// A failure from the download surface that `download_result_file` does NOT
/// convert into `false`.
///
/// `asyncio.TimeoutError` and `zlib.error` are absent from the Python
/// `except (aiohttp.ClientError, OSError, zstd.ZstdError)` tuple, so they
/// propagate out of `download_result_file`; `download_all_results` gathers
/// them per-file instead.
#[derive(Debug, thiserror::Error)]
pub enum DownloadError {
    /// The download exceeded `RESULTS.DOWNLOAD_TIMEOUT_SECONDS`.
    #[error("download timed out")]
    Timeout,
    /// A corrupt/truncated gzip stream or refused trailing bytes, including
    /// zero padding. Propagates through the gzip error class, not a successful
    /// partial download.
    #[error("gzip stream failed: {0}")]
    Gzip(String),
    /// The results listing payload failed to decode (`json.JSONDecodeError`
    /// propagates through `get_results_list`).
    #[error("results listing failed to decode: {0}")]
    ListingDecode(String),
    /// The results listing could not be obtained, so the file set is unknown.
    /// Distinct from an empty listing: a caller must not report a successful
    /// zero-file harvest for this.
    #[error("results listing unavailable: {0}")]
    ListingUnavailable(String),
    /// The destination directory could not be created (`OSError`).
    #[error("I/O: {0}")]
    Io(#[from] std::io::Error),
}

/// The internal download failure classes: everything except
/// [`DownloadError`]'s variants is caught and reported as `false`, matching
/// the Python `except (aiohttp.ClientError, OSError, zstd.ZstdError)`.
#[derive(Debug)]
enum DownloadFailure {
    Timeout,
    Transport(String),
    Status(u16),
    Io(std::io::Error),
    Zstd(String),
    Gzip(String),
}

impl From<DownloadWriteError> for DownloadFailure {
    fn from(error: DownloadWriteError) -> Self {
        match error {
            DownloadWriteError::Zstd(error) => Self::Zstd(error.to_string()),
            DownloadWriteError::Gzip(error) => Self::Gzip(error.to_string()),
            DownloadWriteError::Io(error) => Self::Io(error),
            DownloadWriteError::Transport(detail) => Self::Transport(detail),
        }
    }
}

/// Python's `urllib.parse.quote(safe='/')`: UTF-8 percent-encode everything
/// except alphanumerics and `_.-~/`.
const QUOTE_SET: &percent_encoding::AsciiSet = &NON_ALPHANUMERIC
    .remove(b'_')
    .remove(b'-')
    .remove(b'.')
    .remove(b'~')
    .remove(b'/');

/// Async HTTP client for fetching job progress from controller pods.
///
/// `controller_host` format: in-cluster this is the fully qualified
/// headless-service DNS name of the form
/// `<jobset>-controller-0-0.<jobset>.<namespace>.svc.cluster.local`. When
/// port-forwarding from outside the cluster, `localhost` or any reachable
/// IP/hostname is also accepted.
///
/// When `AIPERF_K8S_CONTROLLER_HTTP_URL_OVERRIDE` is set (chaos tests only),
/// controller API-port requests ignore `controller_host` and go to the
/// override URL instead; sidecar-port clients still use direct pod DNS so
/// salvage can bypass API-port faults. See `ProgressClient::base_url`.
pub struct ProgressClient {
    client: OperatorHttpClient,
    clock: Rc<dyn Clock>,
    port: i64,
    api_service_port: i64,
    max_retries: u32,
    initial_backoff: f64,
    backoff_multiplier: f64,
    request_timeout: f64,
    download_timeout: f64,
    download_max_concurrency: u32,
    controller_http_url_override: Option<String>,
    /// `RESULTS.COMPRESS_ON_DISK`, latched from the resolved config at
    /// construction: Python reads the attribute off an import-time settings
    /// singleton, so a per-call environment re-read would diverge from it
    /// (a reduced grammar would parse `n` as `true`).
    compress_on_disk: bool,
    compress_on_disk_override: Option<bool>,
    jitter: RefCell<Box<dyn FnMut() -> f64>>,
    /// aiohttp's connector `limit`: a cap on concurrent in-flight requests
    /// (HTTP/1.1 has no pipelining, so one in-flight request == one
    /// connection until body EOF or response release), shared by the main
    /// and download sessions exactly as the shared connector's pool was.
    slots: std::sync::Arc<tokio::sync::Semaphore>,
}

impl ProgressClient {
    /// Build a client with the resolved operator configuration.
    ///
    /// `port`/`max_retries`/`initial_backoff` default to
    /// `K8sEnvironment.PORTS.API_SERVICE` / `PROGRESS.MAX_RETRIES` /
    /// `PROGRESS.INITIAL_BACKOFF_SEC` exactly as the Python constructor
    /// defaults; the URL override is latched from the environment here,
    /// matching the import-time `K8sEnvironment` singleton.
    #[must_use]
    pub fn new(
        clock: Rc<dyn Clock>,
        config: &OperatorConfig,
        manifest: &ManifestEnvironment,
    ) -> Self {
        let policy = ConnectorPolicy::from_env();
        let slots = std::sync::Arc::new(tokio::sync::Semaphore::new(
            usize::try_from(policy.connection_limit).unwrap_or(usize::MAX),
        ));
        Self {
            client: build_client(&policy),
            clock,
            slots,
            port: manifest.ports.api_service,
            api_service_port: manifest.ports.api_service,
            // OperatorConfig validates 0..=20 at construction; a manually
            // built config outside that domain degenerates to "no retries".
            max_retries: u32::try_from(config.progress.max_retries).unwrap_or(0),
            initial_backoff: config.progress.initial_backoff_sec,
            backoff_multiplier: config.progress.backoff_multiplier,
            request_timeout: config.progress.request_timeout_seconds,
            download_timeout: config.results.download_timeout_seconds,
            download_max_concurrency: u32::try_from(config.results.download_max_concurrency)
                .unwrap_or(1),
            controller_http_url_override: controller_http_url_override_from_env(),
            compress_on_disk: config.results.compress_on_disk,
            compress_on_disk_override: None,
            jitter: RefCell::new(Box::new(entropy_jitter())),
        }
    }

    /// Override the port (`None` or `0` keeps the API-service default,
    /// matching Python's `port or K8sEnvironment.PORTS.API_SERVICE`).
    #[must_use]
    pub fn with_port(mut self, port: Option<i64>) -> Self {
        if let Some(port) = port.filter(|port| *port != 0) {
            self.port = port;
        }
        self
    }

    /// Override the retry count (`None` keeps `PROGRESS.MAX_RETRIES`).
    #[must_use]
    pub const fn with_max_retries(mut self, max_retries: Option<u32>) -> Self {
        if let Some(max_retries) = max_retries {
            self.max_retries = max_retries;
        }
        self
    }

    /// Override the initial backoff (`None` keeps
    /// `PROGRESS.INITIAL_BACKOFF_SEC`).
    #[must_use]
    pub const fn with_initial_backoff(mut self, initial_backoff: Option<f64>) -> Self {
        if let Some(initial_backoff) = initial_backoff {
            self.initial_backoff = initial_backoff;
        }
        self
    }

    /// Override the chaos URL hook for tests (otherwise read from
    /// `AIPERF_K8S_CONTROLLER_HTTP_URL_OVERRIDE` at construction).
    #[must_use]
    pub fn with_controller_http_url_override(mut self, url_override: Option<&str>) -> Self {
        self.controller_http_url_override = url_override
            .filter(|value| !value.is_empty())
            .map(|value| value.trim_end_matches('/').to_owned());
        self
    }

    /// Override the configured `AIPERF_RESULTS_COMPRESS_ON_DISK` value (tests
    /// only; production leaves this unset so the config value stands).
    #[must_use]
    pub const fn with_compress_on_disk(mut self, compress: bool) -> Self {
        self.compress_on_disk_override = Some(compress);
        self
    }

    /// Pin the retry jitter source (tests only; production uses entropy,
    /// matching Python's unseeded `random.uniform`).
    #[must_use]
    pub fn with_jitter(mut self, jitter: Box<dyn FnMut() -> f64>) -> Self {
        self.jitter = RefCell::new(jitter);
        self
    }

    /// The effective on-disk compression flag: the test override when set,
    /// otherwise the value latched from the resolved config at construction.
    fn should_compress_on_disk(&self) -> bool {
        self.compress_on_disk_override
            .unwrap_or(self.compress_on_disk)
    }

    /// The base URL (scheme+host+port) for controller HTTP calls.
    ///
    /// Honors `CONTROLLER_HTTP_URL_OVERRIDE` for the controller API port when
    /// set, rewriting progress/metrics/shutdown calls to a single URL
    /// regardless of which CR's `controller_host` was passed in — the single
    /// toxiproxy hook point for chaos tests. The override deliberately
    /// does not apply to non-API ports: the results sidecar is the recovery
    /// channel when the controller API is blackholed, so a sidecar client
    /// keeps using direct pod DNS.
    #[must_use]
    fn base_url(&self, controller_host: &str) -> String {
        if let Some(url_override) = &self.controller_http_url_override
            && self.port == self.api_service_port
        {
            return url_override.clone();
        }
        format!("http://{controller_host}:{}", self.port)
    }

    /// One request hop: no redirect following, no timeout — the caller wraps
    /// the whole exchange (hops + body) in the deadline.
    async fn send_once(
        &self,
        method: Method,
        url: &str,
        headers: &[(hyper::header::HeaderName, &'static str)],
    ) -> Result<hyper::Response<hyper::body::Incoming>, ProgressRequestError> {
        // aiohttp's `_build_url` guard: an unparsable initial URL is an
        // InvalidUrlClientError.
        let uri: hyper::Uri = url.parse().map_err(|_| {
            ProgressRequestError::InvalidUrl(url.to_owned(), "InvalidUrlClientError")
        })?;
        let mut builder = Request::builder().method(method).uri(uri);
        for (name, value) in headers {
            builder = builder.header(name, *value);
        }
        let request = builder
            .body(Full::new(Bytes::new()))
            .map_err(|error| ProgressRequestError::Transport(error.to_string(), "ClientError"))?;
        self.client.request(request).await.map_err(|error| {
            ProgressRequestError::Transport(error.to_string(), transport_type_name(&error))
        })
    }

    /// aiohttp's `allow_redirects=True, max_redirects=10` loop: 301/302/303/
    /// 307/308 responses with a `Location` (or `URI`) header are followed,
    /// relative URLs resolving against the current one; 301/302 after a POST
    /// and 303 after a non-HEAD downgrade the method to GET; a 3xx without a
    /// location ends the loop with the 3xx response; an unparsable `Location`
    /// raises `InvalidUrlRedirectClientError`; the tenth redirect raises
    /// `TooManyRedirects` (a `ClientError`). The returned permit must
    /// stay alive until the final body reaches EOF or the response is dropped:
    /// aiohttp releases connector capacity on payload EOF/response release,
    /// not when the response headers arrive.
    async fn send_following_redirects(
        &self,
        mut method: Method,
        url: &str,
        headers: &[(hyper::header::HeaderName, &'static str)],
    ) -> Result<(hyper::Response<hyper::body::Incoming>, SemaphorePermit<'_>), ProgressRequestError>
    {
        // The slot semaphore is never closed; a closed one would mean the
        // client is shutting down, which is a connection-level failure.
        let permit = self.slots.acquire().await.map_err(|_| {
            ProgressRequestError::Transport(
                "progress client connection slots are closed".to_owned(),
                "ClientError",
            )
        })?;
        let mut url = url.to_owned();
        let mut redirects = 0_u32;
        loop {
            let response = self.send_once(method.clone(), &url, headers).await?;
            let status = response.status().as_u16();
            if !matches!(status, 301 | 302 | 303 | 307 | 308) {
                return Ok((response, permit));
            }
            redirects += 1;
            if redirects >= 10 {
                return Err(ProgressRequestError::Transport(
                    format!("too many redirects reaching {url}"),
                    "TooManyRedirects",
                ));
            }
            let location = response
                .headers()
                .get(hyper::header::LOCATION)
                .or_else(|| response.headers().get("uri"))
                .and_then(|value| value.to_str().ok());
            let Some(location) = location else {
                // aiohttp breaks the redirect loop when the header is absent.
                return Ok((response, permit));
            };
            let resolved = match ::url::Url::parse(&url)
                .map_err(|_| ())
                .and_then(|base| base.join(location).map_err(|_| ()))
            {
                Ok(resolved) => resolved.to_string(),
                Err(()) => {
                    // aiohttp's redirect loop: a `Location` yarl cannot parse
                    // is an InvalidUrlRedirectClientError.
                    return Err(ProgressRequestError::InvalidUrl(
                        location.to_owned(),
                        "InvalidUrlRedirectClientError",
                    ));
                }
            };
            if (status == 303 && method != Method::HEAD)
                || ((status == 301 || status == 302) && method == Method::POST)
            {
                method = Method::GET;
            }
            url = resolved;
        }
    }

    /// A status-only request with a deadline over connect, redirects, and
    /// headers. The caller releases the unread response and its permit
    /// together, matching aiohttp's response context exit.
    async fn send(
        &self,
        method: Method,
        url: &str,
        timeout_seconds: f64,
        headers: &[(hyper::header::HeaderName, &'static str)],
    ) -> Result<(hyper::Response<hyper::body::Incoming>, SemaphorePermit<'_>), ProgressRequestError>
    {
        clock::timeout(
            &self.clock,
            seconds_to_ns(timeout_seconds),
            self.send_following_redirects(method, url, headers),
        )
        .await
        .map_err(|_| ProgressRequestError::Timeout)?
    }

    /// One JSON GET with the request timeout applied.
    ///
    /// Mirrors `_do_request`: retryable statuses raise a
    /// `ClientResponseError`-class error, other 4xx/5xx raise via
    /// `raise_for_status`, and the body is decoded as JSON after aiohttp's
    /// content-type check. The deadline covers the body read, like
    /// `ClientTimeout(total=...)`.
    async fn do_request(&self, url: &str) -> Result<Value, ProgressRequestError> {
        let exchange = async {
            let (response, permit) = self
                .send_following_redirects(Method::GET, url, &DEFAULT_REQUEST_HEADERS)
                .await?;
            let status = response.status();
            if is_retryable_status(status.as_u16()) {
                return Err(ProgressRequestError::ResponseError {
                    status: status.as_u16(),
                    message: format!("Retryable status {status}"),
                    type_name: "ClientResponseError",
                    url: url.to_owned(),
                });
            }
            if status.as_u16() >= 400 {
                return Err(ProgressRequestError::ResponseError {
                    status: status.as_u16(),
                    message: status.canonical_reason().unwrap_or_default().to_owned(),
                    type_name: "ClientResponseError",
                    url: url.to_owned(),
                });
            }
            // aiohttp's response.json() rejects a non-JSON mimetype before
            // looking at the body: `^application/(?:[\w.+-]+?\+)?json`.
            let content_type = response
                .headers()
                .get(CONTENT_TYPE)
                .and_then(|value| value.to_str().ok())
                .map(str::to_lowercase)
                .unwrap_or_default();
            if !is_json_mimetype(&content_type) {
                return Err(ProgressRequestError::ResponseError {
                    status: status.as_u16(),
                    message: format!(
                        "Attempt to decode JSON with unexpected mimetype: {content_type}"
                    ),
                    type_name: "ContentTypeError",
                    url: url.to_owned(),
                });
            }
            let content_encoding = response
                .headers()
                .get(CONTENT_ENCODING)
                .and_then(|value| value.to_str().ok())
                .map(str::to_lowercase);
            let charset = parse_mimetype_charset(&content_type);
            let body = read_bounded_control_body(response.into_body()).await?;
            // Payload EOF frees the connection before synchronous JSON decoding.
            drop(permit);
            // aiohttp transparently decompresses gzip/deflate on the main
            // session (auto_decompress defaults on); a decode failure is a
            // ClientPayloadError (a ClientError), so it is retried.
            let body = match content_encoding.as_deref() {
                Some("gzip") => decompress_whole(&body, ContentCoding::Gzip, MAX_RESPONSE_BYTES)?,
                Some("deflate") => {
                    decompress_whole(&body, ContentCoding::Deflate, MAX_RESPONSE_BYTES)?
                }
                _ => body.to_vec(),
            };
            // `stripped.decode(encoding)`; an empty/whitespace body is None.
            let text = decode_text(&body, charset.as_deref())?;
            if text.trim().is_empty() {
                return Ok(Value::Null);
            }
            serde_json::from_str(&text)
                .map_err(|error| ProgressRequestError::BodyDecode(error.to_string()))
        };
        clock::timeout(&self.clock, seconds_to_ns(self.request_timeout), exchange)
            .await
            .map_err(|_| ProgressRequestError::Timeout)?
    }

    /// Make an HTTP request with exponential backoff retry on transient
    /// failures.
    ///
    /// Returns the JSON response on success, `None` when a retryable status
    /// persisted through every attempt; other errors propagate.
    async fn request_with_retry(&self, url: &str) -> Result<Option<Value>, ProgressRequestError> {
        match self.request_with_retry_outcome(url).await? {
            RetriedResponse::Value(value) => Ok(Some(value)),
            RetriedResponse::Exhausted { status } => {
                warn!(
                    "Request to {url} failed after {} attempts with status {status}",
                    self.max_retries + 1,
                );
                Ok(None)
            }
        }
    }

    /// The retried-GET outcome, keeping the exhausted status the
    /// `Option`-returning wrapper discards.
    ///
    /// [`ProgressClient::get_progress`] and
    /// [`ProgressClient::get_metrics`] degrade an exhausted retryable status
    /// to `None` (the Python `data is None` branch). The results listing must
    /// not: an unavailable listing means the file set is unknown, not empty.
    async fn request_with_retry_outcome(
        &self,
        url: &str,
    ) -> Result<RetriedResponse, ProgressRequestError> {
        let description = format!("GET {url}");
        // The jitter borrow lives only for the duration of one factor
        // sample, never across an await — two interleaved retry loops on a
        // shared client would otherwise panic on the RefCell.
        let jitter = &self.jitter;
        let policy = Backoff {
            max_retries: self.max_retries,
            initial_delay: self.initial_backoff,
            max_delay: RETRY_MAX_DELAY_SECONDS,
            backoff_multiplier: self.backoff_multiplier,
        };
        let result = retry_with_backoff(
            &self.clock,
            || self.do_request(url),
            policy,
            &description,
            is_retryable,
            || (jitter.borrow_mut())(),
        )
        .await;
        match result {
            Ok(value) => Ok(RetriedResponse::Value(value)),
            Err(ProgressRequestError::ResponseError { status, .. })
                if is_retryable_status(status) =>
            {
                Ok(RetriedResponse::Exhausted { status })
            }
            Err(error) => Err(error),
        }
    }

    /// Fetch progress from the controller pod with retry logic.
    ///
    /// On connection failure, returns an empty [`JobProgress`] with
    /// `connection_error` populated rather than raising. A 200 whose body is
    /// empty, whitespace-only, or a literal `null` takes the same branch:
    /// aiohttp's `response.json()` returns `None` for all three and Python's
    /// `data is None` check maps that to the exhausted-retries message.
    /// `TimeoutError`- and `ValueError`-class failures (total timeout,
    /// invalid JSON, invalid payload shape) propagate, exactly as Python's
    /// `get_progress` only catches `aiohttp.ClientError`.
    ///
    /// # Errors
    ///
    /// [`ProgressRequestError::Timeout`], [`ProgressRequestError::BodyDecode`],
    /// or [`ProgressRequestError::Parse`].
    pub async fn get_progress(
        &self,
        controller_host: &str,
    ) -> Result<JobProgress, ProgressRequestError> {
        let url = format!("{}{PROGRESS_ENDPOINT}", self.base_url(controller_host));
        match self.request_with_retry(&url).await {
            // aiohttp's `response.json()` returns None for an empty or
            // whitespace-only body and decodes a literal `null` body to
            // None; Python's single `data is None` branch covers that case
            // and an exhausted retryable status with the same message.
            Ok(None) | Ok(Some(Value::Null)) => Ok(JobProgress {
                connection_error: Some(format!(
                    "Failed after {} retries to {url}",
                    self.max_retries + 1
                )),
                ..JobProgress::default()
            }),
            Ok(Some(data)) => self.parse_progress_response(data),
            // Every ClientError-class failure becomes a connection_error with
            // the Python message envelope; timeout/parse failures propagate.
            Err(
                error @ (ProgressRequestError::Transport(..)
                | ProgressRequestError::InvalidUrl(..)
                | ProgressRequestError::ResponseError { .. }),
            ) => Ok(JobProgress {
                connection_error: Some(format!(
                    "{} connecting to {controller_host}:{} - {error}. \
                     Check if controller pod is running and DNS is resolvable.",
                    error.type_name(),
                    self.port,
                )),
                ..JobProgress::default()
            }),
            Err(error) => Err(error),
        }
    }

    /// Parse the progress API response into [`JobProgress`].
    ///
    /// Malformed phase entries are logged and skipped; a missing/invalid
    /// `workers` object falls back to the default aggregate status; an
    /// unknown or absent `system_state` degrades to
    /// [`SystemState::Initializing`]. A non-object payload, non-object
    /// `phases`/`workers` values, or a non-string `error` propagate as
    /// [`ProgressRequestError::Parse`] — the Python `AttributeError`/
    /// `TypeError`/`ValidationError` paths that the per-entry `except` does
    /// not cover.
    fn parse_progress_response(&self, data: Value) -> Result<JobProgress, ProgressRequestError> {
        let Some(data) = data.as_object() else {
            return Err(ProgressRequestError::Parse(
                "progress payload is not a JSON object".to_owned(),
            ));
        };

        let mut phases: IndexMap<String, CombinedPhaseStats> = IndexMap::new();
        match data.get("phases") {
            None => {}
            Some(Value::Object(wire_phases)) => {
                for (wire_phase_name, phase_data) in wire_phases {
                    if !phase_data.is_object() {
                        // AttributeError: a bare string from a corrupted
                        // response — .items() has no meaning.
                        warn!(
                            "Skipping malformed phase '{wire_phase_name}': entry is not an object"
                        );
                        continue;
                    }
                    let parsed = serde_json::from_value::<CombinedPhaseStats>(phase_data.clone())
                        .map_err(|error| error.to_string())
                        .and_then(|stats| stats.validate().map(|()| stats));
                    match parsed {
                        Ok(stats) => {
                            // `stats.phase_name or str(wire_phase_name)`:
                            // an empty-string name is falsy in Python.
                            let key = stats
                                .phase_name
                                .as_deref()
                                .filter(|name| !name.is_empty())
                                .unwrap_or(wire_phase_name);
                            phases.insert(key.to_owned(), stats);
                        }
                        Err(error) => {
                            warn!(
                                phase = %wire_phase_name,
                                error = %error,
                                "Skipping malformed phase"
                            );
                        }
                    }
                }
            }
            Some(_) => {
                return Err(ProgressRequestError::Parse(
                    "progress payload 'phases' is not an object".to_owned(),
                ));
            }
        }

        let workers = match data.get("workers") {
            None => ControllerAggregateWorkerStatus::default(),
            Some(value @ Value::Object(_)) => {
                match serde_json::from_value::<ControllerAggregateWorkerStatus>(value.clone())
                    .map_err(|error| error.to_string())
                    .and_then(|parsed| parsed.validate().map(|()| parsed))
                {
                    Ok(workers) => workers,
                    Err(error) => {
                        warn!(error = %error, "Falling back to default aggregate worker status");
                        ControllerAggregateWorkerStatus::default()
                    }
                }
            }
            // `ControllerAggregateWorkerStatus(**non_mapping)` raises
            // TypeError, which the Python `except ValidationError` does not
            // catch.
            Some(_) => {
                return Err(ProgressRequestError::Parse(
                    "progress payload 'workers' is not an object".to_owned(),
                ));
            }
        };

        // Older controllers omit `system_state` entirely; future controllers
        // may emit values this version doesn't yet know. Both cases degrade
        // to INITIALIZING rather than raising — the operator keeps working
        // against mixed-version controllers.
        let system_state = match data.get("system_state") {
            Some(Value::String(value)) => SystemState::from_wire(value).unwrap_or_default(),
            _ => SystemState::Initializing,
        };

        // Default false: controllers that omit this field look incomplete
        // to the operator — that is intentional; the whole point of the field
        // is that we don't trust such controllers to be race-free for sub-second benchmarks.
        let results_exported = data.get("results_exported").is_some_and(value_is_truthy);

        // `error: str | None` — a non-string value fails validation, which
        // Python lets propagate out of `get_progress`.
        let error = match data.get("error") {
            None | Some(Value::Null) => None,
            Some(Value::String(value)) => Some(value.clone()),
            Some(_) => {
                return Err(ProgressRequestError::Parse(
                    "progress payload 'error' is not a string".to_owned(),
                ));
            }
        };

        // The controller's typed terminal cause is optional: an older
        // controller, or a failure with no admitted `run_terminal`, omits both.
        // Like `error`, a present non-string value is a payload violation.
        let optional_cause = |key: &str| -> Result<Option<String>, ProgressRequestError> {
            match data.get(key) {
                None | Some(Value::Null) => Ok(None),
                Some(Value::String(value)) => Ok(Some(value.clone())),
                Some(_) => Err(ProgressRequestError::Parse(format!(
                    "progress payload '{key}' is not a string"
                ))),
            }
        };
        let failure_stage = optional_cause("failure_stage")?;
        let failure_code = optional_cause("failure_code")?;

        Ok(JobProgress {
            phases,
            workers,
            results_exported,
            system_state,
            error,
            failure_stage,
            failure_code,
            connection_error: None,
        })
    }

    /// Check if the controller pod is healthy.
    ///
    /// Probes the `/healthz` endpoint served on the API service port. Does
    /// not retry — used for fast liveness polling. Returns `true` on HTTP
    /// 200, `false` on any other status or transport failure.
    ///
    /// # Errors
    ///
    /// [`ProgressRequestError::Timeout`] — `asyncio.TimeoutError` is not a
    /// `ClientError`, so Python lets it propagate.
    pub async fn check_health(&self, controller_host: &str) -> Result<bool, ProgressRequestError> {
        let url = format!("{}/healthz", self.base_url(controller_host));
        match self
            .send(
                Method::GET,
                &url,
                self.request_timeout,
                &DEFAULT_REQUEST_HEADERS,
            )
            .await
        {
            Ok((response, _permit)) => Ok(response.status().as_u16() == 200),
            Err(error @ ProgressRequestError::Timeout) => Err(error),
            Err(_) => Ok(false),
        }
    }

    /// Fetch AIPerf benchmark metrics from the controller pod with retry
    /// logic.
    ///
    /// Queries `/api/metrics`. Non-200 responses and connection failures are
    /// returned as `None` rather than raising, so this is safe to poll during
    /// controller startup.
    ///
    /// # Errors
    ///
    /// [`ProgressRequestError::Timeout`] or [`ProgressRequestError::BodyDecode`].
    pub async fn get_metrics(
        &self,
        controller_host: &str,
    ) -> Result<Option<Value>, ProgressRequestError> {
        let url = format!("{}/api/metrics", self.base_url(controller_host));
        match self.request_with_retry(&url).await {
            Ok(metrics) => {
                if metrics.as_ref().is_some_and(value_is_truthy) {
                    debug!("Fetched metrics from {controller_host}");
                }
                // aiohttp's json() returns None for an empty body.
                Ok(metrics.filter(|value| !value.is_null()))
            }
            Err(
                error @ (ProgressRequestError::Transport(..)
                | ProgressRequestError::InvalidUrl(..)
                | ProgressRequestError::ResponseError { .. }),
            ) => {
                warn!(url = %url, error = %error, "Failed to fetch metrics");
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Send shutdown signal to the controller pod's API service.
    ///
    /// POSTs to `/api/shutdown`. The controller acknowledges with a 2xx/3xx
    /// response and begins graceful shutdown asynchronously; this does NOT
    /// wait for the pod to terminate. Does not retry.
    ///
    /// # Errors
    ///
    /// [`ProgressRequestError::Timeout`].
    pub async fn send_shutdown(&self, controller_host: &str) -> Result<bool, ProgressRequestError> {
        let url = format!("{}/api/shutdown", self.base_url(controller_host));
        match self
            .send(
                Method::POST,
                &url,
                self.request_timeout,
                &DEFAULT_REQUEST_HEADERS,
            )
            .await
        {
            Ok((response, _permit)) => {
                let status = response.status().as_u16();
                info!(
                    controller_host = %controller_host,
                    status = status,
                    "Shutdown signal sent"
                );
                Ok(status < 400)
            }
            Err(error @ ProgressRequestError::Timeout) => Err(error),
            Err(error) => {
                warn!(url = %url, error = %error, "Failed to send shutdown");
                Ok(false)
            }
        }
    }

    /// Fetch the list of available result files from the controller pod.
    ///
    /// Queries `/api/results/list`; the `files` array of the response is
    /// returned directly. Returns `None` when the controller answers with an
    /// empty payload, and an empty list when the payload carries no `files`
    /// key. An unreachable controller or an exhausted transient status is
    /// [`ProgressRequestError::ListingUnavailable`], never `None`: the file
    /// set is unknown, and a harvest must not report it as empty.
    ///
    /// # Errors
    ///
    /// [`ProgressRequestError::BodyDecode`]/[`ProgressRequestError::Parse`] —
    /// `json.JSONDecodeError` is not in the Python `except (TimeoutError,
    /// aiohttp.ClientError, OSError, ApiException)` tuple — and
    /// [`ProgressRequestError::ListingUnavailable`] for a listing that could
    /// not be obtained.
    pub async fn get_results_list(
        &self,
        controller_host: &str,
    ) -> Result<Option<Vec<Value>>, ProgressRequestError> {
        let url = format!("{}/api/results/list", self.base_url(controller_host));
        match self.request_with_retry_outcome(&url).await {
            Ok(RetriedResponse::Value(data)) => {
                // `if data: return data.get("files", [])` — a falsy payload
                // is None; a truthy non-object payload raises AttributeError
                // in Python, which propagates.
                if !value_is_truthy(&data) {
                    return Ok(None);
                }
                if !data.is_object() {
                    return Err(ProgressRequestError::Parse(
                        "results list payload is not an object".to_owned(),
                    ));
                }
                // A non-array `files` value comes back from Python's
                // `data.get("files", [])` as-is and fails at the caller's
                // iteration; surfacing it as None keeps the "None/[] when
                // unusable" contract the handlers rely on.
                Ok(match data.get("files") {
                    Some(Value::Array(files)) => Some(files.clone()),
                    Some(_) => None,
                    None => Some(Vec::new()),
                })
            }
            Ok(RetriedResponse::Exhausted { status }) => {
                warn!(
                    url = %url,
                    status,
                    attempts = self.max_retries + 1,
                    "Results listing unavailable after every retry"
                );
                Err(ProgressRequestError::ListingUnavailable(format!(
                    "GET {url} failed after {} attempts with status {status}",
                    self.max_retries + 1
                )))
            }
            // retry_with_backoff re-raises any of these after exhausting
            // retries. They all mean the listing was never obtained, so the
            // file set is unknown: surface it as an explicit unavailable
            // outcome instead of the `None`-means-empty contract that let a
            // harvest commit a zero-file success.
            Err(
                error @ (ProgressRequestError::Timeout
                | ProgressRequestError::Transport(..)
                | ProgressRequestError::InvalidUrl(..)
                | ProgressRequestError::ResponseError { .. }),
            ) => {
                warn!(url = %url, error = %error, "Failed to fetch results list");
                Err(ProgressRequestError::ListingUnavailable(error.to_string()))
            }
            Err(error) => Err(error),
        }
    }

    /// Validate `filename` and build the results-file URL.
    ///
    /// Returns `None` if the filename is unsafe (empty, `.`, `..` segments).
    fn build_result_file_url(&self, controller_host: &str, filename: &str) -> Option<String> {
        // Allow nested subpaths (e.g. checkpoints/...) but reject any segment
        // that would escape the results dir on the server side.
        let parts = result_name_parts(filename);
        if parts.is_empty() || parts.iter().any(|part| *part == "." || *part == "..") {
            warn!(filename = ?filename, "Refusing unsafe filename");
            return None;
        }
        let safe_path = parts.join("/");
        Some(format!(
            "{}/api/results/files/{}",
            self.base_url(controller_host),
            utf8_percent_encode(&safe_path, QUOTE_SET),
        ))
    }

    /// Download a result file from the controller pod with zstd compression.
    ///
    /// Requests `Accept-Encoding: zstd, gzip, identity` and streams the
    /// response body to disk. When `AIPERF_RESULTS_COMPRESS_ON_DISK` is
    /// enabled, zstd-encoded responses are persisted verbatim as
    /// `<name>.zst` (zero-copy); otherwise the payload is decompressed to
    /// `dest_path`. Path-traversal segments are rejected client-side in
    /// addition to the server-side check.
    ///
    /// Returns `false` on HTTP 404, unsafe filename, or any transport, disk,
    /// or zstd-decode error (partial files are removed in every case).
    ///
    /// # Errors
    ///
    /// [`DownloadError::Timeout`] or [`DownloadError::Gzip`] — the two
    /// classes Python's `except (aiohttp.ClientError, OSError,
    /// zstd.ZstdError)` does not catch.
    pub async fn download_result_file(
        &self,
        controller_host: &str,
        filename: &str,
        dest_path: &Path,
    ) -> Result<bool, DownloadError> {
        let Some(url) = self.build_result_file_url(controller_host, filename) else {
            return Ok(false);
        };
        match self.stream_result_file(&url, filename, dest_path).await {
            Ok(done) => Ok(done),
            Err(DownloadFailure::Timeout) => Err(DownloadError::Timeout),
            Err(DownloadFailure::Gzip(detail)) => Err(DownloadError::Gzip(detail)),
            // The streaming writers own their staging-file cleanup and only
            // replace a final path after a complete body. Do not unlink that
            // final path here: it may be a valid artifact from an earlier
            // retry.
            Err(error) => {
                warn!(
                    filename = %filename,
                    error = %render_failure(&error),
                    "Failed to download"
                );
                Ok(false)
            }
        }
    }

    /// Open a zstd-aware download request and stream the response to disk.
    ///
    /// Returns `false` on HTTP 404. Statuses below 400 that survive the
    /// redirect loop (a 3xx without a `Location`) are downloaded, matching
    /// `raise_for_status()`. The whole exchange runs under the download
    /// timeout, matching the separate Python download session with
    /// `ClientTimeout(total=RESULTS.DOWNLOAD_TIMEOUT_SECONDS)` sharing the
    /// parent connector.
    async fn stream_result_file(
        &self,
        url: &str,
        filename: &str,
        dest_path: &Path,
    ) -> Result<bool, DownloadFailure> {
        // One monotonic deadline covers connect, headers, and the streamed
        // body — `ClientTimeout(total=RESULTS.DOWNLOAD_TIMEOUT_SECONDS)`.
        let exchange = async {
            // The download session follows redirects too (aiohttp's
            // allow_redirects default). The request-slot permit is acquired
            // inside `send_following_redirects`, once per logical request,
            // and retained through the streamed body (including cancellation).
            let (response, _permit) = self
                .send_following_redirects(
                    Method::GET,
                    url,
                    &[(ACCEPT_ENCODING, "zstd, gzip, identity")],
                )
                .await
                .map_err(|error| DownloadFailure::Transport(error.to_string()))?;
            if response.status().as_u16() == 404 {
                debug!("Result file not found: {filename}");
                return Ok(false);
            }
            // `raise_for_status()` raises only for >= 400: a 3xx response
            // that survived the redirect loop (no `Location`) is downloaded
            // like a 200.
            if response.status().as_u16() >= 400 {
                return Err(DownloadFailure::Status(response.status().as_u16()));
            }
            let content_encoding = response
                .headers()
                .get(CONTENT_ENCODING)
                .and_then(|value| value.to_str().ok())
                .unwrap_or("identity")
                .to_lowercase();
            let dest_path = resolve_dest_path(response.headers(), dest_path);
            if let Some(parent) = dest_path
                .parent()
                .filter(|parent| !parent.as_os_str().is_empty())
            {
                std::fs::create_dir_all(parent).map_err(DownloadFailure::Io)?;
            }
            let mut body = response.into_body().into_data_stream();
            self.download_response(&mut body, &dest_path, &content_encoding)
                .await?;
            info!(filename = %filename, dest = %dest_path.display(), "Downloaded");
            Ok(true)
        };
        clock::timeout(&self.clock, seconds_to_ns(self.download_timeout), exchange)
            .await
            .map_err(|_| DownloadFailure::Timeout)?
    }

    /// Download the response to disk, with optional on-disk zstd
    /// compression.
    ///
    /// When `COMPRESS_ON_DISK` is enabled: `.json` aggregate exports are
    /// always kept raw on disk so they're greppable without a zstd
    /// round-trip; zstd-encoded responses for other extensions are saved
    /// directly as `.zst` (no decompression); gzip/identity responses are
    /// decompressed then re-compressed as `.zst`. When disabled, the body
    /// decompresses to raw files. `.json` is the only exempted extension, so
    /// already-compressed artifacts (parquet, jsonl.zst) still gain an outer
    /// `.zst` container.
    async fn download_response<S>(
        &self,
        body: &mut S,
        dest_path: &Path,
        content_encoding: &str,
    ) -> Result<(), DownloadFailure>
    where
        S: futures::Stream<Item = Result<Bytes, hyper::Error>> + Unpin,
    {
        let compress_on_disk = self.should_compress_on_disk();
        let keep_raw = dest_path.extension().is_some_and(|ext| ext == "json");

        if compress_on_disk && !keep_raw && content_encoding == "zstd" {
            // Save zstd bytes directly — zero processing cost.
            save_zstd_passthrough(body, dest_path).await?;
            return Ok(());
        }

        let decompressor = make_decompressor(content_encoding)?;
        if compress_on_disk && !keep_raw {
            save_transcoded_zstd(body, dest_path, decompressor).await?;
        } else {
            save_decompressed(body, dest_path, decompressor).await?;
        }
        Ok(())
    }

    /// Download all available result files from the controller pod.
    ///
    /// Discovers files via [`ProgressClient::get_results_list`], then
    /// downloads them concurrently with a parallelism bound of
    /// `max_concurrent` (default `RESULTS.DOWNLOAD_MAX_CONCURRENCY`).
    /// Per-file failures are logged but do not abort the batch.
    ///
    /// Returns the successfully downloaded filenames (server-side relative
    /// paths), in listing order. Empty only when the controller genuinely
    /// reports no files — an unavailable listing is
    /// [`DownloadError::ListingUnavailable`], never an empty success.
    ///
    /// # Errors
    ///
    /// [`DownloadError::ListingDecode`], [`DownloadError::ListingUnavailable`]
    /// or [`DownloadError::Io`].
    pub async fn download_all_results(
        &self,
        controller_host: &str,
        dest_dir: &Path,
        max_concurrent: Option<u32>,
    ) -> Result<Vec<String>, DownloadError> {
        let available = match self.get_results_list(controller_host).await {
            Ok(Some(files)) => files,
            // A payload with no `files` array is a genuine empty listing.
            Ok(None) => Vec::new(),
            Err(ProgressRequestError::ListingUnavailable(detail)) => {
                return Err(DownloadError::ListingUnavailable(detail));
            }
            Err(error) => return Err(DownloadError::ListingDecode(error.to_string())),
        };
        if available.is_empty() {
            return Ok(Vec::new());
        }

        tokio::fs::create_dir_all(dest_dir)
            .await
            .map_err(DownloadError::Io)?;
        let concurrency = max_concurrent
            .unwrap_or(self.download_max_concurrency)
            .max(1) as usize;

        let outcomes = futures::stream::iter(available.iter().map(|file_info| async move {
            self.download_one(controller_host, dest_dir, file_info)
                .await
        }))
        // `buffered` bounds concurrency like the Python semaphore and keeps
        // the listing's order in the results, like `asyncio.gather`.
        .buffered(concurrency)
        .collect::<Vec<_>>()
        .await;
        let failed = outcomes.iter().filter(|outcome| outcome.is_err()).count();
        if failed > 0 {
            warn!(
                failed = failed,
                total = available.len(),
                "file downloads failed"
            );
        }
        Ok(outcomes.into_iter().flatten().flatten().collect())
    }

    /// Return the path a completed non-checkpoint artifact would occupy after
    /// the writer's optional `.zst` transformation.
    fn completed_result_path(&self, dest_path: &Path) -> PathBuf {
        if !self.should_compress_on_disk() || dest_path.extension().is_some_and(|ext| ext == "json")
        {
            return dest_path.to_owned();
        }
        let mut name = dest_path
            .file_name()
            .map(std::ffi::OsString::from)
            .unwrap_or_default();
        name.push(".zst");
        match dest_path.parent() {
            Some(parent) => parent.join(name),
            None => PathBuf::from(name),
        }
    }

    /// One `download_all_results` item: validate the server-supplied name,
    /// then download under the concurrency bound.
    ///
    /// `Ok(None)` is a skip or a `false` download — deliberately NOT counted
    /// in the Python `failed` tally, which counts exceptions only.
    async fn download_one(
        &self,
        controller_host: &str,
        dest_dir: &Path,
        file_info: &Value,
    ) -> Result<Option<String>, DownloadError> {
        // `filename = file_info["name"]` — a missing/non-string name is a
        // KeyError in Python, gathered as a per-file failure.
        let Some(filename) = file_info.get("name").and_then(Value::as_str) else {
            return Err(DownloadError::ListingDecode(
                "results file entry has no string 'name'".to_owned(),
            ));
        };
        // Reject absolute paths and dot-segment traversals. Nested names
        // ("checkpoints/run0.parquet") are produced by design by
        // collect_result_files(), so only absolute paths and dot segments are
        // unsafe here; the resolved-containment check below is the real
        // guard.
        // Validation splits on the host's separators, but the original
        // spelling is what goes back on the wire and into the success list.
        let parts = result_name_parts(filename);
        if parts.is_empty()
            || filename.starts_with('/')
            || parts.iter().any(|part| *part == "." || *part == "..")
        {
            warn!("Skipping unsafe result filename: {filename:?}");
            return Ok(None);
        }
        let Some(dest_path) = resolve_within(dest_dir, &parts) else {
            warn!("Skipping result filename that escapes dest dir: {filename:?}");
            return Ok(None);
        };
        let completed_path = self.completed_result_path(&dest_path);
        if !filename.starts_with("checkpoints/")
            && std::fs::symlink_metadata(completed_path)
                .is_ok_and(|metadata| metadata.file_type().is_file())
        {
            return Ok(Some(filename.to_owned()));
        }
        Ok(self
            .download_result_file(controller_host, filename, &dest_path)
            .await?
            .then(|| filename.to_owned()))
    }
}

/// aiohttp's `_is_expected_content_type(ctype, "application/json")`:
/// `^application/(?:[\w.+-]+?\+)?json` — `application/json`,
/// `application/problem+json`, and friends (a prefix match, parameters
/// included).
fn is_json_mimetype(content_type: &str) -> bool {
    let Some(rest) = content_type.strip_prefix("application/") else {
        return false;
    };
    if rest.starts_with("json") {
        return true;
    }
    let Some(plus) = rest.rfind('+') else {
        return false;
    };
    let (vendor, after) = (&rest[..plus], &rest[plus + 1..]);
    !vendor.is_empty()
        && vendor
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'.' | b'+' | b'-'))
        && after.starts_with("json")
}

/// The `charset` parameter of a content-type value, if declared
/// (aiohttp's `parse_mimetype` + `get_encoding`).
fn parse_mimetype_charset(content_type: &str) -> Option<String> {
    for parameter in content_type.split(';').skip(1) {
        let parameter = parameter.trim();
        if let Some(value) = parameter.strip_prefix("charset=") {
            return Some(value.trim_matches('"').to_owned());
        }
    }
    None
}

/// `stripped.decode(encoding)`: the declared charset when it names a known
/// codec, UTF-8 otherwise (aiohttp's JSON default). Undecodable bytes are a
/// `ValueError` in Python (`UnicodeDecodeError`), which escapes the retry
/// loop exactly like a JSON parse failure.
fn decode_text(body: &[u8], charset: Option<&str>) -> Result<String, ProgressRequestError> {
    let encoding = charset
        .and_then(|label| encoding_rs::Encoding::for_label(label.as_bytes()))
        .unwrap_or(encoding_rs::UTF_8);
    encoding
        .decode_without_bom_handling_and_without_replacement(body)
        .map(std::borrow::Cow::into_owned)
        .ok_or_else(|| {
            ProgressRequestError::BodyDecode(format!(
                "body is not decodable as {}",
                encoding.name()
            ))
        })
}

/// A content-coding the main session transparently decompresses.
#[derive(Debug, Clone, Copy)]
enum ContentCoding {
    Gzip,
    /// zlib-wrapped deflate, matching aiohttp's `zlib.decompressobj()`
    /// auto-detect for the `deflate` content-coding.
    Deflate,
}

/// Decompress a whole buffered body for the main session's transparent
/// `auto_decompress` behavior (`gzip` / `deflate`). A decode failure is a
/// `ClientPayloadError` (a `ClientError`) in aiohttp — retried like any other
/// transient failure.
///
/// `max_bytes` bounds the decoded output as well as the wire body: a small
/// gzip/deflate payload can expand far past the collected-input cap, so the
/// decoder is wrapped in `Read::take` and the result re-checked.
fn decompress_whole(
    body: &[u8],
    coding: ContentCoding,
    max_bytes: usize,
) -> Result<Vec<u8>, ProgressRequestError> {
    use std::io::Read as _;
    let mut decoded = Vec::new();
    let limit = u64::try_from(max_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let result = match coding {
        ContentCoding::Gzip => flate2::read::GzDecoder::new(body)
            .take(limit)
            .read_to_end(&mut decoded),
        ContentCoding::Deflate => flate2::read::ZlibDecoder::new(body)
            .take(limit)
            .read_to_end(&mut decoded),
    };
    result.map_err(|error| {
        ProgressRequestError::Transport(
            format!("response payload is not completed: {error}"),
            "ClientPayloadError",
        )
    })?;
    if decoded.len() > max_bytes {
        return Err(ProgressRequestError::Transport(
            format!("decompressed response payload exceeds the {max_bytes}-byte bound"),
            "ClientPayloadError",
        ));
    }
    Ok(decoded)
}

/// Read a JSON control-response body under the operator's non-streaming
/// response cap ([`MAX_RESPONSE_BYTES`]).
///
/// A CR author selects the controller image, so its `/api/progress`,
/// `/healthz`, `/api/metrics`, and `/api/results/list` JSON responses are
/// hostile input: the bound is
/// enforced while streaming, so an oversized (or chunked) body fails at the
/// cap instead of being buffered whole. Streaming benchmark artifact
/// downloads are a separate path ([`ProgressClient::stream_result_file`]) and
/// stay unbounded — those artifacts are legitimately large.
async fn read_bounded_control_body<B>(body: B) -> Result<Bytes, ProgressRequestError>
where
    B: hyper::body::Body<Data = Bytes> + Unpin,
    B::Error: std::fmt::Display,
{
    let mut stream = body.into_data_stream();
    let mut out = Vec::new();
    while let Some(frame) = stream.next().await {
        let chunk = frame.map_err(|error| {
            ProgressRequestError::Transport(error.to_string(), "ClientPayloadError")
        })?;
        if out.len() + chunk.len() > MAX_RESPONSE_BYTES {
            return Err(ProgressRequestError::Transport(
                format!("response payload exceeds the {MAX_RESPONSE_BYTES}-byte bound"),
                "ClientPayloadError",
            ));
        }
        out.extend_from_slice(&chunk);
    }
    Ok(Bytes::from(out))
}

/// Render a [`DownloadFailure`] for the `Failed to download ...` warning.
fn render_failure(error: &DownloadFailure) -> String {
    match error {
        DownloadFailure::Timeout => "download timed out".to_owned(),
        DownloadFailure::Transport(detail) => detail.clone(),
        DownloadFailure::Status(status) => format!("{status}"),
        DownloadFailure::Io(error) => error.to_string(),
        DownloadFailure::Zstd(detail) => detail.clone(),
        DownloadFailure::Gzip(detail) => detail.clone(),
    }
}

/// Apply the server's `X-Filename` override to `dest_path` if present.
///
/// Decodes the value only when the server declares it percent-encoded, so a
/// literal `%` in an ASCII name is never mis-decoded. Drops the value when it
/// would resolve to an unsafe name (empty, `.`, `..`) — e.g. `Path("..").name
/// == ".."` would let a hostile/buggy server steer the download one directory
/// up. The check runs after decoding, so an encoded traversal cannot slip
/// past it.
fn resolve_dest_path(headers: &hyper::HeaderMap, dest_path: &Path) -> PathBuf {
    let Some(x_filename) = headers.get("x-filename").and_then(|v| v.to_str().ok()) else {
        return dest_path.to_path_buf();
    };
    let decoded = if headers
        .get("x-filename-encoding")
        .and_then(|v| v.to_str().ok())
        == Some("percent")
    {
        percent_decode_str(x_filename)
            .decode_utf8_lossy()
            .into_owned()
    } else {
        x_filename.to_owned()
    };
    // `Path(name).name`: the final component, with `""`/`..` handled below.
    let safe_name = Path::new(&decoded)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default();
    if safe_name.is_empty() || safe_name == "." || safe_name == ".." {
        return dest_path.to_path_buf();
    }
    dest_path.parent().map_or_else(
        || PathBuf::from(&safe_name),
        |parent| parent.join(&safe_name),
    )
}

/// Split a server-supplied result name into its non-empty path segments.
///
/// The wire separator is `/`. On Unix a backslash is an ordinary filename
/// byte, so `a\b.json` stays one segment and cannot collide with the nested
/// `a/b.json`. Elsewhere the host also treats `\` as a separator, so it
/// splits there to keep drive, UNC and backslash traversal names from
/// escaping the destination.
#[cfg(unix)]
fn result_name_parts(filename: &str) -> Vec<&str> {
    filename
        .split('/')
        .filter(|part| !part.is_empty())
        .collect()
}

/// See the Unix variant: non-Unix hosts treat `\` as a separator too.
#[cfg(not(unix))]
fn result_name_parts(filename: &str) -> Vec<&str> {
    filename
        .split(['/', '\\'])
        .filter(|part| !part.is_empty())
        .collect()
}

/// Resolve `parts` under `base`, refusing symlink escapes.
///
/// The `dest_path.resolve().is_relative_to(dest_dir.resolve())` guard from
/// the Python `download_all_results`: `base` must already exist (the caller
/// creates it), each existing prefix component is canonicalized so a symlink
/// inside the tree that points outside is caught, and a non-existing tail is
/// safe because the parts carry no `.`/`..` segments.
fn resolve_within(base: &Path, parts: &[&str]) -> Option<PathBuf> {
    let canonical_base = std::fs::canonicalize(base).ok()?;
    // Walk the canonical prefix chain to detect a symlink escape — this is
    // the check half of `dest_path.resolve().is_relative_to(...)`.
    let mut probe = canonical_base.clone();
    for part in parts {
        probe.push(part);
        if probe.symlink_metadata().is_ok() {
            probe = std::fs::canonicalize(&probe).ok()?;
        }
        if !probe.starts_with(&canonical_base) {
            return None;
        }
    }
    // ...but the writer gets the ORIGINAL joined path: Python checks the
    // resolved path and writes the unresolved one, so replacing a symlink
    // inside the tree replaces the symlink rather than its target.
    let mut original = base.to_path_buf();
    for part in parts {
        original.push(part);
    }
    Some(original)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compress_on_disk_reads_the_startup_config_not_a_live_env_re_read() {
        // `OperatorEnvironment` is an import-time singleton in Python: the
        // per-download attribute read returns the startup-parsed value, so
        // the flag must come from the resolved `OperatorConfig`, not a per-call
        // environment re-read.
        let env: std::collections::BTreeMap<String, String> =
            [("AIPERF_RESULTS_COMPRESS_ON_DISK".to_owned(), "n".to_owned())]
                .into_iter()
                .collect();
        let config = OperatorConfig::from_map(&env).expect("config parses");
        let manifest = ManifestEnvironment::from_map(&std::collections::BTreeMap::new());
        let client = ProgressClient::new(Rc::new(clock::SimClock::new()), &config, &manifest);
        assert!(!client.should_compress_on_disk());
        assert!(client.with_compress_on_disk(true).should_compress_on_disk());
    }

    #[test]
    fn quote_matches_python_safe_set() {
        // urllib.parse.quote(safe='/'): alphanumerics, `_.-~`, and `/` pass.
        let quoted = utf8_percent_encode("checkpoints/run 0/μ.json", QUOTE_SET).to_string();
        assert_eq!(quoted, "checkpoints/run%200/%CE%BC.json");
    }

    #[tokio::test]
    async fn control_body_over_the_response_cap_is_rejected() {
        // A body one byte past the cap fails while streaming, before it is
        // buffered whole.
        let oversized = Full::new(Bytes::from(vec![b'x'; MAX_RESPONSE_BYTES + 1]));
        let error = read_bounded_control_body(oversized)
            .await
            .expect_err("an over-cap control body must fail closed");
        assert!(matches!(
            error,
            ProgressRequestError::Transport(_, "ClientPayloadError")
        ));
    }

    #[tokio::test]
    async fn control_body_within_the_cap_is_collected() {
        let body = Full::new(Bytes::from_static(b"{\"ok\":true}"));
        let collected = read_bounded_control_body(body)
            .await
            .expect("a within-cap body is collected");
        assert_eq!(&collected[..], b"{\"ok\":true}");
    }

    #[test]
    fn decompress_whole_rejects_output_past_the_bound() {
        use std::io::Write as _;
        // A tiny gzip payload that expands far past a small bound: the decoded
        // output is what must be capped, not just the wire body.
        let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
        encoder
            .write_all(&vec![b'a'; 4096])
            .expect("compress the payload");
        let compressed = encoder.finish().expect("finish the gzip stream");
        assert!(
            compressed.len() < 4096,
            "the payload must actually compress to prove the expansion bound"
        );
        let error = decompress_whole(&compressed, ContentCoding::Gzip, 1024)
            .expect_err("an expansion past the bound must fail closed");
        assert!(matches!(
            error,
            ProgressRequestError::Transport(_, "ClientPayloadError")
        ));
    }

    #[test]
    fn controller_url_override_accepts_only_http_urls_and_trims_slashes() {
        assert_eq!(parse_controller_http_url_override(None), Ok(None));
        assert_eq!(parse_controller_http_url_override(Some("")), Ok(None));
        assert_eq!(
            parse_controller_http_url_override(Some("http://toxiproxy.chaos.svc:20002//")),
            Ok(Some("http://toxiproxy.chaos.svc:20002".to_owned()))
        );
        assert_eq!(
            parse_controller_http_url_override(Some("https://front.example")),
            Ok(Some("https://front.example".to_owned()))
        );
        for invalid in [
            "toxiproxy:20002",
            "ftp://host",
            "http://",
            "not a url",
            "/just/a/path",
        ] {
            let error = parse_controller_http_url_override(Some(invalid))
                .expect_err("a non-http(s) override is refused");
            assert!(
                error.contains(CONTROLLER_HTTP_URL_OVERRIDE_ENV),
                "the refusal names the variable: {error}"
            );
        }
    }
}
