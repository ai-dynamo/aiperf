// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The transport facade tying URL/header building to the request path and the
//! connection pool.

use std::borrow::Cow;
use std::cell::RefCell;
use std::collections::BTreeMap;
use std::rc::Rc;

use bytes::Bytes;
use http::{HeaderMap, HeaderValue, Method};

use crate::clock::Clock;
use crate::clock::UtcMonotonicAnchor;
use crate::env::parse_oracle_float;
use crate::fsio::net::{is_loopback_url, is_sigv4_cleartext_loopback_url};
use crate::model::exchange::transport::body_views::WireBody;
use aws_credential_types::provider::ProvideCredentials;
#[cfg(test)]
use aws_credential_types::provider::SharedCredentialsProvider;

use crate::model::exchange::measure::ConnectionReuseStrategy;
use crate::model::exchange::measure::ErrorDetails;
use crate::model::exchange::measure::RequestRecord;
use crate::model::exchange::measure::SseMessage;
use crate::model::exchange::measure::TraceData;
use crate::model::exchange::redact::redact_url;
use crate::transport_http_wire::client::cancellation::{SendCancelOutcome, race_cancel_after_send};
use crate::transport_http_wire::client::connection::{SendCompletion, with_timeout};
use crate::transport_http_wire::client::failure::{
    ensure_chain_head, expired_total_deadline, is_read_idle_timeout,
};
use crate::transport_http_wire::client::http_client::{
    HttpClient, SseMessageFilter, SynchronousSseMessageFilter,
};
use crate::transport_http_wire::client::pool::{ConnectionManager, ConnectionPool};
use crate::transport_http_wire::client::wire_headers::{
    HeaderDict, WireHeaders, WireName, header_value, known,
};
use crate::transport_http_wire::config::ClientConfig;
use crate::transport_http_wire::models::RequestConfig;
use crate::transport_http_wire::sigv4::{
    SigV4Credentials, SigV4Error, SigV4RuntimeConfig, load_sigv4_runtime_config,
    sign_request as sign_sigv4_request, signing_time,
};
use crate::transport_http_wire::transport::headers::HeaderPolicy;
use crate::transport_http_wire::transport::url::build_url_parsed;

// The HTTP client mutates record and trace separately. Restore trace ownership
// on cancellation as well as normal return; Drop moves data only, never reports.
struct RetainedDispatchTrace<'a> {
    record: &'a mut RequestRecord,
    trace: TraceData,
}

impl Drop for RetainedDispatchTrace<'_> {
    fn drop(&mut self) {
        self.record.trace = Some(std::mem::take(&mut self.trace));
    }
}

const MAX_REDIRECTS: usize = 10;

/// The oracle's inference `User-Agent` (`BaseTransport`: `aiperf/{__version__}`);
/// the workspace shares the product version.
pub const DEFAULT_USER_AGENT: &str = concat!("aiperf/", env!("CARGO_PKG_VERSION"));

#[derive(Clone, Copy, PartialEq, Eq)]
enum RedirectMode {
    None,
    /// Send one request, never follow, and hand the server-selected `Location`
    /// back to the caller instead of only redacting it. The record still never
    /// exports the target: the value is returned out-of-band so the caller can
    /// apply its own hop policy (the video content download's per-hop origin
    /// and credential rules) without leaking a possibly presigned URL into the
    /// exported response headers.
    Capture,
    SameOrigin,
    /// Metrics/probe GETs follow cross-origin redirects (the aiohttp oracle
    /// follows them by default), stripping every request header on the first
    /// foreign hop — header provenance is not retained after composition, so
    /// an unknown caller-defined credential cannot reach a server-selected
    /// authority. Signing credentials (SigV4/SageMaker) refuse the follow
    /// outright, since apply_sigv4 re-signs per hop, and a prepared TLS policy
    /// refuses foreign hops, since it applies to every dialed host and would
    /// present the endpoint's client identity there. Bounded by MAX_REDIRECTS
    /// like the other modes.
    Metrics,
    /// Public-dataset downloads: cross-origin redirects are allowed only from
    /// an HTTPS source (or exact HTTP loopback) and the first foreign hop
    /// drops every request header, including custom credentials. This mode
    /// governs redirect authority only; the `Accept-Encoding: gzip` opt-in is
    /// carried by [`HttpTransport::with_dataset_accept_gzip`], so it also
    /// applies to a dataset URL this policy treats as same-origin.
    DatasetDownload,
}

#[derive(Clone, Copy)]
struct RedirectContext<'a> {
    mode: RedirectMode,
    redirects: usize,
    original_origin: Option<&'a url::Origin>,
    headers_stripped: bool,
}

/// Whether `Location` itself supplies URL credentials. Resolving against an
/// anonymous sentinel distinguishes credentials authored by the redirect from
/// userinfo inherited from the current URL; a relative reference cannot smuggle
/// an authority past the same URL parser used by the follow loop.
fn location_supplies_userinfo(location: &str) -> bool {
    url::Url::parse("http://redirect.invalid/")
        .and_then(|base| base.join(location))
        .is_ok_and(|target| !target.username().is_empty() || target.password().is_some())
}

/// Same-origin redirects may inherit the original URL's Basic credentials, but
/// a server-selected `Location` may never introduce or replace them.
fn redirect_userinfo_is_refused(
    mode: RedirectMode,
    location: &str,
    current: &url::Url,
    next: &url::Url,
) -> bool {
    let has_userinfo = !next.username().is_empty() || next.password().is_some();
    has_userinfo
        && !(mode == RedirectMode::SameOrigin
            && !location_supplies_userinfo(location)
            && next.username() == current.username()
            && next.password() == current.password())
}

pub struct HttpTransport {
    clock: Rc<dyn Clock>,
    client: HttpClient,
    client_cfg: ClientConfig,
    /// Opt-in: a dataset download advertises `Accept-Encoding: gzip`.
    ///
    /// Off by default, matching the reference client (which passed
    /// `skip_auto_headers=["Accept-Encoding"]`). The dataset lane turns it on
    /// only when `AIPERF_DATASET_ACCEPT_ENCODING=gzip` is set.
    dataset_accept_gzip: bool,
    connections: Rc<dyn ConnectionManager>,
    /// The one composer of every inference request's headers.
    header_policy: HeaderPolicy,
    capture_raw: bool,
    /// The run exports the rich `trace_data` projection, which carries the
    /// request headers: capture them even when no raw artifact is requested.
    trace_export: bool,
    sigv4_clock: RefCell<SigV4Clock>,
    sigv4_credentials: Option<SigV4Credentials>,
    sigv4_runtime: tokio::sync::OnceCell<Rc<SigV4ProfileCell>>,
    sigv4_runtime_by_profile:
        RefCell<BTreeMap<String, Rc<tokio::sync::OnceCell<Rc<SigV4ProfileCell>>>>>,
    /// Test seam replacing the AWS SDK runtime-config load — the initial load
    /// and every periodic re-resolution — with a scripted stub.
    #[cfg(test)]
    sigv4_runtime_loader: RefCell<Option<SigV4RuntimeLoader>>,
}

#[derive(Clone, Copy)]
enum SigV4Clock {
    Uninitialized,
    Ready(UtcMonotonicAnchor),
    Failed,
}

/// One credential chain's live state: the AWS SDK runtime configuration
/// (the provider) and the credentials that provider most recently resolved.
struct SigV4ProfileState {
    runtime: SigV4RuntimeConfig,
    /// Last credentials resolved from the current provider; `None` until the
    /// first chain resolution.
    credentials: Option<SigV4Credentials>,
    /// Bumped by every periodic re-resolution swap, so a refresh that started
    /// under a retired chain is never cached over the newer generation.
    generation: u64,
}

/// RAII owner of a profile cell's singleflight slot: dropping it releases the
/// slot and wakes parked signs on every exit path, including a signing future
/// cancelled or aborted mid-resolution.
struct SigV4ResolutionGuard<'a> {
    cell: &'a SigV4ProfileCell,
}

impl Drop for SigV4ResolutionGuard<'_> {
    fn drop(&mut self) {
        self.cell.resolving.set(false);
        self.cell.resolve_notify.notify_waiters();
    }
}

/// The mutable per-profile credential state, shared with the periodic
/// re-resolution task started on the first chain resolution.
struct SigV4ProfileCell {
    state: RefCell<SigV4ProfileState>,
    reresolve_started: std::cell::Cell<bool>,
    /// Singleflight marker: while one chain resolution runs, concurrent signs
    /// park on `resolve_notify` and re-read the cache (the oracle gets this
    /// serialization from botocore's lock-guarded refresh).
    resolving: std::cell::Cell<bool>,
    resolve_notify: tokio::sync::Notify,
}

/// Test seam: a scripted replacement for the AWS SDK runtime-config load.
#[cfg(test)]
type SigV4RuntimeLoader = Rc<dyn Fn(Option<&str>) -> SigV4RuntimeConfig>;

impl SigV4ProfileCell {
    fn new(runtime: SigV4RuntimeConfig) -> Self {
        Self {
            state: RefCell::new(SigV4ProfileState {
                runtime,
                credentials: None,
                generation: 0,
            }),
            reresolve_started: std::cell::Cell::new(false),
            resolving: std::cell::Cell::new(false),
            resolve_notify: tokio::sync::Notify::new(),
        }
    }
}

/// `AIPERF_AWS_CREDENTIAL_RERESOLVE_INTERVAL`: seconds between full SigV4
/// credential-chain re-resolutions — the periodic half of the oracle's
/// two-layer credential strategy (see `HttpTransport::ensure_sigv4_reresolve`).
///
/// @env type: f64
/// @env default: const
/// @env description: Seconds between full SigV4 credential-chain re-resolutions during a benchmark — a fresh AWS SDK configuration and provider-chain walk, on top of the per-request expiry-based refresh. Expiry-based refresh alone cannot notice the credential SOURCE changing entirely (a rotated static key in ~/.aws/credentials, a re-issued credential_process), so periodic re-resolution protects long-running benchmarks from signing with a rotated-out credential. Set to 0 to disable and rely solely on expiry-based refresh. The value is validated when profile, config validate, config expand, or a distributed controller/worker-group role starts (after argument parsing, so help/version paths exit before it — Python AIPerf likewise loads its settings model only with the run machinery), and again at credential preflight and per signed request: an unparseable or negative value fails the command, and pydantic's float coercion rules apply (1_000 parses as 1000).
pub const SIGV4_RERESOLVE_INTERVAL_ENV: &str = "AIPERF_AWS_CREDENTIAL_RERESOLVE_INTERVAL";
const DEFAULT_SIGV4_RERESOLVE_INTERVAL_SECONDS: f64 = 900.0;

/// The oracle's missing-credentials diagnostic, raised when the AWS
/// credential chain resolves nothing.
const NO_AWS_CREDENTIALS_MESSAGE: &str = "No AWS credentials found. Configure via \
     environment variables, ~/.aws/credentials, or IAM role.";

/// The oracle's `Environment.AWS.CREDENTIAL_RERESOLVE_INTERVAL`:
/// seconds between full credential-chain
/// re-resolutions, default 900; 0 (and infinity) disable the background task.
/// Read as nanoseconds for the injected [`Clock`]. Positive values below its
/// one-nanosecond resolution round up to one nanosecond rather than becoming
/// zero. The oracle's pydantic `ge=0.0` settings load rejects unparseable and
/// negative values at startup, so an invalid value fails closed here rather
/// than being silently defaulted.
fn sigv4_reresolve_interval() -> Result<Option<i64>, SigV4Error> {
    let Some(raw) = crate::env::read_raw(SIGV4_RERESOLVE_INTERVAL_ENV)
        .map_err(|error| SigV4Error::new(error.to_string()))?
    else {
        return Ok(Some(
            (DEFAULT_SIGV4_RERESOLVE_INTERVAL_SECONDS * 1_000_000_000.0) as i64,
        ));
    };
    let invalid = || {
        SigV4Error::new(format!(
            "{SIGV4_RERESOLVE_INTERVAL_ENV} must be a non-negative number of seconds, got {raw:?}"
        ))
    };
    let seconds: f64 = parse_oracle_float(&raw).ok_or_else(invalid)?;
    if seconds.is_nan() || seconds < 0.0 {
        return Err(invalid());
    }
    if seconds == 0.0 || seconds.is_infinite() {
        return Ok(None);
    }
    // Clamp absurd magnitudes instead of overflowing the sleep duration: a
    // centuries-long interval is indistinguishable from disabling the task.
    let nanos = seconds * 1e9;
    Ok(Some(if nanos >= i64::MAX as f64 {
        i64::MAX
    } else {
        // A positive interval must park the clock, not truncate into a
        // yield-only refresh loop. Larger intervals retain their conversion.
        nanos.max(1.0) as i64
    }))
}

/// Validate `AIPERF_AWS_CREDENTIAL_RERESOLVE_INTERVAL` at command startup.
///
/// The oracle instantiates its environment settings model when a command's
/// run machinery loads (a process singleton), so
/// an invalid value fails benchmark and config-validating commands — while
/// its help/version paths never load the model and exit cleanly. The native
/// CLI matches that: `profile`, `config validate`, `config expand`, and the
/// distributed controller and worker-group roles call this after argument
/// parsing, so `--help`/`--version` exit before it runs; signed runs also
/// validate at credential preflight and before every sign's cache read.
pub fn validate_sigv4_reresolve_interval_env() -> Result<(), SigV4Error> {
    sigv4_reresolve_interval().map(|_| ())
}

/// Resolve one profile's AWS credential chain eagerly, failing fast with the
/// oracle's diagnostic when nothing resolves — the signer-initialization
/// behavior the oracle runs at worker startup (`SigV4RequestSigner`'s
/// `@on_init _init_credentials`), so a misconfigured
/// run fails before dispatch regardless of endpoint-readiness settings.
pub async fn preflight_sigv4_credentials(profile: Option<&str>) -> Result<(), SigV4Error> {
    // Validate the re-resolution interval at startup too: an invalid value
    // must fail here, not midway through the run.
    sigv4_reresolve_interval()?;
    let runtime = load_sigv4_runtime_config(profile).await?;
    let Some(provider) = runtime.credentials_provider else {
        return Err(SigV4Error::new(NO_AWS_CREDENTIALS_MESSAGE));
    };
    let credentials = provider.provide_credentials().await.map_err(|error| {
        use aws_credential_types::provider::error::CredentialsError;
        match &error {
            // The default chain walks every source and reports an empty
            // result as CredentialsNotLoaded — the case the oracle names.
            CredentialsError::CredentialsNotLoaded(_) => {
                SigV4Error::new(NO_AWS_CREDENTIALS_MESSAGE)
            }
            // Every other failure mode stays redacted: SDK error text can
            // carry environment detail a diagnostic must not repeat.
            _ => SigV4Error::new("AWS credential provider failed"),
        }
    })?;
    SigV4Credentials::from_provider(credentials)?;
    Ok(())
}

impl HttpTransport {
    fn check_ambient_proxy_origin(&self, url: &url::Url) -> Result<(), ErrorDetails> {
        if let Some(origins) = &self.client_cfg.ambient_proxy_origins
            && !origins.iter().any(|origin| origin.matches(url))
        {
            return Err(ErrorDetails {
                kind: crate::model::exchange::measure::ErrorKind::Other,
                code: None,
                message: "HTTP dispatch refused: ambient proxy target origin was not prepared; \
                    target differs from prepared endpoint origins; use an authored origin or an explicit proxy"
                    .to_owned(),
                cause: None,
                cause_chain: None,
                response_observation: None,
                timeout_deadline: None,
                report_type_override: None,
            });
        }
        Ok(())
    }

    /// Apply the ambient-proxy origin gate unless the request bypasses the
    /// ambient decision.
    ///
    /// A foreign content-download hop carries `bypass_ambient_proxy`, which the
    /// oracle sends with `trust_env=False`: an ambient proxy decision must not
    /// apply, so the gate is skipped.
    fn ambient_proxy_gate(&self, cfg: &RequestConfig, url: &url::Url) -> Result<(), ErrorDetails> {
        if cfg.bypass_ambient_proxy {
            return Ok(());
        }
        self.check_ambient_proxy_origin(url)
    }

    /// Resolve the connection config for one dispatch.
    ///
    /// `Ok(None)` means "use the transport's own client config". A request that
    /// bypasses the ambient proxy drops the AMBIENT decision and its
    /// prepared-origin gate, but an explicitly authored `endpoint.proxy` is not
    /// ambient: it is applied exactly as authored (proxy scope is per lane,
    /// with its own loopback policy). Only a genuinely ambient policy
    /// (`ambient_proxy_origins` present, or a dataset transport resolving the
    /// environment per hop) is cleared.
    ///
    /// `Err` means an ambient proxy applies to this hop but cannot be honoured.
    /// That is a refusal, not a direct connection: collapsing it into `None`
    /// would send the hop straight to the origin and silently bypass the
    /// configured intermediary and any egress inspection it represents.
    fn connection_config_for(
        &self,
        cfg: &RequestConfig,
        url: &url::Url,
    ) -> Result<Option<ClientConfig>, ErrorDetails> {
        if cfg.bypass_ambient_proxy {
            let mut config = self.client_cfg.clone();
            if config.proxy_from_env || config.ambient_proxy_origins.is_some() {
                config.proxy = None;
            }
            config.ambient_proxy_origins = None;
            return Ok(Some(config));
        }
        if !self.client_cfg.proxy_from_env {
            return Ok(None);
        }
        let mut config = self.client_cfg.clone();
        config.proxy = crate::transport_sdk::proxy::ProxyConfig::from_env_for(url)
            .map_err(crate::transport_sdk::proxy::refusal_error)?;
        Ok(Some(config))
    }

    /// Release a settled session's sticky pool entry without affecting pooled
    /// origins or requests using the never-reuse policy.
    pub fn release_session(&self, session_id: &str) {
        self.connections.release_session(session_id);
    }

    pub fn new(clock: Rc<dyn Clock>, cfg: ClientConfig) -> Self {
        Self::with_connection_manager(clock, cfg, Rc::new(ConnectionPool::new()))
    }

    /// Build over an injected connection-management policy.
    pub fn with_connection_manager(
        clock: Rc<dyn Clock>,
        mut cfg: ClientConfig,
        connections: Rc<dyn ConnectionManager>,
    ) -> Self {
        // Prime trust during setup, not inside the first measured connect:
        // native file reads are blocking and must not contaminate benchmark
        // timings or stall a worker's async executor.
        if cfg.ssl_verify && cfg.needs_trust_priming && cfg.prepared_tls.is_none() {
            crate::transport_sdk::tls::native_root_cert_store();
        }
        if cfg.force_close {
            // A shared H2 root outlives individual responses; force-close is a
            // connection-scoped contract, so every construction path selects H1.
            cfg.http_version = crate::transport_http_wire::models::HttpVersion::Http1Only;
        }
        if let Some(total) = positive_timeout(cfg.total_timeout_ns) {
            cfg.connect_timeout_ns = minimum_timeout(cfg.connect_timeout_ns, Some(total));
        }
        Self {
            client: HttpClient::new(clock.clone(), cfg.clone()),
            client_cfg: cfg,
            dataset_accept_gzip: false,
            clock,
            connections,
            header_policy: HeaderPolicy::from_env(DEFAULT_USER_AGENT),
            capture_raw: true,
            trace_export: false,
            sigv4_clock: RefCell::new(SigV4Clock::Uninitialized),
            sigv4_credentials: None,
            sigv4_runtime: tokio::sync::OnceCell::new(),
            sigv4_runtime_by_profile: RefCell::new(BTreeMap::new()),
            #[cfg(test)]
            sigv4_runtime_loader: RefCell::new(None),
        }
    }

    /// Opt a dataset download into `Accept-Encoding: gzip`.
    ///
    /// Off by default: the reference client omitted the header, so the
    /// default path keeps identity. Enabling it is a disclosed behavior change
    /// whose only safe justification is byte identity — the response decoder
    /// inflates gzip and the decoded bytes are proven equal. The flag is the
    /// lane identity, not the redirect mode: it applies to every dataset
    /// download, including a URL the redirect policy treats as same-origin.
    pub fn with_dataset_accept_gzip(mut self, enabled: bool) -> Self {
        self.dataset_accept_gzip = enabled;
        self
    }

    /// Whether a redirect hop would carry an authenticated proxy.
    ///
    /// The decision is request-aware: a request that bypasses the ambient proxy
    /// must not have its redirect policy influenced by ambient proxy state, so
    /// under bypass only an explicitly authored proxy is consulted. That mirrors
    /// `connection_config_for`, which clears `proxy` under bypass exactly when
    /// the transport's proxy decision is ambient (`proxy_from_env` or
    /// `ambient_proxy_origins`) and otherwise applies the authored proxy as
    /// authored. An authored proxy restriction therefore still refuses the
    /// redirect.
    fn has_authenticated_proxy_for(&self, cfg: &RequestConfig, url: &url::Url) -> bool {
        if cfg.bypass_ambient_proxy {
            let ambient =
                self.client_cfg.proxy_from_env || self.client_cfg.ambient_proxy_origins.is_some();
            return !ambient
                && self
                    .client_cfg
                    .proxy
                    .as_ref()
                    .is_some_and(|proxy| proxy.auth_header.is_some());
        }
        if self.client_cfg.proxy_from_env {
            // An ambient proxy this connector cannot honour is treated as
            // credentialed: the redirect is refused rather than followed, and
            // the dial itself surfaces the refusal.
            crate::transport_sdk::proxy::ProxyConfig::from_env_for(url).map_or(true, |proxy| {
                proxy.is_some_and(|proxy| proxy.auth_header.is_some())
            })
        } else {
            self.client_cfg
                .proxy
                .as_ref()
                .is_some_and(|proxy| proxy.auth_header.is_some())
        }
    }

    /// Override the correlation-id header name.
    pub fn with_session_header(mut self, name: impl Into<String>) -> Self {
        self.header_policy.session_header = Some(name.into());
        self
    }

    /// Select the run's affinity default while preserving explicit environment overrides.
    pub fn with_session_affinity_default(mut self, enabled: bool) -> Self {
        self.header_policy.set_session_affinity_default(enabled);
        self
    }

    /// Override the User-Agent string.
    pub fn with_user_agent(mut self, ua: impl Into<String>) -> Self {
        self.header_policy.user_agent = ua.into();
        self
    }

    /// Select whether request headers are retained for a raw HTTP artifact.
    pub fn with_raw_capture(mut self, capture_raw: bool) -> Self {
        self.capture_raw = capture_raw;
        self
    }

    /// Select whether request headers are retained for the rich `trace_data`
    /// records projection (independent of the raw artifact).
    pub fn with_trace_export(mut self, trace_export: bool) -> Self {
        self.trace_export = trace_export;
        self
    }

    /// Inject the run's deterministic UTC/monotonic pairing for SigV4.
    pub fn with_sigv4_utc_anchor(self, anchor: UtcMonotonicAnchor) -> Self {
        *self.sigv4_clock.borrow_mut() = SigV4Clock::Ready(anchor);
        self
    }

    /// Inject runtime credentials without placing them in request or run state.
    pub fn with_sigv4_credentials(mut self, credentials: SigV4Credentials) -> Self {
        self.sigv4_credentials = Some(credentials);
        self
    }

    /// Headers for a request without prepared endpoint headers: the shared
    /// composer over the request's own authored headers, except a metrics
    /// scrape.
    ///
    /// A metrics scrape is a plain client GET in the oracle (aiohttp's
    /// session defaults, no inference headers): `Accept: */*` then
    /// `User-Agent`. The oracle's aiohttp client passes
    /// `skip_auto_headers=["Accept-Encoding"]` (`AioHttpClient._request`),
    /// so it does NOT advertise a coding on any request, metrics included;
    /// this path mirrors that omission.
    ///
    /// A dataset download can OPT IN to `Accept-Encoding: gzip`
    /// ([`Self::with_dataset_accept_gzip`]) so a Dataset Viewer compresses a
    /// `/rows` page. It is off by default, matching the oracle; enabling it is
    /// a disclosed behavior change whose only safe justification is byte
    /// identity (the response decoder inflates gzip and the decoded bytes are
    /// proven equal). The flag is the dataset-lane identity, so it applies to
    /// every dataset download regardless of the redirect mode that URL
    /// selects. A byte-range request never advertises it: a range of a
    /// gzip-coded representation is a partial member the incremental decoder
    /// must fail closed on, so the prefix fetch keeps identity.
    fn unprepared_headers(
        &self,
        cfg: &RequestConfig,
        streaming: bool,
        mode: RedirectMode,
        body_len: usize,
    ) -> Result<WireHeaders, ErrorDetails> {
        let authored = HeaderDict::from_header_list(&cfg.headers)?;
        if mode != RedirectMode::Metrics {
            let mut headers = self
                .header_policy
                .compose(cfg, &authored, streaming, body_len)?;
            if self.dataset_accept_gzip && !has_byte_range(&cfg.headers) {
                // `insert_if_absent` leaves an explicitly authored
                // `Accept-Encoding` (including `identity`) untouched.
                headers.insert_if_absent(known::ACCEPT_ENCODING, HeaderValue::from_static("gzip"));
            }
            return Ok(headers);
        }
        let mut headers = HeaderDict::with_capacity(2 + authored.len());
        headers.set(known::ACCEPT, HeaderValue::from_static("*/*"));
        headers.set(
            known::USER_AGENT,
            header_value(&self.header_policy.user_agent, "User-Agent")?,
        );
        headers.update(&authored);
        Ok(headers.collapse())
    }

    /// The `Accept-Encoding` a dataset download advertises, re-derivable from
    /// the authored headers and the lane opt-in.
    ///
    /// The foreign-hop restore must not read this from the replay set, because
    /// that set is cleared on every hop; deriving it here keeps the coding
    /// across any number of foreign hops. An authored value wins over the
    /// generated opt-in, matching `unprepared_headers`' `insert_if_absent`,
    /// including when it is a value this lane does not trust: the first request
    /// sent it, so the foreign hop drops it rather than substituting the
    /// opt-in. Only the two values this lane accepts are preserved — the `gzip`
    /// opt-in and the `identity` an authored header may carry.
    fn dataset_accept_encoding_header(
        &self,
        cfg: &RequestConfig,
    ) -> Option<(WireName, HeaderValue)> {
        // `HeaderDict::collapse` keeps the last value for a case-insensitive
        // duplicate, so the first hop sends the last authored entry. Read the
        // same entry here, or the two ends disagree on a duplicate.
        let authored = cfg
            .headers
            .iter()
            .rfind(|(name, _)| name.eq_ignore_ascii_case("accept-encoding"));
        if let Some((name, value)) = authored {
            let trimmed = value.trim();
            if !(trimmed.eq_ignore_ascii_case("gzip") || trimmed.eq_ignore_ascii_case("identity")) {
                return None;
            }
            return match (
                WireName::parse(name),
                header_value(value, "Accept-Encoding"),
            ) {
                (Ok(name), Ok(value)) => Some((name, value)),
                _ => None,
            };
        }
        if self.dataset_accept_gzip && !has_byte_range(&cfg.headers) {
            return Some((known::ACCEPT_ENCODING, HeaderValue::from_static("gzip")));
        }
        None
    }

    fn artifact_request_headers(
        &self,
        headers: &WireHeaders,
        secrets: &crate::model::exchange::redact::SecretValues,
    ) -> std::collections::BTreeMap<String, String> {
        if self.capture_raw || self.trace_export {
            let mut captured = header_record(headers);
            for (name, value) in headers.iter() {
                if value
                    .to_str()
                    .ok()
                    .is_some_and(|value| secrets.contains_text(value))
                {
                    captured.insert(
                        name.as_str().into(),
                        crate::model::exchange::redact::ENV_REDACTED_VALUE.into(),
                    );
                }
            }
            captured
        } else {
            Default::default()
        }
    }

    /// Build and send a request from a [`RequestConfig`] + JSON payload,
    /// honoring `cfg.reuse` via the connection pool: `Pooled` reuses a shared
    /// origin connection, `StickyUserSessions` keeps one connection per
    /// correlation id (released on the final turn), `Never` opens a fresh one.
    pub async fn send_request(
        &self,
        cfg: &RequestConfig,
        payload: serde_json::Value,
        streaming: bool,
        mut on_first_token: impl FnMut(i64),
    ) -> RequestRecord {
        self.send_request_with_first_token_filter(
            cfg,
            payload,
            streaming,
            move |ttft_ns, _message| {
                on_first_token(ttft_ns);
                true
            },
        )
        .await
    }

    /// Send JSON while inspecting successive SSE messages until the callback
    /// returns `true` for meaningful first-token content.
    ///
    /// This is the live prefill-release contract: role-only, usage-only,
    /// or otherwise non-token messages return `false`, so the callback is tried
    /// again on the next SSE message. The ordinary [`send_request`](Self::send_request)
    /// wrapper preserves its first-message callback behavior.
    pub async fn send_request_with_first_token_filter(
        &self,
        cfg: &RequestConfig,
        payload: serde_json::Value,
        streaming: bool,
        first_token_filter: impl FnMut(i64, &SseMessage) -> bool,
    ) -> RequestRecord {
        let body = match serde_json::to_vec(&payload) {
            Ok(b) => Bytes::from(b),
            Err(e) => {
                let start_ns = self.clock.now_ns();
                let mut r = RequestRecord::started(start_ns);
                r.error = Some(
                    ErrorDetails::other(format!("serialize payload: {e}"))
                        .caused_by("serde_json::Error", &e),
                );
                r.end_ns = Some(self.clock.now_ns());
                return r;
            }
        };
        let mut first_token_filter = SynchronousSseMessageFilter::new(first_token_filter);
        self.send_body(
            cfg,
            Method::POST,
            body,
            streaming,
            &mut first_token_filter,
            None,
        )
        .await
    }

    /// Send an already-serialized JSON request body without decoding or
    /// reserializing it. Graph dispatch uses this path to preserve preassembled
    /// wire bytes and avoid a hot-path JSON tree.
    pub async fn send_request_bytes(
        &self,
        cfg: &RequestConfig,
        body: impl Into<WireBody>,
        streaming: bool,
        mut on_first_token: impl FnMut(i64),
    ) -> RequestRecord {
        self.send_request_bytes_with_first_token_filter(
            cfg,
            body,
            streaming,
            move |ttft_ns, _message| {
                on_first_token(ttft_ns);
                true
            },
        )
        .await
    }

    /// Send an already-serialized JSON request body while inspecting successive
    /// SSE messages until `first_token_filter` accepts meaningful content.
    ///
    /// Dataset-backed dispatch uses this entry point so preformatted request
    /// bytes are never decoded and serialized again merely to retain the
    /// first-token admission hook.
    pub async fn send_request_bytes_with_first_token_filter(
        &self,
        cfg: &RequestConfig,
        body: impl Into<WireBody>,
        streaming: bool,
        first_token_filter: impl FnMut(i64, &SseMessage) -> bool,
    ) -> RequestRecord {
        let mut first_token_filter = SynchronousSseMessageFilter::new(first_token_filter);
        self.send_body(
            cfg,
            Method::POST,
            body,
            streaming,
            &mut first_token_filter,
            None,
        )
        .await
    }

    /// Send serialized JSON into caller-owned capture state that survives cancellation.
    pub async fn send_request_bytes_into(
        &self,
        cfg: &RequestConfig,
        body: impl Into<WireBody>,
        streaming: bool,
        record: &mut RequestRecord,
    ) {
        self.send_request_bytes_into_with_start(cfg, body, streaming, None, record)
            .await;
    }

    /// Send into caller-owned capture state with an authoritative start.
    ///
    /// Polling submission keeps the start the caller already reported to the
    /// observer, so the aggregate's exported `start_perf_ns` matches it.
    pub async fn send_request_bytes_into_with_start(
        &self,
        cfg: &RequestConfig,
        body: impl Into<WireBody>,
        streaming: bool,
        start_ns_override: Option<i64>,
        record: &mut RequestRecord,
    ) {
        let mut filter = SynchronousSseMessageFilter::new(|_: i64, _: &SseMessage| true);
        self.send_body_with_redirects_into(
            cfg,
            Method::POST,
            body,
            streaming,
            &mut filter,
            None,
            RedirectMode::SameOrigin,
            start_ns_override,
            record,
        )
        .await;
        self.normalize_oracle_timeout(record);
    }

    /// Fetch into caller-owned capture state under the selected redirect authority.
    pub async fn get_into(
        &self,
        cfg: &RequestConfig,
        follow_redirects: bool,
        record: &mut RequestRecord,
    ) {
        let mut filter = SynchronousSseMessageFilter::new(|_: i64, _: &SseMessage| true);
        self.send_body_with_redirects_into(
            cfg,
            Method::GET,
            Bytes::new(),
            false,
            &mut filter,
            None,
            if follow_redirects {
                RedirectMode::SameOrigin
            } else {
                RedirectMode::None
            },
            None,
            record,
        )
        .await;
    }

    /// Send serialized JSON while awaiting a backpressured SSE response filter.
    pub async fn send_request_bytes_with_sse_filter(
        &self,
        cfg: &RequestConfig,
        body: impl Into<WireBody>,
        streaming: bool,
        first_token_filter: &mut impl SseMessageFilter,
    ) -> RequestRecord {
        self.send_body(cfg, Method::POST, body, streaming, first_token_filter, None)
            .await
    }

    /// Send serialized JSON through an SSE filter without redirect replay.
    /// Control-plane callers that promise one request use this explicit policy;
    /// ordinary inference dispatch retains its existing redirect behavior.
    pub async fn send_request_bytes_with_sse_filter_without_redirects(
        &self,
        cfg: &RequestConfig,
        body: impl Into<WireBody>,
        streaming: bool,
        filter: &mut impl SseMessageFilter,
    ) -> RequestRecord {
        self.send_body_with_redirects(
            cfg,
            Method::POST,
            body,
            streaming,
            filter,
            None,
            RedirectMode::None,
        )
        .await
    }

    /// Dispatch a request whose endpoint URL and authored headers were parsed
    /// during request preparation. `authored` is the endpoint and per-turn
    /// header dict; the transport composes the rest with the same composer as
    /// every other entrypoint.
    pub async fn send_prepared_request_bytes_with_first_token_filter(
        &self,
        cfg: &RequestConfig,
        url: &url::Url,
        authored: &HeaderDict,
        body: impl Into<WireBody>,
        streaming: bool,
        first_token_filter: impl FnMut(i64, &SseMessage) -> bool,
    ) -> RequestRecord {
        let mut first_token_filter = SynchronousSseMessageFilter::new(first_token_filter);
        let body = body.into();
        let headers = match self
            .header_policy
            .compose(cfg, authored, streaming, body.len())
        {
            Ok(headers) => headers,
            Err(error) => return request_error(self.clock.now_ns(), self.clock.now_ns(), error),
        };
        self.send_body(
            cfg,
            Method::POST,
            body,
            streaming,
            &mut first_token_filter,
            Some((url, &headers)),
        )
        .await
    }

    /// GET an already-composed URL without dispatch query re-encoding.
    ///
    /// Readiness constructs its URL with `urlsplit`/`urlunsplit` semantics and
    /// must keep the raw base query on the wire. Header composition, signing,
    /// redirect policy and connection reuse remain the ordinary GET policy.
    pub async fn get_prepared(
        &self,
        cfg: &RequestConfig,
        url: &url::Url,
        authored: &HeaderDict,
    ) -> RequestRecord {
        let headers = match self.header_policy.compose(cfg, authored, false, 0) {
            Ok(headers) => headers,
            Err(error) => return request_error(self.clock.now_ns(), self.clock.now_ns(), error),
        };
        let mut first_token_filter =
            SynchronousSseMessageFilter::new(|_: i64, _: &SseMessage| true);
        self.send_body_with_redirects(
            cfg,
            Method::GET,
            Bytes::new(),
            false,
            &mut first_token_filter,
            Some((url, &headers)),
            RedirectMode::SameOrigin,
        )
        .await
    }

    /// Dispatch a prepared URL/header pair through a backpressured SSE filter.
    pub async fn send_prepared_request_bytes_with_sse_filter(
        &self,
        cfg: &RequestConfig,
        prepared: (&url::Url, &HeaderDict),
        body: impl Into<WireBody>,
        streaming: bool,
        first_token_filter: &mut impl SseMessageFilter,
        record: &mut RequestRecord,
    ) {
        let (url, authored) = prepared;
        let body = body.into();
        let headers = match self
            .header_policy
            .compose(cfg, authored, streaming, body.len())
        {
            Ok(headers) => headers,
            Err(error) => {
                // Preserve the start the caller already reported to the
                // observer; a fresh sample here would diverge from it.
                *record = request_error(record.start_ns, self.clock.now_ns(), error);
                return;
            }
        };
        self.send_body_with_redirects_into(
            cfg,
            Method::POST,
            body,
            streaming,
            first_token_filter,
            Some((url, &headers)),
            RedirectMode::SameOrigin,
            Some(record.start_ns),
            record,
        )
        .await;
        self.normalize_oracle_timeout(record);
    }

    /// Send a non-streaming GET request through the same Clock-injected client
    /// and connection pool. This is intended for control-plane inputs such as
    /// public benchmark datasets; inference dispatch remains [`send_request`](Self::send_request).
    pub async fn get(&self, cfg: &RequestConfig) -> RequestRecord {
        self.get_with_redirects(cfg, RedirectMode::SameOrigin).await
    }

    /// Fetch public dataset bytes with a scoped credential-stripping redirect policy.
    ///
    /// Only an empty-body GET from an HTTPS source (or exact HTTP loopback
    /// for local downloads/tests) may cross origins. The first foreign hop
    /// drops every request header permanently, including custom credentials.
    pub async fn get_dataset(&self, cfg: &RequestConfig) -> RequestRecord {
        self.dataset_request_with_redirects(cfg, Method::GET).await
    }

    /// Read dataset representation metadata through the same redirect,
    /// credential, proxy, timeout, and connection policy as [`Self::get_dataset`].
    pub async fn head_dataset(&self, cfg: &RequestConfig) -> RequestRecord {
        self.dataset_request_with_redirects(cfg, Method::HEAD).await
    }

    async fn dataset_request_with_redirects(
        &self,
        cfg: &RequestConfig,
        method: Method,
    ) -> RequestRecord {
        let mut first_token_filter =
            SynchronousSseMessageFilter::new(|_: i64, _: &SseMessage| true);
        self.send_body_with_redirects(
            cfg,
            method,
            Bytes::new(),
            false,
            &mut first_token_filter,
            None,
            dataset_download_redirect_mode(&cfg.url),
        )
        .await
    }

    /// Identify the endpoint-scoped policy that refuses a server-chosen origin.
    /// The configured total request timeout, if any.
    ///
    /// The video content download bounds its whole redirect chain with one
    /// budget, matching the oracle's single `asyncio.timeout(total)` around
    /// every hop; a per-hop budget would let a chain run a multiple of it.
    pub(crate) fn total_timeout_ns(&self) -> Option<i64> {
        positive_timeout(self.client_cfg.total_timeout_ns)
    }

    pub(crate) fn foreign_content_download_refusal(&self) -> Option<&'static str> {
        if self.client_cfg.prepared_tls.is_some() {
            Some("prepared TLS policy (custom trust or client identity)")
        } else if self.client_cfg.uds_path.is_some() {
            Some("Unix-socket routing")
        } else if self
            .client_cfg
            .proxy
            .as_ref()
            .is_some_and(|proxy| proxy.auth_header.is_some())
        {
            Some("authenticated proxy policy")
        } else {
            // Disabled TLS verification is NOT a refusal: the oracle honors
            // `AIPERF_HTTP_SSL_VERIFY=false` on a foreign hop, so a foreign
            // content download inherits the configured verification policy
            // (oracle parity).
            None
        }
    }

    /// Send one GET without replaying it at any redirected URL.
    pub async fn get_without_redirects(&self, cfg: &RequestConfig) -> RequestRecord {
        self.get_with_redirects(cfg, RedirectMode::None).await
    }

    /// Send one GET without following redirects and return the server-selected
    /// `Location` value, if the response carried one.
    ///
    /// The record is redacted exactly as [`Self::get_without_redirects`] does,
    /// so the target never reaches exported headers; the caller receives it
    /// out-of-band and owns the decision to follow it.
    pub(crate) async fn get_capturing_redirect_into(
        &self,
        cfg: &RequestConfig,
        record: &mut RequestRecord,
    ) -> Option<String> {
        let mut filter = SynchronousSseMessageFilter::new(|_: i64, _: &SseMessage| true);
        self.send_body_with_redirects_into(
            cfg,
            Method::GET,
            Bytes::new(),
            false,
            &mut filter,
            None,
            RedirectMode::Capture,
            // This capture path does not own a caller-supplied start; the
            // redirect-following send takes its own.
            None,
            record,
        )
        .await
    }

    /// Fetch a metrics/probe endpoint, following redirects across origins.
    ///
    /// The aiohttp oracle follows redirects by default on its server-metrics
    /// and DCGM probe GETs, so a metrics URL that answers 302 to another
    /// origin is reachable there and must be here. The one documented
    /// divergence: the first foreign hop drops every request header
    /// (Authorization, authored auth headers, and anything else), where
    /// aiohttp strips only its own authorization handling — header provenance
    /// is not retained after composition, so clearing the map is the honest
    /// bound. Hop count stays bounded by MAX_REDIRECTS.
    ///
    /// A URL carrying userinfo derives `Authorization: Basic …` exactly as
    /// aiohttp does (`ClientRequest.update_host` → `BasicAuth`), so a
    /// protected `/metrics` endpoint authenticates instead of answering 401.
    /// The derivation is the same [`crate::transport_sdk::url_auth`] pipeline
    /// the inference binding uses, and a credential the oracle would refuse
    /// pre-wire (a colon in the login, or a character outside latin-1) fails
    /// the scrape with that diagnostic rather than sending a malformed header.
    pub async fn get_metrics(&self, cfg: &RequestConfig) -> RequestRecord {
        let start_ns = self.clock.now_ns();
        let authorization = match crate::transport_sdk::url_auth::raw_url_userinfo_basic(&cfg.url) {
            Ok(authorization) => authorization,
            Err(error) => return request_error(start_ns, self.clock.now_ns(), error),
        };
        let Some(authorization) = authorization else {
            return self.get_with_redirects(cfg, RedirectMode::Metrics).await;
        };
        // The URL userinfo wins over an authored header, matching aiohttp's
        // `update_auth` running after `update_headers`. Register the derived
        // value as secret provenance so every redaction path covers it.
        let mut cfg = cfg.clone();
        cfg.headers
            .insert("Authorization".to_owned(), authorization.clone());
        cfg.secret_values =
            cfg.secret_values
                .union(&crate::model::exchange::redact::SecretValues::new([
                    authorization,
                ]));
        self.get_with_redirects(&cfg, RedirectMode::Metrics).await
    }

    async fn get_with_redirects(&self, cfg: &RequestConfig, mode: RedirectMode) -> RequestRecord {
        let mut first_token_filter =
            SynchronousSseMessageFilter::new(|_: i64, _: &SseMessage| true);
        self.send_body_with_redirects(
            cfg,
            Method::GET,
            Bytes::new(),
            false,
            &mut first_token_filter,
            None,
            mode,
        )
        .await
    }

    async fn send_body(
        &self,
        cfg: &RequestConfig,
        method: Method,
        body: impl Into<WireBody>,
        streaming: bool,
        first_token_filter: &mut impl SseMessageFilter,
        prepared: Option<(&url::Url, &WireHeaders)>,
    ) -> RequestRecord {
        let record = self
            .send_body_with_redirects(
                cfg,
                method,
                body,
                streaming,
                first_token_filter,
                prepared,
                RedirectMode::SameOrigin,
            )
            .await;
        self.with_oracle_timeout_text(record)
    }

    /// Export an expired total deadline the way the oracle's inference record
    /// does: `TimeoutError()` with the producer's cancellation cause retained
    /// (see [`expired_total_deadline`]).
    ///
    /// Applied only at [`Self::send_body`], the exit shared by every inference
    /// dispatch entry point. The control-plane entries (`get*` and the
    /// without-redirects POST) return from `send_body_with_redirects`
    /// directly, so callers that surface the transport message to users keep
    /// the descriptive budget text; the role is decided by which entry point
    /// ran, not by the HTTP method (a redirected POST is rewritten to GET
    /// mid-chain).
    fn with_oracle_timeout_text(&self, mut record: RequestRecord) -> RequestRecord {
        self.normalize_oracle_timeout(&mut record);
        record
    }

    fn normalize_oracle_timeout(&self, record: &mut RequestRecord) {
        if positive_timeout(self.client_cfg.total_timeout_ns).is_some()
            && let Some(error) = record.error.take()
        {
            record.error = Some(
                if error.kind == crate::model::exchange::measure::ErrorKind::Timeout
                    && !is_read_idle_timeout(&error)
                {
                    expired_total_deadline(error)
                } else {
                    error
                },
            );
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_body_with_redirects(
        &self,
        cfg: &RequestConfig,
        method: Method,
        body: impl Into<WireBody>,
        streaming: bool,
        first_token_filter: &mut impl SseMessageFilter,
        prepared: Option<(&url::Url, &WireHeaders)>,
        mode: RedirectMode,
    ) -> RequestRecord {
        let mut record = RequestRecord::started(self.clock.now_ns());
        self.send_body_with_redirects_into(
            cfg,
            method,
            body,
            streaming,
            first_token_filter,
            prepared,
            mode,
            None,
            &mut record,
        )
        .await;
        record
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_body_with_redirects_into(
        &self,
        cfg: &RequestConfig,
        method: Method,
        body: impl Into<WireBody>,
        streaming: bool,
        first_token_filter: &mut impl SseMessageFilter,
        prepared: Option<(&url::Url, &WireHeaders)>,
        mode: RedirectMode,
        start_ns_override: Option<i64>,
        record: &mut RequestRecord,
    ) -> Option<String> {
        let body = body.into();
        // One authoritative start for the logical request: the caller may own
        // it (the endpoint-dispatch path reports the same value to the
        // observer), otherwise the wire samples it here. Redirect hops reuse
        // this value.
        let start_ns = start_ns_override.unwrap_or_else(|| self.clock.now_ns());
        // Observe the captured client HTTP-start boundary exactly once per
        // logical request, before any hop is sent. This is the shared entry
        // point for every filtered facade method, so a filter that overrides
        // the hook cannot receive frames without a start.
        if let Some(on_transport_start) = first_token_filter.on_transport_start() {
            on_transport_start(start_ns);
        }
        // The prepared plan is borrowed rather than copied: a redirect is the
        // only reason to duplicate it, so the common no-redirect request never
        // allocates a second header vector or URL. Header composition is
        // attempted first, preserving the original error precedence.
        let (prepared_url, prepared_headers) = match prepared {
            Some((url, headers)) => (Some(url), Some(headers)),
            None => (None, None),
        };
        let mut headers: Cow<'_, WireHeaders> = match prepared_headers {
            Some(headers) => Cow::Borrowed(headers),
            None => {
                let mut headers = match self.unprepared_headers(cfg, streaming, mode, body.len()) {
                    Ok(headers) => headers,
                    Err(error) => {
                        *record = request_error(start_ns, self.clock.now_ns(), error);
                        return None;
                    }
                };
                if mode == RedirectMode::DatasetDownload {
                    for (name, value) in headers.iter_mut() {
                        if cfg
                            .headers
                            .keys()
                            .any(|authored| authored.eq_ignore_ascii_case(name.as_str()))
                            || self.header_policy.session_header.as_deref().is_some_and(
                                |configured| configured.eq_ignore_ascii_case(name.as_str()),
                            )
                        {
                            value.set_sensitive(true);
                        }
                    }
                }
                Cow::Owned(headers)
            }
        };
        let mut url: Cow<'_, url::Url> = match prepared_url {
            Some(url) => Cow::Borrowed(url),
            None => {
                // The builder returns the parsed URL directly: serializing it
                // here only to parse the identical text again would duplicate
                // the whole construction on every unprepared request.
                match build_url_parsed(&cfg.url, "", &cfg.params) {
                    Ok(url) => Cow::Owned(url),
                    Err(error) => {
                        *record = request_error(
                            start_ns,
                            self.clock.now_ns(),
                            ErrorDetails::other(format!(
                                "bad url {}: {error}",
                                redact_url(&cfg.url)
                            ))
                            .caused_by("url::ParseError", error),
                        );
                        return None;
                    }
                }
            }
        };
        let mut original_origin = None;
        let mut method = method;
        let mut body = body;
        let mut has_changed_to_get = false;
        let deadline_ns = positive_timeout(self.client_cfg.total_timeout_ns)
            .map(|timeout| start_ns.saturating_add(timeout));
        let mut request_deadline_ns = None;
        let mut redirects = 0;
        let mut headers_stripped = false;
        loop {
            let redirect_context = (mode != RedirectMode::None && mode != RedirectMode::Capture)
                .then_some(RedirectContext {
                    mode,
                    redirects,
                    original_origin: original_origin.as_ref(),
                    headers_stripped,
                });
            let dataset_replay_headers =
                (mode == RedirectMode::DatasetDownload).then(|| headers.clone());
            self.send_body_once(
                cfg,
                method.clone(),
                &url,
                &headers,
                body.clone(),
                streaming,
                first_token_filter,
                start_ns,
                deadline_ns,
                &mut request_deadline_ns,
                redirect_context,
                record,
            )
            .await;
            let status = record.status.filter(|status| (300..400).contains(status))?;
            let location = record.response_headers.get("location")?;
            // Non-followable 3xx statuses are terminal too; never export a
            // server-selected Location (which may contain a query secret).
            if !matches!(status, 301 | 302 | 303 | 307 | 308) {
                *record = redacted_redirect(std::mem::take(record));
                return None;
            }
            // A timeout, cancellation, or body-limit error after the 3xx
            // headers must never turn into another request.
            if !record.error.as_ref().is_some_and(|error| {
                error.kind == crate::model::exchange::measure::ErrorKind::Http
                    && error.code == Some(status)
            }) {
                *record = redacted_redirect(std::mem::take(record));
                return None;
            }
            if mode == RedirectMode::None
                || mode == RedirectMode::Capture
                || cfg.cancel_after_ns.is_some()
            {
                // Capture hands the target to the caller out-of-band; the
                // record is redacted exactly as the no-follow arm does, so a
                // presigned URL never reaches exported response headers.
                let captured = (mode == RedirectMode::Capture).then(|| location.clone());
                *record = redacted_redirect(std::mem::take(record));
                return captured;
            }
            let mut replay_headers = match prepared_headers {
                Some(prepared_headers) => (*prepared_headers).clone(),
                None if mode == RedirectMode::DatasetDownload => {
                    let Some(headers) = dataset_replay_headers else {
                        *record = refused_redirect(
                            std::mem::take(record),
                            status,
                            "dataset redirect headers unavailable",
                        );
                        return None;
                    };
                    headers.into_owned()
                }
                None => match self.unprepared_headers(cfg, streaming, mode, body.len()) {
                    Ok(headers) => headers,
                    Err(_) => {
                        *record = refused_redirect(
                            std::mem::take(record),
                            status,
                            "redirect headers invalid",
                        );
                        return None;
                    }
                },
            };
            // A same-origin hop replays every request header, credentials
            // included, like the aiohttp oracle (`allow_redirects=True` keeps
            // session headers while the origin is unchanged): the authority is
            // the one the caller already trusted with these credentials. A
            // cross-origin target is refused below, so no credential reaches a
            // server-selected authority. A signed request never follows, also
            // like the oracle (`endpoint_auth.py` passes
            // `allow_redirects=False` whenever a request signer is set).
            if mode == RedirectMode::SameOrigin && cfg.sigv4.is_some() {
                *record = redacted_redirect(std::mem::take(record));
                return None;
            }
            redirects += 1;
            if redirects >= MAX_REDIRECTS {
                *record =
                    refused_redirect(std::mem::take(record), status, "redirect limit exceeded");
                return None;
            }
            let next = match url.join(location) {
                Ok(next) => next,
                Err(_) => {
                    *record = refused_redirect(
                        std::mem::take(record),
                        status,
                        "invalid redirect location",
                    );
                    return None;
                }
            };
            let original_origin = original_origin.get_or_insert_with(|| url.origin());
            if !matches!(next.scheme(), "http" | "https")
                || redirect_userinfo_is_refused(mode, location, &url, &next)
                || match mode {
                    RedirectMode::SameOrigin => next.origin() != *original_origin,
                    // apply_sigv4 signs per hop on the current URL, so after
                    // the foreign-hop header strip a signed request would
                    // acquire a fresh Authorization headed to a server-selected
                    // authority; refuse the follow instead (the dataset arm's
                    // guard). Prepared TLS, disabled verification and UDS
                    // policies are endpoint-scoped: a foreign hop must not
                    // present its client identity, weaken verification, or
                    // route a new authority through the original socket.
                    // Same-origin unsigned metrics GETs remain followable.
                    RedirectMode::Metrics => {
                        cfg.sigv4.is_some()
                            || (self.metrics_policy_is_endpoint_scoped()
                                && next.origin() != *original_origin)
                    }
                    RedirectMode::DatasetDownload => {
                        !self.dataset_redirect_allowed(cfg, &url, &next)
                    }
                    RedirectMode::None => true,
                    // Unreachable: the capture arm returns before this match.
                    RedirectMode::Capture => true,
                }
            {
                *record = refused_redirect(
                    std::mem::take(record),
                    status,
                    match mode {
                        RedirectMode::SameOrigin => {
                            "redirect outside the original HTTP origin refused"
                        }
                        RedirectMode::Metrics => "metrics redirect target refused",
                        _ => "dataset redirect target refused",
                    },
                );
                return None;
            }
            if matches!(mode, RedirectMode::DatasetDownload | RedirectMode::Metrics)
                && next.origin() != url.origin()
            {
                headers_stripped = true;
            }
            if headers_stripped {
                // Header provenance is not retained after composition. Once a
                // hop has left the original authority, clear the entire map on
                // that hop and every later one, same-origin or not, so even an
                // unknown caller-defined credential cannot reach a
                // server-selected authority or reappear later.
                replay_headers.clear();
                if mode == RedirectMode::DatasetDownload {
                    // A byte range and the content coding are the exceptions:
                    // both carry no credential and both are origin-independent.
                    // A dataset resolve endpoint answers `302` to a CDN on
                    // another host, so dropping the caller's `Range` would
                    // silently turn a bounded prefix read into a whole-object
                    // download, and dropping the coding would make the opt-in
                    // apply only to the resolve hop. Both are re-derived from
                    // the authored config and the lane opt-in on EVERY hop after
                    // the strip rather than captured from the set just cleared:
                    // a capture would drop the coding on a second foreign hop
                    // while keeping the range, and restoring on foreign hops
                    // only would drop both on a CDN's own same-origin redirect.
                    // Neither can carry a credential: the range is
                    // origin-independent, and the coding is constrained to
                    // `gzip`/`identity`.
                    for (name, value) in cfg.headers.iter() {
                        if name.eq_ignore_ascii_case("range")
                            && let (Ok(name), Ok(value)) =
                                (WireName::parse(name), header_value(value, "Range"))
                        {
                            replay_headers.insert(name, value);
                        }
                    }
                    if let Some((name, value)) = self.dataset_accept_encoding_header(cfg) {
                        replay_headers.insert(name, value);
                    }
                }
            }
            if status == 303 || ((status == 301 || status == 302) && method == Method::POST) {
                method = Method::GET;
                body = Bytes::new().into();
                has_changed_to_get = true;
            }
            if has_changed_to_get {
                replay_headers.remove(&http::header::CONTENT_TYPE);
                replay_headers.remove(&http::header::CONTENT_LENGTH);
                replay_headers.remove(&http::header::TRANSFER_ENCODING);
            }
            headers = Cow::Owned(replay_headers);
            url = Cow::Owned(next);
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn send_body_once(
        &self,
        cfg: &RequestConfig,
        method: Method,
        url: &url::Url,
        headers: &WireHeaders,
        body: impl Into<WireBody>,
        streaming: bool,
        first_token_filter: &mut impl SseMessageFilter,
        start_ns: i64,
        deadline_ns: Option<i64>,
        request_deadline_ns: &mut Option<i64>,
        redirect_context: Option<RedirectContext<'_>>,
        record: &mut RequestRecord,
    ) {
        let body = body.into();
        // A request that bypasses the ambient proxy must not apply an ambient
        // decision or its prepared-origin gate; the oracle dials such hops with
        // `trust_env=False`. An explicitly authored
        // `endpoint.proxy` is preserved (see `connection_config_for`).
        if let Err(error) = self.ambient_proxy_gate(cfg, url) {
            *record = request_error(start_ns, self.clock.now_ns(), error);
            return;
        }
        *record = RequestRecord {
            secret_values: cfg.secret_values.clone(),
            request_headers: self.artifact_request_headers(headers, &cfg.secret_values),
            ..RequestRecord::started(start_ns)
        };
        // Signing is the only step that changes the header set. An unsigned
        // request borrows the caller's plan unchanged, so the common path never
        // copies it; a signed one owns the copy the signer mutates.
        let mut signed;
        let headers = if cfg.sigv4.is_some() {
            signed = (*headers).clone();
            if let Err(error) = self
                .apply_sigv4(cfg, &method, url, &mut signed, &body)
                .await
            {
                record.error = Some(error);
                record.end_ns = Some(self.clock.now_ns());
                return;
            }
            // The projection above captured the unsigned plan; signing changed
            // the header set, so rebuild it for the captured record.
            record.request_headers = self.artifact_request_headers(&signed, &cfg.secret_values);
            &signed
        } else {
            headers
        };
        let body_len = body.len();
        let connection_config = match self.connection_config_for(cfg, url) {
            Ok(config) => config,
            Err(error) => {
                *record = request_error(start_ns, self.clock.now_ns(), error);
                return;
            }
        };
        // An ambient-proxy transport (dataset download, or a media/metrics lane
        // under `AIPERF_HTTP_TRUST_ENV`) resolves its proxy per hop, and the
        // pool keys by origin rather than by proxy route. A direct decision has
        // no route identity to confuse, so its connection may be pooled; a
        // proxied one must not borrow a socket established under an earlier
        // route. Consequently every ambient-proxied request, including each
        // periodic server-metrics or DCGM scrape, opens a fresh proxy
        // connection and `CONNECT` tunnel, and that setup is inside its
        // reported latency (the trace's send start below precedes connection
        // creation).
        // A foreign content-download hop (`bypass_ambient_proxy`) stays
        // one-shot for the same reason: it is a server-chosen destination.
        let reuse = if cfg.bypass_ambient_proxy {
            ConnectionReuseStrategy::Never
        } else if self.client_cfg.proxy_from_env {
            if connection_config
                .as_ref()
                .is_some_and(|config| config.proxy.is_none())
            {
                ConnectionReuseStrategy::Pooled
            } else {
                ConnectionReuseStrategy::Never
            }
        } else {
            cfg.reuse
        };
        let corr = cfg.correlation_id.as_deref();
        let total_timeout_ns = positive_timeout(self.client_cfg.total_timeout_ns);

        let trace = TraceData {
            // Request timing includes pool queueing and connection creation.
            request_send_start_ns: Some(self.clock.now_ns()),
            ..TraceData::default()
        };
        let mut retained = RetainedDispatchTrace { record, trace };
        let RetainedDispatchTrace { record, trace } = &mut retained;
        let send_completion = Rc::new(SendCompletion::new());
        let completion_for_dispatch = send_completion.clone();
        let completion_for_record = send_completion.clone();

        let dispatch = async {
            let acquire_remaining_ns = remaining_timeout(deadline_ns, self.clock.now_ns())?;
            let acquire_remaining_ns = if request_deadline_ns.is_some() {
                minimum_timeout(
                    acquire_remaining_ns,
                    remaining_timeout(*request_deadline_ns, self.clock.now_ns())?,
                )
            } else {
                acquire_remaining_ns
            };
            // `connect_timeout_ns` bounds each *trial* inside the connection
            // manager's retry loop; the outer acquisition cap must therefore
            // cover every trial plus the linear backoff between them, or a
            // single-trial cap would short-circuit the retries. With the
            // default zero retries this budget collapses back to
            // `connect_timeout_ns`, leaving established behavior unchanged.
            let connect_budget_ns = connect_acquire_budget_ns(&self.client_cfg);
            let acquire_timeout_ns = minimum_timeout(connect_budget_ns, acquire_remaining_ns);
            let acquire_phase = acquisition_timeout_phase(connect_budget_ns, acquire_remaining_ns);
            let mut lease = with_timeout(
                self.clock.clone(),
                acquire_timeout_ns,
                self.connections.acquire(
                    url,
                    connection_config.as_ref().unwrap_or(&self.client_cfg),
                    self.clock.clone(),
                    reuse,
                    corr,
                    trace,
                ),
                || {
                    ErrorDetails::timeout_after(
                        acquire_phase,
                        acquire_timeout_ns.unwrap_or_default(),
                    )
                },
            )
            .await?;
            let remaining_ns = remaining_timeout(deadline_ns, self.clock.now_ns())?;
            // Start the send/response budget after the first acquisition, then
            // keep it across every redirect and intervening reacquisition.
            let request_remaining_ns = match positive_timeout(self.client_cfg.request_timeout_ns) {
                Some(timeout) => {
                    let now_ns = self.clock.now_ns();
                    let deadline_ns =
                        request_deadline_ns.get_or_insert_with(|| now_ns.saturating_add(timeout));
                    remaining_timeout(Some(*deadline_ns), now_ns)?
                }
                None => None,
            };
            let dispatch_timeout_ns = minimum_timeout(request_remaining_ns, remaining_ns);
            let res = self
                .client
                .dispatch_with_method_and_completion_timeout(
                    method,
                    lease.sender_mut(),
                    url,
                    headers,
                    body,
                    streaming,
                    cfg.stream_framing,
                    trace,
                    record,
                    first_token_filter,
                    body_len,
                    completion_for_dispatch,
                    dispatch_timeout_ns,
                    cfg.max_response_body_bytes,
                    |status, response_headers| {
                        self.can_skip_redirect_body(
                            cfg,
                            url,
                            headers,
                            status,
                            response_headers,
                            redirect_context,
                        )
                    },
                )
                .await;
            // A successful fully-drained response makes an HTTP/1 lease reusable.
            // A non-2xx response whose body was fully drained is equally clean
            // (`reusable_connection`), so it is pooled too rather than forcing a
            // reconnect per 4xx/5xx. The lease itself owns cleanup, so
            // cancellation/error paths cannot leak pool capacity.
            if res.is_ok() || record.reusable_connection {
                let keep = !self.client_cfg.force_close
                    && match reuse {
                        ConnectionReuseStrategy::StickyUserSessions => !cfg.is_final_turn,
                        _ => true,
                    };
                if keep {
                    lease.mark_reusable();
                } else if let (ConnectionReuseStrategy::StickyUserSessions, Some(c)) = (reuse, corr)
                {
                    self.connections.release_session(c);
                }
            } else if let (ConnectionReuseStrategy::StickyUserSessions, Some(c)) = (reuse, corr) {
                self.connections.release_session(c);
            }
            res
        };

        let result = match cfg.cancel_after_ns {
            Some(cancel_after) => {
                // The oracle waits `timeout.total or
                // REQUEST_CANCELLATION_SEND_TIMEOUT` for the body to be sent.
                let send_timeout_ns = cancellation_send_timeout_ns(
                    total_timeout_ns,
                    self.client_cfg.request_cancellation_send_timeout_ns,
                );
                match race_cancel_after_send(
                    self.clock.clone(),
                    cancel_after,
                    send_timeout_ns,
                    send_completion,
                    dispatch,
                )
                .await
                {
                    // A timeout that elapsed before the body was fully sent is a
                    // send-phase stall, which the oracle reports as
                    // `RequestSendTimeout` rather than a response timeout.
                    SendCancelOutcome::Completed(Err(e))
                        if is_send_phase_stall(&e, completion_for_record.sent_ns()) =>
                    {
                        Err(ErrorDetails::send_timeout())
                    }
                    SendCancelOutcome::Completed(res) => res,
                    SendCancelOutcome::SendTimedOut => Err(ErrorDetails::send_timeout()),
                    SendCancelOutcome::Cancelled => {
                        let now = self.clock.now_ns();
                        record.cancellation_ns = Some(now);
                        if let Some(sent_ns) = completion_for_record.sent_ns()
                            && trace.request_send_end_ns.is_none()
                        {
                            trace.request_send_end_ns = Some(sent_ns);
                            trace.request_headers_sent_ns = completion_for_record.headers_ns();
                            trace.request_bytes_total = body_len as u64;
                            trace.request_chunks_count = 1;
                            if self.client_cfg.collect_trace_chunks {
                                trace.request_chunks.push((sent_ns, body_len as u64));
                            }
                        }
                        if let (ConnectionReuseStrategy::StickyUserSessions, Some(c)) =
                            (reuse, corr)
                        {
                            self.connections.release_session(c);
                        }
                        Err(ErrorDetails::cancelled(format!(
                            "Request cancelled {:.3}s after being sent",
                            cancel_after as f64 / 1_000_000_000.0,
                        )))
                    }
                }
            }
            None => dispatch.await,
        };

        if let Err(mut e) = result {
            // Each timer labels its own armed budget. A bare peer timeout
            // carries no evidence that the whole-request total fired, so never
            // manufacture the total's budget here.
            if e.kind == crate::model::exchange::measure::ErrorKind::Timeout {
                // The oracle's `from_exception` always names the raised class
                // first, so every timeout carries a chain head.
                e = ensure_chain_head(e);
            }
            if matches!(
                e.kind,
                crate::model::exchange::measure::ErrorKind::Timeout
                    | crate::model::exchange::measure::ErrorKind::SendTimeout
            ) && let (ConnectionReuseStrategy::StickyUserSessions, Some(c)) = (reuse, corr)
            {
                self.connections.release_session(c);
            }
            trace.error_timestamp_ns = Some(self.clock.now_ns());
            record.error = Some(e.redact_secrets(&record.secret_values));
        }
        record.end_ns = Some(self.clock.now_ns());
    }

    async fn apply_sigv4(
        &self,
        cfg: &RequestConfig,
        method: &Method,
        url: &url::Url,
        headers: &mut WireHeaders,
        body: &WireBody,
    ) -> Result<(), ErrorDetails> {
        // Signing is authored intent only: there is no automatic SageMaker
        // host recognizer, so an unsigned request
        // configuration never signs — not even against a SageMaker-shaped
        // host.
        let Some(signing) = cfg.sigv4.as_ref() else {
            return Ok(());
        };
        validate_signed_request_url(url)?;
        let profile = signing.aws_profile();
        // The SDK-region scope fallback is removed: the signing scope
        // comes from authored intent alone.
        let scope = signing
            .resolve_scope()
            .map_err(|error| ErrorDetails::other(error.to_string()))?;
        // The freshness check reads the clock before a possibly slow
        // credential refresh; the signature's own timestamp is stamped after,
        // matching the oracle, whose sign() resolves frozen credentials first
        // and lets `add_auth` stamp the request once they are in hand.
        let freshness_time = self.sigv4_signing_time()?;
        let credentials = match self.sigv4_credentials.as_ref() {
            Some(credentials) => credentials.clone(),
            None => {
                let cell = self
                    .sigv4_profile_cell(profile)
                    .await
                    .map_err(|error| ErrorDetails::other(error.to_string()))?;
                self.sigv4_chain_credentials(&cell, profile, freshness_time)
                    .await?
            }
        };
        let signing_time = self.sigv4_signing_time()?;
        let body = body.clone().into_contiguous();
        sign_sigv4_request(
            method,
            url,
            headers,
            &body,
            &scope,
            &credentials,
            signing_time,
        )
        .map_err(|error| ErrorDetails::other(error.to_string()))
    }

    /// The default chain's profile cell, or a profile-scoped one, loading the
    /// AWS SDK configuration on first use.
    ///
    /// Each named profile gets its own lazily loaded AWS SDK configuration so
    /// profile credentials never mix with the default chain. The per-profile cell map is borrowed only for the synchronous
    /// get-or-insert; the load future runs after the borrow is released.
    async fn sigv4_profile_cell(
        &self,
        profile: Option<&str>,
    ) -> Result<Rc<SigV4ProfileCell>, SigV4Error> {
        match profile {
            None => Ok(self
                .sigv4_runtime
                .get_or_try_init(|| self.sigv4_new_profile_cell(None))
                .await?
                .clone()),
            Some(profile) => {
                let cell = {
                    let mut cells = self.sigv4_runtime_by_profile.borrow_mut();
                    cells
                        .entry(profile.to_owned())
                        .or_insert_with(|| Rc::new(tokio::sync::OnceCell::new()))
                        .clone()
                };
                Ok(cell
                    .get_or_try_init(|| self.sigv4_new_profile_cell(Some(profile)))
                    .await?
                    .clone())
            }
        }
    }

    async fn sigv4_new_profile_cell(
        &self,
        profile: Option<&str>,
    ) -> Result<Rc<SigV4ProfileCell>, SigV4Error> {
        Ok(Rc::new(SigV4ProfileCell::new(
            self.sigv4_load_runtime(profile).await?,
        )))
    }

    /// The AWS SDK runtime-config load, overridable under the test seam.
    async fn sigv4_load_runtime(
        &self,
        profile: Option<&str>,
    ) -> Result<SigV4RuntimeConfig, SigV4Error> {
        #[cfg(test)]
        if let Some(loader) = self.sigv4_runtime_loader.borrow().as_ref() {
            return Ok(loader(profile));
        }
        load_sigv4_runtime_config(profile).await
    }

    /// Chain-resolved credentials for one profile cell, serving the cached
    /// pair while it stays fresh for `freshness_time` and refreshing through
    /// the provider once it enters the expiry skew — the oracle's per-`sign()`
    /// `get_frozen_credentials()` layer, which
    /// re-resolves only through the already-resolved provider. Without this
    /// cache every signed request re-walks the raw default chain, which for
    /// refreshable sources (STS/SSO/IMDS/ECS/credential_process) is blocking
    /// I/O per request.
    async fn sigv4_chain_credentials(
        &self,
        cell: &Rc<SigV4ProfileCell>,
        profile: Option<&str>,
        freshness_time: std::time::SystemTime,
    ) -> Result<SigV4Credentials, ErrorDetails> {
        // Validate the re-resolution interval before serving even a warm cache
        // entry: an invalid value fails closed on every signed request (the
        // oracle's startup settings load rejects it for the whole run), not
        // just on the first resolving sign.
        let interval =
            sigv4_reresolve_interval().map_err(|error| ErrorDetails::other(error.to_string()))?;
        loop {
            if let Some(cached) = cell.state.borrow().credentials.clone()
                && cached.ensure_fresh(freshness_time).is_ok()
            {
                return Ok(cached);
            }
            if cell.resolving.get() {
                // Park until the in-flight resolution completes, then re-read
                // the cache: one concurrency burst makes one provider call.
                // `enable` registers the waiter before the flag re-check, so a
                // resolution completing in between cannot strand this waiter.
                let notified = cell.resolve_notify.notified();
                tokio::pin!(notified);
                notified.as_mut().enable();
                if !cell.resolving.get() {
                    continue;
                }
                notified.await;
                continue;
            }
            let (provider, generation) = {
                let state = cell.state.borrow();
                (state.runtime.credentials_provider.clone(), state.generation)
            };
            let provider = provider
                .ok_or_else(|| ErrorDetails::other("AWS credential provider is unavailable"))?;
            cell.resolving.set(true);
            // The guard releases the slot and wakes parked signs even if this
            // future is dropped mid-await (a cancelled request must not strand
            // the cell's singleflight slot for the rest of the run).
            let _guard = SigV4ResolutionGuard { cell };
            let result = provider
                .provide_credentials()
                .await
                .map_err(|error| {
                    use aws_credential_types::provider::error::CredentialsError;
                    match &error {
                        CredentialsError::CredentialsNotLoaded(_) => {
                            ErrorDetails::other(NO_AWS_CREDENTIALS_MESSAGE)
                        }
                        _ => ErrorDetails::other("AWS credential provider failed"),
                    }
                })
                .and_then(|raw| {
                    SigV4Credentials::from_provider(raw)
                        .map_err(|error| ErrorDetails::other(error.to_string()))
                });
            drop(_guard);
            let credentials = result?;
            // A periodic re-resolution that swapped the chain while this
            // resolution was in flight owns the cell: the retired chain's
            // credentials are used for this signature but never cached over
            // the newer generation.
            let mut state = cell.state.borrow_mut();
            if state.generation == generation {
                state.credentials = Some(credentials.clone());
            }
            drop(state);
            self.ensure_sigv4_reresolve(cell, profile, interval);
            return Ok(credentials);
        }
    }

    /// Start the profile cell's periodic full re-resolution task on its first
    /// chain resolution — the oracle's second credential layer
    /// (`AIPERF_AWS_CREDENTIAL_RERESOLVE_INTERVAL`):
    /// on a fixed cadence, independent of request traffic, re-run the entire
    /// provider chain from scratch (a fresh AWS SDK configuration, so a fresh
    /// provider and file parse — never the old provider re-polled) and swap in
    /// the result. Expiry-based refresh alone never notices the credential
    /// *source* changing — a static key rotated in `~/.aws/credentials`, a
    /// re-issuing `credential_process` — so without this layer a long
    /// benchmark keeps signing with the rotated-out credential indefinitely.
    /// A failed re-resolution is non-fatal: the previous working credentials
    /// stay in place and the next attempt tries again. The interval arrives
    /// already validated by the caller: `sigv4_chain_credentials` reads it
    /// before serving any cache entry, so an invalid value fails closed on
    /// every signed request rather than only here.
    fn ensure_sigv4_reresolve(
        &self,
        cell: &Rc<SigV4ProfileCell>,
        profile: Option<&str>,
        interval: Option<i64>,
    ) {
        if cell.reresolve_started.get() {
            return;
        }
        cell.reresolve_started.set(true);
        let Some(interval_ns) = interval else {
            return;
        };
        let weak = Rc::downgrade(cell);
        let profile = profile.map(str::to_owned);
        let clock = self.clock.clone();
        #[cfg(test)]
        let loader_override = self.sigv4_runtime_loader.borrow().clone();
        // The whole engine runs inside a tokio LocalSet (the clock drivers and
        // worker runtimes all establish one), so the worker-local task spawns
        // locally and keeps the transport's Rc state off other threads. The
        // task parks on the injected clock and exits once the transport drops
        // the cell.
        tokio::task::spawn_local(async move {
            loop {
                clock.clone().sleep(interval_ns).await;
                let Some(cell) = weak.upgrade() else {
                    break;
                };
                #[cfg(test)]
                let runtime = match loader_override.as_ref() {
                    Some(loader) => Ok(loader(profile.as_deref())),
                    None => load_sigv4_runtime_config(profile.as_deref()).await,
                };
                #[cfg(not(test))]
                let runtime = load_sigv4_runtime_config(profile.as_deref()).await;
                // A load failure is non-fatal here for the same reason a
                // failed re-resolution is: the previous working credentials
                // stay in place and the next attempt tries again. (A missing
                // loader fails the first sign long before this task starts.)
                let Ok(runtime) = runtime else {
                    tracing::warn!(
                        "periodic AWS credential re-resolution could not load the SDK runtime; \
                         retaining the previous credentials"
                    );
                    continue;
                };
                let Some(provider) = runtime.credentials_provider.clone() else {
                    tracing::warn!(
                        "periodic AWS credential re-resolution found no credential provider; \
                         retaining the previous credentials"
                    );
                    continue;
                };
                match provider.provide_credentials().await {
                    Ok(raw) => match SigV4Credentials::from_provider(raw) {
                        Ok(credentials) => {
                            let mut state = cell.state.borrow_mut();
                            state.runtime = runtime;
                            state.credentials = Some(credentials);
                            state.generation += 1;
                        }
                        Err(error) => {
                            tracing::warn!(
                                error = %error,
                                "periodic AWS credential re-resolution failed; \
                                 retaining the previous credentials"
                            );
                        }
                    },
                    // The provider error's own text is not logged: SDK sources
                    // can embed environment detail a diagnostic must not carry.
                    Err(_) => {
                        tracing::warn!(
                            "periodic AWS credential re-resolution failed: credential provider \
                             error; retaining the previous credentials"
                        );
                    }
                }
            }
        });
    }

    fn sigv4_signing_time(&self) -> Result<std::time::SystemTime, ErrorDetails> {
        let state = *self.sigv4_clock.borrow();
        let anchor = match state {
            SigV4Clock::Ready(anchor) => anchor,
            SigV4Clock::Failed => {
                return Err(ErrorDetails::other(
                    "SigV4 requires a valid UTC clock anchor",
                ));
            }
            SigV4Clock::Uninitialized => {
                let captured = self.clock.capture_utc_anchor(None, 1_000_000_000);
                match captured {
                    Ok(anchor) => {
                        *self.sigv4_clock.borrow_mut() = SigV4Clock::Ready(anchor);
                        anchor
                    }
                    Err(_) => {
                        *self.sigv4_clock.borrow_mut() = SigV4Clock::Failed;
                        return Err(ErrorDetails::other(
                            "SigV4 requires a valid UTC clock anchor",
                        ));
                    }
                }
            }
        };
        signing_time(anchor, self.clock.now_ns())
            .map_err(|error| ErrorDetails::other(error.to_string()))
    }

    /// Whether this 3xx hop's body may be dropped unread because the redirect
    /// loop will follow it.
    ///
    /// This must mirror the loop's follow decision, mode by mode: a body
    /// skipped for a hop the loop then refuses loses the retained 3xx body,
    /// and a body drained for a hop the loop follows waits on (or trips the
    /// body limit of) a response aiohttp never reads (`resp.release()` before
    /// the next hop). Proxy authentication is therefore consulted only where
    /// the loop consults it, inside [`Self::dataset_redirect_allowed`]: a
    /// `SameOrigin` or `Metrics` hop is followed under an authenticated proxy,
    /// whose credential only ever reaches the proxy (this transport sends it
    /// on the tunnel `CONNECT`, never on the redirected request).
    #[allow(clippy::too_many_arguments)]
    fn can_skip_redirect_body(
        &self,
        cfg: &RequestConfig,
        url: &url::Url,
        request_headers: &WireHeaders,
        status: u16,
        response_headers: &HeaderMap,
        redirect_context: Option<RedirectContext<'_>>,
    ) -> bool {
        let Some(context) = redirect_context else {
            return false;
        };
        if !matches!(status, 301 | 302 | 303 | 307 | 308)
            || context.redirects >= MAX_REDIRECTS - 1
            || cfg.cancel_after_ns.is_some()
            || cfg.sigv4.is_some()
            || (context.mode != RedirectMode::SameOrigin
                && (!url.username().is_empty() || url.password().is_some()))
        {
            return false;
        }
        let mut locations = response_headers.get_all(http::header::LOCATION).iter();
        let Some(location) = locations.next().and_then(|value| value.to_str().ok()) else {
            return false;
        };
        if locations.next().is_some() {
            return false;
        }
        let Ok(next) = url.join(location) else {
            return false;
        };
        if !matches!(next.scheme(), "http" | "https")
            || redirect_userinfo_is_refused(context.mode, location, url, &next)
        {
            return false;
        }
        match context.mode {
            RedirectMode::None => false,
            // Capture never builds a redirect context; the arm exists for
            // exhaustiveness and must not skip the body the caller returns.
            RedirectMode::Capture => false,
            RedirectMode::SameOrigin => {
                let next_origin = next.origin();
                context.original_origin.map_or_else(
                    || next_origin == url.origin(),
                    |origin| &next_origin == origin,
                )
            }
            RedirectMode::DatasetDownload => {
                // A foreign hop that re-derived `Range`/`Accept-Encoding` sends
                // a non-empty header set; do not reuse the intermediate body
                // then. This is the body-skip guard only — see
                // `dataset_redirect_allowed` for why it cannot live there.
                !(context.headers_stripped && !request_headers.is_empty())
                    && self.dataset_redirect_allowed(cfg, url, &next)
            }
            // Metrics GETs follow cross-origin hops (headers are stripped on
            // the foreign hop by the redirect loop); mirror the loop's Metrics
            // refusals so a refused hop never skips the body. Signing is
            // already refused above, which leaves the endpoint-scoped
            // connection policies the loop refuses across origins.
            RedirectMode::Metrics => {
                !(self.metrics_policy_is_endpoint_scoped() && next.origin() != url.origin())
            }
        }
    }

    /// Whether this transport carries an endpoint-scoped connection policy a
    /// foreign metrics hop must not inherit: a prepared client identity or
    /// custom trust, disabled verification, or Unix-socket routing. The
    /// redirect loop refuses a cross-origin metrics hop under any of them, and
    /// the body-skip decision mirrors that refusal.
    fn metrics_policy_is_endpoint_scoped(&self) -> bool {
        self.client_cfg.prepared_tls.is_some()
            || !self.client_cfg.ssl_verify
            || self.client_cfg.uds_path.is_some()
    }

    /// Whether a dataset redirect target is followable. This is an authority
    /// predicate only: the "do not reuse an intermediate body after a foreign
    /// hop" rule lives in [`Self::can_skip_redirect_body`], because at the
    /// follow site the replay set is already cleared and a header-set test here
    /// would be inert.
    fn dataset_redirect_allowed(
        &self,
        cfg: &RequestConfig,
        current: &url::Url,
        next: &url::Url,
    ) -> bool {
        let source_url = cfg.credential_origin_url.as_deref().unwrap_or(&cfg.url);
        let Ok(initial) = url::Url::parse(source_url) else {
            return false;
        };
        if cfg.sigv4.is_some()
            || self.has_authenticated_proxy_for(cfg, current)
            || (self.client_cfg.proxy_from_env && self.has_authenticated_proxy_for(cfg, next))
            || !initial.username().is_empty()
            || initial.password().is_some()
            || !next.username().is_empty()
            || next.password().is_some()
        {
            return false;
        }
        if initial.scheme() == "https" {
            next.scheme() == "https"
        } else {
            // Exact loopback is a bounded local test/download exception; never
            // turn an HTTP loopback source into an arbitrary cleartext target.
            initial.scheme() == "http"
                && is_loopback_url(&initial)
                && next.scheme() == "http"
                && is_loopback_url(next)
        }
    }
}

/// Whether the request carries a `Range` header, in any spelling.
///
/// A range selects bytes of the selected representation; when that
/// representation is gzip-coded the range is a partial gzip member, which the
/// incremental decoder correctly rejects. Dataset downloads therefore never
/// advertise a coding on a ranged request.
fn has_byte_range(headers: &crate::model::exchange::headers::HeaderList) -> bool {
    headers
        .keys()
        .any(|name| name.eq_ignore_ascii_case("range"))
}

fn dataset_download_redirect_mode(value: &str) -> RedirectMode {
    if url::Url::parse(value).is_ok_and(|url| {
        url.scheme() == "https" || (url.scheme() == "http" && is_loopback_url(&url))
    }) {
        RedirectMode::DatasetDownload
    } else {
        RedirectMode::SameOrigin
    }
}

fn validate_signed_request_url(url: &url::Url) -> Result<(), ErrorDetails> {
    if !url.username().is_empty() || url.password().is_some() || url.fragment().is_some() {
        return Err(ErrorDetails::other(
            "SigV4 request URL must not contain userinfo or a fragment",
        ));
    }
    if url.scheme() == "https" {
        return Ok(());
    }
    if url.scheme() == "http" && is_sigv4_cleartext_loopback_url(url) {
        Ok(())
    } else {
        Err(ErrorDetails::other(
            "SigV4 requires HTTPS except for an exact loopback host",
        ))
    }
}

fn positive_timeout(timeout_ns: Option<i64>) -> Option<i64> {
    timeout_ns.filter(|timeout| *timeout > 0)
}

fn header_record(headers: &WireHeaders) -> std::collections::BTreeMap<String, String> {
    headers
        .iter()
        .map(|(name, value)| {
            let sensitive = value.is_sensitive()
                || crate::model::exchange::redact::is_sensitive_header_name(name.as_str());
            (
                name.as_str().to_string(),
                if sensitive {
                    crate::model::exchange::redact::REDACTED_VALUE.to_owned()
                } else {
                    String::from_utf8_lossy(value.as_bytes()).into_owned()
                },
            )
        })
        .collect()
}

fn request_error(start_ns: i64, end_ns: i64, error: ErrorDetails) -> RequestRecord {
    let mut record = RequestRecord::started(start_ns);
    record.error = Some(error);
    record.end_ns = Some(end_ns);
    record
}

fn redacted_redirect(mut record: RequestRecord) -> RequestRecord {
    // Location can contain credentials in its query or userinfo. Keep neither
    // the rejected URL nor its value in the exported response headers.
    record.response_headers.insert(
        "location".to_owned(),
        crate::model::exchange::redact::REDACTED_VALUE.to_owned(),
    );
    record
}

fn refused_redirect(record: RequestRecord, status: u16, reason: &str) -> RequestRecord {
    let mut record = redacted_redirect(record);
    let mut error = record
        .error
        .take()
        .unwrap_or_else(|| ErrorDetails::http(status, reason));
    // The original non-2xx record carries the endpoint's reason phrase as its
    // report type. Replace the message with the local refusal policy without
    // discarding that transport evidence or its wrapped cause.
    error.code = Some(status);
    error.message = reason.to_owned();
    record.error = Some(error);
    record
}

fn minimum_timeout(first: Option<i64>, second: Option<i64>) -> Option<i64> {
    match (positive_timeout(first), positive_timeout(second)) {
        (Some(first), Some(second)) => Some(first.min(second)),
        (Some(timeout), None) | (None, Some(timeout)) => Some(timeout),
        (None, None) => None,
    }
}

/// Whether a timeout that ended a cancelled dispatch is a send-phase stall.
///
/// The oracle reports a request body that never finished sending as
/// `RequestSendTimeout`. A read-idle failure is not that: it is a wire-silence
/// bound that names its own setting and escape hatch, and the head timer covers
/// the upload, so it can fire before send completion. Such a failure keeps its
/// diagnostic, exactly as it does under the total-deadline rename.
fn is_send_phase_stall(error: &ErrorDetails, sent_ns: Option<i64>) -> bool {
    error.kind == crate::model::exchange::measure::ErrorKind::Timeout
        && !is_read_idle_timeout(error)
        && sent_ns.is_none()
}

/// Total connection-acquisition budget covering every connect trial plus the
/// linear backoff waited between them.
///
/// Each trial is separately bounded by `connect_timeout_ns` inside the
/// connection manager's retry loop; this outer budget must span all
/// `max_connect_retries + 1` trials so the acquisition cap does not truncate
/// the retry sequence. Returns `None` when no per-trial connect deadline is
/// set (the unbounded connect hot path), leaving only the total-request
/// deadline to bound acquisition. With the default zero retries the result is
/// exactly `connect_timeout_ns`.
fn connect_acquire_budget_ns(cfg: &ClientConfig) -> Option<i64> {
    let per_attempt_ns = positive_timeout(cfg.connect_timeout_ns)?;
    let trials = i64::from(cfg.max_connect_retries) + 1;
    // Linear backoff sums to `backoff * (1 + 2 + ... + retries)`.
    let retries = i64::from(cfg.max_connect_retries);
    let backoff_total_ns = if cfg.connect_retry_backoff_ns > 0 {
        cfg.connect_retry_backoff_ns
            .saturating_mul(retries.saturating_mul(retries + 1) / 2)
    } else {
        0
    };
    Some(
        per_attempt_ns
            .saturating_mul(trials)
            .saturating_add(backoff_total_ns),
    )
}

/// Label the acquisition timeout with the budget that actually bounded it.
///
/// The acquisition cap is the smaller of the connect/retry budget and the
/// remaining whole-request budget. The connect budget owns the label only when
/// it is *strictly* shorter: on a tie the total budget also applies, and the
/// owning request-timeout policy gives the total priority. That distinction is
/// load-bearing because [`HttpTransport::with_connection_manager`] clamps an
/// unauthored `connect_timeout_ns` to the total, so a total-only configuration
/// has equal budgets and must not be reported as a connect failure.
fn acquisition_timeout_phase(
    connect_budget_ns: Option<i64>,
    acquire_remaining_ns: Option<i64>,
) -> &'static str {
    match (connect_budget_ns, acquire_remaining_ns) {
        (Some(connect), Some(remaining)) if connect < remaining => "connection acquisition",
        (Some(_), None) => "connection acquisition",
        _ => "request",
    }
}

/// Match the oracle's `timeout.total or REQUEST_CANCELLATION_SEND_TIMEOUT`:
/// only a positive total request timeout supersedes the environment fallback.
fn cancellation_send_timeout_ns(total_timeout_ns: Option<i64>, fallback_ns: i64) -> i64 {
    total_timeout_ns
        .filter(|timeout| *timeout > 0)
        .unwrap_or(fallback_ns)
}

fn remaining_timeout(deadline_ns: Option<i64>, now_ns: i64) -> Result<Option<i64>, ErrorDetails> {
    let Some(deadline_ns) = deadline_ns else {
        return Ok(None);
    };
    let remaining = deadline_ns.saturating_sub(now_ns);
    if remaining <= 0 {
        // No active wait was interrupted here: aiohttp's expired-timer
        // prechecks raise from None, unlike cancellation-converting deadlines.
        return Err(ErrorDetails::expired_timeout());
    }
    Ok(Some(remaining))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transport_http_wire::client::wire_headers::WireName;
    use crate::transport_http_wire::sigv4::SigV4Request;

    #[test]
    fn expired_budget_precheck_does_not_invent_a_cancellation_cause() {
        for now_ns in [5, 6] {
            let error = remaining_timeout(Some(5), now_ns).unwrap_err();
            assert_eq!(error, ErrorDetails::expired_timeout());
        }
        assert_eq!(remaining_timeout(Some(5), 4).unwrap(), Some(1));
        assert_eq!(remaining_timeout(None, 5).unwrap(), None);
    }

    #[test]
    fn cancellation_send_timeout_prefers_only_a_positive_total_timeout() {
        let fallback = 10_500_000_000;
        assert_eq!(cancellation_send_timeout_ns(None, fallback), fallback);
        assert_eq!(cancellation_send_timeout_ns(Some(0), fallback), fallback);
        assert_eq!(cancellation_send_timeout_ns(Some(-1), fallback), fallback);
        assert_eq!(cancellation_send_timeout_ns(Some(42), fallback), 42);
    }

    #[test]
    fn refused_redirect_preserves_the_endpoint_reason_and_cause() {
        let mut record = RequestRecord::default();
        let mut original = ErrorDetails::http(302, "");
        original.report_type_override = Some(
            crate::model::exchange::measure::ReportTypeOverride::Endpoint(
                "Dataset Redirect".to_owned(),
            ),
        );
        original.cause = Some("redirect parser detail".to_owned());
        record.error = Some(original);

        let record = refused_redirect(record, 302, "dataset redirect target refused");
        let error = record.error.expect("redirect refusal");
        assert_eq!(error.report_type(), "Dataset Redirect");
        assert_eq!(error.message, "dataset redirect target refused");
        assert_eq!(error.cause.as_deref(), Some("redirect parser detail"));
    }

    /// A read-idle failure that fires before the request body is fully sent
    /// must keep its own diagnostic. The pre-send reclassification to
    /// `RequestSendTimeout` is for a send-phase stall, and collapsing a
    /// wire-silence bound into it drops the setting name and the `0` escape
    /// hatch the user needs.
    #[test]
    fn read_idle_failure_before_send_completion_is_not_a_send_phase_stall() {
        let read_idle = crate::transport_http_wire::client::failure::read_idle_timeout(5);
        assert!(is_send_phase_stall(&ErrorDetails::timeout(), None));
        assert!(!is_send_phase_stall(&ErrorDetails::timeout(), Some(1)));
        assert!(!is_send_phase_stall(&read_idle, None));
        assert!(!is_send_phase_stall(&read_idle, Some(1)));
        assert!(!is_send_phase_stall(&ErrorDetails::send_timeout(), None));
    }

    /// An ambient proxy that applies to a dataset hop but cannot be honoured is
    /// a refusal, not a direct connection. Folding it into `None` would install
    /// a direct route and silently bypass the configured intermediary and any
    /// egress inspection it represents.
    ///
    /// `from_env_for` reads the process environment, so this runs in a fresh
    /// child with every uppercase and lowercase proxy variable controlled.
    #[test]
    fn ambient_proxy_from_env_refuses_an_unhonourable_ambient_proxy() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::ambient_proxy_from_env_refuses_an_unhonourable_ambient_proxy"
            ),
            // Every removal must precede the one set: Windows environment names
            // are case-insensitive, so removing `http_proxy` after setting
            // `HTTP_PROXY` would delete the value this test depends on.
            &[
                ("http_proxy", None),
                ("HTTPS_PROXY", None),
                ("https_proxy", None),
                ("ALL_PROXY", None),
                ("all_proxy", None),
                ("NO_PROXY", None),
                ("no_proxy", None),
                ("HTTP_PROXY", Some("https://proxy.example:3128")),
            ],
        ) {
            return;
        }

        let transport = HttpTransport::new(
            Rc::new(crate::clock::SimClock::new()),
            ClientConfig {
                proxy_from_env: true,
                ..ClientConfig::default()
            },
        );

        let origin = url::Url::parse("http://origin.test:8000/v1").unwrap();
        let error = transport
            .connection_config_for(&RequestConfig::new(origin.as_str()), &origin)
            .expect_err("an unhonourable ambient proxy must not become a direct route");
        assert!(
            error.message.contains("unsupported proxy scheme"),
            "{}",
            error.message
        );
        for leaked in ["proxy.example", "3128"] {
            assert!(!error.message.contains(leaked), "leaked {leaked:?}");
        }

        // A target the ambient proxy does not apply to keeps its intentional
        // direct decision.
        let loopback = url::Url::parse("http://127.0.0.1:8000/v1").unwrap();
        let config = transport
            .connection_config_for(&RequestConfig::new(loopback.as_str()), &loopback)
            .unwrap()
            .unwrap();
        assert!(config.proxy.is_none());
    }

    /// A request that bypasses the ambient proxy must not have its redirect
    /// policy decided by ambient proxy state. The initial hop goes direct as
    /// requested; an ambient proxy the connector cannot honour must not then
    /// refuse an otherwise allowed redirect. An explicitly authored proxy is
    /// still applied as authored and still refuses the redirect.
    ///
    /// `from_env_for` reads the process environment, so this runs in a fresh
    /// child with every uppercase and lowercase proxy variable controlled.
    #[test]
    fn dataset_redirect_ignores_an_unhonourable_ambient_proxy_under_bypass() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::dataset_redirect_ignores_an_unhonourable_ambient_proxy_under_bypass"
            ),
            // Every removal must precede the one set: Windows environment names
            // are case-insensitive.
            &[
                ("http_proxy", None),
                ("https_proxy", None),
                ("ALL_PROXY", None),
                ("all_proxy", None),
                ("NO_PROXY", None),
                ("no_proxy", None),
                ("HTTP_PROXY", None),
                ("HTTPS_PROXY", Some("https://proxy.example:3128")),
            ],
        ) {
            return;
        }

        let transport = HttpTransport::new(
            Rc::new(crate::clock::SimClock::new()),
            ClientConfig {
                proxy_from_env: true,
                ..ClientConfig::default()
            },
        );

        let cfg = RequestConfig::new("https://huggingface.co/model/file")
            .header("Authorization", "Bearer private-token")
            .bypass_ambient_proxy(true);
        let initial = url::Url::parse(&cfg.url).unwrap();
        let cdn = url::Url::parse("https://cdn.example.com/file?capability=opaque").unwrap();

        assert!(
            transport.dataset_redirect_allowed(&cfg, &initial, &cdn),
            "a bypassed ambient proxy must not refuse an otherwise allowed redirect"
        );

        // The ambient configuration really is applicable and unhonourable:
        // without the bypass the same hop is refused.
        let gated = RequestConfig::new("https://huggingface.co/model/file")
            .header("Authorization", "Bearer private-token");
        assert!(
            !transport.dataset_redirect_allowed(&gated, &initial, &cdn),
            "without the bypass the unhonourable ambient proxy must refuse the redirect"
        );

        // An explicitly authored proxy is not ambient: it is still applied as
        // authored, so an authenticated one still refuses the redirect.
        let explicit = HttpTransport::new(
            Rc::new(crate::clock::SimClock::new()),
            ClientConfig {
                proxy: Some(crate::transport_sdk::proxy::ProxyConfig {
                    host: "auth-proxy.example".to_owned(),
                    port: 8080,
                    auth_header: Some("Basic AUTHED".to_owned()),
                }),
                ..ClientConfig::default()
            },
        );
        assert!(
            !explicit.dataset_redirect_allowed(&cfg, &initial, &cdn),
            "an explicitly authored authenticated proxy must still refuse the redirect under bypass"
        );
    }

    #[test]
    fn bypass_ambient_proxy_skips_the_ambient_proxy_gate() {
        use std::sync::Arc;

        use crate::transport_http_wire::config::defaults::AmbientProxyOrigin;

        let prepared = url::Url::parse("https://prepared.example/v1").unwrap();
        let foreign = url::Url::parse("https://cdn.example/content").unwrap();
        let origins: Arc<[AmbientProxyOrigin]> =
            Arc::from([AmbientProxyOrigin::from_url(&prepared).unwrap()]);
        let transport = HttpTransport::new(
            Rc::new(crate::clock::SimClock::new()),
            ClientConfig {
                ambient_proxy_origins: Some(origins),
                ..ClientConfig::default()
            },
        );
        // A prepared origin passes; an unprepared foreign origin is refused.
        assert!(transport.check_ambient_proxy_origin(&prepared).is_ok());
        assert!(transport.check_ambient_proxy_origin(&foreign).is_err());
        // A request that bypasses the ambient proxy (a foreign content-download
        // hop) skips the gate, matching the oracle's `trust_env=False`.
        let bypass = RequestConfig::new(foreign.as_str()).bypass_ambient_proxy(true);
        assert!(transport.ambient_proxy_gate(&bypass, &foreign).is_ok());
        // A request that does not bypass keeps the gate.
        let gated = RequestConfig::new(foreign.as_str());
        assert!(transport.ambient_proxy_gate(&gated, &foreign).is_err());
    }

    #[test]
    fn bypass_ambient_proxy_clears_only_the_ambient_decision() {
        use std::sync::Arc;

        use crate::transport_http_wire::config::defaults::AmbientProxyOrigin;

        let prepared = url::Url::parse("https://prepared.example/v1").unwrap();
        let foreign = url::Url::parse("https://cdn.example/content").unwrap();
        let origins: Arc<[AmbientProxyOrigin]> =
            Arc::from([AmbientProxyOrigin::from_url(&prepared).unwrap()]);
        let ambient_proxy = crate::transport_sdk::proxy::ProxyConfig {
            host: "ambient-proxy.example".to_owned(),
            port: 3128,
            auth_header: None,
        };
        let explicit_proxy = crate::transport_sdk::proxy::ProxyConfig {
            host: "explicit-proxy.example".to_owned(),
            port: 8080,
            auth_header: None,
        };
        let bypass = RequestConfig::new(foreign.as_str()).bypass_ambient_proxy(true);

        // Ambient mode: the environment-derived decision and its prepared-origin
        // gate are both cleared for a foreign content hop.
        let ambient = HttpTransport::new(
            Rc::new(crate::clock::SimClock::new()),
            ClientConfig {
                proxy: Some(ambient_proxy),
                ambient_proxy_origins: Some(origins),
                ..ClientConfig::default()
            },
        );
        let config = ambient
            .connection_config_for(&bypass, &foreign)
            .unwrap()
            .unwrap();
        assert!(config.proxy.is_none(), "the ambient proxy must be cleared");
        assert!(config.ambient_proxy_origins.is_none());

        // Explicit `endpoint.proxy` mode: `ambient_proxy_origins` is absent, and
        // the authored proxy is NOT an ambient decision. It must survive
        // unchanged rather than being silently dropped.
        let explicit = HttpTransport::new(
            Rc::new(crate::clock::SimClock::new()),
            ClientConfig {
                proxy: Some(explicit_proxy.clone()),
                ..ClientConfig::default()
            },
        );
        let config = explicit
            .connection_config_for(&bypass, &foreign)
            .unwrap()
            .unwrap();
        assert_eq!(
            config.proxy,
            Some(explicit_proxy),
            "an explicitly authored endpoint.proxy is applied as authored"
        );

        // Default-direct mode: nothing to clear, and no ambient gate.
        let direct = HttpTransport::new(
            Rc::new(crate::clock::SimClock::new()),
            ClientConfig::default(),
        );
        let config = direct
            .connection_config_for(&bypass, &foreign)
            .unwrap()
            .unwrap();
        assert!(config.proxy.is_none());
        assert!(config.ambient_proxy_origins.is_none());

        // A non-bypassing request keeps the transport's own config verbatim.
        assert!(
            explicit
                .connection_config_for(&RequestConfig::new(foreign.as_str()), &foreign)
                .unwrap()
                .is_none()
        );
    }

    #[test]
    fn raw_capture_gate_skips_request_header_artifact_map() {
        let transport = HttpTransport::new(
            Rc::new(crate::clock::SimClock::new()),
            ClientConfig::default(),
        )
        .with_raw_capture(false);
        let mut headers = WireHeaders::new();
        headers.insert(
            WireName::parse("X-Static").unwrap(),
            HeaderValue::from_static("retained-only-for-raw"),
        );

        assert!(
            transport
                .artifact_request_headers(&headers, &Default::default())
                .is_empty()
        );
    }

    #[test]
    fn raw_capture_redacts_auth_and_session_credentials() {
        let mut headers = WireHeaders::new();
        headers.insert(
            known::AUTHORIZATION,
            HeaderValue::from_static("AWS4-HMAC-SHA256 Credential=DO_NOT_RECORD"),
        );
        headers.insert(
            known::X_AMZ_SECURITY_TOKEN,
            HeaderValue::from_static("DO_NOT_RECORD_TOKEN"),
        );
        headers.insert(
            WireName::parse("X-Visible").unwrap(),
            HeaderValue::from_static("visible"),
        );

        let captured = header_record(&headers);
        assert_eq!(captured["authorization"], "<redacted>");
        assert_eq!(captured["x-amz-security-token"], "<redacted>");
        assert_eq!(captured["x-visible"], "visible");
        assert!(!format!("{captured:?}").contains("DO_NOT_RECORD"));
    }

    #[test]
    fn unsigned_config_never_signs_not_even_a_sagemaker_host() {
        // The host recognizer is removed: without authored intent no
        // request signs, whatever the host looks like. The wire-capture
        // integration coverage lives in `tests/integration/sigv4.rs`.
        for url in [
            "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/m/invocations",
            "https://vpce-1.runtime.sagemaker.us-east-1.vpce.amazonaws.com/endpoints/m/invocations",
        ] {
            let cfg = RequestConfig::new(url.to_owned());
            assert!(
                cfg.sigv4.is_none(),
                "a bare request config carries no signing intent: {url}"
            );
        }
    }

    #[test]
    fn signed_cleartext_is_limited_to_exact_loopback_hosts() {
        assert!(
            validate_signed_request_url(
                &url::Url::parse("http://127.0.0.1:8080/invocations").unwrap()
            )
            .is_ok()
        );
        assert!(
            validate_signed_request_url(
                &url::Url::parse("http://localhost:8080/invocations").unwrap()
            )
            .is_ok()
        );
        assert!(
            validate_signed_request_url(
                &url::Url::parse("http://[::ffff:127.0.0.1]:8080/invocations").unwrap()
            )
            .is_ok()
        );
        for hostile in [
            "http://127.0.0.1.attacker.invalid/invocations",
            "http://localhost.attacker.invalid/invocations",
            "http://10.0.0.1/invocations",
        ] {
            assert!(
                validate_signed_request_url(&url::Url::parse(hostile).unwrap()).is_err(),
                "{hostile}"
            );
        }
    }

    #[test]
    fn hf_dataset_redirect_requires_https_and_refuses_userinfo() {
        let transport = HttpTransport::new(
            Rc::new(crate::clock::SimClock::new()),
            ClientConfig::default(),
        );
        let cfg = RequestConfig::new("https://huggingface.co/model/file")
            .header("Authorization", "Bearer private-token");
        let initial = url::Url::parse(&cfg.url).unwrap();
        let cdn = url::Url::parse("https://cdn.example.com/file?capability=opaque").unwrap();
        assert!(transport.dataset_redirect_allowed(&cfg, &initial, &cdn));
        assert!(!transport.dataset_redirect_allowed(
            &cfg,
            &initial,
            &url::Url::parse("http://cdn.example.com/file").unwrap(),
        ));
        assert!(!transport.dataset_redirect_allowed(
            &cfg,
            &initial,
            &url::Url::parse("https://user:pass@cdn.example.com/file").unwrap(),
        ));
        // A SageMaker Runtime host is an ordinary foreign hop now —
        // nothing auto-signs by host shape, so nothing extra is refused.
        assert!(
            transport.dataset_redirect_allowed(
                &cfg,
                &initial,
                &url::Url::parse(
                    "https://runtime.sagemaker.us-west-2.amazonaws.com/endpoints/m/invocations"
                )
                .unwrap(),
            )
        );
        assert!(matches!(
            dataset_download_redirect_mode(&cfg.url),
            RedirectMode::DatasetDownload
        ));
    }

    /// The "do not reuse an intermediate body after a foreign hop" rule lives
    /// in `can_skip_redirect_body`, not in `dataset_redirect_allowed`: at the
    /// follow site the replay set is already cleared, so a header-set test
    /// there would be inert.
    #[test]
    fn dataset_body_skip_is_disabled_after_a_foreign_hop_with_replayed_headers() {
        let transport = HttpTransport::new(
            Rc::new(crate::clock::SimClock::new()),
            ClientConfig::default(),
        );
        let cfg = RequestConfig::new("https://huggingface.co/model/file");
        let initial = url::Url::parse(&cfg.url).unwrap();
        let origin = initial.origin();
        let mut response_headers = HeaderMap::new();
        response_headers.insert(
            http::header::LOCATION,
            http::HeaderValue::from_static("https://cdn.example.com/file"),
        );

        let replayed = transport
            .unprepared_headers(&cfg, false, RedirectMode::DatasetDownload, 0)
            .unwrap();
        assert!(
            !transport.can_skip_redirect_body(
                &cfg,
                &initial,
                &replayed,
                302,
                &response_headers,
                Some(RedirectContext {
                    mode: RedirectMode::DatasetDownload,
                    redirects: 0,
                    original_origin: Some(&origin),
                    headers_stripped: true,
                }),
            ),
            "a foreign hop that replayed headers must not reuse the body"
        );

        let empty = WireHeaders::new();
        assert!(
            transport.can_skip_redirect_body(
                &cfg,
                &initial,
                &empty,
                302,
                &response_headers,
                Some(RedirectContext {
                    mode: RedirectMode::DatasetDownload,
                    redirects: 0,
                    original_origin: Some(&origin),
                    headers_stripped: true,
                }),
            ),
            "a foreign hop with no replayed headers may reuse the body"
        );
    }

    /// The body-skip decision mirrors the redirect loop's follow decision.
    /// aiohttp releases a followed 3xx without reading it whatever the proxy,
    /// so an authenticated proxy must not force a drain on a `SameOrigin` or
    /// `Metrics` hop the loop follows; the dataset arm still refuses it, and a
    /// metrics hop the loop refuses across origins keeps its body.
    #[test]
    fn body_skip_mirrors_the_follow_decision_under_proxy_and_metrics_policy() {
        let authenticated_proxy = || {
            HttpTransport::new(
                Rc::new(crate::clock::SimClock::new()),
                ClientConfig {
                    proxy: Some(crate::transport_sdk::proxy::ProxyConfig {
                        host: "auth-proxy.example".to_owned(),
                        port: 8080,
                        auth_header: Some("Basic AUTHED".to_owned()),
                    }),
                    ..ClientConfig::default()
                },
            )
        };
        let skip = |transport: &HttpTransport, mode, current: &str, location: &'static str| {
            let cfg = RequestConfig::new(current);
            let url = url::Url::parse(current).unwrap();
            let origin = url.origin();
            let mut response_headers = HeaderMap::new();
            response_headers.insert(
                http::header::LOCATION,
                http::HeaderValue::from_static(location),
            );
            transport.can_skip_redirect_body(
                &cfg,
                &url,
                &WireHeaders::new(),
                307,
                &response_headers,
                Some(RedirectContext {
                    mode,
                    redirects: 0,
                    original_origin: Some(&origin),
                    headers_stripped: false,
                }),
            )
        };

        let proxied = authenticated_proxy();
        assert!(
            skip(
                &proxied,
                RedirectMode::SameOrigin,
                "http://origin.example/start",
                "/final"
            ),
            "a followed same-origin hop must not drain its body under an authenticated proxy"
        );
        assert!(
            skip(
                &proxied,
                RedirectMode::Metrics,
                "http://origin.example/metrics",
                "http://other.example/metrics"
            ),
            "a followed metrics hop must not drain its body under an authenticated proxy"
        );
        assert!(
            !skip(
                &proxied,
                RedirectMode::DatasetDownload,
                "https://huggingface.co/model/file",
                "https://cdn.example.com/file"
            ),
            "the dataset arm refuses an authenticated proxy, so the body is retained"
        );

        let insecure = HttpTransport::new(
            Rc::new(crate::clock::SimClock::new()),
            ClientConfig {
                ssl_verify: false,
                ..ClientConfig::default()
            },
        );
        assert!(
            !skip(
                &insecure,
                RedirectMode::Metrics,
                "https://origin.example/metrics",
                "https://other.example/metrics"
            ),
            "a cross-origin metrics hop the loop refuses keeps its body"
        );
        assert!(
            skip(
                &insecure,
                RedirectMode::Metrics,
                "https://origin.example/metrics",
                "/moved"
            ),
            "a same-origin metrics hop under disabled verification is still followed"
        );
    }

    #[test]
    fn https_url_dataset_redirect_accepts_non_hf_sources() {
        let transport = HttpTransport::new(
            Rc::new(crate::clock::SimClock::new()),
            ClientConfig::default(),
        );
        let cfg = RequestConfig::new(
            "https://raw.githubusercontent.com/example/repository/main/dataset.json",
        )
        .header("Cookie", "session=private");
        let initial = url::Url::parse(&cfg.url).unwrap();
        let target = url::Url::parse("https://objects.githubusercontent.com/dataset.json").unwrap();
        assert!(transport.dataset_redirect_allowed(&cfg, &initial, &target));
        assert!(matches!(
            dataset_download_redirect_mode(&cfg.url),
            RedirectMode::DatasetDownload
        ));
        assert!(matches!(
            dataset_download_redirect_mode("http://example.com/dataset.json"),
            RedirectMode::SameOrigin
        ));
    }

    /// The gzip opt-in is the dataset-lane identity, not the redirect mode. A
    /// non-loopback `http://` dataset URL selects `SameOrigin` for redirect
    /// authority, and the opt-in must still reach the wire there instead of
    /// silently sending identity.
    #[test]
    fn dataset_accept_gzip_applies_to_a_same_origin_http_dataset_url() {
        let cfg = RequestConfig::new("http://example.com/dataset.json");
        let mode = dataset_download_redirect_mode(&cfg.url);
        assert!(matches!(mode, RedirectMode::SameOrigin));

        let opted_in = HttpTransport::new(
            Rc::new(crate::clock::SimClock::new()),
            ClientConfig::default(),
        )
        .with_dataset_accept_gzip(true);
        let headers = opted_in.unprepared_headers(&cfg, false, mode, 0).unwrap();
        assert_eq!(
            headers.get(known::ACCEPT_ENCODING.name()),
            Some(&HeaderValue::from_static("gzip")),
            "the opt-in must apply to every dataset download"
        );

        // The same URL without the opt-in keeps the oracle's omission.
        let default = HttpTransport::new(
            Rc::new(crate::clock::SimClock::new()),
            ClientConfig::default(),
        );
        let headers = default.unprepared_headers(&cfg, false, mode, 0).unwrap();
        assert_eq!(headers.get(known::ACCEPT_ENCODING.name()), None);
    }

    /// A duplicate authored `Accept-Encoding` must resolve to the same entry on
    /// the first hop and on a foreign hop. `HeaderDict::collapse` keeps the last
    /// value for a case-insensitive duplicate, so the helper must read the last
    /// entry too; reading the first would send one coding and then drop it.
    #[test]
    fn dataset_accept_encoding_header_agrees_with_collapse_on_a_duplicate() {
        let transport = HttpTransport::new(
            Rc::new(crate::clock::SimClock::new()),
            ClientConfig::default(),
        )
        .with_dataset_accept_gzip(true);
        // Different spellings survive `HeaderList::insert`'s exact-name rule.
        let cfg = RequestConfig::new("https://huggingface.co/model/file")
            .header("Accept-Encoding", "br")
            .header("accept-encoding", "gzip");

        let first_hop = transport
            .unprepared_headers(&cfg, false, RedirectMode::DatasetDownload, 0)
            .unwrap();
        assert_eq!(
            first_hop.get(known::ACCEPT_ENCODING.name()),
            Some(&HeaderValue::from_static("gzip")),
            "collapse keeps the last duplicate"
        );

        let (name, value) = transport
            .dataset_accept_encoding_header(&cfg)
            .expect("the last duplicate is a trusted coding");
        assert_eq!(name.name().as_str(), "accept-encoding");
        assert_eq!(value, HeaderValue::from_static("gzip"));
    }

    /// The gzip opt-in must not break a `SameOrigin` dataset redirect: the
    /// redirect is followed and the coding reaches the second hop.
    #[tokio::test]
    async fn dataset_accept_gzip_follows_a_same_origin_redirect() {
        use tokio::io::{AsyncReadExt as _, AsyncWriteExt as _};
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
                let address = listener.local_addr().unwrap();
                let base = format!("http://{address}");
                let server = tokio::task::spawn_local({
                    let base = base.clone();
                    async move {
                        let mut observed = Vec::new();
                        for _ in 0..2 {
                            let (mut stream, _) = listener.accept().await.unwrap();
                            let mut request = Vec::new();
                            loop {
                                let mut chunk = [0; 1024];
                                let read = stream.read(&mut chunk).await.unwrap();
                                assert!(read > 0, "client closed before a request head");
                                request.extend_from_slice(&chunk[..read]);
                                if request.windows(4).any(|bytes| bytes == b"\r\n\r\n") {
                                    break;
                                }
                            }
                            let head = String::from_utf8(request).unwrap().to_ascii_lowercase();
                            let path = head
                                .split_whitespace()
                                .nth(1)
                                .unwrap_or_default()
                                .to_owned();
                            observed.push((path.clone(), head));
                            let response = if path == "/start" {
                                format!(
                                    "HTTP/1.1 302 Found\r\nLocation: {base}/next\r\n\
                                     Content-Length: 0\r\nConnection: close\r\n\r\n"
                                )
                                .into_bytes()
                            } else {
                                b"HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\
                                  Connection: close\r\n\r\nnext"
                                    .to_vec()
                            };
                            stream.write_all(&response).await.unwrap();
                            stream.flush().await.unwrap();
                        }
                        observed
                    }
                });
                let transport = HttpTransport::new(
                    Rc::new(crate::clock::SimClock::new()),
                    ClientConfig::default(),
                )
                .with_dataset_accept_gzip(true);
                let cfg = RequestConfig::new(format!("{base}/start"));
                let record = transport
                    .get_with_redirects(&cfg, RedirectMode::SameOrigin)
                    .await;
                assert_eq!(record.status, Some(200), "{:?}", record.error);
                let observed = server.await.unwrap();
                assert_eq!(observed.len(), 2, "the redirect must be followed");
                assert!(
                    observed[1]
                        .1
                        .lines()
                        .any(|line| line.trim() == "accept-encoding: gzip"),
                    "the coding must survive a same-origin redirect: {}",
                    observed[1].1
                );
            })
            .await;
    }

    #[test]
    fn connect_budget_defaults_to_connect_timeout_without_retries() {
        // With the default zero retries the acquisition budget must equal
        // `connect_timeout_ns` exactly, so established single-trial behavior
        // is preserved.
        let cfg = ClientConfig {
            connect_timeout_ns: Some(2_000_000),
            ..ClientConfig::default()
        };
        assert_eq!(connect_acquire_budget_ns(&cfg), Some(2_000_000));
    }

    #[test]
    fn connect_budget_spans_all_attempts_and_backoff() {
        // The outer acquisition cap must cover every trial plus the linear
        // backoff, otherwise the per-trial `connect_timeout_ns` would
        // truncate the retry sequence. 3 trials * 1_000_000 per trial +
        // backoff (500_000 * (1 + 2)) = 3_000_000 + 1_500_000.
        let cfg = ClientConfig {
            connect_timeout_ns: Some(1_000_000),
            max_connect_retries: 2,
            connect_retry_backoff_ns: 500_000,
            ..ClientConfig::default()
        };
        assert_eq!(connect_acquire_budget_ns(&cfg), Some(4_500_000));
    }

    #[test]
    fn connect_budget_is_none_without_a_connect_deadline() {
        // No per-trial connect deadline leaves acquisition bounded only by the
        // total-request deadline; retries still fire (unbounded per trial).
        let cfg = ClientConfig {
            connect_timeout_ns: None,
            max_connect_retries: 3,
            connect_retry_backoff_ns: 1_000,
            ..ClientConfig::default()
        };
        assert_eq!(connect_acquire_budget_ns(&cfg), None);
    }

    #[test]
    fn acquisition_timeout_phase_gives_the_total_budget_priority_on_a_tie() {
        // `with_connection_manager` clamps an unauthored `connect_timeout_ns`
        // to the total, so a total-only configuration reaches acquisition with
        // equal budgets. The total owns the label; reporting "connection
        // acquisition" here would contradict the `request timeout after Nns`
        // regression in `transport_http_pool.rs`.
        assert_eq!(acquisition_timeout_phase(Some(5), Some(5)), "request");
        // The connect budget owns the label only when it is strictly shorter.
        assert_eq!(
            acquisition_timeout_phase(Some(5), Some(100)),
            "connection acquisition"
        );
        // With no total deadline the connect budget is the only constraint.
        assert_eq!(
            acquisition_timeout_phase(Some(5), None),
            "connection acquisition"
        );
        // With no connect budget the total is the only constraint.
        assert_eq!(acquisition_timeout_phase(None, Some(5)), "request");
        assert_eq!(acquisition_timeout_phase(None, None), "request");
    }

    /// A counting credentials provider for the cache and re-resolution tests.
    /// Each issued credential carries `access_key`, so the signed
    /// `Authorization` header names the provider generation that served it.
    #[derive(Debug)]
    struct CountingCredentialsProvider {
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        access_key: String,
        expiry: Option<std::time::SystemTime>,
        /// When set, only the first issued credential carries the expiry, so a
        /// refresh-after-expiry test's refreshed pair signs cleanly.
        expire_first_only: bool,
    }

    impl ProvideCredentials for CountingCredentialsProvider {
        fn provide_credentials<'a>(
            &'a self,
        ) -> aws_credential_types::provider::future::ProvideCredentials<'a>
        where
            Self: 'a,
        {
            let prior = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let access_key = self.access_key.clone();
            let expiry = match self.expiry {
                Some(expiry) if !(self.expire_first_only && prior > 0) => Some(expiry),
                _ => None,
            };
            aws_credential_types::provider::future::ProvideCredentials::new(async move {
                Ok(aws_credential_types::Credentials::new(
                    access_key,
                    "counting-secret",
                    None,
                    expiry,
                    "counting-stub",
                ))
            })
        }
    }

    /// A transport on the virtual clock with a valid SigV4 UTC anchor and the
    /// scripted runtime-config loader installed.
    fn sigv4_test_transport(
        clock: &Rc<crate::clock::SimClock>,
        loader: SigV4RuntimeLoader,
    ) -> HttpTransport {
        let transport = HttpTransport::new(clock.clone() as Rc<dyn Clock>, ClientConfig::default())
            .with_sigv4_utc_anchor(
                UtcMonotonicAnchor::new(1_800_000_000_000_000_000, 0, 0).unwrap(),
            );
        *transport.sigv4_runtime_loader.borrow_mut() = Some(loader);
        transport
    }

    fn sigv4_request_config_for_profile(profile: Option<&str>) -> RequestConfig {
        RequestConfig::new("https://example.com/endpoint").sigv4(
            SigV4Request::explicit("us-east-1", "sagemaker", profile.map(str::to_owned)).unwrap(),
        )
    }

    async fn sign_once(transport: &HttpTransport) -> String {
        sign_once_with_profile(transport, None).await
    }

    /// Every row probed against the oracle's pydantic settings load at
    /// ai-dynamo/aiperf 0787354a on Python 3.13.12 (pydantic-core 2.46.5): a
    /// trimmed plain parse first, then underscores strip wholesale unless
    /// leading, trailing, or doubled — including inside the inf/nan
    /// spellings.
    #[test]
    fn parse_oracle_float_matches_the_probed_pydantic_table() {
        let accepted: &[(&str, f64)] = &[
            ("900", 900.0),
            ("1_000", 1000.0),
            ("1_000.5", 1000.5),
            ("0.0", 0.0),
            ("1._5", 1.5),
            ("1_e5", 100000.0),
            ("1e_5", 100000.0),
            ("1_0.5", 10.5),
            ("1.0_5", 1.05),
            ("1_0e1_0", 100000000000.0),
            ("0_0", 0.0),
            ("9_0_0", 900.0),
            ("+1_0", 10.0),
            ("1_.5", 1.5),
            ("._5", 0.5),
            ("+_1", 1.0),
            ("5_.", 5.0),
            ("1e+_5", 100000.0),
            ("1e_+5", 100000.0),
            ("1e+1_0", 10000000000.0),
            (" 900", 900.0),
            ("900 ", 900.0),
            ("5_.5", 5.5),
            (".5_0", 0.5),
            ("0_._0", 0.0),
            ("1_._5", 1.5),
            ("-1_0", -10.0),
        ];
        for (raw, expected) in accepted {
            assert_eq!(parse_oracle_float(raw), Some(*expected), "{raw:?}");
        }
        assert_eq!(parse_oracle_float("inf"), Some(f64::INFINITY));
        // Underscores strip anywhere inside the inf/nan spellings too.
        for raw in ["i_nf", "in_f", "inf_inity", "+i_nf", "I_NF", "infinit_y"] {
            assert_eq!(parse_oracle_float(raw), Some(f64::INFINITY), "{raw:?}");
        }
        assert!(parse_oracle_float("nan").is_some_and(f64::is_nan));
        for raw in ["n_a_n", "n_an"] {
            assert!(parse_oracle_float(raw).is_some_and(f64::is_nan), "{raw:?}");
        }
        for raw in [
            "_1",
            "1_",
            "1__0",
            "inf_0",
            "_inf",
            "nan_0",
            "1__000",
            " 1_0",
            "1_0 ",
            " 1_0 ",
            "1 0",
            "1\t0",
            "_.5",
            "_",
            "garbage",
            "",
            "1.0.0",
            "i_n_i_t_y",
            "._._5",
            "0_._._0",
            "1_._.5",
        ] {
            assert_eq!(parse_oracle_float(raw), None, "{raw:?}");
        }
    }

    async fn sign_once_with_profile(transport: &HttpTransport, profile: Option<&str>) -> String {
        let cfg = sigv4_request_config_for_profile(profile);
        let url = url::Url::parse("https://example.com/endpoint").unwrap();
        let mut headers = WireHeaders::new();
        transport
            .apply_sigv4(
                &cfg,
                &Method::POST,
                &url,
                &mut headers,
                &Bytes::from_static(b"body").into(),
            )
            .await
            .expect("signing with the stub provider succeeds");
        headers
            .get(&http::header::AUTHORIZATION)
            .expect("signed request carries Authorization")
            .to_str()
            .expect("ASCII signature header")
            .to_owned()
    }

    /// N signed requests make one provider call while the resolved credentials
    /// stay valid (the oracle's per-`sign()` `get_frozen_credentials()` layer).
    #[tokio::test]
    async fn sigv4_chain_credentials_are_cached_per_profile_while_fresh() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let clock = Rc::new(crate::clock::SimClock::new());
                let loader = {
                    let calls = calls.clone();
                    move |_profile: Option<&str>| SigV4RuntimeConfig {
                        credentials_provider: Some(SharedCredentialsProvider::new(
                            CountingCredentialsProvider {
                                calls: calls.clone(),
                                access_key: "AKIDCACHED".to_owned(),
                                expiry: None,
                                expire_first_only: false,
                            },
                        )),
                    }
                };
                let transport = sigv4_test_transport(&clock, Rc::new(loader));
                for _ in 0..5 {
                    let authorization = sign_once(&transport).await;
                    assert!(
                        authorization.contains("Credential=AKIDCACHED/"),
                        "{authorization}"
                    );
                }
                assert_eq!(
                    calls.load(std::sync::atomic::Ordering::SeqCst),
                    1,
                    "five signed requests must resolve the chain once, not per request"
                );
            })
            .await;
    }

    /// Credentials entering the expiry skew are refreshed through the provider
    /// on the next sign instead of being served stale (or failing the request
    /// on the signer's own expiry guard).
    #[tokio::test]
    async fn sigv4_chain_credentials_refresh_before_expiry() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let clock = Rc::new(crate::clock::SimClock::new());
                // Anchor UTC epoch is 1_800_000_000 s; issued credentials
                // expire 800 s after it — deliberately shorter than the 900 s
                // re-resolution default so no checkpoint can cross the
                // background task's deadline.
                let expiry = std::time::SystemTime::UNIX_EPOCH
                    + std::time::Duration::from_secs(1_800_000_000 + 800);
                let loader = {
                    let calls = calls.clone();
                    move |_profile: Option<&str>| SigV4RuntimeConfig {
                        credentials_provider: Some(SharedCredentialsProvider::new(
                            CountingCredentialsProvider {
                                calls: calls.clone(),
                                access_key: "AKIDEXPIRING".to_owned(),
                                expiry: Some(expiry),
                                expire_first_only: true,
                            },
                        )),
                    }
                };
                let transport = sigv4_test_transport(&clock, Rc::new(loader));
                sign_once(&transport).await;
                assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
                // Well before expiry: the cached pair serves.
                clock.advance_to(500_000_000_000);
                sign_once(&transport).await;
                assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
                // Inside the 30 s expiry skew (780 s of the 800 s validity,
                // still before the 900 s re-resolution deadline): the provider
                // refreshes.
                clock.advance_to(780_000_000_000);
                sign_once(&transport).await;
                assert_eq!(
                    calls.load(std::sync::atomic::Ordering::SeqCst),
                    2,
                    "credentials within the expiry skew must be refreshed, not served"
                );
            })
            .await;
    }

    #[test]
    fn sigv4_zero_reresolve_interval_remains_disabled() {
        let name = concat!(
            module_path!(),
            "::sigv4_zero_reresolve_interval_remains_disabled"
        );
        if aiperf_test_support::isolation::ran_in_child(
            name,
            &[("AIPERF_AWS_CREDENTIAL_RERESOLVE_INTERVAL", Some("0"))],
        ) {
            return;
        }
        assert_eq!(sigv4_reresolve_interval().unwrap(), None);
    }

    /// A positive interval below the clock's resolution still represents real
    /// elapsed time. It must park for one nanosecond, not become a same-instant
    /// provider-chain loop; advancing to its deadline runs exactly one refresh.
    #[tokio::test(flavor = "current_thread")]
    async fn sigv4_subnanosecond_reresolution_parks_until_the_clock_advances() {
        let name = concat!(
            module_path!(),
            "::sigv4_subnanosecond_reresolution_parks_until_the_clock_advances"
        );
        if aiperf_test_support::isolation::ran_in_child(
            name,
            &[("AIPERF_AWS_CREDENTIAL_RERESOLVE_INTERVAL", Some("1e-10"))],
        ) {
            return;
        }
        assert_eq!(sigv4_reresolve_interval().unwrap(), Some(1));

        let clock = Rc::new(crate::clock::SimClock::new());
        let loads = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let loader = {
            let loads = loads.clone();
            let calls = calls.clone();
            move |_profile: Option<&str>| {
                let generation = loads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                SigV4RuntimeConfig {
                    credentials_provider: Some(SharedCredentialsProvider::new(
                        CountingCredentialsProvider {
                            calls: calls.clone(),
                            access_key: format!("AKIDTINY{generation}"),
                            expiry: None,
                            expire_first_only: false,
                        },
                    )),
                }
            }
        };
        let transport = sigv4_test_transport(&clock, Rc::new(loader));
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async move {
                sign_once(&transport).await;
                assert_eq!(loads.load(std::sync::atomic::Ordering::SeqCst), 1);

                // Let the background task run repeatedly without advancing the
                // clock. A zero-duration sleep would reload on every yield.
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }
                assert_eq!(clock.now_ns(), 0);
                assert_eq!(
                    loads.load(std::sync::atomic::Ordering::SeqCst),
                    1,
                    "scheduler yields at one instant must not re-resolve credentials"
                );

                clock.advance_to(1);
                for _ in 0..8 {
                    tokio::task::yield_now().await;
                }
                assert_eq!(
                    loads.load(std::sync::atomic::Ordering::SeqCst),
                    2,
                    "the one-nanosecond deadline runs one full re-resolution"
                );
                assert_eq!(clock.now_ns(), 1);
            })
            .await;
    }

    /// The periodic re-resolution task swaps in a freshly loaded chain on the
    /// configured interval — independent of request traffic — and never
    /// re-polls the retired provider.
    #[test]
    fn sigv4_reresolution_replaces_the_chain_on_the_interval() {
        let clock = Rc::new(crate::clock::SimClock::new());
        let loads = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let calls: std::sync::Arc<
            std::sync::Mutex<Vec<std::sync::Arc<std::sync::atomic::AtomicUsize>>>,
        > = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let loader = {
            let loads = loads.clone();
            let calls = calls.clone();
            move |_profile: Option<&str>| {
                let generation = loads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let counter = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
                calls.lock().unwrap().push(counter.clone());
                SigV4RuntimeConfig {
                    credentials_provider: Some(SharedCredentialsProvider::new(
                        CountingCredentialsProvider {
                            calls: counter,
                            access_key: format!("AKIDGEN{generation}"),
                            expiry: None,
                            expire_first_only: false,
                        },
                    )),
                }
            }
        };
        let transport = sigv4_test_transport(&clock, Rc::new(loader));
        let clock_for_drive = clock.clone();
        clock.drive(Box::pin(async move {
            let authorization = sign_once(&transport).await;
            assert!(
                authorization.contains("Credential=AKIDGEN0/"),
                "{authorization}"
            );
            assert_eq!(loads.load(std::sync::atomic::Ordering::SeqCst), 1);
            // A second sign before the interval still serves the cache.
            let authorization = sign_once(&transport).await;
            assert!(
                authorization.contains("Credential=AKIDGEN0/"),
                "{authorization}"
            );
            assert_eq!(
                calls.lock().unwrap()[0].load(std::sync::atomic::Ordering::SeqCst),
                1
            );
            // Parking past the default 900 s interval lets the re-resolution
            // task fire while the body idles (traffic-independent cadence).
            clock_for_drive.clone().sleep(901_000_000_000).await;
            assert_eq!(
                loads.load(std::sync::atomic::Ordering::SeqCst),
                2,
                "the interval must have re-run the chain from scratch"
            );
            let authorization = sign_once(&transport).await;
            assert!(
                authorization.contains("Credential=AKIDGEN1/"),
                "after re-resolution the fresh generation signs: {authorization}"
            );
            assert_eq!(
                calls.lock().unwrap()[0].load(std::sync::atomic::Ordering::SeqCst),
                1,
                "the retired provider is never re-polled"
            );
            assert_eq!(
                calls.lock().unwrap()[1].load(std::sync::atomic::Ordering::SeqCst),
                1
            );
        }));
    }

    /// A failed re-resolution keeps the previous working credentials, and the
    /// next interval retries — the oracle's non-fatal background task.
    #[test]
    fn sigv4_reresolution_failure_retains_working_credentials() {
        let clock = Rc::new(crate::clock::SimClock::new());
        let loads = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let loader = move |_profile: Option<&str>| {
            let generation = loads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            SigV4RuntimeConfig {
                // Generation 1's provider fails; every other succeeds.
                credentials_provider: Some(SharedCredentialsProvider::new(
                    FailingOnceCredentialsProvider {
                        generation,
                        access_key: format!("AKIDGEN{generation}"),
                    },
                )),
            }
        };
        let transport = sigv4_test_transport(&clock, Rc::new(loader));
        let clock_for_drive = clock.clone();
        clock.drive(Box::pin(async move {
            let authorization = sign_once(&transport).await;
            assert!(
                authorization.contains("Credential=AKIDGEN0/"),
                "{authorization}"
            );
            // First interval: generation 1 fails, generation 0 stays live.
            clock_for_drive.clone().sleep(901_000_000_000).await;
            let authorization = sign_once(&transport).await;
            assert!(
                authorization.contains("Credential=AKIDGEN0/"),
                "a failed re-resolution retains the working credentials: {authorization}"
            );
            // Second interval: generation 2 succeeds and takes over.
            clock_for_drive.clone().sleep(900_000_000_000).await;
            let authorization = sign_once(&transport).await;
            assert!(
                authorization.contains("Credential=AKIDGEN2/"),
                "the next interval retries and succeeds: {authorization}"
            );
        }));
    }

    /// A provider that fails on one scripted generation and otherwise issues
    /// its generation-keyed credentials.
    #[derive(Debug)]
    struct FailingOnceCredentialsProvider {
        generation: usize,
        access_key: String,
    }

    impl ProvideCredentials for FailingOnceCredentialsProvider {
        fn provide_credentials<'a>(
            &'a self,
        ) -> aws_credential_types::provider::future::ProvideCredentials<'a>
        where
            Self: 'a,
        {
            let access_key = self.access_key.clone();
            let generation = self.generation;
            aws_credential_types::provider::future::ProvideCredentials::new(async move {
                if generation == 1 {
                    return Err(
                        aws_credential_types::provider::error::CredentialsError::provider_error(
                            "scripted re-resolution failure",
                        ),
                    );
                }
                Ok(aws_credential_types::Credentials::new(
                    access_key,
                    "counting-secret",
                    None,
                    None,
                    "counting-stub",
                ))
            })
        }
    }

    /// A signing future aborted mid-resolution releases the singleflight
    /// slot: the next sign resolves instead of parking forever.
    #[tokio::test]
    async fn sigv4_aborted_resolution_releases_the_singleflight() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let gate = std::sync::Arc::new(tokio::sync::Semaphore::new(0));
                let clock = Rc::new(crate::clock::SimClock::new());
                let loader = {
                    let calls = calls.clone();
                    let gate = gate.clone();
                    move |_profile: Option<&str>| SigV4RuntimeConfig {
                        credentials_provider: Some(SharedCredentialsProvider::new(
                            GatedCredentialsProvider {
                                calls: calls.clone(),
                                access_key: "AKIDABORT".to_owned(),
                                expiry: None,
                                expire_first_only: false,
                                gate: gate.clone(),
                            },
                        )),
                    }
                };
                let transport = Rc::new(sigv4_test_transport(&clock, Rc::new(loader)));
                let first = tokio::task::spawn_local({
                    let transport = transport.clone();
                    async move { sign_once(&transport).await }
                });
                for _ in 0..3 {
                    tokio::task::yield_now().await;
                }
                assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
                // Abort the owner mid-resolution; the guard must release the
                // slot even though no result ever lands.
                first.abort();
                for _ in 0..3 {
                    tokio::task::yield_now().await;
                }
                gate.add_permits(1);
                let second = tokio::task::spawn_local({
                    let transport = transport.clone();
                    async move { sign_once(&transport).await }
                });
                for _ in 0..6 {
                    tokio::task::yield_now().await;
                }
                assert!(
                    second.is_finished(),
                    "a sign after the aborted owner must resolve, not park on the stranded slot"
                );
                let authorization = second.await.expect("second sign joins");
                assert!(
                    authorization.contains("Credential=AKIDABORT/"),
                    "{authorization}"
                );
                assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
            })
            .await;
    }

    /// A provider whose resolutions suspend until the test releases them.
    /// Gated on a semaphore so there is no missed-signal race: the permit
    /// persists until the resolution acquires it.
    #[derive(Debug)]
    struct GatedCredentialsProvider {
        calls: std::sync::Arc<std::sync::atomic::AtomicUsize>,
        access_key: String,
        expiry: Option<std::time::SystemTime>,
        /// When set, only the first issued credential carries the expiry, so a
        /// refreshed pair signs cleanly after the refresh.
        expire_first_only: bool,
        gate: std::sync::Arc<tokio::sync::Semaphore>,
    }

    impl ProvideCredentials for GatedCredentialsProvider {
        fn provide_credentials<'a>(
            &'a self,
        ) -> aws_credential_types::provider::future::ProvideCredentials<'a>
        where
            Self: 'a,
        {
            let prior = self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let access_key = self.access_key.clone();
            let expiry = match self.expiry {
                Some(expiry) if !(self.expire_first_only && prior > 0) => Some(expiry),
                _ => None,
            };
            let gate = self.gate.clone();
            aws_credential_types::provider::future::ProvideCredentials::new(async move {
                // `forget` consumes the permit: a permit released for one
                // resolution must not silently un-gate the next.
                gate.acquire().await.expect("test gate stays open").forget();
                Ok(aws_credential_types::Credentials::new(
                    access_key,
                    "gated-secret",
                    None,
                    expiry,
                    "gated-stub",
                ))
            })
        }
    }

    /// A cold-start concurrency burst makes exactly one provider call: every
    /// sign after the first parks on the in-flight resolution and serves the
    /// cached result (the oracle's botocore refresh is likewise lock-guarded).
    #[tokio::test]
    async fn sigv4_cold_burst_resolution_is_singleflight() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let gate = std::sync::Arc::new(tokio::sync::Semaphore::new(0));
                let clock = Rc::new(crate::clock::SimClock::new());
                let loader = {
                    let calls = calls.clone();
                    let gate = gate.clone();
                    move |_profile: Option<&str>| SigV4RuntimeConfig {
                        credentials_provider: Some(SharedCredentialsProvider::new(
                            GatedCredentialsProvider {
                                calls: calls.clone(),
                                access_key: "AKIDBURST".to_owned(),
                                expiry: None,
                                expire_first_only: false,
                                gate: gate.clone(),
                            },
                        )),
                    }
                };
                let transport = Rc::new(sigv4_test_transport(&clock, Rc::new(loader)));
                let burst = tokio::task::spawn_local({
                    let transport = transport.clone();
                    async move {
                        let signs = (0..8).map(|_| sign_once(&transport)).collect::<Vec<_>>();
                        futures::future::join_all(signs).await
                    }
                });
                // Let every sign reach its park point before judging.
                for _ in 0..4 {
                    tokio::task::yield_now().await;
                }
                assert_eq!(
                    calls.load(std::sync::atomic::Ordering::SeqCst),
                    1,
                    "an eight-sign cold burst must resolve the chain once"
                );
                gate.add_permits(1);
                let headers = burst.await.expect("burst completes");
                assert!(
                    headers
                        .iter()
                        .all(|authorization| authorization.contains("Credential=AKIDBURST/")),
                    "{headers:?}"
                );
                assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);
            })
            .await;
    }

    /// The same singleflight covers the expiry-refresh path: a burst arriving
    /// while the cached pair is stale makes one refresh call, not N.
    #[tokio::test]
    async fn sigv4_expiry_refresh_burst_is_singleflight() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
                let gate = std::sync::Arc::new(tokio::sync::Semaphore::new(0));
                let clock = Rc::new(crate::clock::SimClock::new());
                // Anchor UTC epoch is 1_800_000_000 s; issued credentials
                // expire 500 s after it. The burst lands at +480 s, inside the
                // 30 s skew, before the 900 s re-resolution interval fires.
                let expiry = std::time::SystemTime::UNIX_EPOCH
                    + std::time::Duration::from_secs(1_800_000_000 + 500);
                let loader = {
                    let calls = calls.clone();
                    let gate = gate.clone();
                    move |_profile: Option<&str>| SigV4RuntimeConfig {
                        credentials_provider: Some(SharedCredentialsProvider::new(
                            GatedCredentialsProvider {
                                calls: calls.clone(),
                                access_key: "AKIDEXPIREBURST".to_owned(),
                                expiry: Some(expiry),
                                expire_first_only: true,
                                gate: gate.clone(),
                            },
                        )),
                    }
                };
                let transport = Rc::new(sigv4_test_transport(&clock, Rc::new(loader)));
                // Cold resolve (gated) to seed the cache.
                let seed = tokio::task::spawn_local({
                    let transport = transport.clone();
                    async move { sign_once(&transport).await }
                });
                for _ in 0..3 {
                    tokio::task::yield_now().await;
                }
                gate.add_permits(1);
                seed.await.expect("seed sign completes");
                assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 1);

                clock.advance_to(480_000_000_000);
                let burst = tokio::task::spawn_local({
                    let transport = transport.clone();
                    async move {
                        let signs = (0..8).map(|_| sign_once(&transport)).collect::<Vec<_>>();
                        futures::future::join_all(signs).await
                    }
                });
                for _ in 0..4 {
                    tokio::task::yield_now().await;
                }
                assert_eq!(
                    calls.load(std::sync::atomic::Ordering::SeqCst),
                    2,
                    "an eight-sign burst on stale credentials refreshes once"
                );
                gate.add_permits(1);
                burst.await.expect("burst completes");
                assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), 2);
            })
            .await;
    }

    /// Distinct profiles keep distinct chains: a burst on each profile makes
    /// one provider call per profile, and neither serves the other's cache.
    #[tokio::test]
    async fn sigv4_profiles_resolve_independently() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let calls: std::sync::Arc<
                    std::sync::Mutex<
                        std::collections::BTreeMap<
                            String,
                            std::sync::Arc<std::sync::atomic::AtomicUsize>,
                        >,
                    >,
                > = std::sync::Arc::new(std::sync::Mutex::new(std::collections::BTreeMap::new()));
                let clock = Rc::new(crate::clock::SimClock::new());
                let loader = {
                    let calls = calls.clone();
                    move |profile: Option<&str>| {
                        let name = profile.unwrap_or("<default>").to_owned();
                        let counter = calls
                            .lock()
                            .unwrap()
                            .entry(name.clone())
                            .or_insert_with(|| {
                                std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0))
                            })
                            .clone();
                        SigV4RuntimeConfig {
                            credentials_provider: Some(SharedCredentialsProvider::new(
                                CountingCredentialsProvider {
                                    calls: counter,
                                    access_key: format!("AKID{}", name.to_uppercase()),
                                    expiry: None,
                                    expire_first_only: false,
                                },
                            )),
                        }
                    }
                };
                let transport = Rc::new(sigv4_test_transport(&clock, Rc::new(loader)));
                // The futures borrow the outer Rc, which outlives join_all.
                let signs = ["a", "b"].into_iter().flat_map(|profile| {
                    (0..4)
                        .map(|_| sign_once_with_profile(&transport, Some(profile)))
                        .collect::<Vec<_>>()
                });
                let results = futures::future::join_all(signs).await;
                assert!(results[0].contains("Credential=AKIDA/"), "{}", results[0]);
                assert!(results[4].contains("Credential=AKIDB/"), "{}", results[4]);
                let calls = calls.lock().unwrap();
                assert_eq!(calls["a"].load(std::sync::atomic::Ordering::SeqCst), 1);
                assert_eq!(calls["b"].load(std::sync::atomic::Ordering::SeqCst), 1);
            })
            .await;
    }

    /// A refresh that started under a retired chain never overwrites the
    /// re-resolved generation's cached credentials: the retired pair signs the
    /// in-flight request but is not cached. (The re-resolution task exists
    /// only after a first successful resolution — the oracle starts it at
    /// signer init — so the test seeds a completed resolution before starting
    /// the gated refresh.)
    #[test]
    fn sigv4_reresolution_discards_a_retired_generations_in_flight_refresh() {
        let clock = Rc::new(crate::clock::SimClock::new());
        let loads = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let gate = std::sync::Arc::new(tokio::sync::Semaphore::new(0));
        let retired_calls = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
        // The retired chain's first pair expires at anchor+500 s so a later
        // sign refreshes; its refreshed pair is non-expiring so the in-flight
        // request still signs cleanly when it lands.
        let expiry =
            std::time::SystemTime::UNIX_EPOCH + std::time::Duration::from_secs(1_800_000_000 + 500);
        let loader = {
            let loads = loads.clone();
            let gate = gate.clone();
            let retired_calls = retired_calls.clone();
            move |_profile: Option<&str>| {
                let generation = loads.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                let credentials_provider: SharedCredentialsProvider = if generation == 0 {
                    SharedCredentialsProvider::new(GatedCredentialsProvider {
                        calls: retired_calls.clone(),
                        access_key: "AKIDRETIRED".to_owned(),
                        expiry: Some(expiry),
                        expire_first_only: true,
                        gate: gate.clone(),
                    })
                } else {
                    SharedCredentialsProvider::new(CountingCredentialsProvider {
                        calls: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
                        access_key: format!("AKIDGEN{generation}"),
                        expiry: None,
                        expire_first_only: false,
                    })
                };
                SigV4RuntimeConfig {
                    credentials_provider: Some(credentials_provider),
                }
            }
        };
        let transport = Rc::new(sigv4_test_transport(&clock, Rc::new(loader)));
        let clock_for_drive = clock.clone();
        clock.drive(Box::pin(async move {
            // Seed the cell: one completed resolution (also starts the
            // re-resolution task).
            let seed = tokio::task::spawn_local({
                let transport = transport.clone();
                async move { sign_once(&transport).await }
            });
            for _ in 0..3 {
                tokio::task::yield_now().await;
            }
            gate.add_permits(1);
            seed.await.expect("seed sign completes");
            assert_eq!(retired_calls.load(std::sync::atomic::Ordering::SeqCst), 1);

            // At +480 s the seeded pair is inside the expiry skew: this sign
            // starts a refresh through the retired chain that suspends on the
            // gate.
            clock_for_drive.clone().sleep(480_000_000_000).await;
            let sign = tokio::task::spawn_local({
                let transport = transport.clone();
                async move { sign_once(&transport).await }
            });
            for _ in 0..3 {
                tokio::task::yield_now().await;
            }
            assert_eq!(retired_calls.load(std::sync::atomic::Ordering::SeqCst), 2);
            assert!(
                !sign.is_finished(),
                "the refresh must be parked on the gate before the swap"
            );

            // The 900 s re-resolution interval fires while the retired chain's
            // refresh is still in flight.
            clock_for_drive.clone().sleep(421_000_000_000).await;
            assert_eq!(
                loads.load(std::sync::atomic::Ordering::SeqCst),
                2,
                "the interval must have re-run the chain from scratch"
            );
            assert!(
                !sign.is_finished(),
                "the refresh must still be in flight after the swap"
            );
            // Release the retired resolution; it signs its request with the
            // retired credentials but must not displace the new generation.
            gate.add_permits(1);
            let authorization = sign.await.expect("the in-flight sign completes");
            assert!(
                authorization.contains("Credential=AKIDRETIRED/"),
                "{authorization}"
            );
            let authorization = sign_once(&transport).await;
            assert!(
                authorization.contains("Credential=AKIDGEN1/"),
                "the re-resolved generation owns the cache: {authorization}"
            );
            assert_eq!(
                retired_calls.load(std::sync::atomic::Ordering::SeqCst),
                2,
                "the retired provider is never re-polled after the swap"
            );
        }));
    }
}
