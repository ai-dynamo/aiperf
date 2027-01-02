// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prepared endpoint-local control hooks over profile-bound endpoint-control HTTP.

use std::cell::{Cell, RefCell};
use std::collections::BTreeSet;
use std::fmt::{self, Debug, Formatter};
use std::rc::Rc;
use std::sync::Arc;

use anyhow::{Context, Result, anyhow, ensure};
use serde::Deserialize;
use tracing::warn;
use url::Url;

use aiperf_core::clock::Clock;
use aiperf_core::endpoints::profile_validation::ValidatedEndpointProfileV2;
use aiperf_core::model::exchange::endpoint::EndpointAuthType;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::registry::registry_id::RegistryId as EndpointId;
use aiperf_core::transport_http_wire::config::defaults::AmbientProxyOrigin;
use aiperf_core::transport_http_wire::models::HttpVersion;
use aiperf_core::transport_http_wire::sigv4::SigV4Request;
use aiperf_core::transport_sdk::proxy::ProxyConfig;
use aiperf_workloads::graph::replay::ReplayRunIdentity;
use aiperf_workloads::timing::LocalPhaseFuture;
use {
    crate::endpoint_control::EndpointControlBody,
    crate::endpoint_control::EndpointControlCredentialReference,
    crate::endpoint_control::EndpointControlHttp,
    crate::endpoint_control::EndpointControlHttpErrorKind,
    crate::endpoint_control::EndpointControlHttpProvider,
    crate::endpoint_control::EndpointControlMethod,
    crate::endpoint_control::EndpointControlRequest,
    crate::endpoint_control::EndpointControlTlsReference,
    crate::endpoint_control::LocalCancellationSignal,
    crate::endpoint_control::ResolvedRequestHeaders,
    crate::endpoint_control::ValidatedEndpointControlProfile,
};
use {
    aiperf_core::endpoints::RawEndpointConfig, aiperf_core::endpoints::ResetKvCacheConfig,
    aiperf_core::endpoints::ServerProfilerConfig,
    aiperf_core::endpoints::auth_headers_for_endpoint,
};
use {
    aiperf_core::transport_http_wire::config::ClientConfig,
    aiperf_core::transport_http_wire::config::PreparedTlsClientConfig,
};
use {
    aiperf_workloads::graph::tools::ContainerRuntime,
    aiperf_workloads::graph::tools::cleanup_recorded_agent_containers,
};

const DEFAULT_CONTROL_HOOK_TIMEOUT_NS: i64 = 30_000_000_000;
const DEFAULT_RESET_KV_CACHE_MAX_RETRY_NS: i64 = 60_000_000_000;
const RETRY_BACKOFF_INITIAL_NS: i64 = 1_000_000_000;
const RETRY_BACKOFF_CAP_NS: i64 = 8_000_000_000;
/// Statuses a busy server uses to say "try again" rather than "no".
const RESET_KV_CACHE_RETRYABLE_STATUS_CODES: [u16; 4] = [409, 423, 429, 503];
const DEFAULT_RESET_KV_CACHE_PATH: &str = "/reset_prefix_cache";
const DEFAULT_SERVER_PROFILER_START_PATH: &str = "/start_profile";
const DEFAULT_SERVER_PROFILER_STOP_PATH: &str = "/stop_profile";
const CONTROL_RESPONSE_MAX_BYTES: usize = 64 * 1024;

type PreparedEndpointControlHandles = (Vec<Rc<dyn EndpointControlHttp>>, Vec<String>);

/// Perform restart or signal cleanup for exactly one persisted replay run.
pub async fn cleanup_recorded_agent_docker_on_shutdown(
    runtime: &dyn ContainerRuntime,
    run_identity: &ReplayRunIdentity,
) -> Result<()> {
    cleanup_recorded_agent_containers(runtime, run_identity.label())
        .await
        .map_err(anyhow::Error::from)
}

/// Aggregate outcome for one logical control-hook invocation.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct ControlHookOutcome {
    /// Number of endpoint-local control requests that completed successfully.
    pub request_count: usize,
}

/// Prepared reset-kv-cache hook bound to one run clock and endpoint handle set.
#[derive(Clone)]
pub struct PreparedResetKvCacheHook {
    pub timeout_ns: i64,
    pub path: String,
    shown_path: String,
    /// Budget for *starting* retry trials against one endpoint origin; a
    /// final trial begun just inside it still runs for up to `timeout_ns`.
    pub max_retry_ns: i64,
    pub handles: Vec<Rc<dyn EndpointControlHttp>>,
    clock: Rc<dyn Clock>,
    target_urls: Vec<String>,
}

impl PreparedResetKvCacheHook {
    /// Display the normalized control path that will be requested.
    pub fn display_path(&self) -> &str {
        &self.shown_path
    }
}

impl Debug for PreparedResetKvCacheHook {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedResetKvCacheHook")
            .field("timeout_ns", &self.timeout_ns)
            .field("path", &self.shown_path)
            .field("max_retry_ns", &self.max_retry_ns)
            .field("handle_count", &self.handles.len())
            .field("target_urls", &self.target_urls)
            .finish()
    }
}

/// Prepared server-profiler hook bound to one run clock and endpoint handle set.
#[derive(Clone)]
pub struct PreparedServerProfilerHook {
    pub timeout_ns: i64,
    pub start_path: String,
    pub stop_path: String,
    shown_start_path: String,
    shown_stop_path: String,
    pub handles: Vec<Rc<dyn EndpointControlHttp>>,
    clock: Rc<dyn Clock>,
    target_urls: Vec<String>,
    start_body: Option<bytes::Bytes>,
}

impl PreparedServerProfilerHook {
    /// Display the normalized control path used to start profiling.
    pub fn display_start_path(&self) -> &str {
        &self.shown_start_path
    }

    /// Display the normalized control path used to stop profiling.
    pub fn display_stop_path(&self) -> &str {
        &self.shown_stop_path
    }

    /// Build a request-free hook for ownership-state tests.
    #[cfg(any(test, feature = "test-util"))]
    pub fn empty_for_test(clock: Rc<dyn Clock>) -> Self {
        Self {
            timeout_ns: DEFAULT_CONTROL_HOOK_TIMEOUT_NS,
            start_path: DEFAULT_SERVER_PROFILER_START_PATH.to_owned(),
            stop_path: DEFAULT_SERVER_PROFILER_STOP_PATH.to_owned(),
            shown_start_path: DEFAULT_SERVER_PROFILER_START_PATH.to_owned(),
            shown_stop_path: DEFAULT_SERVER_PROFILER_STOP_PATH.to_owned(),
            handles: Vec::new(),
            clock,
            target_urls: Vec::new(),
            start_body: None,
        }
    }
}

impl Debug for PreparedServerProfilerHook {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedServerProfilerHook")
            .field("timeout_ns", &self.timeout_ns)
            .field("start_path", &self.shown_start_path)
            .field("stop_path", &self.shown_stop_path)
            .field("handle_count", &self.handles.len())
            .field("target_urls", &self.target_urls)
            .field(
                "start_body_bytes",
                &self.start_body.as_ref().map(bytes::Bytes::len),
            )
            .finish()
    }
}

/// Run-local ownership of one server-profiler session across overlapping phases.
///
/// Local transition flags serialize start/stop operations without holding a lock
/// across network I/O. Forced stops cancel the active transition and take priority.
pub struct ServerProfilerCoordinator {
    hook: PreparedServerProfilerHook,
    owners: Cell<usize>,
    /// Successfully started origins, including a prefix whose startup future is
    /// cancelled before it can acquire phase ownership.
    started_origins: RefCell<Vec<usize>>,
    transition_active: Cell<bool>,
    pending_force_stops: Cell<usize>,
    active_cancellation: RefCell<Option<LocalCancellationSignal>>,
    transition_notify: tokio::sync::Notify,
}

struct ProfilerTransition {
    coordinator: Rc<ServerProfilerCoordinator>,
    cancellation: LocalCancellationSignal,
}

impl ProfilerTransition {
    fn cancellation(&self) -> &LocalCancellationSignal {
        &self.cancellation
    }
}

impl Drop for ProfilerTransition {
    fn drop(&mut self) {
        self.coordinator.active_cancellation.borrow_mut().take();
        self.coordinator.transition_active.set(false);
        self.coordinator.transition_notify.notify_waiters();
    }
}

struct ForceStopRequest {
    coordinator: Rc<ServerProfilerCoordinator>,
}

impl ForceStopRequest {
    fn new(coordinator: Rc<ServerProfilerCoordinator>) -> Result<Self> {
        let pending = coordinator
            .pending_force_stops
            .get()
            .checked_add(1)
            .ok_or_else(|| anyhow!("server profiler forced-stop request overflow"))?;
        coordinator.pending_force_stops.set(pending);
        Ok(Self { coordinator })
    }
}

impl Drop for ForceStopRequest {
    fn drop(&mut self) {
        let pending = self.coordinator.pending_force_stops.get();
        self.coordinator
            .pending_force_stops
            .set(pending.saturating_sub(1));
        self.coordinator.transition_notify.notify_waiters();
    }
}

impl ServerProfilerCoordinator {
    /// Bind one prepared hook to a fresh run-local ownership set.
    pub fn new(hook: PreparedServerProfilerHook) -> Self {
        Self {
            hook,
            owners: Cell::new(0),
            started_origins: RefCell::new(Vec::new()),
            transition_active: Cell::new(false),
            pending_force_stops: Cell::new(0),
            active_cancellation: RefCell::new(None),
            transition_notify: tokio::sync::Notify::new(),
        }
    }

    fn claim_transition(self: &Rc<Self>) -> ProfilerTransition {
        self.transition_active.set(true);
        let cancellation = LocalCancellationSignal::new();
        self.active_cancellation
            .borrow_mut()
            .replace(cancellation.clone());
        ProfilerTransition {
            coordinator: self.clone(),
            cancellation,
        }
    }

    async fn begin_transition(self: &Rc<Self>) -> ProfilerTransition {
        loop {
            let notified = self.transition_notify.notified();
            if !self.transition_active.get() && self.pending_force_stops.get() == 0 {
                return self.claim_transition();
            }
            notified.await;
        }
    }

    async fn begin_forced_transition(self: &Rc<Self>) -> ProfilerTransition {
        loop {
            let notified = self.transition_notify.notified();
            if !self.transition_active.get() {
                return self.claim_transition();
            }
            if let Some(cancellation) = self.active_cancellation.borrow().clone() {
                cancellation.stop(self.hook.clock.now_ns());
            }
            notified.await;
        }
    }

    /// Acquire profiler ownership for one phase after its setup gate opens.
    pub fn acquire(self: &Rc<Self>) -> LocalPhaseFuture<Result<()>> {
        let coordinator = self.clone();
        Box::pin(async move {
            let transition = coordinator.begin_transition().await;
            let cancellation = transition.cancellation();
            let hook = &coordinator.hook;
            let started = &coordinator.started_origins;
            let owner_count = coordinator.owners.get();
            if owner_count == 0 {
                // Stop remains warning-only: retry every retained origin, then
                // reuse any still-running origins instead of starting them twice.
                if let Err(stop_error) =
                    stop_owned_server_profiler(hook, started, cancellation).await
                {
                    warn!(
                        error = %stop_error,
                        "server profiler stop retry failed before reacquisition"
                    );
                }
                if let Err(start_error) =
                    start_owned_server_profiler(hook, started, cancellation).await
                {
                    // A forced stop owns rollback after cancelling this transition;
                    // issuing rollback here would duplicate its stop requests.
                    if !cancellation.is_stopped()
                        && let Err(stop_error) =
                            stop_owned_server_profiler(hook, started, cancellation).await
                    {
                        warn!(
                            error = %stop_error,
                            "server profiler rollback failed after startup error"
                        );
                    }
                    return Err(start_error);
                }
            }
            let next_count = owner_count
                .checked_add(1)
                .ok_or_else(|| anyhow!("server profiler ownership count overflow"))?;
            coordinator.owners.set(next_count);
            Ok(())
        })
    }

    /// Release one drained phase and stop the profiler after the last owner.
    pub fn release(self: &Rc<Self>) -> LocalPhaseFuture<Result<()>> {
        let coordinator = self.clone();
        Box::pin(async move {
            let transition = coordinator.begin_transition().await;
            let owner_count = coordinator.owners.get();
            ensure!(
                owner_count > 0,
                "server profiler ownership released without an active owner"
            );
            coordinator.owners.set(owner_count - 1);
            if owner_count == 1 {
                stop_owned_server_profiler(
                    &coordinator.hook,
                    &coordinator.started_origins,
                    transition.cancellation(),
                )
                .await?;
            }
            Ok(())
        })
    }

    /// Stop every started profiler at a terminal run barrier, including a
    /// partially started session whose acquisition failed or was cancelled.
    pub fn force_stop(self: &Rc<Self>) -> LocalPhaseFuture<Result<()>> {
        let coordinator = self.clone();
        Box::pin(async move {
            let _request = ForceStopRequest::new(coordinator.clone())?;
            let transition = coordinator.begin_forced_transition().await;
            coordinator.owners.set(0);
            stop_owned_server_profiler(
                &coordinator.hook,
                &coordinator.started_origins,
                transition.cancellation(),
            )
            .await
        })
    }

    /// Whether at least one phase currently owns the profiler.
    pub fn has_owners(&self) -> bool {
        self.owners.get() > 0
    }

    /// Whether phase ownership or acknowledged start custody still needs stop.
    pub fn needs_stop(&self) -> bool {
        self.has_owners() || !self.started_origins.borrow().is_empty()
    }
}

/// Prepared endpoint-local control hooks shared by reset and profiler lifecycles.
pub struct PreparedEndpointControlHooks {
    pub reset_kv_cache: Option<PreparedResetKvCacheHook>,
    pub server_profiler: Option<PreparedServerProfilerHook>,
}

impl Debug for PreparedEndpointControlHooks {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("PreparedEndpointControlHooks")
            .field("reset_kv_cache", &self.reset_kv_cache)
            .field("server_profiler", &self.server_profiler)
            .finish()
    }
}

/// Narrow re-decode of the authored `endpoint` section this hook path needs.
///
/// `api_key` and `headers` are the same authored values the decoded payload
/// already carries for the inference transport; the hook path must read them to
/// authenticate its control POSTs the way inference does. The type deliberately
/// derives no `Debug`, so a decoded credential has no debug surface.
///
/// The dial-policy members (`uds_path`, the authored TLS material paths, and
/// the proxy opt-ins) are carried as well: reset POSTs target inference and
/// profiler POSTs use the same dial policy on either inference or separately
/// authored origins, so dropping them would silently dial a different
/// transport than the run authored. `control_hook_dial_policy`
/// resolves them and refuses the combinations a Unix-domain socket would drop.
#[derive(Clone, Deserialize)]
struct ControlHookProfileValue {
    #[serde(rename = "type")]
    endpoint_id: String,
    urls: Vec<String>,
    #[serde(default)]
    api_key: Option<String>,
    #[serde(default)]
    auth_type: Option<EndpointAuthType>,
    #[serde(default)]
    aws_region: Option<String>,
    #[serde(default)]
    aws_profile: Option<String>,
    #[serde(default)]
    aws_service: Option<String>,
    #[serde(default)]
    headers: aiperf_core::model::exchange::headers::HeaderList,
    timeout_seconds: f64,
    ssl_verify: bool,
    #[serde(default)]
    http2: bool,
    connection_limit: usize,
    keepalive_timeout: f64,
    #[serde(default)]
    max_connect_retries: u32,
    #[serde(default)]
    connect_retry_backoff_seconds: f64,
    #[serde(default)]
    uds_path: Option<String>,
    #[serde(default)]
    ssl_ca_bundle_path: Option<String>,
    #[serde(default)]
    ssl_client_cert_path: Option<String>,
    #[serde(default)]
    ssl_client_key_path: Option<String>,
    #[serde(default)]
    proxy: Option<String>,
    #[serde(default)]
    proxy_from_env: bool,
    #[serde(default)]
    reset_kv_cache: Option<ResetKvCacheConfig>,
    #[serde(default)]
    server_profiler: Option<ServerProfilerConfig>,
}

/// Prepare shared endpoint-local control hooks against one profile-local provider.
pub fn prepare_endpoint_control_hooks(
    clock: Rc<dyn Clock>,
    endpoint_control: &dyn EndpointControlHttpProvider,
    profile: &ValidatedEndpointProfileV2,
) -> Result<PreparedEndpointControlHooks> {
    if profile.config.reset_kv_cache.is_none() && profile.config.server_profiler.is_none() {
        return Ok(PreparedEndpointControlHooks {
            reset_kv_cache: None,
            server_profiler: None,
        });
    }
    // Runtime credentials are deliberately excluded from RawEndpointConfig's
    // serialization; collect them before building display-only control paths.
    let path_secrets =
        aiperf_core::model::exchange::redact::endpoint_secret_values_from_credentials(
            profile.config.api_key.as_deref().into_iter().chain(
                profile
                    .config
                    .headers
                    .iter()
                    .filter(|(name, _)| {
                        aiperf_core::model::exchange::redact::is_sensitive_header_name(
                            &name.to_lowercase(),
                        ) || profile
                            .config
                            .sensitive_header_names
                            .contains(&name.to_ascii_lowercase())
                    })
                    .map(|(_, value)| value.as_str()),
            ),
        )
        .union(&profile.config.secret_values());
    let request_headers = control_hook_request_headers(profile)?;
    let sigv4 = control_hook_sigv4(&profile.config)?;
    let profiler_uses_inference_origins = profile
        .config
        .server_profiler
        .as_ref()
        .is_some_and(|config| config.urls.is_none());
    let (handles, target_urls) =
        if profile.config.reset_kv_cache.is_some() || profiler_uses_inference_origins {
            prepare_handles(
                endpoint_control,
                &profile.config.urls,
                &profile.client,
                &request_headers,
                sigv4.as_ref(),
            )?
        } else {
            (Vec::new(), Vec::new())
        };
    let reset_kv_cache = profile
        .config
        .reset_kv_cache
        .as_ref()
        .map(|config| prepare_reset_hook(config, &handles, &target_urls, &clock, &path_secrets))
        .transpose()?;
    let server_profiler = profile
        .config
        .server_profiler
        .as_ref()
        .map(|config| {
            if let Some(urls) = &config.urls {
                aiperf_core::config::model::endpoint::validate_server_profiler_urls(urls)
                    .map_err(|error| anyhow!(error.to_string()))?;
                let (profiler_handles, profiler_urls) = prepare_handles(
                    endpoint_control,
                    urls,
                    &profile.client,
                    &request_headers,
                    sigv4.as_ref(),
                )?;
                prepare_server_profiler_hook(
                    config,
                    &profiler_handles,
                    &profiler_urls,
                    &clock,
                    &path_secrets,
                )
            } else {
                prepare_server_profiler_hook(config, &handles, &target_urls, &clock, &path_secrets)
            }
        })
        .transpose()?;
    Ok(PreparedEndpointControlHooks {
        reset_kv_cache,
        server_profiler,
    })
}

/// Prepare shared endpoint-local control hooks from one authored endpoint-profile object.
pub fn prepare_endpoint_control_hooks_from_profile_value(
    clock: Rc<dyn Clock>,
    endpoint_control: &dyn EndpointControlHttpProvider,
    profile_value: &serde_json::Value,
) -> Result<PreparedEndpointControlHooks> {
    prepare_endpoint_control_hooks(
        clock,
        endpoint_control,
        &validated_profile_from_value(profile_value)?,
    )
}

/// Execute one prepared reset-kv-cache hook across every endpoint-local handle.
///
/// A transport failure, a deadline expiry, or a transient-busy status is
/// retried per origin with bounded exponential backoff inside
/// [`PreparedResetKvCacheHook::max_retry_ns`]; any other non-2xx fails fast.
pub fn run_reset_kv_cache(
    hook: &PreparedResetKvCacheHook,
) -> LocalPhaseFuture<Result<ControlHookOutcome>> {
    let plan = ControlHookPlan {
        kind: "reset_kv_cache",
        path: hook.path.clone(),
        shown_path: hook.shown_path.clone(),
        timeout_ns: hook.timeout_ns,
        max_retry_ns: hook.max_retry_ns,
        retryable_status_codes: &RESET_KV_CACHE_RETRYABLE_STATUS_CODES,
        body: EndpointControlBody::Empty,
    };
    let handles = hook.handles.clone();
    let clock = hook.clock.clone();
    let target_urls = hook.target_urls.clone();
    Box::pin(async move { execute_control_hook(plan, handles, target_urls, clock).await })
}

/// Resolve the run's SigV4 credential chain eagerly before a control hook
/// signs its first request.
///
/// The controller-owned reset hook runs before the engine's startup preflight
/// and its transport failures are retryable (signing failures map to the
/// retryable `Transport` class, retried up to
/// `DEFAULT_RESET_KV_CACHE_MAX_RETRY_NS`), so without this check a run whose
/// AWS credentials cannot resolve burns the 60 s retry budget before failing.
/// The oracle resolves credentials at signer initialization, before any
/// request (`SigV4RequestSigner._init_credentials`), so the
/// hook path fails fast with the oracle diagnostic instead.
pub async fn preflight_control_hook_sigv4(
    run: &aiperf_core::config::model::BenchmarkRun,
) -> Result<()> {
    let Some(endpoint) = run.cfg.endpoint.as_ref() else {
        return Ok(());
    };
    if endpoint.auth_type != Some(EndpointAuthType::Sigv4) {
        return Ok(());
    }
    aiperf_core::transport_http_wire::transport::http_transport::preflight_sigv4_credentials(
        endpoint.aws_profile.as_deref(),
    )
    .await
    .map_err(|error| anyhow::anyhow!(error.to_string()))
}

/// Start each origin in order and retain every acknowledged success immediately,
/// so cancelling between origins cannot discard cleanup custody.
async fn start_owned_server_profiler(
    hook: &PreparedServerProfilerHook,
    started_origins: &RefCell<Vec<usize>>,
    cancellation: &LocalCancellationSignal,
) -> Result<()> {
    let plan = ControlHookPlan::single_attempt(
        "server_profiler.start",
        hook.start_path.clone(),
        hook.shown_start_path.clone(),
        hook.timeout_ns,
        hook.start_body
            .clone()
            .map_or(EndpointControlBody::Empty, EndpointControlBody::Json),
    );
    for (index, (handle, target_url)) in hook.handles.iter().zip(&hook.target_urls).enumerate() {
        if started_origins.borrow().contains(&index) {
            continue;
        }
        execute_control_hook_request(
            &plan,
            handle.as_ref(),
            index,
            target_url,
            &hook.clock,
            cancellation,
        )
        .await?;
        started_origins.borrow_mut().push(index);
    }
    Ok(())
}

/// Attempt every started origin, retaining only failed stops for later cleanup.
/// Successful stops remove their own identities so a successor cannot be removed.
async fn stop_owned_server_profiler(
    hook: &PreparedServerProfilerHook,
    started_origins: &RefCell<Vec<usize>>,
    cancellation: &LocalCancellationSignal,
) -> Result<()> {
    let plan = ControlHookPlan::single_attempt(
        "server_profiler.stop",
        hook.stop_path.clone(),
        hook.shown_stop_path.clone(),
        hook.timeout_ns,
        EndpointControlBody::Empty,
    );
    let indices = started_origins.borrow().clone();
    let mut failures = Vec::new();
    for index in indices {
        match execute_control_hook_request(
            &plan,
            hook.handles[index].as_ref(),
            index,
            &hook.target_urls[index],
            &hook.clock,
            cancellation,
        )
        .await
        {
            Ok(()) => started_origins
                .borrow_mut()
                .retain(|started_index| *started_index != index),
            Err(error) => failures.push(error),
        }
    }
    if failures.is_empty() {
        return Ok(());
    }
    let details = failures
        .iter()
        .map(|error| format!("{error:#}"))
        .collect::<Vec<_>>()
        .join("; ");
    Err(anyhow!(
        "server profiler stop failed for {} origin(s): {details}",
        failures.len()
    ))
}

/// Resolve the authored auth and custom headers every control POST must carry.
///
/// Inference and separate profiler origins use the endpoint's own credentials:
/// bearer auth, or
/// Anthropic Messages `x-api-key` plus `anthropic-version`, plus any authored
/// `endpoint.headers` a gateway requires.
fn control_hook_request_headers(
    profile: &ValidatedEndpointProfileV2,
) -> Result<ResolvedRequestHeaders> {
    ResolvedRequestHeaders::new(auth_headers_for_endpoint(
        profile.endpoint_id.as_str(),
        &profile.config,
    ))
    .map_err(|error| anyhow!("preparing endpoint-local control-hook request headers: {error}"))
}

fn prepare_handles(
    endpoint_control: &dyn EndpointControlHttpProvider,
    endpoint_urls: &[String],
    endpoint_client: &ClientConfig,
    request_headers: &ResolvedRequestHeaders,
    sigv4: Option<&SigV4Request>,
) -> Result<PreparedEndpointControlHandles> {
    let mut handles = Vec::with_capacity(endpoint_urls.len());
    let mut target_urls = Vec::with_capacity(endpoint_urls.len());
    let mut origins = BTreeSet::new();
    for endpoint_url in endpoint_urls {
        let target_url = endpoint_control_base_url(endpoint_url)?;
        if !origins.insert(target_url.clone()) {
            continue;
        }
        let shown_url = aiperf_core::model::exchange::redact::redact_url(&target_url);
        let mut headers = request_headers.expose_for_transport().clone();
        if let Some(authorization) =
            aiperf_core::transport_sdk::url_auth::raw_url_userinfo_basic(endpoint_url)
                .map_err(|_| anyhow!("invalid URL credentials for endpoint-local control hooks"))?
        {
            ensure!(
                sigv4.is_none(),
                "SigV4 endpoint URLs must not contain userinfo"
            );
            ensure!(
                !headers
                    .keys()
                    .any(|name| name.eq_ignore_ascii_case("authorization")),
                "Cannot combine AUTHORIZATION header with AUTH argument or credentials encoded in URL"
            );
            headers.insert("Authorization".to_owned(), authorization);
        }
        let headers = ResolvedRequestHeaders::new(headers)?;
        let profile = endpoint_control_profile(&target_url, endpoint_client, &headers, sigv4)
            .with_context(|| format!("preparing endpoint-control profile for {shown_url:?}"))?;
        let handle = endpoint_control
            .prepare(profile)
            .with_context(|| format!("preparing endpoint-control handle for {shown_url:?}"))?;
        handles.push(handle);
        target_urls.push(shown_url);
    }
    Ok((handles, target_urls))
}

/// Authored SigV4 intent every control trial to this endpoint must carry.
///
/// Only explicit endpoint configuration signs control requests; the automatic
/// SageMaker Runtime recognizer does not extend to control paths, so the
/// automatic control-hook path stays unsigned.
/// Invalid intent is an error, never a silent unsigned downgrade.
fn control_hook_sigv4(config: &RawEndpointConfig) -> Result<Option<SigV4Request>> {
    if config.auth_type != Some(EndpointAuthType::Sigv4) {
        return Ok(None);
    }
    let region = config
        .aws_region
        .as_deref()
        .ok_or_else(|| anyhow!("endpoint auth_type \"sigv4\" requires aws_region"))?;
    let service = config
        .aws_service
        .as_deref()
        .ok_or_else(|| anyhow!("endpoint auth_type \"sigv4\" requires aws_service"))?;
    SigV4Request::explicit(region, service, config.aws_profile.clone())
        .map(Some)
        .map_err(|error| anyhow!("invalid AWS SigV4 signing scope: {error}"))
}

fn endpoint_control_base_url(endpoint_url: &str) -> Result<String> {
    let parsed = Url::parse(endpoint_url).with_context(|| {
        format!(
            "parsing endpoint URL {:?}",
            aiperf_core::model::exchange::redact::redact_url(endpoint_url)
        )
    })?;
    ensure!(
        matches!(parsed.scheme(), "http" | "https"),
        "endpoint-local control hooks require http:// or https:// endpoint URLs"
    );
    // Preserve the authored netloc for oracle-exact deduplication, including
    // distinct credentials and the explicitly empty `:@` Basic-auth marker
    // that Url serialization discards. Only the transport profile strips it.
    let (_, authority_and_path) = endpoint_url
        .split_once("://")
        .ok_or_else(|| anyhow!("endpoint-local control hooks require an absolute endpoint URL"))?;
    let authority_end = authority_and_path
        .find(['/', '?', '#'])
        .unwrap_or(authority_and_path.len());
    Ok(format!(
        "{}://{}/",
        parsed.scheme(),
        &authority_and_path[..authority_end]
    ))
}

fn endpoint_control_profile(
    base_url: &str,
    endpoint_client: &ClientConfig,
    request_headers: &ResolvedRequestHeaders,
    sigv4: Option<&SigV4Request>,
) -> Result<ValidatedEndpointControlProfile> {
    // Control hooks are not benchmark traffic and had no read-idle deadline
    // before one was authored per endpoint profile: the benchmark profile's
    // bound must not leak into a reset or profiler request that carries its
    // own timeout policy.
    let mut client = endpoint_client.clone().without_read_idle_deadline();
    client.max_connections_per_origin = 1;
    // URL credentials have already become per-origin Basic headers. Keep the
    // transport profile secret-free without weakening endpoint-control's
    // userinfo refusal for any other caller.
    let mut url = Url::parse(base_url).with_context(|| {
        format!(
            "parsing endpoint-control URL {:?}",
            aiperf_core::model::exchange::redact::redact_url(base_url)
        )
    })?;
    url.set_username("")
        .map_err(|_| anyhow!("removing endpoint-control URL username"))?;
    url.set_password(None)
        .map_err(|_| anyhow!("removing endpoint-control URL password"))?;
    // Hooks use authored headers (including derived Basic auth), not a
    // deployment-owned secret provider resolved by ID from the environment.
    let profile = ValidatedEndpointControlProfile::new(
        url,
        client,
        EndpointControlCredentialReference::None,
        EndpointControlTlsReference::default(),
        vec!["application/json".to_owned(), "text/plain".to_owned()],
        vec!["identity".to_owned()],
        CONTROL_RESPONSE_MAX_BYTES,
    )
    .map(|profile| profile.with_request_headers(request_headers.clone()))
    .map_err(|error| anyhow!("preparing endpoint-control profile: {error}"))?;
    Ok(match sigv4 {
        Some(sigv4) => profile.with_sigv4(sigv4.clone()),
        None => profile,
    })
}

fn validated_profile_from_value(
    profile_value: &serde_json::Value,
) -> Result<ValidatedEndpointProfileV2> {
    let value: ControlHookProfileValue = serde_json::from_value(profile_value.clone())
        .context("decoding endpoint-local control-hook profile")?;
    ensure!(
        !value.urls.is_empty(),
        "endpoint-local control hooks require at least one endpoint URL"
    );
    ensure!(
        value.connection_limit > 0,
        "endpoint-local control hooks require a positive connection_limit"
    );
    let ControlHookDialPolicy {
        proxy,
        prepared_tls,
        ambient_proxy_origins,
    } = control_hook_dial_policy(&value)?;
    Ok(ValidatedEndpointProfileV2 {
        profile_id: "default".to_owned(),
        endpoint_id: EndpointId::new(&value.endpoint_id)?,
        config: RawEndpointConfig {
            urls: value.urls,
            timeout_seconds: value.timeout_seconds,
            reset_kv_cache: value.reset_kv_cache,
            server_profiler: value.server_profiler,
            api_key: value.api_key,
            auth_type: value.auth_type,
            aws_region: value.aws_region,
            aws_profile: value.aws_profile,
            aws_service: value.aws_service,
            headers: value.headers,
            ..RawEndpointConfig::default()
        },
        connection_reuse: ConnectionReuseStrategy::Pooled,
        client: ClientConfig {
            total_timeout_ns: Some(seconds_to_ns(value.timeout_seconds)?),
            ssl_verify: value.ssl_verify,
            prepared_tls,
            http_version: if value.http2 {
                HttpVersion::Http2PriorKnowledge
            } else {
                HttpVersion::Http1Only
            },
            keepalive_ns: Some(seconds_to_ns(value.keepalive_timeout)?),
            max_connections_per_origin: value.connection_limit,
            max_connect_retries: value.max_connect_retries,
            connect_retry_backoff_ns: nonnegative_seconds_to_ns(
                value.connect_retry_backoff_seconds,
                "endpoint.connect_retry_backoff_seconds",
            )?,
            uds_path: value.uds_path.clone(),
            proxy,
            ambient_proxy_origins,
            ..ClientConfig::default()
        },
        session_header: None,
    })
}

/// The authored dial policy the control-hook client must carry.
///
/// Mirrors the fields `validate_endpoint_profiles_v2` resolves onto the run
/// client, so a control POST dials exactly what the run authored even on the two
/// paths where that validator never runs.
struct ControlHookDialPolicy {
    proxy: Option<ProxyConfig>,
    prepared_tls: Option<PreparedTlsClientConfig>,
    /// Per-origin allowlist for the transport's ambient-proxy dispatch check
    /// (`HttpTransport::check_ambient_proxy_origin`), built exactly as the run
    /// validator builds it. `None` unless the ambient decision is in play.
    ambient_proxy_origins: Option<Arc<[AmbientProxyOrigin]>>,
}

/// Resolve the authored dial policy the control-hook client must carry, and
/// refuse every combination a Unix-domain socket would silently drop.
///
/// Reset POSTs target inference; profiler POSTs may target separate origins.
/// Both use the run's authored dial policy. An authored `endpoint.uds_path`
/// that is dropped here would send the reset POST over TCP to the URL host
/// instead of the socket, and it cannot represent separate profiler
/// origins at all, so that combination is refused. The refusals live here rather than only in
/// `validate_endpoint_profiles_v2` because the single-process reset hook runs
/// before that validation (`cli/execute_mode.rs`, before `handle_v2`) and the
/// distributed controller never runs the endpoint-profile validator at all; a
/// path that relied on the validator would dial the socket before refusing.
///
/// The hook path is HTTP-only (`endpoint_control_base_url` accepts only
/// `http`/`https`), so a `uds_path` replaces the whole TCP/TLS/proxy dial path
/// and its TLS scheme is always `https`. Authored TLS material and a resolved
/// proxy are therefore rejected rather than dropped, mirroring the
/// contract at this dial surface. `prepared_tls` is resolved fail-closed with
/// the same bounded reader the run validator uses.
fn control_hook_dial_policy(value: &ControlHookProfileValue) -> Result<ControlHookDialPolicy> {
    // The ambient (`proxy_from_env`) decision with no explicit proxy is the one
    // combination that reads the target URL, and it is also the one the run
    // validator resolves per-origin (`validate_endpoint_profiles_v2`). Both the
    // homogeneity refusal and the per-origin allowlist live under it.
    let ambient_decision = value.proxy_from_env
        && value
            .proxy
            .as_deref()
            .is_none_or(|proxy| proxy.trim().is_empty());
    // `proxy::resolve` consults the target only for the ambient decision. Parse
    // it only then, so an unparseable URL keeps the endpoint-URL diagnostic the
    // later `endpoint_control_base_url` parse would have produced instead of
    // being mislabelled as a proxy target.
    let profiler_urls = value
        .server_profiler
        .as_ref()
        .and_then(|config| config.urls.as_deref());
    let mut control_urls: Vec<&String> = Vec::new();
    if value.reset_kv_cache.is_some() || profiler_urls.is_none() {
        control_urls.extend(value.urls.iter());
    }
    if let Some(urls) = profiler_urls {
        control_urls.extend(urls.iter());
    }
    let proxy_target = if ambient_decision {
        control_urls
            .first()
            .map(|raw| Url::parse(raw))
            .transpose()
            .map_err(|_| anyhow!("endpoint-local control hooks: invalid proxy target URL"))?
    } else {
        None
    };
    let proxy = aiperf_core::transport_sdk::proxy::resolve(
        value.proxy.as_deref(),
        value.proxy_from_env,
        proxy_target.as_ref(),
    )
    .map_err(|reason| {
        // `resolve`'s reason names the unsupported scheme and never embeds the
        // proxy URL, so it is safe to surface as-is. The authored URL is
        // deliberately not appended: a refusal diagnostic must not carry the
        // proxy host, port, userinfo, path or query.
        anyhow!("endpoint-local control hooks: {reason}")
    })?;
    // One shared ambient decision requires every authored origin to agree, the
    // same refusal `validate_endpoint_profiles_v2` raises. Without it the single
    // resolved proxy is taken from `urls.first()` and a mixed profile dials an
    // origin against its own environment decision — a loopback-first profile
    // would send the reset POST to a foreign origin direct while the environment
    // says proxy (or tunnel the loopback origin when the order is reversed).
    let ambient_proxy_origins = if ambient_decision {
        let mut origins = Vec::with_capacity(control_urls.len());
        for raw in control_urls.iter().copied() {
            let target = Url::parse(raw)
                .map_err(|_| anyhow!("endpoint-local control hooks: invalid proxy target URL"))?;
            // Every authored origin goes through the fallible resolver: the
            // infallible one collapses "an ambient proxy applies but cannot be
            // honoured" into `None`, which would let a loopback-first profile
            // admit a foreign origin under a direct policy while the
            // operator's proxy is silently bypassed.
            let decision = ProxyConfig::from_env_for(&target)
                .map_err(|reason| anyhow!("endpoint-local control hooks: {reason}"))?;
            ensure!(
                decision == proxy,
                "endpoint-local control hooks: proxy_from_env requires identical proxy \
                 decisions; use an explicit proxy or split URLs into homogeneous endpoint \
                 profiles"
            );
            let origin = AmbientProxyOrigin::from_url(&target).ok_or_else(|| {
                anyhow!("endpoint-local control hooks: proxy target requires a host")
            })?;
            origins.push(origin);
        }
        Some(Arc::from(origins))
    } else {
        None
    };
    if value.uds_path.is_some() {
        ensure!(
            profiler_urls.is_none(),
            "endpoint-local control hooks: server_profiler.urls cannot be combined with \
             endpoint.uds_path because a Unix socket cannot represent separate profiler origins"
        );
        ensure!(
            aiperf_core::transport_sdk::dial::UNIX_DOMAIN_SOCKET_SUPPORTED,
            "endpoint-local control hooks: uds_path requires a Unix platform; the \
             socket cannot be dialed on this target"
        );
        ensure!(
            !value
                .urls
                .iter()
                .filter_map(|url| Url::parse(url).ok())
                .any(|url| url.scheme() == "https"),
            "endpoint-local control hooks: uds_path dials a Unix socket that never \
             negotiates TLS, so an authored https:// endpoint URL could not take effect"
        );
        ensure!(
            proxy.is_none(),
            "endpoint-local control hooks: uds_path dials a Unix socket directly, so an \
             authored or environment-resolved proxy could not take effect"
        );
        ensure!(
            value.ssl_ca_bundle_path.is_none()
                && value.ssl_client_cert_path.is_none()
                && value.ssl_client_key_path.is_none(),
            "endpoint-local control hooks: uds_path dials a Unix socket that never \
             negotiates TLS, so authored TLS material could not take effect"
        );
    }
    let prepared_tls = if value.ssl_ca_bundle_path.is_some()
        || value.ssl_client_cert_path.is_some()
        || value.ssl_client_key_path.is_some()
    {
        ensure!(
            value.ssl_verify,
            "endpoint-local control hooks: ssl_verify=false contradicts authored TLS material \
             (ssl_ca_bundle_path/ssl_client_cert_path/ssl_client_key_path)"
        );
        // The hook path dials plain `http`/`https` only, so authored TLS
        // material takes effect exactly when a control POST is `https`. Without
        // one the material would be resolved and then silently unused.
        ensure!(
            control_urls
                .iter()
                .filter_map(|url| Url::parse(url).ok())
                .any(|url| url.scheme() == "https"),
            "endpoint-local control hooks: authored TLS material requires at least one \
             https:// endpoint URL"
        );
        aiperf_core::endpoints::endpoint_tls::resolve_authored_endpoint_tls(
            "endpoint-local control hooks",
            value.ssl_ca_bundle_path.as_deref(),
            value.ssl_client_cert_path.as_deref(),
            value.ssl_client_key_path.as_deref(),
        )?
    } else {
        None
    };
    Ok(ControlHookDialPolicy {
        proxy,
        prepared_tls,
        ambient_proxy_origins,
    })
}

/// Resolve one control-hook timeout, in nanoseconds.
///
/// An unset `timeout_seconds` deliberately does not inherit `endpoint.timeout`:
/// that value is tuned for inference requests and defaults to six hours, so a
/// stalled endpoint-control POST would appear to hang for the whole run.
fn resolve_timeout_ns(timeout_seconds: Option<f64>) -> Result<i64> {
    let timeout_ns = match timeout_seconds {
        Some(seconds) => seconds_to_ns(seconds)?,
        None => DEFAULT_CONTROL_HOOK_TIMEOUT_NS,
    };
    ensure!(
        timeout_ns > 0,
        "endpoint-local control hook timeout must be positive"
    );
    Ok(timeout_ns)
}

fn normalize_control_path(path: Option<&str>, default_path: &str, field: &str) -> Result<String> {
    let path = path.unwrap_or(default_path);
    ensure!(
        !path.is_empty() && path.starts_with('/'),
        "{field} must start with a leading slash"
    );
    ensure!(
        !path.chars().any(char::is_whitespace) && !path.contains(['?', '#']),
        "{field} must be a path-only control endpoint"
    );
    Ok(path.to_owned())
}

fn seconds_to_ns(seconds: f64) -> Result<i64> {
    ensure!(
        seconds.is_finite() && seconds > 0.0,
        "endpoint-local control hook timeout_seconds must be finite and positive"
    );
    let timeout_ns = (seconds * 1_000_000_000.0).round();
    ensure!(
        timeout_ns < i64::MAX as f64 && timeout_ns >= 1.0,
        "endpoint-local control hook timeout_seconds exceeds the native Clock range"
    );
    Ok(timeout_ns as i64)
}

fn nonnegative_seconds_to_ns(seconds: f64, field: &str) -> Result<i64> {
    ensure!(
        seconds.is_finite() && seconds >= 0.0,
        "{field} must be finite and non-negative"
    );
    let timeout_ns = (seconds * 1_000_000_000.0).round();
    ensure!(
        timeout_ns < i64::MAX as f64 && timeout_ns >= 0.0,
        "{field} exceeds the native Clock range"
    );
    Ok(timeout_ns as i64)
}

fn prepare_reset_hook(
    config: &ResetKvCacheConfig,
    handles: &[Rc<dyn EndpointControlHttp>],
    target_urls: &[String],
    clock: &Rc<dyn Clock>,
    secrets: &aiperf_core::model::exchange::redact::SecretValues,
) -> Result<PreparedResetKvCacheHook> {
    let path = normalize_control_path(
        config.path.as_deref(),
        DEFAULT_RESET_KV_CACHE_PATH,
        "endpoint.reset_kv_cache.path",
    )?;
    let shown_path = aiperf_core::model::exchange::redact::redact_endpoint_path(&path, secrets);
    Ok(PreparedResetKvCacheHook {
        timeout_ns: resolve_timeout_ns(config.timeout_seconds)?,
        path,
        shown_path,
        max_retry_ns: match config.max_retry_seconds {
            Some(seconds) => {
                nonnegative_seconds_to_ns(seconds, "endpoint.reset_kv_cache.max_retry_seconds")?
            }
            None => DEFAULT_RESET_KV_CACHE_MAX_RETRY_NS,
        },
        handles: handles.to_vec(),
        clock: clock.clone(),
        target_urls: target_urls.to_vec(),
    })
}

fn prepare_server_profiler_hook(
    config: &ServerProfilerConfig,
    handles: &[Rc<dyn EndpointControlHttp>],
    target_urls: &[String],
    clock: &Rc<dyn Clock>,
    secrets: &aiperf_core::model::exchange::redact::SecretValues,
) -> Result<PreparedServerProfilerHook> {
    let start_body = config
        .start_body
        .as_ref()
        .map(serde_json::to_vec)
        .transpose()
        .context("serializing endpoint.server_profiler.start_body")?
        .map(bytes::Bytes::from);
    let start_path = normalize_control_path(
        config.start_path.as_deref(),
        DEFAULT_SERVER_PROFILER_START_PATH,
        "endpoint.server_profiler.start_path",
    )?;
    let stop_path = normalize_control_path(
        config.stop_path.as_deref(),
        DEFAULT_SERVER_PROFILER_STOP_PATH,
        "endpoint.server_profiler.stop_path",
    )?;
    let shown_start_path =
        aiperf_core::model::exchange::redact::redact_endpoint_path(&start_path, secrets);
    let shown_stop_path =
        aiperf_core::model::exchange::redact::redact_endpoint_path(&stop_path, secrets);
    Ok(PreparedServerProfilerHook {
        timeout_ns: resolve_timeout_ns(config.timeout_seconds)?,
        start_path,
        stop_path,
        shown_start_path,
        shown_stop_path,
        handles: handles.to_vec(),
        clock: clock.clone(),
        target_urls: target_urls.to_vec(),
        start_body,
    })
}

/// One failed control-hook trial plus whether waiting could change it.
struct ControlHookAttemptError {
    error: anyhow::Error,
    is_retryable: bool,
}

/// Per-hook facts shared by every trial against every endpoint origin.
struct ControlHookPlan {
    kind: &'static str,
    path: String,
    shown_path: String,
    timeout_ns: i64,
    /// Budget for starting retry trials; zero means one trial only.
    max_retry_ns: i64,
    /// Statuses treated as transient; empty means every non-2xx is fatal.
    retryable_status_codes: &'static [u16],
    /// Entity bytes sent on every trial; profiler stop and cache reset stay empty.
    body: EndpointControlBody,
}

impl ControlHookPlan {
    /// Build a plan that never retries, for a hook with no transient statuses.
    fn single_attempt(
        kind: &'static str,
        path: String,
        shown_path: String,
        timeout_ns: i64,
        body: EndpointControlBody,
    ) -> Self {
        Self {
            kind,
            path,
            shown_path,
            timeout_ns,
            max_retry_ns: 0,
            retryable_status_codes: &[],
            body,
        }
    }
}

async fn attempt_control_request(
    plan: &ControlHookPlan,
    handle: &dyn EndpointControlHttp,
    index: usize,
    target_url: &str,
    clock: &Rc<dyn Clock>,
    cancellation: &LocalCancellationSignal,
) -> std::result::Result<(), ControlHookAttemptError> {
    let ControlHookPlan {
        kind,
        path,
        shown_path,
        timeout_ns,
        retryable_status_codes,
        ..
    } = plan;
    let absolute_deadline_ns = clock.now_ns().saturating_add(*timeout_ns);
    let response = handle
        .execute(
            EndpointControlRequest {
                request_id: format!("control-hook-{kind}-{index}"),
                method: EndpointControlMethod::Post,
                path: path.clone(),
                body: plan.body.clone(),
            },
            absolute_deadline_ns,
            cancellation.clone(),
        )
        .await
        .map_err(|error| ControlHookAttemptError {
            is_retryable: matches!(
                error.kind,
                EndpointControlHttpErrorKind::Transport | EndpointControlHttpErrorKind::Timeout
            ),
            error: anyhow::Error::new(error).context(format!(
                "executing endpoint-local {kind} hook against {target_url:?} at {shown_path:?}"
            )),
        })?;
    if (200..300).contains(&response.status) {
        return Ok(());
    }
    Err(ControlHookAttemptError {
        is_retryable: retryable_status_codes.contains(&response.status),
        error: anyhow!(
            "endpoint-local {kind} hook against {target_url:?} at {shown_path:?} returned HTTP {}",
            response.status
        ),
    })
}

async fn execute_control_hook(
    plan: ControlHookPlan,
    handles: Vec<Rc<dyn EndpointControlHttp>>,
    target_urls: Vec<String>,
    clock: Rc<dyn Clock>,
) -> Result<ControlHookOutcome> {
    let request_count = handles.len();
    for (index, (handle, target_url)) in handles.into_iter().zip(target_urls).enumerate() {
        let cancellation = LocalCancellationSignal::new();
        execute_control_hook_request(
            &plan,
            handle.as_ref(),
            index,
            &target_url,
            &clock,
            &cancellation,
        )
        .await?;
    }
    Ok(ControlHookOutcome { request_count })
}

async fn execute_control_hook_request(
    plan: &ControlHookPlan,
    handle: &dyn EndpointControlHttp,
    index: usize,
    target_url: &str,
    clock: &Rc<dyn Clock>,
    cancellation: &LocalCancellationSignal,
) -> Result<()> {
    let retry_deadline_ns = clock.now_ns().saturating_add(plan.max_retry_ns);
    let mut backoff_ns = RETRY_BACKOFF_INITIAL_NS;
    loop {
        let Err(failure) =
            attempt_control_request(plan, handle, index, target_url, clock, cancellation).await
        else {
            return Ok(());
        };
        if !failure.is_retryable || clock.now_ns().saturating_add(backoff_ns) >= retry_deadline_ns {
            return Err(failure.error);
        }
        // A retry stalls the run for up to the whole budget, so surface it.
        warn!(
            kind = plan.kind,
            target_url,
            backoff_ns,
            error = %failure.error,
            "retrying endpoint-local control hook"
        );
        clock.clone().sleep(backoff_ns).await;
        backoff_ns = backoff_ns.saturating_mul(2).min(RETRY_BACKOFF_CAP_NS);
    }
}

#[cfg(test)]
mod tests;
