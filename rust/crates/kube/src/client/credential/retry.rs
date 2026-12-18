// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Invocation-local credential recovery: the oracle's authentication
//! classification and interactive wait for the initial kubeconfig load and
//! provider preparation, and for audited, empty read request 401s only.

use super::super::*;
use super::{process, source};
use aiperf_core::env::read_raw;
use anyhow::Context as _;
use hyper::body::Body as _;
use hyper::http::{self, Method, Request, Response};
use std::future::Future;
use std::io::IsTerminal as _;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context as TaskContext, Poll};

/// Initial delay before reloading rejected credentials.
///
/// @env type: f64
/// @env default: const
/// @env description: Initial native Kubernetes read credential-recovery delay; finite (0,3600] seconds. Interactive terminals only; mutations are never replayed.
pub const INITIAL_ENV: &str = "AIPERF_K8S_CREDENTIAL_RETRY_INITIAL_BACKOFF_SECONDS";
const DEFAULT_CREDENTIAL_RETRY_INITIAL_SECONDS: f64 = 2.0;

/// Credential recovery backoff multiplier.
///
/// @env type: f64
/// @env default: const
/// @env description: Native Kubernetes read credential-recovery backoff multiplier; finite [1,100].
pub const MULTIPLIER_ENV: &str = "AIPERF_K8S_CREDENTIAL_RETRY_BACKOFF_MULTIPLIER";
const DEFAULT_CREDENTIAL_RETRY_MULTIPLIER: f64 = 2.0;

/// Largest individual credential-recovery delay.
///
/// @env type: f64
/// @env default: const
/// @env description: Maximum native Kubernetes read credential-recovery delay; finite (0,3600] seconds and not less than the initial delay.
pub const MAXIMUM_ENV: &str = "AIPERF_K8S_CREDENTIAL_RETRY_MAX_BACKOFF_SECONDS";
const DEFAULT_CREDENTIAL_RETRY_MAXIMUM_SECONDS: f64 = 15.0;

/// Oracle kubeconfig authentication-failure fragments. The list is matched
/// against the lowercased error detail, exactly like `str(error).lower()`.
const AUTH_ERROR_FRAGMENTS: &[&str] = &[
    "cannot refresh without refresh-token",
    "no valid id-token",
    "not logged in",
    "logged out",
    "server has asked for the client to provide credentials",
    "you must be logged in to the server",
];
const EXEC_AUTH_ERROR_FRAGMENTS: &[&str] =
    &["exec: process returned", "getting credentials: exec:"];
const CONFIG_ERROR_EXCLUSIONS: &[&str] = &[
    "executable not found",
    "invalid apiversion",
    "malformed",
    "no such file",
];

/// Oracle `is_kubeconfig_authentication_error`: structural configuration
/// exclusions win first, then refreshable-OIDC and exec-provider fragments.
/// A match means the selected credentials were rejected and an external login
/// can succeed on retry; a non-match is a structural failure that must
/// propagate instead of being retried.
pub(in super::super) fn is_kubeconfig_authentication_error(detail: &str) -> bool {
    let detail = detail.to_lowercase();
    if CONFIG_ERROR_EXCLUSIONS
        .iter()
        .any(|fragment| detail.contains(fragment))
    {
        return false;
    }
    AUTH_ERROR_FRAGMENTS
        .iter()
        .any(|fragment| detail.contains(fragment))
        || EXEC_AUTH_ERROR_FRAGMENTS
            .iter()
            .any(|fragment| detail.contains(fragment))
}

/// Oracle interactive wait notice: the invocation's
/// explicitly selected context is named; an ambient selection keeps the
/// oracle's generic phrasing.
pub(in super::super) fn credential_wait_notice(context: Option<&str>) -> String {
    let target = context.unwrap_or("the current Kubernetes context");
    format!(
        "Kubernetes credentials for {target} are not valid. Complete your normal login in another terminal; AIPerf will keep retrying. Press Ctrl-C to stop.\n"
    )
}

/// Oracle recovery notice.
pub(in super::super) fn credentials_restored_notice(context: Option<&str>) -> String {
    let target = context.unwrap_or("the current Kubernetes context");
    format!("✓ Kubernetes credentials restored for {target}\n")
}

pub(in super::super) struct Policy {
    pub(in super::super) initial: Duration,
    pub(in super::super) maximum: Duration,
    pub(in super::super) multiplier: f64,
}
impl Policy {
    pub(in super::super) fn load() -> Result<Self> {
        fn number(
            name: &'static str,
            default: f64,
            minimum: f64,
            maximum: f64,
            inclusive: bool,
        ) -> Result<f64> {
            let value = read_raw(name)
                .map_err(|_| anyhow::anyhow!("{} must be a Unicode number", name))?
                .as_deref()
                .map_or(Some(default), aiperf_core::env::parse_oracle_float)
                .filter(|value| {
                    value.is_finite()
                        && *value <= maximum
                        && if inclusive {
                            *value >= minimum
                        } else {
                            *value > minimum
                        }
                })
                .with_context(|| format!("{} is outside its finite supported range", name))?;
            Ok(value)
        }
        let initial = number(
            INITIAL_ENV,
            DEFAULT_CREDENTIAL_RETRY_INITIAL_SECONDS,
            0.0,
            3600.0,
            false,
        )?;
        let maximum = number(
            MAXIMUM_ENV,
            DEFAULT_CREDENTIAL_RETRY_MAXIMUM_SECONDS,
            0.0,
            3600.0,
            false,
        )?;
        let multiplier = number(
            MULTIPLIER_ENV,
            DEFAULT_CREDENTIAL_RETRY_MULTIPLIER,
            1.0,
            100.0,
            true,
        )?;
        ensure!(
            initial <= maximum,
            "initial credential backoff exceeds its maximum"
        );
        let initial = Duration::try_from_secs_f64(initial)
            .context("credential backoff is not representable")?;
        let maximum = Duration::try_from_secs_f64(maximum)
            .context("credential backoff is not representable")?;
        ensure!(
            !initial.is_zero(),
            "credential backoff is below timer precision"
        );
        Ok(Self {
            initial,
            maximum,
            multiplier,
        })
    }
    pub(in super::super) fn next(&self, delay: Duration) -> Duration {
        Duration::from_secs_f64(
            (delay.as_secs_f64() * self.multiplier).min(self.maximum.as_secs_f64()),
        )
    }
}

fn eligible(request: &Request<kube::client::Body>) -> bool {
    if !matches!(*request.method(), Method::GET | Method::HEAD)
        || !request.body().is_end_stream()
        || request.body().size_hint().exact() != Some(0)
        || request.uri().scheme().is_some()
        || request.uri().authority().is_some()
        || [
            "authorization",
            "proxy-authorization",
            "upgrade",
            "sec-websocket-key",
            "transfer-encoding",
        ]
        .iter()
        .any(|name| request.headers().contains_key(*name))
    {
        return false;
    }
    // kube-client 0.98 tags each request's extensions with its operation
    // name (`core_methods.rs`: get/list/watch/...; `subresource.rs`:
    // logs/log_stream/...); a kube-client upgrade must re-audit that tag set
    // against this admission list before the gate below can be trusted. The
    // real SDK recovery integration covers list; the other admitted
    // operations share the same replay path.
    let operation = request.extensions().get::<&'static str>().copied();
    matches!(
        operation,
        Some("get" | "list" | "watch" | "logs" | "log_stream")
    ) || (operation.is_none()
        && request.method() == Method::GET
        && request.uri().path() == "/version"
        && request.uri().query().is_none())
}

fn has_absolute_read_deadline(request: &Request<kube::client::Body>) -> bool {
    matches!(
        request.extensions().get::<&'static str>().copied(),
        Some("get" | "list")
    )
}

fn failure(message: &'static str) -> kube::Error {
    kube::Error::Service(std::io::Error::other(message).into())
}

/// A network-attempt deadline, distinct from a local credential-provider
/// timeout. The fixed message carries no request, server, or credential detail.
#[derive(Debug, Clone, Copy)]
pub(in super::super) struct NetworkAttemptTimedOut;

impl std::fmt::Display for NetworkAttemptTimedOut {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("Kubernetes API read exceeded its per-attempt send/body deadline")
    }
}
impl std::error::Error for NetworkAttemptTimedOut {}

/// Recognize the typed network deadline through the SDK's nested Service body
/// wrappers without treating a provider timeout as a transient cluster error.
pub(in super::super) fn is_network_attempt_timeout(error: &kube::Error) -> bool {
    let kube::Error::Service(source) = error else {
        return false;
    };
    if source.is::<NetworkAttemptTimedOut>() {
        return true;
    }
    source
        .downcast_ref::<kube::Error>()
        .is_some_and(is_network_attempt_timeout)
}

fn network_attempt_timeout() -> kube::Error {
    kube::Error::Service(Box::new(NetworkAttemptTimedOut))
}

/// A response body that shares the absolute deadline of its send. Connector
/// read timeouts alone reset on I/O progress and cannot stop a slow-drip body.
/// Plain responses delegate their original error variants unchanged.
enum ReadResponseBody {
    Plain(kube::client::Body),
    Deadline {
        inner: kube::client::Body,
        deadline: Pin<Box<tokio::time::Sleep>>,
    },
}

impl hyper::body::Body for ReadResponseBody {
    type Data = bytes::Bytes;
    type Error = kube::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut TaskContext<'_>,
    ) -> Poll<Option<Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
        match self.get_mut() {
            Self::Plain(body) => Pin::new(body).poll_frame(cx),
            Self::Deadline { inner, deadline } => {
                if deadline.as_mut().poll(cx).is_ready() {
                    return Poll::Ready(Some(Err(network_attempt_timeout())));
                }
                Pin::new(inner).poll_frame(cx)
            }
        }
    }

    fn is_end_stream(&self) -> bool {
        match self {
            Self::Plain(body) => body.is_end_stream(),
            Self::Deadline { inner, .. } => inner.is_end_stream(),
        }
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        match self {
            Self::Plain(body) => body.size_hint(),
            Self::Deadline { inner, .. } => inner.size_hint(),
        }
    }
}

fn response_with_deadline(
    response: Response<kube::client::Body>,
    deadline: Option<tokio::time::Instant>,
) -> Response<ReadResponseBody> {
    response.map(|body| match deadline {
        Some(deadline) => ReadResponseBody::Deadline {
            inner: body,
            deadline: Box::pin(tokio::time::sleep_until(deadline)),
        },
        None => ReadResponseBody::Plain(body),
    })
}

/// Send after credential preparation so an interactive provider wait is never
/// charged to an API attempt. GET/LIST response bodies retain the same absolute
/// deadline after this future returns; watches and streams keep their existing
/// long-lived behavior.
async fn send_prepared(
    client: &Client,
    request: Request<kube::client::Body>,
    attempt_timeout: Option<Duration>,
) -> Result<Response<ReadResponseBody>, kube::Error> {
    let deadline = attempt_timeout.map(|timeout| tokio::time::Instant::now() + timeout);
    let response = if let Some(deadline) = deadline {
        tokio::time::timeout_at(deadline, client.send(request))
            .await
            .map_err(|_| network_attempt_timeout())?
    } else {
        client.send(request).await
    };
    Ok(response_with_deadline(response?, deadline))
}

fn unauthorized() -> Response<ReadResponseBody> {
    let mut response = Response::new(kube::client::Body::from(
        br#"{"apiVersion":"v1","kind":"Status","status":"Failure","reason":"Unauthorized","message":"Kubernetes credentials were rejected","code":401}"#.to_vec()));
    *response.status_mut() = http::StatusCode::UNAUTHORIZED;
    response.headers_mut().insert(
        http::header::CONTENT_TYPE,
        http::HeaderValue::from_static("application/json"),
    );
    response_with_deadline(response, None)
}

/// The cached credential client. The lock only guards a clone or a
/// replacement and is never held across an await.
fn cached_client(current: &std::sync::RwLock<Option<Prepared>>) -> Option<Prepared> {
    current
        .read()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
}

/// Replace the cached credential client.
fn store_client(current: &std::sync::RwLock<Option<Prepared>>, prepared: Prepared) {
    *current
        .write()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(prepared);
}

#[derive(Clone)]
struct Prepared {
    client: Client,
    expiration: Option<chrono::DateTime<chrono::Utc>>,
    generation: Arc<()>,
}

impl Prepared {
    fn is_current(&self) -> bool {
        self.expiration
            .is_none_or(|time| time > chrono::Utc::now() + chrono::Duration::seconds(60))
    }
}

fn provider_preparation_error(error: anyhow::Error) -> kube::Error {
    if error.is::<process::CredentialRejected>() {
        return kube::Error::Service(process::CredentialRejected.into());
    }
    // A configuration refusal already names the setting and carries no
    // credential material, so it survives the boundary instead of being
    // replaced by the generic withheld-output text.
    if let Some(refusal) = error.downcast_ref::<process::ProviderConfigurationError>() {
        // Box the refusal itself rather than the anyhow wrapper: an anyhow
        // conversion erases the concrete type and the observer's classifier
        // could not recognise a local configuration condition.
        return kube::Error::Service(Box::new(refusal.clone()));
    }
    let kind = error
        .downcast_ref::<std::io::Error>()
        .map_or(std::io::ErrorKind::Other, std::io::Error::kind);
    if let Some(timeout) = error.downcast_ref::<process::CredentialTimedOut>() {
        // Preserve the concrete type for authentication and observer retry
        // classification. Arbitrary I/O timeout text remains withheld.
        return kube::Error::Service(Box::new(timeout.clone()));
    }
    kube::Error::Service(
        std::io::Error::new(
            kind,
            "Kubernetes credential provider failed or was cancelled; credential output was withheld",
        )
        .into(),
    )
}

async fn prepare(loaded: &config::Loaded, config: Config) -> Result<Prepared, kube::Error> {
    let (config, expiration) = match &loaded.provider {
        Some(provider) => provider
            .prepare(config)
            .await
            .map_err(provider_preparation_error)?,
        None => (config, None),
    };
    Ok(Prepared {
        client: create_kubernetes_client(config)
            .map_err(|_| failure("Kubernetes credentials or transport are invalid"))?,
        expiration,
        generation: Arc::new(()),
    })
}

/// Whether a preparation failure is a credential rejection that an external
/// login can resolve. Provider output is deliberately withheld from errors, so
/// the rejection class is carried structurally by
/// [`process::CredentialRejected`]. A structured timeout is terminal even if
/// its executable path contains authentication fragments; only other errors
/// pass through the oracle's fragment classification.
fn is_credential_rejection(error: &kube::Error) -> bool {
    if let kube::Error::Service(source) = error {
        if source.is::<process::CredentialTimedOut>() {
            return false;
        }
        if source.is::<process::CredentialRejected>() {
            return true;
        }
    }
    is_kubeconfig_authentication_error(&error.to_string())
}

/// First preparation of a provider-backed authority, and later re-preparation
/// after credential expiry. The oracle runs exec and command-based providers
/// during the initial kubeconfig load and waits on classified rejections, so
/// an interactive user completes a login elsewhere before the first request —
/// mutations included. Non-rejection failures (missing executables, invalid envelopes,
/// withheld-output violations) are terminal, matching the oracle's exclusions.
async fn prepare_with_credential_wait(
    loaded: &config::Loaded,
    policy: &Policy,
    interactive: bool,
) -> Result<Prepared, kube::Error> {
    let mut delay = policy.initial;
    let mut announced = false;
    loop {
        match prepare(loaded, loaded.config.clone()).await {
            Ok(prepared) => {
                if announced {
                    aiperf_core::terminal::output::emit_err(&credentials_restored_notice(
                        loaded.notice_context.as_deref(),
                    ))
                    .map_err(|_| failure("credential recovery notice could not be written"))?;
                }
                return Ok(prepared);
            }
            Err(kube::Error::Service(error))
                if error
                    .downcast_ref::<std::io::Error>()
                    .is_some_and(|error| error.kind() == std::io::ErrorKind::Interrupted) =>
            {
                return Err(kube::Error::Service(error));
            }
            Err(error) => {
                if !interactive || loaded.source.is_none() || !is_credential_rejection(&error) {
                    return Err(error);
                }
                if !announced {
                    announced = true;
                    aiperf_core::terminal::output::emit_err(&credential_wait_notice(
                        loaded.notice_context.as_deref(),
                    ))
                    .map_err(|_| failure("credential recovery notice could not be written"))?;
                }
                tokio::select! {
                    signal = tokio::signal::ctrl_c() => { signal.map_err(|_| failure("credential cancellation could not be observed"))?; return Err(failure("credential recovery cancelled; benchmark resources were not changed")); }
                    _ = tokio::time::sleep(delay) => {}
                }
                delay = policy.next(delay);
            }
        }
    }
}

/// Build a runtime-local transport; all invocation authority is captured up front.
pub(in super::super) fn client(loaded: config::Loaded) -> Result<Client> {
    client_with_prepared(loaded, None, API_TIMEOUT)
}

/// Resolve the first credentials before returning, preserving startup ordering.
/// Later expiry refresh still uses the same captured bounded provider. The
/// explicit allowance applies to every actual GET/LIST send and response body;
/// credential preparation remains outside that allowance.
pub(in super::super) async fn prepared_client_with_timeout(
    loaded: config::Loaded,
    request_timeout: Duration,
) -> Result<Client> {
    if loaded.provider.is_none() {
        return client_with_prepared(loaded, None, request_timeout);
    }
    let prepared = prepare(&loaded, loaded.config.clone()).await?;
    client_with_prepared(loaded, Some(prepared), request_timeout)
}

fn client_with_prepared(
    loaded: config::Loaded,
    prepared: Option<Prepared>,
    request_timeout: Duration,
) -> Result<Client> {
    // Only a captured reload source grants recovery authority. Other clients
    // must not validate settings for a recovery path they cannot enter.
    let policy = loaded
        .source
        .as_ref()
        .map(|_| Policy::load().map(Arc::new))
        .transpose()?;
    let interactive = std::io::stdin().is_terminal() && std::io::stdout().is_terminal();
    let namespace = loaded.config.default_namespace.clone();
    let plain = match prepared {
        Some(prepared) => Some(prepared),
        None if loaded.provider.is_some() => None,
        None => Some(Prepared {
            client: create_kubernetes_client(loaded.config.clone())?,
            expiration: None,
            generation: Arc::new(()),
        }),
    };
    // A synchronous lock: every access only clones or replaces the cached
    // client and never spans an await. Preparation itself is serialized by
    // the separate `preparation` semaphore below.
    let current = Arc::new(std::sync::RwLock::new(plain));
    let preparation = Arc::new(tokio::sync::Semaphore::new(1));
    let recovery = Arc::new(tokio::sync::Semaphore::new(1));
    let service = tower::service_fn(move |request: Request<kube::client::Body>| {
        let loaded = loaded.clone();
        let current = current.clone();
        let preparation = preparation.clone();
        let recovery = recovery.clone();
        let policy = policy.clone();
        async move {
            let attempt_timeout = has_absolute_read_deadline(&request).then_some(request_timeout);
            let may_retry = interactive && loaded.source.is_some() && eligible(&request);
            let method = request.method().clone();
            let uri = request.uri().clone();
            let version = request.version();
            let headers = request.headers().clone();
            let extensions = request.extensions().clone();
            let replay = || {
                let mut request = Request::new(kube::client::Body::empty());
                *request.method_mut() = method.clone();
                *request.uri_mut() = uri.clone();
                *request.version_mut() = version;
                *request.headers_mut() = headers.clone();
                *request.extensions_mut() = extensions.clone();
                request
            };
            let cached = cached_client(&current);
            let inner = if let Some(cached) = cached.filter(Prepared::is_current) {
                cached
            } else {
                let permit = preparation
                    .acquire_owned()
                    .await
                    .map_err(|_| failure("credential preparation owner is unavailable"))?;
                let cached = cached_client(&current);
                let prepared = match cached.filter(Prepared::is_current) {
                    Some(cached) => cached,
                    None => match policy.as_deref() {
                        Some(policy) => {
                            prepare_with_credential_wait(&loaded, policy, interactive).await?
                        }
                        None => prepare(&loaded, loaded.config.clone()).await?,
                    },
                };
                store_client(&current, prepared.clone());
                drop(permit);
                prepared
            };
            let response = send_prepared(&inner.client, request, attempt_timeout).await?;
            if response.status() != http::StatusCode::UNAUTHORIZED {
                return Ok::<_, kube::Error>(response);
            }
            drop(response);
            if !may_retry {
                return Ok(unauthorized());
            }
            let (Some(source), Some(policy)) = (loaded.source.as_ref(), policy.as_deref()) else {
                return Ok(unauthorized());
            };
            let permit = tokio::select! {
                signal = tokio::signal::ctrl_c() => { signal.map_err(|_| failure("credential cancellation could not be observed"))?; return Err(failure("credential recovery cancelled; benchmark resources were not changed")); }
                permit = recovery.acquire_owned() => permit.map_err(|_| failure("credential recovery owner is unavailable"))?,
            };
            let updated = cached_client(&current);
            if let Some(updated) =
                updated.filter(|updated| !Arc::ptr_eq(&updated.generation, &inner.generation))
            {
                let response = tokio::select! {
                    _ = tokio::signal::ctrl_c() => return Err(failure("credential recovery cancelled; benchmark resources were not changed")),
                    response = send_prepared(&updated.client, replay(), attempt_timeout) => response?,
                };
                if response.status() != http::StatusCode::UNAUTHORIZED {
                    return Ok(response);
                }
            }
            aiperf_core::terminal::output::emit_err(&credential_wait_notice(
                loaded.notice_context.as_deref(),
            ))
            .map_err(|_| failure("credential recovery notice could not be written"))?;
            let mut delay = policy.initial;
            loop {
                tokio::select! {
                    signal = tokio::signal::ctrl_c() => { signal.map_err(|_| failure("credential cancellation could not be observed"))?; return Err(failure("credential recovery cancelled; benchmark resources were not changed")); }
                    _ = tokio::time::sleep(delay) => {}
                }
                let config = match source.reload(&loaded.config) {
                    Ok(config) => config,
                    Err(error) if error.is::<source::AuthorityChanged>() => {
                        return Err(failure(
                            "selected Kubernetes authority changed; restart with the intended configuration",
                        ));
                    }
                    Err(error) if is_kubeconfig_authentication_error(&format!("{error:#}")) => {
                        delay = policy.next(delay);
                        continue;
                    }
                    // Oracle parity: a reload
                    // failure that is not an authentication rejection is
                    // re-raised instead of retried. Reload detail is static
                    // and credential-free, so it is safe to surface.
                    Err(error) => {
                        return Err(kube::Error::Service(
                            std::io::Error::other(format!(
                                "selected Kubernetes configuration could not be reloaded: {error:#}"
                            ))
                            .into(),
                        ));
                    }
                };
                let fresh = match prepare(&loaded, config).await {
                    Ok(fresh) => fresh,
                    Err(kube::Error::Service(error))
                        if error.downcast_ref::<std::io::Error>().is_some_and(|error| {
                            error.kind() == std::io::ErrorKind::Interrupted
                        }) =>
                    {
                        return Err(kube::Error::Service(error));
                    }
                    Err(error) if is_credential_rejection(&error) => {
                        delay = policy.next(delay);
                        continue;
                    }
                    Err(error) => return Err(error),
                };
                let request = replay();
                let response = tokio::select! {
                    signal = tokio::signal::ctrl_c() => { signal.map_err(|_| failure("credential cancellation could not be observed"))?; return Err(failure("credential recovery cancelled; benchmark resources were not changed")); }
                    response = send_prepared(&fresh.client, request, attempt_timeout) => response?,
                };
                if response.status() != http::StatusCode::UNAUTHORIZED {
                    store_client(&current, fresh);
                    drop(permit);
                    aiperf_core::terminal::output::emit_err(&credentials_restored_notice(
                        loaded.notice_context.as_deref(),
                    ))
                    .map_err(|_| failure("credential recovery notice could not be written"))?;
                    return Ok(response);
                }
                delay = policy.next(delay);
            }
        }
    });
    Ok(kube::client::ClientBuilder::new(service, namespace).build())
}

#[cfg(test)]
mod tests {
    use super::*;
    use futures::FutureExt as _;
    use http_body_util::BodyExt as _;

    #[tokio::test]
    async fn source_less_clients_ignore_unavailable_recovery_policy() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::source_less_clients_ignore_unavailable_recovery_policy"
            ),
            &[(INITIAL_ENV, Some("30")), (MAXIMUM_ENV, Some("15"))],
        ) {
            return;
        }
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        assert!(
            Policy::load().is_err(),
            "the control must reject this policy"
        );
        let config = Config::new("http://127.0.0.1:1".parse().unwrap());
        assert!(client(config::Loaded::unmanaged(config.clone())).is_ok());
        assert!(
            prepared_client_with_timeout(config::Loaded::unmanaged(config.clone()), API_TIMEOUT)
                .await
                .is_ok()
        );

        let mut provider_config = config;
        provider_config.auth_info.exec = Some(
            serde_json::from_value(serde_json::json!({
                "command": "aiperf-unused-test-provider", "interactiveMode": "Never",
                "apiVersion": "client.authentication.k8s.io/v1"
            }))
            .unwrap(),
        );
        let mut loaded = config::Loaded::unmanaged(provider_config);
        loaded.provider = process::Authority::capture(&loaded.config)
            .unwrap()
            .map(Arc::new);
        assert!(loaded.provider.is_some());
        assert!(
            client(loaded).is_ok(),
            "construction must not run the provider or load retry policy"
        );
    }

    #[tokio::test]
    async fn provider_free_preparation_preserves_redacted_client_construction_detail() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::provider_free_preparation_preserves_redacted_client_construction_detail"
            ),
            &[],
        ) {
            return;
        }
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let mut config = Config::new("https://127.0.0.1:1".parse().unwrap());
        config.root_cert = Some(vec![b"private-ca-sentinel".to_vec()]);
        let expected = create_kubernetes_client(config.clone())
            .err()
            .expect("the malformed CA must refuse ordinary construction");
        let actual = prepared_client_with_timeout(config::Loaded::unmanaged(config), API_TIMEOUT)
            .await
            .err()
            .expect("the malformed CA must refuse prepared construction");
        assert!(
            expected
                .to_string()
                .contains("create Kubernetes API client:")
        );
        assert_eq!(format!("{actual:#}"), format!("{expected:#}"));
        assert!(!format!("{actual:#}").contains("private-ca-sentinel"));
    }

    #[test]
    fn kubeconfig_authentication_classification_matches_the_oracle() {
        // Pinned oracle fragments
        // against lowercased detail.
        for detail in [
            "oidc: No valid id-token, and cannot refresh without refresh-token",
            "exec: process returned 1. error: You must be logged in",
            "getting credentials: exec: fork/exec failed",
            "Error: not logged in",
            "Logged out",
            "the server has asked for the client to provide credentials",
            "You must be logged in to the server",
        ] {
            assert!(is_kubeconfig_authentication_error(detail), "{detail}");
        }
        for detail in [
            "exec: executable not found in PATH",
            "exec: invalid apiVersion client.authentication.k8s.io/v1beta1",
            "exec: malformed response. missing key 'status'",
            "stat /home/u/.kube/config: no such file or directory",
            "selected Kubernetes configuration is malformed",
            "selected Kubernetes configuration is unreadable",
            "cannot load selected Kubernetes configuration/context: selected context not found or unset",
            "certificate or key material could not be loaded",
            "Kubernetes credential provider failed or was cancelled; credential output was withheld",
            "",
        ] {
            assert!(!is_kubeconfig_authentication_error(detail), "{detail}");
        }
        // Exclusions win even when an auth fragment is also present.
        assert!(!is_kubeconfig_authentication_error(
            "exec: process returned 1; executable not found"
        ));
    }

    #[test]
    fn recovery_notices_match_the_oracle_text() {
        // Pinned to the Python AIPerf operator, including
        // the generic phrasing when no explicit context was selected.
        assert_eq!(
            credential_wait_notice(Some("prod")),
            "Kubernetes credentials for prod are not valid. Complete your normal login in another terminal; AIPerf will keep retrying. Press Ctrl-C to stop.\n"
        );
        assert_eq!(
            credential_wait_notice(None),
            "Kubernetes credentials for the current Kubernetes context are not valid. Complete your normal login in another terminal; AIPerf will keep retrying. Press Ctrl-C to stop.\n"
        );
        assert_eq!(
            credentials_restored_notice(Some("prod")),
            "✓ Kubernetes credentials restored for prod\n"
        );
        assert_eq!(
            credentials_restored_notice(None),
            "✓ Kubernetes credentials restored for the current Kubernetes context\n"
        );
    }

    #[test]
    fn preparation_rejection_is_structural_not_textual() {
        let rejected = kube::Error::Service(process::CredentialRejected.into());
        assert!(is_credential_rejection(&rejected));
        assert!(!rejected.to_string().contains("rejected the selected"));
        for error in [
            kube::Error::Service(
                std::io::Error::new(std::io::ErrorKind::Interrupted, "cancelled").into(),
            ),
            failure("Kubernetes credentials or transport are invalid"),
            kube::Error::Service(std::io::Error::other("connect timeout").into()),
        ] {
            assert!(!is_credential_rejection(&error), "{error}");
        }
    }

    #[test]
    fn structured_provider_timeout_preserves_its_diagnostic_and_is_not_retried() {
        for executable in [
            "aws-vault",
            "/tmp/not logged in/provider",
            "/tmp/getting credentials: exec:/provider",
        ] {
            let error = provider_preparation_error(
                process::CredentialTimedOut::new(
                    std::path::PathBuf::from(executable),
                    std::time::Duration::from_secs(60),
                )
                .into(),
            );
            assert!(error.to_string().contains(executable));
            assert!(error.to_string().contains("60 seconds"));
            if executable != "aws-vault" {
                assert!(is_kubeconfig_authentication_error(&error.to_string()));
            }
            assert!(!is_credential_rejection(&error), "{error}");
        }
    }

    #[test]
    fn arbitrary_io_timeout_cannot_bypass_credential_output_sanitization() {
        let error = provider_preparation_error(
            std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "raw provider failure containing private-token",
            )
            .into(),
        );
        assert!(error.to_string().contains("credential output was withheld"));
        assert!(!error.to_string().contains("private-token"));
        assert!(!is_credential_rejection(&error), "{error}");
    }

    #[test]
    fn a_provider_deadline_stays_downcastable_through_preparation() {
        let error = provider_preparation_error(
            process::CredentialTimedOut::new(
                std::path::PathBuf::from("provider"),
                Duration::from_secs(60),
            )
            .into(),
        );
        let kube::Error::Service(source) = &error else {
            panic!("a preparation failure is a service error: {error}");
        };
        assert!(source.is::<process::CredentialTimedOut>(), "{error}");
    }

    #[test]
    fn provider_configuration_refusal_survives_the_preparation_boundary() {
        let message =
            "AIPERF_K8S_CREDENTIAL_PROVIDER_TIMEOUT_SECONDS is outside its finite supported range";
        let error = provider_preparation_error(
            process::ProviderConfigurationError {
                message: message.to_owned(),
            }
            .into(),
        );
        // The actionable setting name must reach the operator instead of the
        // generic withheld-output message.
        assert!(
            error
                .to_string()
                .contains("AIPERF_K8S_CREDENTIAL_PROVIDER_TIMEOUT_SECONDS"),
            "{error}"
        );
        assert!(!is_credential_rejection(&error), "{error}");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn operator_observation_does_not_replay_terminal_provider_errors() {
        use crate::operator::engine::client::with_observation_retries;
        use crate::operator::engine::clock::EngineClock;
        use aiperf_core::clock::SimClock;
        use std::sync::atomic::{AtomicUsize, Ordering};

        for timeout in [true, false] {
            let calls = Arc::new(AtomicUsize::new(0));
            let seen = calls.clone();
            let client = Client::new(
                tower::service_fn(move |_| {
                    let first = seen.fetch_add(1, Ordering::SeqCst) == 0;
                    async move {
                        if first {
                            return Ok::<_, kube::Error>(Response::new(kube::client::Body::from(
                                b"{}".to_vec(),
                            )));
                        }
                        let error = if timeout {
                            process::CredentialTimedOut::new(
                                std::path::PathBuf::from("/tmp/not logged in/provider"),
                                Duration::from_secs(60),
                            )
                            .into()
                        } else {
                            process::ProviderConfigurationError {
                                message: "AIPERF_K8S_CREDENTIAL_PROVIDER_TIMEOUT_SECONDS is outside its range"
                                    .to_owned(),
                            }
                            .into()
                        };
                        Err(provider_preparation_error(error))
                    }
                }),
                "default",
            );
            // Mirror the operator's extra SDK client layer: the concrete
            // provider condition must survive both send boundaries.
            let client = Client::new(
                tower::service_fn(move |request| {
                    let client = client.clone();
                    async move { client.send(request).await }
                }),
                "default",
            );
            let simulated = std::rc::Rc::new(SimClock::new());
            let clock = EngineClock::simulated(simulated.clone(), 0).expect("clock");
            let (finished, mut completion) = tokio::sync::oneshot::channel();
            let operation = async {
                let error = with_observation_retries(&client, &clock, |client| async move {
                    let request = || {
                        Request::get("/apis/example/v1")
                            .body(Vec::new())
                            .expect("request")
                    };
                    client
                        .request::<Value>(request())
                        .await
                        .expect("initial credentials");
                    client
                        .request::<Value>(request())
                        .await
                        .expect_err("provider refresh refuses")
                })
                .await;
                finished.send(()).expect("completion");
                error
            };
            // Drive an unfixed observer to its bounded terminal attempt rather
            // than hanging the regression at its first erroneous sleep.
            let advance = async {
                loop {
                    tokio::select! {
                        biased;
                        _ = &mut completion => break,
                        () = tokio::task::yield_now() => {
                            if let Some(due) = simulated.next_event_time() {
                                simulated.advance_to(due);
                            }
                        }
                    }
                }
            };
            let (error, ()) = tokio::join!(operation, advance);
            assert!(crate::client::is_terminal_provider_error(&error), "{error}");
            let kube::Error::Service(source) = error else {
                panic!("provider condition lost its service error type");
            };
            if timeout {
                assert!(source.is::<process::CredentialTimedOut>());
            } else {
                assert!(source.is::<process::ProviderConfigurationError>());
            }
            assert_eq!(
                calls.load(Ordering::SeqCst),
                2,
                "one initial call and one refresh refusal"
            );
            assert_eq!(simulated.now_ns(), 0, "provider refusals never back off");
            assert_eq!(simulated.next_event_time(), None);
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn operator_observation_still_retries_transient_transport_errors() {
        use crate::operator::engine::client::with_observation_retries;
        use crate::operator::engine::clock::EngineClock;
        use aiperf_core::clock::SimClock;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let calls = Arc::new(AtomicUsize::new(0));
        let seen = calls.clone();
        let client = Client::new(
            tower::service_fn(move |_| {
                let first = seen.fetch_add(1, Ordering::SeqCst) == 0;
                async move {
                    if first {
                        Err(kube::Error::Service(
                            std::io::Error::new(std::io::ErrorKind::TimedOut, "connect timeout")
                                .into(),
                        ))
                    } else {
                        Ok(Response::new(kube::client::Body::from(b"{}".to_vec())))
                    }
                }
            }),
            "default",
        );
        let simulated = std::rc::Rc::new(SimClock::new());
        let clock = EngineClock::simulated(simulated.clone(), 0).expect("clock");
        let (finished, mut completion) = tokio::sync::oneshot::channel();
        let operation = async {
            let result = with_observation_retries(&client, &clock, |client| async move {
                client
                    .request::<Value>(
                        Request::get("/apis/example/v1")
                            .body(Vec::new())
                            .expect("request"),
                    )
                    .await
            })
            .await;
            finished.send(()).expect("completion");
            result
        };
        let advance = async {
            loop {
                tokio::select! {
                    biased;
                    _ = &mut completion => break,
                    () = tokio::task::yield_now() => {
                        if let Some(due) = simulated.next_event_time() {
                            assert_eq!(due, 1_000_000_000);
                            assert_eq!(calls.load(Ordering::SeqCst), 1);
                            simulated.advance_to(due);
                        }
                    }
                }
            }
        };
        let (result, ()) = tokio::join!(operation, advance);
        assert!(result.is_ok(), "{result:?}");
        assert_eq!(calls.load(Ordering::SeqCst), 2);
        assert_eq!(simulated.now_ns(), 1_000_000_000);
    }

    fn terminal_provider_error(timeout: bool) -> kube::Error {
        let error = if timeout {
            process::CredentialTimedOut::new(
                std::path::PathBuf::from("/tmp/not logged in/provider"),
                Duration::from_secs(60),
            )
            .into()
        } else {
            process::ProviderConfigurationError {
                message: "AIPERF_K8S_CREDENTIAL_PROVIDER_TIMEOUT_SECONDS is outside its range"
                    .to_owned(),
            }
            .into()
        };
        provider_preparation_error(error)
    }

    #[test]
    fn operator_watch_conversion_preserves_terminal_provider_class_at_every_stage() {
        use crate::operator::engine::{error::EngineError, retry, watch};
        use kube::runtime::watcher;

        let stages: [fn(kube::Error) -> watcher::Error; 3] = [
            watcher::Error::InitialListFailed,
            watcher::Error::WatchStartFailed,
            watcher::Error::WatchFailed,
        ];
        for timeout in [true, false] {
            for stage in stages {
                let error = watch::watch_error(&stage(terminal_provider_error(timeout)));
                assert!(
                    matches!(error, EngineError::CredentialProvider(_)),
                    "{error}"
                );
                assert!(!retry::is_retryable(&error));
            }
        }
        for stage in stages {
            let transport = kube::Error::Service(
                std::io::Error::new(
                    std::io::ErrorKind::TimedOut,
                    terminal_provider_error(true).to_string(),
                )
                .into(),
            );
            let error = watch::watch_error(&stage(transport));
            assert!(matches!(error, EngineError::Transport(_)));
            assert!(
                retry::is_retryable(&error),
                "text alone must not be terminal"
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn terminal_provider_failure_stops_observers_and_resource_informers() {
        use crate::operator::engine::{
            client::KubeEventApi,
            clock::EngineClock,
            error::EngineError,
            events::{PostingSettings, spawn_poster},
            reconcile::ReconcileSettings,
            registry::{HandlerRegistry, ResourceSelector},
            runtime::OperatorEngine,
            watch::{EventSource, KubeEventSource},
        };
        use crate::operator::handlers::{observation, run::RunError};
        use aiperf_core::clock::SimClock;
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        tokio::task::LocalSet::new()
            .run_until(async {
                for timeout in [true, false] {
                    for observer in [true, false] {
                        let calls = Arc::new(AtomicUsize::new(0));
                        let seen = calls.clone();
                        let client = Client::new(
                            tower::service_fn(move |_| {
                                seen.fetch_add(1, Ordering::SeqCst);
                                async move {
                                    Err::<Response<kube::client::Body>, _>(terminal_provider_error(
                                        timeout,
                                    ))
                                }
                            }),
                            "default",
                        );
                        let simulated = Rc::new(SimClock::new());
                        let clock = EngineClock::simulated(simulated.clone(), 0).expect("clock");
                        let poster = spawn_poster(
                            Rc::new(KubeEventApi::new(client.clone())),
                            PostingSettings::default(),
                            clock.clone(),
                        );
                        let engine = OperatorEngine::new(
                            HandlerRegistry::new(),
                            ReconcileSettings::default(),
                            clock.clone(),
                            poster,
                        )
                        .shared();
                        let shutdown = engine.shutdown();
                        let (topology_tx, topology_rx) = tokio::sync::mpsc::unbounded_channel();
                        let fatal = Rc::new(RefCell::new(None));
                        let observers = if observer {
                            observation::spawn_observers(
                                observation::ObservationSpec {
                                    client: client.clone(),
                                    watched_namespaces: vec![],
                                    scopes: vec![None],
                                    watched: vec![],
                                    served: vec![],
                                    clock,
                                },
                                topology_tx,
                                shutdown.clone(),
                                fatal.clone(),
                            )
                        } else {
                            vec![]
                        };
                        let sources = if observer {
                            vec![]
                        } else {
                            let selector = ResourceSelector::aiperf_jobs();
                            let source: Rc<dyn EventSource> =
                                Rc::new(KubeEventSource::new(client, selector.clone(), None));
                            vec![((selector, None), source)]
                        };
                        // Both branches drive kube-runtime itself: the observer also
                        // traverses the production per-request retry adapter.
                        let run = tokio::task::spawn_local(engine.run(sources, topology_rx));
                        while !run.is_finished() {
                            assert_eq!(
                                simulated.next_event_time(),
                                None,
                                "a terminal provider failure must not schedule any retry"
                            );
                            tokio::task::yield_now().await;
                        }
                        let result = run.await.expect("engine task");
                        for task in observers {
                            task.await.expect("observer exits after shutdown");
                        }
                        assert_eq!(simulated.next_event_time(), None);
                        assert!(shutdown.is_triggered());
                        assert_eq!(
                            calls.load(Ordering::SeqCst),
                            1,
                            "the watcher must never restart the provider"
                        );
                        if observer {
                            assert!(result.is_ok());
                            assert!(matches!(
                                fatal.borrow().as_ref(),
                                Some(RunError::Observation(_))
                            ));
                        } else {
                            assert!(matches!(result, Err(EngineError::CredentialProvider(_))));
                            assert!(fatal.borrow().is_none());
                        }
                        assert_eq!(simulated.now_ns(), 0);
                    }
                }
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn transient_watch_failure_still_reconnects_after_request_retries() {
        use crate::operator::engine::{clock::EngineClock, runtime::Shutdown};
        use crate::operator::handlers::observation::{ObservationSpec, spawn_observers};
        use aiperf_core::clock::SimClock;
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        tokio::task::LocalSet::new()
            .run_until(async {
                let calls = Arc::new(AtomicUsize::new(0));
                let seen = calls.clone();
                let client = Client::new(
                    tower::service_fn(move |_| {
                        seen.fetch_add(1, Ordering::SeqCst);
                        async {
                            Err::<Response<kube::client::Body>, _>(kube::Error::Service(
                                std::io::Error::new(
                                    std::io::ErrorKind::TimedOut,
                                    "connect timeout",
                                )
                                .into(),
                            ))
                        }
                    }),
                    "default",
                );
                let simulated = Rc::new(SimClock::new());
                let clock = EngineClock::simulated(simulated.clone(), 0).expect("clock");
                let shutdown = Shutdown::default();
                let fatal = Rc::new(RefCell::new(None));
                let (topology, _changes) = tokio::sync::mpsc::unbounded_channel();
                let tasks = spawn_observers(
                    ObservationSpec {
                        client,
                        watched_namespaces: vec![],
                        scopes: vec![None],
                        watched: vec![],
                        served: vec![],
                        clock,
                    },
                    topology,
                    shutdown.clone(),
                    fatal.clone(),
                );
                let mut delays = Vec::new();
                while tasks.iter().any(|task| !task.is_finished()) {
                    assert!(fatal.borrow().is_none(), "network failures stay retryable");
                    if calls.load(Ordering::SeqCst) == 10 {
                        shutdown.trigger();
                    } else if let Some(due) = simulated.next_event_time() {
                        delays.push(due - simulated.now_ns());
                        simulated.advance_to(due);
                    }
                    tokio::task::yield_now().await;
                }
                for task in tasks {
                    task.await.expect("observer exits after shutdown");
                }
                assert_eq!(calls.load(Ordering::SeqCst), 10);
                assert_eq!(
                    delays,
                    vec![
                        1_000_000_000,
                        1_000_000_000,
                        2_000_000_000,
                        3_000_000_000,
                        5_000_000_000,
                        8_000_000_000,
                        13_000_000_000,
                        21_000_000_000,
                        100_000_000,
                    ],
                    "eight per-request waits, then the outer observer reconnect backoff"
                );
            })
            .await;
    }

    fn operator_write_client(
        post: bool,
        terminal: Option<bool>,
        calls: Arc<std::sync::atomic::AtomicUsize>,
    ) -> Client {
        use std::sync::atomic::Ordering;

        Client::new(
            tower::service_fn(move |request: Request<kube::client::Body>| {
                assert_eq!(
                    request.method().as_str(),
                    if post { "POST" } else { "PATCH" }
                );
                let path = request.uri().path();
                assert!(if post {
                    path.ends_with("/events")
                } else {
                    path.ends_with("/aiperfjobs/sample")
                        || path.ends_with("/aiperfjobs/sample/status")
                });
                let call = calls.fetch_add(1, Ordering::SeqCst);
                async move {
                    if call == 1 {
                        return Err(match terminal {
                            Some(timeout) => terminal_provider_error(timeout),
                            None => kube::Error::Service(
                                std::io::Error::new(
                                    std::io::ErrorKind::TimedOut,
                                    "connect timeout",
                                )
                                .into(),
                            ),
                        });
                    }
                    Ok(Response::new(kube::client::Body::from(
                        serde_json::to_vec(&serde_json::json!({
                            "apiVersion": if post { "v1" } else { "aiperf.nvidia.com/v1alpha1" },
                            "kind": if post { "Event" } else { "AIPerfJob" },
                            "metadata": {"name": "sample", "namespace": "bench", "resourceVersion": "1"},
                        }))
                        .expect("response"),
                    )))
                }
            }),
            "bench",
        )
    }

    async fn operator_write(
        client: &Client,
        post: bool,
    ) -> Result<(), crate::operator::engine::error::EngineError> {
        use crate::operator::engine::{
            client::{KubeEventApi, KubeResourceApi},
            events::{EventApi, EventType, PostingSettings, build_event_body, object_reference},
            reconcile::ResourceApi,
            registry::ResourceSelector,
        };
        let body = serde_json::json!({
            "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
            "metadata": {"name": "sample", "namespace": "bench", "uid": "sample-uid"},
        });
        if post {
            let (_, event) = build_event_body(
                &object_reference(&body),
                EventType::Normal,
                "First",
                "message",
                &PostingSettings::default(),
                0,
            );
            KubeEventApi::new(client.clone())
                .post_event("bench", &event)
                .await
        } else {
            KubeResourceApi::new(client.clone(), &ResourceSelector::aiperf_jobs())
                .patch_merge(Some("bench"), "sample", &body)
                .await
                .map(|_| ())
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn operator_patch_and_event_post_refusals_stop_without_a_watch_failure() {
        use crate::operator::engine::{
            client::{KubeEventApi, KubeResourceApi, guard_provider_failures},
            clock::EngineClock,
            error::EngineError,
            events::{EventType, PostingSettings, spawn_poster},
            handler::handler_fn,
            reconcile::ReconcileSettings,
            registry::{Filters, HandlerRegistry, ResourceSelector},
            runtime::{OperatorEngine, ResourceBinding},
            watch::{EventSource, InformerEvent, InformerEventKind, RawEvent, ScriptedEventSource},
        };
        use std::cell::RefCell;
        use std::rc::Rc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        tokio::task::LocalSet::new()
            .run_until(async {
                for timeout in [true, false] {
                    for post in [true, false] {
                        let calls = Arc::new(AtomicUsize::new(0));
                        let (client, failures) = guard_provider_failures(operator_write_client(
                            post,
                            Some(timeout),
                            calls.clone(),
                        ));
                        operator_write(&client, post)
                            .await
                            .expect("initial credentials work");
                        let sim = Rc::new(aiperf_core::clock::SimClock::new());
                        let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
                        let poster = spawn_poster(
                            Rc::new(KubeEventApi::new(client.clone())),
                            PostingSettings {
                                post_normal: post,
                                post_warning: post,
                                post_error: post,
                                ..PostingSettings::default()
                            },
                            clock.clone(),
                        );
                        let sink = poster.sink();
                        let selector = ResourceSelector::aiperf_jobs();
                        let mut registry = HandlerRegistry::new();
                        registry.on_create(
                            selector.clone(),
                            "write",
                            Filters::default(),
                            handler_fn(|_| {
                                Box::pin(async { Ok(Some(serde_json::json!({"ready": true}))) })
                            }),
                        );
                        let mut engine = OperatorEngine::new(
                            registry,
                            ReconcileSettings::default(),
                            clock,
                            poster,
                        );
                        engine.bind(ResourceBinding {
                            selector: selector.clone(),
                            api: Rc::new(KubeResourceApi::new(client.clone(), &selector)),
                            status_subresource: true,
                        });
                        let engine = engine.shared();
                        let shutdown = engine.shutdown();
                        let body = serde_json::json!({
                            "apiVersion": "aiperf.nvidia.com/v1alpha1", "kind": "AIPerfJob",
                            "metadata": {"name": "sample", "namespace": "bench", "uid": "sample-uid", "resourceVersion": "1"},
                            "spec": {},
                        });
                        let events = if post {
                            sink.post(&body, EventType::Normal, "Second", "message");
                            vec![]
                        } else {
                            vec![InformerEvent {
                                resource: selector.clone(),
                                scope: Some("bench".to_owned()),
                                kind: InformerEventKind::Object(RawEvent {
                                    event_type: None,
                                    body,
                                }),
                            }]
                        };
                        let source: Rc<dyn EventSource> = Rc::new(ScriptedEventSource {
                            events: Rc::new(RefCell::new(events)),
                        });
                        let (_topology, changes) = tokio::sync::mpsc::unbounded_channel();
                        // Exercise worker/poster termination independently of the
                        // composition's additional client-wide failure supervisor.
                        let run = tokio::task::spawn_local(engine.run(
                            vec![((selector, Some("bench".to_owned())), source)],
                            changes,
                        ));
                        while !run.is_finished() {
                            assert_eq!(
                                sim.next_event_time(), None,
                                "terminal writes must not retry or requeue"
                            );
                            tokio::task::yield_now().await;
                        }
                        assert!(matches!(
                            run.await.expect("engine task"), Err(EngineError::CredentialProvider(_))
                        ));
                        assert!(shutdown.is_triggered());
                        assert_eq!(calls.load(Ordering::SeqCst), 2);
                        assert!(matches!(
                            failures.error(), Some(EngineError::CredentialProvider(_))
                        ));
                        assert!(matches!(
                            operator_write(&client, post).await, Err(EngineError::CredentialProvider(_))
                        ));
                        assert_eq!(
                            calls.load(Ordering::SeqCst), 2,
                            "cleanup cannot rerun the refused provider"
                        );
                        assert_eq!(sim.next_event_time(), None);
                    }
                }
            })
            .await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn operator_patch_and_event_post_transport_failures_remain_retryable() {
        use crate::operator::engine::{
            client::guard_provider_failures, clock::EngineClock, retry::with_backoffs,
        };
        use std::rc::Rc;
        use std::sync::atomic::{AtomicUsize, Ordering};

        for post in [true, false] {
            let calls = Arc::new(AtomicUsize::new(0));
            let (client, failures) =
                guard_provider_failures(operator_write_client(post, None, calls.clone()));
            operator_write(&client, post).await.expect("initial write");
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let clock = EngineClock::simulated(sim.clone(), 0).expect("clock");
            let operation = with_backoffs(&clock, "write", || operator_write(&client, post));
            tokio::pin!(operation);
            let mut waits = Vec::new();
            let result = loop {
                if let std::task::Poll::Ready(result) = futures::poll!(&mut operation) {
                    break result;
                }
                if let Some(due) = sim.next_event_time() {
                    waits.push(due - sim.now_ns());
                    sim.advance_to(due);
                }
                tokio::task::yield_now().await;
            };
            assert!(result.is_ok());
            assert_eq!(waits, [1_000_000_000]);
            assert_eq!(calls.load(Ordering::SeqCst), 3);
            assert!(
                failures.error().is_none(),
                "ordinary timeouts do not poison the client"
            );
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn lease_refusal_reaches_global_shutdown_even_when_the_consumer_ignores_it() {
        use crate::operator::engine::{
            client::{KubeLeaseStore, guard_provider_failures},
            error::EngineError,
            namespace_claim::LeaseStore,
            runtime::Shutdown,
        };
        use std::cell::Cell;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let calls = Arc::new(AtomicUsize::new(0));
        let seen = calls.clone();
        let raw = Client::new(
            tower::service_fn(move |request: Request<kube::client::Body>| {
                assert_eq!(request.method().as_str(), "PATCH");
                let call = seen.fetch_add(1, Ordering::SeqCst);
                async move {
                    if call > 0 {
                        return Err(terminal_provider_error(true));
                    }
                    Ok(Response::new(kube::client::Body::from(
                        br#"{"metadata":{"name":"aiperf-operator","namespace":"bench"}}"#.to_vec(),
                    )))
                }
            }),
            "bench",
        );
        let (client, mut failures) = guard_provider_failures(raw);
        let store = KubeLeaseStore::new(client);
        let patch = serde_json::json!({"spec": {"holderIdentity": "operator"}});
        store
            .merge_patch_lease("bench", &patch)
            .await
            .expect("initial renewal");
        let shutdown = Shutdown::default();
        let cleaned = Cell::new(false);
        let run = async {
            shutdown.wait().await;
            cleaned.set(true);
            Ok(())
        };
        let consumer = async {
            // NamespaceClaim logs/revokes authority on renewal failure. That
            // consumed error must still reach the composition's supervisor.
            let _ = store.merge_patch_lease("bench", &patch).await;
        };
        let (result, ()) = tokio::join!(failures.supervise(&shutdown, run), consumer);
        assert!(matches!(result, Err(EngineError::CredentialProvider(_))));
        assert!(shutdown.is_triggered());
        assert!(cleaned.get(), "supervision awaits the owner's cleanup");
        assert!(matches!(
            store.merge_patch_lease("bench", &patch).await,
            Err(EngineError::CredentialProvider(_))
        ));
        assert_eq!(
            calls.load(Ordering::SeqCst),
            2,
            "no re-acquire or cleanup provider execution"
        );
    }

    #[test]
    fn gate_excludes_mutations_overrides_upgrades_and_unknown_reads() {
        for operation in ["get", "list", "watch", "logs", "log_stream"] {
            let mut request = Request::get("/api/v1/namespaces/bench/pods")
                .body(kube::client::Body::empty())
                .unwrap();
            request.extensions_mut().insert(operation);
            assert!(eligible(&request));
            *request.method_mut() = Method::POST;
            assert!(!eligible(&request));
            *request.method_mut() = Method::GET;
            request.headers_mut().insert(
                http::header::AUTHORIZATION,
                http::HeaderValue::from_static("Bearer caller-owned"),
            );
            assert!(!eligible(&request));
        }
        assert!(eligible(
            &Request::get("/version")
                .body(kube::client::Body::empty())
                .unwrap()
        ));
        assert!(!eligible(
            &Request::get("/arbitrary")
                .body(kube::client::Body::empty())
                .unwrap()
        ));
        let mut request = Request::get("/api/v1/pods")
            .body(kube::client::Body::from(vec![1]))
            .unwrap();
        request.extensions_mut().insert("get");
        assert!(!eligible(&request));
    }

    fn forty_second_read_client() -> Client {
        let service = tower::service_fn(|_request: Request<kube::client::Body>| async {
            // Headers consume 20 seconds and the final frame arrives at 40
            // seconds. Any header/frame/idle reset would move the deadline
            // beyond that healthy completion instead of failing at 30.
            aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                Duration::from_secs(20),
            )
            .await;
            let frames = futures::stream::unfold(0_u8, |state| async move {
                match state {
                    0 => Some((
                        Ok::<_, std::convert::Infallible>(hyper::body::Frame::data(
                            bytes::Bytes::from_static(b"{"),
                        )),
                        1,
                    )),
                    1 => {
                        aiperf_core::clock::test_util::paused_clock::PausedClock::sleep_for(
                            Duration::from_secs(20),
                        )
                        .await;
                        Some((
                            Ok::<_, std::convert::Infallible>(hyper::body::Frame::data(
                                bytes::Bytes::from_static(b"}"),
                            )),
                            2,
                        ))
                    }
                    _ => None,
                }
            });
            Ok::<_, std::convert::Infallible>(Response::new(http_body_util::StreamBody::new(
                frames,
            )))
        });
        Client::new(service, "bench")
    }

    #[tokio::test(start_paused = true)]
    async fn get_send_and_slow_body_share_one_absolute_deadline() {
        let client = forty_second_read_client();
        let request = Request::get("/api/v1/namespaces/bench/pods")
            .body(kube::client::Body::empty())
            .expect("build LIST request");
        let response = send_prepared(&client, request, Some(API_TIMEOUT))
            .await
            .expect("response headers arrive before the deadline");
        let mut body = response.into_body();
        let first = body
            .frame()
            .await
            .expect("first body frame")
            .expect("first body frame succeeds");
        assert_eq!(first.data_ref().expect("data frame").as_ref(), b"{");

        let mut stalled = Box::pin(body.frame());
        assert!(
            stalled.as_mut().now_or_never().is_none(),
            "the second body frame must stall before virtual time advances"
        );
        tokio::time::advance(Duration::from_secs(5)).await;
        tokio::task::yield_now().await;
        assert!(
            stalled.as_mut().now_or_never().is_none(),
            "t=25 is inside the original send deadline"
        );
        tokio::time::advance(Duration::from_secs(10)).await;
        tokio::task::yield_now().await;
        let outcome = stalled
            .now_or_never()
            .expect("the absolute send/body deadline must complete the stalled read")
            .expect("the stalled body yields one terminal frame");
        let error = match outcome {
            Err(error) => error,
            Ok(_) => panic!("slow-drip progress must not reset the attempt deadline"),
        };
        assert!(
            is_network_attempt_timeout(&error),
            "the absolute attempt deadline must retain its typed network classification: {error}"
        );
        assert!(error.to_string().contains("per-attempt send/body deadline"));
    }

    #[tokio::test(start_paused = true)]
    async fn operator_allowance_completes_the_same_forty_second_read() {
        let client = forty_second_read_client();
        let request = Request::get("/api/v1/namespaces/bench/pods")
            .body(kube::client::Body::empty())
            .expect("build LIST request");
        let response = send_prepared(&client, request, Some(Duration::from_secs(300)))
            .await
            .expect("operator headers arrive at t=20");
        let mut body = response.into_body();
        let first = body
            .frame()
            .await
            .expect("first body frame")
            .expect("first body frame succeeds");
        assert_eq!(first.data_ref().expect("data frame").as_ref(), b"{");

        let mut final_frame = Box::pin(body.frame());
        assert!(
            final_frame.as_mut().now_or_never().is_none(),
            "the final frame must still be pending after the first frame"
        );
        tokio::time::advance(Duration::from_secs(20)).await;
        tokio::task::yield_now().await;
        let outcome = final_frame
            .now_or_never()
            .expect("operator allowance must admit the healthy t=40 frame")
            .expect("the healthy response yields a final frame");
        match outcome {
            Ok(frame) => assert_eq!(frame.data_ref().expect("data frame").as_ref(), b"}"),
            Err(error) => {
                panic!("operator allowance must not use the CLI's 30-second cap: {error}")
            }
        }
        assert!(
            body.frame().await.is_none(),
            "the healthy response must finish without a timeout or trailing error"
        );
    }

    #[tokio::test(start_paused = true)]
    async fn pending_read_send_uses_the_same_absolute_deadline() {
        let service = tower::service_fn(|_request: Request<kube::client::Body>| async {
            std::future::pending::<Result<Response<kube::client::Body>, std::convert::Infallible>>()
                .await
        });
        let client = Client::new(service, "bench");
        let request = Request::get("/api/v1/namespaces/bench/pods")
            .body(kube::client::Body::empty())
            .expect("build LIST request");
        let mut attempt = Box::pin(send_prepared(&client, request, Some(API_TIMEOUT)));
        assert!(
            attempt.as_mut().now_or_never().is_none(),
            "the first poll must start and then suspend the attempted send"
        );
        tokio::time::advance(Duration::from_secs(31)).await;
        tokio::task::yield_now().await;
        let outcome = attempt
            .as_mut()
            .now_or_never()
            .expect("the pending send must observe its deadline");
        let error = match outcome {
            Err(error) => error,
            Ok(_) => panic!("a send that never returns headers must fail"),
        };
        assert!(
            is_network_attempt_timeout(&error),
            "the absolute attempt deadline must retain its typed network classification: {error}"
        );
        assert!(error.to_string().contains("per-attempt send/body deadline"));
    }

    #[tokio::test(start_paused = true)]
    async fn long_lived_response_body_has_no_read_deadline_when_not_selected() {
        let service = tower::service_fn(|_request: Request<kube::client::Body>| async {
            let frames = futures::stream::pending::<
                Result<hyper::body::Frame<bytes::Bytes>, std::convert::Infallible>,
            >();
            Ok::<_, std::convert::Infallible>(Response::new(http_body_util::StreamBody::new(
                frames,
            )))
        });
        let client = Client::new(service, "bench");
        let request = Request::get("/api/v1/namespaces/bench/pods")
            .body(kube::client::Body::empty())
            .expect("build watch request");
        let response = send_prepared(&client, request, None)
            .await
            .expect("watch headers arrive");
        let mut body = response.into_body();
        let mut frame = Box::pin(body.frame());
        assert!(
            frame.as_mut().now_or_never().is_none(),
            "the long-lived body must begin with a pending frame"
        );
        tokio::time::advance(Duration::from_secs(31)).await;
        tokio::task::yield_now().await;
        assert!(
            frame.as_mut().now_or_never().is_none(),
            "watch and log streams must retain their long-lived behavior"
        );
    }

    #[tokio::test]
    async fn sdk_operation_markers_select_absolute_read_deadlines() {
        let observed = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let serving = std::sync::Arc::clone(&observed);
        let service = tower::service_fn(move |request: Request<kube::client::Body>| {
            let observed = std::sync::Arc::clone(&serving);
            async move {
                let operation = request
                    .extensions()
                    .get::<&'static str>()
                    .copied()
                    .unwrap_or("unknown")
                    .to_owned();
                observed
                    .lock()
                    .expect("operation log")
                    .push((operation.clone(), has_absolute_read_deadline(&request)));
                let body = match operation.as_str() {
                    "list" => serde_json::to_vec(&serde_json::json!({
                        "apiVersion": "v1",
                        "kind": "PodList",
                        "metadata": {"resourceVersion": "1"},
                        "items": []
                    }))
                    .expect("encode PodList"),
                    "get" => serde_json::to_vec(&serde_json::json!({
                        "apiVersion": "v1",
                        "kind": "Pod",
                        "metadata": {"name": "worker", "namespace": "bench"},
                        "spec": {"containers": [{"name": "worker", "image": "fixture"}]}
                    }))
                    .expect("encode Pod"),
                    _ => Vec::new(),
                };
                let content_type = if operation == "log_stream" {
                    "text/plain"
                } else {
                    "application/json"
                };
                Ok::<_, std::convert::Infallible>(
                    Response::builder()
                        .status(http::StatusCode::OK)
                        .header(http::header::CONTENT_TYPE, content_type)
                        .body(kube::client::Body::from(body))
                        .expect("build operation response"),
                )
            }
        });
        let api: Api<Pod> = Api::namespaced(Client::new(service, "bench"), "bench");
        api.list(&ListParams::default())
            .await
            .expect("list through the pinned SDK");
        api.get("worker").await.expect("get through the pinned SDK");
        let _watch = api
            .watch(&WatchParams::default().timeout(1), "1")
            .await
            .expect("watch through the pinned SDK");
        let _logs = api
            .log_stream("worker", &LogParams::default())
            .await
            .expect("log stream through the pinned SDK");
        assert_eq!(
            observed.lock().expect("operation log").as_slice(),
            [
                ("list".to_owned(), true),
                ("get".to_owned(), true),
                ("watch".to_owned(), false),
                ("log_stream".to_owned(), false),
            ]
        );
    }

    #[tokio::test]
    async fn plain_response_body_preserves_its_original_error_source() {
        let service = tower::service_fn(|_request: Request<kube::client::Body>| async {
            let frames = futures::stream::once(async {
                Err::<hyper::body::Frame<bytes::Bytes>, _>(std::io::Error::other(
                    "injected stream failure",
                ))
            });
            Ok::<_, std::convert::Infallible>(Response::new(http_body_util::StreamBody::new(
                frames,
            )))
        });
        let client = Client::new(service, "bench");
        let request = Request::get("/api/v1/namespaces/bench/pods")
            .body(kube::client::Body::empty())
            .expect("build watch request");
        let response = send_prepared(&client, request, None)
            .await
            .expect("watch headers arrive");
        let mut body = response.into_body();
        let outcome = body.frame().await.expect("one body error");
        let error = match outcome {
            Err(error) => error,
            Ok(_) => panic!("the injected body error must propagate"),
        };
        let kube::Error::Service(source) = error else {
            panic!("the stream failure must be a transport error");
        };
        assert!(
            source.downcast_ref::<std::io::Error>().is_some(),
            "plain bodies must not nest the original kube error in another Service: {source}"
        );
    }
}
