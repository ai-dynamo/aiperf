// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Production Kubernetes client wiring for the operator.
//!
//! Client construction mirrors the Python AIPerf operator's `kubernetes_api.k8s_client`
//! through the shared resolver's in-cluster-first policy
//! (`crate::client::config::KubeconfigPolicy::InClusterFirst`):
//! an explicit kubeconfig/context is an override (never a fallback) that
//! skips the in-cluster attempt entirely; otherwise the in-cluster config
//! loads first and the default kubeconfig is the fallback. The chaos-only
//! `AIPERF_K8S_APISERVER_TLS_SERVER_NAME_OVERRIDE` applies to the in-cluster
//! path only: the client verifies the apiserver certificate against that
//! hostname while still dialing `KUBERNETES_SERVICE_HOST` (an L4 proxy in
//! chaos tests).
//!
//! All responses pass through a size-bounding layer: watch streams get a
//! per-record (newline-delimited) cap, every other response a total-body
//! cap, so a hostile or broken apiserver cannot exhaust operator memory.
//! Etcd's default request limit (~1.5 MiB) bounds individual stored objects,
//! not aggregate list responses: healthy lists can exceed the total-body cap
//! as object counts grow. The CRD informer uses small list pages to keep full
//! OpenAPI schemas within that cap; other informers retain their defaults.

use std::path::PathBuf;
use std::pin::Pin;
use std::task::{Context, Poll};
use std::time::Duration;

use crate::client::config::KubeconfigPolicy;
use bytes::Bytes;
use http_body::Body as _;
use http_body_util::BodyExt as _;
use kube::api::{ApiResource, DynamicObject, Patch, PatchParams, PostParams};
use kube::core::GroupVersionKind;
use kube::{Api, Client};
use serde_json::Value;

use crate::operator::engine::error::{ApiRejection, EngineError};
use crate::operator::engine::events::EventApi;
use crate::operator::engine::namespace_claim::{LeaseStore, LeaseView};
use crate::operator::engine::reconcile::ResourceApi;
use crate::operator::engine::registry::ResourceSelector;

/// kopf's `networking.request_timeout` default (5 minutes).
pub const DEFAULT_REQUEST_TIMEOUT: Duration = Duration::from_secs(300);

/// Total response-body cap for non-watch requests (matches the native CLI's
/// carrier-response cap).
pub const MAX_RESPONSE_BYTES: usize = 16 * 1024 * 1024;

/// Per-record cap on watch streams (any legitimate object is bounded by
/// etcd's request limit, ~1.5 MiB; 4 MiB leaves headroom for JobSets while
/// still failing closed on a runaway stream).
pub const MAX_WATCH_RECORD_BYTES: usize = 4 * 1024 * 1024;

/// How the operator's Kubernetes client is selected and bounded.
#[derive(Clone, Debug)]
pub struct ClientConfig {
    /// Explicit kubeconfig path (an override, never a fallback).
    pub kubeconfig: Option<PathBuf>,
    /// Explicit kubeconfig context (an override, never a fallback).
    pub context: Option<String>,
    /// Per-request timeout (kopf's `networking.request_timeout`).
    pub request_timeout: Duration,
}

impl Default for ClientConfig {
    /// No override (in-cluster first) and kopf's default request timeout.
    fn default() -> Self {
        Self {
            kubeconfig: None,
            context: None,
            request_timeout: DEFAULT_REQUEST_TIMEOUT,
        }
    }
}

impl ClientConfig {
    /// Build the client under the in-cluster-first policy: explicit
    /// kubeconfig/context wins; otherwise in-cluster, with the kubeconfig
    /// default as the fallback. The resolver applies the TLS server-name
    /// override to the in-cluster path only.
    pub async fn build_client(&self) -> Result<Client, EngineError> {
        let redact = |error: &dyn std::fmt::Display| {
            EngineError::Transport(aiperf_core::model::exchange::redact::redact_error_detail(
                &error.to_string(),
            ))
        };
        let mut config = crate::client::config::resolve(
            self.kubeconfig.as_deref(),
            self.context.as_deref(),
            KubeconfigPolicy::InClusterFirst,
        )
        .await
        .map_err(|error| redact(&error))?;
        config.config.connect_timeout = Some(self.request_timeout);
        config.config.read_timeout = Some(self.request_timeout);
        config.config.write_timeout = Some(self.request_timeout);
        let client = crate::client::prepare_scoped_kubernetes_client_with_request_timeout(
            config,
            self.request_timeout,
        )
        .await
        .map_err(|error| redact(&error))?;
        let namespace = client.default_namespace().to_owned();
        let service = tower::service_fn(move |request| {
            let client = client.clone();
            async move { client.send(request).await }
        });
        use tower::Layer as _;
        Ok(Client::new(
            LimitResponseBodiesLayer {
                max_watch_record_bytes: MAX_WATCH_RECORD_BYTES,
                max_response_bytes: MAX_RESPONSE_BYTES,
            }
            .layer(service),
            namespace,
        ))
    }
}

/// A tower layer enforcing response bounds: per-record (newline-delimited)
/// for watch streams, total-body otherwise.
#[derive(Clone)]
struct LimitResponseBodiesLayer {
    max_watch_record_bytes: usize,
    max_response_bytes: usize,
}

impl<S> tower::Layer<S> for LimitResponseBodiesLayer {
    type Service = LimitResponseBodies<S>;

    fn layer(&self, inner: S) -> Self::Service {
        LimitResponseBodies {
            inner,
            max_watch_record_bytes: self.max_watch_record_bytes,
            max_response_bytes: self.max_response_bytes,
        }
    }
}

#[derive(Clone)]
struct LimitResponseBodies<S> {
    inner: S,
    max_watch_record_bytes: usize,
    max_response_bytes: usize,
}

type BoxError = Box<dyn std::error::Error + Send + Sync>;
type BoxedBody = http_body_util::combinators::UnsyncBoxBody<Bytes, BoxError>;

impl<S, B> tower::Service<http::Request<kube::client::Body>> for LimitResponseBodies<S>
where
    S: tower::Service<http::Request<kube::client::Body>, Response = http::Response<B>>
        + Send
        + 'static,
    S::Future: Send + 'static,
    S::Error: Into<BoxError>,
    B: http_body::Body<Data = Bytes> + Send + 'static,
    B::Error: Into<BoxError>,
{
    type Response = http::Response<BoxedBody>;
    type Error = BoxError;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, cx: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        self.inner.poll_ready(cx).map_err(Into::into)
    }

    fn call(&mut self, request: http::Request<kube::client::Body>) -> Self::Future {
        let is_watch = request
            .uri()
            .query()
            .is_some_and(|query| query.split('&').any(|pair| pair == "watch=true"));
        let max_watch_record_bytes = self.max_watch_record_bytes;
        let max_response_bytes = self.max_response_bytes;
        let future = self.inner.call(request);
        Box::pin(async move {
            let response = future.await.map_err(Into::into)?;
            let (parts, body) = response.into_parts();
            let boxed = body.map_err(Into::into).boxed_unsync();
            let limited: BoxedBody = if is_watch {
                RecordLimitedBody {
                    inner: boxed,
                    record_bytes: 0,
                    max_record_bytes: max_watch_record_bytes,
                }
                .boxed_unsync()
            } else {
                TotalLimitedBody {
                    inner: boxed,
                    total_bytes: 0,
                    max_bytes: max_response_bytes,
                }
                .boxed_unsync()
            };
            Ok(http::Response::from_parts(parts, limited))
        })
    }
}

/// A body that fails once a single newline-delimited record exceeds the cap.
struct RecordLimitedBody {
    inner: BoxedBody,
    record_bytes: usize,
    max_record_bytes: usize,
}

/// A body that fails once the total response exceeds the cap.
struct TotalLimitedBody {
    inner: BoxedBody,
    total_bytes: usize,
    max_bytes: usize,
}

impl http_body::Body for RecordLimitedBody {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Bytes>, Self::Error>>> {
        let this = self.as_mut().get_mut();
        match Pin::new(&mut this.inner).poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    for &byte in data.iter() {
                        if byte == b'\n' {
                            this.record_bytes = 0;
                        } else {
                            this.record_bytes += 1;
                            if this.record_bytes > this.max_record_bytes {
                                return Poll::Ready(Some(Err(Box::from(
                                    "watch record exceeds the size limit",
                                ))));
                            }
                        }
                    }
                }
                Poll::Ready(Some(Ok(frame)))
            }
            other => other,
        }
    }
}

impl http_body::Body for TotalLimitedBody {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<http_body::Frame<Bytes>, Self::Error>>> {
        let this = self.as_mut().get_mut();
        match Pin::new(&mut this.inner).poll_frame(cx) {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref() {
                    this.total_bytes = this.total_bytes.saturating_add(data.len());
                    if this.total_bytes > this.max_bytes {
                        return Poll::Ready(Some(Err(Box::from(
                            "response exceeds the size limit",
                        ))));
                    }
                }
                Poll::Ready(Some(Ok(frame)))
            }
            other => other,
        }
    }
}

/// The `ApiResource` for a watched selector.
#[must_use]
pub fn api_resource(selector: &ResourceSelector) -> ApiResource {
    ApiResource::from_gvk_with_plural(
        &GroupVersionKind::gvk(&selector.group, &selector.version, &selector.kind),
        &selector.plural,
    )
}

/// Flatten a `DynamicObject` back to its wire-shaped `Value` (typed
/// `metadata` merges back over `data`).
#[must_use]
#[expect(
    clippy::unreachable,
    reason = "invariant: a DynamicObject's flattened `data` is an object (or null) for \
              every object read from or built for the API server, and its typed metadata \
              is plain string-keyed data, so serialization cannot fail"
)]
pub fn object_to_value(object: &DynamicObject) -> Value {
    serde_json::to_value(object).unwrap_or_else(|_| unreachable!("DynamicObject always serializes"))
}

/// Classify a kube error into the engine's error vocabulary.
///
/// Public because every crate that talks to the apiserver needs the same
/// classification, and a second spelling of it would let an api rejection and a
/// transport failure be told apart differently in different places — which
/// matters, because the retry delay depends on the distinction.
#[must_use]
pub fn api_error(error: kube::Error) -> EngineError {
    if crate::client::is_terminal_provider_error(&error) {
        return EngineError::CredentialProvider(error.to_string());
    }
    match error {
        kube::Error::Api(status) => EngineError::Api(ApiRejection {
            code: status.code,
            reason: status.reason,
        }),
        other => EngineError::Transport(aiperf_core::model::exchange::redact::redact_error_detail(
            &other.to_string(),
        )),
    }
}

/// An invocation-local terminal credential refusal, including failures consumed
/// by background event posting, claim renewal, or domain handlers.
#[derive(Clone)]
pub(crate) struct ProviderFailures {
    receiver: tokio::sync::watch::Receiver<Option<std::sync::Arc<kube::Error>>>,
}

impl ProviderFailures {
    /// The first terminal refusal, if any. Arbitrary service errors never enter
    /// this channel, so its diagnostics are the credential owner's safe ones.
    pub(crate) fn error(&self) -> Option<EngineError> {
        self.receiver
            .borrow()
            .as_ref()
            .map(|error| EngineError::CredentialProvider(error.to_string()))
    }

    /// Stop the engine on a refusal from any client consumer, then await its
    /// ordinary cleanup before returning the terminal error. This also reaches
    /// failures that a handler or event poster would otherwise log and swallow.
    pub(crate) async fn supervise(
        &mut self,
        shutdown: &crate::operator::engine::runtime::Shutdown,
        run: impl Future<Output = Result<(), EngineError>>,
    ) -> Result<(), EngineError> {
        tokio::pin!(run);
        tokio::select! {
            result = &mut run => {
                if let Some(error) = self.error() {
                    shutdown.trigger();
                    Err(error)
                } else {
                    result
                }
            }
            error = self.wait() => {
                shutdown.trigger();
                let _ = run.await;
                Err(error)
            }
        }
    }

    /// Wait for the first terminal refusal without imposing a deadline.
    pub(crate) async fn wait(&mut self) -> EngineError {
        loop {
            if let Some(error) = self.error() {
                return error;
            }
            if self.receiver.changed().await.is_err() {
                // All clients were dropped without a refusal.
                std::future::pending::<()>().await;
            }
        }
    }
}

/// Guard the operator's complete client, not just watches: an open watch can
/// outlive credentials while a PATCH, event POST, or Lease renewal refreshes
/// them. Capture terminal refusals before any consumer can flatten/drop them,
/// and reject later requests locally so cleanup cannot restart the provider.
pub(crate) fn guard_provider_failures(client: Client) -> (Client, ProviderFailures) {
    let namespace = client.default_namespace().to_owned();
    let (failures, receiver) =
        tokio::sync::watch::channel::<Option<std::sync::Arc<kube::Error>>>(None);
    let service = tower::service_fn(move |request| {
        let client = client.clone();
        let failures = failures.clone();
        async move {
            let refused = failures
                .borrow()
                .as_deref()
                .and_then(crate::client::clone_terminal_provider_error);
            if let Some(error) = refused {
                return Err(error);
            }
            let result = client.send(request).await;
            if let Some(error) = result
                .as_ref()
                .err()
                .and_then(crate::client::clone_terminal_provider_error)
            {
                let error = std::sync::Arc::new(error);
                let _ = failures.send_if_modified(|first| {
                    if first.is_some() {
                        false
                    } else {
                        *first = Some(error);
                        true
                    }
                });
            }
            result
        }
    });
    (
        Client::new(service, namespace),
        ProviderFailures { receiver },
    )
}

/// List every namespace name in the cluster, following pagination.
///
/// This is kopf's `namespace_observer` initial listing, used to expand
/// `--namespace`
/// pattern values into the concrete namespaces kopf would watch. Callers
/// decide what a 403 means (kopf falls back to the exact names); any other
/// failure propagates.
pub async fn list_namespace_names(client: &Client) -> Result<Vec<String>, EngineError> {
    let api: Api<k8s_openapi::api::core::v1::Namespace> = Api::all(client.clone());
    let mut params = kube::api::ListParams::default().limit(500);
    let mut names = Vec::new();
    loop {
        let list = api.list(&params).await.map_err(api_error)?;
        names.extend(
            list.items
                .into_iter()
                .filter_map(|namespace| namespace.metadata.name),
        );
        match list.metadata.continue_.as_deref() {
            Some(token) if !token.is_empty() => {
                params = params.continue_token(token);
            }
            _ => break,
        }
    }
    Ok(names)
}

/// The resource plurals one API group-version serves, from its discovery
/// document (`GET /apis/<group>/<version>`, or `GET /api/<version>` for the
/// core group) — kopf's `_read_version`,
/// the scan the resource observer matches handler selectors against before
/// any watcher is spawned.
///
/// A 404 means the whole group-version is gone — the last CRD of the group
/// was deleted, or none was ever installed — which kopf treats as "no
/// resources here", not an error: `Ok(None)`. Any other failure propagates
/// (a failed initial scan kills kopf's `resource_observer`, a root task,
/// and with it the operator).
///
/// The discovery endpoints are served to every authenticated identity (the
/// aggregated `system:discovery` ClusterRole), so the probe needs no CRD
/// read permission — which is exactly the permission a scoped operator
/// lacks.
pub async fn served_plurals(
    client: &Client,
    group: &str,
    version: &str,
) -> Result<Option<Vec<String>>, EngineError> {
    let path = if group.is_empty() {
        format!("/api/{version}")
    } else {
        format!("/apis/{group}/{version}")
    };
    let request = http::Request::get(path)
        .body(Vec::new())
        .map_err(|error| EngineError::Transport(error.to_string()))?;
    let result = client
        .request::<k8s_openapi::apimachinery::pkg::apis::meta::v1::APIResourceList>(request)
        .await;
    match result {
        Ok(list) => Ok(Some(
            list.resources
                .into_iter()
                .map(|resource| resource.name)
                // Subresource entries (`plural/status`) are not watchable
                // kinds; kopf's scan excludes them by the same test.
                .filter(|name| !name.contains('/'))
                .collect(),
        )),
        Err(kube::Error::Api(status)) if status.code == 404 => Ok(None),
        Err(error) => Err(api_error(error)),
    }
}

/// Run observation reads with kopf's bounded per-request retry window.
///
/// Only GETs are accepted. The local broker keeps sleeps on the injected
/// clock while satisfying kube's Send service boundary. Dropping the scope
/// cancels pending requests and sleeps; no task is detached. Successful watch
/// bodies stay streaming and retain the underlying client's size limits.
pub async fn with_observation_retries<T, F, Fut>(
    client: &Client,
    clock: &crate::operator::engine::clock::EngineClock,
    operation: F,
) -> T
where
    F: FnOnce(Client) -> Fut,
    Fut: Future<Output = T>,
{
    use futures::{StreamExt as _, stream::FuturesUnordered};
    use tokio::sync::{mpsc, oneshot};

    type Request = http::Request<kube::client::Body>;
    type Response = Result<http::Response<kube::client::Body>, kube::Error>;
    let (tx, mut rx) = mpsc::channel::<(Request, oneshot::Sender<Response>)>(16);
    let service = tower::service_fn(move |request: Request| {
        let tx = tx.clone();
        async move {
            let (reply, result) = oneshot::channel();
            tx.send((request, reply))
                .await
                .map_err(|_| kube::Error::Service("observation request scope closed".into()))?;
            result
                .await
                .map_err(|_| kube::Error::Service("observation request cancelled".into()))?
        }
    });
    let scoped = Client::new(service, client.default_namespace());
    let operation = operation(scoped);
    tokio::pin!(operation);
    let mut pending = FuturesUnordered::new();
    loop {
        tokio::select! {
            result = &mut operation => return result,
            Some((request, mut reply)) = rx.recv(), if pending.len() < 16 => {
                pending.push(async move {
                    tokio::select! {
                        () = reply.closed() => {}
                        result = observation_request(client, clock, request) => {
                            let _ = reply.send(result);
                        }
                    }
                });
            }
            Some(()) = pending.next(), if !pending.is_empty() => {}
        }
    }
}

/// kopf 1.44.6 networking.error_backoffs, before escalation to the observer.
const OBSERVATION_BACKOFFS: [u64; 8] = [1, 1, 2, 3, 5, 8, 13, 21];

async fn observation_request(
    client: &Client,
    clock: &crate::operator::engine::clock::EngineClock,
    request: http::Request<kube::client::Body>,
) -> Result<http::Response<kube::client::Body>, kube::Error> {
    if request.method() != http::Method::GET || !request.body().is_end_stream() {
        return Err(kube::Error::Service(
            "observation requires a bodyless GET".into(),
        ));
    }
    let (parts, _) = request.into_parts();
    // `attempt == OBSERVATION_BACKOFFS.len()` is the terminal attempt, one
    // past the last backoff: every path on it returns (escalating to the
    // observer, though it may still honour the server's Retry-After) instead
    // of sleeping another backoff, so the loop is bounded.
    let mut next_attempt = 0_usize;
    loop {
        let attempt = next_attempt;
        next_attempt += 1;
        let request = http::Request::from_parts(parts.clone(), kube::client::Body::empty());
        let response = client.send(request).await;
        let delay = match response {
            Ok(response) => {
                let code = response.status().as_u16();
                if !(code == 403 || code == 429 || (500..600).contains(&code)) {
                    return Ok(response);
                }
                let (parts, body) = response.into_parts();
                // Error bodies must remain bounded even for an injected client.
                let bytes = match http_body_util::Limited::new(body, MAX_RESPONSE_BYTES)
                    .collect()
                    .await
                {
                    Ok(body) => body.to_bytes(),
                    Err(error) => {
                        if attempt == OBSERVATION_BACKOFFS.len() {
                            return Err(kube::Error::Service(error));
                        }
                        clock
                            .sleep(Duration::from_secs(OBSERVATION_BACKOFFS[attempt]))
                            .await;
                        continue;
                    }
                };
                if attempt == OBSERVATION_BACKOFFS.len() {
                    // The outer watch loop may reconnect immediately after
                    // escalation. Preserve the server's minimum delay there too.
                    if code == 429 {
                        let delay = observation_retry_after(&parts.headers, &bytes);
                        if !delay.is_zero() {
                            clock.sleep(delay).await;
                        }
                    }
                    return Ok(http::Response::from_parts(parts, bytes.into()));
                }
                let scheduled = Duration::from_secs(OBSERVATION_BACKOFFS[attempt]);
                if code == 429 {
                    scheduled.max(observation_retry_after(&parts.headers, &bytes))
                } else {
                    scheduled
                }
            }
            Err(error) => {
                if crate::client::is_terminal_provider_error(&error)
                    || attempt == OBSERVATION_BACKOFFS.len()
                {
                    return Err(error);
                }
                Duration::from_secs(OBSERVATION_BACKOFFS[attempt])
            }
        };
        clock.sleep(delay).await;
    }
}

fn observation_retry_after(headers: &http::HeaderMap, body: &[u8]) -> Duration {
    // kopf accepts numeric Retry-After, falling back to Status details. Ignore
    // malformed/nonfinite delays rather than overflowing clock arithmetic.
    let seconds = headers
        .get(http::header::RETRY_AFTER)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<f64>().ok())
        .or_else(|| {
            serde_json::from_slice::<Value>(body)
                .ok()
                .and_then(|value| {
                    value
                        .pointer("/details/retryAfterSeconds")
                        .and_then(Value::as_f64)
                })
        });
    seconds
        .filter(|value| value.is_finite() && *value >= 0.0)
        .and_then(|value| Duration::try_from_secs_f64(value).ok())
        .unwrap_or_default()
}

/// The production [`ResourceApi`] over the kube client. Holds the client
/// and resource coordinates; the namespaced `Api` is built per call (a
/// cheap clone), so one binding serves every watched namespace.
pub struct KubeResourceApi {
    client: Client,
    resource: ApiResource,
}

impl KubeResourceApi {
    /// The API surface for one resource kind.
    #[must_use]
    pub fn new(client: Client, selector: &ResourceSelector) -> Self {
        Self {
            client,
            resource: api_resource(selector),
        }
    }

    fn api(&self, namespace: Option<&str>) -> Api<DynamicObject> {
        match namespace {
            Some(namespace) => Api::namespaced_with(self.client.clone(), namespace, &self.resource),
            None => Api::all_with(self.client.clone(), &self.resource),
        }
    }
}

impl ResourceApi for KubeResourceApi {
    fn patch_merge<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        patch: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
        Box::pin(async move {
            self.api(namespace)
                .patch(name, &PatchParams::default(), &Patch::Merge(patch))
                .await
                .map(|object: DynamicObject| object_to_value(&object))
                .map_err(api_error)
        })
    }

    fn patch_merge_status<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        patch: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
        Box::pin(async move {
            self.api(namespace)
                .patch_status(name, &PatchParams::default(), &Patch::Merge(patch))
                .await
                .map(|object: DynamicObject| object_to_value(&object))
                .map_err(api_error)
        })
    }

    fn patch_json_status<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        ops: &'a [Value],
    ) -> Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
        Box::pin(async move {
            let ops: json_patch::Patch = serde_json::from_value(Value::Array(ops.to_vec()))
                .map_err(|error| EngineError::Transport(format!("json patch: {error}")))?;
            // `patch_status`, not `patch`: a resource with the status
            // subresource enabled ignores `.status` writes sent to the main
            // endpoint, so the ops would apply to nothing.
            self.api(namespace)
                .patch_status(name, &PatchParams::default(), &Patch::<Value>::Json(ops))
                .await
                .map(|object: DynamicObject| object_to_value(&object))
                .map_err(api_error)
        })
    }

    fn patch_json<'a>(
        &'a self,
        namespace: Option<&'a str>,
        name: &'a str,
        ops: &'a [Value],
    ) -> Pin<Box<dyn Future<Output = Result<Value, EngineError>> + 'a>> {
        Box::pin(async move {
            let ops: json_patch::Patch = serde_json::from_value(Value::Array(ops.to_vec()))
                .map_err(|error| EngineError::Transport(format!("json patch: {error}")))?;
            self.api(namespace)
                .patch(name, &PatchParams::default(), &Patch::<Value>::Json(ops))
                .await
                .map(|object: DynamicObject| object_to_value(&object))
                .map_err(api_error)
        })
    }
}

/// The production [`LeaseStore`] over `coordination.k8s.io/v1` Leases.
pub struct KubeLeaseStore {
    client: Client,
}

impl KubeLeaseStore {
    /// The store over one client.
    #[must_use]
    pub fn new(client: Client) -> Self {
        Self { client }
    }

    fn api(&self, namespace: &str) -> Api<k8s_openapi::api::coordination::v1::Lease> {
        Api::namespaced(self.client.clone(), namespace)
    }
}

impl LeaseStore for KubeLeaseStore {
    fn create_lease<'a>(
        &'a self,
        namespace: &'a str,
        body: Value,
    ) -> Pin<Box<dyn Future<Output = Result<(), EngineError>> + 'a>> {
        Box::pin(async move {
            let lease: k8s_openapi::api::coordination::v1::Lease = serde_json::from_value(body)
                .map_err(|error| {
                    EngineError::Transport(format!("lease body does not decode: {error}"))
                })?;
            self.api(namespace)
                .create(&PostParams::default(), &lease)
                .await
                .map(|_| ())
                .map_err(api_error)
        })
    }

    fn read_lease<'a>(
        &'a self,
        namespace: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<LeaseView, EngineError>> + 'a>> {
        Box::pin(async move {
            let lease = self
                .api(namespace)
                .get(aiperf_core::kubernetes_contracts::vocabulary::LEASE_NAME)
                .await
                .map_err(api_error)?;
            let body = serde_json::to_value(&lease).map_err(|error| {
                EngineError::Transport(format!("lease does not re-encode: {error}"))
            })?;
            LeaseView::from_body(&body)
        })
    }

    fn replace_lease<'a>(
        &'a self,
        namespace: &'a str,
        body: Value,
    ) -> Pin<Box<dyn Future<Output = Result<(), EngineError>> + 'a>> {
        Box::pin(async move {
            let lease: k8s_openapi::api::coordination::v1::Lease = serde_json::from_value(body)
                .map_err(|error| {
                    EngineError::Transport(format!("lease body does not decode: {error}"))
                })?;
            self.api(namespace)
                .replace(
                    aiperf_core::kubernetes_contracts::vocabulary::LEASE_NAME,
                    &PostParams::default(),
                    &lease,
                )
                .await
                .map(|_| ())
                .map_err(api_error)
        })
    }

    fn merge_patch_lease<'a>(
        &'a self,
        namespace: &'a str,
        patch: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<(), EngineError>> + 'a>> {
        Box::pin(async move {
            self.api(namespace)
                .patch(
                    aiperf_core::kubernetes_contracts::vocabulary::LEASE_NAME,
                    &PatchParams::default(),
                    &Patch::Merge(patch),
                )
                .await
                .map(|_| ())
                .map_err(api_error)
        })
    }

    fn list_leases(
        &self,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<(String, LeaseView)>, EngineError>> + '_>> {
        Box::pin(async move {
            let api: Api<k8s_openapi::api::coordination::v1::Lease> = Api::all(self.client.clone());
            let params = kube::api::ListParams {
                field_selector: Some(format!(
                    "metadata.name={}",
                    aiperf_core::kubernetes_contracts::vocabulary::LEASE_NAME
                )),
                ..kube::api::ListParams::default()
            };
            let list = api.list(&params).await.map_err(api_error)?;
            let mut out = Vec::new();
            for lease in list.items {
                let Some(namespace) = lease.metadata.namespace.clone() else {
                    continue;
                };
                let body = serde_json::to_value(&lease).map_err(|error| {
                    EngineError::Transport(format!("lease does not re-encode: {error}"))
                })?;
                out.push((namespace, LeaseView::from_body(&body)?));
            }
            Ok(out)
        })
    }
}

/// The production [`EventApi`]: POST core/v1 Events (the only events API
/// the chart's RBAC grants).
pub struct KubeEventApi {
    client: Client,
}

impl KubeEventApi {
    /// The poster over one client.
    #[must_use]
    pub fn new(client: Client) -> Self {
        Self { client }
    }
}

impl EventApi for KubeEventApi {
    fn post_event<'a>(
        &'a self,
        namespace: &'a str,
        body: &'a Value,
    ) -> Pin<Box<dyn Future<Output = Result<(), EngineError>> + 'a>> {
        Box::pin(async move {
            let resource = ApiResource::from_gvk(&GroupVersionKind::gvk("", "v1", "Event"));
            let api: Api<DynamicObject> =
                Api::namespaced_with(self.client.clone(), namespace, &resource);
            let mut object: DynamicObject = serde_json::from_value(body.clone())
                .map_err(|error| EngineError::Transport(format!("event body: {error}")))?;
            object.metadata.name = None;
            api.create(&PostParams::default(), &object)
                .await
                .map(|_| ())
                .map_err(api_error)
        })
    }
}

use std::future::Future;

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test(flavor = "current_thread")]
    async fn generated_event_committed_before_invalid_201_body_is_never_reposted() {
        use crate::operator::engine::{
            clock::EngineClock,
            events::{EventType, PostingSettings, spawn_poster},
            retry::REQUEST_BACKOFFS,
        };
        use http_body_util::BodyExt as _;
        use std::rc::Rc;
        use std::sync::{Arc, Mutex};
        use tower::Layer as _;

        for oversized in [false, true] {
            tokio::task::LocalSet::new()
                .run_until(async {
                    let committed = Arc::new(Mutex::new(Vec::<Value>::new()));
                    let recorded = committed.clone();
                    let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
                        let recorded = recorded.clone();
                        async move {
                            assert_eq!(request.method(), http::Method::POST);
                            assert_eq!(request.uri().path(), "/api/v1/namespaces/ns/events");
                            let bytes = request.into_body().collect().await.unwrap().to_bytes();
                            let mut event: Value = serde_json::from_slice(&bytes).unwrap();
                            assert_eq!(event.pointer("/metadata/generateName").and_then(Value::as_str), Some("kopf-event-"));
                            assert!(event.pointer("/metadata/name").is_none_or(Value::is_null));
                            // Commit the generated-name create BEFORE corrupting
                            // its response: the ambiguous-success boundary.
                            {
                                let mut store = recorded.lock().unwrap();
                                let index = store.len() + 1;
                                event["metadata"]["name"] = serde_json::json!(format!("kopf-event-{index}"));
                                event["metadata"]["uid"] = serde_json::json!(format!("event-uid-{index}"));
                                store.push(event.clone());
                            }
                            let mut response = serde_json::to_vec(&event).unwrap();
                            if oversized {
                                response.resize(MAX_RESPONSE_BYTES + 1, b' ');
                            } else {
                                assert!(response.pop().is_some());
                            }
                            Ok::<_, std::convert::Infallible>(http::Response::builder()
                                .status(201)
                                .header("content-type", "application/json")
                                .body(kube::client::Body::from(response))
                                .unwrap())
                        }
                    });
                    let service = LimitResponseBodiesLayer {
                        max_watch_record_bytes: MAX_WATCH_RECORD_BYTES,
                        max_response_bytes: MAX_RESPONSE_BYTES,
                    }.layer(service);
                    let client = Client::new(service, "ns");
                    let api: Rc<dyn EventApi> = Rc::new(KubeEventApi::new(client));
                    let sim = Rc::new(aiperf_core::clock::SimClock::new());
                    let clock = EngineClock::simulated(sim.clone(), 0).unwrap();
                    let poster = spawn_poster(api, PostingSettings::default(), clock);
                    poster.sink().post(
                        &serde_json::json!({
                            "apiVersion": "aiperf.nvidia.com/v1alpha1",
                            "kind": "AIPerfJob",
                            "metadata": {"name": "job", "namespace": "ns", "uid": "job-uid"}
                        }),
                        EventType::Warning,
                        "Committed",
                        "response unreadable",
                    );
                    for _ in 0..32 {
                        tokio::task::yield_now().await;
                    }
                    assert_eq!(committed.lock().unwrap().len(), 1, "the initial create must commit");
                    let mut now = 0_i64;
                    for delay in REQUEST_BACKOFFS {
                        now += i64::try_from(delay.as_nanos()).unwrap();
                        sim.advance_to(now);
                        for _ in 0..32 {
                            tokio::task::yield_now().await;
                        }
                    }
                    poster.stop().await;
                    let store = committed.lock().unwrap();
                    assert_eq!(store.len(), 1, "ambiguous 201 must not create another generated-name Event (oversized={oversized})");
                    assert_eq!(store[0]["metadata"]["name"], "kopf-event-1");
                })
                .await;
        }
    }

    #[tokio::test]
    async fn non_crd_list_body_over_cap_is_rejected() {
        use tower::Layer as _;

        // Valid PodList JSON, padded past the real production cap. The list
        // has no watch=true query, so the total-body bound must still apply.
        let mut body = br#"{"apiVersion":"v1","kind":"PodList","metadata":{},"items":[]}"#.to_vec();
        body.resize(MAX_RESPONSE_BYTES + 1, b' ');
        let service = tower::service_fn(move |request: http::Request<kube::client::Body>| {
            assert_eq!(request.uri().path(), "/api/v1/pods");
            let body = body.clone();
            async move {
                Ok::<_, std::convert::Infallible>(http::Response::new(http_body_util::Full::new(
                    Bytes::from(body),
                )))
            }
        });
        let client = Client::new(
            LimitResponseBodiesLayer {
                max_watch_record_bytes: MAX_WATCH_RECORD_BYTES,
                max_response_bytes: MAX_RESPONSE_BYTES,
            }
            .layer(service),
            "default",
        );
        let api: Api<k8s_openapi::api::core::v1::Pod> = Api::all(client);
        let error = api
            .list(&kube::api::ListParams::default())
            .await
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("response exceeds the size limit"),
            "unexpected list error: {error}"
        );
    }

    #[tokio::test(flavor = "current_thread")]
    async fn observation_http_retries_transient_codes_and_honors_retry_after() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        for (code, header, details, expected) in [
            (503, None, None, 1),
            (403, None, None, 1),
            (429, Some("60"), None, 60),
            (429, None, Some(90), 90),
        ] {
            let calls = Arc::new(AtomicUsize::new(0));
            let seen = calls.clone();
            let client = Client::new(
                tower::service_fn(move |_| {
                    let first = seen.fetch_add(1, Ordering::SeqCst) == 0;
                    async move {
                        let mut response =
                            http::Response::new(kube::client::Body::from(if first {
                                serde_json::to_vec(&serde_json::json!({
                                    "apiVersion":"v1", "kind":"Status", "code":code,
                                    "details":{"retryAfterSeconds":details}
                                }))
                                .expect("status")
                            } else {
                                b"{}".to_vec()
                            }));
                        if first {
                            *response.status_mut() =
                                http::StatusCode::from_u16(code).expect("code");
                            if let Some(header) = header {
                                response.headers_mut().insert(
                                    http::header::RETRY_AFTER,
                                    header.parse().expect("header"),
                                );
                            }
                        }
                        Ok::<_, kube::Error>(response)
                    }
                }),
                "default",
            );
            let simulated = std::rc::Rc::new(aiperf_core::clock::SimClock::new());
            let clock =
                crate::operator::engine::clock::EngineClock::simulated(simulated.clone(), 0)
                    .expect("clock");
            let operation = with_observation_retries(&client, &clock, |client| async move {
                client
                    .request::<Value>(
                        http::Request::get("/apis/example/v1")
                            .body(Vec::new())
                            .expect("request"),
                    )
                    .await
            });
            let assertions = async {
                while simulated.next_event_time().is_none() {
                    tokio::task::yield_now().await;
                }
                assert_eq!(calls.load(Ordering::SeqCst), 1);
                let due = simulated.next_event_time().expect("retry sleep");
                assert_eq!(due - simulated.now_ns(), expected * 1_000_000_000);
                simulated.advance_to(due);
            };
            let (result, ()) = tokio::join!(operation, assertions);
            assert!(result.is_ok(), "{result:?}");
            assert_eq!(calls.load(Ordering::SeqCst), 2);
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn observation_http_exhausts_bounded_retries_but_not_permanent_rejections() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        for (code, attempts) in [(503, 9), (403, 9), (429, 9), (400, 1), (401, 1), (404, 1)] {
            let calls = Arc::new(AtomicUsize::new(0));
            let seen = calls.clone();
            let client = Client::new(
                tower::service_fn(move |_| {
                    seen.fetch_add(1, Ordering::SeqCst);
                    async move {
                        let mut response = http::Response::new(kube::client::Body::from(
                            serde_json::to_vec(&serde_json::json!({
                                "apiVersion":"v1", "kind":"Status", "status":"Failure",
                                "code":code, "reason":"scripted", "message":"scripted"
                            }))
                            .expect("status"),
                        ));
                        *response.status_mut() = http::StatusCode::from_u16(code).expect("code");
                        Ok::<_, kube::Error>(response)
                    }
                }),
                "default",
            );
            let simulated = std::rc::Rc::new(aiperf_core::clock::SimClock::new());
            let clock =
                crate::operator::engine::clock::EngineClock::simulated(simulated.clone(), 0)
                    .expect("clock");
            let operation = with_observation_retries(&client, &clock, |client| async move {
                client
                    .request::<Value>(
                        http::Request::get("/api/v1/namespaces")
                            .body(Vec::new())
                            .expect("request"),
                    )
                    .await
            });
            let assertions = async {
                if attempts > 1 {
                    for seconds in OBSERVATION_BACKOFFS {
                        while simulated.next_event_time().is_none() {
                            tokio::task::yield_now().await;
                        }
                        let due = simulated.next_event_time().expect("retry sleep");
                        assert_eq!(due - simulated.now_ns(), (seconds as i64) * 1_000_000_000);
                        simulated.advance_to(due);
                    }
                }
            };
            let (result, ()) = tokio::join!(operation, assertions);
            assert!(result.is_err());
            assert_eq!(calls.load(Ordering::SeqCst), attempts);
        }
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancelled_observation_retry_removes_deadline_while_scope_stays_alive() {
        use std::sync::{
            Arc,
            atomic::{AtomicUsize, Ordering},
        };
        let calls = Arc::new(AtomicUsize::new(0));
        let seen = calls.clone();
        let client = Client::new(
            tower::service_fn(move |_| {
                seen.fetch_add(1, Ordering::SeqCst);
                async {
                    let mut response =
                        http::Response::new(kube::client::Body::from(b"{}".to_vec()));
                    *response.status_mut() = http::StatusCode::TOO_MANY_REQUESTS;
                    response
                        .headers_mut()
                        .insert(http::header::RETRY_AFTER, "90".parse().expect("header"));
                    Ok::<_, kube::Error>(response)
                }
            }),
            "default",
        );
        let simulated = std::rc::Rc::new(aiperf_core::clock::SimClock::new());
        let clock = crate::operator::engine::clock::EngineClock::simulated(simulated.clone(), 0)
            .expect("clock");
        let (cancel, cancelled) = tokio::sync::oneshot::channel::<()>();
        let (dropped, drop_seen) = tokio::sync::oneshot::channel::<()>();
        let (finish, finished) = tokio::sync::oneshot::channel::<()>();
        let operation = with_observation_retries(&client, &clock, |client| async move {
            let request = client.request::<Value>(
                http::Request::get("/api/v1/namespaces")
                    .body(Vec::new())
                    .expect("request"),
            );
            tokio::select! {
                _ = request => panic!("retry should remain parked"),
                _ = cancelled => {}
            }
            dropped.send(()).expect("drop notice");
            // Keep the broker scope alive after the individual request ends.
            finished.await.expect("finish");
        });
        let assertions = async {
            while simulated.next_event_time().is_none() {
                tokio::task::yield_now().await;
            }
            assert_eq!(simulated.next_event_time(), Some(90_000_000_000));
            cancel.send(()).expect("cancel");
            drop_seen.await.expect("request dropped");
            for _ in 0..32 {
                tokio::task::yield_now().await;
            }
            assert_eq!(
                calls.load(Ordering::SeqCst),
                1,
                "cancelled request never retries"
            );
            assert_eq!(
                simulated.next_event_time(),
                None,
                "cancelled wait leaves no timeline event"
            );
            assert_eq!(simulated.now_ns(), 0);
            finish.send(()).expect("finish scope");
        };
        tokio::join!(operation, assertions);
    }

    #[test]
    fn api_resource_uses_plural_and_kind() {
        let resource = api_resource(&ResourceSelector::aiperf_jobs());
        assert_eq!(resource.group, "aiperf.nvidia.com");
        assert_eq!(resource.version, "v1alpha1");
        assert_eq!(resource.plural, "aiperfjobs");
        assert_eq!(resource.kind, "AIPerfJob");
    }

    /// Two loopback contexts whose namespaces identify which one was selected.
    fn two_context_kubeconfig(dir: &std::path::Path) -> PathBuf {
        let path = dir.join("config");
        std::fs::write(
            &path,
            r#"apiVersion: v1
kind: Config
current-context: first
contexts:
- name: first
  context: {cluster: loopback, user: user, namespace: first-ns}
- name: second
  context: {cluster: loopback, user: user, namespace: second-ns}
clusters:
- name: loopback
  cluster: {server: "http://127.0.0.1:1"}
users:
- name: user
  user: {token: fixture-token}
"#,
        )
        .expect("write kubeconfig fixture");
        path
    }

    fn build(config: &ClientConfig) -> Result<Client, EngineError> {
        // The isolated child runs without any prior provider installation.
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("test runtime")
            .block_on(config.build_client())
    }

    /// In-cluster-first: an explicit kubeconfig/context is an override that
    /// skips the in-cluster attempt even when the service environment is set.
    #[test]
    fn explicit_override_selects_the_kubeconfig_context_and_skips_in_cluster() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = two_context_kubeconfig(dir.path());
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(explicit_override_selects_the_kubeconfig_context_and_skips_in_cluster)
            ),
            &[
                ("HTTPS_PROXY", None),
                ("https_proxy", None),
                ("KUBECONFIG", None),
                ("KUBERNETES_SERVICE_HOST", Some("10.0.0.1")),
                ("KUBERNETES_SERVICE_PORT", Some("443")),
            ],
        ) {
            return;
        }
        let mut config = ClientConfig {
            kubeconfig: Some(path.clone()),
            context: Some("second".to_owned()),
            ..ClientConfig::default()
        };
        assert_eq!(
            build(&config).expect("client").default_namespace(),
            "second-ns"
        );
        config.context = None;
        assert_eq!(
            build(&config).expect("client").default_namespace(),
            "first-ns"
        );
    }

    /// A context-only override reads the default kubeconfig (`KUBECONFIG`).
    #[test]
    fn context_only_override_reads_the_default_kubeconfig() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = two_context_kubeconfig(dir.path());
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(context_only_override_reads_the_default_kubeconfig)
            ),
            &[
                ("HTTPS_PROXY", None),
                ("https_proxy", None),
                ("KUBECONFIG", Some(path.to_str().expect("utf-8 path"))),
            ],
        ) {
            return;
        }
        let config = ClientConfig {
            context: Some("second".to_owned()),
            ..ClientConfig::default()
        };
        assert_eq!(
            build(&config).expect("client").default_namespace(),
            "second-ns"
        );
    }

    /// Without an override the in-cluster attempt runs first; when it fails
    /// the default kubeconfig is the fallback.
    #[test]
    fn failed_in_cluster_attempt_falls_back_to_the_default_kubeconfig() {
        let dir = tempfile::tempdir().expect("tempdir");
        let path = two_context_kubeconfig(dir.path());
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(failed_in_cluster_attempt_falls_back_to_the_default_kubeconfig)
            ),
            &[
                ("HTTPS_PROXY", None),
                ("https_proxy", None),
                ("KUBECONFIG", Some(path.to_str().expect("utf-8 path"))),
                ("KUBERNETES_SERVICE_HOST", None),
                ("KUBERNETES_SERVICE_PORT", None),
            ],
        ) {
            return;
        }
        let config = ClientConfig::default();
        assert_eq!(
            build(&config).expect("client").default_namespace(),
            "first-ns"
        );
    }

    /// An unreadable explicit kubeconfig is a transport error, never an
    /// in-cluster or default-kubeconfig fallback.
    #[test]
    fn unreadable_explicit_kubeconfig_is_a_transport_error_without_fallback() {
        let dir = tempfile::tempdir().expect("tempdir");
        let fallback = two_context_kubeconfig(dir.path());
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::",
                stringify!(unreadable_explicit_kubeconfig_is_a_transport_error_without_fallback)
            ),
            &[
                ("HTTPS_PROXY", None),
                ("https_proxy", None),
                ("KUBECONFIG", Some(fallback.to_str().expect("utf-8 path"))),
            ],
        ) {
            return;
        }
        let mut config = ClientConfig {
            kubeconfig: Some(dir.path().join("missing")),
            ..ClientConfig::default()
        };
        let Err(EngineError::Transport(message)) = build(&config) else {
            panic!("an unreadable explicit kubeconfig must fail as a transport error");
        };
        assert!(message.contains("failed to read kubeconfig"), "{message}");
        config.kubeconfig = None;
        config.context = Some("absent".to_owned());
        let Err(EngineError::Transport(message)) = build(&config) else {
            panic!("an absent explicit context must fail as a transport error");
        };
        assert_eq!(message, "failed to load current context: absent");
    }
}
