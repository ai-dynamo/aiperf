// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The operator's liveness/probe HTTP surface.
//!
//! The port of the probe half of the Python AIPerf operator's `239f65a0c4` main
//! module (the `@kopf.on.probe` handlers) plus the Python AIPerf operator's
//! resource projection (the `workload_resources` probe content). The client-side
//! connection policy that the Python AIPerf operator also carries lives in
//! [`crate::operator::http::connector`].
//!
//! kopf's liveness server (`--liveness=http://0.0.0.0:8080/healthz` in the
//! chart) serves exactly one route: GET on the configured path runs every
//! registered probe and answers a JSON map of handler id to result, cached
//! for 10 seconds (`probing_max_age`). The two registered probes are
//! `healthz` (the string `"ok"`) and `workload_resources` (the
//! [`OperatorResourceProbe`] payload), so the response body is
//! `{"healthz": "ok", "workload_resources": {...}}` in registration order.

use std::cell::RefCell;
use std::rc::Rc;
use std::time::Duration;

use crate::operator::engine::clock::EngineClock;
use crate::operator::objects::environment::ManifestEnvironment;
use aiperf_core::kubernetes_contracts::operator_resources::{
    OperatorResourceProbe, Requests, RoleResources,
};
use bytes::Bytes;
use http_body_util::Full;
use hyper::header::{CONTENT_TYPE, HeaderValue};
use serde_json::{Value, json};
use tokio::task::JoinHandle;

/// The kopf probe-cache freshness window (`probing_max_age`).
const PROBE_CACHE_MAX_AGE_NS: i64 = 10_000_000_000;

/// The in-flight connection bound: one semaphore permit per accepted
/// connection, so a stalled-peer flood queues in the kernel backlog instead
/// of retaining unbounded tasks and descriptors. The probe port is reachable
/// from any in-cluster source that can route to the pod, so it needs the same
/// discipline the admission webhook (`admission.rs`) and metrics
/// (`metrics.rs`) listeners apply.
const MAX_CONCURRENT_CONNECTIONS: usize = 128;

/// The per-connection lifetime bound, covering the request head, the handler,
/// and the response write: a peer that connects and stalls cannot retain a
/// task and descriptor past it.
const CONNECTION_DEADLINE_NS: i64 = 30_000_000_000;

/// A buffered response with `status`, an optional `Content-Type`, and
/// `body`, built with `Response::new` and typed header inserts rather than the
/// fallible `Response::builder()`, so the operator's HTTP servers have no
/// response-construction error path.
pub(crate) fn full_response(
    status: hyper::StatusCode,
    content_type: Option<HeaderValue>,
    body: impl Into<Bytes>,
) -> hyper::Response<Full<Bytes>> {
    let mut response = hyper::Response::new(Full::new(body.into()));
    *response.status_mut() = status;
    if let Some(content_type) = content_type {
        response.headers_mut().insert(CONTENT_TYPE, content_type);
    }
    response
}

/// Bounded backoff for transient listener-accept failures, shared by the
/// probe and admission accept loops.
///
/// A transient accept error — a peer aborting mid-handshake
/// (`ECONNABORTED`), a protocol error on the socket (`EPROTO`), a
/// momentarily exhausted descriptor table (`EMFILE`/`ENFILE`) — says nothing
/// about the listener, so the loop sleeps a doubling delay and retries
/// instead of ending the requested service; the delay resets on the first
/// success.
///
/// The retry never gives up. Every error these loops can observe is
/// recoverable: a descriptor shortage clears once descriptors are released,
/// and a genuinely dead listener keeps failing the accept anyway, so
/// stopping would only leave a requested service — the probe server, the
/// metrics endpoint, the admission webhook — permanently down after the
/// condition that caused it has passed. The callers drop the servers'
/// `JoinHandle`s, so nothing restarts a loop that returns. Past
/// [`Self::MAX_CONSECUTIVE_ERRORS`] straight failures the delay is already
/// capped at [`Self::MAX_DELAY`], so the loop keeps retrying at a bounded
/// rate; [`Self::is_exhausted`] tells the caller to escalate its log level
/// rather than to stop.
pub(crate) struct AcceptRetry {
    consecutive_errors: u32,
    delay: Duration,
}

impl AcceptRetry {
    /// The delay after the first failure.
    const INITIAL_DELAY: Duration = Duration::from_millis(10);
    /// The backoff cap; failures past it all wait this long.
    const MAX_DELAY: Duration = Duration::from_secs(1);
    /// The consecutive-failure count past which the caller escalates its log.
    const MAX_CONSECUTIVE_ERRORS: u32 = 32;

    /// Reset the backoff after a successful accept.
    pub(crate) fn succeeded(&mut self) {
        self.consecutive_errors = 0;
        self.delay = Self::INITIAL_DELAY;
    }

    /// Register one failed accept and return the delay before retrying.
    ///
    /// Always yields a delay — see the type's note on why the loop never
    /// stops.
    pub(crate) fn failed(&mut self) -> Duration {
        self.consecutive_errors += 1;
        let delay = self.delay;
        self.delay = (self.delay * 2).min(Self::MAX_DELAY);
        delay
    }

    /// Whether the consecutive-failure count has passed the bound.
    pub(crate) fn is_exhausted(&self) -> bool {
        self.consecutive_errors >= Self::MAX_CONSECUTIVE_ERRORS
    }

    /// The running consecutive-failure count, for the caller's log fields.
    pub(crate) fn consecutive_errors(&self) -> u32 {
        self.consecutive_errors
    }
}

impl Default for AcceptRetry {
    fn default() -> Self {
        Self {
            consecutive_errors: 0,
            delay: Self::INITIAL_DELAY,
        }
    }
}

/// Kubernetes quantity suffixes accepted by the Python AIPerf
/// `parse_quantity_exact` (`""`, `n`, `u`, `m`, and
/// the binary/decimal memory scales).
const QUANTITY_SUFFIXES: &[&str] = &[
    "", "n", "u", "m", "Ki", "Mi", "Gi", "Ti", "Pi", "Ei", "k", "K", "M", "G", "T", "P", "E",
];

/// Whether `value` is a valid, non-negative Kubernetes quantity.
///
/// The probe's use of `parse_quantity_exact`: an unparseable or negative
/// quantity makes the role's values unrepresentable (`None` in Python,
/// `available: false` here). The exact `Decimal` value is never needed, so
/// this validates the shape (`[+-]?digits[.digits][e[+-]digits]`, a known
/// suffix, `|adjusted| <= 128`, length <= 128) and reads the sign.
fn quantity_is_valid_nonnegative(value: &str) -> bool {
    let bytes = value.as_bytes();
    if bytes.is_empty() || bytes.len() > 128 {
        return false;
    }
    // ([+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)([a-zA-Z]*)
    let rest = match bytes.first() {
        Some(b'+' | b'-') => &bytes[1..],
        _ => bytes,
    };
    let negative = bytes.first() == Some(&b'-');
    let digit_count = rest.iter().take_while(|b| b.is_ascii_digit()).count();
    let mut index = digit_count;
    // Whole-part digits, or a leading-dot fraction.
    let has_whole = digit_count > 0;
    let mut has_fraction = false;
    if rest.get(index) == Some(&b'.') {
        index += 1;
        let fraction = rest[index..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count();
        has_fraction = true;
        index += fraction;
        if !has_whole && fraction == 0 {
            return false; // `.` alone, or `.<nondigit>`
        }
    }
    if !has_whole && !has_fraction {
        return false;
    }
    if matches!(rest.get(index), Some(b'e' | b'E')) {
        index += 1;
        if matches!(rest.get(index), Some(b'+' | b'-')) {
            index += 1;
        }
        let exponent = rest[index..]
            .iter()
            .take_while(|b| b.is_ascii_digit())
            .count();
        if exponent == 0 {
            return false;
        }
        index += exponent;
    }
    let suffix = &rest[index..];
    if !suffix.iter().all(|b| b.is_ascii_alphabetic()) {
        return false;
    }
    let Ok(suffix) = std::str::from_utf8(suffix) else {
        return false;
    };
    if !QUANTITY_SUFFIXES.contains(&suffix) {
        return false;
    }
    // The `abs(number.adjusted()) > 128` bound: `adjusted()` is the decimal
    // exponent of the most significant digit. Only absurd magnitudes trip
    // it, so an f64 reading of the mantissa is exact enough for the bound.
    let number: f64 = match value[..value.len() - suffix.len()].parse() {
        Ok(number) => number,
        Err(_) => return false,
    };
    // Zero has no most-significant digit; `Decimal(0).adjusted()` is 0, so
    // zero always passes the magnitude bound.
    if number != 0.0 && (!number.is_finite() || number.abs().log10().abs() > 128.0) {
        return false;
    }
    // Every suffix scale is positive, so the sign is the number's sign.
    !(negative && number != 0.0)
}

/// One role's effective quantities, or `None` when either value cannot
/// safely be represented as a diagnostic quantity.
///
/// Mirrors `resource_projection._requests`: the *string* is reflected
/// verbatim; rendering itself is unchanged, and a misconfigured or negative
/// quantity degrades the whole probe to `available: false` rather than
/// reflecting an arbitrary environment value through health diagnostics.
fn requests(
    settings: &crate::operator::objects::environment::ResourceSettings,
) -> Option<Requests> {
    if quantity_is_valid_nonnegative(&settings.cpu)
        && quantity_is_valid_nonnegative(&settings.memory)
    {
        Some(Requests {
            cpu: settings.cpu.clone(),
            memory: settings.memory.clone(),
        })
    } else {
        None
    }
}

/// The `workload_resources` probe payload: the effective producer geometry
/// (including environment overrides), `available: false` when any role's
/// quantities are unrepresentable.
#[must_use]
pub fn workload_resource_probe(manifest: &ManifestEnvironment) -> OperatorResourceProbe {
    let controller = requests(&manifest.system_controller);
    let sidecar = requests(&manifest.results_sidecar);
    let worker = requests(&manifest.worker_pod);
    match (controller, sidecar, worker) {
        (Some(controller), Some(results_sidecar), Some(worker_group)) => OperatorResourceProbe {
            schema_version: 1,
            available: true,
            resources: Some(RoleResources {
                controller,
                results_sidecar,
                worker_group,
            }),
        },
        _ => OperatorResourceProbe {
            schema_version: 1,
            available: false,
            resources: None,
        },
    }
}

/// Run every registered probe and render the JSON map, cached for
/// `PROBE_CACHE_MAX_AGE_NS` like kopf's `probing_container`.
fn collect_probes(
    clock: &EngineClock,
    manifest: &ManifestEnvironment,
    cache: &Rc<RefCell<Option<(i64, Value)>>>,
) -> Value {
    let now = clock.now_utc_ns();
    if let Some((stamp, cached)) = &*cache.borrow()
        && now.saturating_sub(*stamp) < PROBE_CACHE_MAX_AGE_NS
    {
        return cached.clone();
    }
    let body = json!({
        "healthz": "ok",
        "workload_resources": workload_resource_probe(manifest),
    });
    *cache.borrow_mut() = Some((now, body.clone()));
    body
}

/// Start the operator's probe server: `GET <path>` on `host:port`.
///
/// The configured liveness path returns the cached JSON map of registered
/// probes. `/readyz` separately evaluates current claim/informer/drain health
/// without caching and returns 503 when reconciliation is not ready. Other
/// paths return 404.
///
/// The listener is bound synchronously, before the accept loop is spawned,
/// so a bind failure fails startup — kopf awaits `site.start()`
/// inside the guarded "health reporter" root task, and when that task
/// raises, `run_tasks` cancels the other roots and re-raises: a requested probe
/// endpoint that cannot be served takes the whole operator down instead of
/// leaving it reconciling while observably unliveness-able. This is the
/// same startup-failure contract the metrics listener has
/// (`metrics.rs::start_metrics_server`).
///
/// Once bound, transient accept errors are retried with bounded backoff
/// (see `AcceptRetry`); a persistently failing listener keeps retrying at
/// the capped delay and escalates its log, because every error this loop can
/// observe is recoverable and nothing restarts a task that returns.
///
/// Must be called from within the operator's `LocalSet` — the accept loop
/// is `spawn_local`ed.
///
/// # Errors
///
/// Returns the socket error if binding or configuring the listener fails.
pub fn start_probe_server(
    clock: EngineClock,
    manifest: ManifestEnvironment,
    host: &str,
    port: u16,
    path: &str,
    readiness: Rc<dyn Fn() -> bool>,
) -> std::io::Result<JoinHandle<()>> {
    let host = host.to_owned();
    let path = path.to_owned();
    let listener = std::net::TcpListener::bind((host.as_str(), port))?;
    listener.set_nonblocking(true)?;
    let listener = tokio::net::TcpListener::from_std(listener)?;
    let cache: Rc<RefCell<Option<(i64, Value)>>> = Rc::new(RefCell::new(None));
    let connections = std::sync::Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_CONNECTIONS));
    Ok(tokio::task::spawn_local(async move {
        // The caller drops this task's JoinHandle, so nothing restarts the
        // loop: transient accept errors retry with bounded backoff, and a
        // listener that never succeeds keeps retrying at the capped delay
        // (escalating its log) rather than stopping, because every error
        // this loop can observe is recoverable.
        let mut accept_retry = AcceptRetry::default();
        loop {
            // Gate accepts on connection capacity; while saturated, new
            // peers queue in the kernel backlog. Nothing closes this
            // semaphore; if something ever did, stop serving rather than spin.
            let Ok(permit) = connections.clone().acquire_owned().await else {
                tracing::error!("probe connection semaphore closed; stopping the probe listener");
                return;
            };
            let (stream, _) = match listener.accept().await {
                Ok(accepted) => {
                    accept_retry.succeeded();
                    accepted
                }
                Err(error) => {
                    let delay = accept_retry.failed();
                    if accept_retry.is_exhausted() {
                        tracing::error!(
                            error = %error,
                            consecutive_errors = accept_retry.consecutive_errors(),
                            "probe listener accept keeps failing; retrying after backoff"
                        );
                    } else {
                        tracing::warn!(
                            error = %error,
                            consecutive_errors = accept_retry.consecutive_errors(),
                            "probe listener accept failed; retrying after backoff"
                        );
                    }
                    clock.sleep(delay).await;
                    continue;
                }
            };
            let cache = Rc::clone(&cache);
            let clock = clock.clone();
            let manifest = manifest.clone();
            let path = path.clone();
            let readiness = readiness.clone();
            tokio::task::spawn_local(async move {
                // Held until the connection task ends, releasing its capacity.
                let _permit = permit;
                let timer = clock.inner();
                let service = hyper::service::service_fn(
                    move |request: hyper::Request<hyper::body::Incoming>| {
                        let cache = Rc::clone(&cache);
                        let clock = clock.clone();
                        let manifest = manifest.clone();
                        let path = path.clone();
                        let readiness = readiness.clone();
                        async move {
                            // kopf registers only GET on the liveness path;
                            // anything else is a 405.
                            if request.method() != hyper::Method::GET {
                                return Ok::<_, std::convert::Infallible>(full_response(
                                    hyper::StatusCode::METHOD_NOT_ALLOWED,
                                    Some(HeaderValue::from_static("text/plain")),
                                    Bytes::from_static(b"Method Not Allowed"),
                                ));
                            }
                            let (status, body) = if request.uri().path() == "/readyz" {
                                // Never cache authority or drain state: SIGTERM
                                // and claim/informer failures must be visible on
                                // the very next probe, not ten seconds later.
                                let ready = readiness();
                                (
                                    if ready {
                                        hyper::StatusCode::OK
                                    } else {
                                        hyper::StatusCode::SERVICE_UNAVAILABLE
                                    },
                                    json!({"ready": ready}).to_string().into_bytes(),
                                )
                            } else if request.uri().path() == path {
                                (
                                    hyper::StatusCode::OK,
                                    collect_probes(&clock, &manifest, &cache)
                                        .to_string()
                                        .into_bytes(),
                                )
                            } else {
                                (hyper::StatusCode::NOT_FOUND, b"Not Found".to_vec())
                            };
                            Ok::<_, std::convert::Infallible>(full_response(
                                status,
                                Some(HeaderValue::from_static("application/json; charset=utf-8")),
                                body,
                            ))
                        }
                    },
                );
                // One deadline covers the request head, the handler, and the
                // response write: a stalled peer cannot retain the task and
                // descriptor past it. On expiry the connection future is
                // dropped and the stream closes.
                let expired = aiperf_core::clock::timeout(
                    &timer,
                    CONNECTION_DEADLINE_NS,
                    hyper::server::conn::http1::Builder::new()
                        .serve_connection(hyper_util::rt::TokioIo::new(stream), service),
                )
                .await
                .is_err();
                if expired {
                    tracing::debug!("probe connection reached its lifetime bound; closed");
                }
            });
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantity_validation_matches_parse_quantity_exact() {
        assert!(quantity_is_valid_nonnegative("75m"));
        assert!(quantity_is_valid_nonnegative("192Mi"));
        assert!(quantity_is_valid_nonnegative("3350m"));
        assert!(quantity_is_valid_nonnegative("6Gi"));
        assert!(quantity_is_valid_nonnegative("0"));
        assert!(quantity_is_valid_nonnegative("0.5"));
        assert!(quantity_is_valid_nonnegative("+2"));
        assert!(quantity_is_valid_nonnegative("1e3"));
        assert!(quantity_is_valid_nonnegative(".5"));
        assert!(!quantity_is_valid_nonnegative("-1"), "negative is unusable");
        assert!(!quantity_is_valid_nonnegative("-0.5Gi"));
        assert!(!quantity_is_valid_nonnegative("abc"));
        assert!(!quantity_is_valid_nonnegative("1x"));
        assert!(!quantity_is_valid_nonnegative(""));
        assert!(!quantity_is_valid_nonnegative("1.2.3"));
        assert!(!quantity_is_valid_nonnegative("1e"));
        assert!(!quantity_is_valid_nonnegative(&"9".repeat(129)));
    }

    #[test]
    fn the_probe_mirrors_the_effective_settings() {
        let manifest = ManifestEnvironment::default();
        let probe = workload_resource_probe(&manifest);
        assert!(probe.available);
        assert_eq!(probe.schema_version, 1);
        let resources = probe.resources.expect("available");
        assert_eq!(resources.controller.cpu, "75m");
        assert_eq!(resources.results_sidecar.memory, "192Mi");
        assert_eq!(resources.worker_group.memory, "6Gi");

        let mut broken = ManifestEnvironment::default();
        broken.worker_pod.cpu = "-1".to_owned();
        let probe = workload_resource_probe(&broken);
        assert!(!probe.available);
        assert!(probe.resources.is_none());
        // The wire shape keeps the camelCase contract.
        let body = serde_json::to_value(&probe).expect("serialize");
        assert_eq!(body, json!({"schemaVersion": 1, "available": false}));
    }

    #[test]
    fn accept_retry_doubles_to_a_cap_and_never_stops_retrying() {
        let mut retry = AcceptRetry::default();
        assert_eq!(retry.failed(), Duration::from_millis(10));
        assert_eq!(retry.failed(), Duration::from_millis(20));
        retry.succeeded();
        assert_eq!(retry.failed(), Duration::from_millis(10));

        // Past the bound the delay saturates at the cap and keeps yielding:
        // a listener is never abandoned, so a sustained recoverable failure
        // — an exhausted descriptor table, say — still retries and recovers
        // once the condition clears.
        let mut retry = AcceptRetry::default();
        let mut delays = Vec::new();
        for _ in 0..(AcceptRetry::MAX_CONSECUTIVE_ERRORS * 4) {
            delays.push(retry.failed());
        }
        assert!(delays.iter().all(|delay| *delay <= AcceptRetry::MAX_DELAY));
        assert_eq!(delays.last(), Some(&AcceptRetry::MAX_DELAY));
        assert!(retry.is_exhausted());
    }

    #[test]
    fn accept_retry_escalates_exactly_past_the_bound() {
        let mut retry = AcceptRetry::default();
        for _ in 0..(AcceptRetry::MAX_CONSECUTIVE_ERRORS - 1) {
            retry.failed();
            assert!(!retry.is_exhausted(), "still inside the bound");
        }
        retry.failed();
        assert!(retry.is_exhausted(), "the bound counts the failure itself");
        retry.succeeded();
        assert!(!retry.is_exhausted(), "a success clears the escalation");
    }

    #[tokio::test(flavor = "current_thread")]
    async fn the_probe_server_separates_cached_liveness_from_live_readiness() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock = EngineClock::simulated(sim, 1_792_972_800_000_000_000).expect("anchor");
                let ready = Rc::new(std::cell::Cell::new(false));
                let health = ready.clone();
                let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
                    .await
                    .expect("bind");
                let port = listener.local_addr().expect("addr").port();
                drop(listener);
                let task = start_probe_server(
                    clock,
                    ManifestEnvironment::default(),
                    "127.0.0.1",
                    port,
                    "/healthz",
                    Rc::new(move || health.get()),
                )
                .expect("the freshly released port binds");
                let client = crate::operator::http::connector::build_client(
                    &crate::operator::http::connector::ConnectorPolicy::default(),
                );
                let mut body = None;
                for _ in 0..100 {
                    tokio::task::yield_now().await;
                    let attempt = client
                        .request(
                            hyper::Request::builder()
                                .uri(format!("http://127.0.0.1:{port}/healthz"))
                                .body(Full::new(Bytes::new()))
                                .expect("request"),
                        )
                        .await;
                    if let Ok(response) = attempt {
                        body = Some(
                            http_body_util::BodyExt::collect(response.into_body())
                                .await
                                .expect("body")
                                .to_bytes(),
                        );
                        break;
                    }
                }
                let body: Value =
                    serde_json::from_slice(&body.expect("server answers")).expect("json");
                assert_eq!(body["healthz"], json!("ok"));
                assert_eq!(
                    body["workload_resources"]["available"],
                    json!(true),
                    "default settings are representable"
                );
                // No clock advance: readiness must not reuse the 10 s cache.
                for expected in [false, true, false] {
                    ready.set(expected);
                    let response = client
                        .request(
                            hyper::Request::builder()
                                .uri(format!("http://127.0.0.1:{port}/readyz"))
                                .body(Full::new(Bytes::new()))
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    assert_eq!(response.status().as_u16(), if expected { 200 } else { 503 });
                    let bytes = http_body_util::BodyExt::collect(response.into_body())
                        .await
                        .unwrap()
                        .to_bytes();
                    assert_eq!(
                        serde_json::from_slice::<Value>(&bytes).unwrap(),
                        json!({"ready": expected})
                    );
                }
                task.abort();
            })
            .await;
    }

    /// A peer that connects and never sends a request head cannot retain the
    /// connection task and descriptor: the per-connection deadline closes it.
    #[tokio::test(flavor = "current_thread")]
    async fn a_stalled_probe_connection_is_closed_at_the_lifetime_bound() {
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async {
                let sim = Rc::new(aiperf_core::clock::SimClock::new());
                let clock =
                    EngineClock::simulated(sim.clone(), 1_792_972_800_000_000_000).expect("anchor");
                let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
                    .await
                    .expect("bind");
                let port = listener.local_addr().expect("addr").port();
                drop(listener);
                let task = start_probe_server(
                    clock,
                    ManifestEnvironment::default(),
                    "127.0.0.1",
                    port,
                    "/healthz",
                    Rc::new(|| false),
                )
                .expect("the freshly released port binds");
                // Connect and stall: no request head is ever written, so the
                // connection task sits in the deadline's shadow.
                let client = tokio::net::TcpStream::connect(("127.0.0.1", port))
                    .await
                    .expect("connect");
                tokio::task::yield_now().await;
                // Cross the connection deadline; the server drops the task and
                // with it the stream, so the peer observes EOF rather than a
                // socket retained indefinitely.
                sim.advance_to(CONNECTION_DEADLINE_NS + 1);
                let mut closed = false;
                for _ in 0..10_000 {
                    tokio::task::yield_now().await;
                    match client.try_read(&mut [0u8; 1]) {
                        Ok(0) => {
                            closed = true;
                            break;
                        }
                        Ok(_) => panic!("the stalled peer received unexpected bytes"),
                        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => continue,
                        Err(error) => panic!("read failed: {error}"),
                    }
                }
                assert!(
                    closed,
                    "the stalled connection is closed at the lifetime bound"
                );
                task.abort();
            })
            .await;
    }
}
