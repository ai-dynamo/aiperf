// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Prometheus metrics for the AIPerf operator.
//!
//! The port of the Python AIPerf operator's metrics module. Exposes a `/metrics` HTTP
//! endpoint on a dedicated port (default 9090) so cluster operators can
//! scrape reconcile latency, error rate, and per-handler outcome counts
//! without going through the results sidecar (a separate container that
//! cannot see the operator process's in-memory state).
//!
//! Metric names, types, labels, help strings, and the histogram buckets are
//! an external contract and are copied verbatim from the Python operator:
//!
//! - `aiperf_operator_handler_duration_seconds{handler}` — Histogram,
//!   buckets `(0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0)`.
//! - `aiperf_operator_handler_total{handler, outcome}` — Counter, with
//!   `outcome ∈ {success, retry, fatal, error}`.
//! - `aiperf_operator_completion_claim_races_total` — Counter.
//!
//! On Linux the same registry also exports native `process_*` CPU, memory,
//! start-time and file-descriptor metrics (plus the native thread count).
//! These retain the Python client's six standard process metric names. The
//! native collector measures CPU/start time at whole-second precision rather
//! than Python's fractional seconds. Python interpreter and GC metrics have no
//! Rust analogue and are deliberately omitted, not fabricated. On other
//! platforms the Linux-only process collector is unavailable.
//!
//! Exposition follows `prometheus_client.start_http_server`: every request
//! gets the current exposition (the WSGI app does not discriminate by path
//! or method), gzip-compressed when the client accepts it. The classic text
//! response matches pinned `prometheus_client` 0.23.1's
//! `text/plain; version=1.0.0; charset=utf-8`. The Rust encoder has no
//! OpenMetrics writer, so it does not negotiate `application/openmetrics-text`.

use std::future::Future;
use std::rc::Rc;
use std::sync::LazyLock;

use crate::operator::engine::clock::EngineClock;
use aiperf_core::clock::Clock;
use prometheus::{
    Encoder as _, HistogramOpts, HistogramVec, IntCounter, IntCounterVec, Opts, Registry,
    TextEncoder,
};

/// The `outcome` label vocabulary of `aiperf_operator_handler_total`.
///
/// - `Success`: the handler returned normally.
/// - `Retry`: the handler asked for a retry (kopf's `TemporaryError`; the
///   engine re-dispatches after the configured delay — not a real failure).
/// - `Fatal`: the handler failed permanently (kopf's `PermanentError`; the
///   CR is stuck and needs operator attention).
/// - `Error`: anything else, including cancellation. The counter labels
///   retry and fatal separately so operators can alert on "stuck CR" without
///   false positives from transient apiserver hiccups.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum HandlerOutcome {
    /// Handler returned normally.
    Success,
    /// Handler asked to be retried.
    Retry,
    /// Handler failed permanently.
    Fatal,
    /// Any other failure, including cancellation.
    Error,
}

impl HandlerOutcome {
    /// The label value spelling.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Success => "success",
            Self::Retry => "retry",
            Self::Fatal => "fatal",
            Self::Error => "error",
        }
    }
}

/// The operator's Prometheus metric set, registered in one registry.
pub struct OperatorMetrics {
    registry: Registry,
    handler_duration: HistogramVec,
    handler_total: IntCounterVec,
    completion_claim_races: IntCounter,
}

impl OperatorMetrics {
    #[expect(
        clippy::expect_used,
        reason = "invariant: every metric is built from literal names, help strings, \
                  label sets and sorted buckets, and each is registered exactly once into \
                  the fresh registry created here; the unit tests construct it"
    )]
    fn new() -> Self {
        let registry = Registry::new();
        // Register into the operator registry, not prometheus's separate default
        // registry: this is the registry the HTTP endpoint actually gathers.
        #[cfg(target_os = "linux")]
        registry
            .register(Box::new(
                prometheus::process_collector::ProcessCollector::for_self(),
            ))
            .expect("native process collector registers once");
        let handler_duration = HistogramVec::new(
            HistogramOpts::new(
                "aiperf_operator_handler_duration_seconds",
                "Wall-clock duration of an AIPerf kopf handler invocation, by handler name.",
            )
            .buckets(vec![
                0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0,
            ]),
            &["handler"],
        )
        .expect("handler_duration metric definition is valid");
        let handler_total = IntCounterVec::new(
            Opts::new(
                "aiperf_operator_handler_total",
                "Total number of AIPerf kopf handler invocations, by handler name and outcome.",
            ),
            &["handler", "outcome"],
        )
        .expect("handler_total metric definition is valid");
        let completion_claim_races = IntCounter::with_opts(Opts::new(
            "aiperf_operator_completion_claim_races_total",
            "Number of times try_claim_completion lost the race to a peer tick or replica.",
        ))
        .expect("completion_claim_races metric definition is valid");
        registry
            .register(Box::new(handler_duration.clone()))
            .expect("handler_duration registers once");
        registry
            .register(Box::new(handler_total.clone()))
            .expect("handler_total registers once");
        registry
            .register(Box::new(completion_claim_races.clone()))
            .expect("completion_claim_races registers once");
        Self {
            registry,
            handler_duration,
            handler_total,
            completion_claim_races,
        }
    }

    /// Record one handler invocation's outcome and duration.
    ///
    /// The Python `track_handler` decorator's `finally` clause: both metrics
    /// are always observed, whatever the outcome.
    pub fn record_handler(&self, handler: &str, outcome: HandlerOutcome, duration_seconds: f64) {
        self.handler_duration
            .with_label_values(&[handler])
            .observe(duration_seconds);
        self.handler_total
            .with_label_values(&[handler, outcome.as_str()])
            .inc();
    }

    /// Increment the completion-claim race counter.
    ///
    /// Called each time `try_claim_completion` decisively loses the race for
    /// a CR: the annotation is confirmed present on a live re-read, either
    /// because the body snapshot already showed it or because the atomic
    /// test-and-add patch conflicted with 409. A 422 rejection is retried
    /// rather than counted, so it does not increment this.
    pub fn inc_completion_claim_races(&self) {
        self.completion_claim_races.inc();
    }

    /// Render the current exposition in Prometheus text format.
    #[must_use]
    #[expect(
        clippy::expect_used,
        reason = "invariant: `Registry::gather` drops empty families and every registered \
                  collector is named, so the text encoder's checks pass, and writing into a \
                  Vec<u8> cannot fail"
    )]
    pub fn render(&self) -> Vec<u8> {
        let mut output = Vec::new();
        TextEncoder::new()
            .encode(&self.registry.gather(), &mut output)
            .expect("exposition encoding is infallible for registered metrics");
        output
    }
}

/// The process-wide metric set.
///
/// Python's module-level counters register in the default registry at
/// import; here the one registry lives behind a `LazyLock` so tests and the
/// server share the same series.
pub fn operator_metrics() -> &'static OperatorMetrics {
    crate::operator::engine::handler::install_handler_tracker(track_engine_handler);
    static METRICS: LazyLock<OperatorMetrics> = LazyLock::new(OperatorMetrics::new);
    &METRICS
}

fn track_engine_handler(
    clock: Rc<dyn Clock>,
    id: String,
    future: crate::operator::engine::handler::HandlerFuture,
) -> crate::operator::engine::handler::HandlerFuture {
    Box::pin(async move {
        // Kopf's progress id has a /field.path suffix; @track_handler uses
        // the bare decorator name, including for field-scoped registrations.
        let name = id.split('/').next().unwrap_or(&id);
        track_handler(
            &clock,
            name,
            |error| match error {
                crate::operator::engine::error::HandlerError::Temporary { .. } => {
                    HandlerOutcome::Retry
                }
                crate::operator::engine::error::HandlerError::Permanent { .. } => {
                    HandlerOutcome::Fatal
                }
                crate::operator::engine::error::HandlerError::Unexpected { .. } => {
                    HandlerOutcome::Error
                }
            },
            future,
        )
        .await
    })
}

/// Record duration and outcome for an operator handler invocation.
///
/// The port of the `@track_handler(name)` decorator. `classify` maps the
/// handler's error type to an outcome (the engine's retry/permanent
/// distinction); a handler cancelled mid-flight is classified by the caller
/// as [`HandlerOutcome::Error`], matching Python's `BaseException` arm. The
/// duration is measured on the injected [`Clock`].
pub async fn track_handler<T, E, F, C>(
    clock: &Rc<dyn Clock>,
    name: &str,
    classify: C,
    future: F,
) -> Result<T, E>
where
    F: Future<Output = Result<T, E>>,
    C: Fn(&E) -> HandlerOutcome,
{
    /// Records the invocation if the future is dropped mid-flight — Python's
    /// `except BaseException` + `finally`: a cancelled handler is an
    /// `"error"` observation, or a stuck-handler/shutdown problem is hidden.
    struct RecordOnDrop<'a> {
        clock: &'a Rc<dyn Clock>,
        name: &'a str,
        start_ns: i64,
        done: std::cell::Cell<bool>,
    }
    impl Drop for RecordOnDrop<'_> {
        fn drop(&mut self) {
            if !self.done.get() {
                let elapsed = self.clock.now_ns().saturating_sub(self.start_ns);
                #[allow(clippy::cast_precision_loss)]
                operator_metrics().record_handler(
                    self.name,
                    HandlerOutcome::Error,
                    elapsed as f64 / 1e9,
                );
            }
        }
    }
    let start_ns = clock.now_ns();
    let guard = RecordOnDrop {
        clock,
        name,
        start_ns,
        done: std::cell::Cell::new(false),
    };
    let result = future.await;
    let elapsed = clock.now_ns().saturating_sub(start_ns);
    let outcome = match &result {
        Ok(_) => HandlerOutcome::Success,
        Err(error) => classify(error),
    };
    guard.done.set(true);
    #[allow(clippy::cast_precision_loss)]
    operator_metrics().record_handler(name, outcome, elapsed as f64 / 1e9);
    result
}

/// The in-flight connection bound: one semaphore permit per accepted
/// connection, so a stalled-peer flood queues in the kernel backlog instead
/// of retaining unbounded tasks and descriptors. The metrics port is reachable
/// from any in-cluster source, so it needs the same discipline the admission
/// webhook applies.
const MAX_CONCURRENT_CONNECTIONS: usize = 128;

/// The per-connection lifetime bound, covering the request head, the handler,
/// and the response write: a peer that connects and stalls cannot retain a
/// task and descriptor past it.
const CONNECTION_DEADLINE_NS: i64 = 30_000_000_000;

/// Start the Prometheus `/metrics` HTTP server on the configured port.
///
/// Port 0 disables the server (used in tests and when the chart sets metrics
/// off), logging the same message as the Python operator. The server binds
/// `0.0.0.0`, matching `prometheus_client.start_http_server(port)`'s
/// wildcard bind — Prometheus scrapes the pod IP.
///
/// Must be called from within the operator's tokio runtime; binding completes
/// before the accept loop is spawned, so a bind failure fails startup.
/// Metrics recording is installed even when the HTTP listener is disabled.
///
/// # Errors
///
/// Returns the socket error if binding or configuring the listener fails.
pub fn start_metrics_server(
    port: u16,
    clock: EngineClock,
) -> std::io::Result<Option<tokio::task::JoinHandle<()>>> {
    let metrics = operator_metrics();
    if port == 0 {
        tracing::info!("Operator Prometheus metrics disabled (port <= 0)");
        return Ok(None);
    }
    let listener = std::net::TcpListener::bind(("0.0.0.0", port))?;
    listener.set_nonblocking(true)?;
    let listener = tokio::net::TcpListener::from_std(listener)?;
    // `spawn_local`, not `spawn`: the accept loop's backoff rides the injected
    // clock, which is `Rc`-based and so cannot be a `Send` future. The
    // operator role drives every surface on one `LocalSet`, which is where
    // this is called from.
    let task = tokio::task::spawn_local(serve_metrics(listener, metrics, clock));
    tracing::info!("Operator Prometheus metrics listening on :{port}/metrics");
    Ok(Some(task))
}

async fn serve_metrics(
    listener: tokio::net::TcpListener,
    metrics: &'static OperatorMetrics,
    clock: EngineClock,
) {
    let mut retry = crate::operator::http::probe::AcceptRetry::default();
    let connections = std::sync::Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_CONNECTIONS));
    loop {
        // Gate accepts on connection capacity; while saturated, new peers
        // queue in the kernel backlog. Nothing closes this semaphore; if
        // something ever did, stop serving rather than spin.
        let Ok(permit) = connections.clone().acquire_owned().await else {
            tracing::error!("metrics connection semaphore closed; stopping the metrics listener");
            return;
        };
        let (stream, _) = match listener.accept().await {
            Ok(accepted) => {
                retry.succeeded();
                accepted
            }
            Err(error) => {
                let delay = retry.failed();
                if retry.is_exhausted() {
                    tracing::error!(
                        component = "operator_http",
                        service = "metrics",
                        error = %error,
                        consecutive_errors = retry.consecutive_errors(),
                        "listener cannot accept; retrying after backoff"
                    );
                } else {
                    tracing::warn!(
                        component = "operator_http",
                        service = "metrics",
                        error = %error,
                        consecutive_errors = retry.consecutive_errors(),
                        "transient accept error; retrying"
                    );
                }
                clock.sleep(delay).await;
                continue;
            }
        };
        let clock = clock.clone();
        // `spawn_local`, not `spawn`: the per-connection deadline rides the
        // injected clock, which is `Rc`-based and so cannot be a `Send`
        // future. The accept loop already runs on the operator's `LocalSet`.
        tokio::task::spawn_local(async move {
            // Held until the connection task ends, releasing its capacity.
            let _permit = permit;
            let timer = clock.inner();
            // One deadline covers the request head, the handler, and the
            // response write: a stalled peer cannot retain the task and
            // descriptor past it. On expiry the connection future is dropped
            // and the stream closes.
            let expired = aiperf_core::clock::timeout(
                &timer,
                CONNECTION_DEADLINE_NS,
                serve_connection(stream, metrics),
            )
            .await
            .is_err();
            if expired {
                tracing::debug!("metrics connection reached its lifetime bound; closed");
            }
        });
    }
}

/// Serve one accepted metrics connection: HTTP/1 with the current exposition.
async fn serve_connection(stream: tokio::net::TcpStream, metrics: &'static OperatorMetrics) {
    let service = hyper::service::service_fn(
        move |request: hyper::Request<hyper::body::Incoming>| async move {
            let body = metrics.render();
            let wants_gzip = request
                .headers()
                .get(hyper::header::ACCEPT_ENCODING)
                .and_then(|value| value.to_str().ok())
                .is_some_and(|value| value.split(',').any(|token| token.trim() == "gzip"));
            let mut gzipped = false;
            let body = if wants_gzip {
                use std::io::Write as _;
                let mut encoder =
                    flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(6));
                match encoder.write_all(&body).and_then(|()| encoder.finish()) {
                    Ok(compressed) => {
                        gzipped = true;
                        compressed
                    }
                    Err(_) => body,
                }
            } else {
                body
            };
            let mut response = crate::operator::http::probe::full_response(
                hyper::StatusCode::OK,
                Some(hyper::header::HeaderValue::from_static(
                    "text/plain; version=1.0.0; charset=utf-8",
                )),
                body,
            );
            if gzipped {
                response.headers_mut().insert(
                    hyper::header::CONTENT_ENCODING,
                    hyper::header::HeaderValue::from_static("gzip"),
                );
            }
            Ok::<_, std::convert::Infallible>(response)
        },
    );
    let _ = hyper::server::conn::http1::Builder::new()
        .serve_connection(hyper_util::rt::TokioIo::new(stream), service)
        .await;
}

#[cfg(test)]
pub(crate) use aiperf_test_support::isolation;

#[cfg(test)]
mod tests {
    use super::*;

    struct NoPatchApi;

    macro_rules! reject_patch {
        ($name:ident, $patch:ty) => {
            fn $name<'a>(
                &'a self,
                _: Option<&'a str>,
                _: &'a str,
                _: &'a $patch,
            ) -> std::pin::Pin<
                Box<
                    dyn Future<
                            Output = Result<
                                serde_json::Value,
                                $crate::operator::engine::error::EngineError,
                            >,
                        > + 'a,
                >,
            > {
                Box::pin(async { panic!("event handler must not patch") })
            }
        };
    }

    impl crate::operator::engine::reconcile::ResourceApi for NoPatchApi {
        reject_patch!(patch_merge, serde_json::Value);
        reject_patch!(patch_merge_status, serde_json::Value);
        reject_patch!(patch_json, [serde_json::Value]);
        reject_patch!(patch_json_status, [serde_json::Value]);
    }

    #[tokio::test(flavor = "current_thread")]
    async fn engine_dispatch_records_handler_outcomes() {
        if super::isolation::ran_in_child(
            concat!(module_path!(), "::engine_dispatch_records_handler_outcomes"),
            &[],
        ) {
            return;
        }
        use crate::operator::engine::{
            clock::EngineClock,
            error::HandlerError,
            events::EventSink,
            handler::handler_fn,
            reconcile::{ReconcileSettings, ResourceApi, ResourceMemory, process_resource_event},
            registry::{Filters, HandlerRegistry, ResourceSelector},
            runtime::Shutdown,
            timers::TimerHost,
            watch::{RawEvent, WatchEventType},
        };
        tokio::task::LocalSet::new().run_until(async {
            assert!(start_metrics_server(0, EngineClock::simulated(Rc::new(aiperf_core::clock::SimClock::new()), 0).expect("clock")).expect("disabled").is_none());
            let clock = EngineClock::simulated(Rc::new(aiperf_core::clock::SimClock::new()), 0).expect("clock");
            let resource = ResourceSelector { group: "test".to_owned(), version: "v1".to_owned(), plural: "probes".to_owned(), kind: "Probe".to_owned() };
            let mut registry = HandlerRegistry::new();
            for outcome in ["success", "retry", "fatal", "error"] {
                registry.on_event(resource.clone(), &format!("dispatch_{outcome}/status.phase"), Filters::default(), handler_fn(move |_| Box::pin(async move {
                    match outcome {
                        "success" => Ok(None),
                        "retry" => Err(HandlerError::temporary_now("retry")),
                        "fatal" => Err(HandlerError::permanent("fatal")),
                        _ => Err(HandlerError::unexpected("error")),
                    }
                })));
            }
            let api: Rc<dyn ResourceApi> = Rc::new(NoPatchApi);
            process_resource_event(
                &registry, &ReconcileSettings::default(), &resource, true, &api,
                &EventSink::detached(), &clock, &mut ResourceMemory::new(serde_json::Value::Null, false, clock.now_ns()),
                RawEvent { event_type: Some(WatchEventType::Deleted), body: serde_json::json!({"metadata": {"name": "probe", "namespace": "n"}}) },
                &TimerHost { status_subresource: true }, &Shutdown::default(),
            ).await.expect("dispatch");
            let text = String::from_utf8(operator_metrics().render()).expect("utf8");
            for outcome in ["success", "retry", "fatal", "error"] {
                assert!(text.contains(&format!("aiperf_operator_handler_total{{handler=\"dispatch_{outcome}\",outcome=\"{outcome}\"}} 1")), "missing {outcome} sample: {text}");
                assert!(text.contains(&format!("aiperf_operator_handler_duration_seconds_count{{handler=\"dispatch_{outcome}\"}} 1")));
            }
        }).await;
    }

    #[tokio::test(flavor = "current_thread")]
    async fn cancelled_engine_dispatch_records_error() {
        if super::isolation::ran_in_child(
            concat!(module_path!(), "::cancelled_engine_dispatch_records_error"),
            &[],
        ) {
            return;
        }
        use crate::operator::engine::{
            clock::EngineClock,
            events::EventSink,
            handler::handler_fn,
            reconcile::{ReconcileSettings, ResourceApi, ResourceMemory, process_resource_event},
            registry::{Filters, HandlerRegistry, ResourceSelector},
            runtime::Shutdown,
            timers::TimerHost,
            watch::{RawEvent, WatchEventType},
        };
        tokio::task::LocalSet::new().run_until(async {
            assert!(start_metrics_server(0, EngineClock::simulated(Rc::new(aiperf_core::clock::SimClock::new()), 0).expect("clock")).expect("disabled").is_none());
            let entered = Rc::new(tokio::sync::Notify::new());
            let started = entered.clone();
            let mut registry = HandlerRegistry::new();
            let resource = ResourceSelector::aiperf_jobs();
            registry.on_event(resource.clone(), "dispatch_cancelled", Filters::default(), handler_fn(move |_| {
                let entered = entered.clone();
                Box::pin(async move {
                    entered.notify_one();
                    std::future::pending().await
                })
            }));
            let task = tokio::task::spawn_local(async move {
                let api: Rc<dyn ResourceApi> = Rc::new(NoPatchApi);
                let clock = EngineClock::simulated(Rc::new(aiperf_core::clock::SimClock::new()), 0).expect("clock");
                process_resource_event(
                    &registry, &ReconcileSettings::default(), &resource, true, &api,
                    &EventSink::detached(), &clock, &mut ResourceMemory::new(serde_json::Value::Null, false, clock.now_ns()),
                    RawEvent { event_type: Some(WatchEventType::Deleted), body: serde_json::json!({"metadata": {"name": "probe", "namespace": "n"}}) },
                    &TimerHost { status_subresource: true }, &Shutdown::default(),
                ).await
            });
            started.notified().await;
            task.abort();
            assert!(matches!(task.await, Err(error) if error.is_cancelled()));
            for _ in 0..10 {
                tokio::task::yield_now().await;
            }
            let text = String::from_utf8(operator_metrics().render()).expect("utf8");
            assert!(text.contains("aiperf_operator_handler_total{handler=\"dispatch_cancelled\",outcome=\"error\"} 1"), "{text}");
            assert!(text.contains("aiperf_operator_handler_duration_seconds_count{handler=\"dispatch_cancelled\"} 1"));
            assert!(!text.contains("handler=\"dispatch_cancelled\",outcome=\"success\""));
        }).await;
    }

    #[tokio::test]
    async fn occupied_metrics_port_fails_synchronously() {
        let listener = std::net::TcpListener::bind(("0.0.0.0", 0)).expect("reserve port");
        let port = listener.local_addr().expect("addr").port();
        let error = start_metrics_server(
            port,
            EngineClock::simulated(Rc::new(aiperf_core::clock::SimClock::new()), 0).expect("clock"),
        )
        .expect_err("occupied port must fail startup");
        assert_eq!(error.kind(), std::io::ErrorKind::AddrInUse);
    }

    #[test]
    fn the_metric_contract_is_verbatim() {
        let metrics = operator_metrics();
        metrics.record_handler("monitor_progress", HandlerOutcome::Success, 0.25);
        metrics.record_handler("monitor_progress", HandlerOutcome::Retry, 1.5);
        metrics.inc_completion_claim_races();
        let text = String::from_utf8(metrics.render()).expect("utf8");
        assert!(text.contains(
            "# HELP aiperf_operator_handler_duration_seconds Wall-clock duration of an AIPerf kopf handler invocation, by handler name."
        ));
        assert!(text.contains("# TYPE aiperf_operator_handler_duration_seconds histogram"));
        assert!(text.contains(
            "# HELP aiperf_operator_handler_total Total number of AIPerf kopf handler invocations, by handler name and outcome."
        ));
        assert!(text.contains("# TYPE aiperf_operator_handler_total counter"));
        assert!(text.contains(
            "# HELP aiperf_operator_completion_claim_races_total Number of times try_claim_completion lost the race to a peer tick or replica."
        ));
        assert!(text.contains("# TYPE aiperf_operator_completion_claim_races_total counter"));
        assert!(text.contains("aiperf_operator_handler_duration_seconds_bucket{handler=\"monitor_progress\",le=\"0.25\"}"));
        assert!(text.contains(
            "aiperf_operator_handler_total{handler=\"monitor_progress\",outcome=\"success\"}"
        ));
        assert!(text.contains(
            "aiperf_operator_handler_total{handler=\"monitor_progress\",outcome=\"retry\"}"
        ));
    }

    #[tokio::test]
    async fn track_handler_classifies_and_records() {
        let clock = Rc::new(aiperf_core::clock::SimClock::new());
        let ok: Result<(), &'static str> = track_handler(
            &(clock.clone() as Rc<dyn Clock>),
            "probe_handler",
            |_| HandlerOutcome::Error,
            async { Ok(()) },
        )
        .await;
        assert!(ok.is_ok());
        let failed: Result<(), &'static str> = track_handler(
            &(clock as Rc<dyn Clock>),
            "probe_handler",
            |_| HandlerOutcome::Fatal,
            async { Err("boom") },
        )
        .await;
        assert_eq!(failed, Err("boom"));
        let text = String::from_utf8(operator_metrics().render()).expect("utf8");
        assert!(text.contains(
            "aiperf_operator_handler_total{handler=\"probe_handler\",outcome=\"success\"}"
        ));
        assert!(text.contains(
            "aiperf_operator_handler_total{handler=\"probe_handler\",outcome=\"fatal\"}"
        ));
    }

    #[cfg(target_os = "linux")]
    fn assert_native_process_metrics(text: &str) {
        for (name, metric_type) in [
            ("process_cpu_seconds_total", "counter"),
            ("process_open_fds", "gauge"),
            ("process_max_fds", "gauge"),
            ("process_virtual_memory_bytes", "gauge"),
            ("process_resident_memory_bytes", "gauge"),
            ("process_start_time_seconds", "gauge"),
        ] {
            assert!(
                text.contains(&format!("# TYPE {name} {metric_type}\n")),
                "{text}"
            );
            let sample = text
                .lines()
                .find_map(|line| line.strip_prefix(&format!("{name} ")))
                .unwrap_or_else(|| panic!("missing process sample {name}: {text}"));
            let value: f64 = sample.parse().expect("numeric process sample");
            assert!(value.is_finite() && value >= 0.0, "{name}: {sample}");
            if name != "process_cpu_seconds_total" {
                assert!(value > 0.0, "live process {name}: {sample}");
            }
        }
        assert!(!text.contains("python_info"));
        assert!(!text.contains("python_gc_"));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn native_process_metrics_share_the_operator_registry() {
        let text = String::from_utf8(OperatorMetrics::new().render()).expect("utf8");
        assert_native_process_metrics(&text);
        assert!(text.contains("aiperf_operator_completion_claim_races_total"));
    }

    #[tokio::test]
    async fn the_metrics_server_serves_the_exposition() {
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
            .await
            .expect("bind");
        let port = listener.local_addr().expect("addr").port();
        // Keep the ephemeral listener reserved instead of dropping/rebinding:
        // another parallel socket test can claim that port in between.
        // The accept loop rides the injected clock, so its future is not
        // `Send` and the server is `spawn_local`ed — the operator role drives
        // everything on one `LocalSet`, which this mirrors.
        let local = tokio::task::LocalSet::new();
        local
            .run_until(async move {
                let task = tokio::task::spawn_local(serve_metrics(
                    listener,
                    operator_metrics(),
                    EngineClock::simulated(Rc::new(aiperf_core::clock::SimClock::new()), 0)
                        .expect("clock"),
                ));
                let client: crate::operator::http::connector::OperatorHttpClient =
                    crate::operator::http::connector::build_client(
                        &crate::operator::http::connector::ConnectorPolicy::default(),
                    );
                // Startup has already bound the listener: the first request must work.
                let response = client
                    .request(
                        hyper::Request::builder()
                            .uri(format!("http://127.0.0.1:{port}/metrics"))
                            .body(http_body_util::Full::new(bytes::Bytes::new()))
                            .expect("request"),
                    )
                    .await
                    .expect("server answers");
                assert_eq!(response.status(), 200);
                assert_eq!(
                    response
                        .headers()
                        .get(hyper::header::CONTENT_TYPE)
                        .and_then(|value| value.to_str().ok()),
                    Some("text/plain; version=1.0.0; charset=utf-8"),
                    "the raw response matches pinned prometheus_client 0.23.1"
                );
                use http_body_util::BodyExt as _;
                let body = response
                    .into_body()
                    .collect()
                    .await
                    .expect("body")
                    .to_bytes();
                let text = std::str::from_utf8(&body).expect("utf8");
                assert!(text.contains("aiperf_operator_completion_claim_races_total"));
                #[cfg(target_os = "linux")]
                assert_native_process_metrics(text);
                task.abort();
            })
            .await;
    }
}
