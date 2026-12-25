// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Parity tests for the native OTLP live-streaming metrics service.
//!
//! Each captured OTLP `ExportMetricsServiceRequest` is decoded with the
//! authoritative `opentelemetry-proto` crate (not the sink's own hand-written
//! prost subset), so a wrong field tag would fail decode. Assertions are pinned
//! to the GenAI semantic-convention contract.

use std::collections::BTreeMap;
use std::future::Future;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::pin::Pin;
use std::process::Command;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::task::{Context, Poll};

use opentelemetry_proto::tonic::collector::metrics::v1::{
    ExportMetricsServiceRequest, ExportMetricsServiceResponse,
};
use opentelemetry_proto::tonic::common::v1::any_value;
use opentelemetry_proto::tonic::metrics::v1::metric;
use prost::Message as _;

use aiperf_core::clock::Clock as _;
use aiperf_core::model::metrics::MetricValue;
use aiperf_core::model::report::metric_tag::MetricTagId;

/// Spawn a one-shot HTTP/1.1 sink on a loopback port; returns (endpoint URL,
/// receiver that yields the captured request body bytes).
fn spawn_capture_server() -> (String, mpsc::Receiver<Vec<u8>>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().unwrap().port();
    let endpoint = format!("http://127.0.0.1:{port}/v1/metrics");
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        // Read until headers complete, then read the declared body length.
        let header_end = loop {
            if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
                break pos + 4;
            }
            let n = stream.read(&mut chunk).expect("read headers");
            if n == 0 {
                break buf.len();
            }
            buf.extend_from_slice(&chunk[..n]);
        };
        let content_length = parse_content_length(&buf[..header_end]);
        while buf.len() < header_end + content_length {
            let n = stream.read(&mut chunk).expect("read body");
            if n == 0 {
                break;
            }
            buf.extend_from_slice(&chunk[..n]);
        }
        let body = buf[header_end..header_end + content_length].to_vec();
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
            .expect("write response");
        let _ = stream.flush();
        let _ = tx.send(body);
    });
    (endpoint, rx)
}

struct PendingClock;

impl aiperf_core::clock::Clock for PendingClock {
    fn now_ns(&self) -> i64 {
        1
    }

    fn sleep(self: Rc<Self>, _duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        Box::pin(std::future::pending())
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        aiperf_core::clock::drive_local(body)
    }
}

fn spawn_response_server(response_body: Vec<u8>) -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("listener address").port();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept");
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
                break pos + 4;
            }
            let n = stream.read(&mut chunk).expect("read headers");
            if n == 0 {
                return;
            }
            buf.extend_from_slice(&chunk[..n]);
        };
        let content_length = parse_content_length(&buf[..header_end]);
        while buf.len() < header_end + content_length {
            let n = stream.read(&mut chunk).expect("read body");
            if n == 0 {
                return;
            }
            buf.extend_from_slice(&chunk[..n]);
        }
        let response = format!(
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n",
            response_body.len()
        );
        stream
            .write_all(response.as_bytes())
            .expect("write headers");
        stream.write_all(&response_body).expect("write body");
        stream.flush().expect("flush response");
    });
    format!("http://127.0.0.1:{port}/v1/metrics")
}

/// A collector that answers the first `failures` requests with a retryable
/// `503` and every later request with `200`, so a test can prove that delivery
/// resumes once the collector recovers. Returns the endpoint, a signal that
/// fires once per response the collector has written, and a receiver of the
/// body of every accepted request.
///
/// The signal fires only after the response is on the socket. Signalling when
/// the request is read would let a test observe a request the service has not
/// been answered for yet. It is a channel rather than a counter a test polls,
/// so a descheduled collector delays the signal instead of failing the wait.
fn spawn_recovering_server(
    failures: usize,
) -> (
    String,
    tokio::sync::mpsc::UnboundedReceiver<()>,
    mpsc::Receiver<Vec<u8>>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("listener address").port();
    let (served_tx, served) = tokio::sync::mpsc::unbounded_channel();
    let mut served_count = 0_usize;
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { return };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let header_end = loop {
                if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
                    break pos + 4;
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break buf.len(),
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            };
            let content_length = parse_content_length(&buf[..header_end]);
            while buf.len() < header_end + content_length {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            }
            let response: &[u8] = if served_count < failures {
                b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            } else {
                let body_end = (header_end + content_length).min(buf.len());
                let _ = tx.send(buf[header_end..body_end].to_vec());
                b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            };
            let _ = stream.write_all(response);
            let _ = stream.flush();
            served_count += 1;
            let _ = served_tx.send(());
        }
    });
    (format!("http://127.0.0.1:{port}/v1/metrics"), served, rx)
}

/// A collector that holds its final acknowledgement until the test releases it.
///
/// `served` fires once per written response, `bodies` carries the body of every
/// accepted request, `written` fires once the final response is on the socket,
/// and dropping `release` releases the held acknowledgement.
struct AckHeldServer {
    endpoint: String,
    served: tokio::sync::mpsc::UnboundedReceiver<()>,
    bodies: mpsc::Receiver<Vec<u8>>,
    written: mpsc::Receiver<()>,
    release: mpsc::Sender<()>,
}

/// A collector that answers the first `failures` requests with a retryable
/// `503` and the next with `200`, then holds the acknowledgement of that final
/// response until the test releases it.
///
/// The response is written and flushed before the hold, so the service can
/// consume it and finish while the acknowledgement is still unpublished. That
/// is the exact window in which a correct final flush must not be mistaken for
/// premature termination.
fn spawn_ack_held_server(failures: usize) -> AckHeldServer {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("listener address").port();
    let (served_tx, served) = tokio::sync::mpsc::unbounded_channel();
    let (tx, rx) = mpsc::channel();
    let (written_tx, written) = mpsc::channel();
    let (release, held) = mpsc::channel();
    let mut served_count = 0_usize;
    std::thread::spawn(move || {
        for stream in listener.incoming() {
            let Ok(mut stream) = stream else { return };
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let header_end = loop {
                if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
                    break pos + 4;
                }
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break buf.len(),
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            };
            let content_length = parse_content_length(&buf[..header_end]);
            while buf.len() < header_end + content_length {
                match stream.read(&mut chunk) {
                    Ok(0) | Err(_) => break,
                    Ok(n) => buf.extend_from_slice(&chunk[..n]),
                }
            }
            let is_final = served_count == failures;
            let response: &[u8] = if served_count < failures {
                b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            } else {
                let body_end = (header_end + content_length).min(buf.len());
                let _ = tx.send(buf[header_end..body_end].to_vec());
                b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            };
            let _ = stream.write_all(response);
            let _ = stream.flush();
            served_count += 1;
            if is_final {
                // The response is on the socket, so the service can consume it
                // and finish right now. Hold the acknowledgement to prove that
                // completion is accepted without it.
                let _ = written_tx.send(());
                let _ = held.recv();
            }
            let _ = served_tx.send(());
        }
    });
    AckHeldServer {
        endpoint: format!("http://127.0.0.1:{port}/v1/metrics"),
        served,
        bodies: rx,
        written,
        release,
    }
}

/// A collector that reads one request, publishes that it has done so, and then
/// holds its response until the test releases it.
///
/// The request is counted while the response is still unwritten, so the service
/// cannot possibly have processed it. The test synchronizes on the service's own
/// clock registration rather than on this counter, so a descheduled collector
/// only delays the test; the counter is a post-hoc assertion that the collector
/// really did receive the request. Dropping the returned sender releases the
/// response.
fn spawn_gated_503_server() -> (String, Arc<AtomicUsize>, mpsc::Sender<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("listener address").port();
    let seen = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&seen);
    let (release, held) = mpsc::channel();
    std::thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
                break pos + 4;
            }
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => return,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        };
        let content_length = parse_content_length(&buf[..header_end]);
        while buf.len() < header_end + content_length {
            match stream.read(&mut chunk) {
                Ok(0) | Err(_) => return,
                Ok(n) => buf.extend_from_slice(&chunk[..n]),
            }
        }
        // Counted before the response is written: the service cannot have
        // processed a response that does not exist yet.
        counter.fetch_add(1, Ordering::SeqCst);
        let _ = held.recv();
        let _ = stream.write_all(
            b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        );
        let _ = stream.flush();
    });
    (format!("http://127.0.0.1:{port}/v1/metrics"), seen, release)
}

/// The flush interval the retry-recovery tests configure: long enough that the
/// retry cadence is the only thing under test.
const RECOVERY_FLUSH_INTERVAL_NS: i64 = 60_000_000_000;

/// The request timeout the retry-recovery tests configure: long enough that a
/// loopback response never races it.
const RECOVERY_REQUEST_TIMEOUT_NS: i64 = 10_000_000_000;

/// A `SimClock` that publishes every deadline a sleep registers.
///
/// The publication is a non-blocking send from the task that registers the
/// sleep, made the moment the sleep future is first polled — the same moment
/// `SimClock` parks the deadline. A test therefore waits for a specific
/// registration on a channel instead of polling `next_event_time()` for a fixed
/// number of yields.
///
/// This is what makes the handshake deterministic. A yield budget is not a
/// scheduling guarantee: the collector answers on its own thread, which the
/// runtime cannot poll, so a correct but descheduled collector can exhaust any
/// fixed budget and fail a correct service. Here a descheduled peer merely
/// delays the publication; the wait itself has no budget and cannot give up.
struct RecordingClock {
    inner: Rc<aiperf_core::clock::SimClock>,
    registered: tokio::sync::mpsc::UnboundedSender<i64>,
}

impl RecordingClock {
    /// Build the clock and the receiver of the deadlines it publishes.
    fn new() -> (Rc<Self>, tokio::sync::mpsc::UnboundedReceiver<i64>) {
        let (registered, registrations) = tokio::sync::mpsc::unbounded_channel();
        (
            Rc::new(Self {
                inner: Rc::new(aiperf_core::clock::SimClock::new()),
                registered,
            }),
            registrations,
        )
    }

    /// Advance virtual time, waking every sleeper whose deadline has passed.
    fn advance_to(&self, ns: i64) {
        self.inner.advance_to(ns);
    }

    /// The earliest parked deadline, or `None` when the clock is idle.
    fn next_event_time(&self) -> Option<i64> {
        self.inner.next_event_time()
    }
}

impl aiperf_core::clock::Clock for RecordingClock {
    fn now_ns(&self) -> i64 {
        self.inner.now_ns()
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        let inner = self.inner.clone().sleep(duration_ns);
        if duration_ns <= 0 {
            // A non-positive sleep resolves after one self-wake and parks
            // nothing, so there is no registration to publish.
            return inner;
        }
        Box::pin(PublishDeadline {
            inner,
            deadline_ns: self.inner.now_ns() + duration_ns,
            registered: self.registered.clone(),
            published: false,
        })
    }

    fn is_virtual(&self) -> bool {
        true
    }

    /// The tests drive virtual time themselves with `advance_to`, so the pump is
    /// never used; delegating keeps the inner `SimClock`'s discipline anyway.
    fn drive(
        self: Rc<Self>,
        body: Pin<Box<dyn Future<Output = ()> + '_>>,
    ) -> aiperf_core::clock::RunOutcome {
        self.inner.clone().drive(body)
    }
}

/// A sleep future that publishes its deadline once `SimClock` has parked it.
///
/// `SimClock::sleep` fixes the deadline at construction and registers it on the
/// first poll, so publishing after that first poll names exactly the deadline
/// that was parked — and a test that observes the publication also observes it
/// in `next_event_time()`.
struct PublishDeadline {
    inner: Pin<Box<dyn Future<Output = ()>>>,
    deadline_ns: i64,
    registered: tokio::sync::mpsc::UnboundedSender<i64>,
    published: bool,
}

impl Future for PublishDeadline {
    type Output = ();

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<()> {
        let this = self.get_mut();
        let poll = this.inner.as_mut().poll(cx);
        // Publish only after the inner future has parked the deadline and gone
        // pending, so a test that observes the publication also observes the
        // registration in `next_event_time()`.
        if !this.published && poll.is_pending() {
            this.published = true;
            let _ = this.registered.send(this.deadline_ns);
        }
        poll
    }
}

/// How long a supervised wait may make no progress before the test fails.
///
/// This is real wall-clock time, deliberately not the virtual clock: the
/// virtual clock is what the test drives, and a watchdog that advanced it would
/// authorize the very progress the wait exists to observe. It is a defensive
/// bound, not a correctness wait — the waits themselves are driven by the
/// registration handshake and complete as soon as the service makes progress.
/// A generous bound reduces, but does not eliminate, the chance that a
/// pathologically descheduled peer trips it: it is not a guarantee of freedom
/// from scheduling flakes, only a cap on how long a genuinely stuck wait can
/// hold the suite. The negative tests configure their own short watchdog so a
/// missing-signal proof finishes quickly; that short value is a test duration,
/// not an observed progress latency.
const WAIT_WATCHDOG: std::time::Duration = std::time::Duration::from_secs(30);

/// A virtual deadline the negative tests park on the clock before a wait that
/// is expected to fail.
///
/// The supervisor's watchdog must never advance virtual time. A parked deadline
/// is what makes that observable: an advance would consume it, so asserting it
/// is still parked afterwards is an assertion about the supervisor rather than
/// about a clock nothing ever touched. One second is arbitrary; only the fact
/// that it is strictly in the future matters.
const PARKED_DEADLINE_NS: i64 = 1_000_000_000;

/// Why a supervised wait gave up.
///
/// Every variant is a test failure. None of them is a licence to advance
/// virtual time: the watchdog exists to turn a missing registration or a
/// prematurely finished service into a bounded failure with diagnostics.
#[derive(Debug)]
enum WaitFailure {
    /// The service task finished (normally or by panicking) before making the
    /// progress the wait was watching for.
    ServiceFinished { waited_for: String, detail: String },
    /// The service neither made progress nor finished within the watchdog.
    WatchdogExpired { diagnostic: String },
}

impl std::fmt::Display for WaitFailure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ServiceFinished { waited_for, detail } => {
                write!(f, "the service stopped before {waited_for}: {detail}")
            }
            Self::WatchdogExpired { diagnostic } => f.write_str(diagnostic),
        }
    }
}

/// Describe how a service task ended, for a [`WaitFailure::ServiceFinished`].
fn describe_join<T>(joined: Result<T, tokio::task::JoinError>) -> String {
    match joined {
        Ok(_) => "the service task completed".to_string(),
        Err(error) if error.is_panic() => format!("the service task panicked: {error}"),
        Err(error) => format!("the service task ended abnormally: {error}"),
    }
}

/// Whether the supervised wait expects the service to complete on its own.
///
/// A wait that watches a signal the service publishes *before* it ends (a clock
/// registration) must treat any join as premature termination. A wait that
/// watches a signal a peer publishes *after* the service has already consumed
/// what it needed (the acknowledgement of the final flush) races a service that
/// is expected to finish: a clean completion is the expected end of that wait,
/// while a panic or abort is still premature termination.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ServiceCompletion {
    /// The service must still be running when the wait resolves.
    Unexpected,
    /// The service is expected to finish once the awaited signal is produced.
    /// A clean join ends the wait successfully; a panic or abort still fails.
    Expected,
}

/// Race `wait` against the service task and a real-time watchdog.
///
/// `wait` is polled first, so a registration that is already available still
/// succeeds when the service finishes immediately afterwards. A wait that is
/// still pending when the service ends is a failure unless the caller declared
/// the completion expected ([`ServiceCompletion::Expected`]) and the service
/// ended cleanly; in that case the joined output is returned so the caller does
/// not poll a `JoinHandle` whose output was already taken. The watchdog is the
/// last resort for a service that neither progresses nor ends; it fails with
/// `diagnostic` and never advances the virtual clock.
///
/// `clock` is the virtual clock the caller drives. The supervisor only reads it
/// (through the negative tests' assertions); it must never advance it, because
/// advancing would authorize exactly the progress the wait exists to observe.
/// Holding the clock here is what makes that a property of the supervisor
/// rather than of an untouched object beside it.
async fn supervise<T, W, D>(
    clock: &RecordingClock,
    service: &mut tokio::task::JoinHandle<T>,
    waited_for: &str,
    watchdog: std::time::Duration,
    completion: ServiceCompletion,
    diagnostic: D,
    wait: W,
) -> Result<Option<T>, WaitFailure>
where
    W: Future<Output = Result<(), WaitFailure>>,
    D: Fn() -> String,
{
    let guarded = async {
        tokio::select! {
            biased;
            outcome = wait => outcome.map(|()| None),
            joined = &mut *service => match (completion, joined) {
                // The awaited signal is published after the service has
                // consumed the response it needed, so a clean completion is
                // the expected end of this wait rather than a failure. A
                // panic or abort is still premature termination.
                (ServiceCompletion::Expected, Ok(value)) => Ok(Some(value)),
                (_, joined) => Err(WaitFailure::ServiceFinished {
                    waited_for: waited_for.to_string(),
                    detail: describe_join(joined),
                }),
            },
        }
    };
    match tokio::time::timeout(watchdog, guarded).await {
        Ok(result) => result,
        Err(_) => Err(WaitFailure::WatchdogExpired {
            diagnostic: format!(
                "{} (virtual time is still {} ns)",
                diagnostic(),
                clock.now_ns()
            ),
        }),
    }
}

/// Wait until the service registers a sleep at exactly `deadline_ns`.
///
/// The service publishes each registration synchronously from its own task, so
/// this is a handshake, not a poll. Registrations the caller is not waiting for
/// (a request timeout that races a completed delivery, for example) are skipped.
/// The wait is supervised: a service that ends before registering, or that
/// neither registers nor ends within [`WAIT_WATCHDOG`], fails the test with a
/// diagnostic instead of hanging it.
async fn await_clock_deadline<T>(
    clock: &RecordingClock,
    registrations: &mut tokio::sync::mpsc::UnboundedReceiver<i64>,
    service: &mut tokio::task::JoinHandle<T>,
    deadline_ns: i64,
) {
    if let Err(failure) =
        await_clock_deadline_supervised(clock, registrations, service, deadline_ns, WAIT_WATCHDOG)
            .await
    {
        panic!("{failure}");
    }
}

/// The supervised form of [`await_clock_deadline`], returning the failure
/// instead of panicking so the negative cases can assert on it.
async fn await_clock_deadline_supervised<T>(
    clock: &RecordingClock,
    registrations: &mut tokio::sync::mpsc::UnboundedReceiver<i64>,
    service: &mut tokio::task::JoinHandle<T>,
    deadline_ns: i64,
    watchdog: std::time::Duration,
) -> Result<(), WaitFailure> {
    let waited_for = format!("a clock registration at {deadline_ns} ns");
    let last_seen = std::cell::Cell::new(None::<i64>);
    let wait = async {
        loop {
            match registrations.recv().await {
                Some(deadline) if deadline == deadline_ns => return Ok(()),
                Some(deadline) => last_seen.set(Some(deadline)),
                None => {
                    return Err(WaitFailure::ServiceFinished {
                        waited_for: waited_for.clone(),
                        detail: "the service dropped its clock".to_string(),
                    });
                }
            }
        }
    };
    let diagnostic = || match last_seen.get() {
        Some(deadline) => format!(
            "watchdog expired after {watchdog:?} waiting for {waited_for}; \
             the service is still running and last registered {deadline} ns"
        ),
        None => format!(
            "watchdog expired after {watchdog:?} waiting for {waited_for}; \
             the service is still running and registered no deadline"
        ),
    };
    supervise(
        clock,
        service,
        &waited_for,
        watchdog,
        ServiceCompletion::Unexpected,
        diagnostic,
        wait,
    )
    .await
    .map(|_| ())
}

/// Wait until the collector has written at least `expected` responses.
///
/// The collector signals after the response is on the socket, so a test never
/// advances virtual time before the attempt it is driving has been answered.
/// The signal is a channel rather than a shared counter read in a yield loop:
/// a descheduled collector delays the send, so the wait has no fixed budget to
/// exhaust. The service is expected to keep running; use
/// [`await_served_expecting_completion`] when the awaited acknowledgement is the
/// final flush that ends it. Like [`await_clock_deadline`], the wait is
/// supervised so a service that ends before the collector answers, or that
/// never makes the expected progress, fails the test instead of hanging it.
async fn await_served<T>(
    clock: &RecordingClock,
    served: &mut tokio::sync::mpsc::UnboundedReceiver<()>,
    service: &mut tokio::task::JoinHandle<T>,
    expected: usize,
) {
    if let Err(failure) = await_served_supervised(
        clock,
        served,
        service,
        expected,
        WAIT_WATCHDOG,
        ServiceCompletion::Unexpected,
    )
    .await
    {
        panic!("{failure}");
    }
}

/// Wait for the acknowledgements of a final flush that is expected to end the
/// service.
///
/// Unlike [`await_served`], a clean service completion ends this wait
/// successfully. The collector publishes its acknowledgement *after* writing
/// the response, so the service can consume that response and finish in the
/// window before the acknowledgement is sent; that window is a valid run, not a
/// failure. A panicking or aborted service is still premature termination, and
/// the watchdog still bounds a service that neither progresses nor ends.
///
/// Returns the service's output when the wait observed the completion, so the
/// caller must not poll the `JoinHandle` again in that case. `None` means the
/// acknowledgement arrived first and the service is still running.
async fn await_served_expecting_completion<T>(
    clock: &RecordingClock,
    served: &mut tokio::sync::mpsc::UnboundedReceiver<()>,
    service: &mut tokio::task::JoinHandle<T>,
    expected: usize,
) -> Option<T> {
    match await_served_supervised(
        clock,
        served,
        service,
        expected,
        WAIT_WATCHDOG,
        ServiceCompletion::Expected,
    )
    .await
    {
        Ok(joined) => joined,
        Err(failure) => panic!("{failure}"),
    }
}

/// The supervised form of [`await_served`], returning the failure instead of
/// panicking so the negative cases can assert on it.
async fn await_served_supervised<T>(
    clock: &RecordingClock,
    served: &mut tokio::sync::mpsc::UnboundedReceiver<()>,
    service: &mut tokio::task::JoinHandle<T>,
    expected: usize,
    watchdog: std::time::Duration,
    completion: ServiceCompletion,
) -> Result<Option<T>, WaitFailure> {
    let waited_for = format!("{expected} collector acknowledgements");
    let received = std::cell::Cell::new(0_usize);
    let wait = async {
        for _ in 0..expected {
            match served.recv().await {
                Some(()) => received.set(received.get() + 1),
                None => {
                    return Err(WaitFailure::ServiceFinished {
                        waited_for: waited_for.clone(),
                        detail: "the collector dropped its acknowledgement channel".to_string(),
                    });
                }
            }
        }
        Ok(())
    };
    let diagnostic = || {
        format!(
            "watchdog expired after {watchdog:?} waiting for {waited_for}; \
             the service is still running and {} were observed",
            received.get()
        )
    };
    supervise(
        clock,
        service,
        &waited_for,
        watchdog,
        completion,
        diagnostic,
        wait,
    )
    .await
}

/// Park a virtual deadline on `clock` and prove it is registered.
///
/// The returned task holds the sleep, so the deadline stays parked until the
/// task is aborted. Waiting for the registration is the handshake that proves
/// the deadline is genuinely in `next_event_time()`: a test that then asserts it
/// is still there is asserting that the wait under test did not advance the
/// clock, not that the clock was never used.
async fn park_virtual_deadline(
    clock: &Rc<RecordingClock>,
    registrations: &mut tokio::sync::mpsc::UnboundedReceiver<i64>,
) -> tokio::task::JoinHandle<()> {
    let sleeper = clock.clone();
    let mut holder = tokio::task::spawn_local(async move {
        sleeper.sleep(PARKED_DEADLINE_NS).await;
    });
    await_clock_deadline(clock, registrations, &mut holder, PARKED_DEADLINE_NS).await;
    holder
}

/// A missing registration must fail the test, not hang it.
///
/// The test retains `clock`, which retains the registration sender, so the
/// channel never closes and an unbounded `recv` would wait forever. The
/// supervisor's watchdog turns that into a bounded failure with a diagnostic,
/// and it must not advance virtual time to get there.
#[test]
fn supervised_wait_fails_when_the_service_never_registers() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async {
        let (clock, mut registrations) = RecordingClock::new();
        // A service that stays alive but never parks a sleep, so no
        // registration is ever published.
        let mut idle = tokio::task::spawn_local(std::future::pending::<()>());
        // A deadline that *is* parked, so "the watchdog did not advance virtual
        // time" is observable: an advance would consume it.
        let parked = park_virtual_deadline(&clock, &mut registrations).await;
        let failure = await_clock_deadline_supervised(
            &clock,
            &mut registrations,
            &mut idle,
            200_000_000,
            std::time::Duration::from_millis(200),
        )
        .await
        .expect_err("a missing registration must fail, not be waited out");
        assert!(
            matches!(failure, WaitFailure::WatchdogExpired { .. }),
            "{failure:?}"
        );
        let message = failure.to_string();
        assert!(message.contains("200000000"), "{message}");
        assert!(message.contains("registered no deadline"), "{message}");
        assert_eq!(
            clock.now_ns(),
            0,
            "the watchdog must fail without advancing virtual time"
        );
        assert_eq!(
            clock.next_event_time(),
            Some(PARKED_DEADLINE_NS),
            "the watchdog must leave the parked virtual deadline unadvanced"
        );
        parked.abort();
        idle.abort();
    });
}

/// A service that ends before registering must fail the test, not hang it.
///
/// Both a normal return and a panic are premature termination: the wait cannot
/// observe the registration it needs, and the retained `clock` keeps the
/// channel open, so only supervision can end the wait.
#[test]
fn supervised_wait_fails_when_the_service_finishes_without_registering() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async {
        let (clock, mut registrations) = RecordingClock::new();
        // A deadline that is parked, so "the supervisor did not advance virtual
        // time" is observable: an advance would consume it.
        let parked = park_virtual_deadline(&clock, &mut registrations).await;

        let mut completed = tokio::task::spawn_local(async {});
        let failure = await_clock_deadline_supervised(
            &clock,
            &mut registrations,
            &mut completed,
            200_000_000,
            std::time::Duration::from_millis(200),
        )
        .await
        .expect_err("a finished service must fail the wait, not be waited out");
        assert!(
            matches!(failure, WaitFailure::ServiceFinished { .. }),
            "{failure:?}"
        );
        assert!(failure.to_string().contains("completed"), "{failure}");

        let mut panicked = tokio::task::spawn_local(async {
            panic!("deliberate service panic");
        });
        let failure = await_clock_deadline_supervised(
            &clock,
            &mut registrations,
            &mut panicked,
            200_000_000,
            std::time::Duration::from_millis(200),
        )
        .await
        .expect_err("a panicked service must fail the wait, not be waited out");
        assert!(
            matches!(failure, WaitFailure::ServiceFinished { .. }),
            "{failure:?}"
        );
        assert!(failure.to_string().contains("panicked"), "{failure}");

        assert_eq!(
            clock.now_ns(),
            0,
            "the supervisor must fail without advancing virtual time"
        );
        assert_eq!(
            clock.next_event_time(),
            Some(PARKED_DEADLINE_NS),
            "the supervisor must leave the parked virtual deadline unadvanced"
        );
        parked.abort();
    });
}

/// A collector that never acknowledges must fail the test, not hang it.
///
/// The acknowledgement channel stays open (the test holds the sender), so an
/// unbounded `recv` would wait forever for a response the service never sends.
#[test]
fn supervised_served_wait_fails_when_the_collector_never_acknowledges() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async {
        let (clock, mut registrations) = RecordingClock::new();
        let (served_tx, mut served) = tokio::sync::mpsc::unbounded_channel::<()>();
        let mut idle = tokio::task::spawn_local(std::future::pending::<()>());
        // A deadline that is parked, so "the watchdog did not advance virtual
        // time" is observable: an advance would consume it.
        let parked = park_virtual_deadline(&clock, &mut registrations).await;
        let failure = await_served_supervised(
            &clock,
            &mut served,
            &mut idle,
            3,
            std::time::Duration::from_millis(200),
            ServiceCompletion::Unexpected,
        )
        .await
        .expect_err("a missing acknowledgement must fail, not be waited out");
        assert!(
            matches!(failure, WaitFailure::WatchdogExpired { .. }),
            "{failure:?}"
        );
        let message = failure.to_string();
        assert!(
            message.contains("3 collector acknowledgements"),
            "{message}"
        );
        assert!(message.contains("0 were observed"), "{message}");
        assert_eq!(
            clock.now_ns(),
            0,
            "the watchdog must fail without advancing virtual time"
        );
        assert_eq!(
            clock.next_event_time(),
            Some(PARKED_DEADLINE_NS),
            "the watchdog must leave the parked virtual deadline unadvanced"
        );
        parked.abort();
        drop(served_tx);
        idle.abort();
    });
}

/// A service that ends before acknowledging must fail a wait that does not
/// expect it to end.
///
/// The final-flush wait accepts a clean completion, but every other
/// acknowledgement wait still treats it as premature termination: the service
/// cannot have delivered the requests the wait is watching for.
#[test]
fn supervised_served_wait_fails_when_the_service_finishes_without_acknowledging() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async {
        let (clock, mut registrations) = RecordingClock::new();
        let (served_tx, mut served) = tokio::sync::mpsc::unbounded_channel::<()>();
        // A deadline that is parked, so "the supervisor did not advance virtual
        // time" is observable: an advance would consume it.
        let parked = park_virtual_deadline(&clock, &mut registrations).await;
        let mut completed = tokio::task::spawn_local(async {});
        let failure = await_served_supervised(
            &clock,
            &mut served,
            &mut completed,
            3,
            std::time::Duration::from_millis(200),
            ServiceCompletion::Unexpected,
        )
        .await
        .expect_err("a finished service must fail the wait, not be waited out");
        assert!(
            matches!(failure, WaitFailure::ServiceFinished { .. }),
            "{failure:?}"
        );
        assert!(failure.to_string().contains("completed"), "{failure}");
        assert_eq!(
            clock.now_ns(),
            0,
            "the supervisor must fail without advancing virtual time"
        );
        assert_eq!(
            clock.next_event_time(),
            Some(PARKED_DEADLINE_NS),
            "the supervisor must leave the parked virtual deadline unadvanced"
        );
        parked.abort();
        drop(served_tx);
    });
}

/// Declaring the completion expected must not swallow a panic.
///
/// The final-flush wait accepts a clean join because the service is expected to
/// finish after consuming the response. A panic is still premature termination,
/// so the distinction must reject it rather than accept every join.
#[test]
fn supervised_served_wait_still_fails_when_the_service_panics() {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async {
        let (clock, mut registrations) = RecordingClock::new();
        let (served_tx, mut served) = tokio::sync::mpsc::unbounded_channel::<()>();
        // A deadline that is parked, so "the supervisor did not advance virtual
        // time" is observable: an advance would consume it.
        let parked = park_virtual_deadline(&clock, &mut registrations).await;
        let mut panicked = tokio::task::spawn_local(async {
            panic!("deliberate service panic");
        });
        let failure = await_served_supervised(
            &clock,
            &mut served,
            &mut panicked,
            3,
            std::time::Duration::from_millis(200),
            ServiceCompletion::Expected,
        )
        .await
        .expect_err("a panicked service must fail the wait, not be waited out");
        assert!(
            matches!(failure, WaitFailure::ServiceFinished { .. }),
            "{failure:?}"
        );
        assert!(failure.to_string().contains("panicked"), "{failure}");
        assert_eq!(
            clock.now_ns(),
            0,
            "the supervisor must fail without advancing virtual time"
        );
        assert_eq!(
            clock.next_event_time(),
            Some(PARKED_DEADLINE_NS),
            "the supervisor must leave the parked virtual deadline unadvanced"
        );
        parked.abort();
        drop(served_tx);
    });
}

/// An async collector that acknowledges its stall after reading the request.
/// Run the future on the test's LocalSet so teardown drops the held connection.
fn stalled_server(
    response: &'static [u8],
) -> (
    String,
    impl Future<Output = ()>,
    tokio::sync::oneshot::Receiver<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("listener address").port();
    listener
        .set_nonblocking(true)
        .expect("nonblocking listener");
    let (started, stalled) = tokio::sync::oneshot::channel();
    let server = async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};

        let listener = tokio::net::TcpListener::from_std(listener).expect("async listener");
        let (mut stream, _) = listener.accept().await.expect("accept");
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
                break pos + 4;
            }
            let n = stream.read(&mut chunk).await.expect("read headers");
            assert_ne!(n, 0, "client closed before request headers");
            buf.extend_from_slice(&chunk[..n]);
        };
        let content_length = parse_content_length(&buf[..header_end]);
        while buf.len() < header_end + content_length {
            let n = stream.read(&mut chunk).await.expect("read body");
            assert_ne!(n, 0, "client closed before request body");
            buf.extend_from_slice(&chunk[..n]);
        }
        stream.write_all(response).await.expect("partial response");
        stream.flush().await.expect("flush partial response");
        started.send(()).expect("test awaits the stall");
        std::future::pending::<()>().await;
        drop(stream);
    };
    (
        format!("http://127.0.0.1:{port}/v1/metrics"),
        server,
        stalled,
    )
}

/// Spawn a loopback listener that responds with a chunked body (no
/// `Content-Length` header) whose accumulated bytes cross the 64 KiB cap
/// partway through the second chunk.
fn spawn_chunked_response_over_cap_server() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("listener address").port();
    std::thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
                break pos + 4;
            }
            let Ok(n) = stream.read(&mut chunk) else {
                return;
            };
            if n == 0 {
                return;
            }
            buf.extend_from_slice(&chunk[..n]);
        };
        let content_length = parse_content_length(&buf[..header_end]);
        while buf.len() < header_end + content_length {
            let Ok(n) = stream.read(&mut chunk) else {
                return;
            };
            if n == 0 {
                return;
            }
            buf.extend_from_slice(&chunk[..n]);
        }
        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n");
        // Two 40,000-byte chunks (80,000 bytes total) cross the 64 KiB cap
        // partway through, with no `Content-Length` header to reject up front.
        let payload = vec![b'a'; 40_000];
        for _ in 0..2 {
            let _ = stream.write_all(format!("{:x}\r\n", payload.len()).as_bytes());
            let _ = stream.write_all(&payload);
            let _ = stream.write_all(b"\r\n");
        }
        let _ = stream.flush();
    });
    format!("http://127.0.0.1:{port}/v1/metrics")
}

/// Spawn a loopback listener that declares a `Content-Length` above the
/// 64 KiB cap and never sends a body — the client must reject from the
/// header alone rather than reading up to the cap.
fn spawn_declared_oversized_content_length_server() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("listener address").port();
    std::thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        let mut buf = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
                break pos + 4;
            }
            let Ok(n) = stream.read(&mut chunk) else {
                return;
            };
            if n == 0 {
                return;
            }
            buf.extend_from_slice(&chunk[..n]);
        };
        let content_length = parse_content_length(&buf[..header_end]);
        while buf.len() < header_end + content_length {
            let Ok(n) = stream.read(&mut chunk) else {
                return;
            };
            if n == 0 {
                return;
            }
            buf.extend_from_slice(&chunk[..n]);
        }
        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 70000\r\n\r\n");
        let _ = stream.flush();
    });
    format!("http://127.0.0.1:{port}/v1/metrics")
}

/// Bind a loopback port and immediately drop the listener so a subsequent
/// connection attempt is refused promptly and deterministically.
fn refused_endpoint() -> String {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("listener address").port();
    drop(listener);
    format!("http://127.0.0.1:{port}/v1/metrics")
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn parse_content_length(headers: &[u8]) -> usize {
    let text = String::from_utf8_lossy(headers);
    for line in text.split("\r\n") {
        if let Some((name, value)) = line.split_once(':')
            && name.eq_ignore_ascii_case("content-length")
        {
            return value.trim().parse().unwrap_or(0);
        }
    }
    0
}

#[test]
fn any_value_encodes_all_scalar_otel_variants() {
    use crate::export::otel::proto::{AnyValue, KeyValue};

    let request = crate::export::otel::proto::ExportMetricsServiceRequest {
        resource_metrics: vec![crate::export::otel::proto::ResourceMetrics {
            resource: Some(crate::export::otel::proto::Resource {
                attributes: vec![
                    KeyValue {
                        key: "enabled".to_string(),
                        value: Some(AnyValue {
                            value: Some(crate::export::otel::proto::any_value::Value::BoolValue(
                                true,
                            )),
                        }),
                    },
                    KeyValue {
                        key: "count".to_string(),
                        value: Some(AnyValue {
                            value: Some(crate::export::otel::proto::any_value::Value::IntValue(3)),
                        }),
                    },
                    KeyValue {
                        key: "ratio".to_string(),
                        value: Some(AnyValue {
                            value: Some(crate::export::otel::proto::any_value::Value::DoubleValue(
                                0.5,
                            )),
                        }),
                    },
                ],
                dropped_attributes_count: 0,
            }),
            scope_metrics: Vec::new(),
            schema_url: String::new(),
        }],
    };

    let decoded = ExportMetricsServiceRequest::decode(request.encode_to_vec().as_slice())
        .expect("decode typed AnyValue request");
    let attrs = &decoded.resource_metrics[0]
        .resource
        .as_ref()
        .expect("resource")
        .attributes;
    assert!(matches!(
        attrs[0]
            .value
            .as_ref()
            .and_then(|value| value.value.as_ref()),
        Some(any_value::Value::BoolValue(true))
    ));
    assert!(matches!(
        attrs[1]
            .value
            .as_ref()
            .and_then(|value| value.value.as_ref()),
        Some(any_value::Value::IntValue(3))
    ));
    assert!(matches!(
        attrs[2].value.as_ref().and_then(|value| value.value.as_ref()),
        Some(any_value::Value::DoubleValue(value)) if *value == 0.5
    ));
}

#[test]
fn response_encodes_collector_partial_success() {
    let response = crate::export::otel::proto::ExportMetricsServiceResponse {
        partial_success: Some(crate::export::otel::proto::ExportMetricsPartialSuccess {
            rejected_data_points: 2,
            error_message: "two points rejected".to_string(),
        }),
    };

    let decoded = ExportMetricsServiceResponse::decode(response.encode_to_vec().as_slice())
        .expect("decode OTLP response");
    let partial = decoded.partial_success.expect("partial success");
    assert_eq!(partial.rejected_data_points, 2);
    assert_eq!(partial.error_message, "two points rejected");
}

#[test]
fn live_service_emits_resource_attributes() {
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, _control, _producers) = crate::export::otel::stream::OtelStreamService::prepare(
        crate::export::otel::stream::OtelStreamConfig {
            run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
            endpoint: url::Url::parse("http://collector.test/v1/metrics").expect("endpoint"),
            max_buffered_records: 1,
            delivery: Default::default(),
        },
        anchor,
        0,
        1,
    )
    .expect("service");
    let service = service.with_resource_attributes(BTreeMap::from([(
        "aiperf.benchmark.id".to_string(),
        "bench-1".to_string(),
    )]));

    let request = service.snapshot_request(0).expect("request");
    let attributes = &request.resource_metrics[0]
        .resource
        .as_ref()
        .expect("resource")
        .attributes;
    assert!(
        attributes
            .iter()
            .any(|attribute| attribute.key == "service.name")
    );
    assert!(attributes.iter().any(|attribute| {
        attribute.key == "aiperf.benchmark.id"
            && matches!(
                attribute.value.as_ref().and_then(|value| value.value.as_ref()),
                Some(crate::export::otel::proto::any_value::Value::StringValue(value)) if value == "bench-1"
            )
    }));
}

#[test]
fn live_service_aggregates_phase_snapshot() {
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (mut service, _control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(
            crate::export::otel::stream::OtelStreamConfig {
                run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
                endpoint: url::Url::parse("http://collector.test/v1/metrics").expect("endpoint"),
                max_buffered_records: 1,
                delivery: Default::default(),
            },
            anchor,
            0,
            1,
        )
        .expect("service");

    assert_eq!(
        producers[0].emit_phase(crate::export::otel::stream::LivePhaseSnapshot {
            phase_index: 0,
            phase_id: "profiling".to_string(),
            phase_kind: "profiling".to_string(),
            expected_requests: None,
            expected_sessions: None,
            expected_duration_seconds: None,
            observed_at_ns: 100,
            start_ns: Some(0),
            requests_sent: 1,
            requests_completed: 0,
            requests_cancelled: 0,
            request_errors: 0,
            sessions_sent: 0,
            sessions_completed: 0,
            sessions_cancelled: 0,
            session_turns: 0,
            in_flight_requests: 1,
            in_flight_sessions: 0,
            timeout_triggered: false,
            grace_timeout_triggered: false,
            was_cancelled: false,
        }),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    assert_eq!(service.aggregate_pending(), 1);
    assert_eq!(service.snapshot_metrics(100).expect("metrics").len(), 14);
}

#[test]
fn live_phase_snapshot_emits_counters_and_gauges() {
    let mut accumulator = crate::export::otel::stream::LiveMetricAccumulator::new(
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    accumulator.observe_phase(&crate::export::otel::stream::LivePhaseSnapshot {
        phase_index: 2,
        phase_id: "profiling-repeat".to_string(),
        phase_kind: "profiling".to_string(),
        expected_requests: Some(20),
        expected_sessions: Some(4),
        expected_duration_seconds: Some(3.5),
        observed_at_ns: 200,
        start_ns: Some(100),
        requests_sent: 12,
        requests_completed: 10,
        requests_cancelled: 1,
        request_errors: 1,
        sessions_sent: 4,
        sessions_completed: 2,
        sessions_cancelled: 1,
        session_turns: 14,
        in_flight_requests: 1,
        in_flight_sessions: 1,
        timeout_triggered: true,
        grace_timeout_triggered: false,
        was_cancelled: false,
    });

    let metrics = accumulator.metrics(50, 300);
    assert_eq!(metrics.len(), 14);
    let sent = metrics
        .iter()
        .find(|metric| metric.name == "aiperf.timing.requests.sent")
        .expect("requests-sent metric");
    let crate::export::otel::proto::metric::Data::Sum(sum) = sent.data.as_ref().expect("sum data")
    else {
        panic!("expected sum metric");
    };
    assert!(sum.is_monotonic);
    assert!(matches!(
        sum.data_points[0].value,
        Some(crate::export::otel::proto::number_data_point::Value::AsInt(
            12
        ))
    ));
    let phase_index = sum.data_points[0]
        .attributes
        .iter()
        .find(|attribute| attribute.key == "aiperf.phase.index")
        .expect("phase index attribute");
    assert!(matches!(
        phase_index
            .value
            .as_ref()
            .and_then(|value| value.value.as_ref()),
        Some(crate::export::otel::proto::any_value::Value::IntValue(2))
    ));
    let expected_requests = sum.data_points[0]
        .attributes
        .iter()
        .find(|attribute| attribute.key == "aiperf.phase.expected_requests")
        .expect("expected request attribute");
    assert!(matches!(
        expected_requests
            .value
            .as_ref()
            .and_then(|value| value.value.as_ref()),
        Some(crate::export::otel::proto::any_value::Value::IntValue(20))
    ));
    let expected_sessions = sum.data_points[0]
        .attributes
        .iter()
        .find(|attribute| attribute.key == "aiperf.phase.expected_sessions")
        .expect("expected session attribute");
    assert!(matches!(
        expected_sessions
            .value
            .as_ref()
            .and_then(|value| value.value.as_ref()),
        Some(crate::export::otel::proto::any_value::Value::IntValue(4))
    ));
    let expected_duration = sum.data_points[0]
        .attributes
        .iter()
        .find(|attribute| attribute.key == "aiperf.phase.expected_duration_seconds")
        .expect("expected duration attribute");
    assert!(matches!(
        expected_duration
            .value
            .as_ref()
            .and_then(|value| value.value.as_ref()),
        Some(crate::export::otel::proto::any_value::Value::DoubleValue(value)) if (*value - 3.5).abs() < f64::EPSILON
    ));
    let in_flight = metrics
        .iter()
        .find(|metric| metric.name == "aiperf.timing.requests.in_flight")
        .expect("in-flight metric");
    let crate::export::otel::proto::metric::Data::Sum(sum) =
        in_flight.data.as_ref().expect("sum data")
    else {
        panic!("expected sum metric");
    };
    assert!(!sum.is_monotonic);
    assert!(matches!(
        sum.data_points[0].value,
        Some(crate::export::otel::proto::number_data_point::Value::AsInt(
            1
        ))
    ));
}

/// Two phases sharing `phase_kind` but distinct `phase_index`/`phase_id`
/// must retain two independent series, keyed on the full
/// `(phase_index, phase_id, phase_kind, metric_name)` tuple rather
/// than overwriting each other because they share a `phase_kind`.
#[test]
fn repeated_phase_kind_across_two_phases_produces_two_distinct_series() {
    let mut accumulator = crate::export::otel::stream::LiveMetricAccumulator::new(
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    let base_snapshot = crate::export::otel::stream::LivePhaseSnapshot {
        phase_index: 0,
        phase_id: "profiling".to_string(),
        phase_kind: "profiling".to_string(),
        expected_requests: None,
        expected_sessions: None,
        expected_duration_seconds: None,
        observed_at_ns: 100,
        start_ns: Some(0),
        requests_sent: 5,
        requests_completed: 3,
        requests_cancelled: 0,
        request_errors: 0,
        sessions_sent: 0,
        sessions_completed: 0,
        sessions_cancelled: 0,
        session_turns: 0,
        in_flight_requests: 2,
        in_flight_sessions: 0,
        timeout_triggered: false,
        grace_timeout_triggered: false,
        was_cancelled: false,
    };
    accumulator.observe_phase(&base_snapshot);
    accumulator.observe_phase(&crate::export::otel::stream::LivePhaseSnapshot {
        phase_index: 1,
        phase_id: "profiling-retry".to_string(),
        requests_sent: 9,
        requests_completed: 7,
        in_flight_requests: 1,
        observed_at_ns: 200,
        ..base_snapshot
    });

    // 14 metrics per distinct series (the exact per-phase metric count);
    // no overwrite means two phases yield 28, not 14.
    assert_eq!(accumulator.series_len(), 28);
    let metrics = accumulator.metrics(50, 300);
    assert_eq!(metrics.len(), 28);

    let sent_data_points: Vec<i64> = metrics
        .iter()
        .filter(|metric| metric.name == "aiperf.timing.requests.sent")
        .filter_map(|metric| match metric.data.as_ref() {
            Some(crate::export::otel::proto::metric::Data::Sum(sum)) => {
                match sum.data_points[0].value {
                    Some(crate::export::otel::proto::number_data_point::Value::AsInt(value)) => {
                        Some(value)
                    }
                    _ => None,
                }
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        sent_data_points.len(),
        2,
        "each phase must contribute its own requests-sent series"
    );
    assert!(sent_data_points.contains(&5));
    assert!(sent_data_points.contains(&9));
}

#[test]
fn phase_number_data_points_carry_operation_provider_model_attributes() {
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, _control, producers) = crate::export::otel::stream::OtelStreamService::prepare(
        crate::export::otel::stream::OtelStreamConfig {
            run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
            endpoint: url::Url::parse("http://collector.test/v1/metrics").expect("endpoint"),
            max_buffered_records: 1,
            delivery: Default::default(),
        },
        anchor,
        0,
        1,
    )
    .expect("service");
    let phase_attributes = BTreeMap::from([
        ("gen_ai.operation.name".to_string(), "chat".to_string()),
        ("gen_ai.provider.name".to_string(), "openai".to_string()),
        ("gen_ai.request.model".to_string(), "gpt-4".to_string()),
    ]);
    let mut service = service.with_phase_attributes(phase_attributes);

    assert_eq!(
        producers[0].emit_phase(crate::export::otel::stream::LivePhaseSnapshot {
            phase_index: 0,
            phase_id: "profiling".to_string(),
            phase_kind: "profiling".to_string(),
            expected_requests: None,
            expected_sessions: None,
            expected_duration_seconds: None,
            observed_at_ns: 100,
            start_ns: Some(0),
            requests_sent: 1,
            requests_completed: 0,
            requests_cancelled: 0,
            request_errors: 0,
            sessions_sent: 0,
            sessions_completed: 0,
            sessions_cancelled: 0,
            session_turns: 0,
            in_flight_requests: 1,
            in_flight_sessions: 0,
            timeout_triggered: false,
            grace_timeout_triggered: false,
            was_cancelled: false,
        }),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    assert_eq!(service.aggregate_pending(), 1);
    let metrics = service.snapshot_metrics(100).expect("metrics");
    let sent = metrics
        .iter()
        .find(|metric| metric.name == "aiperf.timing.requests.sent")
        .expect("requests-sent metric");
    let crate::export::otel::proto::metric::Data::Sum(sum) = sent.data.as_ref().expect("sum data")
    else {
        panic!("expected sum metric");
    };
    let attributes = &sum.data_points[0].attributes;
    let find = |key: &str| {
        attributes
            .iter()
            .find(|attribute| attribute.key == key)
            .unwrap_or_else(|| panic!("missing {key} attribute"))
    };
    assert!(matches!(
        find("gen_ai.operation.name")
            .value
            .as_ref()
            .and_then(|value| value.value.as_ref()),
        Some(crate::export::otel::proto::any_value::Value::StringValue(value)) if value == "chat"
    ));
    assert!(matches!(
        find("gen_ai.provider.name")
            .value
            .as_ref()
            .and_then(|value| value.value.as_ref()),
        Some(crate::export::otel::proto::any_value::Value::StringValue(value)) if value == "openai"
    ));
    assert!(matches!(
        find("gen_ai.request.model")
            .value
            .as_ref()
            .and_then(|value| value.value.as_ref()),
        Some(crate::export::otel::proto::any_value::Value::StringValue(value)) if value == "gpt-4"
    ));
}

#[test]
fn sum_encodes_monotonic_number_point() {
    let metric = crate::export::otel::proto::Metric {
        name: "aiperf.timing.requests.sent".to_string(),
        description: String::new(),
        unit: "1".to_string(),
        data: Some(crate::export::otel::proto::metric::Data::Sum(
            crate::export::otel::proto::Sum {
                data_points: vec![crate::export::otel::proto::NumberDataPoint {
                    attributes: Vec::new(),
                    start_time_unix_nano: 100,
                    time_unix_nano: 200,
                    value: Some(crate::export::otel::proto::number_data_point::Value::AsInt(
                        3,
                    )),
                    flags: 0,
                }],
                aggregation_temporality:
                    crate::export::otel::proto::AGGREGATION_TEMPORALITY_CUMULATIVE,
                is_monotonic: true,
            },
        )),
    };
    let request = crate::export::otel::proto::ExportMetricsServiceRequest {
        resource_metrics: vec![crate::export::otel::proto::ResourceMetrics {
            resource: None,
            scope_metrics: vec![crate::export::otel::proto::ScopeMetrics {
                scope: None,
                metrics: vec![metric],
                schema_url: String::new(),
            }],
            schema_url: String::new(),
        }],
    };

    let decoded = ExportMetricsServiceRequest::decode(request.encode_to_vec().as_slice())
        .expect("decode sum request");
    let metric = &decoded.resource_metrics[0].scope_metrics[0].metrics[0];
    let metric::Data::Sum(sum) = metric.data.as_ref().expect("sum data") else {
        panic!("expected sum metric");
    };
    assert!(sum.is_monotonic);
    assert!(matches!(
        sum.data_points[0].value,
        Some(opentelemetry_proto::tonic::metrics::v1::number_data_point::Value::AsInt(3))
    ));
}

#[test]
fn bounded_lane_evicts_oldest_pending_event() {
    let lane = crate::export::otel::stream::BoundedLane::new(2).expect("nonzero capacity");

    assert_eq!(
        lane.push(1),
        crate::export::otel::stream::PushResult::Accepted
    );
    assert_eq!(
        lane.push(2),
        crate::export::otel::stream::PushResult::Accepted
    );
    assert_eq!(
        lane.push(3),
        crate::export::otel::stream::PushResult::Evicted(1)
    );
    assert_eq!(lane.pop(), Some(2));
    assert_eq!(lane.pop(), Some(3));
}

/// The application explicitly supplies these defaults to the Python reader;
/// SDK reader omission defaults (60 s / 30 s) are not the product defaults.
#[test]
fn delivery_defaults_match_the_application_policy_not_sdk_omission_defaults() {
    let policy = crate::export::otel::stream::OtelDeliveryPolicy::default();
    assert_eq!(policy.flush_interval_ns, 2_000_000_000);
    assert_eq!(policy.request_timeout_ns, 10_000_000_000);
    assert_eq!(policy.max_batch_records, 500);
}

#[test]
fn lane_capacities_preserve_the_process_budget() {
    assert_eq!(
        crate::export::otel::stream::lane_capacities(10, 3).expect("valid lanes"),
        [4, 3, 3]
    );
    assert!(crate::export::otel::stream::lane_capacities(2, 3).is_err());
}

#[test]
fn closed_producer_rejects_new_events() {
    let lane = std::sync::Arc::new(crate::export::otel::stream::BoundedLane::new(1).expect("lane"));
    let producer = crate::export::otel::stream::OtelProducer::new(lane.clone());

    assert_eq!(
        producer.emit(1),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    producer.close();
    assert_eq!(
        producer.emit(2),
        crate::export::otel::stream::EmitDisposition::Closed
    );
    assert!(producer.is_sealed());
    assert_eq!(lane.pop(), Some(1));
}

#[test]
fn producer_state_seals_after_its_last_active_emitter() {
    let state = crate::export::otel::stream::ProducerState::new();

    assert!(state.acquire_emit());
    state.close();
    assert!(!state.is_sealed());
    state.release_emit();
    assert!(state.is_sealed());
    assert!(!state.acquire_emit());
}

#[test]
fn prepared_stream_drains_all_producer_lanes_without_network_io() {
    let stream = crate::export::otel::stream::PreparedStream::new(5, 2).expect("valid stream");

    assert_eq!(stream.producer_count(), 2);
    assert_eq!(
        stream.producer(0).expect("first producer").emit(1),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    assert_eq!(
        stream.producer(1).expect("second producer").emit(2),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    assert_eq!(stream.drain(), vec![1, 2]);
}

#[test]
fn cumulative_histogram_populates_each_explicit_bucket() {
    let mut histogram = crate::export::otel::stream::CumulativeHistogram::new(&[1.0, 2.0]);

    histogram.observe(0.5);
    histogram.observe(1.5);
    histogram.observe(3.0);

    assert_eq!(histogram.count(), 3);
    assert_eq!(histogram.bucket_counts(), [1, 1, 1]);
    assert_eq!(histogram.sum(), 5.0);
    assert_eq!(histogram.min(), Some(0.5));
    assert_eq!(histogram.max(), Some(3.0));
}

#[test]
fn cumulative_histogram_rejects_a_sum_that_would_overflow() {
    let mut histogram = crate::export::otel::stream::CumulativeHistogram::new(&[f64::MAX]);

    histogram.observe(f64::MAX);
    histogram.observe(f64::MAX);

    assert_eq!(histogram.count(), 1);
    assert_eq!(histogram.sum(), f64::MAX);
    assert_eq!(histogram.bucket_counts(), [1, 0]);
}

#[test]
fn cumulative_histogram_builds_a_populated_otel_data_point() {
    let mut histogram = crate::export::otel::stream::CumulativeHistogram::new(&[1.0, 2.0]);
    histogram.observe(0.5);
    histogram.observe(3.0);

    let point = histogram.data_point(Vec::new(), 100, 200);

    assert_eq!(point.count, 2);
    assert_eq!(point.bucket_counts, [1, 0, 1]);
    assert_eq!(point.explicit_bounds, [1.0, 2.0]);
    assert_eq!(point.sum, Some(3.5));
    assert_eq!(point.start_time_unix_nano, 100);
    assert_eq!(point.time_unix_nano, 200);
}

#[test]
fn live_accumulator_exports_terminal_record_histograms_with_real_buckets() {
    let mut record = aiperf_core::model::metrics::RecordIngest::minimal(
        100_000_000,
        700_000_000,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    record.dimensions.model = Some("model-a".to_string());
    record.first_token_ns = Some(200_000_000);
    record.set_token_arrivals(&[200_000_000, 250_000_000]);
    record.tokens.input = Some(5);
    record.tokens.output = Some(7);
    let mut accumulator = crate::export::otel::stream::LiveMetricAccumulator::new(
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );

    accumulator.observe_record(&record);
    let metrics = accumulator.metrics(1_000, 2_000);
    let duration = metrics
        .iter()
        .find(|metric| metric.name == "gen_ai.client.operation.duration")
        .expect("duration metric");
    let crate::export::otel::proto::metric::Data::Histogram(histogram) =
        duration.data.as_ref().expect("data")
    else {
        panic!("duration must be a histogram");
    };
    assert_eq!(histogram.data_points.len(), 1);
    assert_eq!(histogram.data_points[0].count, 1);
    assert_eq!(
        histogram.data_points[0].bucket_counts.iter().sum::<u64>(),
        1
    );
    assert_eq!(histogram.data_points[0].start_time_unix_nano, 1_000);
    assert_eq!(histogram.data_points[0].time_unix_nano, 2_000);
}

/// Render one decoded OTLP request as a deterministic series fingerprint.
///
/// Every metric, data point, histogram body, and attribute is rendered, in the
/// order the sink emitted them. Pinning this string list is how a projection
/// change is proven not to alter the emitted series: the same list must be
/// produced before and after the change.
fn series_fingerprint(request: &ExportMetricsServiceRequest) -> Vec<String> {
    let mut lines = Vec::new();
    for resource in &request.resource_metrics {
        let mut resource_attributes: Vec<String> = resource
            .resource
            .as_ref()
            .map(|resource| {
                resource
                    .attributes
                    .iter()
                    .map(|attribute| {
                        format!(
                            "{}={:?}",
                            attribute.key,
                            attribute.value.as_ref().and_then(|v| v.value.as_ref())
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        resource_attributes.sort();
        lines.push(format!("resource [{}]", resource_attributes.join(",")));
        for scope in &resource.scope_metrics {
            for metric in &scope.metrics {
                let mut line = format!("metric {} unit={}", metric.name, metric.unit);
                match metric.data.as_ref() {
                    Some(metric::Data::Histogram(histogram)) => {
                        line.push_str(&format!(" dp={}", histogram.data_points.len()));
                        for point in &histogram.data_points {
                            let mut attributes: Vec<String> = point
                                .attributes
                                .iter()
                                .map(|attribute| {
                                    format!(
                                        "{}={:?}",
                                        attribute.key,
                                        attribute.value.as_ref().and_then(|v| v.value.as_ref())
                                    )
                                })
                                .collect();
                            attributes.sort();
                            line.push_str(&format!(
                                " [count={} sum={:?} buckets={:?} bounds={:?} attrs={}]",
                                point.count,
                                point.sum,
                                point.bucket_counts,
                                point.explicit_bounds,
                                attributes.join(",")
                            ));
                        }
                    }
                    other => line.push_str(&format!(" other={other:?}")),
                }
                lines.push(line);
            }
        }
    }
    lines
}

/// Emit one multi-chunk record through the whole producer/service/delivery path
/// and pin the series the collector receives.
///
/// The record projects five observations (duration, time-to-first-chunk, one
/// aggregate per-record `time_per_output_chunk` scalar, and the two token-usage
/// counts), so it exercises both the per-record identity fields shared by every
/// observation and the aggregate ITL series that dominates the projection walk.
#[test]
fn delivered_series_for_a_multi_chunk_record_is_pinned() {
    let (endpoint, rx) = spawn_capture_server();
    let config = crate::export::otel::stream::OtelStreamConfig {
        endpoint: url::Url::parse(&endpoint).expect("endpoint"),
        max_buffered_records: 8,
        delivery: Default::default(),
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0)
        .expect("anchor");
    let (service, control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");

    let mut record = aiperf_core::model::metrics::RecordIngest::minimal(
        100_000_000,
        900_000_000,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    record.dimensions.model = Some("model-a".to_string());
    record.worker_assignment_index = Some(3);
    record.set_token_arrivals(&[200_000_000, 250_000_000, 400_000_000, 900_000_000]);
    record.tokens.input = Some(5);
    record.tokens.output = Some(7);
    assert_eq!(
        producers[0].emit_record(record),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    control.force_seal(None);
    control.release_after_report_commit();

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    let outcome = local.block_on(&runtime, service.run(Rc::new(PendingClock)));

    assert_eq!(outcome.projected_events, 1);
    assert_eq!(outcome.projected_observations, 5);
    assert_eq!(outcome.queue_accepted_events, 1);
    assert_eq!(outcome.queue_evicted_events, 0);
    assert_eq!(outcome.aggregated_events, 1);
    assert_eq!(outcome.aggregated_observations, 5);
    assert_eq!(outcome.delivered_batches, 1);

    let body = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("collector receives the final snapshot");
    let decoded = ExportMetricsServiceRequest::decode(body.as_slice()).expect("decode request");

    // Captured from the current sink. Every field of every emitted metric is
    // pinned, so a projection change that alters any value, bucket, attribute,
    // or data-point order fails here rather than silently shipping.
    let expected: Vec<String> = [
        r#"resource [service.name=Some(StringValue("aiperf"))]"#,
        r#"metric gen_ai.client.operation.duration unit=s dp=1 [count=1 sum=Some(0.8) buckets=[0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0] bounds=[0.01, 0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.28, 2.56, 5.12, 10.24, 20.48, 40.96, 81.92] attrs=aiperf.benchmark_phase=Some(StringValue("profiling")),aiperf.has_error=Some(BoolValue(false)),aiperf.record_processor.id=Some(StringValue("rust-0")),aiperf.was_cancelled=Some(BoolValue(false)),aiperf.worker.id=Some(IntValue(3)),gen_ai.request.model=Some(StringValue("model-a"))]"#,
        r#"metric gen_ai.client.operation.time_per_output_chunk unit=s dp=1 [count=1 sum=Some(0.11666666666666667) buckets=[0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] bounds=[0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.75, 1.0, 2.0, 5.0] attrs=aiperf.benchmark_phase=Some(StringValue("profiling")),aiperf.has_error=Some(BoolValue(false)),aiperf.record_processor.id=Some(StringValue("rust-0")),aiperf.was_cancelled=Some(BoolValue(false)),aiperf.worker.id=Some(IntValue(3)),gen_ai.request.model=Some(StringValue("model-a"))]"#,
        r#"metric gen_ai.client.operation.time_to_first_chunk unit=s dp=1 [count=1 sum=Some(0.1) buckets=[0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] bounds=[0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.12, 0.14, 0.16, 0.18, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.75, 1.0, 2.0, 5.0] attrs=aiperf.benchmark_phase=Some(StringValue("profiling")),aiperf.has_error=Some(BoolValue(false)),aiperf.record_processor.id=Some(StringValue("rust-0")),aiperf.was_cancelled=Some(BoolValue(false)),aiperf.worker.id=Some(IntValue(3)),gen_ai.request.model=Some(StringValue("model-a"))]"#,
        r#"metric gen_ai.client.token.usage unit={token} dp=2 [count=1 sum=Some(5.0) buckets=[0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] bounds=[1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0, 65536.0, 262144.0, 1048576.0, 4194304.0, 16777216.0] attrs=aiperf.benchmark_phase=Some(StringValue("profiling")),aiperf.has_error=Some(BoolValue(false)),aiperf.record_processor.id=Some(StringValue("rust-0")),aiperf.was_cancelled=Some(BoolValue(false)),aiperf.worker.id=Some(IntValue(3)),gen_ai.request.model=Some(StringValue("model-a")),gen_ai.token.type=Some(StringValue("input"))] [count=1 sum=Some(7.0) buckets=[0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] bounds=[1.0, 4.0, 16.0, 64.0, 256.0, 1024.0, 4096.0, 16384.0, 65536.0, 262144.0, 1048576.0, 4194304.0, 16777216.0] attrs=aiperf.benchmark_phase=Some(StringValue("profiling")),aiperf.has_error=Some(BoolValue(false)),aiperf.record_processor.id=Some(StringValue("rust-0")),aiperf.was_cancelled=Some(BoolValue(false)),aiperf.worker.id=Some(IntValue(3)),gen_ai.request.model=Some(StringValue("model-a")),gen_ai.token.type=Some(StringValue("output"))]"#,
    ]
    .into_iter()
    .map(str::to_string)
    .collect();
    assert_eq!(series_fingerprint(&decoded), expected);
}

#[test]
fn live_otel_wire_histograms_use_content_latency_and_one_itl_sample() {
    let mut record = aiperf_core::model::metrics::RecordIngest::minimal(
        0,
        105_400_000,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    let arrivals: Vec<_> = (0..10)
        .map(|index| 20_000_000 + index * 80_000_000 / 9)
        .collect();
    record.set_token_arrivals(&arrivals);
    record.last_content_ns = Some(100_000_000);
    record.tokens.output = Some(10);
    let mut accumulator = crate::export::otel::stream::LiveMetricAccumulator::new(
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    accumulator.observe_record(&record);
    let request = crate::export::otel::proto::ExportMetricsServiceRequest {
        resource_metrics: vec![crate::export::otel::proto::ResourceMetrics {
            resource: None,
            scope_metrics: vec![crate::export::otel::proto::ScopeMetrics {
                scope: None,
                metrics: accumulator.metrics(1_000, 2_000),
                schema_url: String::new(),
            }],
            schema_url: String::new(),
        }],
    };
    let decoded = ExportMetricsServiceRequest::decode(request.encode_to_vec().as_slice()).unwrap();
    let metrics = &decoded.resource_metrics[0].scope_metrics[0].metrics;
    for (name, expected) in [
        ("gen_ai.client.operation.duration", 0.1),
        ("gen_ai.client.operation.time_per_output_chunk", 0.08 / 9.0),
    ] {
        let metric = metrics.iter().find(|metric| metric.name == name).unwrap();
        assert_eq!(metric.unit, "s");
        let metric::Data::Histogram(histogram) = metric.data.as_ref().unwrap() else {
            panic!("expected histogram for {name}");
        };
        assert_eq!(histogram.data_points.len(), 1);
        let point = &histogram.data_points[0];
        assert_eq!(point.count, 1, "{name}");
        assert!((point.sum.unwrap() - expected).abs() < 1e-12, "{name}");
        let expected_bucket = point
            .explicit_bounds
            .partition_point(|bound| *bound < expected);
        let mut buckets = vec![0; point.explicit_bounds.len() + 1];
        buckets[expected_bucket] = 1;
        assert_eq!(point.bucket_counts, buckets, "{name}");
    }
}

#[test]
fn execution_parity_otel_streaming_metrics_obey_run_capabilities() {
    use aiperf_core::model::metrics::capabilities::Capabilities;
    for (caps, expects_streaming) in [
        (Capabilities::empty(), false),
        (Capabilities::OUTPUT_TOKENS, false),
        (Capabilities::STREAMING, false),
        (Capabilities::STREAMING | Capabilities::OUTPUT_TOKENS, true),
    ] {
        let (mut service, _control, producers) =
            crate::export::otel::stream::OtelStreamService::prepare(
                crate::export::otel::stream::OtelStreamConfig {
                    endpoint: url::Url::parse("http://127.0.0.1:9/v1/metrics").unwrap(),
                    max_buffered_records: 1,
                    delivery: Default::default(),
                    run_capabilities: caps,
                },
                aiperf_core::clock::UtcMonotonicAnchor::new(1_000_000_000, 0, 0).unwrap(),
                0,
                1,
            )
            .unwrap();
        let mut record = aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            105_400_000,
            aiperf_core::model::metrics::Phase::Profiling,
        );
        // A non-streaming observer can still stamp first_token_ns. That raw
        // timestamp must not bypass the run's capability mask.
        record.set_token_arrivals(&[20_000_000, 100_000_000]);
        record.last_content_ns = Some(100_000_000);
        record.tokens.output = Some(10);
        assert_eq!(
            producers[0].emit_record(record),
            crate::export::otel::stream::EmitDisposition::Accepted
        );
        assert_eq!(service.aggregate_pending(), 1);
        let metrics = service.snapshot_metrics(110_000_000).unwrap();
        assert!(
            metrics
                .iter()
                .any(|metric| metric.name == "gen_ai.client.operation.duration")
        );
        for name in [
            "gen_ai.client.operation.time_to_first_chunk",
            "gen_ai.client.operation.time_per_output_chunk",
        ] {
            assert_eq!(
                metrics.iter().any(|metric| metric.name == name),
                expects_streaming,
                "{name} must respect run capabilities {caps:?}"
            );
        }
    }
}

/// Look up a data point's attribute value by key.
fn attr_value<'a>(
    attributes: &'a [crate::export::otel::proto::KeyValue],
    key: &str,
) -> Option<&'a crate::export::otel::proto::any_value::Value> {
    attributes
        .iter()
        .find(|attribute| attribute.key == key)
        .and_then(|attribute| attribute.value.as_ref())
        .and_then(|value| value.value.as_ref())
}

/// The histogram body of an in-crate `crate::export::otel::proto::Metric` (accumulator output).
fn crate_histogram(
    metric: &crate::export::otel::proto::Metric,
) -> &crate::export::otel::proto::Histogram {
    match metric.data.as_ref().expect("metric data") {
        crate::export::otel::proto::metric::Data::Histogram(histogram) => histogram,
        other => panic!("expected histogram, got {other:?}"),
    }
}

#[test]
fn raw_nanosecond_fallback_histograms_scale_frozen_bounds_to_nanoseconds() {
    let mut record = aiperf_core::model::metrics::RecordIngest::minimal(
        1_000_000_000,
        2_000_000_000,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    // `credit_drop_ns` is the worker-local dispatch hop this metric measures.
    // `admit_ns` is the controller's earlier credit-issued instant; reading it
    // instead would make the metric identical to CreditToStartLatency. Set both
    // to different values so this asserts which one the OTLP projection reads,
    // not merely that it emits.
    record.credit_drop_ns = Some(900_000_000);
    record.admit_ns = Some(500_000_000);
    let mut accumulator = crate::export::otel::stream::LiveMetricAccumulator::new(
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    accumulator.observe_record(&record);

    let metrics = accumulator.metrics(1_000, 2_000);
    let metric = metrics
        .iter()
        .find(|metric| metric.name == "aiperf.credit_drop_latency")
        .expect("credit-delay fallback metric");
    let point = &crate_histogram(metric).data_points[0];
    let expected_bounds: Vec<_> = aiperf_core::model::metrics::live::FALLBACK_BOUNDARIES
        .iter()
        .map(|bound| bound * 1_000_000.0)
        .collect();

    assert_eq!(metric.unit, "ns");
    assert_eq!(point.explicit_bounds, expected_bounds);
    assert_eq!(point.count, 1);
    assert_eq!(point.sum, Some(100_000_000.0));
}

#[test]
fn video_peak_memory_reaches_the_wire_labelled_miby() {
    // The server's `peak_memory_mb` is MiB. UCUM spells mebibyte `MiBy`; the
    // decimal `MBy` (10^6 bytes) would understate the emitted value by 4.63%.
    let mut record = aiperf_core::model::metrics::RecordIngest::minimal(
        1_000_000_000,
        2_000_000_000,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    record.video_peak_memory_mb = Some(2048.0);
    // Generated endpoint fallbacks are success-only: a record with no content
    // classifies as `Outcome::Empty` and projects none of them.
    record.last_content_ns = Some(2_000_000_000);
    record.tokens.output = Some(1);
    let mut accumulator = crate::export::otel::stream::LiveMetricAccumulator::new(
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    accumulator.observe_record(&record);

    let metrics = accumulator.metrics(1_000, 2_000);
    let metric = metrics
        .iter()
        .find(|metric| metric.name == "aiperf.video_peak_memory")
        .expect("video_peak_memory fallback metric");
    assert_eq!(metric.unit, "MiBy");
    let point = &crate_histogram(metric).data_points[0];
    assert_eq!(point.sum, Some(2048.0), "the MiB value is not rescaled");
}

#[test]
fn worker_id_is_encoded_as_int_value_not_string() {
    let mut record = aiperf_core::model::metrics::RecordIngest::minimal(
        100_000_000,
        700_000_000,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    record.worker_assignment_index = Some(3);
    let mut accumulator = crate::export::otel::stream::LiveMetricAccumulator::new(
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    accumulator.observe_record(&record);

    let metrics = accumulator.metrics(1_000, 2_000);
    let duration = metrics
        .iter()
        .find(|metric| metric.name == "gen_ai.client.operation.duration")
        .expect("duration metric");
    let attributes = &crate_histogram(duration).data_points[0].attributes;

    assert!(matches!(
        attr_value(attributes, "aiperf.worker.id"),
        Some(crate::export::otel::proto::any_value::Value::IntValue(3))
    ));
}

#[test]
fn record_point_phase_index_is_encoded_as_int_value_not_string() {
    let mut record = aiperf_core::model::metrics::RecordIngest::minimal(
        100_000_000,
        700_000_000,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    record.phase_index = Some(2);
    let mut accumulator = crate::export::otel::stream::LiveMetricAccumulator::new(
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    accumulator.observe_record(&record);

    let metrics = accumulator.metrics(1_000, 2_000);
    let duration = metrics
        .iter()
        .find(|metric| metric.name == "gen_ai.client.operation.duration")
        .expect("duration metric");
    let attributes = &crate_histogram(duration).data_points[0].attributes;

    assert!(matches!(
        attr_value(attributes, "aiperf.phase.index"),
        Some(crate::export::otel::proto::any_value::Value::IntValue(2))
    ));
}

/// A record with no eligible values enqueues nothing. Admitting one
/// would leave the consumer holding unflushed work that can never encode,
/// which spins the flush loop.
#[test]
fn a_record_with_no_eligible_observation_enqueues_nothing() {
    let stream = crate::export::otel::stream::PreparedStream::<
        crate::export::otel::stream::LiveStreamEvent,
    >::new(4, 1)
    .expect("valid stream");
    let mut prewarm = aiperf_core::model::metrics::RecordIngest::minimal(
        100_000_000,
        700_000_000,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    prewarm.is_prewarm = true;

    assert_eq!(
        stream.producer(0).expect("producer").emit_record(prewarm),
        crate::export::otel::stream::EmitDisposition::Dropped
    );
    assert!(stream.drain().is_empty());
}

#[test]
fn was_cancelled_and_has_error_are_bool_valued() {
    let mut record = aiperf_core::model::metrics::RecordIngest::minimal(
        100_000_000,
        700_000_000,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    record.canceled = true;
    let mut accumulator = crate::export::otel::stream::LiveMetricAccumulator::new(
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    accumulator.observe_record(&record);

    let metrics = accumulator.metrics(1_000, 2_000);
    let duration = metrics
        .iter()
        .find(|metric| metric.name == "gen_ai.client.operation.duration")
        .expect("duration metric");
    let attributes = &crate_histogram(duration).data_points[0].attributes;

    assert!(matches!(
        attr_value(attributes, "aiperf.was_cancelled"),
        Some(crate::export::otel::proto::any_value::Value::BoolValue(
            true
        ))
    ));
    assert!(matches!(
        attr_value(attributes, "aiperf.has_error"),
        Some(crate::export::otel::proto::any_value::Value::BoolValue(
            false
        ))
    ));

    record.errored = true;
    let mut accumulator = crate::export::otel::stream::LiveMetricAccumulator::new(
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    accumulator.observe_record(&record);
    let metrics = accumulator.metrics(1_000, 2_000);
    let duration = metrics
        .iter()
        .find(|metric| metric.name == "gen_ai.client.operation.duration")
        .expect("duration metric");
    let attributes = &crate_histogram(duration).data_points[0].attributes;
    assert!(matches!(
        attr_value(attributes, "aiperf.was_cancelled"),
        Some(crate::export::otel::proto::any_value::Value::BoolValue(
            true
        ))
    ));
    assert!(matches!(
        attr_value(attributes, "aiperf.has_error"),
        Some(crate::export::otel::proto::any_value::Value::BoolValue(
            true
        ))
    ));
}

#[test]
fn post_send_cancellation_exports_cancelled_without_terminal_canceled_flag() {
    let mut record = aiperf_core::model::metrics::RecordIngest::minimal(
        100_000_000,
        700_000_000,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    record.errored = true;
    record.cancellation_observed_ns = Some(500_000_000);
    record.error_details = Some(
        aiperf_core::model::exchange::measure::ErrorDetails::cancelled(
            "Request cancelled 0.000s after being sent",
        ),
    );
    let mut accumulator = crate::export::otel::stream::LiveMetricAccumulator::new(
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    accumulator.observe_record(&record);

    let metrics = accumulator.metrics(1_000, 2_000);
    let duration = metrics
        .iter()
        .find(|metric| metric.name == "gen_ai.client.operation.duration")
        .expect("duration metric");
    let attributes = &crate_histogram(duration).data_points[0].attributes;
    assert!(matches!(
        attr_value(attributes, "error.type"),
        Some(crate::export::otel::proto::any_value::Value::StringValue(value)) if value == "cancelled"
    ));
    // Native deliberately emits duration with error.type=cancelled; the oracle
    // emits no duration for failed requests and puts was_cancelled=True on
    // error-only points. This false is the stream.rs exception, not parity.
    assert!(matches!(
        attr_value(attributes, "aiperf.was_cancelled"),
        Some(crate::export::otel::proto::any_value::Value::BoolValue(
            false
        ))
    ));
    assert!(matches!(
        attr_value(attributes, "aiperf.has_error"),
        Some(crate::export::otel::proto::any_value::Value::BoolValue(
            true
        ))
    ));
}

#[test]
fn error_type_attribute_present_only_on_duration_metrics_for_failed_records() {
    let mut record = aiperf_core::model::metrics::RecordIngest::minimal(
        100_000_000,
        700_000_000,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    record.errored = true;
    record.error_details = Some(aiperf_core::model::exchange::measure::ErrorDetails::http(
        500,
        "internal server error",
    ));
    record
        .metric_overrides
        .push((MetricTagId::OutputTokenCount, MetricValue::Finite(128.0)));
    let mut accumulator = crate::export::otel::stream::LiveMetricAccumulator::new(
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    accumulator.observe_record(&record);

    let metrics = accumulator.metrics(1_000, 2_000);

    // Errored records never emit a token-usage observation (suppressed unconditionally),
    // so `error.type` never has a token-usage data point to appear on.
    assert!(
        !metrics
            .iter()
            .any(|metric| metric.name == "gen_ai.client.token.usage"),
        "no token-usage metric for an errored record"
    );

    let duration = metrics
        .iter()
        .find(|metric| metric.name == "gen_ai.client.operation.duration")
        .expect("duration metric");
    assert!(matches!(
        attr_value(&crate_histogram(duration).data_points[0].attributes, "error.type"),
        Some(crate::export::otel::proto::any_value::Value::StringValue(value)) if value == "http_5xx"
    ));

    let fallback = metrics
        .iter()
        .find(|metric| metric.name == "aiperf.output_token_count")
        .expect("fallback metric");
    assert!(
        attr_value(
            &crate_histogram(fallback).data_points[0].attributes,
            "error.type"
        )
        .is_none(),
        "fallback observations never carry error.type"
    );
}

#[test]
fn cause_chain_classification_is_exported_as_duration_error_type() {
    let mut record = aiperf_core::model::metrics::RecordIngest::minimal(
        100_000_000,
        700_000_000,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    record.errored = true;
    record.error_details = Some(
        aiperf_core::model::exchange::measure::ErrorDetails::other("wrapped request failure")
            .caused_by("RequestCancellationError", "client stopped"),
    );
    let mut accumulator = crate::export::otel::stream::LiveMetricAccumulator::new(
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    accumulator.observe_record(&record);

    let metrics = accumulator.metrics(1_000, 2_000);
    let duration = metrics
        .iter()
        .find(|metric| metric.name == "gen_ai.client.operation.duration")
        .expect("duration metric");
    assert!(matches!(
        attr_value(&crate_histogram(duration).data_points[0].attributes, "error.type"),
        Some(crate::export::otel::proto::any_value::Value::StringValue(value)) if value == "cancelled"
    ));
}

#[test]
fn distinct_worker_ids_produce_distinct_cumulative_series() {
    let mut record_a = aiperf_core::model::metrics::RecordIngest::minimal(
        100_000_000,
        700_000_000,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    record_a.worker_assignment_index = Some(0);
    let mut record_b = record_a.clone();
    record_b.worker_assignment_index = Some(1);

    let mut accumulator = crate::export::otel::stream::LiveMetricAccumulator::new(
        aiperf_core::model::metrics::capabilities::Capabilities::all(),
    );
    accumulator.observe_record(&record_a);
    accumulator.observe_record(&record_b);

    let metrics = accumulator.metrics(1_000, 2_000);
    let duration = metrics
        .iter()
        .find(|metric| metric.name == "gen_ai.client.operation.duration")
        .expect("duration metric");
    assert_eq!(
        crate_histogram(duration).data_points.len(),
        2,
        "distinct worker ids must not merge into one cumulative series"
    );
}

#[test]
fn otel_delivery_policy_rejects_zero_batch_limit() {
    let error =
        crate::export::otel::stream::OtelDeliveryPolicy::new(0, 2_000_000_000, 10_000_000_000)
            .expect_err("zero batch limit must fail before service preparation");

    assert!(error.to_string().contains("max_batch_records"));
}

#[test]
fn native_otel_partial_success_diagnostic_is_bounded_and_single_line() {
    let diagnostic = crate::export::otel::stream::sanitize_otel_diagnostic_message(
        "collector rejected\ninvalid point\u{0000}",
    );

    assert_eq!(diagnostic, "collector rejected invalid point ");
    assert_eq!(
        crate::export::otel::stream::sanitize_otel_diagnostic_message(&"x".repeat(600)).len(),
        600
    );
}

#[test]
fn sanitizer_preserves_tab_but_replaces_other_control_chars() {
    let input = "a\tb\x01c\x1fd";
    let out = crate::export::otel::stream::sanitize_otel_diagnostic_message(input);
    assert_eq!(out, "a\tb c d");
    // The terminal format set is not Cc, so a Cc-only replacement would let a
    // collector's bidi override or line separator reach the log stream.
    let input = "a\u{202e}b\u{2028}c\u{2066}d";
    let out = crate::export::otel::stream::sanitize_otel_diagnostic_message(input);
    assert_eq!(out, "a b c d");
}

#[test]
fn sanitizer_replaces_cr_and_lf_with_space() {
    assert_eq!(
        crate::export::otel::stream::sanitize_otel_diagnostic_message("a\r\nb"),
        "a  b"
    );
}

#[test]
fn sanitizer_truncates_to_1024_bytes_on_a_char_boundary() {
    let input = "é".repeat(600); // 2 bytes each -> 1200 bytes, forces a boundary decision near 1024
    let out = crate::export::otel::stream::sanitize_otel_diagnostic_message(&input);
    assert!(out.len() <= 1024);
    assert!(input.is_char_boundary(out.len().min(input.len())) || out.len() < input.len());
    assert!(out.is_char_boundary(out.len()));
}

#[test]
fn sanitizer_does_not_collapse_interior_whitespace() {
    assert_eq!(
        crate::export::otel::stream::sanitize_otel_diagnostic_message("a   b"),
        "a   b"
    );
}

#[test]
fn native_otel_flush_deadline_survives_ingress_wakeups() {
    let deadline_ns = 2_000_000_000;

    assert_eq!(
        crate::export::otel::stream::next_otel_flush_delay_ns(100_000_000, deadline_ns),
        1_900_000_000
    );
    assert_eq!(
        crate::export::otel::stream::next_otel_flush_delay_ns(1_900_000_000, deadline_ns),
        100_000_000
    );
}

#[test]
fn native_otel_retry_backoff_doubles_from_two_hundred_milliseconds() {
    assert_eq!(
        crate::export::otel::stream::otel_retry_delay_ns(0),
        Some(200_000_000)
    );
    assert_eq!(
        crate::export::otel::stream::otel_retry_delay_ns(1),
        Some(400_000_000)
    );
    assert_eq!(
        crate::export::otel::stream::otel_retry_delay_ns(4),
        Some(3_200_000_000)
    );
    assert_eq!(crate::export::otel::stream::otel_retry_delay_ns(5), None);
}

#[test]
fn native_otel_retry_after_clamps_valid_delta_seconds() {
    assert_eq!(
        crate::export::otel::http::retry_after_ns(Some("1")),
        Some(1_000_000_000)
    );
    assert_eq!(
        crate::export::otel::http::retry_after_ns(Some("10")),
        Some(5_000_000_000)
    );
    assert_eq!(crate::export::otel::http::retry_after_ns(Some("1.5")), None);
    assert_eq!(
        crate::export::otel::http::retry_after_ns(Some("Wed, 21 Oct 2015 07:28:00 GMT")),
        None
    );
}

#[test]
fn native_otel_retries_only_transient_http_statuses() {
    assert!(crate::export::otel::stream::is_retryable_status(
        hyper::StatusCode::REQUEST_TIMEOUT
    ));
    assert!(crate::export::otel::stream::is_retryable_status(
        hyper::StatusCode::TOO_MANY_REQUESTS
    ));
    assert!(crate::export::otel::stream::is_retryable_status(
        hyper::StatusCode::BAD_GATEWAY
    ));
    assert!(crate::export::otel::stream::is_retryable_status(
        hyper::StatusCode::SERVICE_UNAVAILABLE
    ));
    assert!(crate::export::otel::stream::is_retryable_status(
        hyper::StatusCode::GATEWAY_TIMEOUT
    ));
    assert!(!crate::export::otel::stream::is_retryable_status(
        hyper::StatusCode::INTERNAL_SERVER_ERROR
    ));
    assert!(!crate::export::otel::stream::is_retryable_status(
        hyper::StatusCode::NOT_IMPLEMENTED
    ));
    assert!(!crate::export::otel::stream::is_retryable_status(
        hyper::StatusCode::BAD_REQUEST
    ));
    assert!(!crate::export::otel::stream::is_retryable_status(
        hyper::StatusCode::UNAUTHORIZED
    ));
}

#[test]
fn native_otel_does_not_retry_permanent_collector_statuses() {
    assert!(
        crate::export::otel::stream::OtelDeliveryError::from_status_with_retry_after(
            hyper::StatusCode::BAD_REQUEST,
            None,
            &[],
        )
        .is_permanent()
    );
    assert!(
        !crate::export::otel::stream::OtelDeliveryError::from_status_with_retry_after(
            hyper::StatusCode::BAD_GATEWAY,
            None,
            &[],
        )
        .is_permanent()
    );
    assert_eq!(
        crate::export::otel::stream::OtelDeliveryError::from_status_with_retry_after(
            hyper::StatusCode::TOO_MANY_REQUESTS,
            Some(5_000_000_000),
            &[],
        )
        .retry_delay_ns(200_000_000),
        Some(5_000_000_000)
    );
}

#[test]
fn native_otel_sanitizes_non_2xx_diagnostic_body() {
    let error = crate::export::otel::stream::OtelDeliveryError::from_status_with_retry_after(
        hyper::StatusCode::BAD_REQUEST,
        None,
        b"bad request\nfield \x01invalid",
    );

    assert!(error.is_permanent());
    assert_eq!(
        error.to_string(),
        "OTLP collector returned HTTP 400 Bad Request: bad request field  invalid"
    );
}

#[test]
fn prepared_service_rejects_an_unvalidated_delivery_policy() {
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse("http://127.0.0.1:4318/v1/metrics").expect("endpoint"),
        max_buffered_records: 1,
        delivery: crate::export::otel::stream::OtelDeliveryPolicy {
            max_batch_records: 0,
            flush_interval_ns: 2_000_000_000,
            request_timeout_ns: 10_000_000_000,
        },
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");

    let error = match crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
    {
        Ok(_) => panic!("invalid delivery policy must fail during preparation"),
        Err(error) => error,
    };

    assert!(error.to_string().contains("max_batch_records"));
}

#[test]
fn prepared_service_has_no_network_io_and_force_seals_every_lane() {
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse("http://127.0.0.1:4318/v1/metrics").expect("endpoint"),
        max_buffered_records: 2,
        delivery: Default::default(),
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (mut service, control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 2)
            .expect("service");

    assert_eq!(producers.len(), 2);
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    control.force_seal(None);
    assert!(service.is_sealed());
    assert_eq!(service.aggregate_pending(), 1);
    let metrics = service.snapshot_metrics(1).expect("UTC snapshot");
    assert!(
        metrics
            .iter()
            .any(|metric| metric.name == "gen_ai.client.operation.duration")
    );
}

#[test]
fn prepared_service_encodes_cumulative_metrics_as_otel_request() {
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse("http://127.0.0.1:4318/v1/metrics").expect("endpoint"),
        max_buffered_records: 1,
        delivery: Default::default(),
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (mut service, _control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );

    assert_eq!(service.aggregate_pending(), 1);
    let request = service.snapshot_request(1).expect("OTLP snapshot request");
    let decoded = ExportMetricsServiceRequest::decode(request.encode_to_vec().as_slice())
        .expect("decode OTLP request");

    assert_eq!(decoded.resource_metrics.len(), 1);
    assert!(
        decoded.resource_metrics[0].scope_metrics[0]
            .metrics
            .iter()
            .any(|metric| metric.name == "gen_ai.client.operation.duration")
    );
}

#[test]
fn live_service_timestamps_snapshot_at_latest_included_event() {
    let (endpoint, rx) = spawn_capture_server();
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse(&endpoint).expect("endpoint"),
        max_buffered_records: 1,
        delivery: Default::default(),
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (mut service, _control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            50,
            75,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(service.flush())
        .expect("live OTLP flush succeeds");
    let body = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("collector receives a request");
    let request = ExportMetricsServiceRequest::decode(body.as_slice()).expect("decode request");
    let metric = request.resource_metrics[0].scope_metrics[0]
        .metrics
        .iter()
        .find(|metric| metric.name == "gen_ai.client.operation.duration")
        .expect("duration metric");
    let metric::Data::Histogram(histogram) = metric.data.as_ref().expect("data") else {
        panic!("duration must be a histogram");
    };

    assert_eq!(histogram.data_points[0].start_time_unix_nano, 1_000);
    assert_eq!(histogram.data_points[0].time_unix_nano, 1_075);
}

#[test]
fn live_service_flushes_cumulative_snapshot_to_collector() {
    let (endpoint, rx) = spawn_capture_server();
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse(&endpoint).expect("endpoint"),
        max_buffered_records: 1,
        delivery: Default::default(),
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (mut service, _control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime
        .block_on(service.flush())
        .expect("live OTLP flush succeeds");
    let body = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("collector receives a request");
    let request = ExportMetricsServiceRequest::decode(body.as_slice()).expect("decode request");

    assert!(
        request.resource_metrics[0].scope_metrics[0]
            .metrics
            .iter()
            .any(|metric| metric.name == "gen_ai.client.operation.duration")
    );
}

#[test]
fn sealed_service_waits_for_report_release_before_final_delivery() {
    let (endpoint, rx) = spawn_capture_server();
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse(&endpoint).expect("endpoint"),
        max_buffered_records: 1,
        delivery: Default::default(),
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    control.force_seal(None);

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async {
        let task = tokio::task::spawn_local(service.run(Rc::new(PendingClock)));
        tokio::task::yield_now().await;
        assert!(rx.try_recv().is_err());
        control.release_after_report_commit();
        task.await.expect("native OTLP service task");
    });

    let body = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("collector receives released final snapshot");
    ExportMetricsServiceRequest::decode(body.as_slice()).expect("decode request");
}

#[test]
fn native_otel_outcome_accounts_for_accepted_evicted_and_closed_events() {
    let (endpoint, _rx) = spawn_capture_server();
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse(&endpoint).expect("endpoint"),
        max_buffered_records: 1,
        delivery: Default::default(),
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    let producer = &producers[0];
    assert_eq!(
        producer.emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    assert_eq!(
        producer.emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            1,
            2,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Evicted
    );
    control.force_seal(None);
    assert_eq!(
        producer.emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            2,
            3,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Closed
    );
    control.release_after_report_commit();

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    let outcome = local.block_on(&runtime, service.run(Rc::new(PendingClock)));

    assert_eq!(outcome.queue_accepted_events, 2);
    assert_eq!(outcome.queue_evicted_events, 1);
    assert_eq!(outcome.closed_rejected_events, 1);
}

#[test]
fn outcome_accounts_every_named_boundary_independently() {
    let (endpoint, rx) = spawn_capture_server();
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse(&endpoint).expect("endpoint"),
        max_buffered_records: 8,
        delivery: Default::default(),
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    let producer = &producers[0];

    // One single-observation record (duration only).
    assert_eq!(
        producer.emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    // One two-observation record (duration + time-to-first-chunk).
    let mut two_observations = aiperf_core::model::metrics::RecordIngest::minimal(
        0,
        2,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    two_observations.first_token_ns = Some(1);
    assert_eq!(
        producer.emit_record(two_observations),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    control.force_seal(None);
    control.release_after_report_commit();

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    let outcome = local.block_on(&runtime, service.run(Rc::new(PendingClock)));

    assert_eq!(outcome.projected_events, 2);
    assert_eq!(outcome.projected_observations, 3);
    assert_eq!(outcome.queue_accepted_events, 2);
    assert_eq!(outcome.queue_evicted_events, 0);
    assert_eq!(outcome.aggregated_events, 2);
    assert_eq!(outcome.aggregated_observations, 3);
    assert_eq!(outcome.attempted_batches, 1);
    assert_eq!(outcome.delivered_batches, 1);
    assert_eq!(outcome.permanently_failed_batches, 0);
    assert_eq!(outcome.abandoned_before_release, 0);

    rx.recv_timeout(std::time::Duration::from_secs(5))
        .expect("collector receives final snapshot");
}

#[test]
fn evicted_observations_never_increment_aggregated_totals() {
    let (endpoint, _rx) = spawn_capture_server();
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse(&endpoint).expect("endpoint"),
        max_buffered_records: 1,
        delivery: Default::default(),
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    let producer = &producers[0];

    let mut evicted_record = aiperf_core::model::metrics::RecordIngest::minimal(
        0,
        1,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    evicted_record.first_token_ns = Some(1);
    assert_eq!(
        producer.emit_record(evicted_record),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    assert_eq!(
        producer.emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            1,
            2,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Evicted
    );
    control.force_seal(None);
    control.release_after_report_commit();

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    let outcome = local.block_on(&runtime, service.run(Rc::new(PendingClock)));

    assert_eq!(outcome.queue_evicted_events, 1);
    assert_eq!(outcome.queue_evicted_observations, 2);
    assert_eq!(outcome.aggregated_events, 1);
    assert_eq!(outcome.aggregated_observations, 1);
}

#[test]
fn abandon_counts_unreleased_telemetry_without_attempting_delivery() {
    let (endpoint, rx) = spawn_capture_server();
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse(&endpoint).expect("endpoint"),
        max_buffered_records: 8,
        delivery: Default::default(),
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    let producer = &producers[0];
    assert_eq!(
        producer.emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    control.force_seal(None);
    control.abandon();

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    let outcome = local.block_on(&runtime, service.run(Rc::new(PendingClock)));

    assert_eq!(outcome.abandoned_before_release, 1);
    assert_eq!(outcome.attempted_batches, 0);
    assert_eq!(outcome.delivered_batches, 0);
    assert!(rx.try_recv().is_err());
}

#[test]
fn abandon_delivers_a_batch_that_reached_the_live_record_threshold() {
    let (endpoint, rx) = spawn_capture_server();
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse(&endpoint).expect("endpoint"),
        max_buffered_records: 8,
        delivery: crate::export::otel::stream::OtelDeliveryPolicy {
            max_batch_records: 1,
            ..Default::default()
        },
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    control.force_seal(None);
    control.abandon();

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    let outcome = local.block_on(&runtime, service.run(Rc::new(PendingClock)));

    assert_eq!(outcome.delivered_batches, 1);
    assert_eq!(outcome.abandoned_before_release, 0);
    assert!(rx.recv_timeout(std::time::Duration::from_secs(5)).is_ok());
}

#[test]
fn native_otel_client_reuses_a_single_http1_connection() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("listener address").port();
    let (accepted_tx, accepted_rx) = mpsc::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept one connection");
        accepted_tx.send(()).expect("report accepted connection");
        for _ in 0..2 {
            let mut buffer = Vec::new();
            let mut chunk = [0u8; 4096];
            let header_end = loop {
                if let Some(position) = find_subslice(&buffer, b"\r\n\r\n") {
                    break position + 4;
                }
                let count = stream.read(&mut chunk).expect("read request headers");
                assert_ne!(count, 0, "client closed connection before request");
                buffer.extend_from_slice(&chunk[..count]);
            };
            let content_length = parse_content_length(&buffer[..header_end]);
            while buffer.len() < header_end + content_length {
                let count = stream.read(&mut chunk).expect("read request body");
                assert_ne!(count, 0, "client closed connection before request body");
                buffer.extend_from_slice(&chunk[..count]);
            }
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
                .expect("write response");
            stream.flush().expect("flush response");
        }
    });

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let endpoint =
            url::Url::parse(&format!("http://127.0.0.1:{port}/v1/metrics")).expect("endpoint");
        let mut client = crate::export::otel::OtelHttpClient::new(endpoint).expect("client");
        client.send(vec![1]).await.expect("first request");
        client.send(vec![2]).await.expect("second request");
    });
    accepted_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("client opened exactly one connection");
    assert!(accepted_rx.try_recv().is_err());
}

fn sample_otel_body() -> Vec<u8> {
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse("http://127.0.0.1:4318/v1/metrics").expect("endpoint"),
        max_buffered_records: 1,
        delivery: Default::default(),
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (mut service, _control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    assert_eq!(service.aggregate_pending(), 1);
    service
        .snapshot_request(1)
        .expect("metrics request")
        .encode_to_vec()
}

#[test]
fn native_otel_env_headers_child() {
    let Ok(endpoint) = std::env::var("AIPERF_TEST_OTEL_COLLECTOR_URL") else {
        return;
    };
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    runtime.block_on(async {
        let mut client =
            crate::export::otel::OtelHttpClient::new(url::Url::parse(&endpoint).expect("endpoint"))
                .expect("client from process environment");
        let response = client
            .send(sample_otel_body())
            .await
            .expect("collector response");
        assert_eq!(response.status, hyper::StatusCode::OK);
    });
}

#[test]
fn native_otel_sends_env_headers_to_authenticated_collector() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("listener address").port();
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept collector request");
            let mut buffer = Vec::new();
            let mut chunk = [0u8; 4096];
            let header_end = loop {
                if let Some(position) = find_subslice(&buffer, b"\r\n\r\n") {
                    break position + 4;
                }
                let count = stream.read(&mut chunk).expect("read headers");
                assert_ne!(count, 0, "client closed before sending headers");
                buffer.extend_from_slice(&chunk[..count]);
            };
            let content_length = parse_content_length(&buffer[..header_end]);
            while buffer.len() < header_end + content_length {
                let count = stream.read(&mut chunk).expect("read request body");
                assert_ne!(count, 0, "client closed before sending protobuf");
                buffer.extend_from_slice(&chunk[..count]);
            }
            let is_valid_otel = ExportMetricsServiceRequest::decode(
                &buffer[header_end..header_end + content_length],
            )
            .is_ok_and(|request| {
                request.resource_metrics.iter().any(|resource| {
                    resource.scope_metrics.iter().any(|scope| {
                        scope
                            .metrics
                            .iter()
                            .any(|metric| metric.name == "gen_ai.client.operation.duration")
                    })
                })
            });
            let headers =
                String::from_utf8(buffer[..header_end].to_vec()).expect("request headers");
            let authorized = headers
                .split("\r\n")
                .any(|line| line.eq_ignore_ascii_case("authorization: Bearer test-secret,part=2"));
            let response = if !is_valid_otel {
                b"HTTP/1.1 400 Bad Request\r\nContent-Length: 0\r\n\r\n".as_slice()
            } else if authorized {
                b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n".as_slice()
            } else {
                b"HTTP/1.1 401 Unauthorized\r\nContent-Length: 0\r\n\r\n".as_slice()
            };
            stream.write_all(response).expect("collector response");
            tx.send((authorized, is_valid_otel, headers))
                .expect("capture request");
        }
    });

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let endpoint =
        url::Url::parse(&format!("http://127.0.0.1:{port}/v1/metrics")).expect("endpoint");
    runtime.block_on(async {
        let mut headerless =
            crate::export::otel::OtelHttpClient::with_header_env(endpoint.clone(), None)
                .expect("plain client");
        let response = headerless
            .send(sample_otel_body())
            .await
            .expect("unauthorized response");
        assert_eq!(response.status, hyper::StatusCode::UNAUTHORIZED);
    });
    let output = Command::new(std::env::current_exe().expect("test executable"))
        .arg("--exact")
        .arg("export::otel::tests::native_otel_env_headers_child")
        .env("AIPERF_TEST_OTEL_COLLECTOR_URL", endpoint.as_str())
        .env(
            "OTEL_EXPORTER_OTLP_HEADERS",
            "Authorization=Bearer%20test-secret%2Cpart%3D2,X-Tenant=team%2Bblue",
        )
        .output()
        .expect("run isolated exporter environment test");
    assert!(
        output.status.success(),
        "process-env client failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let (unauthorized, valid_plain_body, plain_headers) = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("headerless request");
    assert!(!unauthorized);
    assert!(
        valid_plain_body,
        "headerless request must have valid OTLP metrics"
    );
    assert!(
        !plain_headers
            .to_ascii_lowercase()
            .contains("authorization:")
    );
    let (authorized, valid_auth_body, headers) = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("request");
    assert!(authorized, "collector must authenticate the request");
    assert!(
        valid_auth_body,
        "authenticated request must have valid OTLP metrics"
    );
    assert!(
        headers
            .to_ascii_lowercase()
            .contains("x-tenant: team+blue\r\n")
    );
    assert!(headers.contains("POST /v1/metrics HTTP/1.1"));
}

#[test]
fn native_otel_rejects_malformed_env_without_leaking_credentials() {
    for raw in [
        "Authorization=secret,invalid-entry",
        "Authorization=secret%0D%0AX-Evil%3Ayes",
        "Authorization=secret%GG",
        "Host=collector.example",
        "Content-Type=text/plain",
        "Content-Encoding=gzip",
        "Proxy-Authorization=Basic%20secret",
        "Accept-Encoding=gzip",
        "Authorization=secret,",
        "Authorization=secret\r\n",
    ] {
        let error = crate::export::otel::http::parse_otel_headers(Some(raw))
            .expect_err("reject malformed header");
        let diagnostic = format!("{error:?}");
        assert!(!diagnostic.contains("secret"), "credential in diagnostic");
        assert!(
            !diagnostic.contains("collector.example"),
            "hostname in diagnostic"
        );
        assert!(
            !diagnostic.contains("X-Evil"),
            "injected header in diagnostic"
        );
    }
    for raw in ["Authorization=secret,".repeat(33), "A".repeat(8193)] {
        let error = crate::export::otel::http::parse_otel_headers(Some(&raw))
            .expect_err("reject oversized env");
        assert!(!format!("{error:?}").contains("secret"));
    }
    assert!(
        crate::export::otel::http::parse_otel_headers(None)
            .expect("unset headers")
            .is_empty()
    );
    assert!(
        crate::export::otel::http::parse_otel_headers(Some(""))
            .expect("empty headers")
            .is_empty()
    );
}

#[test]
fn live_service_reports_collector_partial_success() {
    let response = crate::export::otel::proto::ExportMetricsServiceResponse {
        partial_success: Some(crate::export::otel::proto::ExportMetricsPartialSuccess {
            rejected_data_points: 2,
            error_message: "two points rejected".to_string(),
        }),
    };
    let endpoint = spawn_response_server(response.encode_to_vec());
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse(&endpoint).expect("endpoint"),
        max_buffered_records: 1,
        delivery: Default::default(),
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (mut service, _control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let outcome = runtime
        .block_on(service.flush())
        .expect("live OTLP flush succeeds");

    assert_eq!(outcome.rejected_data_points, 2);
}

#[test]
fn post_seal_request_timeout_is_capped_to_remaining_shutdown_budget() {
    let (endpoint, server, stalled) = stalled_server(b"");
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse(&endpoint).expect("endpoint"),
        max_buffered_records: 1,
        delivery: crate::export::otel::stream::OtelDeliveryPolicy {
            max_batch_records: 1,
            flush_interval_ns: 60_000_000_000,
            request_timeout_ns: 10_000_000_000,
        },
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );

    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    control.force_seal(Some(30_000_000_000));
    control.release_after_report_commit();
    clock.advance_to(29_500_000_000);

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async {
        let _server = tokio::task::spawn_local(server);
        let _task = tokio::task::spawn_local(
            service.run(clock.clone() as Rc<dyn aiperf_core::clock::Clock>),
        );
        stalled
            .await
            .expect("collector reached the stalled response");
        assert_eq!(
            clock.next_event_time(),
            Some(30_000_000_000),
            "request timeout must cap to the 0.5s remaining shutdown budget, not the full 10s"
        );
    });
}

#[test]
fn pre_seal_request_timeout_is_unaffected_by_budget_tracking() {
    let (endpoint, server, stalled) = stalled_server(b"");
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse(&endpoint).expect("endpoint"),
        max_buffered_records: 1,
        delivery: crate::export::otel::stream::OtelDeliveryPolicy {
            max_batch_records: 1,
            flush_interval_ns: 60_000_000_000,
            request_timeout_ns: 10_000_000_000,
        },
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, _control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );

    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    clock.advance_to(29_500_000_000);

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async {
        let _server = tokio::task::spawn_local(server);
        let _task = tokio::task::spawn_local(service.run(clock.clone() as Rc<dyn aiperf_core::clock::Clock>));
        stalled.await.expect("collector reached the stalled response");
        assert_eq!(
            clock.next_event_time(),
            Some(29_500_000_000 + 10_000_000_000),
            "pre-seal request timeout must use the full configured 10s, unaffected by budget tracking"
        );
    });
}

#[test]
fn budget_exhaustion_mid_retry_returns_immediately_with_permanently_failed_accounting() {
    let endpoint = refused_endpoint();
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse(&endpoint).expect("endpoint"),
        max_buffered_records: 1,
        delivery: crate::export::otel::stream::OtelDeliveryPolicy {
            max_batch_records: 1,
            flush_interval_ns: 60_000_000_000,
            request_timeout_ns: 10_000_000_000,
        },
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );

    let clock = Rc::new(aiperf_core::clock::SimClock::new());
    // 50ms shutdown budget, far shorter than the 200ms first-trial retry
    // backoff, so the retry delay must be capped rather than slept in full.
    control.force_seal(Some(50_000_000));

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    let outcome = local.block_on(&runtime, async {
        let task = tokio::task::spawn_local(
            service.run(clock.clone() as Rc<dyn aiperf_core::clock::Clock>),
        );
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert!(
            !task.is_finished(),
            "service must be parked in the capped retry backoff, not finished yet"
        );
        // Advance past the shutdown deadline (50ms) but well short of the
        // uncapped 200ms backoff the retry would otherwise sleep for.
        clock.advance_to(60_000_000);
        for _ in 0..8 {
            tokio::task::yield_now().await;
        }
        assert!(
            task.is_finished(),
            "budget exhaustion mid-retry must return promptly, not wait out the full backoff"
        );
        task.await.expect("native OTLP service task")
    });

    assert_eq!(outcome.delivered_batches, 0);
    assert!(outcome.permanently_failed_batches >= 1);
}

/// A collector outage that outlasts the retry budget must not end live
/// streaming. The failed batch is dropped — every snapshot is cumulative, so
/// the next one carries all of its observations — and the service keeps
/// running, so a transient outage cannot silence OTLP for the rest of the
/// benchmark while the run itself continues and reports success.
#[test]
fn retry_budget_exhaustion_keeps_live_streaming_alive() {
    let endpoint = refused_endpoint();
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse(&endpoint).expect("endpoint"),
        max_buffered_records: 1,
        delivery: crate::export::otel::stream::OtelDeliveryPolicy {
            max_batch_records: 1,
            flush_interval_ns: RECOVERY_FLUSH_INTERVAL_NS,
            request_timeout_ns: RECOVERY_REQUEST_TIMEOUT_NS,
        },
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );

    let (clock, mut registrations) = RecordingClock::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    let outcome = local.block_on(&runtime, async {
        let mut task = tokio::task::spawn_local(
            service.run(clock.clone() as Rc<dyn aiperf_core::clock::Clock>),
        );
        // Drive the whole retry budget: 200 + 400 + 800 + 1600 + 3200 ms of
        // backoff after the initial attempt. Each advance waits for the backoff
        // to be registered at the pre-advance virtual time, so a correct
        // deadline is never shifted by an early advance.
        let mut elapsed_ns = 0_i64;
        for delay_ns in [200_i64, 400, 800, 1600, 3200] {
            let delay_ns = delay_ns * 1_000_000;
            await_clock_deadline(&clock, &mut registrations, &mut task, elapsed_ns + delay_ns)
                .await;
            elapsed_ns += delay_ns;
            clock.advance_to(elapsed_ns);
        }
        // The sixth attempt spends the last retry slot; the exhausted batch
        // leaves the accumulator dirty, so the service parks on the flush
        // interval instead of ending.
        await_clock_deadline(
            &clock,
            &mut registrations,
            &mut task,
            elapsed_ns + RECOVERY_FLUSH_INTERVAL_NS,
        )
        .await;
        assert!(
            !task.is_finished(),
            "an exhausted retry budget must not end live OTLP streaming"
        );
        control.force_seal(None);
        control.abandon();
        task.await.expect("native OTLP service task")
    });

    assert_eq!(outcome.delivered_batches, 0);
    assert!(
        outcome.permanently_failed_batches >= 1,
        "the exhausted batch must be accounted as conclusively abandoned: {outcome:?}"
    );
    assert!(
        outcome.retry_attempts >= 5,
        "the batch must actually have spent its retry budget: {outcome:?}"
    );
}

/// Configuration shared by the retry-recovery tests: one record per batch so
/// the first observation is flushed immediately, a long flush interval so the
/// retry cadence is the only thing under test, and a request timeout that
/// never fires on a loopback response.
fn recovery_stream_config(endpoint: &str) -> crate::export::otel::stream::OtelStreamConfig {
    crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse(endpoint).expect("endpoint"),
        max_buffered_records: 1,
        delivery: crate::export::otel::stream::OtelDeliveryPolicy {
            max_batch_records: 1,
            flush_interval_ns: RECOVERY_FLUSH_INTERVAL_NS,
            request_timeout_ns: RECOVERY_REQUEST_TIMEOUT_NS,
        },
    }
}

/// Drive the full retry budget against a collector that answers every attempt
/// with a retryable `503`. Returns the virtual time at which the budget was
/// exhausted.
///
/// Every advance is gated on the service having registered the backoff it is
/// about to be woken from, so the test cannot advance virtual time into a
/// window where the response is still in flight.
async fn drive_retry_budget_to_exhaustion<T>(
    clock: &Rc<RecordingClock>,
    registrations: &mut tokio::sync::mpsc::UnboundedReceiver<i64>,
    service: &mut tokio::task::JoinHandle<T>,
) -> i64 {
    let mut elapsed_ns = 0_i64;
    for backoff_ns in [200_i64, 400, 800, 1600, 3200] {
        let delay_ns = backoff_ns * 1_000_000;
        await_clock_deadline(clock, registrations, service, elapsed_ns + delay_ns).await;
        elapsed_ns += delay_ns;
        clock.advance_to(elapsed_ns);
    }
    // The sixth attempt spends the last retry slot and is the one that
    // exhausts the budget. The exhausted batch leaves the accumulator dirty, so
    // the service parks on the flush interval rather than ending.
    await_clock_deadline(
        clock,
        registrations,
        service,
        elapsed_ns + RECOVERY_FLUSH_INTERVAL_NS,
    )
    .await;
    elapsed_ns
}

/// An exhausted retry budget must not be a data loss. The observations stay in
/// the cumulative accumulator, and once the collector recovers the next
/// scheduled attempt delivers them — with no further input event to trigger it.
#[test]
fn retry_budget_exhaustion_resumes_delivery_after_collector_recovers() {
    // Six failed attempts spend the whole budget; the seventh succeeds.
    let (endpoint, mut served, bodies) = spawn_recovering_server(6);
    let config = recovery_stream_config(&endpoint);
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );

    let (clock, mut registrations) = RecordingClock::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    let outcome = local.block_on(&runtime, async {
        let mut task = tokio::task::spawn_local(
            service.run(clock.clone() as Rc<dyn aiperf_core::clock::Clock>),
        );
        let exhausted_at_ns =
            drive_retry_budget_to_exhaustion(&clock, &mut registrations, &mut task).await;
        assert!(
            !task.is_finished(),
            "an exhausted retry budget must not end live OTLP streaming"
        );

        // No additional record is emitted. Only the flush interval elapses,
        // which is what must schedule the next cumulative attempt.
        clock.advance_to(exhausted_at_ns + RECOVERY_FLUSH_INTERVAL_NS);
        await_served(&clock, &mut served, &mut task, 7).await;

        control.force_seal(None);
        control.release_after_report_commit();
        task.await.expect("native OTLP service task")
    });

    assert!(
        outcome.permanently_failed_batches >= 1,
        "the exhausted batch must still be accounted: {outcome:?}"
    );
    assert!(
        outcome.delivered_batches >= 1,
        "a recovered collector must receive the retained observations: {outcome:?}"
    );

    // The resumed snapshot is the real payload, not an empty acknowledgement.
    let body = bodies
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("recovered collector receives the retained snapshot");
    let decoded = ExportMetricsServiceRequest::decode(body.as_slice()).expect("decode request");
    assert!(
        !decoded.resource_metrics.is_empty(),
        "the resumed snapshot must carry resource metrics"
    );
    assert!(
        decoded
            .resource_metrics
            .iter()
            .flat_map(|resource| &resource.scope_metrics)
            .any(|scope| !scope.metrics.is_empty()),
        "the resumed snapshot must carry the retained observations"
    );
}

/// The final flush after report commit must deliver the retained observations
/// even when the retry budget was exhausted and no later record arrived to
/// schedule another snapshot. A shutdown path that clears the scheduling
/// state would skip that flush.
#[test]
fn retry_budget_exhaustion_still_delivers_the_final_flush() {
    let (endpoint, mut served, bodies) = spawn_recovering_server(6);
    let config = recovery_stream_config(&endpoint);
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );

    let (clock, mut registrations) = RecordingClock::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    let outcome = local.block_on(&runtime, async {
        let mut task = tokio::task::spawn_local(
            service.run(clock.clone() as Rc<dyn aiperf_core::clock::Clock>),
        );
        let _ = drive_retry_budget_to_exhaustion(&clock, &mut registrations, &mut task).await;
        assert!(
            !task.is_finished(),
            "an exhausted retry budget must not end live OTLP streaming"
        );

        // Shutdown arrives before the flush interval elapses. The dirty
        // accumulator alone must authorize the final cumulative attempt.
        control.force_seal(None);
        control.release_after_report_commit();
        let joined = await_served_expecting_completion(&clock, &mut served, &mut task, 7).await;
        match joined {
            Some(outcome) => outcome,
            None => task.await.expect("native OTLP service task"),
        }
    });

    assert!(
        outcome.permanently_failed_batches >= 1,
        "the exhausted batch must still be accounted: {outcome:?}"
    );
    assert_eq!(
        outcome.delivered_batches, 1,
        "the final flush must deliver the retained observations: {outcome:?}"
    );
    assert_eq!(
        outcome.abandoned_before_release, 0,
        "a released final flush is not an abandonment: {outcome:?}"
    );
    let body = bodies
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("collector receives the final snapshot");
    let decoded = ExportMetricsServiceRequest::decode(body.as_slice()).expect("decode request");
    assert!(
        decoded
            .resource_metrics
            .iter()
            .flat_map(|resource| &resource.scope_metrics)
            .any(|scope| !scope.metrics.is_empty()),
        "the final snapshot must carry the retained observations"
    );
}

/// A service that finishes after consuming the final response is not premature
/// termination, even while the collector still holds its acknowledgement.
///
/// The collector writes the seventh response and then blocks before publishing
/// its acknowledgement. The service reads the success and completes, so the
/// acknowledgement wait is still pending when the service ends. That is a valid
/// run — the response was consumed, and the acknowledgement is published only
/// afterwards — so the wait must accept the clean completion instead of
/// reporting the service as prematurely terminated.
#[test]
fn final_flush_completion_is_accepted_while_the_acknowledgement_is_held() {
    let AckHeldServer {
        endpoint,
        mut served,
        bodies,
        written,
        release,
    } = spawn_ack_held_server(6);
    let config = recovery_stream_config(&endpoint);
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );

    let (clock, mut registrations) = RecordingClock::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    let outcome = local.block_on(&runtime, async {
        let mut task = tokio::task::spawn_local(
            service.run(clock.clone() as Rc<dyn aiperf_core::clock::Clock>),
        );
        let _ = drive_retry_budget_to_exhaustion(&clock, &mut registrations, &mut task).await;
        control.force_seal(None);
        control.release_after_report_commit();

        // The collector writes the seventh response and holds its
        // acknowledgement, so this wait races a clean service completion
        // against an acknowledgement that has not been published yet.
        let joined = await_served_expecting_completion(&clock, &mut served, &mut task, 7).await;
        written
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("the collector wrote the final response before the hold");
        let _ = release.send(());
        match joined {
            Some(outcome) => outcome,
            None => task.await.expect("native OTLP service task"),
        }
    });

    assert_eq!(
        outcome.delivered_batches, 1,
        "the final flush must deliver the retained observations: {outcome:?}"
    );
    assert_eq!(
        outcome.abandoned_before_release, 0,
        "a released final flush is not an abandonment: {outcome:?}"
    );
    let body = bodies
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("collector receives the final snapshot");
    let decoded = ExportMetricsServiceRequest::decode(body.as_slice()).expect("decode request");
    assert!(
        decoded
            .resource_metrics
            .iter()
            .flat_map(|resource| &resource.scope_metrics)
            .any(|scope| !scope.metrics.is_empty()),
        "the final snapshot must carry the retained observations"
    );
}

/// A yield budget cannot establish that the collector's response has been
/// processed. The collector answers on its own thread, so it can be descheduled
/// between counting the request and writing the response for longer than any
/// yield budget lasts; advancing virtual time in that window shifts the backoff
/// the service registers afterwards, which fails a correct service.
///
/// This holds the response back deterministically to prove both halves of the
/// barrier. Before the release, the service is parked on its request timeout and
/// the barrier must still be pending. After the release, the barrier resumes and
/// the backoff it was waiting for is asserted independently of the helper, so a
/// barrier that returned without waiting cannot pass this test.
#[test]
fn clock_deadline_barrier_observes_the_registered_backoff() {
    let (endpoint, seen, release) = spawn_gated_503_server();
    let config = recovery_stream_config(&endpoint);
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );

    let (clock, mut registrations) = RecordingClock::new();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    let outcome = local.block_on(&runtime, async {
        let mut task = tokio::task::spawn_local(
            service.run(clock.clone() as Rc<dyn aiperf_core::clock::Clock>),
        );
        // The collector has read the request and counted it, but has not
        // answered it, so the service is parked on its request timeout.
        await_clock_deadline(
            &clock,
            &mut registrations,
            &mut task,
            RECOVERY_REQUEST_TIMEOUT_NS,
        )
        .await;
        assert_eq!(
            clock.next_event_time(),
            Some(RECOVERY_REQUEST_TIMEOUT_NS),
            "the service must be parked on its request timeout while the response is held"
        );

        // The barrier must still be pending: no retry backoff can be registered
        // before the service has processed the response.
        match registrations.try_recv() {
            Err(tokio::sync::mpsc::error::TryRecvError::Empty) => {}
            Err(tokio::sync::mpsc::error::TryRecvError::Disconnected) => {
                panic!("the service dropped its clock while the response was held")
            }
            Ok(deadline_ns) => panic!(
                "the barrier must not observe a backoff the service has not registered: \
                 {deadline_ns} ns"
            ),
        }
        assert_ne!(clock.next_event_time(), Some(200_000_000));

        release.send(()).expect("collector released");
        // The barrier waits for the backoff the service registers from the
        // pre-advance virtual time, so the advance below cannot shift it.
        await_clock_deadline(&clock, &mut registrations, &mut task, 200_000_000).await;
        // Asserted independently of the helper: a barrier that returned without
        // waiting would leave the service still reading the response here.
        assert_eq!(
            clock.next_event_time(),
            Some(200_000_000),
            "the barrier must return only once the 200 ms backoff is registered"
        );
        assert_eq!(
            seen.load(Ordering::SeqCst),
            1,
            "the collector must have answered exactly the held request"
        );

        // Bound the shutdown budget so the retry loop terminates promptly
        // instead of spending the rest of the backoff chain.
        control.force_seal(Some(200_000_000));
        clock.advance_to(200_000_000);
        task.await.expect("native OTLP service task")
    });

    assert!(
        outcome.permanently_failed_batches >= 1,
        "the bounded budget must account the batch: {outcome:?}"
    );
}

/// A collector that accepts the connection, sends response headers, and then
/// stalls mid-body must still be bounded by `request_timeout_ns`:
/// the request-timeout race wraps the whole delivery trial, not merely the
/// wait for a response to begin, so a body stall is caught by the same
/// scheduled deadline as a connect stall.
#[test]
fn response_body_read_timeout_is_retried_distinctly_from_connect_timeout() {
    let (endpoint, server, stalled) =
        stalled_server(b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\npartial-body");
    let config = crate::export::otel::stream::OtelStreamConfig {
        run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        endpoint: url::Url::parse(&endpoint).expect("endpoint"),
        max_buffered_records: 1,
        delivery: crate::export::otel::stream::OtelDeliveryPolicy {
            max_batch_records: 1,
            flush_interval_ns: 60_000_000_000,
            request_timeout_ns: 10_000_000_000,
        },
    };
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, _control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(config, anchor, 0, 1)
            .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );

    let clock = Rc::new(aiperf_core::clock::SimClock::new());

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async {
        let _server = tokio::task::spawn_local(server);
        let _task = tokio::task::spawn_local(
            service.run(clock.clone() as Rc<dyn aiperf_core::clock::Clock>),
        );
        stalled
            .await
            .expect("collector reached the stalled response");
        assert_eq!(
            clock.next_event_time(),
            Some(10_000_000_000),
            "request timeout must be scheduled while stalled mid-body-read, \
             not only while awaiting a response start"
        );
    });
}

/// A chunked (no `Content-Length`) response whose accumulated body bytes
/// cross the 64 KiB cap partway through streaming must be rejected at the
/// cap, not buffered past it — distinct from the declared
/// `Content-Length`-oversized case below, which rejects from the header
/// alone before any body byte is read.
#[test]
fn chunked_response_crossing_64kib_mid_stream_aborts_body_and_connection() {
    let endpoint = spawn_chunked_response_over_cap_server();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let (result, is_connected) = runtime.block_on(async {
        let endpoint = url::Url::parse(&endpoint).expect("endpoint");
        let mut client = crate::export::otel::OtelHttpClient::new(endpoint).expect("client");
        let result = client.send(vec![1]).await;
        (result, client.is_connected())
    });
    let error = match result {
        Ok(_) => panic!("a chunked body crossing the 64 KiB cap must be rejected"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("exceeds"),
        "unexpected error: {error}"
    );
    assert!(
        !is_connected,
        "the response stream was abandoned mid-body, so the pooled connection \
         sender must be dropped rather than reused by the next request"
    );
}

/// A declared `Content-Length` above the 64 KiB cap is rejected from the
/// header alone, before any body byte is read.
#[test]
fn declared_content_length_exceeding_64kib_is_rejected_before_reading_body() {
    let endpoint = spawn_declared_oversized_content_length_server();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let result = runtime.block_on(async {
        let endpoint = url::Url::parse(&endpoint).expect("endpoint");
        let mut client = crate::export::otel::OtelHttpClient::new(endpoint).expect("client");
        client.send(vec![1]).await
    });
    let error = match result {
        Ok(_) => panic!("a declared Content-Length above the 64 KiB cap must be rejected"),
        Err(error) => error,
    };
    assert!(
        error.to_string().contains("exceeds"),
        "unexpected error: {error}"
    );
}

/// One coordinator phase snapshot carrying every configured expectation, so
/// the timing-attribute tests below can observe each expected-* dimension.
fn timing_snapshot_with_expectations() -> crate::export::otel::stream::LivePhaseSnapshot {
    crate::export::otel::stream::LivePhaseSnapshot {
        phase_index: 0,
        phase_id: "profiling".to_string(),
        phase_kind: "profiling".to_string(),
        expected_requests: Some(100),
        expected_sessions: Some(7),
        expected_duration_seconds: Some(30.5),
        observed_at_ns: 100,
        start_ns: Some(0),
        requests_sent: 1,
        requests_completed: 0,
        requests_cancelled: 0,
        request_errors: 0,
        sessions_sent: 0,
        sessions_completed: 0,
        sessions_cancelled: 0,
        session_turns: 0,
        in_flight_requests: 1,
        in_flight_sessions: 0,
        timeout_triggered: false,
        grace_timeout_triggered: false,
        was_cancelled: false,
    }
}

/// Prepare a one-producer service whose lane holds a record and a phase event.
fn service_with_record_and_phase() -> crate::export::otel::stream::OtelStreamService {
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (mut service, _control, producers) =
        crate::export::otel::stream::OtelStreamService::prepare(
            crate::export::otel::stream::OtelStreamConfig {
                run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
                endpoint: url::Url::parse("http://collector.test/v1/metrics").expect("endpoint"),
                max_buffered_records: 4,
                delivery: Default::default(),
            },
            anchor,
            0,
            1,
        )
        .expect("service");
    assert_eq!(
        producers[0].emit_record(aiperf_core::model::metrics::RecordIngest::minimal(
            0,
            1,
            aiperf_core::model::metrics::Phase::Profiling,
        )),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    assert_eq!(
        producers[0].emit_phase(timing_snapshot_with_expectations()),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    let _aggregated = service.aggregate_pending();
    service
}

/// The Python oracle attributes every `aiperf.timing.*` point with the coarse
/// `aiperf.benchmark_phase` role and the three `expected` dimensions under the
/// keys below (`build_timing_attributes`). Native adds `aiperf.phase.*` but
/// must keep the oracle keys, with the oracle value types, so dashboards that
/// join on them keep working.
#[test]
fn timing_points_carry_the_python_benchmark_phase_and_expected_aliases() {
    let service = service_with_record_and_phase();
    let metrics = service.snapshot_metrics(100).expect("metrics");
    let sent = metrics
        .iter()
        .find(|metric| metric.name == "aiperf.timing.requests.sent")
        .expect("requests-sent metric");
    let crate::export::otel::proto::metric::Data::Sum(sum) = sent.data.as_ref().expect("sum data")
    else {
        panic!("expected sum metric");
    };
    let attributes = &sum.data_points[0].attributes;
    let value = |key: &str| {
        attributes
            .iter()
            .find(|attribute| attribute.key == key)
            .and_then(|attribute| attribute.value.as_ref())
            .and_then(|value| value.value.as_ref())
            .unwrap_or_else(|| {
                let keys: Vec<_> = attributes.iter().map(|a| a.key.as_str()).collect();
                panic!("timing point lacks Python attribute {key}; present keys: {keys:?}")
            })
    };
    assert!(matches!(
        value("aiperf.benchmark_phase"),
        crate::export::otel::proto::any_value::Value::StringValue(role) if role == "profiling"
    ));
    assert!(matches!(
        value("aiperf.total_expected_requests"),
        crate::export::otel::proto::any_value::Value::IntValue(100)
    ));
    assert!(matches!(
        value("aiperf.expected_num_sessions"),
        crate::export::otel::proto::any_value::Value::IntValue(7)
    ));
    assert!(matches!(
        value("aiperf.expected_duration_sec"),
        crate::export::otel::proto::any_value::Value::DoubleValue(seconds) if *seconds == 30.5
    ));
    // The native identity keys stay alongside the oracle aliases.
    assert!(matches!(
        value("aiperf.phase.id"),
        crate::export::otel::proto::any_value::Value::StringValue(id) if id == "profiling"
    ));
}

/// Independently decode the delivered body, not the sink's in-memory messages.
#[test]
fn delivered_descriptions_and_input_sequence_length_are_pinned() {
    let (endpoint, rx) = spawn_capture_server();
    let (service, control, producers) = crate::export::otel::stream::OtelStreamService::prepare(
        crate::export::otel::stream::OtelStreamConfig {
            endpoint: url::Url::parse(&endpoint).expect("endpoint"),
            max_buffered_records: 4,
            delivery: Default::default(),
            run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
        },
        aiperf_core::clock::UtcMonotonicAnchor::new(1_700_000_000_000_000_000, 0, 0)
            .expect("anchor"),
        0,
        1,
    )
    .expect("service");
    let mut record = aiperf_core::model::metrics::RecordIngest::minimal(
        100_000_000,
        900_000_000,
        aiperf_core::model::metrics::Phase::Profiling,
    );
    record.set_token_arrivals(&[200_000_000, 400_000_000, 900_000_000]);
    record.tokens.input = Some(5);
    record.tokens.output = Some(7);
    record.credit_drop_ns = Some(50_000_000);
    assert_eq!(
        producers[0].emit_record(record),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    assert_eq!(
        producers[0].emit_phase(timing_snapshot_with_expectations()),
        crate::export::otel::stream::EmitDisposition::Accepted
    );
    control.force_seal(None);
    control.release_after_report_commit();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime");
    let outcome =
        tokio::task::LocalSet::new().block_on(&runtime, service.run(Rc::new(PendingClock)));
    assert_eq!(outcome.delivered_batches, 1);
    let body = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("raw collector body");
    let decoded = ExportMetricsServiceRequest::decode(body.as_slice()).expect("OTLP body");
    let metrics: Vec<_> = decoded
        .resource_metrics
        .iter()
        .flat_map(|resource| &resource.scope_metrics)
        .flat_map(|scope| &scope.metrics)
        .collect();
    let descriptions: BTreeMap<_, _> = metrics
        .iter()
        .map(|metric| (metric.name.as_str(), metric.description.as_str()))
        .collect();
    for name in [
        "gen_ai.client.operation.duration",
        "gen_ai.client.operation.time_to_first_chunk",
        "gen_ai.client.operation.time_per_output_chunk",
        "gen_ai.client.token.usage",
    ] {
        assert_eq!(
            descriptions.get(name).copied(),
            Some(format!("GenAI semconv metric: {name}").as_str())
        );
    }
    assert_eq!(
        descriptions.get("aiperf.credit_drop_latency").copied(),
        Some("AIPerf streaming metric: credit_drop_latency")
    );
    for (name, field, kind) in [
        ("requests.sent", "requests_sent", "counter"),
        ("requests.completed", "requests_completed", "counter"),
        ("requests.cancelled", "requests_cancelled", "counter"),
        ("requests.errors", "request_errors", "counter"),
        ("sessions.sent", "sent_sessions", "counter"),
        ("sessions.completed", "completed_sessions", "counter"),
        ("sessions.cancelled", "cancelled_sessions", "counter"),
        ("sessions.turns_total", "total_session_turns", "counter"),
        ("requests.in_flight", "in_flight_requests", "gauge metric"),
        ("sessions.in_flight", "in_flight_sessions", "gauge metric"),
        (
            "phase.timeout_triggered",
            "timeout_triggered",
            "gauge metric",
        ),
        (
            "phase.grace_timeout_triggered",
            "grace_period_timeout_triggered",
            "gauge metric",
        ),
        ("phase.was_cancelled", "was_cancelled", "gauge metric"),
        ("phase.elapsed_sec", "requests_elapsed_time", "gauge metric"),
    ] {
        assert_eq!(
            descriptions
                .get(format!("aiperf.timing.{name}").as_str())
                .copied(),
            Some(format!("AIPerf timing {kind}: {field}").as_str())
        );
    }
    assert!(
        descriptions
            .values()
            .all(|description| !description.is_empty())
    );
    let token_metric = metrics
        .iter()
        .find(|metric| metric.name == "gen_ai.client.token.usage")
        .expect("token usage");
    let Some(metric::Data::Histogram(tokens)) = token_metric.data.as_ref() else {
        panic!("token usage must be a histogram");
    };
    let input = tokens
        .data_points
        .iter()
        .find(|point| {
            point.attributes.iter().any(|attribute| {
                attribute.key == "gen_ai.token.type"
                    && matches!(
                        attribute.value.as_ref().and_then(|value| value.value.as_ref()),
                        Some(any_value::Value::StringValue(value)) if value == "input"
                    )
            })
        })
        .expect("native input_sequence_length must project to GenAI input usage");
    assert_eq!(input.count, 1);
    assert_eq!(input.sum, Some(5.0));
    assert_eq!(input.bucket_counts.iter().sum::<u64>(), 1);
    eprintln!("OTLP collector descriptions: {descriptions:#?}");
    eprintln!("OTLP collector input-token histogram: {input:?}");
}

/// Every populated instrument family carries its authored description.
#[test]
fn every_emitted_metric_carries_a_nonempty_description() {
    let service = service_with_record_and_phase();
    let metrics = service.snapshot_metrics(100).expect("metrics");
    let empty: Vec<_> = metrics
        .iter()
        .filter(|metric| metric.description.is_empty())
        .map(|metric| metric.name.as_str())
        .collect();
    assert!(
        empty.is_empty(),
        "metrics with an empty OTLP description: {empty:?}"
    );
    let description = |name: &str| {
        metrics
            .iter()
            .find(|metric| metric.name == name)
            .unwrap_or_else(|| panic!("missing metric {name}"))
            .description
            .as_str()
    };
    assert_eq!(
        description("gen_ai.client.operation.duration"),
        "GenAI semconv metric: gen_ai.client.operation.duration"
    );
    assert_eq!(
        description("aiperf.timing.requests.sent"),
        "AIPerf timing counter: requests_sent"
    );
    assert_eq!(
        description("aiperf.timing.requests.in_flight"),
        "AIPerf timing gauge metric: in_flight_requests"
    );
}

/// Native metrics-specific headers replace the general headers on the wire.
/// This does not establish parity with an uninspected Python SDK dependency.
#[test]
fn native_otel_metrics_specific_headers_take_precedence_over_general_headers() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
    let port = listener.local_addr().expect("listener address").port();
    let endpoint =
        url::Url::parse(&format!("http://127.0.0.1:{port}/v1/metrics")).expect("endpoint");
    let (tx, rx) = mpsc::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept collector request");
        let mut buffer = Vec::new();
        let mut chunk = [0u8; 4096];
        let header_end = loop {
            if let Some(position) = find_subslice(&buffer, b"\r\n\r\n") {
                break position + 4;
            }
            let count = stream.read(&mut chunk).expect("read headers");
            assert_ne!(count, 0, "client closed before sending headers");
            buffer.extend_from_slice(&chunk[..count]);
        };
        let content_length = parse_content_length(&buffer[..header_end]);
        while buffer.len() < header_end + content_length {
            let count = stream.read(&mut chunk).expect("read request body");
            assert_ne!(count, 0, "client closed before sending protobuf");
            buffer.extend_from_slice(&chunk[..count]);
        }
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
            .expect("collector response");
        tx.send(String::from_utf8_lossy(&buffer[..header_end]).into_owned())
            .expect("capture headers");
    });

    let output = Command::new(std::env::current_exe().expect("test executable"))
        .arg("--exact")
        .arg("export::otel::tests::native_otel_env_headers_child")
        .env("AIPERF_TEST_OTEL_COLLECTOR_URL", endpoint.as_str())
        .env(
            "OTEL_EXPORTER_OTLP_HEADERS",
            "Authorization=Bearer%20general",
        )
        .env(
            "OTEL_EXPORTER_OTLP_METRICS_HEADERS",
            "Authorization=Bearer%20metrics",
        )
        .output()
        .expect("run isolated exporter environment test");
    assert!(
        output.status.success(),
        "process-env client failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let headers = rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("collector request headers")
        .to_ascii_lowercase();
    assert!(
        headers.contains("authorization: bearer metrics\r\n"),
        "OTEL_EXPORTER_OTLP_METRICS_HEADERS must win; request headers: {headers}"
    );
    assert!(
        !headers.contains("bearer general"),
        "the general credential must not be sent when a metrics-specific one is set: {headers}"
    );
}

/// TLS policy must never be silently replaced by the native fixed trust policy.
#[test]
fn unsupported_otel_tls_environment_fails_before_connecting() {
    const VARIABLES: &[&str] = &[
        "OTEL_EXPORTER_OTLP_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_METRICS_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_CLIENT_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_METRICS_CLIENT_CERTIFICATE",
        "OTEL_EXPORTER_OTLP_CLIENT_KEY",
        "OTEL_EXPORTER_OTLP_METRICS_CLIENT_KEY",
        "OTEL_EXPORTER_OTLP_INSECURE",
        "OTEL_EXPORTER_OTLP_METRICS_INSECURE",
    ];
    for &variable in VARIABLES {
        let mut environment: Vec<_> = VARIABLES.iter().map(|&key| (key, None)).collect();
        environment.extend([
            ("OTEL_EXPORTER_OTLP_HEADERS", None),
            ("OTEL_EXPORTER_OTLP_METRICS_HEADERS", None),
            ("AIPERF_TEST_OTEL_TLS_VARIABLE", Some(variable)),
            (variable, Some("sensitive-test-value")),
        ]);
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::unsupported_otel_tls_environment_fails_before_connecting"
            ),
            &environment,
        ) {
            continue;
        }
        if std::env::var("AIPERF_TEST_OTEL_TLS_VARIABLE").as_deref() != Ok(variable) {
            continue;
        }
        for endpoint in [
            "http://127.0.0.1:1/v1/metrics",
            "https://127.0.0.1:1/v1/metrics",
        ] {
            let result = crate::export::otel::stream::OtelStreamService::prepare(
                crate::export::otel::stream::OtelStreamConfig {
                    endpoint: url::Url::parse(endpoint).expect("URL"),
                    max_buffered_records: 1,
                    delivery: Default::default(),
                    run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(
                    ),
                },
                aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor"),
                0,
                1,
            );
            let error = match result {
                Ok(_) => panic!("{variable} must not be silently ignored"),
                Err(error) => error.to_string(),
            };
            assert!(
                error.contains(variable),
                "diagnostic must name the unsupported setting: {error}"
            );
            assert!(
                !error.contains("sensitive-test-value"),
                "TLS configuration values must not leak"
            );
        }
    }
}

/// Service with one lane wide enough for every phase snapshot a test emits.
fn phase_only_service() -> (
    crate::export::otel::stream::OtelStreamService,
    crate::export::otel::stream::OtelStreamControl,
    Vec<crate::export::otel::stream::OtelProducer<crate::export::otel::stream::LiveStreamEvent>>,
) {
    let anchor = aiperf_core::clock::UtcMonotonicAnchor::new(1_000, 0, 0).expect("anchor");
    let (service, control, producers) = crate::export::otel::stream::OtelStreamService::prepare(
        crate::export::otel::stream::OtelStreamConfig {
            run_capabilities: aiperf_core::model::metrics::capabilities::Capabilities::all(),
            endpoint: url::Url::parse("http://collector.test/v1/metrics").expect("endpoint"),
            max_buffered_records: 16,
            delivery: Default::default(),
        },
        anchor,
        0,
        1,
    )
    .expect("service");
    (service, control, producers)
}

/// Every `(attributes, integer value)` point of one OTLP `Sum` metric.
fn int_sum_points(
    metrics: &[crate::export::otel::proto::Metric],
    name: &str,
) -> Vec<(Vec<crate::export::otel::proto::KeyValue>, i64)> {
    metrics
        .iter()
        .filter(|metric| metric.name == name)
        .flat_map(|metric| match metric.data.as_ref() {
            Some(crate::export::otel::proto::metric::Data::Sum(sum)) => sum
                .data_points
                .iter()
                .map(|point| match point.value {
                    Some(crate::export::otel::proto::number_data_point::Value::AsInt(value)) => {
                        (point.attributes.clone(), value)
                    }
                    ref other => panic!("{name} point must carry an integer value, got {other:?}"),
                })
                .collect::<Vec<_>>(),
            other => panic!("{name} must be a Sum, got {other:?}"),
        })
        .collect()
}

fn int_attribute(attributes: &[crate::export::otel::proto::KeyValue], key: &str) -> Option<i64> {
    attributes
        .iter()
        .find_map(|attribute| match &attribute.value {
            Some(crate::export::otel::proto::AnyValue {
                value: Some(crate::export::otel::proto::any_value::Value::IntValue(value)),
            }) if attribute.key == key => Some(*value),
            _ => None,
        })
}

fn string_attribute<'a>(
    attributes: &'a [crate::export::otel::proto::KeyValue],
    key: &str,
) -> Option<&'a str> {
    attributes
        .iter()
        .find_map(|attribute| match &attribute.value {
            Some(crate::export::otel::proto::AnyValue {
                value: Some(crate::export::otel::proto::any_value::Value::StringValue(value)),
            }) if attribute.key == key => Some(value.as_str()),
            _ => None,
        })
}

/// Two `kind: profiling` phases are the oracle's one `(profiling, metric)`
/// series, which it feeds with deltas (and drops the first reading of the
/// second phase when its counter "resets"). Native keeps one series per phase,
/// an intentional refinement, so the contract that makes it truthful is:
///
/// - the per-phase series stay distinct (`aiperf.phase.index`/`.id`),
/// - every point also carries the oracle's coarse `aiperf.benchmark_phase`, so
///   a consumer grouping by it recovers the oracle's grouping, and
/// - summing the latest cumulative value of those series is the exact total
///   (10 + 7), with no reset loss and no double counting.
#[test]
fn repeated_phase_kind_keeps_distinct_series_that_sum_to_the_true_total() {
    let (mut service, _control, producers) = phase_only_service();
    for (index, id, sent) in [(0usize, "profiling-a", 10u64), (1, "profiling-b", 7)] {
        let snapshot = crate::export::otel::stream::LivePhaseSnapshot {
            phase_index: index,
            phase_id: id.to_string(),
            requests_sent: sent,
            observed_at_ns: 100 + index as i64,
            ..timing_snapshot_with_expectations()
        };
        assert_eq!(
            producers[0].emit_phase(snapshot),
            crate::export::otel::stream::EmitDisposition::Accepted
        );
    }
    let _aggregated = service.aggregate_pending();
    let metrics = service.snapshot_metrics(200).expect("metrics");
    let points = int_sum_points(&metrics, "aiperf.timing.requests.sent");

    assert_eq!(points.len(), 2, "one series per phase instance: {points:?}");
    let mut identities: Vec<_> = points
        .iter()
        .map(|(attributes, _)| int_attribute(attributes, "aiperf.phase.index"))
        .collect();
    identities.sort();
    assert_eq!(identities, [Some(0), Some(1)]);
    for (attributes, _) in &points {
        assert_eq!(
            string_attribute(attributes, "aiperf.benchmark_phase"),
            Some("profiling"),
            "each phase series must carry the oracle's coarse grouping key: {attributes:?}"
        );
    }
    assert_eq!(
        points.iter().map(|(_, value)| value).sum::<i64>(),
        17,
        "the per-phase cumulative values must aggregate to the true request total"
    );
}

/// The oracle never lets a monotonic timing counter go backwards: a smaller
/// reading is a "reset", logged and skipped so the exported cumulative value is
/// not double counted. A cumulative OTLP `Sum` that decreases is read by
/// collectors as a restart, so a regressing snapshot for one phase series must
/// leave its value at the previous high-water mark.
#[test]
fn phase_counter_regression_never_decreases_the_cumulative_sum() {
    let (mut service, _control, producers) = phase_only_service();
    for (sent, observed_at_ns) in [(10u64, 100i64), (4, 200)] {
        let snapshot = crate::export::otel::stream::LivePhaseSnapshot {
            requests_sent: sent,
            observed_at_ns,
            ..timing_snapshot_with_expectations()
        };
        assert_eq!(
            producers[0].emit_phase(snapshot),
            crate::export::otel::stream::EmitDisposition::Accepted
        );
    }
    let _aggregated = service.aggregate_pending();
    let metrics = service.snapshot_metrics(300).expect("metrics");
    let points = int_sum_points(&metrics, "aiperf.timing.requests.sent");

    assert_eq!(points.len(), 1, "one phase, one series: {points:?}");
    assert_eq!(
        points[0].1, 10,
        "a regressing counter snapshot must not lower the monotonic Sum"
    );
}

/// Expectations (`expected_requests`, ...) are attributes of a phase series,
/// never part of its identity: a snapshot that learns a cap after an earlier
/// one did not know it is the same phase, and splitting it would leave the stale
/// series beside the fresh one so any sum over the phase counts it twice.
#[test]
fn phase_series_identity_ignores_expectations_that_appear_later() {
    let (mut service, _control, producers) = phase_only_service();
    let unknown = crate::export::otel::stream::LivePhaseSnapshot {
        expected_requests: None,
        expected_sessions: None,
        expected_duration_seconds: None,
        requests_sent: 3,
        observed_at_ns: 100,
        ..timing_snapshot_with_expectations()
    };
    let known = crate::export::otel::stream::LivePhaseSnapshot {
        requests_sent: 5,
        observed_at_ns: 200,
        ..timing_snapshot_with_expectations()
    };
    for snapshot in [unknown, known] {
        assert_eq!(
            producers[0].emit_phase(snapshot),
            crate::export::otel::stream::EmitDisposition::Accepted
        );
    }
    let _aggregated = service.aggregate_pending();
    let metrics = service.snapshot_metrics(300).expect("metrics");
    let points = int_sum_points(&metrics, "aiperf.timing.requests.sent");

    assert_eq!(
        points.len(),
        1,
        "the same phase must be one series however its expectations were learned: {points:?}"
    );
    assert_eq!(points[0].1, 5);
}
