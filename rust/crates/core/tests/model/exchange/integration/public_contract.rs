// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public contract of the exchange vocabulary package.
//!
//! The only workspace crates imported here are `aiperf_core::model::exchange` and
//! `aiperf_core::clock`; never `aiperf_engine::runtime`. The test crate
//! declares no dependency on `aiperf-engine`, so a regression that pulls a
//! runtime type back into the boundary fails this file at compile time rather
//! than at review time.
//!
//! Each vocabulary package's contract test lives
//! with the package and compiles without any implementation crate.

use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RunOutcome;
use aiperf_core::model::exchange::dispatch::Dispatchable;
use aiperf_core::model::exchange::dispatch::ObservedTokenKind;
use aiperf_core::model::exchange::dispatch::ObservedUsage;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::dispatch::RequestSink;
use aiperf_core::model::exchange::endpoint::Handle;
use aiperf_core::model::exchange::endpoint::Overrides;
use aiperf_core::model::exchange::endpoint::PreparedWsMessage;
use aiperf_core::model::exchange::endpoint::PreparedWsMessageRole;
use aiperf_core::model::exchange::endpoint::PreparedWsOpcode;
use aiperf_core::model::exchange::endpoint::PreparedWsOperation;
use aiperf_core::model::exchange::endpoint::SegmentReader;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::SseMessage;
use aiperf_core::model::exchange::measure::TextResponse;
use bytes::Bytes;
use uuid::Uuid;

/// A plugin-authored clock that needs no runtime crate.
struct FakeClock {
    now_ns: RefCell<i64>,
}

impl Clock for FakeClock {
    fn now_ns(&self) -> i64 {
        *self.now_ns.borrow()
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        *self.now_ns.borrow_mut() += duration_ns.max(0);
        Box::pin(std::future::ready(()))
    }

    fn is_virtual(&self) -> bool {
        true
    }

    fn drive(self: Rc<Self>, _body: Pin<Box<dyn Future<Output = ()> + '_>>) -> RunOutcome {
        RunOutcome { deadlocked: false }
    }
}

struct TinyRequest {
    uuid: Uuid,
}

impl Dispatchable for TinyRequest {
    fn uuid(&self) -> Uuid {
        self.uuid
    }
    fn input_length(&self) -> usize {
        3
    }
    fn max_output_tokens(&self) -> usize {
        2
    }
}

/// Worker-local observer state, exactly the `Rc<RefCell<_>>` shape the
/// thread-per-core workers use. `Rc` is neither `Send` nor `Sync`, which is
/// what `assert_observer_needs_no_thread_bounds` below relies on.
#[derive(Default)]
struct CountingObserver {
    tokens: Rc<RefCell<Vec<i64>>>,
    terminal: Rc<RefCell<Option<ReplayTerminalStatus>>>,
}

/// Compile-time proof that `RequestObserver` requires neither `Send` nor `Sync`.
///
/// The production edit that makes this fail: change `pub trait RequestObserver {`
/// in `aiperf_core::model::exchange::dispatch` to `pub trait RequestObserver: Send {` (or
/// `: Sync`, or both). `CountingObserver` holds `Rc<RefCell<_>>`, which
/// satisfies neither auto trait, so the instantiation in
/// `the_dispatch_seam_is_worker_local` stops compiling with "`Rc<...>` cannot be
/// sent between threads safely".
///
/// This matters because a `Send` bound on the observer would forbid the
/// per-worker `Rc<RefCell<_>>` accumulation the hot path depends on, forcing a
/// per-token mutex.
fn assert_observer_needs_no_thread_bounds<T: RequestObserver>() {}

impl RequestObserver for CountingObserver {
    fn on_arrival(&self, _uuid: Uuid, _arrival_ns: i64, _input: usize, _requested: usize) {}
    fn on_admit(&self, _uuid: Uuid, _admit_ns: i64, _reused: usize) {}
    fn on_token(&self, _uuid: Uuid, at_ns: i64) {
        self.tokens.borrow_mut().push(at_ns);
    }
    fn on_usage(&self, _uuid: Uuid, _usage: ObservedUsage) {}
    fn on_terminal(&self, _uuid: Uuid, status: ReplayTerminalStatus) {
        *self.terminal.borrow_mut() = Some(status);
    }
}

struct EchoSink;

#[async_trait::async_trait(?Send)]
impl RequestSink<TinyRequest> for EchoSink {
    async fn dispatch(&self, req: TinyRequest, obs: &dyn RequestObserver) -> anyhow::Result<()> {
        obs.on_arrival(req.uuid(), 0, req.input_length(), req.max_output_tokens());
        obs.on_classified_token(req.uuid(), 1_000_000, ObservedTokenKind::Output);
        obs.on_output_tokens(req.uuid(), 2_000_000, 1);
        obs.on_terminal(req.uuid(), ReplayTerminalStatus::Completed);
        Ok(())
    }
}

/// A plugin-side segment reader that owns its own storage.
struct FakeSegments(Vec<Bytes>);

impl SegmentReader for FakeSegments {
    fn wire(&self, handle: Handle) -> Option<Bytes> {
        self.0.get(handle.local() as usize).cloned()
    }
}

#[test]
fn a_plugin_clock_satisfies_the_clock_contract() {
    let clock: Rc<dyn Clock> = Rc::new(FakeClock {
        now_ns: RefCell::new(7),
    });
    assert_eq!(clock.now_ns(), 7);
    assert!(clock.is_virtual());
    let outcome = clock.drive(Box::pin(std::future::ready(())));
    assert!(!outcome.deadlocked);
}

#[test]
fn the_dispatch_seam_is_worker_local() {
    // Fails to compile if `RequestObserver` ever gains `Send` or `Sync`.
    assert_observer_needs_no_thread_bounds::<CountingObserver>();

    let observer = CountingObserver::default();
    let request = TinyRequest {
        uuid: Uuid::from_u128(11),
    };
    futures_lite_block_on(EchoSink.dispatch(request, &observer)).unwrap();
    assert_eq!(*observer.tokens.borrow(), vec![1_000_000, 2_000_000]);
    assert_eq!(
        *observer.terminal.borrow(),
        Some(ReplayTerminalStatus::Completed)
    );
}

#[test]
fn measurement_values_are_boundary_owned() {
    let response = Response::Text(TextResponse {
        perf_ns: 42,
        text: "hello".to_owned(),
        body: Bytes::from_static(b"hello"),
        content_type: Some("text/plain".to_owned()),
    });
    assert_eq!(response.perf_ns(), 42);

    let message = SseMessage::parse("data: {\"a\":1}", 7);
    assert_eq!(message.perf_ns, 7);
    assert!(!message.packets.is_empty());

    let error = ErrorDetails::http(503, "boom");
    assert_eq!(error.kind, ErrorKind::Http);
    assert_eq!(error.code, Some(503));
}

#[test]
fn named_deadlines_keep_the_oracle_cause_chain_class_names() {
    let error = ErrorDetails::timeout_after("response head", 123);
    assert_eq!(error.kind, ErrorKind::Timeout);
    assert_eq!(error.message, "response head timeout after 123ns");
    assert_eq!(error.cause.as_deref(), Some("CancelledError()"));
    assert_eq!(
        error.cause_chain,
        Some(vec!["TimeoutError".to_owned(), "CancelledError".to_owned()])
    );
}

#[test]
fn endpoint_values_are_store_free() {
    let mut overrides = Overrides::new();
    overrides.set_model("m");
    overrides.set_stream(true);
    assert!(!overrides.is_empty());
    assert!(!overrides.inner_bytes().unwrap().is_empty());

    let operation = PreparedWsOperation::new(
        [PreparedWsMessage::new(
            PreparedWsOpcode::Text,
            Bytes::from_static(b"{}"),
            PreparedWsMessageRole::MeasuredInput,
        )],
        None,
    );
    assert_eq!(operation.messages().len(), 1);
    assert!(operation.to_artifact_bytes().is_ok());

    let segments = FakeSegments(vec![Bytes::from_static(b"{\"role\":\"user\"}")]);
    assert!(segments.wire(Handle::new(0)).is_some());
    assert!(segments.wire(Handle::new(1)).is_none());
}

/// Minimal executor: the dispatch seam is `?Send` and must stay drivable
/// without pulling a runtime into the contract test.
fn futures_lite_block_on<T>(future: impl Future<Output = T>) -> T {
    use std::task::{Context, Poll, Waker};

    let mut future = std::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    loop {
        match future.as_mut().poll(&mut context) {
            Poll::Ready(value) => return value,
            Poll::Pending => std::thread::yield_now(),
        }
    }
}
