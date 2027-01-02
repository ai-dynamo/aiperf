// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::task::Poll;

use aiperf_core::clock::Clock;
use aiperf_core::clock::SimClock;
use aiperf_core::grpc_protocols::{
    GrpcApplicationRequest, GrpcMethodCardinality, GrpcMethodDescriptor, GrpcWireEvent,
};
use bytes::Bytes;
use tokio::sync::mpsc;
use tonic::{Code, Status};

use super::{
    Deadline, DeadlineKind, GrpcClientConfig, GrpcErrorKind, GrpcMessageStream, GrpcRequestConfig,
    GrpcRequestRecord, GrpcTransport, GrpcWireDispatch, GrpcWireResponse, MetadataMap,
};

const SERVER_STREAMING: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/test.Wire/ServerStreaming",
    GrpcMethodCardinality::ServerStreaming,
);
const BIDIRECTIONAL_STREAMING: GrpcMethodDescriptor = GrpcMethodDescriptor::new(
    "/test.Wire/BidirectionalStreaming",
    GrpcMethodCardinality::BidirectionalStreaming,
);

struct ControlledStream {
    receiver: mpsc::UnboundedReceiver<Result<Bytes, Status>>,
    trailers: Option<MetadataMap>,
}

#[async_trait::async_trait(?Send)]
impl GrpcMessageStream for ControlledStream {
    async fn next_message(&mut self) -> Result<Option<Bytes>, Status> {
        match self.receiver.recv().await {
            Some(Ok(payload)) => Ok(Some(payload)),
            Some(Err(status)) => Err(status),
            None => Ok(None),
        }
    }

    async fn trailers(&mut self) -> Result<Option<MetadataMap>, Status> {
        Ok(self.trailers.take())
    }
}

#[tokio::test(flavor = "current_thread")]
async fn dispatch_exposes_each_frame_before_the_next_frame_or_end() {
    let transport = transport();
    let (sender, receiver) = mpsc::unbounded_channel();
    sender.send(Ok(Bytes::from_static(b"first"))).unwrap();
    let mut dispatch = dispatch_with_stream(&transport, &SERVER_STREAMING, receiver);

    let first = dispatch
        .next_event()
        .await
        .expect("first event")
        .expect("first frame");
    let GrpcWireEvent::Frame(first) = first else {
        panic!("expected first frame");
    };
    assert_eq!(first.payload(), &Bytes::from_static(b"first"));
    assert_eq!(first.wire_size(), 5);

    {
        let next = dispatch.next_event();
        tokio::pin!(next);
        std::future::poll_fn(|context| {
            assert!(
                next.as_mut().poll(context).is_pending(),
                "the controlled stream has neither a second frame nor EOF"
            );
            Poll::Ready(())
        })
        .await;
    }
    sender.send(Ok(Bytes::from_static(b"second"))).unwrap();

    let second = dispatch
        .next_event()
        .await
        .expect("second event")
        .expect("second frame");
    let GrpcWireEvent::Frame(second) = second else {
        panic!("expected second frame");
    };
    assert_eq!(second.payload(), &Bytes::from_static(b"second"));
    assert_eq!(second.wire_size(), 6);
    drop(sender);

    let end = dispatch
        .next_event()
        .await
        .expect("end event")
        .expect("transport end");
    let GrpcWireEvent::End(end) = end else {
        panic!("expected transport end");
    };
    assert_eq!(end.status.code, Code::Ok as i32);
    assert_eq!(end.status.http_status, 200);
    assert_eq!(end.response_metadata["x-initial"], "present");
    assert_eq!(end.trailers["x-trailer"], "finished");
    assert!(dispatch.next_event().await.expect("after end").is_none());

    let record = dispatch.into_record();
    assert_eq!(record.status, Some(200));
    assert_eq!(record.trace.response_chunks_count, 2);
    assert_eq!(record.trace.response_bytes_total, 11);
}

#[tokio::test(flavor = "current_thread")]
async fn bidirectional_frames_retain_arrival_order_timestamp_and_wire_size() {
    let clock = std::rc::Rc::new(SimClock::new());
    let transport = transport_with_clock(clock.clone());
    let (sender, receiver) = mpsc::unbounded_channel();
    sender.send(Ok(Bytes::from_static(b"alpha"))).unwrap();
    sender.send(Ok(Bytes::from_static(b"beta-beta"))).unwrap();
    drop(sender);
    let mut dispatch = dispatch_with_stream(&transport, &BIDIRECTIONAL_STREAMING, receiver);

    clock.advance_to(100);
    let first = dispatch
        .next_event()
        .await
        .expect("first event")
        .expect("first frame");
    let GrpcWireEvent::Frame(first) = first else {
        panic!("expected first frame");
    };
    assert_eq!(first.payload(), &Bytes::from_static(b"alpha"));
    assert_eq!(first.perf_ns(), 100);
    assert_eq!(first.wire_size(), 5);

    clock.advance_to(250);
    let second = dispatch
        .next_event()
        .await
        .expect("second event")
        .expect("second frame");
    let GrpcWireEvent::Frame(second) = second else {
        panic!("expected second frame");
    };
    assert_eq!(second.payload(), &Bytes::from_static(b"beta-beta"));
    assert_eq!(second.perf_ns(), 250);
    assert_eq!(second.wire_size(), 9);

    clock.advance_to(400);
    let end = dispatch
        .next_event()
        .await
        .expect("end event")
        .expect("transport end");
    assert!(matches!(end, GrpcWireEvent::End(_)));
    assert!(dispatch.next_event().await.expect("after end").is_none());

    let record = dispatch.into_record();
    assert_eq!(record.trace.response_receive_start_ns, Some(100));
    assert_eq!(record.trace.response_receive_end_ns, Some(400));
    assert_eq!(record.trace.response_chunks, vec![(100, 5), (250, 9)]);
    assert_eq!(record.trace.response_bytes_total, 14);
}

#[tokio::test(flavor = "current_thread")]
async fn one_deadline_sleeper_serves_a_whole_streamed_response() {
    // The request deadline is an absolute instant, so the dispatch arms one
    // sleeper and reuses it for every frame. `SimClock::scheduled_count` counts
    // sleepers registered since construction, so a three-frame response that
    // registered exactly one proves the whole dispatch shares a single sleeper:
    // one `timerfd` arm/disarm pair and one boxed-future allocation for the
    // response, independent of how many frames it yields.
    let clock = std::rc::Rc::new(SimClock::new());
    let transport = transport_with_clock(clock.clone());
    let (sender, receiver) = mpsc::unbounded_channel();
    sender.send(Ok(Bytes::from_static(b"first"))).unwrap();
    sender.send(Ok(Bytes::from_static(b"second"))).unwrap();
    drop(sender);
    let mut dispatch = dispatch_with_stream(&transport, &SERVER_STREAMING, receiver);
    dispatch.deadline = Some(Deadline {
        at_ns: 1_000_000,
        kind: DeadlineKind::Total,
    });

    let mut frames = 0;
    let mut ended = false;
    for _ in 0..3 {
        match dispatch
            .next_event()
            .await
            .expect("event")
            .expect("wire item")
        {
            GrpcWireEvent::Frame(_) => frames += 1,
            GrpcWireEvent::End(_) => ended = true,
        }
    }
    assert_eq!(frames, 2);
    assert!(ended);
    assert_eq!(
        clock.scheduled_count(),
        1,
        "one deadline sleeper must serve the whole dispatch"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn opened_stream_status_is_emitted_as_the_sole_terminal_end_event() {
    let transport = transport();
    let (sender, receiver) = mpsc::unbounded_channel();
    let mut status = Status::with_details(
        Code::ResourceExhausted,
        "stream capacity exhausted",
        Bytes::from_static(b"opaque-provider-details"),
    );
    status
        .metadata_mut()
        .insert("x-error-trailer", "retained".parse().unwrap());
    sender.send(Err(status)).unwrap();
    drop(sender);
    let mut dispatch = dispatch_with_stream(&transport, &SERVER_STREAMING, receiver);

    let event = dispatch
        .next_event()
        .await
        .expect("opened-stream status is a terminal event")
        .expect("transport end");
    let GrpcWireEvent::End(end) = event else {
        panic!("expected transport end");
    };
    assert_eq!(end.status.code, Code::ResourceExhausted as i32);
    assert_eq!(end.status.message, "stream capacity exhausted");
    assert_eq!(
        end.status.details,
        Bytes::from_static(b"opaque-provider-details")
    );
    assert_eq!(end.status.http_status, 429);
    assert_eq!(end.trailers["x-error-trailer"], "retained");
    assert!(dispatch.next_event().await.expect("after end").is_none());

    let record = dispatch.into_record();
    assert_eq!(record.status, Some(429));
    assert_eq!(record.trace.grpc_status_code, Some(8));
}

#[tokio::test(flavor = "current_thread")]
async fn cancellation_is_returned_once_and_retains_a_terminal_record() {
    let transport = transport();
    let (_sender, receiver) = mpsc::unbounded_channel();
    let mut dispatch = dispatch_with_stream(&transport, &SERVER_STREAMING, receiver);
    dispatch.deadline = Some(Deadline {
        at_ns: transport.clock.now_ns(),
        kind: DeadlineKind::Cancellation,
    });

    let error = dispatch
        .next_event()
        .await
        .expect_err("local cancellation is a transport error, not a native status end");
    assert_eq!(error.details().kind, GrpcErrorKind::RequestCancellation);
    assert!(dispatch.next_event().await.expect("after error").is_none());

    let record = dispatch.into_record();
    assert_eq!(record.status, Some(499));
    assert!(record.cancellation_ns.is_some());
    assert_eq!(
        record.error.as_ref().map(|error| error.kind),
        Some(GrpcErrorKind::RequestCancellation)
    );
    assert_eq!(record.trace.response_reason.as_deref(), Some("CANCELLED"));
}

/// A server-streaming response whose single frame becomes ready at exactly
/// `ready_at_ns` of virtual time; its EOF and trailers follow without delay.
struct TimedStream {
    clock: std::rc::Rc<dyn Clock>,
    ready_at_ns: i64,
    frame: Option<Bytes>,
    trailers: Option<MetadataMap>,
}

#[async_trait::async_trait(?Send)]
impl GrpcMessageStream for TimedStream {
    async fn next_message(&mut self) -> Result<Option<Bytes>, Status> {
        let Some(frame) = self.frame.take() else {
            return Ok(None);
        };
        self.clock.clone().sleep_until(self.ready_at_ns).await;
        Ok(Some(frame))
    }

    async fn trailers(&mut self) -> Result<Option<MetadataMap>, Status> {
        Ok(self.trailers.take())
    }
}

/// gRPC companion of HTTP's `response_wins_an_exact_post_send_deadline_tie`
/// (`aiperf_core::transport_http_wire::client::cancellation`): when the
/// configured cancellation and the client-visible response mature on the same
/// virtual instant, the response wins, on the timed path and on the
/// already-matured path that the frame's EOF and trailers then take.
#[test]
fn streamed_response_wins_an_exact_cancellation_deadline_tie() {
    const DEADLINE_NS: i64 = 1_000;
    let clock = std::rc::Rc::new(SimClock::new());
    let transport = transport_with_clock(clock.clone());
    let stream_clock: std::rc::Rc<dyn Clock> = clock.clone();
    let record = aiperf_core::clock::drive_sim_body(clock.clone(), async {
        let (_sender, receiver) = mpsc::unbounded_channel();
        let mut dispatch = dispatch_with_stream(&transport, &SERVER_STREAMING, receiver);
        let mut trailers = MetadataMap::new();
        trailers.insert("x-trailer", "finished".parse().unwrap());
        dispatch.response = GrpcWireResponse::Streaming(Box::new(TimedStream {
            clock: stream_clock,
            ready_at_ns: DEADLINE_NS,
            frame: Some(Bytes::from_static(b"tie")),
            trailers: Some(trailers),
        }));
        dispatch.deadline = Some(Deadline {
            at_ns: DEADLINE_NS,
            kind: DeadlineKind::Cancellation,
        });

        let frame = dispatch
            .next_event()
            .await
            .expect("a frame ready at the deadline instant is not cancelled")
            .expect("frame");
        let GrpcWireEvent::Frame(frame) = frame else {
            panic!("expected the tied frame");
        };
        assert_eq!(frame.payload(), &Bytes::from_static(b"tie"));
        assert_eq!(frame.perf_ns(), DEADLINE_NS as u64);

        let end = dispatch
            .next_event()
            .await
            .expect("a terminal ready at the matured deadline is not cancelled")
            .expect("transport end");
        let GrpcWireEvent::End(end) = end else {
            panic!("expected the tied transport end");
        };
        assert_eq!(end.status.code, Code::Ok as i32);
        assert_eq!(end.trailers["x-trailer"], "finished");
        dispatch.into_record()
    });

    assert_eq!(clock.now_ns(), DEADLINE_NS);
    assert_eq!(record.status, Some(200));
    assert_eq!(record.cancellation_ns, None);
    assert!(record.error.is_none());
}

/// The deadline helpers shared by the open (unary) and streaming paths resolve
/// an exact tie for the response, and still cancel one nanosecond earlier.
#[test]
fn deadline_helpers_let_the_response_win_an_exact_tie_only() {
    const DEADLINE_NS: i64 = 500;
    let deadline = Some(Deadline {
        at_ns: DEADLINE_NS,
        kind: DeadlineKind::Cancellation,
    });
    let response_at = |clock: std::rc::Rc<dyn Clock>, at_ns: i64| async move {
        clock.sleep_until(at_ns).await;
        7_u32
    };

    let clock = std::rc::Rc::new(SimClock::new());
    let dyn_clock: std::rc::Rc<dyn Clock> = clock.clone();
    let outcome = aiperf_core::clock::drive_sim_body(
        clock,
        super::await_deadline(
            dyn_clock.clone(),
            deadline,
            response_at(dyn_clock, DEADLINE_NS),
        ),
    );
    assert_eq!(outcome, Ok(7), "await_deadline: the tied response wins");

    let clock = std::rc::Rc::new(SimClock::new());
    let dyn_clock: std::rc::Rc<dyn Clock> = clock.clone();
    let outcome = aiperf_core::clock::drive_sim_body(clock, async move {
        let mut sleeper = None;
        super::await_deadline_reusing(
            &dyn_clock,
            deadline,
            &mut sleeper,
            response_at(dyn_clock.clone(), DEADLINE_NS),
        )
        .await
    });
    assert_eq!(
        outcome,
        Ok(7),
        "await_deadline_reusing: the tied response wins"
    );

    let clock = std::rc::Rc::new(SimClock::new());
    let dyn_clock: std::rc::Rc<dyn Clock> = clock.clone();
    let outcome = aiperf_core::clock::drive_sim_body(
        clock,
        super::await_deadline(
            dyn_clock.clone(),
            deadline,
            response_at(dyn_clock, DEADLINE_NS + 1),
        ),
    );
    assert_eq!(
        outcome,
        Err(DeadlineKind::Cancellation),
        "a response one nanosecond after the deadline is cancelled"
    );
}

#[tokio::test(flavor = "current_thread")]
async fn already_matured_deadline_only_allows_same_instant_cancellation_tie() {
    const DEADLINE_NS: i64 = 500;
    for (kind, now_ns, expected) in [
        (DeadlineKind::Cancellation, DEADLINE_NS, Ok(7)),
        (
            DeadlineKind::Cancellation,
            DEADLINE_NS + 1,
            Err(DeadlineKind::Cancellation),
        ),
        (DeadlineKind::Total, DEADLINE_NS, Err(DeadlineKind::Total)),
        (
            DeadlineKind::ChannelReady,
            DEADLINE_NS,
            Err(DeadlineKind::ChannelReady),
        ),
    ] {
        let clock = std::rc::Rc::new(SimClock::new());
        clock.advance_to(now_ns);
        let outcome = super::await_deadline(
            clock,
            Some(Deadline {
                at_ns: DEADLINE_NS,
                kind,
            }),
            async { 7_u32 },
        )
        .await;
        assert_eq!(outcome, expected, "{kind:?} at {now_ns}");
    }
}

#[tokio::test(flavor = "current_thread")]
async fn buffered_stream_end_after_consumer_delay_uses_deadline_outcome() {
    const DEADLINE_NS: i64 = 1_000;
    for (kind, expected_error, expected_status) in [
        (
            DeadlineKind::Cancellation,
            GrpcErrorKind::RequestCancellation,
            Some(499),
        ),
        (
            DeadlineKind::Total,
            GrpcErrorKind::RequestTimeout,
            Some(504),
        ),
    ] {
        let clock = std::rc::Rc::new(SimClock::new());
        let transport = transport_with_clock(clock.clone());
        let (sender, receiver) = mpsc::unbounded_channel();
        drop(sender);
        let mut dispatch = dispatch_with_stream(&transport, &SERVER_STREAMING, receiver);
        dispatch.deadline = Some(Deadline {
            at_ns: DEADLINE_NS,
            kind,
        });
        // Model decode/observer work after the previous frame. EOF and trailers
        // are buffered now, but were not classified at the deadline instant.
        clock.advance_to(DEADLINE_NS + 1);

        let error = dispatch
            .next_event()
            .await
            .expect_err("a strictly late buffered EOF must not complete the request");
        assert_eq!(error.details().kind, expected_error);
        assert_eq!(error.details().code, expected_status.unwrap());
        assert!(dispatch.next_event().await.expect("after error").is_none());
        let record = dispatch.into_record();
        assert_eq!(record.status, expected_status);
        assert_eq!(
            record.error.as_ref().map(|error| error.kind),
            Some(expected_error)
        );
    }
}

#[tokio::test(flavor = "current_thread")]
async fn stale_failed_dispatch_does_not_evict_replacement_generation() {
    use super::{PooledChannel, PooledLease};
    let transport = transport();
    let authority = transport.targets[0].authority.clone();
    let channel = tonic::transport::Endpoint::from_static("http://127.0.0.1:1").connect_lazy();
    transport.pooled.borrow_mut().insert(
        authority.clone(),
        PooledChannel {
            channel: channel.clone(),
            generation: 2,
        },
    );
    let (sender, receiver) = mpsc::unbounded_channel();
    sender
        .send(Err(Status::unavailable("old connection failed")))
        .unwrap();
    let mut dispatch = dispatch_with_stream(&transport, &SERVER_STREAMING, receiver);
    dispatch.pooled_lease = Some(PooledLease {
        authority: authority.clone(),
        generation: 1,
    });
    assert!(matches!(
        dispatch.next_event().await.unwrap(),
        Some(GrpcWireEvent::End(_))
    ));
    assert_eq!(transport.pooled.borrow()[&authority].generation, 2);
    drop(dispatch);
    // The matching generation is retired even on consumer cancellation/drop.
    let (_sender, receiver) = mpsc::unbounded_channel();
    let mut dispatch = dispatch_with_stream(&transport, &SERVER_STREAMING, receiver);
    dispatch.pooled_lease = Some(PooledLease {
        authority,
        generation: 2,
    });
    drop(dispatch);
    assert_eq!(transport.pooled_channel_count(), 0);
}

fn transport() -> GrpcTransport {
    transport_with_clock(std::rc::Rc::new(SimClock::new()))
}

fn transport_with_clock(clock: std::rc::Rc<dyn Clock>) -> GrpcTransport {
    GrpcTransport::new(
        clock,
        GrpcClientConfig::default(),
        ["grpc://127.0.0.1:1".to_string()],
    )
    .expect("test transport")
}

/// The per-request config every dispatch in this module shares.
///
/// `GrpcWireDispatch::request` is borrowed rather than owned (the dispatch only
/// reads the reuse policy and the correlation identity at terminal release), so
/// the helper cannot build one inline: it would be dropped while the dispatch
/// still held the reference. One process-wide instance keeps the call sites
/// unchanged and is never mutated.
fn dispatch_request_config() -> &'static GrpcRequestConfig {
    static REQUEST: std::sync::OnceLock<GrpcRequestConfig> = std::sync::OnceLock::new();
    REQUEST.get_or_init(|| GrpcRequestConfig::new("model"))
}

fn dispatch_with_stream<'a>(
    transport: &'a GrpcTransport,
    method: &GrpcMethodDescriptor,
    receiver: mpsc::UnboundedReceiver<Result<Bytes, Status>>,
) -> GrpcWireDispatch<'a> {
    let application = GrpcApplicationRequest::new(method, [Bytes::from_static(b"request")])
        .expect("application request");
    let mut initial_metadata = BTreeMap::new();
    initial_metadata.insert("x-initial".to_string(), "present".to_string());
    let mut trailers = MetadataMap::new();
    trailers.insert("x-trailer", "finished".parse().unwrap());

    GrpcWireDispatch {
        transport,
        request: dispatch_request_config(),
        pooled_lease: None,
        response: GrpcWireResponse::Streaming(Box::new(ControlledStream {
            receiver,
            trailers: Some(trailers),
        })),
        deadline: None,
        sleeper: None,
        initial_metadata,
        record: Some(GrpcRequestRecord::started(0, &application)),
        terminal: false,
        released: false,
    }
}
