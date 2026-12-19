// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP request dispatch, response collection, and timing.

use crate::model::exchange::headers::HeaderList;
use crate::model::exchange::transport::body_views::WireBody;
use std::cell::{Cell, RefCell};
use std::future::Future;
use std::rc::Rc;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::task::{Context, Poll};

use bytes::Bytes;
use futures::task::AtomicWaker;
use futures::{Stream, StreamExt};
use http::{HeaderMap, HeaderValue, Method};
use http_body_util::BodyExt;
use url::Url;

use crate::clock::Clock;

use crate::model::exchange::measure::BinaryResponse;
use crate::model::exchange::measure::ErrorDetails;
use crate::model::exchange::measure::ErrorKind;
use crate::model::exchange::measure::ReportTypeOverride;
use crate::model::exchange::measure::RequestRecord;
use crate::model::exchange::measure::Response;
use crate::model::exchange::measure::SseMessage;
use crate::model::exchange::measure::TextResponse;
use crate::model::exchange::measure::TraceData;
use crate::transport_http_wire::client::connection::{
    SendCompletion, Sender, TimedBody, establish, with_timeout,
};
use crate::transport_http_wire::client::failure::{
    ClassifyFailure, ExchangePhase, client_response_error_message, multiplexed_head_timeout,
    read_idle_timeout,
};
use crate::transport_http_wire::client::header_case::HeaderCaseCache;
use crate::transport_http_wire::client::socket_reads::{
    SocketReadBatches, SocketReadClock, SocketReads, socket_reads,
};
use crate::transport_http_wire::client::wire_headers::WireHeaders;
use crate::transport_http_wire::config::ClientConfig;
use crate::transport_http_wire::models::StreamFraming;
use crate::transport_http_wire::sse::{
    SseMessageHandler, read_sse_with_bounded_frames, read_sse_with_handler,
};

fn observe_response_chunk(
    trace: &mut TraceData,
    timestamp_ns: i64,
    size: usize,
    collect_samples: bool,
) {
    trace.response_chunks_count += 1;
    trace.response_bytes_total += size as u64;
    trace.response_receive_start_ns.get_or_insert(timestamp_ns);
    trace.response_receive_end_ns = Some(timestamp_ns);
    if collect_samples {
        trace.response_chunks.push((timestamp_ns, size as u64));
    }
}

/// Map a response-body stream error into a transport [`ErrorDetails`].
fn body_err(e: impl std::fmt::Display) -> ErrorDetails {
    ErrorDetails::other(format!("body: {e}"))
}

/// A hyper failure while reading the response body: the oracle's
/// `ClientPayloadError` whatever the underlying cause (truncated length,
/// truncated chunked framing, reset, or a malformed chunk).
fn hyper_body_err(error: &hyper::Error) -> ErrorDetails {
    body_err(error)
        .caused_by("hyper::Error", error)
        .classified_as(error.failure_class(ExchangePhase::Body))
}

/// A malformed chunk-size line that reached the parser in the head's read: the
/// oracle's `ClientResponseError`. Its exported message names the parser's
/// reason and the offending peer line when the bounded probe proved them, as
/// aiohttp's does; otherwise the hyper text stands. The cause stays hyper's
/// (the accepted native inner vocabulary).
fn malformed_body_err(
    error: &hyper::Error,
    reads: Option<&crate::transport_http_wire::client::socket_reads::SocketReads>,
) -> ErrorDetails {
    let mut details = hyper_body_err(error).classified_as(Some(
        crate::model::exchange::measure::FailureClass::MalformedResponse,
    ));
    if let Some(line) = reads.and_then(|reads| reads.invalid_chunk_size_line()) {
        details.message = client_response_error_message(&line.parser_message());
    }
    details
}

fn body_limit_err(limit: u64, observed: u64) -> ErrorDetails {
    ErrorDetails::other(format!(
        "response body exceeded configured {limit}-byte limit after receiving {observed} bytes"
    ))
    .classified_as(Some(
        crate::model::exchange::measure::FailureClass::ResponseBodyLimit,
    ))
}

/// A policy-declared error-body authority bound classifies its trip as an
/// SSE-class provider failure under either filtered framing, matching the
/// streaming policy's established mapping. Bodies the policy does not bound
/// (including projected-JSON success bodies, whose semantic envelope governs)
/// keep the transport fact unchanged.
fn policy_body_limit_error(
    response_policy: &SseResponsePolicy,
    required_error_limit: Option<u64>,
    error: ErrorDetails,
) -> ErrorDetails {
    if required_error_limit.is_some()
        && matches!(
            response_policy,
            SseResponsePolicy::Required { .. } | SseResponsePolicy::ProjectedJson { .. }
        )
    {
        ErrorDetails::sse(error.message)
    } else {
        error
    }
}

fn check_declared_body_length(
    headers: &hyper::HeaderMap,
    limit: Option<u64>,
) -> Result<(), ErrorDetails> {
    let Some(limit) = limit else {
        return Ok(());
    };
    let Some(length) = headers
        .get(hyper::header::CONTENT_LENGTH)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.parse::<u64>().ok())
    else {
        return Ok(());
    };
    if length > limit {
        return Err(body_limit_err(limit, length));
    }
    Ok(())
}

fn observe_body_chunk(
    observed: &mut u64,
    chunk_bytes: usize,
    limit: Option<u64>,
) -> Result<(), ErrorDetails> {
    let chunk_bytes = u64::try_from(chunk_bytes)
        .map_err(|_| ErrorDetails::other("response body chunk length exceeds u64"))?;
    *observed = observed
        .checked_add(chunk_bytes)
        .ok_or_else(|| ErrorDetails::other("response body byte count overflow"))?;
    if let Some(limit) = limit
        && *observed > limit
    {
        return Err(body_limit_err(limit, *observed));
    }
    Ok(())
}

fn malformed_body_framing(error: &hyper::Error) -> bool {
    if error.is_parse() {
        return true;
    }
    let mut source = std::error::Error::source(error);
    while let Some(cause) = source {
        if let Some(io) = cause.downcast_ref::<std::io::Error>() {
            return matches!(
                io.kind(),
                std::io::ErrorKind::InvalidInput | std::io::ErrorKind::InvalidData
            );
        }
        source = cause.source();
    }
    false
}

fn oracle_body_stream<S>(
    stream: S,
    reads: Option<crate::transport_http_wire::client::socket_reads::SocketReads>,
    decode_gzip: bool,
) -> impl Stream<Item = Result<Bytes, ErrorDetails>>
where
    S: Stream<Item = Result<Bytes, hyper::Error>> + Send + Unpin + 'static,
{
    let failure_reads = reads.clone();
    let batches = SocketReadBatches::new(stream, reads);
    crate::transport_http_wire::client::gzip::wrap(decode_gzip, batches).then(move |item| {
        let reads = failure_reads.clone();
        async move {
            let error = match item {
                Ok(bytes) => return Ok(bytes),
                Err(crate::transport_http_wire::client::gzip::BodyStreamError::Transport(
                    error,
                )) => error,
                Err(decode) => return Err(decode.into_details()),
            };
            if malformed_body_framing(&error) {
                use crate::transport_http_wire::client::socket_reads::BodyFailureArrival;
                match reads.as_ref().map_or(BodyFailureArrival::Unknown, |reads| {
                    reads.body_failure_arrival()
                }) {
                    BodyFailureArrival::SameReadAsHead => {
                        return Err(malformed_body_err(&error, reads.as_ref()));
                    }
                    BodyFailureArrival::Later => {
                        // aiohttp leaves proven later-read malformed framing pending;
                        // an enclosing injected-clock deadline determines its failure.
                        futures::future::pending::<()>().await;
                    }
                    // TLS record failures and unrecognized framing cannot prove arrival.
                    // Preserve Hyper's failure rather than inventing a pending body
                    // that can hang indefinitely when no deadline is configured.
                    BodyFailureArrival::Unknown => {}
                }
            }
            Err(hyper_body_err(&error))
        }
    })
}

/// The read-idle deadline, armed against wire progress without re-arming on
/// every event.
///
/// Re-arming the timer on every completed socket read, write and body frame
/// would put a `timerfd_settime` pair plus an `AsyncFd` epoll
/// register/deregister on the request path that produces the latency numbers
/// AIPerf reports, once per 64 KiB read on a busy stream. This deadline stays
/// armed at the deadline it last computed and re-arms only when it fires while
/// wire progress is still recent, so continuous progress costs no timer work.
///
/// The failure instant is unchanged: the bound still expires exactly one
/// `idle_ns` after the last observed wire progress, never earlier. Progress
/// observed between arms moves the effective deadline, so an event is never
/// dropped — it is simply accounted for at the next fire.
struct IdleExpiry {
    clock: Rc<dyn Clock>,
    idle_ns: i64,
    /// Instant of the last observed wire progress, shared with the progress
    /// branch of the wait.
    last_progress_ns: Rc<Cell<i64>>,
    sleep: std::pin::Pin<Box<dyn Future<Output = ()>>>,
}

impl IdleExpiry {
    fn new(clock: Rc<dyn Clock>, idle_ns: i64, last_progress_ns: Rc<Cell<i64>>) -> Self {
        let deadline_ns = last_progress_ns.get().saturating_add(idle_ns);
        Self {
            sleep: clock.clone().sleep_until(deadline_ns),
            clock,
            idle_ns,
            last_progress_ns,
        }
    }
}

impl Future for IdleExpiry {
    type Output = ();

    fn poll(self: std::pin::Pin<&mut Self>, context: &mut Context<'_>) -> Poll<()> {
        let this = self.get_mut();
        loop {
            match this.sleep.as_mut().poll(context) {
                Poll::Pending => return Poll::Pending,
                Poll::Ready(()) => {
                    let last_progress_ns = this.last_progress_ns.get();
                    if this.clock.now_ns().saturating_sub(last_progress_ns) >= this.idle_ns {
                        return Poll::Ready(());
                    }
                    // Progress arrived after this arm, so one full bound after
                    // that progress is still in the future.
                    this.sleep = this
                        .clock
                        .clone()
                        .sleep_until(last_progress_ns.saturating_add(this.idle_ns));
                }
            }
        }
    }
}

/// Await the response head under the read-idle deadline.
///
/// A connection that accepts the request and then sends nothing must fail at
/// the bound instead of waiting out the total deadline. The deadline is a
/// *wire*-progress deadline: every completed socket read re-arms it, so a head
/// that arrives over several reads is never cut off mid-head on HTTP/1.
/// HTTP/2 has no per-stream pre-head wire counter here: its fixed elapsed
/// ceiling includes upload, and the diagnostic must disclose that limitation.
async fn await_response_head<F, T>(
    clock: Rc<dyn Clock>,
    idle_ns: Option<i64>,
    progress: WireProgress,
    multiplexed: bool,
    send: F,
) -> Result<T, ErrorDetails>
where
    F: Future<Output = Result<T, ErrorDetails>>,
{
    let Some(idle_ns) = idle_ns.filter(|ns| *ns > 0) else {
        return send.await;
    };
    tokio::pin!(send);
    let mut seen = progress.snapshot();
    let last_progress_ns = Rc::new(Cell::new(clock.now_ns()));
    let mut expiry = IdleExpiry::new(clock.clone(), idle_ns, last_progress_ns.clone());
    loop {
        let mut wire = progress.progressed(seen);
        tokio::select! {
            biased;
            result = &mut send => return result,
            () = &mut wire => {
                // The wire delivered something: record when, so the deadline
                // that fires next is measured from it.
                seen = progress.snapshot();
                last_progress_ns.set(clock.now_ns());
            }
            () = &mut expiry => return Err(if multiplexed {
                multiplexed_head_timeout(idle_ns)
            } else {
                read_idle_timeout(idle_ns)
            }),
        }
    }
}

/// Wire-level progress for the read-idle deadline.
///
/// The deadline must reset on *wire* progress, not on delivered body chunks:
/// [`SocketReadBatches`] discards empty frames, gzip can consume compressed
/// input without yielding decoded output, and a response head only becomes
/// visible once its last byte arrives. A decoded-output deadline would cut off
/// a response that is still arriving, so the boundary is the connection's
/// completed socket reads plus the body frames it hands over.
///
/// It must also reset on *upload* progress. The head timer wraps the whole
/// send, so the request body is written while it is armed; counting only reads
/// would kill a large legitimate upload that is still moving bytes. A
/// successful socket write is therefore the same "bytes moved" signal a read
/// is, and the bound measures silence in either direction rather than elapsed
/// time.
#[derive(Clone, Default)]
struct WireProgress {
    /// Completed socket reads and writes on the carrying connection.
    ///
    /// `None` when the connection multiplexes: its reads belong to every
    /// stream at once, so counting them would let one busy stream keep a
    /// stalled sibling alive. A multiplexed stream therefore uses its own body
    /// frames as the boundary, and its head wait keeps the fixed timer.
    socket: Option<SocketReads>,
    /// Body frames received on this stream, empty ones included.
    frames: Arc<AtomicU64>,
    /// The read-idle waiter, woken by a received frame.
    waker: Arc<AtomicWaker>,
}

impl WireProgress {
    /// Track `socket` as the wire-progress boundary, when the connection does
    /// not multiplex.
    fn new(socket: Option<SocketReads>) -> Self {
        Self {
            socket,
            ..Self::default()
        }
    }

    /// The current progress counters: reads, writes, body frames.
    fn snapshot(&self) -> (u64, u64, u64) {
        (
            self.socket.as_ref().map_or(0, SocketReads::read_count),
            self.socket.as_ref().map_or(0, SocketReads::write_count),
            self.frames.load(Ordering::Relaxed),
        )
    }

    /// Note one received body frame, empty ones included.
    fn note_frame(&self) {
        self.frames.fetch_add(1, Ordering::Relaxed);
        self.waker.wake();
    }

    /// Resolve once the wire delivers anything after `seen`.
    fn progressed(&self, seen: (u64, u64, u64)) -> impl Future<Output = ()> + '_ {
        futures::future::poll_fn(move |context| {
            if self.snapshot() != seen {
                return Poll::Ready(());
            }
            self.waker.register(context.waker());
            if let Some(socket) = &self.socket {
                socket.register_progress_waker(context.waker());
            }
            // Re-check after registering so a read or write that landed in
            // between is not lost.
            if self.snapshot() != seen {
                Poll::Ready(())
            } else {
                Poll::Pending
            }
        })
    }
}

/// Counts every body frame the connection hands over, empty ones included,
/// before [`SocketReadBatches`] discards the empties.
struct FrameProgress<S> {
    inner: S,
    progress: WireProgress,
}

impl<S> Stream for FrameProgress<S>
where
    S: Stream + Unpin,
{
    type Item = S::Item;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<Option<S::Item>> {
        let this = &mut *self;
        let item = std::pin::Pin::new(&mut this.inner).poll_next(context);
        if matches!(item, Poll::Ready(Some(_))) {
            this.progress.note_frame();
        }
        item
    }
}

/// Reset the response read deadline on wire progress. This is separate from
/// request/total deadlines, which continue to cover the complete exchange.
fn read_idle_stream<'a, S>(
    stream: S,
    clock: Rc<dyn Clock>,
    idle_ns: Option<i64>,
    progress: WireProgress,
) -> std::pin::Pin<Box<dyn Stream<Item = Result<Bytes, ErrorDetails>> + 'a>>
where
    S: Stream<Item = Result<Bytes, ErrorDetails>> + 'a,
{
    let Some(idle_ns) = idle_ns.filter(|ns| *ns > 0) else {
        return Box::pin(stream);
    };
    let stream = Box::pin(stream);
    let last_progress_ns = Rc::new(Cell::new(0));
    Box::pin(futures::stream::unfold(
        // The deadline is carried across items: a delivered chunk moves it
        // without re-arming the timer, so a busy stream arms it once.
        (stream, false, None::<IdleExpiry>),
        move |(mut stream, done, expiry)| {
            let clock = clock.clone();
            let progress = progress.clone();
            let last_progress_ns = last_progress_ns.clone();
            async move {
                if done {
                    return None;
                }
                // The bound is measured from the moment this wait starts, not
                // from the stream's construction or the previous item's
                // delivery: a consumer that stalls between items is not wire
                // silence, and a caller that builds the stream early and consumes
                // it later must not inherit an already-expired deadline.
                last_progress_ns.set(clock.now_ns());
                let mut expiry = expiry.unwrap_or_else(|| {
                    IdleExpiry::new(clock.clone(), idle_ns, last_progress_ns.clone())
                });
                // The borrow of `stream` ends with this block, so the stream
                // can move into the next unfold state.
                let item = {
                    let next = stream.next();
                    tokio::pin!(next);
                    let mut seen = progress.snapshot();
                    loop {
                        let mut wire = progress.progressed(seen);
                        let item = tokio::select! {
                            biased;
                            item = &mut next => item,
                            () = &mut wire => {
                                // The wire delivered something: record when, so
                                // the deadline that fires next is measured from
                                // it.
                                seen = progress.snapshot();
                                last_progress_ns.set(clock.now_ns());
                                continue;
                            }
                            () = &mut expiry => Some(Err(read_idle_timeout(idle_ns))),
                        };
                        break item;
                    }
                };
                item.map(|item| {
                    let done = item.is_err();
                    (item, (stream, done, Some(expiry)))
                })
            }
        },
    ))
}

/// Records the exact instant the response body stream ends.
///
/// The stamp must be taken when the body byte stream yields its end, not after
/// a branch has parsed, decoded, retained or otherwise finalized it: those
/// steps can await a backpressured frame handler or copy the body well after
/// the wire reached EOF. A stream error is not a successful EOF and leaves the
/// cell unset; the caller publishes the recorded instant only if its own
/// finalization also succeeds.
struct BodyEofProbe<'a> {
    inner: std::pin::Pin<Box<dyn Stream<Item = Result<Bytes, ErrorDetails>> + 'a>>,
    clock: Rc<dyn Clock>,
    at: Rc<Cell<Option<i64>>>,
}

impl Stream for BodyEofProbe<'_> {
    type Item = Result<Bytes, ErrorDetails>;

    fn poll_next(self: std::pin::Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        // Every field is `Unpin` (`Pin<Box<_>>` is `Unpin`), so this projection
        // is safe without an unsafe pin cast.
        let this = self.get_mut();
        match this.inner.as_mut().poll_next(cx) {
            Poll::Ready(None) => {
                if this.at.get().is_none() {
                    this.at.set(Some(this.clock.now_ns()));
                }
                Poll::Ready(None)
            }
            other => other,
        }
    }
}

#[cfg(test)]
#[tokio::test(flavor = "current_thread")]
async fn response_read_idle_deadline_uses_injected_clock() {
    let clock = Rc::new(crate::clock::SimClock::new());
    let stream =
        futures::stream::iter([Ok(Bytes::from_static(b"first"))]).chain(futures::stream::pending());
    let mut stream = read_idle_stream(stream, clock.clone(), Some(10), WireProgress::default());
    assert_eq!(
        stream.next().await.unwrap().unwrap(),
        Bytes::from_static(b"first")
    );
    let next = stream.next();
    futures::pin_mut!(next);
    assert!(futures::poll!(&mut next).is_pending());
    clock.advance_to(9);
    assert!(futures::poll!(&mut next).is_pending());
    clock.advance_to(10);
    let error = next.await.unwrap().unwrap_err();
    assert_eq!(error.kind, ErrorKind::Timeout);
    assert!(stream.next().await.is_none());
}

#[cfg(test)]
#[tokio::test(flavor = "current_thread")]
async fn response_read_idle_stream_preserves_borrowed_chunk_observations() {
    for idle_ns in [None, Some(10)] {
        let clock = Rc::new(crate::clock::SimClock::new());
        let mut observed_bytes = 0;
        {
            let stream = futures::stream::iter([Ok(Bytes::from_static(b"body"))]).map(|item| {
                if let Ok(bytes) = &item {
                    observed_bytes += bytes.len();
                }
                item
            });
            let mut stream = read_idle_stream(stream, clock, idle_ns, WireProgress::default());
            assert_eq!(stream.next().await.unwrap().unwrap(), "body");
            assert!(stream.next().await.is_none());
        }
        assert_eq!(observed_bytes, 4);
    }
}

#[cfg(test)]
#[tokio::test(flavor = "current_thread")]
async fn response_read_idle_deadline_bounds_the_response_head_wait() {
    // A connection that accepts the request and then sends nothing must fail
    // at the read-idle bound instead of waiting out the total deadline.
    let clock = Rc::new(crate::clock::SimClock::new());
    let mut head = Box::pin(await_response_head(
        clock.clone(),
        Some(10),
        WireProgress::default(),
        false,
        futures::future::pending::<Result<(), ErrorDetails>>(),
    ));
    assert!(futures::poll!(&mut head).is_pending());
    clock.advance_to(9);
    assert!(futures::poll!(&mut head).is_pending());
    clock.advance_to(10);
    let error = head.await.unwrap_err();
    assert_eq!(error.kind, ErrorKind::Timeout);
    assert_eq!(error.message, read_idle_timeout(10).message);

    // A non-positive deadline leaves the wait unbounded.
    let clock = Rc::new(crate::clock::SimClock::new());
    let mut head = Box::pin(await_response_head(
        clock.clone(),
        Some(0),
        WireProgress::default(),
        false,
        futures::future::pending::<Result<(), ErrorDetails>>(),
    ));
    assert!(futures::poll!(&mut head).is_pending());
    clock.advance_to(1_000_000);
    assert!(futures::poll!(&mut head).is_pending());
}

#[cfg(test)]
#[tokio::test(flavor = "current_thread")]
async fn response_read_idle_stream_survives_a_progressing_drip() {
    // A slow-but-progressing stream must not be killed: every chunk arrives
    // inside the idle bound, so the timer resets per chunk even though the
    // total elapsed time far exceeds it.
    let clock = Rc::new(crate::clock::SimClock::new());
    let drip_clock = clock.clone();
    let stream = futures::stream::unfold(0u32, move |chunk| {
        let drip_clock = drip_clock.clone();
        async move {
            if chunk == 5 {
                return None;
            }
            Clock::sleep(drip_clock, 9).await;
            Some((Ok(Bytes::from_static(b"x")), chunk + 1))
        }
    });
    let mut stream = read_idle_stream(stream, clock.clone(), Some(10), WireProgress::default());
    for step in 1..=5 {
        let next = stream.next();
        futures::pin_mut!(next);
        assert!(futures::poll!(&mut next).is_pending());
        // Each 9 ns gap is under the 10 ns bound, so the chunk arrives and the
        // deadline re-arms from the new "now".
        clock.advance_to(step * 9);
        assert_eq!(next.await.unwrap().unwrap(), Bytes::from_static(b"x"));
    }
    assert!(stream.next().await.is_none());
    // The drip ran 45 ns in total, well past the 10 ns bound, without failing.
    assert_eq!(clock.now_ns(), 45);
}

#[cfg(test)]
#[tokio::test(flavor = "current_thread")]
async fn response_read_idle_deadline_resets_on_wire_progress_without_a_delivered_chunk() {
    // Empty frames and compressed input that decodes to nothing are wire
    // progress the consumer never sees. The deadline must reset on them, or a
    // response that is still arriving is cut off.
    let clock = Rc::new(crate::clock::SimClock::new());
    let progress = WireProgress::default();
    let stream = futures::stream::pending::<Result<Bytes, ErrorDetails>>();
    let mut stream = read_idle_stream(stream, clock.clone(), Some(10), progress.clone());
    let next = stream.next();
    futures::pin_mut!(next);
    assert!(futures::poll!(&mut next).is_pending());
    for step in 1..=5 {
        // Each 9 ns gap carries a frame and re-arms the 10 ns deadline.
        progress.note_frame();
        clock.advance_to(step * 9);
        assert!(futures::poll!(&mut next).is_pending());
    }
    // 45 ns of virtual time with no delivered chunk, and no failure.
    assert_eq!(clock.now_ns(), 45);
}

#[cfg(test)]
#[tokio::test(flavor = "current_thread")]
async fn response_read_idle_deadline_does_not_rearm_per_wire_event() {
    // The deadline resets on every wire-progress event, but the timer itself
    // must not be re-armed per event: on `RealClock` each arm is a
    // `timerfd_settime` pair plus an epoll register/deregister on the request
    // path. A busy stream therefore arms the clock a bounded number of times,
    // not once per read or frame.
    let clock = Rc::new(crate::clock::SimClock::new());
    let progress = WireProgress::default();
    let stream = futures::stream::pending::<Result<Bytes, ErrorDetails>>();
    let mut stream = read_idle_stream(stream, clock.clone(), Some(100), progress.clone());
    let next = stream.next();
    futures::pin_mut!(next);
    assert!(futures::poll!(&mut next).is_pending());
    for step in 1..=50 {
        // Fifty progress events inside one bound.
        progress.note_frame();
        clock.advance_to(step);
        assert!(futures::poll!(&mut next).is_pending());
    }
    assert!(
        clock.scheduled_count() <= 2,
        "the idle deadline armed {} times for 50 wire events",
        clock.scheduled_count()
    );
    // The failure still lands one full bound after the last progress.
    clock.advance_to(150);
    assert_eq!(
        next.await.unwrap().unwrap_err().message,
        read_idle_timeout(100).message
    );
}

#[cfg(test)]
#[tokio::test(flavor = "current_thread")]
async fn response_read_idle_deadline_resets_on_upload_progress() {
    // The head timer is armed while the request body is written. A large
    // legitimate upload that keeps moving bytes is not a stalled exchange, so
    // a successful socket write must re-arm the deadline exactly as a read
    // does. Without this, the bound measures elapsed time, not silence.
    let clock = Rc::new(crate::clock::SimClock::new());
    let socket = SocketReads::default();
    let progress = WireProgress::new(Some(socket.clone()));
    let mut head = Box::pin(await_response_head(
        clock.clone(),
        Some(10),
        progress,
        false,
        futures::future::pending::<Result<(), ErrorDetails>>(),
    ));
    assert!(futures::poll!(&mut head).is_pending());
    for step in 1..=5 {
        // Each 9 ns gap carries an upload write and re-arms the 10 ns bound.
        socket.record_write();
        clock.advance_to(step * 9);
        assert!(futures::poll!(&mut head).is_pending());
    }
    // 45 ns of virtual time with no response byte, and no failure.
    assert_eq!(clock.now_ns(), 45);
    // A silent 10 ns gap after the last write still fails.
    clock.advance_to(55);
    assert_eq!(
        head.await.unwrap_err().message,
        read_idle_timeout(10).message
    );
}

#[cfg(test)]
#[tokio::test(flavor = "current_thread")]
async fn response_read_idle_deadline_resets_on_backpressured_upload_io() {
    use crate::transport_http_wire::client::socket_reads::ReadCountingIo;
    use hyper_util::rt::TokioIo;
    use std::pin::Pin;
    use tokio::io::AsyncReadExt;

    let clock = Rc::new(crate::clock::SimClock::new());
    // Capacity is explicit, not an assumption about SO_SNDBUF or loopback.
    let (client, mut server) = tokio::io::duplex(1);
    let socket = SocketReads::default();
    let mut io = ReadCountingIo::new(TokioIo::new(client), socket.clone());
    let send = async move {
        for _ in 0..6 {
            let written = futures::future::poll_fn(|cx| {
                hyper::rt::Write::poll_write(Pin::new(&mut io), cx, b"x")
            })
            .await
            .unwrap();
            assert_eq!(written, 1);
        }
        // Upload complete, but the peer has not returned a response head.
        futures::future::pending::<Result<(), ErrorDetails>>().await
    };
    let mut head = Box::pin(await_response_head(
        clock.clone(),
        Some(10),
        WireProgress::new(Some(socket.clone())),
        false,
        send,
    ));
    assert!(futures::poll!(&mut head).is_pending());
    for step in 1..=5 {
        let mut byte = [0];
        server.read_exact(&mut byte).await.unwrap();
        assert_eq!(&byte, b"x");
        clock.advance_to(step * 9);
        assert!(futures::poll!(&mut head).is_pending());
        assert_eq!(socket.write_count(), (step + 1) as u64);
    }
    assert_eq!(clock.now_ns(), 45);
    clock.advance_to(55);
    assert_eq!(
        head.await.unwrap_err().message,
        read_idle_timeout(10).message
    );
}

#[cfg(test)]
#[tokio::test(flavor = "current_thread")]
async fn response_read_idle_deadline_resets_on_partial_head_progress() {
    const IDLE_NS: i64 = 1_000_000_000;

    use crate::transport_http_wire::client::socket_reads::ReadCountingIo;

    struct FragmentIo;

    impl hyper::rt::Read for FragmentIo {
        fn poll_read(
            self: std::pin::Pin<&mut Self>,
            _context: &mut Context<'_>,
            mut output: hyper::rt::ReadBufCursor<'_>,
        ) -> Poll<std::io::Result<()>> {
            output.put_slice(b"x");
            Poll::Ready(Ok(()))
        }
    }

    fn read_fragment(io: &mut ReadCountingIo<FragmentIo>) {
        let waker = futures::task::noop_waker();
        let mut context = Context::from_waker(&waker);
        let mut storage = [0; 1];
        let mut output = hyper::rt::ReadBuf::new(&mut storage);
        assert!(
            hyper::rt::Read::poll_read(std::pin::Pin::new(io), &mut context, output.unfilled(),)
                .is_ready()
        );
        assert_eq!(output.filled(), b"x");
    }

    // Each completed socket read is another partial-head fragment. Poll the
    // pending head explicitly so the old arm fires and lazily rearms from the
    // observed read, not from an unrelated outer request/manager deadline.
    let clock = Rc::new(crate::clock::SimClock::new());
    let socket = SocketReads::default();
    let mut io = ReadCountingIo::new(FragmentIo, socket.clone());
    let mut head = Box::pin(await_response_head(
        clock.clone(),
        Some(IDLE_NS),
        WireProgress::new(Some(socket.clone())),
        false,
        futures::future::pending::<Result<(), ErrorDetails>>(),
    ));
    assert!(futures::poll!(&mut head).is_pending());
    clock.advance_to(600_000_000);
    read_fragment(&mut io);
    assert_eq!(socket.read_count(), 1);
    assert!(futures::poll!(&mut head).is_pending());
    assert_eq!(clock.next_event_time(), Some(1_000_000_000));
    clock.advance_to(1_000_000_000);
    assert!(futures::poll!(&mut head).is_pending());
    assert_eq!(clock.next_event_time(), Some(1_600_000_000));

    clock.advance_to(1_200_000_000);
    read_fragment(&mut io);
    assert_eq!(socket.read_count(), 2);
    assert!(futures::poll!(&mut head).is_pending());
    clock.advance_to(1_600_000_000);
    assert!(futures::poll!(&mut head).is_pending());
    assert_eq!(clock.next_event_time(), Some(2_200_000_000));
    clock.advance_to(2_200_000_000);
    assert_eq!(
        head.await.unwrap_err().message,
        read_idle_timeout(IDLE_NS).message
    );

    // Negative control: the production fixed-head wrapper does not reset on
    // the same socket progress and must expire at its original 1 s budget.
    let clock = Rc::new(crate::clock::SimClock::new());
    let socket = SocketReads::default();
    let mut io = ReadCountingIo::new(FragmentIo, socket.clone());
    let send = await_response_head(
        clock.clone(),
        None,
        WireProgress::new(Some(socket.clone())),
        false,
        futures::future::pending::<Result<(), ErrorDetails>>(),
    );
    let mut fixed = Box::pin(with_timeout(clock.clone(), Some(IDLE_NS), send, || {
        ErrorDetails::timeout_after("response head", IDLE_NS)
    }));
    assert!(futures::poll!(&mut fixed).is_pending());
    clock.advance_to(600_000_000);
    read_fragment(&mut io);
    assert_eq!(socket.read_count(), 1);
    assert!(futures::poll!(&mut fixed).is_pending());
    clock.advance_to(1_000_000_000);
    assert_eq!(
        fixed.await.unwrap_err().message,
        "response head timeout after 1000000000ns"
    );
}

/// Response framing admitted by an SSE consumer before body collection.
#[derive(Clone, Copy, Debug, Default)]
pub enum SseResponsePolicy {
    /// Preserve ordinary HTTP fallback and configured body limits.
    #[default]
    Permissive,
    /// Feed successful JSON chunks to endpoint-owned processing independently of raw retention.
    ProjectedJson {
        /// Bound diagnostic non-success bodies; successful JSON has no wire-length bound here.
        max_error_body_bytes: u64,
        /// Optional raw-evidence tee budget. Exhaustion omits evidence, not the model response.
        max_retained_body_bytes: Option<usize>,
    },
    /// Require SSE on success and bound non-success bodies before collection.
    Required {
        /// Maximum error-body wire bytes; combined with any stricter client limit.
        max_error_body_bytes: u64,
        /// Maximum undecoded SSE frame bytes, before any delimiter is received.
        max_frame_bytes: usize,
        /// Parse a missing media type as bounded SSE; the consumer must validate
        /// provider frames and terminal completion before accepting the response.
        allows_missing_content_type: bool,
    },
}

/// Scratch accumulator for one retained response body. Chunks append into an
/// amortized buffer and the body enters the record once at flush, so retention
/// is linear in body size instead of copying the accumulated body per chunk.
/// The guard flushes on every exit, including a dropped read future, so partial
/// wire evidence survives both stream errors and an enclosing request timeout.
/// An active guard always produces exactly one response entry — even for an
/// empty drained body, matching the oracle-visible non-success and plain-body
/// contracts — unless retention was disabled or the limit discarded the body.
struct RetainedBody<'a> {
    record: &'a mut RequestRecord,
    content_type: Option<&'a str>,
    /// The raw `Content-Type` header, kept for its `charset` parameter. The
    /// exported `content_type` above is media-type only; the oracle's
    /// `ClientResponse.text()` decodes with this header's charset.
    raw_content_type: Option<&'a str>,
    binary: bool,
    retention: bool,
    omitted: bool,
    bytes: Vec<u8>,
    perf_ns: i64,
}

impl<'a> RetainedBody<'a> {
    fn new(
        record: &'a mut RequestRecord,
        content_type: Option<&'a str>,
        raw_content_type: Option<&'a str>,
        binary: bool,
        retention: bool,
    ) -> Self {
        RetainedBody {
            record,
            content_type,
            raw_content_type,
            binary,
            retention,
            omitted: false,
            bytes: Vec::new(),
            perf_ns: 0,
        }
    }

    /// Retain one chunk. `Ok(false)` discards the partial body because the
    /// retention limit is exhausted; an allocation failure under a configured
    /// limit reports the same way.
    fn retain(
        &mut self,
        chunk: &[u8],
        perf_ns: i64,
        limit: Option<usize>,
    ) -> Result<bool, ErrorDetails> {
        if chunk.is_empty() {
            return Ok(true);
        }
        if limit.is_some_and(|limit| {
            self.bytes
                .len()
                .checked_add(chunk.len())
                .is_none_or(|size| size > limit)
        }) {
            self.bytes = Vec::new();
            self.omitted = true;
            return Ok(false);
        }
        if self.bytes.try_reserve(chunk.len()).is_err() {
            if limit.is_some() {
                self.bytes = Vec::new();
                self.omitted = true;
                return Ok(false);
            }
            return Err(ErrorDetails::other("HTTP body capture allocation failed"));
        }
        self.bytes.extend_from_slice(chunk);
        self.perf_ns = perf_ns;
        Ok(true)
    }

    /// Stamp the entry time for a body that arrived with no non-empty chunk:
    /// the drained-empty contract dates the response at drain completion.
    fn finish(&mut self, perf_ns: i64) {
        if self.bytes.is_empty() {
            self.perf_ns = perf_ns;
        }
    }
}

impl Drop for RetainedBody<'_> {
    fn drop(&mut self) {
        // Exclusive record custody prevents another framing path from appending
        // while this body is buffered. Transfer once, without per-chunk copies.
        if !self.retention || self.omitted {
            return;
        }
        let mut bytes = std::mem::take(&mut self.bytes);
        bytes.shrink_to_fit();
        let bytes = Bytes::from(bytes);
        if self.binary {
            self.record.responses.push(Response::Binary(BinaryResponse {
                perf_ns: self.perf_ns,
                raw_bytes: bytes,
                content_type: self.content_type.map(str::to_owned),
            }));
            return;
        }
        // The oracle's `ClientResponse.text()` strict-decodes with the
        // effective charset (an explicit `charset` parameter, else UTF-8). A
        // body that fails that decode raises `UnicodeDecodeError` at capture:
        // the request is an error and retains no responses. A lossy fallback
        // would silently turn an errored request into a successful one.
        match decode_text_body(&bytes, self.raw_content_type) {
            Ok(text) => self.record.responses.push(Response::Text(TextResponse {
                perf_ns: self.perf_ns,
                text,
                body: bytes,
                content_type: self.content_type.map(str::to_owned),
            })),
            Err(error) => {
                self.record.error = Some(error);
            }
        }
    }
}

/// The effective charset of a `Content-Type` header, mirroring aiohttp's
/// `ClientResponse.get_encoding()`: an explicit `charset` parameter wins; an
/// absent or unrecognized label falls through to UTF-8.
fn effective_charset(content_type: Option<&str>) -> &'static encoding_rs::Encoding {
    content_type
        .and_then(charset_parameter)
        .and_then(|label| encoding_rs::Encoding::for_label(label.as_bytes()))
        .unwrap_or(encoding_rs::UTF_8)
}

/// Extract a `charset` parameter value from a raw `Content-Type` header.
fn charset_parameter(content_type: &str) -> Option<&str> {
    content_type.split(';').skip(1).find_map(|parameter| {
        let (name, value) = parameter.split_once('=')?;
        name.trim()
            .eq_ignore_ascii_case("charset")
            .then(|| value.trim().trim_matches('"'))
    })
}

/// Strictly decode a text body with its effective charset, matching the
/// oracle's `ClientResponse.text()`. `None` is the oracle's
/// `UnicodeDecodeError`: the body is not valid in that charset.
fn decode_text_body(bytes: &[u8], raw_content_type: Option<&str>) -> Result<String, ErrorDetails> {
    let encoding = effective_charset(raw_content_type);
    match encoding.decode_without_bom_handling_and_without_replacement(bytes) {
        Some(text) => Ok(text.into_owned()),
        None => Err(ErrorDetails::from_exception_parts(
            ErrorKind::Decode,
            "UnicodeDecodeError",
            &format!(
                "UnicodeDecodeError('{}', {bytes:?}, 0, {}, 'invalid start byte')",
                encoding.name(),
                bytes.len().min(1)
            ),
            None,
            vec!["UnicodeDecodeError".to_owned()],
        )),
    }
}

/// Backpressured significance/observation hook for decoded SSE messages.
pub trait SseMessageFilter {
    /// Framing and error-body bounds enforced before invoking the frame filter.
    fn response_policy(&self) -> SseResponsePolicy {
        SseResponsePolicy::Permissive
    }

    /// Optional observation of the captured client HTTP-start boundary.
    ///
    /// The transport invokes the returned callback exactly once with the same
    /// clock value it stamps as `RequestRecord::start_ns`, immediately before
    /// the request is sent. A finite-replay dependency edge anchored to a
    /// predecessor's dispatch uses this value; it is not server admission and
    /// is never the credit-issuance time. The default observes nothing.
    fn on_transport_start(&self) -> Option<&dyn Fn(i64)> {
        None
    }

    /// Consume one successful JSON-body chunk without requiring transport-owned buffering.
    fn on_json_chunk(&mut self, _bytes: &[u8]) -> Result<(), ErrorDetails> {
        Err(ErrorDetails::other(
            "projected JSON requires a body consumer",
        ))
    }

    /// Validate the end of a successful projected JSON body.
    fn finish_json(&mut self, _perf_ns: i64) -> Result<(), ErrorDetails> {
        Err(ErrorDetails::other(
            "projected JSON requires a body consumer",
        ))
    }

    /// Raw retention exhausted its independent budget; semantic processing continues.
    fn on_json_raw_omitted(&mut self) {}

    /// Record a safety failure rejected by the reader before parsing a frame.
    fn on_frame_limit_exceeded(&mut self) {}

    /// Whether the transport appends each decoded frame to the record's
    /// response vector.
    ///
    /// A filter that folds every frame into its own running reduction as the
    /// frame arrives returns `false`: the reduction already owns the evidence,
    /// so retaining the frame would duplicate it for the whole stream. The
    /// frame is still delivered to [`Self::start_send`] first, so a folding
    /// filter observes exactly the same message sequence as a retaining one.
    fn retains_frames(&self) -> bool {
        true
    }

    /// Remaining allowance for the entire retained record vector, after field payloads.
    /// `None` preserves the ordinary unbounded recorder behavior.
    fn remaining_record_bytes(&self) -> Option<usize> {
        None
    }

    /// Charge record-vector capacity before reserving and again against actual capacity.
    fn on_record_capacity(&mut self, _capacity_bytes: usize) -> Result<(), ErrorDetails> {
        Ok(())
    }

    /// Whether the reader must poll capacity between decoded frames.
    fn is_backpressured(&self) -> bool {
        true
    }

    /// Reserve downstream capacity for the next message.
    fn poll_ready(&mut self, context: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>>;

    /// Observe one ready message and report whether one-shot filtering is complete.
    ///
    /// Backpressured filters are still invoked for every frame; the completion
    /// signal only lets the synchronous fast path stop its first-token search.
    fn start_send(&mut self, ttft_ns: i64, message: &SseMessage) -> Result<bool, ErrorDetails>;
}

/// Adapt a synchronous first-token predicate to the SSE message filter boundary.
pub struct SynchronousSseMessageFilter<F>(F);

impl<F> SynchronousSseMessageFilter<F> {
    /// Wrap a predicate without enabling downstream backpressure.
    pub fn new(filter: F) -> Self {
        Self(filter)
    }
}

impl<F> SseMessageFilter for SynchronousSseMessageFilter<F>
where
    F: FnMut(i64, &SseMessage) -> bool,
{
    fn is_backpressured(&self) -> bool {
        false
    }

    fn poll_ready(&mut self, _context: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(&mut self, ttft_ns: i64, message: &SseMessage) -> Result<bool, ErrorDetails> {
        Ok((self.0)(ttft_ns, message))
    }
}

fn retain_sse_message<F: SseMessageFilter + ?Sized>(
    filter: &mut F,
    responses: &mut Vec<Response>,
    message: SseMessage,
) -> Result<(), ErrorDetails> {
    if !filter.retains_frames() {
        // The filter folded this frame into its own reduction on `start_send`;
        // retaining it would keep a second copy of the whole stream alive.
        return Ok(());
    }
    if let Some(available) = filter.remaining_record_bytes() {
        let slot_bytes = std::mem::size_of::<Response>();
        let required = responses.len().checked_add(1).ok_or_else(|| {
            filter.on_frame_limit_exceeded();
            ErrorDetails::sse("chat response record allocation overflow")
        })?;
        let max_slots = available / slot_bytes;
        if required > max_slots {
            filter.on_frame_limit_exceeded();
            return Err(ErrorDetails::sse(
                "chat response record allocation envelope exceeded",
            ));
        }
        if required > responses.capacity() {
            let desired = responses
                .capacity()
                .saturating_mul(2)
                .max(4)
                .max(required)
                .min(max_slots);
            let capacity_bytes = desired.checked_mul(slot_bytes).ok_or_else(|| {
                filter.on_frame_limit_exceeded();
                ErrorDetails::sse("chat response record allocation overflow")
            })?;
            filter.on_record_capacity(capacity_bytes)?;
            responses
                .try_reserve_exact(desired - responses.len())
                .map_err(|_| {
                    filter.on_frame_limit_exceeded();
                    ErrorDetails::sse("chat response record allocation failed")
                })?;
        }
        let actual_bytes = responses
            .capacity()
            .checked_mul(slot_bytes)
            .ok_or_else(|| {
                filter.on_frame_limit_exceeded();
                ErrorDetails::sse("chat response record allocation overflow")
            })?;
        if actual_bytes > available {
            filter.on_frame_limit_exceeded();
            return Err(ErrorDetails::sse(
                "chat response record allocation envelope exceeded",
            ));
        }
        filter.on_record_capacity(actual_bytes)?;
    }
    responses.push(Response::Sse(message));
    Ok(())
}

struct RecordingSseHandler<'a, F>
where
    F: SseMessageFilter + ?Sized,
{
    start_ns: i64,
    filter: &'a mut F,
    responses: &'a mut Vec<Response>,
}

impl<F> SseMessageHandler for RecordingSseHandler<'_, F>
where
    F: SseMessageFilter + ?Sized,
{
    fn on_frame_limit_exceeded(&mut self) {
        self.filter.on_frame_limit_exceeded();
    }

    fn poll_ready(&mut self, context: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
        self.filter.poll_ready(context)
    }

    fn start_send(&mut self, message: SseMessage) -> Result<(), ErrorDetails> {
        let filtered = self
            .filter
            .start_send(message.perf_ns - self.start_ns, &message);
        retain_sse_message(self.filter, self.responses, message)?;
        filtered.map(|_| ())
    }
}

/// Non-backpressured handler that records every message and stops filtering
/// after the first significant token.
///
/// The fallible handler preserves errors from external filters instead of
/// converting them into panics.
struct FirstTokenSseHandler<'a, F>
where
    F: SseMessageFilter + ?Sized,
{
    start_ns: i64,
    first_seen: bool,
    filter: &'a mut F,
    responses: &'a mut Vec<Response>,
}
impl<F> SseMessageHandler for FirstTokenSseHandler<'_, F>
where
    F: SseMessageFilter + ?Sized,
{
    fn on_frame_limit_exceeded(&mut self) {
        self.filter.on_frame_limit_exceeded();
    }

    fn poll_ready(&mut self, _context: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(&mut self, message: SseMessage) -> Result<(), ErrorDetails> {
        let filtered = if self.first_seen {
            Ok(false)
        } else {
            self.filter
                .start_send(message.perf_ns - self.start_ns, &message)
        };
        retain_sse_message(self.filter, self.responses, message)?;
        self.first_seen |= filtered?;
        Ok(())
    }
}

/// The origin-form request target aiohttp sends: the URL path plus `?query`.
fn request_target_text(url: &Url) -> String {
    match url.query() {
        Some(query) => format!("{}?{}", url.path(), query),
        None => url.path().to_string(),
    }
}

/// One memoised origin-form request target and the URL components it came from.
struct RequestTarget {
    path: Box<str>,
    query: Option<Box<str>>,
    parsed: http::uri::PathAndQuery,
}

impl RequestTarget {
    fn matches(&self, path: &str, query: Option<&str>) -> bool {
        self.path.as_ref() == path && self.query.as_deref() == query
    }
}

/// Distinct request targets memoised per client; further targets are rebuilt
/// and used without being retained.
const MAX_CACHED_TARGETS: usize = 8;

/// Memoised origin-form request targets, in hyper's parsed form.
///
/// A run re-sends one endpoint URL for every request, so rebuilding the
/// `path?query` text, re-parsing it into a [`http::Uri`] and dropping both on
/// every dispatch is pure per-request work. The target is a pure function of the
/// URL's own path and query, so it is memoised and matched against borrowed
/// strings: a hit neither allocates nor parses. The last hit is checked first,
/// which is the common case for a single-endpoint run.
#[derive(Default)]
struct RequestTargetCache {
    targets: RefCell<Vec<RequestTarget>>,
    last_hit: Cell<Option<usize>>,
}

impl RequestTargetCache {
    /// The parsed request target for `url`, or `None` when it is not a valid
    /// origin-form target (the caller then reports it exactly as before).
    fn path_and_query(&self, url: &Url) -> Option<http::uri::PathAndQuery> {
        let path = url.path();
        let query = url.query();
        {
            let targets = self.targets.borrow();
            if let Some(index) = self.last_hit.get()
                && let Some(target) = targets.get(index)
                && target.matches(path, query)
            {
                return Some(target.parsed.clone());
            }
            if let Some(index) = targets.iter().position(|t| t.matches(path, query)) {
                self.last_hit.set(Some(index));
                return Some(targets[index].parsed.clone());
            }
        }
        let parsed = http::uri::PathAndQuery::try_from(request_target_text(url)).ok()?;
        let mut targets = self.targets.borrow_mut();
        if targets.len() < MAX_CACHED_TARGETS {
            self.last_hit.set(Some(targets.len()));
            targets.push(RequestTarget {
                path: path.into(),
                query: query.map(Into::into),
                parsed: parsed.clone(),
            });
        } else {
            self.last_hit.set(None);
        }
        Some(parsed)
    }
}

pub struct HttpClient {
    clock: Rc<dyn Clock>,
    cfg: ClientConfig,
    /// HTTP/1.1 spelling extensions, memoised per spelling set. Pure
    /// memoisation: a request's spelling is a function of its own headers.
    case_cache: HeaderCaseCache,
    /// Origin-form request targets, memoised per URL path and query.
    target_cache: RequestTargetCache,
    /// The `Host` header value of the previous request's authority. A run
    /// dials one endpoint for every request, so this avoids rebuilding (and
    /// dropping) an identical header value on every dispatch.
    host_cache: RefCell<Option<CachedHost>>,
}

/// A memoised `Host` header value and the authority it was built from.
struct CachedHost {
    host: Box<str>,
    port: Option<u16>,
    value: HeaderValue,
}

impl CachedHost {
    fn matches(&self, url: &Url) -> bool {
        self.port == url.port() && self.host.as_ref() == url.host_str().unwrap_or_default()
    }
}

impl HttpClient {
    pub fn new(clock: Rc<dyn Clock>, cfg: ClientConfig) -> Self {
        Self {
            clock,
            cfg,
            case_cache: HeaderCaseCache::default(),
            target_cache: RequestTargetCache::default(),
            host_cache: RefCell::new(None),
        }
    }

    /// Send a POST request and record the response + timing.
    pub async fn request(
        &self,
        url: &Url,
        headers: &HeaderList,
        body: impl Into<WireBody>,
        streaming: bool,
        on_first_token: impl FnMut(i64),
    ) -> RequestRecord {
        self.request_with_method(Method::POST, url, headers, body, streaming, on_first_token)
            .await
    }

    /// Send a request with an explicit HTTP method and record response timing.
    pub async fn request_with_method(
        &self,
        method: Method,
        url: &Url,
        headers: &HeaderList,
        body: impl Into<WireBody>,
        streaming: bool,
        on_first_token: impl FnMut(i64),
    ) -> RequestRecord {
        let headers = match WireHeaders::from_header_list(headers) {
            Ok(headers) => headers,
            Err(error) => {
                let start_ns = self.clock.now_ns();
                let mut record = RequestRecord::started(start_ns);
                record.error = Some(error);
                record.end_ns = Some(self.clock.now_ns());
                return record;
            }
        };
        let completion = Rc::new(SendCompletion::new());
        self.request_with_method_and_completion(
            method,
            url,
            &headers,
            body,
            streaming,
            on_first_token,
            completion,
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn request_with_method_and_completion(
        &self,
        method: Method,
        url: &Url,
        headers: &WireHeaders,
        body: impl Into<WireBody>,
        streaming: bool,
        mut on_first_token: impl FnMut(i64),
        completion: Rc<SendCompletion>,
    ) -> RequestRecord {
        let start_ns = self.clock.now_ns();
        let mut record = RequestRecord::started(start_ns);
        let mut trace = TraceData {
            request_send_start_ns: Some(start_ns),
            ..TraceData::default()
        };
        let mut first_token_filter =
            SynchronousSseMessageFilter::new(|ttft_ns: i64, _message: &SseMessage| {
                on_first_token(ttft_ns);
                true
            });

        let body = body.into();
        let body_len = body.len();
        let result = async {
            let (mut sender, _sock) =
                establish(url, &self.cfg, self.clock.clone(), &mut trace).await?;
            self.dispatch_with_method_and_completion(
                method,
                &mut sender,
                url,
                headers,
                body,
                streaming,
                StreamFraming::Sse,
                &mut trace,
                &mut record,
                &mut first_token_filter,
                body_len,
                completion,
            )
            .await
        }
        .await;

        if let Err(e) = result {
            trace.error_timestamp_ns = Some(self.clock.now_ns());
            record.error = Some(e);
        }
        record.end_ns = Some(self.clock.now_ns());
        record.trace = Some(trace);
        record
    }

    /// Build a request with an explicit method. Dataset/control-plane GETs use
    /// this path while benchmark inference keeps the POST-specialized wrappers.
    ///
    /// Materializes the request's [`WireHeaders`]: `Host` first (the URL
    /// authority unless the request carries its own, which aiohttp also keeps
    /// first), then every header in plan order; on HTTP/1.1 the request also
    /// carries the hyper case extension for exactly these spellings.
    fn build_request_with_method(
        &self,
        sender: &Sender,
        method: Method,
        url: &Url,
        headers: &WireHeaders,
        body: impl Into<WireBody>,
        completion: Rc<SendCompletion>,
    ) -> Result<hyper::Request<TimedBody<WireBody>>, ErrorDetails> {
        let builder = hyper::Request::builder().method(method);
        let mut builder = match self.target_cache.path_and_query(url) {
            Some(target) => builder.uri(target),
            // A parsed `url::Url` path and query are already percent-encoded, so
            // this arm is unreachable in practice. Hand the builder the unparsed
            // text anyway and let it report exactly the rejection it always has.
            None => builder.uri(request_target_text(url)),
        };
        let map = builder
            .headers_mut()
            .ok_or_else(|| ErrorDetails::other("request builder rejected headers"))?;
        map.reserve(headers.len() + 1);
        let host = match headers.get(&hyper::header::HOST) {
            Some(host) => host.clone(),
            None => self.host_value(url)?,
        };
        map.insert(hyper::header::HOST, host);
        for (name, value) in headers.iter() {
            if name != hyper::header::HOST {
                map.append(name.clone(), value.clone());
            }
        }
        if !sender.is_multiplexed() {
            let extensions = self.case_cache.extensions(headers)?;
            builder
                .extensions_mut()
                .ok_or_else(|| ErrorDetails::other("request builder rejected extensions"))?
                .extend(extensions);
        }
        builder
            .body(TimedBody::with_completion(
                body.into(),
                self.clock.clone(),
                completion,
            ))
            .map_err(|e| ErrorDetails::other(format!("build request: {e}")))
    }

    /// The `Host` header value for `url`, memoised for the previous authority.
    ///
    /// `host_header` builds a fresh `String` for every request, which is pure
    /// per-request work when the run dials one endpoint. A changed authority
    /// rebuilds and replaces the cached value.
    fn host_value(&self, url: &Url) -> Result<HeaderValue, ErrorDetails> {
        if let Some(cached) = self.host_cache.borrow().as_ref()
            && cached.matches(url)
        {
            return Ok(cached.value.clone());
        }
        let value = http::HeaderValue::try_from(host_header(url))
            .map_err(|error| ErrorDetails::other(format!("invalid Host header: {error}")))?;
        *self.host_cache.borrow_mut() = Some(CachedHost {
            host: url.host_str().unwrap_or_default().into(),
            port: url.port(),
            value: value.clone(),
        });
        Ok(value)
    }

    /// Dispatch a request over an already-established (or pooled) `sender`,
    /// recording send/response timing into `trace`/`record`. Does not establish
    /// or close the connection, so the caller can return `sender` to a pool for
    /// reuse. Connect/DNS/reuse timings are expected to be pre-filled in `trace`.
    ///
    /// Enforces `cfg.request_timeout_ns` (when set to a positive value) around
    /// the whole send + response phase by racing it against a [`Clock`] timer. A
    /// `None`/non-positive timeout means "no deadline" — the un-raced hot path.
    #[allow(clippy::too_many_arguments)]
    pub async fn dispatch(
        &self,
        sender: &mut Sender,
        url: &Url,
        headers: &WireHeaders,
        body: impl Into<WireBody>,
        streaming: bool,
        trace: &mut TraceData,
        record: &mut RequestRecord,
        on_first_token: &mut impl FnMut(i64),
        body_len: usize,
    ) -> Result<(), ErrorDetails> {
        self.dispatch_with_method_and_framing(
            Method::POST,
            sender,
            url,
            headers,
            body,
            streaming,
            StreamFraming::Sse,
            trace,
            record,
            on_first_token,
            body_len,
        )
        .await
    }

    /// Dispatch with an explicit HTTP method, streaming response framing, and
    /// completion signal, over an established connection.
    #[allow(clippy::too_many_arguments)]
    pub async fn dispatch_with_method_and_framing(
        &self,
        method: Method,
        sender: &mut Sender,
        url: &Url,
        headers: &WireHeaders,
        body: impl Into<WireBody>,
        streaming: bool,
        framing: StreamFraming,
        trace: &mut TraceData,
        record: &mut RequestRecord,
        on_first_token: &mut impl FnMut(i64),
        body_len: usize,
    ) -> Result<(), ErrorDetails> {
        let mut first_token_filter =
            SynchronousSseMessageFilter::new(|ttft_ns: i64, _message: &SseMessage| {
                on_first_token(ttft_ns);
                true
            });
        self.dispatch_with_method_and_completion(
            method,
            sender,
            url,
            headers,
            body,
            streaming,
            framing,
            trace,
            record,
            &mut first_token_filter,
            body_len,
            Rc::new(SendCompletion::new()),
        )
        .await
    }

    /// Dispatch with a caller-owned send-completion signal. The transport
    /// facade uses this to arm cancellation only after the complete body is sent.
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn dispatch_with_method_and_completion(
        &self,
        method: Method,
        sender: &mut Sender,
        url: &Url,
        headers: &WireHeaders,
        body: impl Into<WireBody>,
        streaming: bool,
        framing: StreamFraming,
        trace: &mut TraceData,
        record: &mut RequestRecord,
        first_token_filter: &mut impl SseMessageFilter,
        body_len: usize,
        completion: Rc<SendCompletion>,
    ) -> Result<(), ErrorDetails> {
        self.dispatch_with_method_and_completion_timeout(
            method,
            sender,
            url,
            headers,
            body,
            streaming,
            framing,
            trace,
            record,
            first_token_filter,
            body_len,
            completion,
            self.cfg.request_timeout_ns,
            self.cfg.max_response_body_bytes,
            |_, _| false,
        )
        .await
    }

    /// Dispatch with a caller-supplied remaining request budget.
    ///
    /// [`HttpTransport`](crate::transport_http_wire::transport::http_transport::HttpTransport) uses
    /// this after connection acquisition so Config-v2's one absolute timeout
    /// cannot restart for the response phase. Other callers retain the
    /// client-wide `request_timeout_ns` through
    /// [`dispatch_with_method_and_completion`](Self::dispatch_with_method_and_completion).
    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn dispatch_with_method_and_completion_timeout(
        &self,
        method: Method,
        sender: &mut Sender,
        url: &Url,
        headers: &WireHeaders,
        body: impl Into<WireBody>,
        streaming: bool,
        framing: StreamFraming,
        trace: &mut TraceData,
        record: &mut RequestRecord,
        first_token_filter: &mut impl SseMessageFilter,
        body_len: usize,
        completion: Rc<SendCompletion>,
        timeout_ns: Option<i64>,
        max_response_body_bytes: Option<u64>,
        skip_redirect_body: impl Fn(u16, &HeaderMap) -> bool,
    ) -> Result<(), ErrorDetails> {
        // A zero/None request timeout means "no deadline" — `with_timeout` takes
        // the un-raced path so the high-throughput dispatch stays overhead-free.
        with_timeout(
            self.clock.clone(),
            timeout_ns,
            self.dispatch_inner(
                method,
                sender,
                url,
                headers,
                body,
                streaming,
                framing,
                trace,
                record,
                first_token_filter,
                body_len,
                completion,
                max_response_body_bytes,
                skip_redirect_body,
            ),
            || ErrorDetails::timeout_after("request", timeout_ns.unwrap_or_default()),
        )
        .await
    }

    #[allow(clippy::too_many_arguments)]
    async fn dispatch_inner(
        &self,
        method: Method,
        sender: &mut Sender,
        url: &Url,
        headers: &WireHeaders,
        body: impl Into<WireBody>,
        streaming: bool,
        framing: StreamFraming,
        trace: &mut TraceData,
        record: &mut RequestRecord,
        first_token_filter: &mut impl SseMessageFilter,
        body_len: usize,
        completion: Rc<SendCompletion>,
        max_response_body_bytes: Option<u64>,
        skip_redirect_body: impl Fn(u16, &HeaderMap) -> bool,
    ) -> Result<(), ErrorDetails> {
        // The response-reader selection below keys the AWS eventstream reader
        // on POST; capture it before the request builder consumes `method`.
        let is_post = method == Method::POST;
        // Time when the request body is fully written (end-of-stream), captured
        // by TimedBody — the real "send complete", distinct from response-headers.
        let req =
            self.build_request_with_method(sender, method, url, headers, body, completion.clone())?;

        if trace.request_send_start_ns.is_none() {
            trace.request_send_start_ns = Some(self.clock.now_ns());
        }
        // Two independent response-head policies compose here. The benchmark's
        // `head_idle_timeout_ns` follows wire progress on HTTP/1 (HTTP/2 uses
        // its disclosed fixed ceiling), while `response_head_timeout_ns` is a
        // fixed budget for callers such as dataset fetches. Either can be
        // unset; when both are set, the first expiry wins with its own
        // diagnostic. Both start after lease acquisition, so pool queueing is
        // not charged, and both span `Sender::send`, including the upload.
        // A multiplexed connection's reads belong to every stream on it, so
        // only a non-multiplexed connection can report this response's own
        // wire progress during the head wait.
        let multiplexed = sender.is_multiplexed();
        let head_progress = WireProgress::new((!multiplexed).then(|| sender.reads()));
        let send = await_response_head(
            self.clock.clone(),
            self.cfg.head_idle_timeout_ns,
            head_progress,
            multiplexed,
            sender.send(req),
        );
        let head_timeout_ns = self.cfg.response_head_timeout_ns;
        let resp = with_timeout(self.clock.clone(), head_timeout_ns, send, || {
            ErrorDetails::timeout_after("response head", head_timeout_ns.unwrap_or_default())
        })
        .await?;
        let hdr_ns = self.clock.now_ns();
        let send_end = completion.sent_ns().unwrap_or(hdr_ns);
        trace.request_send_end_ns = Some(send_end);
        trace.request_headers_sent_ns = completion.headers_ns().or(Some(send_end));
        trace.request_bytes_total = body_len as u64;
        trace.request_chunks_count = 1;
        if self.cfg.collect_trace_chunks {
            trace.request_chunks.push((send_end, body_len as u64));
        }
        trace.response_headers_received_ns = Some(hdr_ns);

        let status = resp.status();
        let reason = resp
            .extensions()
            .get::<hyper::ext::ReasonPhrase>()
            .map(|reason| String::from_utf8_lossy(reason.as_bytes()).into_owned())
            .unwrap_or_else(|| status.canonical_reason().unwrap_or("").to_owned());
        record.status = Some(status.as_u16());
        record.response_headers = resp
            .headers()
            .iter()
            .filter_map(|(name, value)| {
                value
                    .to_str()
                    .ok()
                    .map(|value| (name.as_str().to_string(), value.to_string()))
            })
            .collect();
        // Retry-After is policy input even when raw capture is disabled. The
        // ordinary map conversion drops non-text values and collapses duplicates;
        // preserve an unparseable representation rather than retrying early.
        // A 2xx body can still fail before content and become retryable.
        if status.is_success()
            || status == hyper::StatusCode::TOO_MANY_REQUESTS
            || status.is_server_error()
        {
            let mut retry_values = resp.headers().get_all(hyper::header::RETRY_AFTER).iter();
            if let Some(first) = retry_values.next() {
                let mut retry_after = String::from_utf8_lossy(first.as_bytes()).into_owned();
                for value in retry_values {
                    retry_after.push_str(", ");
                    retry_after.push_str(&String::from_utf8_lossy(value.as_bytes()));
                }
                record
                    .response_headers
                    .insert("retry-after".to_owned(), retry_after);
            }
        }
        // The record is a map, so it cannot represent conflicting Location
        // fields. Do not follow an arbitrarily chosen value from that map.
        if status.is_redirection()
            && resp
                .headers()
                .get_all(hyper::header::LOCATION)
                .iter()
                .count()
                > 1
        {
            record.response_headers.remove("location");
        }
        trace.response_status_code = Some(status.as_u16());
        trace.response_reason = Some(reason.clone());

        record.recv_start_ns = Some(self.clock.now_ns());

        // Borrow the media type instead of copying it: the header value is
        // only inspected, and the response is consumed later in this function.
        let content_type_header = resp.headers().get(hyper::header::CONTENT_TYPE).cloned();
        let content_type = content_type_header
            .as_ref()
            .and_then(|value| value.to_str().ok());
        let response_policy = first_token_filter.response_policy();
        // Permissive framing is streaming-only while the SSE framing decision remains pending.
        // Authored streaming retains SSE after a 301/302/303 redirect rewrites
        // the current hop to GET; the actual hop method, body, and entity
        // headers still follow redirect semantics. Every non-stream POST keeps
        // its response as text, including a direct or 307/308 terminal POST.
        //
        // `Required` keeps its authored streaming gate (that policy is only
        // produced for a streaming request) and its declared allowance for a
        // missing media type. `ProjectedJson` is a native-only non-streaming
        // capture mode and keeps its whole-body JSON projection.
        let is_sse =
            match response_policy {
                SseResponsePolicy::Permissive => {
                    streaming
                        && content_type.is_some_and(|content_type| {
                            content_type.get(.."text/event-stream".len()).is_some_and(
                                |media_type| media_type.eq_ignore_ascii_case("text/event-stream"),
                            )
                        })
                }
                SseResponsePolicy::ProjectedJson { .. } => false,
                SseResponsePolicy::Required {
                    allows_missing_content_type,
                    ..
                } => {
                    streaming
                        && content_type
                            .map(|content_type| {
                                content_type.split(';').next().is_some_and(|media_type| {
                                    media_type.trim().eq_ignore_ascii_case("text/event-stream")
                                })
                            })
                            .unwrap_or(allows_missing_content_type)
                }
            };
        // The AWS eventstream reader is selected by the response media type
        // alone on a POST — never by `--streaming` (a response arriving as
        // `application/vnd.amazon.eventstream` decodes as eventstream either
        // way). aiohttp's `content_type` is parameter-stripped, so compare
        // the media type without parameters.
        let is_eventstream = is_post
            && content_type
                .and_then(|c| c.split(';').next())
                .is_some_and(|media_type| {
                    media_type
                        .trim()
                        .eq_ignore_ascii_case("application/vnd.amazon.eventstream")
                });
        let is_ndjson = streaming && framing == StreamFraming::Ndjson;
        // This gate reproduces the oracle's streamed-activity gate exactly: a
        // successful POST whose normalized response media type is SSE or AWS
        // eventstream. It is deliberately independent of `is_sse`, which
        // applies response-policy rules (including the authored streaming gate
        // shared by the default framing and Required policies) the oracle's
        // counter does not. NDJSON delivery
        // increments `STREAM_PROGRESS` separately, from the NDJSON reader.
        let counts_stream_progress = is_post
            && status.is_success()
            && content_type
                .and_then(|content_type| content_type.split(';').next())
                .is_some_and(|media_type| {
                    let media_type = media_type.trim();
                    media_type.eq_ignore_ascii_case("text/event-stream")
                        || media_type.eq_ignore_ascii_case("application/vnd.amazon.eventstream")
                });

        let required_error_limit = match response_policy {
            SseResponsePolicy::Permissive => None,
            SseResponsePolicy::ProjectedJson {
                max_error_body_bytes,
                ..
            } => (!status.is_success()).then_some(max_error_body_bytes),
            SseResponsePolicy::Required {
                max_error_body_bytes,
                ..
            } => {
                if status.is_success() && !is_sse {
                    return Err(ErrorDetails::sse(
                        "response requires text/event-stream framing",
                    ));
                }
                (!status.is_success()).then_some(max_error_body_bytes)
            }
        };
        let max_response_body_bytes = [
            self.cfg.max_response_body_bytes,
            max_response_body_bytes,
            required_error_limit,
        ]
        .into_iter()
        .flatten()
        .min();
        let body_limit_error = move |error: ErrorDetails| {
            policy_body_limit_error(&response_policy, required_error_limit, error)
        };
        if let Err(error) = check_declared_body_length(resp.headers(), max_response_body_bytes) {
            return Err(body_limit_error(error));
        }
        if status.is_redirection() && skip_redirect_body(status.as_u16(), resp.headers()) {
            // The facade has proved this hop can be followed. Drop the unread
            // body and its H1 lease rather than waiting for an unbounded stream.
            let mut error = ErrorDetails::http(status.as_u16(), "");
            error.report_type_override = Some(ReportTypeOverride::Endpoint(reason));
            return Err(error);
        }

        let read_clock = SocketReadClock::for_response(&resp, self.clock.clone());
        // One chunk per drain of the connection's socket reads, as aiohttp's
        // `iter_any()` yields, before trace accounting and frame parsing.
        let reads = socket_reads(&resp);
        // The body deadline's wire-progress boundary: the connection's reads
        // (non-multiplexed only) plus every frame handed over here, before
        // `SocketReadBatches` drops empty frames and before gzip decodes.
        let progress = WireProgress::new(reads.clone().filter(|_| !multiplexed));
        // Gzip decodes each regrouped read, as aiohttp feeds every
        // socket read to its decompressor before `iter_any()` yields it.
        let decode_gzip = crate::transport_http_wire::client::gzip::is_gzip(resp.headers());
        let body_stream = oracle_body_stream(
            FrameProgress {
                inner: resp.into_body().into_data_stream(),
                progress: progress.clone(),
            },
            reads,
            decode_gzip,
        );
        let clock_map = read_clock.clone();
        let collect_chunks = self.cfg.collect_trace_chunks;
        let mut observed_body_bytes = 0_u64;
        let trace_map = &mut *trace;
        let timed = body_stream.map(move |item| match item {
            Ok(bytes) => {
                let timestamp_ns = clock_map.now_ns();
                observe_response_chunk(trace_map, timestamp_ns, bytes.len(), collect_chunks);
                if counts_stream_progress {
                    crate::model::exchange::measure::STREAM_PROGRESS.note_chunk();
                }
                observe_body_chunk(
                    &mut observed_body_bytes,
                    bytes.len(),
                    max_response_body_bytes,
                )
                .map_err(body_limit_error)?;
                Ok(bytes)
            }
            Err(error) => Err(error),
        });

        // Stamp the exact body end where the byte stream terminates, before any
        // branch parses, retains or finalizes it. The value is published only
        // after the branch itself succeeds (below).
        let body_eof_at = Rc::new(Cell::new(None));
        let timed = BodyEofProbe {
            inner: read_idle_stream(
                timed,
                self.clock.clone(),
                self.cfg.read_idle_timeout_ns,
                progress,
            ),
            clock: self.clock.clone(),
            at: body_eof_at.clone(),
        };

        if !status.is_success() {
            let index = record.responses.len();
            let mut retained = RetainedBody::new(record, content_type, content_type, false, true);
            let collected = async {
                futures::pin_mut!(timed);
                while let Some(chunk) = timed.next().await {
                    let chunk = chunk?;
                    retained.retain(&chunk, self.clock.now_ns(), None)?;
                }
                Ok::<(), ErrorDetails>(())
            }
            .await;
            // Flush before surfacing a stream error so the partial body
            // remains as wire evidence.
            retained.finish(self.clock.now_ns());
            drop(retained);
            collected?;
            // Native raw evidence retains the actual non-success body. The
            // AgentX projection applies its omission policy at the writer.
            let text = match record.responses.get(index) {
                Some(Response::Text(response)) => response.text.clone(),
                _ => String::new(),
            };
            // A redirect body is server-selected and may echo credentials — a
            // presigned URL, for instance — which no configured-secret
            // redaction can recognise. The followable-hop path above already
            // exports an empty message, so a non-followable redirect must not
            // carry its body into the diagnostic either. The body stays in the
            // retained wire evidence; the AgentX projection's omission policy
            // governs what is exported from it.
            let text = if status.is_redirection() {
                String::new()
            } else {
                text
            };
            // Body fully drained above, so the H1 connection is clean and can be
            // pooled even though we surface the HTTP failure to the caller.
            record.reusable_connection = true;
            let mut error = ErrorDetails::http(status.as_u16(), text);
            error.report_type_override = Some(ReportTypeOverride::Endpoint(reason));
            return Err(error);
        }

        if let SseResponsePolicy::ProjectedJson {
            max_retained_body_bytes,
            ..
        } = response_policy
        {
            let mut retains_raw = max_retained_body_bytes.is_some();
            let mut retained =
                RetainedBody::new(record, content_type, content_type, false, retains_raw);
            let processed = async {
                futures::pin_mut!(timed);
                while let Some(chunk) = timed.next().await {
                    let chunk = chunk?;
                    // Independent wire evidence survives semantic rejection.
                    if retains_raw {
                        retains_raw = retained.retain(
                            &chunk,
                            self.clock.now_ns(),
                            max_retained_body_bytes,
                        )?;
                        if !retains_raw {
                            first_token_filter.on_json_raw_omitted();
                        }
                    }
                    // Production is marked before fallible semantic parsing.
                    first_token_filter.on_json_chunk(&chunk)?;
                }
                first_token_filter.finish_json(self.clock.now_ns())
            }
            .await;
            retained.finish(self.clock.now_ns());
            drop(retained);
            processed?;
        } else if is_ndjson {
            let sse_result = if first_token_filter.is_backpressured() {
                let mut handler = RecordingSseHandler {
                    start_ns: record.start_ns,
                    filter: first_token_filter,
                    responses: &mut record.responses,
                };
                crate::transport_http_wire::ndjson::read_ndjson_as_sse_with_handler(
                    timed,
                    read_clock.clone(),
                    self.cfg.sse_error_policy,
                    &mut handler,
                )
                .await
            } else {
                let mut handler = FirstTokenSseHandler {
                    start_ns: record.start_ns,
                    first_seen: false,
                    filter: first_token_filter,
                    responses: &mut record.responses,
                };
                crate::transport_http_wire::ndjson::read_ndjson_as_sse_with_handler(
                    timed,
                    read_clock.clone(),
                    self.cfg.sse_error_policy,
                    &mut handler,
                )
                .await
            };

            sse_result?;
        } else if is_eventstream {
            // AWS eventstream bodies read as newline-delimited lines, not SSE
            // (the oracle's AwsEventStreamReader); the record retains
            // `AwsEventStreamMessage` items.
            let aws_result =
                crate::transport_http_wire::client::aws_eventstream::read_aws_eventstream(
                    timed,
                    read_clock.clone(),
                    record.start_ns,
                    first_token_filter,
                    &mut record.responses,
                )
                .await;

            aws_result?;
        } else if is_sse {
            let sse_stream = timed;
            let sse_result = if first_token_filter.is_backpressured() {
                let mut handler = RecordingSseHandler {
                    start_ns: record.start_ns,
                    filter: first_token_filter,
                    responses: &mut record.responses,
                };
                match response_policy {
                    SseResponsePolicy::Permissive | SseResponsePolicy::ProjectedJson { .. } => {
                        read_sse_with_handler(
                            sse_stream,
                            read_clock.clone(),
                            self.cfg.sse_error_policy,
                            &mut handler,
                        )
                        .await
                    }
                    SseResponsePolicy::Required {
                        max_frame_bytes, ..
                    } => {
                        read_sse_with_bounded_frames(
                            sse_stream,
                            read_clock.clone(),
                            self.cfg.sse_error_policy,
                            max_frame_bytes,
                            &mut handler,
                        )
                        .await
                    }
                }
            } else {
                let mut handler = FirstTokenSseHandler {
                    start_ns: record.start_ns,
                    first_seen: false,
                    filter: first_token_filter,
                    responses: &mut record.responses,
                };
                match response_policy {
                    SseResponsePolicy::Permissive | SseResponsePolicy::ProjectedJson { .. } => {
                        read_sse_with_handler(
                            sse_stream,
                            read_clock.clone(),
                            self.cfg.sse_error_policy,
                            &mut handler,
                        )
                        .await
                    }
                    SseResponsePolicy::Required {
                        max_frame_bytes, ..
                    } => {
                        read_sse_with_bounded_frames(
                            sse_stream,
                            read_clock.clone(),
                            self.cfg.sse_error_policy,
                            max_frame_bytes,
                            &mut handler,
                        )
                        .await
                    }
                }
            };

            sse_result?;
        } else {
            let raw_content_type = content_type;
            let content_type = parsed_content_type(content_type);
            let binary = is_binary_content_type(&content_type);
            let mut retained =
                RetainedBody::new(record, Some(&content_type), raw_content_type, binary, true);
            let collected = async {
                futures::pin_mut!(timed);
                while let Some(chunk) = timed.next().await {
                    let chunk = chunk?;
                    retained.retain(&chunk, self.clock.now_ns(), None)?;
                }
                Ok::<(), ErrorDetails>(())
            }
            .await;
            let ts = self.clock.now_ns();
            retained.finish(ts);
            drop(retained);
            collected?;
            if trace.response_receive_start_ns.is_none() {
                trace.response_receive_start_ns = Some(record.recv_start_ns.unwrap_or(ts));
                trace.response_receive_end_ns = Some(ts);
            }
        }

        // Publish the exact body EOF observed by `BodyEofProbe` only now that
        // the success branch has finalized without error. A non-2xx, incomplete
        // or failing stream returned above and never claims this boundary.
        trace.response_body_eof_ns = body_eof_at.get();

        Ok(())
    }
}

fn parsed_content_type(header: Option<&str>) -> String {
    // aiohttp uses email.message's media-type parsing: exactly one slash,
    // lowercase, parameters removed, and octet-stream for malformed values.
    let media_type = header.unwrap_or("").split(';').next().unwrap_or("").trim();
    if media_type.matches('/').count() != 1 {
        return "application/octet-stream".into();
    }
    media_type.to_ascii_lowercase()
}

#[cfg(test)]
mod policy_tests {
    use super::*;

    /// The error-body authority bound is the same policy fact under both
    /// filtered framings, so its trip must classify identically: an SSE-class
    /// provider failure (the streaming policy's established mapping), never a
    /// pass-through transport `Other` that the agent table would read as
    /// retriable infrastructure.
    #[test]
    fn policy_bounded_error_bodies_classify_identically_across_filtered_framings() {
        for policy in [
            SseResponsePolicy::Required {
                max_error_body_bytes: 64,
                max_frame_bytes: 64,
                allows_missing_content_type: false,
            },
            SseResponsePolicy::ProjectedJson {
                max_error_body_bytes: 64,
                max_retained_body_bytes: None,
            },
        ] {
            let error = policy_body_limit_error(
                &policy,
                Some(64),
                ErrorDetails::other("response body exceeded configured 64-byte limit"),
            );
            assert_eq!(error.kind, ErrorKind::Sse, "{policy:?}");
        }
        // Without a policy bound the transport fact passes through: projected
        // success bodies are governed by the semantic envelope, and permissive
        // responses keep the ordinary configured-limit classification.
        for (policy, bounded) in [
            (
                SseResponsePolicy::ProjectedJson {
                    max_error_body_bytes: 64,
                    max_retained_body_bytes: None,
                },
                None,
            ),
            (SseResponsePolicy::Permissive, Some(64)),
        ] {
            let error = policy_body_limit_error(
                &policy,
                bounded,
                ErrorDetails::other("response body exceeded configured 64-byte limit"),
            );
            assert_eq!(error.kind, ErrorKind::Other, "{policy:?}");
        }
    }
}

#[cfg(test)]
#[test]
fn content_type_matches_aiohttp_classification() {
    for (header, expected, binary) in [
        (None, "application/octet-stream", true),
        (Some(""), "application/octet-stream", true),
        (Some("text"), "application/octet-stream", true),
        (Some("garbage"), "application/octet-stream", true),
        (Some("text/plain/comment"), "application/octet-stream", true),
        (Some("IMAGE/PNG; charset=x"), "image/png", true),
        (Some("TEXT/PLAIN; charset=utf-8"), "text/plain", false),
        (
            Some("Application/JSON; charset=utf-8"),
            "application/json",
            false,
        ),
        (Some("video/mp4"), "video/mp4", true),
        (Some("audio/wav"), "audio/wav", true),
        // `octet-stream` is the "arbitrary bytes" subtype; Hugging Face's
        // cached-asset CDN serves it under the non-standard `binary/` top-level
        // type, and treating that as strict UTF-8 text failed every audio
        // download with a UnicodeDecodeError.
        (Some("binary/octet-stream"), "binary/octet-stream", true),
        (
            Some("BINARY/OCTET-STREAM; charset=binary"),
            "binary/octet-stream",
            true,
        ),
    ] {
        let actual = parsed_content_type(header);
        assert_eq!(actual, expected);
        assert_eq!(is_binary_content_type(&actual), binary);
    }
}

fn is_binary_content_type(content_type: &str) -> bool {
    // Any `*/octet-stream` is arbitrary bytes. `application/octet-stream` is
    // the registered spelling; `binary/octet-stream` is what some origins
    // (Hugging Face's cached-asset CDN among them) actually send, and decoding
    // it as text rejects every non-UTF-8 payload.
    content_type.ends_with("/octet-stream")
        || ["video/", "image/", "audio/"]
            .iter()
            .any(|prefix| content_type.starts_with(prefix))
}

/// The `Host` value aiohttp sends: host (IPv6 bracketed) plus `:port` only
/// when it is not the scheme default. Unlike [`Url::authority`], userinfo
/// never appears (URL credentials travel only as Basic
/// `Authorization` derived at the endpoint's header seam).
fn host_header(url: &Url) -> String {
    let host = url.host_str().unwrap_or_default();
    match url.port() {
        Some(port) => format!("{host}:{port}"),
        None => host.to_owned(),
    }
}

// The AWS eventstream path's tests live in
// `crate::client::aws_eventstream::tests`, which pin the oracle's reader
// semantics: line splitting/buffering across PayloadPart frames, strict
// UTF-8, typed error frames, and truncation accounting.
