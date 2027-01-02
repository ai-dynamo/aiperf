// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Response bytes grouped the way aiohttp's `iter_any()` delivers them.
//!
//! aiohttp feeds every socket read into the response's `StreamReader`, and
//! `iter_any()` hands the consumer everything buffered at once: one chunk per
//! drain, however many HTTP chunks (or reads) it spans, stamped with one
//! `perf_counter_ns` (the oracle records one trace entry per chunk).
//! hyper instead yields one body frame per HTTP chunk. Three pieces restore
//! the oracle's grouping:
//!
//! - `ReadCountingIo` records completed reads and lets a waiting HTTP/1 body
//!   consumer finish its current drain before the connection refills from IO;
//! - [`SocketReadBatches`] concatenates already-buffered body frames, including
//!   frames crossing Hyper's channel over multiple polls, so trace accounting,
//!   the body limit and the SSE/NDJSON parsers all see one entry per drain;
//! - [`SocketReadClock`] gives every timestamp taken for one read the same
//!   value.

use std::cell::Cell;
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use bytes::{Bytes, BytesMut};
use futures::Stream;
use futures::task::AtomicWaker;
use hyper::Response;

use crate::clock::Clock;

use crate::cpython_compat::repr::python_bytes_repr;

/// Accumulation threshold, not a minimum delivery size. A final input frame
/// can overshoot it. aiohttp's read high-water pauses its producer; it does not
/// make `readany()` wait for this many bytes.
pub const MAX_BATCH_BYTES: usize = 2 * 64 * 1024;

#[derive(Default)]
struct ReadState {
    /// Completed reads that delivered bytes or EOF.
    reads: AtomicU64,
    /// Completed writes that delivered bytes.
    ///
    /// The read-idle deadline measures *silence*, not elapsed time: a large
    /// request body still being uploaded is useful progress, so a successful
    /// socket write must re-arm the same timer a read does. Without this, a
    /// legitimate multimodal upload that takes longer than the bound fails
    /// while the server is healthy and bytes are moving.
    writes: AtomicU64,
    /// The connection reached an IO refill boundary, either with no ready data
    /// or while a body consumer needs its current buffered batch delivered.
    is_waiting: AtomicBool,
    /// Every body reader waiting for the connection's current buffer to
    /// drain. HTTP/2 streams share one connection's read state, so each
    /// simultaneous waiter keeps its own registration: a single slot would
    /// let a later stream evict an earlier one, leaving that stream's batch
    /// parked until its own next frame (a delayed, merged token).
    drained: DrainWaiters,
    /// A read-idle waiter watching for the next completed socket read or write.
    progress: AtomicWaker,
    /// Only HTTP/1 has one body owner for the connection's read state.
    body_waits_for_drain: AtomicBool,
    refill: AtomicWaker,
    response_epoch: AtomicU64,
    malformed_arrival: AtomicU64,
    /// Bounded evidence for the same-read malformed chunk-size line.
    invalid_chunk_size: Mutex<Option<InvalidChunkSizeLine>>,
}

/// Wakers of the body readers waiting for one drain of the connection's
/// protocol buffer, woken together when the connection returns to the socket.
#[derive(Default)]
struct DrainWaiters(Mutex<Vec<std::task::Waker>>);

impl DrainWaiters {
    /// Register `waker` until the next drain. A task already registered is
    /// not added twice, so repeated polls do not grow the list.
    fn register(&self, waker: &std::task::Waker) {
        let mut waiters = self
            .0
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if !waiters.iter().any(|waiting| waiting.will_wake(waker)) {
            waiters.push(waker.clone());
        }
    }

    /// Wake and clear every registered waiter.
    fn wake_all(&self) {
        let waiters = std::mem::take(
            &mut *self
                .0
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        for waker in waiters {
            waker.wake();
        }
    }
}

/// Longest peer chunk-size line retained for diagnostics.
const MAX_PEER_LINE_BYTES: usize = 256;

/// Most hex digits that can precede the invalid byte without risking llhttp's
/// distinct `Chunk size overflow` reason (a 64-bit size holds 16 digits; one
/// fewer keeps the proof independent of the digits' value).
const MAX_SIZE_DIGITS_BEFORE_INVALID: usize = 15;

/// The first chunk-size line llhttp rejects with `Invalid character in chunk
/// size`, bounded to [`MAX_PEER_LINE_BYTES`].
///
/// Retained only when the whole line arrived in the response head's socket
/// read, where aiohttp's parser reports it for this read's bytes.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct InvalidChunkSizeLine {
    /// The line bytes, without its CRLF, capped at [`MAX_PEER_LINE_BYTES`].
    line: Vec<u8>,
    /// The peer's line was longer than the retained prefix.
    full_len: usize,
    /// Index in `line` of the first byte that is not a chunk-size digit.
    error_offset: usize,
}

impl InvalidChunkSizeLine {
    /// Evidence for `line` (a chunk-size line without CRLF), or `None` when the
    /// first invalid byte is too far in to prove the reason is not an overflow.
    fn from_line(line: &[u8]) -> Option<Self> {
        let error_offset = line
            .iter()
            .position(|byte| !byte.is_ascii_hexdigit())
            .unwrap_or(0);
        if error_offset > MAX_SIZE_DIGITS_BEFORE_INVALID {
            return None;
        }
        let kept = line.len().min(MAX_PEER_LINE_BYTES);
        Some(Self {
            line: line[..kept].to_vec(),
            full_len: line.len(),
            error_offset,
        })
    }

    /// aiohttp's parser text for this line: llhttp's reason, then the line's
    /// `repr` and a caret under the invalid byte
    /// (`parser_error_from_errno`, `feed_data`).
    pub(crate) fn parser_message(&self) -> String {
        let before = python_bytes_repr(&self.line[..self.error_offset]);
        let pointer = " ".repeat(before.len().saturating_sub(1));
        // The oracle prints the whole line; the retained prefix is bounded, so
        // a longer line says so rather than passing as complete.
        let truncation = if self.full_len > self.line.len() {
            format!(
                "...[truncated: {} of {} bytes]",
                self.line.len(),
                self.full_len
            )
        } else {
            String::new()
        };
        format!(
            "Invalid character in chunk size:\n\n  {}{truncation}\n  {pointer}^",
            python_bytes_repr(&self.line)
        )
    }
}

/// Byte-associated evidence for malformed chunk framing relative to the head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BodyFailureArrival {
    /// The first invalid chunk-size line ended in the head's socket read.
    SameReadAsHead,
    /// The first invalid chunk-size line ended in a later socket read.
    Later,
    /// The read observer cannot prove the malformed byte relationship.
    Unknown,
}

/// Bounded observation of the head and first chunk-size line. It does not
/// replace Hyper's parser: unrecognized responses and subsequent chunks retain
/// Unknown, rather than guessing from the driver's live read counter.
#[derive(Default)]
struct FramingProbe {
    epoch: u64,
    bytes: Vec<u8>,
    head_read: Option<u64>,
    done: bool,
}

impl FramingProbe {
    fn observe(&mut self, reads: &SocketReads, bytes: &[u8]) {
        let epoch = reads.0.response_epoch.load(Ordering::Relaxed);
        if self.epoch != epoch {
            self.epoch = epoch;
            self.bytes.clear();
            self.head_read = None;
            self.done = false;
        }
        if epoch == 0 || self.done {
            return;
        }
        if self.bytes.len().saturating_add(bytes.len()) > MAX_BATCH_BYTES {
            self.done = true;
            return;
        }
        self.bytes.extend_from_slice(bytes);
        if self.head_read.is_none() {
            let Some(end) = self.bytes.windows(4).position(|part| part == b"\r\n\r\n") else {
                return;
            };
            let head = &self.bytes[..end];
            let chunked = head.split(|byte| *byte == b'\n').any(|line| {
                line.iter()
                    .position(|byte| *byte == b':')
                    .is_some_and(|colon| {
                        line[..colon].eq_ignore_ascii_case(b"transfer-encoding")
                            && line[colon + 1..]
                                .trim_ascii()
                                .eq_ignore_ascii_case(b"chunked")
                    })
            });
            if !head.starts_with(b"HTTP/1.")
                || !head
                    .get(9)
                    .is_some_and(|status| matches!(status, b'2'..=b'5'))
                || !chunked
            {
                self.done = true;
                return;
            }
            self.head_read = Some(reads.reads());
            self.bytes.drain(..end + 4);
        }
        let Some(end) = self.bytes.windows(2).position(|part| part == b"\r\n") else {
            return;
        };
        let line = &self.bytes[..end];
        let size = line.split(|byte| *byte == b';').next().unwrap_or_default();
        if size.is_empty() || !size.iter().all(u8::is_ascii_hexdigit) {
            let is_same_read = self.head_read == Some(reads.reads());
            reads
                .0
                .malformed_arrival
                .store(if is_same_read { 1 } else { 2 }, Ordering::Relaxed);
            if is_same_read {
                reads.set_invalid_chunk_size(InvalidChunkSizeLine::from_line(line));
            }
        }
        self.done = true;
    }
}

/// Socket-read state of one connection, attached to each response's
/// extensions.
///
/// Atomic only because response extensions must be `Send + Sync`; every
/// access is on the connection's own thread.
#[derive(Clone, Default)]
pub struct SocketReads(Arc<ReadState>);

impl SocketReads {
    /// Start a non-multiplexed HTTP/1 response observation before sending.
    pub(crate) fn begin_response(&self) {
        self.0.malformed_arrival.store(0, Ordering::Relaxed);
        self.set_invalid_chunk_size(None);
        self.0.response_epoch.fetch_add(1, Ordering::Relaxed);
    }

    /// Proven malformed first-chunk relationship for this response.
    pub fn body_failure_arrival(&self) -> BodyFailureArrival {
        match self.0.malformed_arrival.load(Ordering::Relaxed) {
            1 => BodyFailureArrival::SameReadAsHead,
            2 => BodyFailureArrival::Later,
            _ => BodyFailureArrival::Unknown,
        }
    }

    /// Bounded parse evidence for a same-read malformed first chunk, when the
    /// line is one llhttp rejects as an invalid character.
    pub(crate) fn invalid_chunk_size_line(&self) -> Option<InvalidChunkSizeLine> {
        self.0
            .invalid_chunk_size
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    }

    fn set_invalid_chunk_size(&self, line: Option<InvalidChunkSizeLine>) {
        *self
            .0
            .invalid_chunk_size
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = line;
    }

    fn record_read(&self) {
        self.0.is_waiting.store(false, Ordering::Relaxed);
        self.0.reads.fetch_add(1, Ordering::Relaxed);
        self.0.progress.wake();
    }

    /// Note one completed socket write that delivered bytes.
    ///
    /// This is the upload half of the read-idle deadline's wire-progress
    /// boundary: a request body that keeps writing is not a stalled exchange.
    pub(crate) fn record_write(&self) {
        self.0.writes.fetch_add(1, Ordering::Relaxed);
        self.0.progress.wake();
    }

    fn record_waiting(&self) {
        self.0.is_waiting.store(true, Ordering::Relaxed);
        self.0.drained.wake_all();
    }

    fn reads(&self) -> u64 {
        self.0.reads.load(Ordering::Relaxed)
    }

    /// Completed socket reads on this connection, monotonic.
    ///
    /// This is the read-idle deadline's wire-progress counter: it advances on
    /// every read the connection completes, whether or not that read produced
    /// a body frame the consumer can see.
    pub(crate) fn read_count(&self) -> u64 {
        self.reads()
    }

    /// Completed socket writes on this connection, monotonic.
    ///
    /// The other half of the read-idle deadline's wire-progress boundary: a
    /// request body still being uploaded advances it, so a large legitimate
    /// upload is never killed by a bound that exists to catch a silent server.
    pub(crate) fn write_count(&self) -> u64 {
        self.0.writes.load(Ordering::Relaxed)
    }

    /// Register `waker` to be woken by the next completed socket read or write.
    ///
    /// One waiter at a time: the response head wait and the body read-idle
    /// timer run in sequence for a non-multiplexed connection, so they never
    /// hold this registration simultaneously.
    pub(crate) fn register_progress_waker(&self, waker: &std::task::Waker) {
        self.0.progress.register(waker);
    }

    /// Wait for the current protocol buffer, not for the socket to become idle.
    /// Hyper may park between frames from that buffer, so body-channel Pending
    /// alone cannot identify a completed drain.
    fn body_drain_ready(&self, waker: &std::task::Waker) -> bool {
        self.0.drained.register(waker);
        if self.0.response_epoch.load(Ordering::Relaxed) != 0 {
            self.0.body_waits_for_drain.store(true, Ordering::Relaxed);
        }
        self.0.is_waiting.load(Ordering::Relaxed)
    }

    fn pause_refill_for_body(&self, waker: &std::task::Waker) -> bool {
        if !self.0.body_waits_for_drain.load(Ordering::Relaxed) {
            return false;
        }
        self.0.refill.register(waker);
        if !self.0.body_waits_for_drain.load(Ordering::Relaxed) {
            return false;
        }
        self.record_waiting();
        true
    }

    fn finish_body_drain(&self) {
        if self.0.body_waits_for_drain.swap(false, Ordering::Relaxed) {
            self.0.refill.wake();
        }
    }
}

/// The socket-read state `response` carries, when its connection records it.
pub fn socket_reads<B>(response: &Response<B>) -> Option<SocketReads> {
    response.extensions().get::<SocketReads>().cloned()
}

/// Bytes received since the last released batch.
#[derive(Default)]
enum Batch {
    #[default]
    Empty,
    /// One frame, released without copying.
    One(Bytes),
    /// Several frames, concatenated.
    Many(BytesMut),
}

impl Batch {
    fn push(&mut self, bytes: Bytes) {
        *self = match std::mem::take(self) {
            Batch::Empty => Batch::One(bytes),
            Batch::One(first) => {
                let mut joined = BytesMut::with_capacity(first.len() + bytes.len());
                joined.extend_from_slice(&first);
                joined.extend_from_slice(&bytes);
                Batch::Many(joined)
            }
            Batch::Many(mut joined) => {
                joined.extend_from_slice(&bytes);
                Batch::Many(joined)
            }
        };
    }

    fn len(&self) -> usize {
        match self {
            Batch::Empty => 0,
            Batch::One(bytes) => bytes.len(),
            Batch::Many(joined) => joined.len(),
        }
    }

    fn is_empty(&self) -> bool {
        matches!(self, Batch::Empty)
    }

    fn take(&mut self) -> Bytes {
        match std::mem::take(self) {
            Batch::Empty => Bytes::new(),
            Batch::One(bytes) => bytes,
            Batch::Many(joined) => joined.freeze(),
        }
    }
}

/// A body stream regrouped into one chunk per drain of the connection's
/// socket reads.
///
/// Frames keep accumulating while the connection has protocol-buffered bytes
/// to decode. A waiting HTTP/1 consumer gets its batch before the next IO refill,
/// not after the socket becomes idle. End, failure and [`MAX_BATCH_BYTES`] also
/// release a batch. HTTP frames buffered together remain one drain, including
/// data already queued across several reads before a delayed consumer runs.
/// Without [`SocketReads`] every frame is its own batch.
pub struct SocketReadBatches<S> {
    inner: S,
    reads: Option<SocketReads>,
    batch: Batch,
    /// End or error observed while a batch was pending; delivered after it.
    deferred: Option<Option<hyper::Error>>,
    is_done: bool,
}

impl<S> SocketReadBatches<S> {
    /// Regroup `inner`, a body read over the connection `reads` describes.
    pub fn new(inner: S, reads: Option<SocketReads>) -> Self {
        Self {
            inner,
            reads,
            batch: Batch::Empty,
            deferred: None,
            is_done: false,
        }
    }

    fn take_batch(&mut self) -> Bytes {
        if let Some(reads) = &self.reads {
            reads.finish_body_drain();
        }
        self.batch.take()
    }
}

impl<S> Drop for SocketReadBatches<S> {
    fn drop(&mut self) {
        if let Some(reads) = &self.reads {
            reads.finish_body_drain();
        }
    }
}

impl<S> Stream for SocketReadBatches<S>
where
    S: Stream<Item = Result<Bytes, hyper::Error>> + Unpin,
{
    type Item = Result<Bytes, hyper::Error>;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        if let Some(end) = this.deferred.take() {
            this.is_done = true;
            return Poll::Ready(end.map(Err));
        }
        if this.is_done {
            return Poll::Ready(None);
        }
        loop {
            match Pin::new(&mut this.inner).poll_next(context) {
                Poll::Ready(Some(Ok(bytes))) => {
                    if bytes.is_empty() {
                        continue;
                    }
                    this.batch.push(bytes);
                    if this.batch.len() >= MAX_BATCH_BYTES {
                        return Poll::Ready(Some(Ok(this.take_batch())));
                    }
                }
                Poll::Ready(Some(Err(error))) => {
                    if !this.batch.is_empty() {
                        this.deferred = Some(Some(error));
                        return Poll::Ready(Some(Ok(this.take_batch())));
                    }
                    this.is_done = true;
                    return Poll::Ready(Some(Err(error)));
                }
                Poll::Ready(None) => {
                    if !this.batch.is_empty() {
                        this.deferred = Some(None);
                        return Poll::Ready(Some(Ok(this.take_batch())));
                    }
                    this.is_done = true;
                    return Poll::Ready(None);
                }
                Poll::Pending => {
                    if this.batch.is_empty() {
                        return Poll::Pending;
                    }
                    // Finish the already-buffered protocol frames before the
                    // connection refills from the socket, even if more socket
                    // bytes would be immediately ready. Frames from one read
                    // may still be crossing Hyper's body channel here.
                    let is_drained = this
                        .reads
                        .as_ref()
                        .is_none_or(|reads| reads.body_drain_ready(context.waker()));
                    if is_drained {
                        return Poll::Ready(Some(Ok(this.take_batch())));
                    }
                    return Poll::Pending;
                }
            }
        }
    }
}

/// A [`Clock`] for body readers that returns one timestamp per socket read:
/// the first `now_ns` after a new read stamps it, and later calls before the
/// next read repeat that stamp.
pub struct SocketReadClock {
    inner: Rc<dyn Clock>,
    reads: SocketReads,
    last: Cell<Option<(u64, i64)>>,
}

impl SocketReadClock {
    /// The read-stamping clock for `response`, or `clock` itself when the
    /// response carries no socket-read state.
    pub fn for_response<B>(response: &Response<B>, clock: Rc<dyn Clock>) -> Rc<dyn Clock> {
        match response.extensions().get::<SocketReads>() {
            Some(reads) => Rc::new(Self {
                inner: clock,
                reads: reads.clone(),
                last: Cell::new(None),
            }),
            None => clock,
        }
    }
}

impl Clock for SocketReadClock {
    fn now_ns(&self) -> i64 {
        let read = self.reads.reads();
        if let Some((stamped, at_ns)) = self.last.get()
            && stamped == read
        {
            return at_ns;
        }
        let at_ns = self.inner.now_ns();
        self.last.set(Some((read, at_ns)));
        at_ns
    }

    fn sleep(self: Rc<Self>, duration_ns: i64) -> Pin<Box<dyn Future<Output = ()>>> {
        self.inner.clone().sleep(duration_ns)
    }

    fn is_virtual(&self) -> bool {
        self.inner.is_virtual()
    }

    fn drive(
        self: std::rc::Rc<Self>,
        body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
    ) -> crate::clock::RunOutcome {
        crate::clock::drive_local(body)
    }
}

/// Connection IO that records its socket reads into [`SocketReads`].
pub(crate) struct ReadCountingIo<I> {
    inner: I,
    reads: SocketReads,
    framing: FramingProbe,
}

impl<I> ReadCountingIo<I> {
    /// Wrap `inner`, recording its reads into `reads`.
    pub(crate) fn new(inner: I, reads: SocketReads) -> Self {
        Self {
            inner,
            reads,
            framing: FramingProbe::default(),
        }
    }
}

impl<I: hyper::rt::Read + Unpin> hyper::rt::Read for ReadCountingIo<I> {
    fn poll_read(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        mut buf: hyper::rt::ReadBufCursor<'_>,
    ) -> Poll<std::io::Result<()>> {
        let this = &mut *self;
        // Hyper calls IO only after exhausting its protocol read buffer. Let a
        // waiting body consume that buffer before another immediately-ready
        // read extends it. Dropping or releasing the batch wakes this producer.
        if this.reads.pause_refill_for_body(context.waker()) {
            return Poll::Pending;
        }
        // Reborrow the same storage without copying or changing read capacity.
        // The inner reader only initializes bytes, never uninitializes them.
        let mut observed = hyper::rt::ReadBuf::uninit(unsafe { buf.as_mut() });
        let result = Pin::new(&mut this.inner).poll_read(context, observed.unfilled());
        let initialized = observed.filled();
        let count = initialized.len();
        match result {
            Poll::Ready(Ok(())) => {
                this.reads.record_read();
                this.framing.observe(&this.reads, initialized);
            }
            Poll::Pending => this.reads.record_waiting(),
            Poll::Ready(Err(_)) => {}
        }
        // Only the filled prefix is advanced: the inner reader established its
        // initialization through the temporary cursor over this same storage.
        unsafe { buf.advance(count) };
        result
    }
}

impl<I: hyper::rt::Write + Unpin> hyper::rt::Write for ReadCountingIo<I> {
    fn poll_write(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<std::io::Result<usize>> {
        let this = &mut *self;
        let result = Pin::new(&mut this.inner).poll_write(context, buf);
        // A write that delivered bytes is wire progress in the other
        // direction: it re-arms the read-idle deadline just as a read does.
        if matches!(result, Poll::Ready(Ok(written)) if written > 0) {
            this.reads.record_write();
        }
        result
    }

    fn poll_flush(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_flush(context)
    }

    fn poll_shutdown(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<std::io::Result<()>> {
        Pin::new(&mut self.inner).poll_shutdown(context)
    }

    fn is_write_vectored(&self) -> bool {
        self.inner.is_write_vectored()
    }

    fn poll_write_vectored(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        bufs: &[std::io::IoSlice<'_>],
    ) -> Poll<std::io::Result<usize>> {
        let this = &mut *self;
        let result = Pin::new(&mut this.inner).poll_write_vectored(context, bufs);
        if matches!(result, Poll::Ready(Ok(written)) if written > 0) {
            this.reads.record_write();
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::SimClock;
    use futures::StreamExt;
    use std::collections::VecDeque;

    #[test]
    fn malformed_first_chunk_is_bound_to_actual_head_read_bytes() {
        const HEAD: &[u8] = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n";
        let reads = SocketReads::default();
        let mut probe = FramingProbe::default();
        reads.begin_response();
        reads.record_read();
        let mut one_read = HEAD.to_vec();
        one_read.extend_from_slice(b"XXX\r\n");
        probe.observe(&reads, &one_read);
        assert_eq!(
            reads.body_failure_arrival(),
            BodyFailureArrival::SameReadAsHead
        );
        // Driver read-ahead cannot rewrite the recorded byte provenance.
        reads.record_read();
        assert_eq!(
            reads.body_failure_arrival(),
            BodyFailureArrival::SameReadAsHead
        );

        reads.begin_response();
        reads.record_read();
        probe.observe(&reads, HEAD);
        reads.record_read();
        probe.observe(&reads, b"XXX\r\n");
        assert_eq!(reads.body_failure_arrival(), BodyFailureArrival::Later);

        reads.begin_response();
        reads.record_read();
        probe.observe(&reads, &one_read[..HEAD.len()]);
        probe.observe(&reads, b"3\r\nabc\r\nXXX\r\n");
        assert_eq!(reads.body_failure_arrival(), BodyFailureArrival::Unknown);
    }

    /// The oracle's `parser_error_from_errno` text for the pinned capture
    /// (`b'XXX'` in the head's read): reason, blank line, the line's `repr`,
    /// and a caret under the invalid byte (offset 0 gives `repr(b"")` width).
    #[test]
    fn same_read_malformed_line_renders_the_oracle_parser_message() {
        const HEAD: &[u8] = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n";
        let reads = SocketReads::default();
        let mut probe = FramingProbe::default();
        reads.begin_response();
        reads.record_read();
        probe.observe(&reads, &[HEAD, b"XXX\r\n"].concat());
        let line = reads.invalid_chunk_size_line().expect("same-read evidence");
        assert_eq!(
            line.parser_message(),
            "Invalid character in chunk size:\n\n  b'XXX'\n    ^"
        );

        // A valid digit before the invalid byte widens the caret by its repr:
        // before=b"5" so the caret sits under `Z` in `b'5Z'`.
        reads.begin_response();
        assert_eq!(reads.invalid_chunk_size_line(), None);
        reads.record_read();
        probe.observe(&reads, &[HEAD, b"5Z\r\n"].concat());
        assert_eq!(
            reads.invalid_chunk_size_line().unwrap().parser_message(),
            "Invalid character in chunk size:\n\n  b'5Z'\n     ^"
        );

        // Peer bytes are escaped, never emitted raw.
        reads.begin_response();
        reads.record_read();
        probe.observe(&reads, &[HEAD, b"\x00\xff'\r\n"].concat());
        assert_eq!(
            reads.invalid_chunk_size_line().unwrap().parser_message(),
            "Invalid character in chunk size:\n\n  b\"\\x00\\xff'\"\n    ^"
        );
    }

    #[test]
    fn later_read_and_overflow_lines_retain_no_parser_evidence() {
        const HEAD: &[u8] = b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n";
        let reads = SocketReads::default();
        let mut probe = FramingProbe::default();
        reads.begin_response();
        reads.record_read();
        probe.observe(&reads, HEAD);
        reads.record_read();
        probe.observe(&reads, b"XXX\r\n");
        assert_eq!(reads.body_failure_arrival(), BodyFailureArrival::Later);
        assert_eq!(reads.invalid_chunk_size_line(), None);

        // More digits than a 64-bit size holds: llhttp's reason may be an
        // overflow, so no invalid-character claim is made.
        reads.begin_response();
        reads.record_read();
        probe.observe(&reads, &[HEAD, b"11111111111111111Z\r\n"].concat());
        assert_eq!(
            reads.body_failure_arrival(),
            BodyFailureArrival::SameReadAsHead
        );
        assert_eq!(reads.invalid_chunk_size_line(), None);
    }

    #[test]
    fn retained_peer_line_is_bounded_and_marked_when_truncated() {
        let long = [b'X'; MAX_PEER_LINE_BYTES * 4];
        let line = InvalidChunkSizeLine::from_line(&long).unwrap();
        assert_eq!(line.line.len(), MAX_PEER_LINE_BYTES);
        let message = line.parser_message();
        assert!(message.len() < 2 * MAX_PEER_LINE_BYTES + 128, "{message}");
        assert!(
            message.contains(&format!(
                "...[truncated: {MAX_PEER_LINE_BYTES} of {} bytes]",
                MAX_PEER_LINE_BYTES * 4
            )),
            "{message}"
        );
        // A line that fits carries no marker.
        let fits = InvalidChunkSizeLine::from_line(b"XXX").unwrap();
        assert!(!fits.parser_message().contains("truncated"));
    }

    /// The peer line is hostile input. It is escaped when rendered and then
    /// passes through the persisted-error projection like every other
    /// free-form field, so URL credentials and queries and terminal-active
    /// bytes never reach a record, artifact, or log.
    #[test]
    fn hostile_peer_line_is_inert_and_redacted_when_persisted() {
        let peer = b"https://alice:hunter2@host.test/v1?token=abc\x1b[2J\x9b";
        let line = InvalidChunkSizeLine::from_line(peer).unwrap();
        let rendered = crate::transport_http_wire::client::failure::client_response_error_message(
            &line.parser_message(),
        );
        assert!(
            !rendered.chars().any(|ch| ch == '\u{1b}' || ch == '\u{9b}'),
            "{rendered}"
        );
        assert!(rendered.contains("\\x1b[2J"), "{rendered}");

        let persisted =
            crate::model::exchange::measure::ErrorDetails::other(rendered).into_redacted();
        for secret in ["alice", "hunter2", "token=abc"] {
            assert!(
                !persisted.message.contains(secret),
                "leaked {secret}: {}",
                persisted.message
            );
        }
        assert!(
            persisted
                .message
                .contains("Invalid character in chunk size"),
            "{}",
            persisted.message
        );
    }

    #[test]
    fn socket_read_clock_stamps_once_per_socket_read() {
        let sim = Rc::new(SimClock::new());
        let reads = SocketReads::default();
        let mut response = hyper::Response::new(());
        response.extensions_mut().insert(reads.clone());
        let clock = SocketReadClock::for_response(&response, sim.clone());
        reads.record_read();
        sim.advance_to(10);
        assert_eq!(clock.now_ns(), 10);
        // A second frame parsed from the same read shares its stamp.
        sim.advance_to(25);
        assert_eq!(clock.now_ns(), 10);
        reads.record_read();
        assert_eq!(clock.now_ns(), 25);
    }

    /// One scripted step of a connection: a frame the body yields, a read
    /// completing, the connection going back to the socket, or a pending
    /// poll while it still decodes.
    enum Step {
        Frame(&'static [u8]),
        Read,
        Waiting,
        Pending,
        /// Pending without a self-wake, as a real stream whose next frame has
        /// not arrived: only an external wake polls it again.
        Park,
    }

    /// A body stream driven by a script against shared [`SocketReads`].
    struct Scripted {
        steps: VecDeque<Step>,
        reads: SocketReads,
    }

    impl Stream for Scripted {
        type Item = Result<Bytes, hyper::Error>;

        fn poll_next(
            mut self: Pin<&mut Self>,
            context: &mut Context<'_>,
        ) -> Poll<Option<Self::Item>> {
            loop {
                match self.steps.pop_front() {
                    None => return Poll::Ready(None),
                    Some(Step::Frame(bytes)) => {
                        return Poll::Ready(Some(Ok(Bytes::from_static(bytes))));
                    }
                    Some(Step::Read) => self.reads.record_read(),
                    Some(Step::Waiting) => self.reads.record_waiting(),
                    Some(Step::Pending) => {
                        context.waker().wake_by_ref();
                        return Poll::Pending;
                    }
                    Some(Step::Park) => return Poll::Pending,
                }
            }
        }
    }

    fn batches(steps: Vec<Step>) -> Vec<Vec<u8>> {
        let reads = SocketReads::default();
        let stream = SocketReadBatches::new(
            Scripted {
                steps: steps.into(),
                reads: reads.clone(),
            },
            Some(reads),
        );
        futures::executor::block_on(stream.map(|batch| batch.unwrap().to_vec()).collect())
    }

    #[test]
    fn frames_from_one_read_form_one_batch() {
        // Two HTTP chunks decoded from one read; the connection needs another
        // poll (pending) to hand over the second before going back to the
        // socket.
        assert_eq!(
            batches(vec![
                Step::Read,
                Step::Frame(b"data: one\n\n"),
                Step::Pending,
                Step::Frame(b"data: two\n\n"),
                Step::Waiting,
                Step::Pending,
                Step::Read,
                Step::Frame(b"data: three\n\n"),
                Step::Waiting,
                Step::Pending,
            ]),
            [
                b"data: one\n\ndata: two\n\n".to_vec(),
                b"data: three\n\n".to_vec()
            ]
        );
    }

    /// A consumer that falls behind several reads drains them together, as
    /// `iter_any()` returns everything aiohttp buffered.
    #[test]
    fn delayed_consumption_across_reads_drains_as_one_batch() {
        assert_eq!(
            batches(vec![
                Step::Read,
                Step::Frame(b"aa"),
                Step::Read,
                Step::Frame(b"bb"),
                Step::Read,
                Step::Frame(b"cc"),
                Step::Waiting,
                Step::Pending,
            ]),
            [b"aabbcc".to_vec()]
        );
    }

    #[test]
    fn end_of_body_releases_the_pending_batch() {
        assert_eq!(
            batches(vec![Step::Read, Step::Frame(b"a"), Step::Frame(b"b")]),
            [b"ab".to_vec()]
        );
    }

    #[test]
    fn oversized_drains_split_at_the_batch_bound() {
        static HALF: [u8; MAX_BATCH_BYTES / 2] = [b'x'; MAX_BATCH_BYTES / 2];
        let sizes: Vec<usize> = batches(vec![
            Step::Read,
            Step::Frame(&HALF),
            Step::Frame(&HALF),
            Step::Frame(b"tail"),
            Step::Waiting,
            Step::Pending,
        ])
        .iter()
        .map(Vec::len)
        .collect();
        assert_eq!(sizes, [MAX_BATCH_BYTES, 4]);
    }

    struct ImmediateReadIo(Rc<Cell<usize>>);

    impl hyper::rt::Read for ImmediateReadIo {
        fn poll_read(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
            mut output: hyper::rt::ReadBufCursor<'_>,
        ) -> Poll<std::io::Result<()>> {
            self.0.set(self.0.get() + 1);
            output.put_slice(b"x");
            Poll::Ready(Ok(()))
        }
    }

    struct WakeCount(std::sync::atomic::AtomicUsize);

    impl std::task::Wake for WakeCount {
        fn wake(self: Arc<Self>) {
            self.0.fetch_add(1, Ordering::Relaxed);
        }
    }

    #[test]
    fn a_completed_read_wakes_the_read_idle_progress_waiter() {
        // The read-idle deadline resets on wire progress, so the connection
        // must wake its waiter on every completed read — including a read that
        // yields no body frame the consumer can see.
        let reads = SocketReads::default();
        let wakes = Arc::new(WakeCount(std::sync::atomic::AtomicUsize::new(0)));
        let waker = std::task::Waker::from(wakes.clone());
        reads.register_progress_waker(&waker);
        assert_eq!(wakes.0.load(Ordering::Relaxed), 0);
        reads.record_read();
        assert_eq!(wakes.0.load(Ordering::Relaxed), 1);
        assert_eq!(reads.read_count(), 1);
    }

    struct ImmediateWriteIo;

    impl hyper::rt::Write for ImmediateWriteIo {
        fn poll_write(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
            buf: &[u8],
        ) -> Poll<std::io::Result<usize>> {
            Poll::Ready(Ok(buf.len()))
        }

        fn poll_flush(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<std::io::Result<()>> {
            Poll::Ready(Ok(()))
        }

        fn poll_shutdown(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<std::io::Result<()>> {
            Poll::Ready(Ok(()))
        }
    }

    #[test]
    fn a_completed_write_advances_the_upload_progress_counter() {
        // The head timer is armed while the request body is written, so a
        // successful socket write must be wire progress too. Otherwise a large
        // legitimate upload is killed by a bound that exists to catch a silent
        // server.
        let reads = SocketReads::default();
        let wakes = Arc::new(WakeCount(std::sync::atomic::AtomicUsize::new(0)));
        let waker = std::task::Waker::from(wakes.clone());
        reads.register_progress_waker(&waker);
        let mut io = ReadCountingIo::new(ImmediateWriteIo, reads.clone());
        let mut context = Context::from_waker(&waker);
        assert!(matches!(
            hyper::rt::Write::poll_write(Pin::new(&mut io), &mut context, b"upload"),
            Poll::Ready(Ok(6))
        ));
        assert_eq!(reads.write_count(), 1);
        assert_eq!(
            wakes.0.load(Ordering::Relaxed),
            1,
            "an upload write must wake the read-idle waiter"
        );
        // A write is not a read: the two counters stay independent.
        assert_eq!(reads.read_count(), 0);
    }

    fn waiting_body(reads: &SocketReads) -> SocketReadBatches<Scripted> {
        let mut body = SocketReadBatches::new(
            Scripted {
                steps: [Step::Frame(b"buffered"), Step::Pending].into(),
                reads: reads.clone(),
            },
            Some(reads.clone()),
        );
        let mut context = Context::from_waker(std::task::Waker::noop());
        assert!(Pin::new(&mut body).poll_next(&mut context).is_pending());
        body
    }

    #[test]
    fn h1_body_drop_releases_a_refill_waiter_without_reading_or_losing_bytes() {
        let reads = SocketReads::default();
        reads.begin_response();
        reads.record_read();
        let body = waiting_body(&reads);
        let polls = Rc::new(Cell::new(0));
        let mut io = ReadCountingIo::new(ImmediateReadIo(polls.clone()), reads);
        let wakes = Arc::new(WakeCount(std::sync::atomic::AtomicUsize::new(0)));
        let waker = std::task::Waker::from(wakes.clone());
        let mut context = Context::from_waker(&waker);
        let mut storage = [0; 1];
        let mut output = hyper::rt::ReadBuf::new(&mut storage);
        assert!(
            hyper::rt::Read::poll_read(Pin::new(&mut io), &mut context, output.unfilled())
                .is_pending()
        );
        assert_eq!(
            polls.get(),
            0,
            "handoff must precede the next physical read"
        );
        drop(body);
        assert_eq!(
            wakes.0.load(Ordering::Relaxed),
            1,
            "abandoning a body must wake its producer"
        );
        assert!(
            hyper::rt::Read::poll_read(Pin::new(&mut io), &mut context, output.unfilled())
                .is_ready()
        );
        assert_eq!(polls.get(), 1);
        assert_eq!(output.filled(), b"x");
    }

    #[test]
    fn h1_batch_delivery_releases_a_ready_refill() {
        let reads = SocketReads::default();
        reads.begin_response();
        reads.record_read();
        let mut body = waiting_body(&reads);
        body.inner.steps.push_back(Step::Pending);
        let polls = Rc::new(Cell::new(0));
        let mut io = ReadCountingIo::new(ImmediateReadIo(polls.clone()), reads.clone());
        let mut context = Context::from_waker(std::task::Waker::noop());
        let mut storage = [0; 1];
        let mut output = hyper::rt::ReadBuf::new(&mut storage);
        assert!(
            hyper::rt::Read::poll_read(Pin::new(&mut io), &mut context, output.unfilled())
                .is_pending()
        );
        assert!(
            matches!(Pin::new(&mut body).poll_next(&mut context), Poll::Ready(Some(Ok(bytes))) if bytes == b"buffered"[..])
        );
        assert!(
            hyper::rt::Read::poll_read(Pin::new(&mut io), &mut context, output.unfilled())
                .is_ready()
        );
        assert_eq!(polls.get(), 1);
        assert_eq!(reads.reads(), 2);
    }

    #[test]
    fn h1_same_read_frames_cross_channel_pending_before_refill_handoff() {
        let reads = SocketReads::default();
        reads.begin_response();
        reads.record_read();
        let mut body = SocketReadBatches::new(
            Scripted {
                steps: [
                    Step::Frame(b"one"),
                    Step::Pending,
                    Step::Frame(b"two"),
                    Step::Pending,
                ]
                .into(),
                reads: reads.clone(),
            },
            Some(reads.clone()),
        );
        let mut context = Context::from_waker(std::task::Waker::noop());
        assert!(Pin::new(&mut body).poll_next(&mut context).is_pending());
        assert!(Pin::new(&mut body).poll_next(&mut context).is_pending());
        assert_eq!(
            body.batch.len(),
            6,
            "body-channel Pending cannot split same-read frames"
        );
        body.inner.steps.push_back(Step::Pending);
        assert!(reads.pause_refill_for_body(context.waker()));
        assert!(
            matches!(Pin::new(&mut body).poll_next(&mut context), Poll::Ready(Some(Ok(bytes))) if bytes == b"onetwo"[..])
        );
        assert!(!reads.pause_refill_for_body(context.waker()));
    }

    #[test]
    fn multiplexed_read_state_does_not_park_a_connection_for_one_body() {
        let reads = SocketReads::default();
        // HTTP/2 never calls begin_response on its shared connection state.
        reads.record_read();
        let body = waiting_body(&reads);
        let polls = Rc::new(Cell::new(0));
        let mut io = ReadCountingIo::new(ImmediateReadIo(polls.clone()), reads);
        let mut context = Context::from_waker(std::task::Waker::noop());
        let mut storage = [0; 1];
        let mut output = hyper::rt::ReadBuf::new(&mut storage);
        assert!(
            hyper::rt::Read::poll_read(Pin::new(&mut io), &mut context, output.unfilled())
                .is_ready()
        );
        assert_eq!(polls.get(), 1);
        drop(body);
    }

    #[test]
    fn without_read_state_every_frame_is_a_batch_at_pending() {
        let stream = SocketReadBatches::new(
            Scripted {
                steps: vec![
                    Step::Frame(b"a"),
                    Step::Pending,
                    Step::Frame(b"b"),
                    Step::Pending,
                ]
                .into(),
                reads: SocketReads::default(),
            },
            None,
        );
        let collected: Vec<Vec<u8>> =
            futures::executor::block_on(stream.map(|batch| batch.unwrap().to_vec()).collect());
        assert_eq!(collected, [b"a".to_vec(), b"b".to_vec()]);
    }

    /// Two HTTP/2 streams share one connection's read state. When both hold
    /// a batch while the connection is mid-read, the drain that follows must
    /// wake both: a single shared slot kept only the later registration, so
    /// the first stream stayed parked with its batch until its own next frame
    /// arrived, delivering the token late and merged with a later read.
    #[test]
    fn multiplexed_streams_waiting_on_one_drain_are_all_woken() {
        let reads = SocketReads::default();
        // HTTP/2 never calls begin_response; the connection is mid-read.
        reads.record_read();
        let stream = |frame: &'static [u8]| {
            SocketReadBatches::new(
                Scripted {
                    steps: [Step::Frame(frame), Step::Park, Step::Park, Step::Park].into(),
                    reads: reads.clone(),
                },
                Some(reads.clone()),
            )
        };
        let mut first = stream(b"first");
        let mut second = stream(b"second");
        let first_wakes = Arc::new(WakeCount(std::sync::atomic::AtomicUsize::new(0)));
        let second_wakes = Arc::new(WakeCount(std::sync::atomic::AtomicUsize::new(0)));
        let first_waker = std::task::Waker::from(first_wakes.clone());
        let second_waker = std::task::Waker::from(second_wakes.clone());
        let mut first_context = Context::from_waker(&first_waker);
        let mut second_context = Context::from_waker(&second_waker);
        assert!(
            Pin::new(&mut first)
                .poll_next(&mut first_context)
                .is_pending()
        );
        assert!(
            Pin::new(&mut second)
                .poll_next(&mut second_context)
                .is_pending()
        );
        // Re-polling a stream must not register it twice.
        assert!(
            Pin::new(&mut first)
                .poll_next(&mut first_context)
                .is_pending()
        );
        assert_eq!(first_wakes.0.load(Ordering::Relaxed), 0);
        assert_eq!(second_wakes.0.load(Ordering::Relaxed), 0);

        // The connection finished the read and went back to the socket.
        reads.record_waiting();
        assert_eq!(
            first_wakes.0.load(Ordering::Relaxed),
            1,
            "the earlier stream must not be left parked with its batch"
        );
        assert_eq!(second_wakes.0.load(Ordering::Relaxed), 1);
        assert!(
            matches!(Pin::new(&mut first).poll_next(&mut first_context), Poll::Ready(Some(Ok(bytes))) if bytes == b"first"[..])
        );
        assert!(
            matches!(Pin::new(&mut second).poll_next(&mut second_context), Poll::Ready(Some(Ok(bytes))) if bytes == b"second"[..])
        );
        // Both were delivered within the read that carried them.
        assert_eq!(reads.reads(), 1);
    }
}
