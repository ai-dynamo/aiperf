// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker-local WebSocket connection-driver primitives.

#![allow(clippy::result_large_err)]

use std::cell::RefCell;
use std::collections::VecDeque;
use std::fmt::{self, Display, Formatter};
use std::future::Future;
use std::pin::Pin;
use std::rc::Rc;

use futures::stream::{SplitSink, SplitStream};
use futures::{FutureExt, Sink, SinkExt, Stream, StreamExt};
use tokio::sync::{Notify, mpsc};
use tokio::task::JoinHandle;
use tokio_tungstenite::tungstenite::{
    Error as TungsteniteError, Message,
    protocol::frame::{
        Frame,
        coding::{Data, OpCode},
    },
};

use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::endpoint::PreparedWsMessage;
use aiperf_core::model::exchange::endpoint::PreparedWsMessageRole;
use aiperf_core::model::exchange::endpoint::PreparedWsOpcode;
use aiperf_core::model::exchange::endpoint::PreparedWsOperation;

const CONTROL_QUEUE_CAPACITY: usize = 4;
const PEER_CLOSE_HANDSHAKE_NS: i64 = 1_000_000_000;
/// Maximum frames delivered while a matured bound awaits a terminal response.
/// A readable terminal still wins, but continuous control/nonterminal traffic
/// cannot keep the request alive past that bound indefinitely.
///
/// This is a liveness cap, not a measurement bound: it only applies once the
/// operation deadline or configured cancellation has already matured, when a
/// parked read would fail the request immediately. A larger value only extends
/// how long ready traffic can outlive that bound; a smaller one discards more
/// of an already-ready backlog before its terminal. It counts frames rather
/// than time because, once ready, reads complete without the clock advancing.
const DUE_READ_BUDGET: usize = 64;

/// Count and byte bounds for one socket's outbound application queue.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ApplicationQueueLimits {
    max_commands: usize,
    max_bytes: usize,
    max_frame_bytes: usize,
}

impl ApplicationQueueLimits {
    /// Create queue limits already validated by configuration loading.
    pub const fn new(max_commands: usize, max_bytes: usize) -> Self {
        Self {
            max_commands,
            max_bytes,
            max_frame_bytes: max_bytes,
        }
    }

    /// Bound each data fragment so a control frame retains writer capacity.
    pub const fn with_max_frame_bytes(mut self, max_frame_bytes: usize) -> Self {
        self.max_frame_bytes = max_frame_bytes;
        self
    }
}

/// Stable reason an equivalent HTTP/SSE operation replaced WebSocket before send.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum FallbackReason {
    /// DNS, TCP, or pre-application handshake I/O failed.
    NetworkConnect,
    /// The peer explicitly does not expose the requested WebSocket upgrade.
    UnsupportedUpgrade,
}

impl FallbackReason {
    /// Stable artifact value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::NetworkConnect => "network_connect",
            Self::UnsupportedUpgrade => "unsupported_upgrade",
        }
    }
}

/// Classify only failures eligible for a dialect-declared pre-send fallback.
pub(crate) fn classify_upgrade_failure(error: &TungsteniteError) -> Option<FallbackReason> {
    match error {
        TungsteniteError::Io(_) => Some(FallbackReason::NetworkConnect),
        TungsteniteError::Http(response) if matches!(response.status().as_u16(), 426 | 501) => {
            Some(FallbackReason::UnsupportedUpgrade)
        }
        _ => None,
    }
}

/// Validate the complete immutable operation before its first message is queued.
pub(crate) fn validate_application_queue(
    operation: &PreparedWsOperation,
    limits: ApplicationQueueLimits,
) -> Result<usize, WsDriverError> {
    if operation.messages().len() > limits.max_commands {
        return Err(WsDriverError::QueueCommandLimit {
            actual: operation.messages().len(),
            limit: limits.max_commands,
        });
    }
    let bytes = operation
        .messages()
        .iter()
        .try_fold(0_usize, |total, message| {
            total.checked_add(message.payload().len())
        });
    match bytes {
        Some(actual) if actual <= limits.max_bytes => Ok(actual),
        Some(actual) => Err(WsDriverError::QueueByteLimit {
            actual,
            limit: limits.max_bytes,
        }),
        None => Err(WsDriverError::QueueByteOverflow),
    }
}

/// Clock-driven operation limits applied by the split socket driver.
#[derive(Clone, Copy, Debug)]
pub struct DriverTiming {
    /// Absolute end-to-end operation deadline.
    pub deadline_ns: Option<i64>,
    /// Absolute age-based connection rotation boundary.
    pub rotation_deadline_ns: i64,
    /// Interval between keepalive pings.
    pub ping_interval_ns: i64,
    /// Maximum silence between complete application messages.
    pub stream_idle_timeout_ns: i64,
    /// Relative cancellation delay armed after measured input is flushed.
    pub cancel_after_ns: Option<i64>,
}

/// One event produced by the socket driver.
#[derive(Debug)]
pub enum DriverEvent {
    /// An application message was flushed successfully.
    Flushed {
        /// Logical role assigned before dispatch.
        role: PreparedWsMessageRole,
        /// Timestamp sampled immediately after `SinkExt::send` completed.
        timestamp_ns: i64,
    },
    /// A complete reassembled application message was received.
    Application {
        /// Message payload.
        payload: bytes::Bytes,
        /// Whether the WebSocket opcode was text.
        is_text: bool,
        /// Clock timestamp after the complete message was yielded.
        timestamp_ns: i64,
    },
}

/// Explicit driver failures suitable for a library hot path.
#[derive(Debug)]
#[allow(clippy::result_large_err)]
pub enum WsDriverError {
    QueueCommandLimit { actual: usize, limit: usize },
    QueueByteLimit { actual: usize, limit: usize },
    QueueByteOverflow,
    MissingMeasuredInput,
    InvalidTextMessage,
    ApplicationQueueClosed,
    UnexpectedMeasuredInputFlush,
    ControlQueueFull,
    WriterStopped,
    Write(TungsteniteError),
    Read(TungsteniteError),
    PeerClosed,
    ResponseByteLimit { actual: usize, limit: usize },
    ResponseByteOverflow,
    StreamIdleTimeout,
    OperationDeadline,
    RequestCancellation,
    ConnectionRotation,
    CloseHandshakeTimeout,
    Reunite,
}

impl Display for WsDriverError {
    fn fmt(&self, formatter: &mut Formatter<'_>) -> fmt::Result {
        match self {
            Self::QueueCommandLimit { actual, limit } => write!(
                formatter,
                "websocket operation queues {actual} commands; limit is {limit}"
            ),
            Self::QueueByteLimit { actual, limit } => write!(
                formatter,
                "websocket operation queues {actual} payload bytes; limit is {limit}"
            ),
            Self::QueueByteOverflow => {
                formatter.write_str("websocket application queue byte count overflowed")
            }
            Self::MissingMeasuredInput => {
                formatter.write_str("websocket operation has no measured input message")
            }
            Self::InvalidTextMessage => {
                formatter.write_str("websocket text application message is not UTF-8")
            }
            Self::ApplicationQueueClosed => {
                formatter.write_str("websocket application writer stopped before enqueue")
            }
            Self::UnexpectedMeasuredInputFlush => formatter.write_str(
                "websocket writer reported more measured-input flushes than were queued",
            ),
            Self::ControlQueueFull => formatter.write_str("websocket control queue is full"),
            Self::WriterStopped => {
                formatter.write_str("websocket writer stopped before returning its socket half")
            }
            Self::Write(error) => write!(formatter, "websocket write failed: {error}"),
            Self::Read(error) => write!(formatter, "websocket read failed: {error}"),
            Self::PeerClosed => formatter.write_str("websocket peer closed the connection"),
            Self::ResponseByteLimit { actual, limit } => write!(
                formatter,
                "websocket response consumed {actual} bytes; limit is {limit}"
            ),
            Self::ResponseByteOverflow => {
                formatter.write_str("websocket response byte count overflowed")
            }
            Self::StreamIdleTimeout => {
                formatter.write_str("websocket response stream reached its idle timeout")
            }
            Self::OperationDeadline => {
                formatter.write_str("websocket operation reached its deadline")
            }
            Self::RequestCancellation => formatter.write_str("websocket request was cancelled"),
            Self::ConnectionRotation => {
                formatter.write_str("websocket connection reached its rotation boundary")
            }
            Self::CloseHandshakeTimeout => {
                formatter.write_str("websocket reciprocal close handshake reached its deadline")
            }
            Self::Reunite => formatter.write_str("websocket split halves could not be reunited"),
        }
    }
}

impl std::error::Error for WsDriverError {}

enum ControlCommand {
    Send(Message),
    Flush,
    FlushPeerClose,
    Finish,
}

#[derive(Default)]
struct ControlProgress {
    needs_finish: bool,
    has_flushed_peer_close: bool,
}

impl ControlProgress {
    fn merge(&mut self, other: Self) {
        self.needs_finish |= other.needs_finish;
        self.has_flushed_peer_close |= other.has_flushed_peer_close;
    }
}

enum WriterNotice<S>
where
    S: Sink<Message, Error = TungsteniteError> + Unpin,
{
    Flushed {
        role: PreparedWsMessageRole,
        timestamp_ns: i64,
    },
    PeerCloseFlushed,
    Finished(SplitSink<S, Message>),
    Failed(WsDriverError),
}

/// One split, turn-serialized socket operation.
///
/// The writer half lives on a worker-local task. The owner continues polling the
/// read half, deadlines, and control traffic while a write is backpressured.
pub struct SocketOperationDriver<S>
where
    S: Stream<Item = Result<Message, TungsteniteError>>
        + Sink<Message, Error = TungsteniteError>
        + Unpin
        + 'static,
{
    clock: Rc<dyn Clock>,
    read: Option<SplitStream<S>>,
    application_tx: Option<mpsc::Sender<PreparedWsMessage>>,
    control_tx: mpsc::Sender<ControlCommand>,
    notices: Rc<RefCell<VecDeque<WriterNotice<S>>>>,
    notice: Rc<Notify>,
    writer: JoinHandle<()>,
    pending: VecDeque<DriverEvent>,
    timing: DriverTiming,
    next_ping_ns: i64,
    remaining_measured_inputs: usize,
    has_input_completed: bool,
    cancellation_deadline_ns: Option<i64>,
    last_application_receive_ns: i64,
    response_bytes: usize,
    max_response_bytes: usize,
    /// Frames observed while any matured bound awaits a terminal response.
    due_read_count: usize,
    finished_sink: Option<SplitSink<S, Message>>,
    peer_close_deadline_ns: Option<i64>,
    has_flushed_peer_close: bool,
    /// Operation-deadline sleep. Built once for the driver's lifetime and
    /// reused: its absolute deadline never changes, so re-boxing it on every
    /// `next()` iteration is avoided. Only this sleep and `rotation_sleep` are
    /// hoisted; the ping and post-input idle sleeps move with every received
    /// event / ping and are still rebuilt (and polled) per iteration. Both
    /// sleeps target an absolute instant converted when first polled, so a
    /// first poll that happens late cannot push either deadline past its
    /// configured time.
    operation_deadline_sleep: Pin<Box<dyn Future<Output = ()>>>,
    /// Connection-rotation sleep, built once for the same reason.
    rotation_sleep: Pin<Box<dyn Future<Output = ()>>>,
}

impl<S> SocketOperationDriver<S>
where
    S: Stream<Item = Result<Message, TungsteniteError>>
        + Sink<Message, Error = TungsteniteError>
        + Unpin
        + 'static,
{
    /// Split a socket, start its independent writer, and enqueue one operation.
    pub fn start(
        socket: S,
        clock: Rc<dyn Clock>,
        operation: &PreparedWsOperation,
        queue_limits: ApplicationQueueLimits,
        timing: DriverTiming,
        max_response_bytes: usize,
    ) -> Result<Self, WsDriverError> {
        validate_application_queue(operation, queue_limits)?;
        let remaining_measured_inputs = operation
            .messages()
            .iter()
            .filter(|message| message.role() == PreparedWsMessageRole::MeasuredInput)
            .count();
        if remaining_measured_inputs == 0 {
            return Err(WsDriverError::MissingMeasuredInput);
        }
        let (sink, read) = socket.split();
        let (application_tx, application_rx) = mpsc::channel(queue_limits.max_commands);
        let (control_tx, control_rx) = mpsc::channel(CONTROL_QUEUE_CAPACITY);
        let notices = Rc::new(RefCell::new(VecDeque::with_capacity(
            operation.messages().len() + 1,
        )));
        let notice = Rc::new(Notify::new());
        let writer = tokio::task::spawn_local(writer_loop(
            sink,
            application_rx,
            control_rx,
            clock.clone(),
            queue_limits.max_frame_bytes,
            notices.clone(),
            notice.clone(),
        ));
        for message in operation.messages() {
            application_tx
                .try_send(message.clone())
                .map_err(|_| WsDriverError::ApplicationQueueClosed)?;
        }
        let now_ns = clock.now_ns();
        // These two deadlines are fixed for this driver's lifetime, so build
        // their futures once here and reuse them. The ping, idle,
        // cancellation, and peer-close sleeps depend on mutable state and are
        // still built per `next()` iteration. Both target absolute instants
        // resolved against the clock at their first poll (see
        // `deadline_sleep`), which can come after the deadline when the first
        // `next()` call or the writer's flush resumes late.
        let operation_deadline_sleep = Box::pin(deadline_sleep(clock.clone(), timing.deadline_ns));
        let rotation_sleep = Box::pin(deadline_sleep(
            clock.clone(),
            Some(timing.rotation_deadline_ns),
        ));
        Ok(Self {
            clock,
            read: Some(read),
            application_tx: Some(application_tx),
            control_tx,
            notices,
            notice,
            writer,
            pending: VecDeque::with_capacity(operation.messages().len()),
            timing,
            next_ping_ns: now_ns.saturating_add(timing.ping_interval_ns),
            remaining_measured_inputs,
            has_input_completed: false,
            cancellation_deadline_ns: None,
            last_application_receive_ns: now_ns,
            response_bytes: 0,
            max_response_bytes,
            due_read_count: 0,
            finished_sink: None,
            peer_close_deadline_ns: None,
            has_flushed_peer_close: false,
            operation_deadline_sleep,
            rotation_sleep,
        })
    }

    /// Progress reads, successful flush notifications, keepalive, and deadlines.
    ///
    /// Configured cancellation is decided at the first poll that observes its
    /// deadline has passed. As in HTTP's response-biased
    /// `race_cancel_after_send`, an application frame already readable at that
    /// poll is still delivered, and the request is cancelled at the first read
    /// found parked or once [`DUE_READ_BUDGET`] frames have been read without
    /// a terminal response. A real clock cannot tell a frame that landed just before
    /// the deadline but was observed late from one that landed just after, so
    /// readiness at observation, not the observation timestamp, is the tie
    /// rule. The ordinary operation deadline uses the same response-biased
    /// final poll: a readable application frame is delivered, while a parked
    /// read loses to the already-matured timer.
    ///
    /// Unlike HTTP, where a transport error completing in that final poll is
    /// reported as itself, a stream end, read failure or peer Close observed
    /// once the deadline has passed is reported as
    /// [`WsDriverError::RequestCancellation`]: it delivered no response, and a
    /// retryable peer close would re-send the request after its cancellation.
    pub async fn next(&mut self) -> Result<DriverEvent, WsDriverError> {
        loop {
            // A due configured cancellation is arbitrated before writer or
            // peer-close notices: neither is a response, and either could
            // otherwise become a retryable failure after the cancellation.
            let now_ns = self.clock.now_ns();
            if self.is_cancellation_due(now_ns) {
                // A strictly expired lower-ranked bound still rejects the
                // response, but cancellation supplies the classification.
                if let Some(error) = self.boundary_error(now_ns) {
                    return Err(error);
                }
                if let Some(event) = self.pending.pop_front() {
                    return Ok(event);
                }
                self.read_ready_after_cancellation()?;
                continue;
            }
            self.drain_notices()?;
            if self.has_flushed_peer_close {
                return Err(WsDriverError::PeerClosed);
            }
            if let Some(event) = self.pending.pop_front() {
                return Ok(event);
            }
            let now_ns = self.clock.now_ns();
            if let Some(error) = self.boundary_error(now_ns) {
                return Err(error);
            }
            if self.is_cancellation_due(now_ns) {
                self.read_ready_after_cancellation()?;
                continue;
            }
            let can_read_or_ping = self.peer_close_deadline_ns.is_none();
            let read = self.read.as_mut().ok_or(WsDriverError::WriterStopped)?;
            let notice = self.notice.notified();
            let ping = self
                .clock
                .clone()
                .sleep(self.next_ping_ns.saturating_sub(now_ns));
            let idle = deadline_sleep(
                self.clock.clone(),
                self.has_input_completed.then_some(
                    self.last_application_receive_ns
                        .saturating_add(self.timing.stream_idle_timeout_ns),
                ),
            );
            let deadline = &mut self.operation_deadline_sleep;
            let cancellation = deadline_sleep(self.clock.clone(), self.cancellation_deadline_ns);
            let rotation = &mut self.rotation_sleep;
            let peer_close = deadline_sleep(self.clock.clone(), self.peer_close_deadline_ns);
            tokio::select! {
                biased;
                // HTTP's `race_cancel` polls the response first at an exact
                // deadline tie. The read half owns the same priority here: a
                // dialect terminal already readable at the boundary must be
                // classified before any timer can settle the operation.
                message = read.next(), if can_read_or_ping => {
                    let now_ns = self.clock.now_ns();
                    if self.is_cancellation_due(now_ns) {
                        // A due cancellation consults lower-ranked bounds before
                        // handling the frame. With no cancellation, a waiting
                        // read that became ready is delivered instead of being
                        // rejected merely because observation resumed late.
                        if let Some(error) = self.boundary_error(now_ns) {
                            return Err(error);
                        }
                        self.on_message_after_cancellation_due(message)?;
                    } else {
                        self.on_message(message)?;
                    }
                }
                () = deadline => return Err(WsDriverError::OperationDeadline),
                // Decided at the top of the loop, against a fresh reading.
                () = cancellation => {}
                () = rotation => return Err(WsDriverError::ConnectionRotation),
                () = idle => return Err(WsDriverError::StreamIdleTimeout),
                () = peer_close => return Err(WsDriverError::CloseHandshakeTimeout),
                () = notice => {}
                () = ping, if can_read_or_ping => {
                    self.try_send_optional_control(ControlCommand::Send(Message::Ping(bytes::Bytes::new())))?;
                    self.next_ping_ns = self.clock.now_ns().saturating_add(self.timing.ping_interval_ns);
                }
            }
        }
    }

    fn boundary_error(&self, now_ns: i64) -> Option<WsDriverError> {
        // The operation deadline is deliberately absent: `next` polls the read
        // half before its matured timer, so an application frame readable at
        // that observation wins even when the driver resumes late. Strictly
        // expired rotation and close/idle boundaries retain their timestamp
        // rule and fail before another read.
        // A due configured cancellation is decided by the caller against read
        // readiness (see `next`), not by its observation timestamp.
        let is_cancellation_due = self.is_cancellation_due(now_ns);
        let later_bound = if now_ns > self.timing.rotation_deadline_ns {
            Some(WsDriverError::ConnectionRotation)
        } else if self
            .peer_close_deadline_ns
            .is_some_and(|deadline_ns| now_ns > deadline_ns)
        {
            Some(WsDriverError::CloseHandshakeTimeout)
        } else if self.has_input_completed
            && now_ns
                > self
                    .last_application_receive_ns
                    .saturating_add(self.timing.stream_idle_timeout_ns)
        {
            Some(WsDriverError::StreamIdleTimeout)
        } else {
            None
        };
        // A lower-ranked bound strictly expired while the cancellation is due
        // still rejects the response, but the cancellation keeps its
        // precedence.
        later_bound.map(|error| {
            if is_cancellation_due {
                WsDriverError::RequestCancellation
            } else {
                error
            }
        })
    }

    fn is_cancellation_due(&self, now_ns: i64) -> bool {
        self.cancellation_deadline_ns
            .is_some_and(|deadline_ns| now_ns >= deadline_ns)
    }

    /// Deliver one frame already readable after the configured cancellation's
    /// deadline was observed. If the read is parked and the ordinary operation
    /// deadline is also due, retain the read-arm's deadline classification;
    /// otherwise report the configured cancellation.
    fn read_ready_after_cancellation(&mut self) -> Result<(), WsDriverError> {
        let message = match self.read.as_mut() {
            Some(read) if self.peer_close_deadline_ns.is_none() => read.next().now_or_never(),
            _ => None,
        };
        match message {
            Some(message) => self.on_message_after_cancellation_due(message),
            None => {
                let now_ns = self.clock.now_ns();
                if self
                    .timing
                    .deadline_ns
                    .is_some_and(|deadline_ns| now_ns >= deadline_ns)
                {
                    Err(WsDriverError::OperationDeadline)
                } else {
                    Err(WsDriverError::RequestCancellation)
                }
            }
        }
    }

    /// Handle a read made once the configured cancellation's deadline was
    /// observed (see `next`). An application frame is still delivered; a
    /// stream end, read failure or peer Close is the cancellation, never a
    /// failure to queue its reciprocal flush. A Ping takes the ordinary
    /// optional flush prompt: tungstenite queued its Pong on read, and the
    /// prompt keeps the slot reserved for a later reciprocal close flush.
    fn on_message_after_cancellation_due(
        &mut self,
        message: Option<Result<Message, TungsteniteError>>,
    ) -> Result<(), WsDriverError> {
        match message {
            message @ Some(Ok(Message::Ping(_))) => match self.on_message(message) {
                // The optional flush prompt cannot turn a due cancellation into
                // a protocol failure when the writer has already stopped.
                Err(WsDriverError::WriterStopped) => Err(WsDriverError::RequestCancellation),
                result => result,
            },
            Some(Ok(Message::Close(_))) | Some(Err(_)) | None => {
                Err(WsDriverError::RequestCancellation)
            }
            message => self.on_message(message),
        }
    }

    // Only this driver enqueues controls; the writer can only free capacity.
    // Keep one slot for the mandatory reciprocal-close flush. Tungstenite has
    // already queued a Pong on read, so it only needs a flush prompt.
    fn try_send_optional_control(&self, command: ControlCommand) -> Result<(), WsDriverError> {
        if self.control_tx.is_closed() {
            return Err(WsDriverError::WriterStopped);
        }
        if self.control_tx.capacity() > 1 {
            match self.control_tx.try_send(command) {
                Ok(()) | Err(mpsc::error::TrySendError::Full(_)) => {}
                Err(mpsc::error::TrySendError::Closed(_)) => {
                    return Err(WsDriverError::WriterStopped);
                }
            }
        }
        Ok(())
    }

    fn check_due_read_budget(&mut self, now_ns: i64) -> Result<(), WsDriverError> {
        let is_cancellation_due = self.is_cancellation_due(now_ns);
        let is_operation_deadline_due = self
            .timing
            .deadline_ns
            .is_some_and(|deadline_ns| now_ns >= deadline_ns);
        if !is_cancellation_due && !is_operation_deadline_due {
            self.due_read_count = 0;
            return Ok(());
        }
        self.due_read_count = self.due_read_count.saturating_add(1);
        if self.due_read_count > DUE_READ_BUDGET {
            if is_operation_deadline_due {
                Err(WsDriverError::OperationDeadline)
            } else {
                Err(WsDriverError::RequestCancellation)
            }
        } else {
            Ok(())
        }
    }

    fn on_message(
        &mut self,
        message: Option<Result<Message, TungsteniteError>>,
    ) -> Result<(), WsDriverError> {
        self.check_due_read_budget(self.clock.now_ns())?;
        let message = message
            .ok_or(WsDriverError::PeerClosed)?
            .map_err(WsDriverError::Read)?;
        match message {
            Message::Text(text) => {
                // `Utf8Bytes` is `Bytes`-backed and converts by move, so the
                // received buffer is handed over rather than copied.
                self.on_application(text.into(), true)
            }
            Message::Binary(bytes) => self.on_application(bytes, false),
            Message::Ping(_) => self.try_send_optional_control(ControlCommand::Flush),
            Message::Pong(_) => Ok(()),
            Message::Close(_) => {
                self.control_tx
                    .try_send(ControlCommand::FlushPeerClose)
                    .map_err(|error| match error {
                        mpsc::error::TrySendError::Closed(_) => WsDriverError::WriterStopped,
                        // Sole-producer optional sends retain the close-flush
                        // slot, so a genuinely full queue is not expected here.
                        mpsc::error::TrySendError::Full(_) => WsDriverError::ControlQueueFull,
                    })?;
                self.peer_close_deadline_ns =
                    Some(self.clock.now_ns().saturating_add(PEER_CLOSE_HANDSHAKE_NS));
                Ok(())
            }
            Message::Frame(_) => Ok(()),
        }
    }

    fn on_application(
        &mut self,
        payload: bytes::Bytes,
        is_text: bool,
    ) -> Result<(), WsDriverError> {
        self.response_bytes = self
            .response_bytes
            .checked_add(payload.len())
            .ok_or(WsDriverError::ResponseByteOverflow)?;
        if self.response_bytes > self.max_response_bytes {
            return Err(WsDriverError::ResponseByteLimit {
                actual: self.response_bytes,
                limit: self.max_response_bytes,
            });
        }
        let timestamp_ns = self.clock.now_ns();
        self.last_application_receive_ns = timestamp_ns;
        self.drain_notices()?;
        self.pending.push_back(DriverEvent::Application {
            payload,
            is_text,
            timestamp_ns,
        });
        Ok(())
    }

    fn drain_notices(&mut self) -> Result<(), WsDriverError> {
        loop {
            // A flush can arm an already-matured cancellation. Stop before a
            // later failure notice preempts the common readiness arbitration;
            // leaving it queued also lets a readable application be returned
            // before that failure is observed on a later poll.
            if self.is_cancellation_due(self.clock.now_ns()) {
                break;
            }
            let Some(notice) = self.notices.borrow_mut().pop_front() else {
                break;
            };
            match notice {
                WriterNotice::Flushed { role, timestamp_ns } => {
                    if role == PreparedWsMessageRole::MeasuredInput {
                        self.remaining_measured_inputs = self
                            .remaining_measured_inputs
                            .checked_sub(1)
                            .ok_or(WsDriverError::UnexpectedMeasuredInputFlush)?;
                        if self.remaining_measured_inputs == 0 {
                            self.has_input_completed = true;
                            self.last_application_receive_ns = timestamp_ns;
                            self.cancellation_deadline_ns = self
                                .timing
                                .cancel_after_ns
                                .map(|delay_ns| timestamp_ns.saturating_add(delay_ns.max(0)));
                        }
                    }
                    self.pending
                        .push_back(DriverEvent::Flushed { role, timestamp_ns });
                }
                WriterNotice::PeerCloseFlushed => self.has_flushed_peer_close = true,
                WriterNotice::Finished(sink) => self.finished_sink = Some(sink),
                WriterNotice::Failed(error) => return Err(error),
            }
        }
        Ok(())
    }

    /// Record that the caller accepted this operation's client-visible terminal.
    ///
    /// A delivered terminal is never rewritten as cancelled, so the configured
    /// cancellation is disarmed: draining a backpressured response observer or
    /// closing through [`Self::finish`], even on the deadline instant itself,
    /// cannot turn the settled operation into
    /// [`WsDriverError::RequestCancellation`]. The operation deadline and the
    /// rotation boundary may still end the socket tail, but the caller retains
    /// and drains the settled response rather than rewriting it as a timeout.
    pub fn settle_terminal(&mut self) {
        self.timing.cancel_after_ns = None;
        self.cancellation_deadline_ns = None;
    }

    /// Tear down the writer after a dialect terminal and reunite healthy halves.
    ///
    /// The delivered terminal is authoritative. Teardown failures are emitted
    /// only as labelled post-terminal diagnostics and return no reusable socket;
    /// they are never promoted to the operation's request outcome.
    pub async fn finish(mut self) -> (Option<S>, Vec<DriverEvent>) {
        // Dropping the application sender is what stops the writer: once its
        // queue is closed and drained, `writer_loop` flushes and returns the
        // sink. The Finish command only wakes it sooner, so a full control
        // queue does not cost a healthy socket its reuse.
        self.application_tx.take();
        // Observe an already-reported writer failure before trying to enqueue
        // teardown. Otherwise a closed control channel could mask the real
        // write error as a queue-capacity failure.
        if let Err(error) = self.drain_notices() {
            return self.finish_failed(error);
        }
        if self.finished_sink.is_none()
            && let Err(mpsc::error::TrySendError::Closed(_)) =
                self.control_tx.try_send(ControlCommand::Finish)
        {
            // The writer is gone without a notice: fail now rather than
            // waiting for a Finished notice that cannot come.
            return self.finish_failed(WsDriverError::WriterStopped);
        }
        loop {
            if let Err(error) = self.drain_notices() {
                return self.finish_failed(error);
            }
            if let Some(sink) = self.finished_sink.take() {
                let Some(read) = self.read.take() else {
                    return self.finish_failed(WsDriverError::WriterStopped);
                };
                match sink.reunite(read) {
                    Ok(socket) => {
                        self.writer.abort();
                        return (Some(socket), self.pending.drain(..).collect());
                    }
                    Err(_) => return self.finish_failed(WsDriverError::Reunite),
                }
            }
            let now_ns = self.clock.now_ns();
            if let Some(error) = self.boundary_error(now_ns) {
                return self.finish_failed(error);
            }
            if self.is_cancellation_due(now_ns) {
                return self.finish_failed(WsDriverError::RequestCancellation);
            }
            tokio::select! {
                biased;
                () = deadline_sleep(self.clock.clone(), self.timing.deadline_ns) => {
                    return self.finish_failed(WsDriverError::OperationDeadline);
                }
                () = deadline_sleep(self.clock.clone(), self.cancellation_deadline_ns) => {
                    return self.finish_failed(WsDriverError::RequestCancellation);
                }
                () = deadline_sleep(self.clock.clone(), Some(self.timing.rotation_deadline_ns)) => {
                    return self.finish_failed(WsDriverError::ConnectionRotation);
                }
                () = self.notice.notified() => {}
            }
        }
    }

    fn finish_failed(&mut self, error: impl Display) -> (Option<S>, Vec<DriverEvent>) {
        tracing::warn!(
            component = "websocket",
            post_terminal = true,
            error = %error,
            "websocket teardown failed after a delivered terminal"
        );
        (None, self.pending.drain(..).collect())
    }
}

impl<S> Drop for SocketOperationDriver<S>
where
    S: Stream<Item = Result<Message, TungsteniteError>>
        + Sink<Message, Error = TungsteniteError>
        + Unpin
        + 'static,
{
    fn drop(&mut self) {
        // Abort is nonblocking and does not share capacity with either data queue.
        // Dropping the read half then tears down the socket if the operation did
        // not explicitly reunite it.
        self.writer.abort();
    }
}

async fn writer_loop<S>(
    mut sink: SplitSink<S, Message>,
    mut application_rx: mpsc::Receiver<PreparedWsMessage>,
    mut control_rx: mpsc::Receiver<ControlCommand>,
    clock: Rc<dyn Clock>,
    max_frame_bytes: usize,
    notices: Rc<RefCell<VecDeque<WriterNotice<S>>>>,
    notice: Rc<Notify>,
) where
    S: Stream<Item = Result<Message, TungsteniteError>>
        + Sink<Message, Error = TungsteniteError>
        + Unpin
        + 'static,
{
    let mut needs_finish = false;
    loop {
        if needs_finish && application_rx.is_closed() && application_rx.is_empty() {
            if let Err(error) = sink.flush().await {
                push_notice(
                    &notices,
                    &notice,
                    WriterNotice::Failed(WsDriverError::Write(error)),
                );
            } else {
                push_notice(&notices, &notice, WriterNotice::Finished(sink));
            }
            return;
        }
        let result = tokio::select! {
            biased;
            command = control_rx.recv() => match command {
                Some(ControlCommand::Send(message)) => send_keepalive(&mut sink, message).await.map(|()| None),
                Some(ControlCommand::Flush) => sink.flush().await.map(|()| None).map_err(WsDriverError::Write),
                Some(ControlCommand::FlushPeerClose) => {
                    match sink.flush().await {
                        Ok(()) => {
                            push_notice(&notices, &notice, WriterNotice::PeerCloseFlushed);
                            Ok(None)
                        }
                        Err(error) => Err(WsDriverError::Write(error)),
                    }
                }
                Some(ControlCommand::Finish) => {
                    needs_finish = true;
                    Ok(None)
                }
                None => return,
            },
            message = application_rx.recv() => match message {
                Some(message) => send_application(
                    &mut sink,
                    message,
                    &mut control_rx,
                    &clock,
                    max_frame_bytes,
                )
                .await
                .map(Some),
                None => {
                    needs_finish = true;
                    Ok(None)
                }
            }
        };
        match result {
            Ok(Some((role, timestamp_ns, progress))) => {
                needs_finish |= progress.needs_finish;
                push_notice(
                    &notices,
                    &notice,
                    WriterNotice::Flushed { role, timestamp_ns },
                );
                if progress.has_flushed_peer_close {
                    push_notice(&notices, &notice, WriterNotice::PeerCloseFlushed);
                }
            }
            Ok(None) => {}
            Err(error) => {
                push_notice(&notices, &notice, WriterNotice::Failed(error));
                return;
            }
        }
    }
}

// The only explicit control send is an optional keepalive Ping. A peer Close
// can overtake it on the read half; in that case discard just this stale Ping.
// Fully send it here so SplitSink cannot defer the error into a later close flush.
async fn send_keepalive<S>(
    sink: &mut SplitSink<S, Message>,
    message: Message,
) -> Result<(), WsDriverError>
where
    S: Sink<Message, Error = TungsteniteError> + Unpin,
{
    match sink.send(message).await {
        Ok(())
        | Err(TungsteniteError::Protocol(
            tokio_tungstenite::tungstenite::error::ProtocolError::SendAfterClosing,
        )) => Ok(()),
        Err(error) => Err(WsDriverError::Write(error)),
    }
}

async fn send_application<S>(
    sink: &mut SplitSink<S, Message>,
    message: PreparedWsMessage,
    control_rx: &mut mpsc::Receiver<ControlCommand>,
    clock: &Rc<dyn Clock>,
    max_frame_bytes: usize,
) -> Result<(PreparedWsMessageRole, i64, ControlProgress), WsDriverError>
where
    S: Sink<Message, Error = TungsteniteError> + Unpin,
{
    let role = message.role();
    if message.opcode() == PreparedWsOpcode::Text {
        std::str::from_utf8(message.payload()).map_err(|_| WsDriverError::InvalidTextMessage)?;
    }
    let mut progress = ControlProgress::default();
    if message.payload().is_empty() {
        let data = match message.opcode() {
            PreparedWsOpcode::Text => Data::Text,
            PreparedWsOpcode::Binary => Data::Binary,
        };
        sink.feed(Message::Frame(Frame::message(
            bytes::Bytes::new(),
            OpCode::Data(data),
            true,
        )))
        .await
        .map_err(WsDriverError::Write)?;
        progress.merge(flush_servicing_controls(sink, control_rx).await?);
        return Ok((role, clock.now_ns(), progress));
    }
    let payload = message.payload().clone();
    let mut offset = 0_usize;
    let mut is_first = true;
    while offset < payload.len() {
        let end = offset
            .saturating_add(max_frame_bytes.max(1))
            .min(payload.len());
        let data = if is_first {
            match message.opcode() {
                PreparedWsOpcode::Text => Data::Text,
                PreparedWsOpcode::Binary => Data::Binary,
            }
        } else {
            Data::Continue
        };
        is_first = false;
        sink.feed(Message::Frame(Frame::message(
            payload.slice(offset..end),
            OpCode::Data(data),
            end == payload.len(),
        )))
        .await
        .map_err(WsDriverError::Write)?;
        progress.merge(flush_servicing_controls(sink, control_rx).await?);
        offset = end;
    }
    Ok((role, clock.now_ns(), progress))
}

async fn flush_servicing_controls<S>(
    sink: &mut SplitSink<S, Message>,
    control_rx: &mut mpsc::Receiver<ControlCommand>,
) -> Result<ControlProgress, WsDriverError>
where
    S: Sink<Message, Error = TungsteniteError> + Unpin,
{
    let mut progress = ControlProgress::default();
    loop {
        tokio::select! {
            biased;
            command = control_rx.recv() => match command {
                Some(ControlCommand::Send(control)) => {
                    send_keepalive(sink, control).await?;
                }
                Some(ControlCommand::Flush) => {
                    sink.flush().await.map_err(WsDriverError::Write)?;
                }
                Some(ControlCommand::FlushPeerClose) => {
                    sink.flush().await.map_err(WsDriverError::Write)?;
                    progress.has_flushed_peer_close = true;
                }
                Some(ControlCommand::Finish) => progress.needs_finish = true,
                None => return Err(WsDriverError::WriterStopped),
            },
            result = sink.flush() => {
                result.map_err(WsDriverError::Write)?;
                return Ok(progress);
            }
        }
    }
}

fn push_notice<S>(
    notices: &Rc<RefCell<VecDeque<WriterNotice<S>>>>,
    notify: &Notify,
    value: WriterNotice<S>,
) where
    S: Sink<Message, Error = TungsteniteError> + Unpin,
{
    notices.borrow_mut().push_back(value);
    notify.notify_one();
}

/// Sleep until an absolute deadline on `clock`, or forever when none is set.
///
/// The clock sleep is created only when this future is first polled. A
/// backend may convert `sleep_until` into a relative sleep that starts
/// counting at its own first poll (the default `Clock::sleep_until` body over
/// a lazily started sleep, as on non-Linux `RealClock`); creating and polling
/// it together means that conversion reads the clock at the poll, so a late
/// first poll can never extend the deadline.
async fn deadline_sleep(clock: Rc<dyn Clock>, deadline_ns: Option<i64>) {
    match deadline_ns {
        Some(deadline_ns) => clock.sleep_until(deadline_ns).await,
        None => std::future::pending().await,
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::future::Future;
    use std::pin::Pin;
    use std::rc::Rc;
    use std::task::{Context, Poll, Waker};

    use futures::{Sink, SinkExt, Stream, StreamExt};
    use tokio::sync::oneshot;
    use tokio_tungstenite::accept_async;
    use tokio_tungstenite::tungstenite::{Message, protocol::WebSocketConfig};

    use super::{
        ApplicationQueueLimits, CONTROL_QUEUE_CAPACITY, DriverEvent, DriverTiming,
        SocketOperationDriver,
    };
    use aiperf_core::clock::Clock;
    use aiperf_core::model::exchange::endpoint::PreparedWsMessage;
    use aiperf_core::model::exchange::endpoint::PreparedWsMessageRole;
    use aiperf_core::model::exchange::endpoint::PreparedWsOperation;

    struct BufferedSocket {
        messages: std::collections::VecDeque<Message>,
        flushes: Rc<std::cell::Cell<usize>>,
    }

    impl Stream for BufferedSocket {
        type Item = Result<Message, tokio_tungstenite::tungstenite::Error>;

        fn poll_next(mut self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            match self.messages.pop_front() {
                Some(message) => Poll::Ready(Some(Ok(message))),
                None => Poll::Pending,
            }
        }
    }

    impl Sink<Message> for BufferedSocket {
        type Error = tokio_tungstenite::tungstenite::Error;

        fn poll_ready(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }

        fn start_send(self: Pin<&mut Self>, _: Message) -> Result<(), Self::Error> {
            Ok(())
        }

        fn poll_flush(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
            self.flushes.set(self.flushes.get() + 1);
            Poll::Ready(Ok(()))
        }

        fn poll_close(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }
    }

    fn buffered_control_test(is_close: bool) {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let flushes = Rc::new(std::cell::Cell::new(0));
            let mut messages = std::collections::VecDeque::new();
            for _ in 0..if is_close { 4 } else { 5 } {
                messages.push_back(Message::Ping(bytes::Bytes::new()));
            }
            messages.push_back(if is_close {
                Message::Close(None)
            } else {
                Message::Binary(bytes::Bytes::from_static(b"response"))
            });
            let operation = PreparedWsOperation::new(
                [PreparedWsMessage::text(
                    bytes::Bytes::from_static(b"input"),
                    PreparedWsMessageRole::MeasuredInput,
                )],
                None,
            );
            let clock: Rc<dyn Clock> = sim.clone();
            let mut driver = SocketOperationDriver::start(
                BufferedSocket {
                    messages,
                    flushes: flushes.clone(),
                },
                clock,
                &operation,
                ApplicationQueueLimits::new(1, 5),
                DriverTiming {
                    deadline_ns: Some(1_000_000_000),
                    rotation_deadline_ns: 1_000_000_000,
                    ping_interval_ns: 1_000_000_000,
                    stream_idle_timeout_ns: 1_000_000_000,
                    cancel_after_ns: None,
                },
                64,
            )
            .expect("driver starts");
            if is_close {
                assert!(matches!(
                    driver.next().await,
                    Err(super::WsDriverError::PeerClosed)
                ));
                assert!(flushes.get() > 0, "peer close must be flushed");
            } else {
                assert!(
                    matches!(driver.next().await, Ok(DriverEvent::Application { payload, .. }) if payload == bytes::Bytes::from_static(b"response"))
                );
            }
        });
        assert_eq!(sim.now_ns(), 0);
    }

    #[test]
    fn buffered_pings_do_not_prevent_application_delivery() {
        buffered_control_test(false);
    }

    #[test]
    fn buffered_pings_do_not_prevent_peer_close_flush() {
        buffered_control_test(true);
    }

    #[test]
    fn real_peer_close_flushes_after_buffered_controls() {
        for queued_keepalive in [false, true] {
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            aiperf_core::clock::drive_sim_body(sim.clone(), async {
                use tokio_tungstenite::WebSocketStream;
                use tokio_tungstenite::tungstenite::protocol::Role;

                let (client_io, server_io) = tokio::io::duplex(4096);
                let client = WebSocketStream::from_raw_socket(client_io, Role::Client, None).await;
                let mut server =
                    WebSocketStream::from_raw_socket(server_io, Role::Server, None).await;
                let operation = PreparedWsOperation::new(
                    [PreparedWsMessage::text(
                        bytes::Bytes::from_static(b"input"),
                        PreparedWsMessageRole::MeasuredInput,
                    )],
                    None,
                );
                let clock: Rc<dyn Clock> = sim.clone();
                let mut driver = SocketOperationDriver::start(
                    client,
                    clock,
                    &operation,
                    ApplicationQueueLimits::new(1, 5),
                    DriverTiming {
                        deadline_ns: Some(1_000_000_000),
                        rotation_deadline_ns: 1_000_000_000,
                        ping_interval_ns: 1_000_000_000,
                        stream_idle_timeout_ns: 1_000_000_000,
                        cancel_after_ns: None,
                    },
                    64,
                )
                .expect("driver starts");
                assert!(matches!(
                    driver.next().await,
                    Ok(DriverEvent::Flushed { .. })
                ));
                assert!(matches!(server.next().await, Some(Ok(Message::Text(_)))));
                if !queued_keepalive {
                    for _ in 0..super::CONTROL_QUEUE_CAPACITY {
                        server
                            .send(Message::Ping(bytes::Bytes::new()))
                            .await
                            .expect("send ping");
                    }
                }
                server.send(Message::Close(None)).await.expect("send close");
                if queued_keepalive {
                    driver
                        .try_send_optional_control(super::ControlCommand::Send(Message::Ping(
                            bytes::Bytes::new(),
                        )))
                        .expect("queue keepalive");
                }
                let result = driver.next().await;
                assert!(
                    matches!(result, Err(super::WsDriverError::PeerClosed)),
                    "queued_keepalive={queued_keepalive}: {result:?}"
                );
                loop {
                    match server
                        .next()
                        .await
                        .expect("peer receives close")
                        .expect("valid frame")
                    {
                        Message::Close(_) => break,
                        Message::Pong(_) => {}
                        other => panic!("unexpected peer frame: {other:?}"),
                    }
                }
            });
            assert_eq!(sim.now_ns(), 0);
        }
    }

    #[derive(Default)]
    struct BackpressureState {
        has_application_frame: bool,
        has_ping: bool,
        has_pong: bool,
        reader: Option<Waker>,
        writer: Option<Waker>,
    }

    struct BackpressureSocket {
        state: Rc<RefCell<BackpressureState>>,
    }

    #[derive(Default)]
    struct SequencedWriteState {
        application_frames: usize,
        is_second_ready: bool,
        writer: Option<Waker>,
    }

    struct SequencedWriteSocket {
        state: Rc<RefCell<SequencedWriteState>>,
    }

    struct TimedMessageSocket {
        clock: Rc<dyn Clock>,
        ready_at_ns: i64,
        message: Option<Message>,
        sleep: Option<Pin<Box<dyn Future<Output = ()>>>>,
        flush_count: usize,
        fail_final_flush: bool,
    }

    impl TimedMessageSocket {
        fn new(clock: Rc<dyn Clock>, ready_at_ns: i64) -> Self {
            Self {
                clock,
                ready_at_ns,
                message: Some(Message::Text(String::from("terminal").into())),
                sleep: None,
                flush_count: 0,
                fail_final_flush: false,
            }
        }

        fn failing_final_flush(clock: Rc<dyn Clock>) -> Self {
            Self {
                fail_final_flush: true,
                ..Self::new(clock, 0)
            }
        }
    }

    impl Stream for TimedMessageSocket {
        type Item = Result<Message, tokio_tungstenite::tungstenite::Error>;

        fn poll_next(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            let this = self.get_mut();
            if this.message.is_none() {
                return Poll::Pending;
            }
            let sleep = this
                .sleep
                .get_or_insert_with(|| this.clock.clone().sleep_until(this.ready_at_ns));
            match sleep.as_mut().poll(context) {
                Poll::Ready(()) => Poll::Ready(this.message.take().map(Ok)),
                Poll::Pending => Poll::Pending,
            }
        }
    }

    impl Sink<Message> for TimedMessageSocket {
        type Error = tokio_tungstenite::tungstenite::Error;

        fn poll_ready(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }

        fn start_send(self: Pin<&mut Self>, _message: Message) -> Result<(), Self::Error> {
            Ok(())
        }

        fn poll_flush(
            mut self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            self.flush_count += 1;
            if self.fail_final_flush && self.flush_count > 1 {
                Poll::Ready(Err(tokio_tungstenite::tungstenite::Error::Io(
                    std::io::Error::other("scripted post-terminal flush failure"),
                )))
            } else {
                Poll::Ready(Ok(()))
            }
        }

        fn poll_close(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }
    }

    #[derive(Clone, Copy, Debug)]
    enum ReadableBoundary {
        Operation,
        Rotation,
        Cancellation,
    }

    impl ReadableBoundary {
        const ALL: [Self; 3] = [Self::Operation, Self::Rotation, Self::Cancellation];

        fn timing(self, now_ns: i64, deadline_ns: i64) -> DriverTiming {
            const FAR_NS: i64 = 1_000_000_000;
            DriverTiming {
                deadline_ns: match self {
                    Self::Operation => Some(deadline_ns),
                    _ => Some(now_ns.saturating_add(FAR_NS)),
                },
                rotation_deadline_ns: match self {
                    Self::Rotation => deadline_ns,
                    _ => now_ns.saturating_add(FAR_NS),
                },
                ping_interval_ns: FAR_NS,
                stream_idle_timeout_ns: FAR_NS,
                cancel_after_ns: match self {
                    Self::Cancellation => Some(deadline_ns.saturating_sub(now_ns)),
                    _ => None,
                },
            }
        }

        fn assert_error(self, error: &super::WsDriverError) {
            let is_expected = matches!(
                (self, error),
                (Self::Operation, super::WsDriverError::OperationDeadline)
                    | (Self::Rotation, super::WsDriverError::ConnectionRotation)
                    | (
                        Self::Cancellation,
                        super::WsDriverError::RequestCancellation
                    )
            );
            assert!(is_expected, "{self:?} produced {error}");
        }
    }

    fn timed_operation() -> PreparedWsOperation {
        PreparedWsOperation::new(
            [PreparedWsMessage::text(
                bytes::Bytes::from_static(b"request"),
                PreparedWsMessageRole::MeasuredInput,
            )],
            None,
        )
    }

    #[test]
    fn readable_terminal_wins_already_matured_exact_deadline_ties() {
        const DEADLINE_NS: i64 = 1_000;
        for boundary in ReadableBoundary::ALL {
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let event = aiperf_core::clock::drive_sim_body(sim.clone(), async {
                let clock: Rc<dyn Clock> = sim.clone();
                let socket = TimedMessageSocket::new(clock.clone(), DEADLINE_NS);
                let now_ns = clock.now_ns();
                let mut driver = SocketOperationDriver::start(
                    socket,
                    clock.clone(),
                    &timed_operation(),
                    ApplicationQueueLimits::new(1, 64),
                    boundary.timing(now_ns, DEADLINE_NS),
                    64,
                )
                .expect("driver starts");
                assert!(matches!(
                    driver.next().await.expect("input flush"),
                    DriverEvent::Flushed { .. }
                ));
                // Enter `next` at the exact boundary, not one poll before it.
                // Both the read and every relevant timer are now ready.
                sim.advance_to(DEADLINE_NS);
                driver.next().await
            });
            match event {
                Ok(DriverEvent::Application {
                    payload,
                    timestamp_ns,
                    ..
                }) => {
                    assert_eq!(payload, bytes::Bytes::from_static(b"terminal"));
                    assert_eq!(timestamp_ns, DEADLINE_NS, "{boundary:?}");
                }
                other => panic!("{boundary:?} discarded the tied terminal: {other:?}"),
            }
            assert_eq!(sim.now_ns(), DEADLINE_NS);
        }
    }

    /// A terminal that became readable before the ordinary operation deadline
    /// remains a valid response when a loaded reactor first polls the driver
    /// after that deadline. The read is ready, so the matured timer must not
    /// discard it.
    #[test]
    fn terminal_ready_before_operation_deadline_wins_a_late_observation() {
        const DEADLINE_NS: i64 = 1_000;
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let event = aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let clock: Rc<dyn Clock> = sim.clone();
            let socket = TimedMessageSocket::new(clock.clone(), DEADLINE_NS - 1);
            let now_ns = clock.now_ns();
            let mut driver = SocketOperationDriver::start(
                socket,
                clock.clone(),
                &timed_operation(),
                ApplicationQueueLimits::new(1, 64),
                ReadableBoundary::Operation.timing(now_ns, DEADLINE_NS),
                64,
            )
            .expect("driver starts");
            assert!(matches!(
                driver.next().await.expect("input flush"),
                DriverEvent::Flushed { .. }
            ));
            sim.advance_to(DEADLINE_NS + 1);
            driver.next().await
        });
        assert!(
            matches!(
                event,
                Ok(DriverEvent::Application { payload, .. })
                    if payload == bytes::Bytes::from_static(b"terminal")
            ),
            "an on-time readable terminal must survive late observation"
        );
        assert_eq!(sim.now_ns(), DEADLINE_NS + 1);
    }

    /// A clock whose `sleep` starts counting at its first poll, with the
    /// default derived-duration `sleep_until`, as non-Linux `RealClock` arms
    /// `tokio::time::sleep` lazily.
    struct LazyRelativeSleepClock {
        sim: Rc<aiperf_core::clock::SimClock>,
    }

    impl Clock for LazyRelativeSleepClock {
        fn now_ns(&self) -> i64 {
            self.sim.now_ns()
        }

        fn sleep(
            self: Rc<Self>,
            duration_ns: i64,
        ) -> Pin<Box<dyn std::future::Future<Output = ()>>> {
            let sim = self.sim.clone();
            Box::pin(async move { Clock::sleep(sim, duration_ns).await })
        }

        fn drive(
            self: Rc<Self>,
            body: Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            Clock::drive(self.sim.clone(), body)
        }
    }

    /// The hoisted operation-deadline sleep keeps its configured instant when
    /// the first `next()` poll comes after it with the read still parked: it
    /// must not restart the deadline interval from that poll and admit a frame
    /// that only becomes readable after the deadline. Both an eagerly
    /// registering clock and one whose sleeps start at first poll are covered.
    #[test]
    fn operation_deadline_first_polled_late_does_not_admit_a_later_frame() {
        const DEADLINE_NS: i64 = 100;
        const FIRST_POLL_NS: i64 = 150;
        const READABLE_AT_NS: i64 = 200;
        for is_lazy_clock in [false, true] {
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let events = aiperf_core::clock::drive_sim_body(sim.clone(), async {
                let clock: Rc<dyn Clock> = if is_lazy_clock {
                    Rc::new(LazyRelativeSleepClock { sim: sim.clone() })
                } else {
                    sim.clone()
                };
                let socket = TimedMessageSocket::new(sim.clone(), READABLE_AT_NS);
                let now_ns = clock.now_ns();
                let mut driver = SocketOperationDriver::start(
                    socket,
                    clock.clone(),
                    &timed_operation(),
                    ApplicationQueueLimits::new(1, 64),
                    ReadableBoundary::Operation.timing(now_ns, DEADLINE_NS),
                    64,
                )
                .expect("driver starts");
                sim.advance_to(FIRST_POLL_NS);
                let mut events = Vec::new();
                loop {
                    let event = driver.next().await;
                    let is_flush = matches!(event, Ok(DriverEvent::Flushed { .. }));
                    events.push((event, sim.now_ns()));
                    if !is_flush || events.len() > 2 {
                        return events;
                    }
                }
            });
            let (last, observed_at_ns) = events.last().expect("one driver result");
            assert!(
                matches!(last, Err(super::WsDriverError::OperationDeadline)),
                "lazy={is_lazy_clock}: a late first poll must not extend the operation \
                 deadline: {events:?}"
            );
            assert_eq!(
                *observed_at_ns, FIRST_POLL_NS,
                "lazy={is_lazy_clock}: {events:?}"
            );
        }
    }

    /// The rotation boundary rejects a terminal first observed strictly after
    /// it. Operation-deadline readiness arbitration is covered above.
    #[test]
    fn strictly_late_readable_terminal_loses_to_rotation_boundary() {
        const DEADLINE_NS: i64 = 1_000;
        let boundary = ReadableBoundary::Rotation;
        {
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let error = aiperf_core::clock::drive_sim_body(sim.clone(), async {
                let clock: Rc<dyn Clock> = sim.clone();
                let socket = TimedMessageSocket::new(clock.clone(), DEADLINE_NS);
                let now_ns = clock.now_ns();
                let mut driver = SocketOperationDriver::start(
                    socket,
                    clock.clone(),
                    &timed_operation(),
                    ApplicationQueueLimits::new(1, 64),
                    boundary.timing(now_ns, DEADLINE_NS),
                    64,
                )
                .expect("driver starts");
                assert!(matches!(
                    driver.next().await.expect("input flush"),
                    DriverEvent::Flushed { .. }
                ));
                sim.advance_to(DEADLINE_NS + 1);
                driver
                    .next()
                    .await
                    .expect_err("a terminal first observed late must lose")
            });
            boundary.assert_error(&error);
            assert_eq!(sim.now_ns(), DEADLINE_NS + 1);
        }
    }

    /// With no configured cancellation, a frame that became readable before
    /// rotation or stream idle must still be delivered when a parked read is
    /// noticed after that bound. The loop-top strictly-late rejection remains
    /// covered by `strictly_late_readable_terminal_loses_to_rotation_boundary`.
    #[test]
    fn no_cancellation_frame_ready_before_rotation_or_idle_wins_late_observation() {
        const BOUND_NS: i64 = CANCEL_AFTER_NS;
        for rotate in [true, false] {
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            let event = aiperf_core::clock::drive_sim_body(sim.clone(), async {
                let mut driver = CancellationRace {
                    cancel_after_ns: None,
                    rotation_deadline_ns: if rotate { BOUND_NS } else { FAR_NS },
                    stream_idle_timeout_ns: if rotate { FAR_NS } else { BOUND_NS },
                    wakes_on_arrival: false,
                    timer_slack_ns: 10,
                    ..CancellationRace::frame_at(BOUND_NS - 1)
                }
                .start(&sim);
                assert!(matches!(
                    driver.next().await,
                    Ok(DriverEvent::Flushed {
                        role: PreparedWsMessageRole::MeasuredInput,
                        timestamp_ns: 0,
                    })
                ));
                driver.next().await
            });
            assert!(
                matches!(event, Ok(DriverEvent::Application { .. })),
                "rotate={rotate}: an on-time readable response must survive late observation"
            );
        }
    }

    /// Configured cancellation that is not due must not change the read-first
    /// result: an on-time-readable frame is delivered when a parked read is
    /// noticed after stream idle.
    #[test]
    fn configured_cancellation_not_due_frame_ready_before_idle_wins_late_observation() {
        const IDLE_NS: i64 = CANCEL_AFTER_NS;
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let event = aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace {
                cancel_after_ns: Some(FAR_NS),
                stream_idle_timeout_ns: IDLE_NS,
                wakes_on_arrival: false,
                timer_slack_ns: 10,
                ..CancellationRace::frame_at(IDLE_NS - 1)
            }
            .start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            driver.next().await
        });
        assert!(matches!(event, Ok(DriverEvent::Application { .. })));
    }

    /// Direct entry after stream idle retains the loop-top bound: no new read
    /// is admitted, regardless of what the peer might make readable later.
    #[test]
    fn direct_entry_after_stream_idle_times_out_before_another_read() {
        const IDLE_NS: i64 = CANCEL_AFTER_NS;
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace {
                cancel_after_ns: None,
                stream_idle_timeout_ns: IDLE_NS,
                ..CancellationRace::frame_at(IDLE_NS)
            }
            .start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            sim.advance_to(IDLE_NS + 1);
            assert!(matches!(
                driver.next().await,
                Err(super::WsDriverError::StreamIdleTimeout)
            ));
        });
    }

    #[test]
    fn post_terminal_finish_does_not_turn_cancellation_or_flush_failure_into_outcome() {
        for has_cancellation in [false, true] {
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            aiperf_core::clock::drive_sim_body(sim.clone(), async {
                let clock: Rc<dyn Clock> = sim.clone();
                let socket = TimedMessageSocket::failing_final_flush(clock.clone());
                let now_ns = clock.now_ns();
                let mut timing =
                    ReadableBoundary::Operation.timing(now_ns, now_ns.saturating_add(1_000));
                timing.cancel_after_ns = has_cancellation.then_some(0);
                let mut driver = SocketOperationDriver::start(
                    socket,
                    clock,
                    &timed_operation(),
                    ApplicationQueueLimits::new(1, 64),
                    timing,
                    64,
                )
                .expect("driver starts");
                loop {
                    match driver.next().await.expect("delivered terminal") {
                        DriverEvent::Application { .. } => break,
                        DriverEvent::Flushed { .. } => {}
                    }
                }

                let (socket, _) = driver.finish().await;
                assert!(
                    socket.is_none(),
                    "the scripted final flush failed; only socket reuse is lost"
                );
            });
        }
    }

    #[test]
    fn control_frames_progress_while_application_flush_is_backpressured() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let state = Rc::new(RefCell::new(BackpressureState::default()));
            let socket = BackpressureSocket {
                state: state.clone(),
            };
            let operation = PreparedWsOperation::new(
                [PreparedWsMessage::text(
                    bytes::Bytes::from_static(b"data"),
                    PreparedWsMessageRole::MeasuredInput,
                )],
                None,
            );
            let clock: Rc<dyn Clock> = sim.clone();
            let now_ns = clock.now_ns();
            let mut driver = SocketOperationDriver::start(
                socket,
                clock,
                &operation,
                ApplicationQueueLimits::new(1, 4).with_max_frame_bytes(2),
                DriverTiming {
                    deadline_ns: Some(now_ns.saturating_add(1_000_000_000)),
                    rotation_deadline_ns: now_ns.saturating_add(1_000_000_000),
                    ping_interval_ns: 1_000_000_000,
                    stream_idle_timeout_ns: 1_000_000_000,
                    cancel_after_ns: None,
                },
                64,
            )
            .expect("driver starts");

            let event = driver.next().await.expect("writer stays healthy");
            assert!(matches!(event, DriverEvent::Flushed { .. }));
            assert!(state.borrow().has_pong, "peer ping must be answered");
            let _ = driver.finish().await;
        });
        assert_eq!(sim.now_ns(), 0);
    }

    impl Stream for SequencedWriteSocket {
        type Item = Result<Message, tokio_tungstenite::tungstenite::Error>;

        fn poll_next(self: Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Poll::Pending
        }
    }

    impl Sink<Message> for SequencedWriteSocket {
        type Error = tokio_tungstenite::tungstenite::Error;

        fn poll_ready(
            self: Pin<&mut Self>,
            context: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            let mut state = self.state.borrow_mut();
            if state.application_frames == 0 || state.is_second_ready {
                Poll::Ready(Ok(()))
            } else {
                state.writer = Some(context.waker().clone());
                Poll::Pending
            }
        }

        fn start_send(self: Pin<&mut Self>, message: Message) -> Result<(), Self::Error> {
            if matches!(message, Message::Frame(_)) {
                self.state.borrow_mut().application_frames += 1;
            }
            Ok(())
        }

        fn poll_flush(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }

        fn poll_close(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }
    }

    impl Stream for BackpressureSocket {
        type Item = Result<Message, tokio_tungstenite::tungstenite::Error>;

        fn poll_next(self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            let mut state = self.state.borrow_mut();
            if state.has_application_frame && !state.has_ping {
                state.has_ping = true;
                return Poll::Ready(Some(Ok(Message::Ping(bytes::Bytes::from_static(
                    b"health",
                )))));
            }
            state.reader = Some(context.waker().clone());
            Poll::Pending
        }
    }

    impl Sink<Message> for BackpressureSocket {
        type Error = tokio_tungstenite::tungstenite::Error;

        fn poll_ready(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }

        fn start_send(self: Pin<&mut Self>, message: Message) -> Result<(), Self::Error> {
            let mut state = self.state.borrow_mut();
            if let Message::Frame(_) = message {
                state.has_application_frame = true;
                if let Some(reader) = state.reader.take() {
                    reader.wake();
                }
            }
            Ok(())
        }

        fn poll_flush(
            self: Pin<&mut Self>,
            context: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            let mut state = self.state.borrow_mut();
            if state.has_ping {
                // Model tungstenite's automatic Pong being flushed.
                state.has_pong = true;
                Poll::Ready(Ok(()))
            } else {
                state.writer = Some(context.waker().clone());
                Poll::Pending
            }
        }

        fn poll_close(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }
    }

    /// A fragmented application message must not starve control traffic: the
    /// peer's Ping is answered while the remaining fragments are still queued,
    /// so the Pong is decoded before the data message completes.
    ///
    /// Backpressure is modelled by a bounded in-memory pipe rather than a real
    /// TCP socket behind a pausing proxy: a `duplex` buffer smaller than the
    /// payload stalls the writer exactly as a full socket buffer does, and the
    /// server unblocks it by reading. Ordering here is causal, not timed.
    ///
    /// The property holds because `send_application` fragments the payload and
    /// services control commands between fragments, so a complete Text message
    /// cannot be decoded until its FIN fragment arrives.
    #[test]
    fn backpressure_allows_pong_before_remaining_fragments() {
        const FRAME_BYTES: usize = 4 * 1024;
        const PAYLOAD_BYTES: usize = 5 * FRAME_BYTES;
        const WRITER_RESERVE_BYTES: usize = 14 + 131;
        // Smaller than one fragment, so the writer stalls partway through the
        // first one and every later fragment is still queued when the Ping
        // arrives.
        const PIPE_BYTES: usize = 2 * 1024;

        let sim_clock = Rc::new(aiperf_core::clock::SimClock::new());
        let is_pong_first = aiperf_core::clock::drive_sim_body(sim_clock.clone(), async {
            let (client_io, server_io) = tokio::io::duplex(PIPE_BYTES);
            let (pong_before_message, pong_result) = oneshot::channel();
            tokio::task::spawn_local(async move {
                let mut socket = accept_async(server_io)
                    .await
                    .expect("server upgrades the duplex client");
                // Send the Ping before reading anything: the client's writer is
                // stalled on the full pipe, so this is the state the test is
                // about.
                socket
                    .send(Message::Ping(bytes::Bytes::from_static(b"pressure")))
                    .await
                    .expect("server sends ping");
                let is_pong_first = loop {
                    match socket
                        .next()
                        .await
                        .expect("client responds")
                        .expect("client frame is valid")
                    {
                        Message::Pong(payload) => {
                            assert_eq!(payload, bytes::Bytes::from_static(b"pressure"));
                            break true;
                        }
                        Message::Text(_) | Message::Binary(_) => break false,
                        _ => {}
                    }
                };
                if is_pong_first {
                    // Drain the application message so the client's writer can
                    // finish and the driver reaches `Flushed`.
                    loop {
                        match socket
                            .next()
                            .await
                            .expect("client completes the upload")
                            .expect("client frame is valid")
                        {
                            Message::Text(_) | Message::Binary(_) => break,
                            _ => {}
                        }
                    }
                }
                let _ = pong_before_message.send(is_pong_first);
                std::future::pending::<()>().await;
            });

            let clock: Rc<dyn Clock> = sim_clock.clone();
            let websocket_config = WebSocketConfig::default()
                .write_buffer_size(PIPE_BYTES)
                .max_write_buffer_size(PAYLOAD_BYTES + WRITER_RESERVE_BYTES)
                .max_frame_size(Some(FRAME_BYTES));
            let url = url::Url::parse("ws://duplex.invalid/v1/responses").expect("test URL");
            let request = crate::transport::websocket_wire::connector::request(
                &url,
                &aiperf_core::model::exchange::headers::HeaderList::new(),
            )
            .expect("upgrade request builds");
            let socket = crate::transport::websocket_wire::connector::connect_over_stream(
                client_io,
                request,
                websocket_config,
            )
            .await
            .expect("client upgrades over the duplex pair");

            let operation = PreparedWsOperation::new(
                [PreparedWsMessage::text(
                    bytes::Bytes::from(vec![b'x'; PAYLOAD_BYTES]),
                    PreparedWsMessageRole::MeasuredInput,
                )],
                None,
            );
            let now_ns = clock.now_ns();
            let mut driver = SocketOperationDriver::start(
                socket,
                clock,
                &operation,
                ApplicationQueueLimits::new(1, PAYLOAD_BYTES).with_max_frame_bytes(FRAME_BYTES),
                DriverTiming {
                    deadline_ns: Some(now_ns.saturating_add(5_000_000_000)),
                    rotation_deadline_ns: now_ns.saturating_add(5_000_000_000),
                    ping_interval_ns: 5_000_000_000,
                    stream_idle_timeout_ns: 5_000_000_000,
                    cancel_after_ns: None,
                },
                64,
            )
            .expect("driver starts");

            loop {
                if matches!(
                    driver.next().await.expect("writer stays healthy"),
                    DriverEvent::Flushed { .. }
                ) {
                    break;
                }
            }
            let is_pong_first = pong_result.await.expect("server reports ordering");
            let _ = driver.finish().await;
            is_pong_first
        });

        assert!(
            is_pong_first,
            "Pong must overtake the remaining application fragments"
        );
    }

    #[test]
    fn cancellation_arms_only_after_every_measured_input_is_flushed() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let state = Rc::new(RefCell::new(SequencedWriteState::default()));
            let socket = SequencedWriteSocket {
                state: state.clone(),
            };
            let operation = PreparedWsOperation::new(
                [
                    PreparedWsMessage::text(
                        bytes::Bytes::from_static(b"first"),
                        PreparedWsMessageRole::MeasuredInput,
                    ),
                    PreparedWsMessage::text(
                        bytes::Bytes::from_static(b"second"),
                        PreparedWsMessageRole::MeasuredInput,
                    ),
                ],
                None,
            );
            let clock: Rc<dyn Clock> = sim.clone();
            let now_ns = clock.now_ns();
            let mut driver = SocketOperationDriver::start(
                socket,
                clock,
                &operation,
                ApplicationQueueLimits::new(2, 11),
                DriverTiming {
                    deadline_ns: Some(now_ns.saturating_add(1_000_000_000)),
                    rotation_deadline_ns: now_ns.saturating_add(1_000_000_000),
                    ping_interval_ns: 1_000_000_000,
                    stream_idle_timeout_ns: 1_000_000_000,
                    cancel_after_ns: Some(0),
                },
                64,
            )
            .expect("driver starts");

            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    ..
                })
            ));
            {
                let mut state = state.borrow_mut();
                state.is_second_ready = true;
                if let Some(writer) = state.writer.take() {
                    writer.wake();
                }
            }
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    ..
                })
            ));
            assert!(matches!(
                driver.next().await,
                Err(super::WsDriverError::RequestCancellation)
            ));
        });
        assert_eq!(sim.now_ns(), 0);
    }

    const CANCEL_AFTER_NS: i64 = 100;
    const FAR_NS: i64 = 1_000_000_000;

    /// What the peer delivers once the read becomes ready.
    #[derive(Clone, Copy)]
    enum Arrival {
        Frame,
        Close,
        End,
    }

    /// A peer whose single response becomes readable at an exact instant on
    /// the simulation clock, with a write half that accepts every frame
    /// immediately.
    struct TimedReadSocket {
        clock: Rc<dyn Clock>,
        readable_at_ns: i64,
        arrival: Arrival,
        /// Whether arrival wakes the reader. When it does not, the frame lands
        /// unobserved, as on a loaded reactor that polls the driver late.
        wakes_on_arrival: bool,
        /// Pings the peer buffered ahead of the arrival.
        pings_before_arrival: usize,
        wake: Option<Pin<Box<dyn std::future::Future<Output = ()>>>>,
        is_delivered: bool,
        /// Whether every flush after the measured input's stays pending, so the
        /// writer stops draining the control queue.
        stalls_later_flushes: bool,
        flushes: usize,
        /// Notices injected by the read itself, after the driver's top-of-loop
        /// drain and before application handling.
        arrival_notices:
            Option<Rc<RefCell<std::collections::VecDeque<super::WriterNotice<TimedReadSocket>>>>>,
    }

    impl Stream for TimedReadSocket {
        type Item = Result<Message, tokio_tungstenite::tungstenite::Error>;

        fn poll_next(
            mut self: Pin<&mut Self>,
            context: &mut Context<'_>,
        ) -> Poll<Option<Self::Item>> {
            let this = &mut *self;
            if this.is_delivered {
                return Poll::Pending;
            }
            if this.clock.now_ns() >= this.readable_at_ns {
                if this.pings_before_arrival > 0 {
                    this.pings_before_arrival -= 1;
                    return Poll::Ready(Some(Ok(Message::Ping(bytes::Bytes::new()))));
                }
                this.is_delivered = true;
                if matches!(this.arrival, Arrival::Frame)
                    && let Some(notices) = this.arrival_notices.as_ref()
                {
                    notices.borrow_mut().push_back(super::WriterNotice::Failed(
                        super::WsDriverError::Write(tokio_tungstenite::tungstenite::Error::Io(
                            std::io::Error::other("scripted read-arm writer failure"),
                        )),
                    ));
                }
                return Poll::Ready(match this.arrival {
                    Arrival::Frame => Some(Ok(Message::text("terminal"))),
                    Arrival::Close => Some(Ok(Message::Close(None))),
                    Arrival::End => None,
                });
            }
            if this.wakes_on_arrival {
                let clock = this.clock.clone();
                let readable_at_ns = this.readable_at_ns;
                let wake = this
                    .wake
                    .get_or_insert_with(|| clock.sleep_until(readable_at_ns));
                let _ = std::future::Future::poll(wake.as_mut(), context);
            }
            Poll::Pending
        }
    }

    impl Sink<Message> for TimedReadSocket {
        type Error = tokio_tungstenite::tungstenite::Error;

        fn poll_ready(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }

        fn start_send(self: Pin<&mut Self>, _message: Message) -> Result<(), Self::Error> {
            Ok(())
        }

        fn poll_flush(
            mut self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            self.flushes += 1;
            if self.stalls_later_flushes && self.flushes > 1 {
                Poll::Pending
            } else {
                Poll::Ready(Ok(()))
            }
        }

        fn poll_close(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }
    }

    /// The simulation clock as a loaded real reactor reports it to the
    /// driver: from `lag_from_ns` on, every reading is `lag_ns` late, as when
    /// the driver task is polled some time after its timer fired.
    struct ObservationLagClock {
        sim: Rc<aiperf_core::clock::SimClock>,
        lag_from_ns: i64,
        lag_ns: i64,
        /// Extra delay on every timer, as a coarse real timer fires after its
        /// deadline.
        timer_slack_ns: i64,
    }

    impl Clock for ObservationLagClock {
        fn now_ns(&self) -> i64 {
            let now_ns = self.sim.now_ns();
            if now_ns >= self.lag_from_ns {
                now_ns.saturating_add(self.lag_ns)
            } else {
                now_ns
            }
        }

        fn sleep(
            self: Rc<Self>,
            duration_ns: i64,
        ) -> Pin<Box<dyn std::future::Future<Output = ()>>> {
            Clock::sleep(
                self.sim.clone(),
                duration_ns.saturating_add(self.timer_slack_ns),
            )
        }

        fn drive(
            self: Rc<Self>,
            body: Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> aiperf_core::clock::RunOutcome {
            Clock::drive(self.sim.clone(), body)
        }
    }

    /// One configured-cancellation race: measured input flushes at 0, arming
    /// cancellation at `CANCEL_AFTER_NS`.
    struct CancellationRace {
        readable_at_ns: i64,
        arrival: Arrival,
        wakes_on_arrival: bool,
        stream_idle_timeout_ns: i64,
        /// Lag the driver observes from the cancellation deadline on.
        observation_lag_ns: i64,
        /// Delay of every driver timer past its deadline.
        timer_slack_ns: i64,
        /// Pings the peer buffered ahead of the arrival.
        pings_before_arrival: usize,
        /// Whether the writer stalls after flushing the measured input.
        stalls_later_flushes: bool,
        /// Ordinary operation deadline, independent of configured cancellation.
        operation_deadline_ns: i64,
        /// Connection rotation boundary.
        rotation_deadline_ns: i64,
        /// Configured cancellation delay; `None` disables that control.
        cancel_after_ns: Option<i64>,
    }

    impl CancellationRace {
        const fn frame_at(readable_at_ns: i64) -> Self {
            Self {
                readable_at_ns,
                arrival: Arrival::Frame,
                wakes_on_arrival: true,
                stream_idle_timeout_ns: FAR_NS,
                observation_lag_ns: 0,
                timer_slack_ns: 0,
                pings_before_arrival: 0,
                stalls_later_flushes: false,
                operation_deadline_ns: FAR_NS,
                rotation_deadline_ns: FAR_NS,
                cancel_after_ns: Some(CANCEL_AFTER_NS),
            }
        }

        fn start(
            self,
            sim: &Rc<aiperf_core::clock::SimClock>,
        ) -> SocketOperationDriver<TimedReadSocket> {
            let peer_clock: Rc<dyn Clock> = sim.clone();
            let driver_clock: Rc<dyn Clock> = Rc::new(ObservationLagClock {
                sim: sim.clone(),
                lag_from_ns: CANCEL_AFTER_NS,
                lag_ns: self.observation_lag_ns,
                timer_slack_ns: self.timer_slack_ns,
            });
            let socket = TimedReadSocket {
                clock: peer_clock,
                readable_at_ns: self.readable_at_ns,
                arrival: self.arrival,
                wakes_on_arrival: self.wakes_on_arrival,
                pings_before_arrival: self.pings_before_arrival,
                wake: None,
                is_delivered: false,
                stalls_later_flushes: self.stalls_later_flushes,
                flushes: 0,
                arrival_notices: None,
            };
            let operation = PreparedWsOperation::new(
                [PreparedWsMessage::text(
                    bytes::Bytes::from_static(b"data"),
                    PreparedWsMessageRole::MeasuredInput,
                )],
                None,
            );
            SocketOperationDriver::start(
                socket,
                driver_clock,
                &operation,
                ApplicationQueueLimits::new(1, 4),
                DriverTiming {
                    deadline_ns: Some(self.operation_deadline_ns),
                    rotation_deadline_ns: self.rotation_deadline_ns,
                    ping_interval_ns: FAR_NS,
                    stream_idle_timeout_ns: self.stream_idle_timeout_ns,
                    cancel_after_ns: self.cancel_after_ns,
                },
                64,
            )
            .expect("driver starts")
        }
    }

    /// A peer that is ready on every poll, used to prove bounded arbitration
    /// rather than waiting for a real-time scheduling accident.
    struct ContinuousSocket {
        message: Message,
        clock: Rc<aiperf_core::clock::SimClock>,
        advance_each_read: bool,
        reads: Rc<std::cell::Cell<usize>>,
    }

    impl Stream for ContinuousSocket {
        type Item = Result<Message, tokio_tungstenite::tungstenite::Error>;

        fn poll_next(self: Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            self.reads.set(self.reads.get() + 1);
            if self.advance_each_read {
                self.clock.advance_to(self.reads.get() as i64);
            }
            if self.reads.get() > 65 {
                // Without the bound, continuous Pings would keep the operation
                // alive; end the fixture on a terminal event so the test cannot
                // hang.
                return Poll::Ready(Some(Ok(Message::Text(String::from("terminal").into()))));
            }
            Poll::Ready(Some(Ok(self.message.clone())))
        }
    }

    impl Sink<Message> for ContinuousSocket {
        type Error = tokio_tungstenite::tungstenite::Error;

        fn poll_ready(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }

        fn start_send(self: Pin<&mut Self>, _message: Message) -> Result<(), Self::Error> {
            Ok(())
        }

        fn poll_flush(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }

        fn poll_close(
            self: Pin<&mut Self>,
            _context: &mut Context<'_>,
        ) -> Poll<Result<(), Self::Error>> {
            Poll::Ready(Ok(()))
        }
    }

    fn continuous_result(
        message: Message,
        operation_deadline_ns: Option<i64>,
        cancel_after_ns: Option<i64>,
        advance_each_read: bool,
    ) -> (Result<DriverEvent, super::WsDriverError>, i64, usize) {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let reads = Rc::new(std::cell::Cell::new(0));
        let outcome = aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let clock: Rc<dyn Clock> = sim.clone();
            let socket = ContinuousSocket {
                message,
                clock: sim.clone(),
                advance_each_read,
                reads: reads.clone(),
            };
            tokio::task::yield_now().await;
            let mut driver = SocketOperationDriver::start(
                socket,
                clock,
                &timed_operation(),
                ApplicationQueueLimits::new(1, 64),
                DriverTiming {
                    deadline_ns: operation_deadline_ns,
                    rotation_deadline_ns: FAR_NS,
                    ping_interval_ns: FAR_NS,
                    stream_idle_timeout_ns: FAR_NS,
                    cancel_after_ns,
                },
                1_048_576,
            )
            .expect("driver starts");
            for _ in 0..1024 {
                if driver
                    .notices
                    .borrow()
                    .iter()
                    .any(|notice| matches!(notice, super::WriterNotice::Flushed { .. }))
                {
                    break;
                }
                tokio::task::yield_now().await;
            }
            assert!(
                driver
                    .notices
                    .borrow()
                    .iter()
                    .any(|notice| matches!(notice, super::WriterNotice::Flushed { .. })),
                "the writer did not flush measured input"
            );
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            let mut outcome = driver.next().await;
            for _ in 0..130 {
                if outcome.is_err() {
                    break;
                }
                outcome = driver.next().await;
            }
            outcome
        });
        (outcome, sim.now_ns(), reads.get())
    }

    fn ready_messages() -> [Message; 2] {
        [
            Message::Ping(bytes::Bytes::new()),
            Message::Text(String::from("delta").into()),
        ]
    }

    #[test]
    fn sustained_ready_pings_and_apps_end_as_cancellation() {
        for message in ready_messages() {
            let (outcome, now_ns, reads) = continuous_result(message, Some(FAR_NS), Some(0), false);
            assert!(
                matches!(outcome, Err(super::WsDriverError::RequestCancellation)),
                "continuous ready traffic must settle as cancellation: {outcome:?}"
            );
            assert_eq!(now_ns, 0);
            assert!(reads <= 65, "arbitration was not bounded: {reads}");
        }
    }

    #[test]
    fn sustained_ready_pings_and_apps_end_as_operation_deadline() {
        for message in ready_messages() {
            let (outcome, now_ns, reads) = continuous_result(message, Some(0), None, false);
            assert!(
                matches!(outcome, Err(super::WsDriverError::OperationDeadline)),
                "continuous ready traffic must settle as operation deadline: {outcome:?}"
            );
            assert_eq!(now_ns, 0);
            assert!(reads <= 65, "arbitration was not bounded: {reads}");
        }
    }

    #[test]
    fn mid_read_cancellation_outranks_continuous_ready_traffic() {
        for message in ready_messages() {
            let (outcome, now_ns, reads) = continuous_result(message, Some(FAR_NS), Some(2), true);
            assert!(
                matches!(outcome, Err(super::WsDriverError::RequestCancellation)),
                "mid-read cancellation must end the request at the due-read budget: {outcome:?}"
            );
            assert_eq!(now_ns, 66);
            assert!(reads <= 66, "arbitration was not bounded: {reads}");
        }
    }

    #[test]
    fn mid_read_operation_deadline_outranks_continuous_ready_traffic() {
        for message in ready_messages() {
            let (outcome, now_ns, reads) = continuous_result(message, Some(2), None, true);
            assert!(
                matches!(outcome, Err(super::WsDriverError::OperationDeadline)),
                "mid-read operation deadline must end the request at the due-read budget: {outcome:?}"
            );
            assert_eq!(now_ns, 66);
            assert!(reads <= 66, "arbitration was not bounded: {reads}");
        }
    }

    /// Run `race` past its measured-input flush and return the next event.
    fn race_outcome(race: CancellationRace) -> (Result<DriverEvent, super::WsDriverError>, i64) {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let outcome = aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = race.start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            driver.next().await
        });
        (outcome, sim.now_ns())
    }

    /// Entering `next` with both the ordinary operation deadline and configured
    /// cancellation already due must retain the read-arm's classification when
    /// the read is parked: the ordinary deadline wins, not cancellation.
    #[test]
    fn next_entry_operation_deadline_outranks_cancellation_when_read_is_parked() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace {
                operation_deadline_ns: CANCEL_AFTER_NS,
                ..CancellationRace::frame_at(CANCEL_AFTER_NS + 1)
            }
            .start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            sim.advance_to(CANCEL_AFTER_NS);
            assert!(matches!(
                driver.next().await,
                Err(super::WsDriverError::OperationDeadline)
            ));
        });
    }

    /// The same direct next-entry race delivers an already-readable response;
    /// deadline priority is applied only after readiness has been arbitrated.
    #[test]
    fn next_entry_readable_response_wins_with_operation_and_cancellation_due() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace {
                operation_deadline_ns: CANCEL_AFTER_NS,
                ..CancellationRace::frame_at(CANCEL_AFTER_NS)
            }
            .start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            sim.advance_to(CANCEL_AFTER_NS);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Application { .. })
            ));
        });
    }

    /// A pending application was already dispatched by the socket. Without a
    /// due configured cancellation, the ordinary top-of-loop path delivers it
    /// before checking a strictly expired rotation boundary. This intentional
    /// pending-event asymmetry keeps an already-dispatched response.
    #[test]
    fn next_entry_pending_application_precedes_expired_rotation_without_cancellation() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace::frame_at(FAR_NS).start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            driver.timing.rotation_deadline_ns = -1;
            driver.cancellation_deadline_ns = None;
            driver.pending.push_back(DriverEvent::Application {
                payload: bytes::Bytes::from_static(b"pending"),
                is_text: true,
                timestamp_ns: 0,
            });
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Application { payload, .. }) if payload == bytes::Bytes::from_static(b"pending")
            ));
        });
    }

    /// The direct top-of-loop due-cancellation path must still consult the
    /// lower bound before popping that same pending application. Rotation is
    /// strictly expired, so no response is delivered and cancellation supplies
    /// the classification.
    #[test]
    fn next_entry_pending_application_loses_to_expired_rotation_when_cancellation_due() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace::frame_at(FAR_NS).start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            driver.timing.rotation_deadline_ns = -1;
            driver.cancellation_deadline_ns = Some(0);
            driver.pending.push_back(DriverEvent::Application {
                payload: bytes::Bytes::from_static(b"pending"),
                is_text: true,
                timestamp_ns: 0,
            });
            assert!(matches!(
                driver.next().await,
                Err(super::WsDriverError::RequestCancellation)
            ));
        });
    }

    /// A writer failure already queued when cancellation is due must not
    /// bypass readiness arbitration and become a retryable transport failure.
    #[test]
    fn queued_writer_failure_after_cancellation_is_the_cancellation() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace::frame_at(FAR_NS).start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            driver
                .notices
                .borrow_mut()
                .push_back(super::WriterNotice::Failed(super::WsDriverError::Write(
                    tokio_tungstenite::tungstenite::Error::Io(std::io::Error::other(
                        "scripted queued writer failure",
                    )),
                )));
            sim.advance_to(CANCEL_AFTER_NS);
            assert!(matches!(
                driver.next().await,
                Err(super::WsDriverError::RequestCancellation)
            ));
        });
    }

    /// The same queued failure must not preempt a readable application frame:
    /// readiness at the due-cancellation observation wins before any further
    /// failure-notice draining can run inside `on_application`.
    #[test]
    fn queued_writer_failure_does_not_preempt_readable_response_after_cancellation() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace::frame_at(CANCEL_AFTER_NS).start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            driver
                .notices
                .borrow_mut()
                .push_back(super::WriterNotice::Failed(super::WsDriverError::Write(
                    tokio_tungstenite::tungstenite::Error::Io(std::io::Error::other(
                        "scripted queued writer failure",
                    )),
                )));
            sim.advance_to(CANCEL_AFTER_NS);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Application { .. })
            ));
        });
    }

    /// The select read arm injects a writer failure after the driver's
    /// top-of-loop drain. Application handling must queue the response before
    /// that failure can be observed, and must retain the failure for a later
    /// poll rather than dropping it.
    #[test]
    fn read_arm_writer_failure_is_deferred_behind_readable_response() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let clock: Rc<dyn Clock> = sim.clone();
            let arrival_notices = Rc::new(RefCell::new(std::collections::VecDeque::new()));
            let socket = TimedReadSocket {
                clock: clock.clone(),
                readable_at_ns: CANCEL_AFTER_NS,
                arrival: Arrival::Frame,
                wakes_on_arrival: true,
                pings_before_arrival: 0,
                wake: None,
                is_delivered: false,
                stalls_later_flushes: false,
                flushes: 0,
                arrival_notices: Some(arrival_notices.clone()),
            };
            let mut driver = SocketOperationDriver::start(
                socket,
                clock.clone(),
                &timed_operation(),
                ApplicationQueueLimits::new(1, 64),
                DriverTiming {
                    deadline_ns: Some(FAR_NS),
                    rotation_deadline_ns: FAR_NS,
                    ping_interval_ns: FAR_NS,
                    stream_idle_timeout_ns: FAR_NS,
                    cancel_after_ns: Some(CANCEL_AFTER_NS),
                },
                64,
            )
            .expect("driver starts");
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            driver.writer.abort();
            driver.notices = arrival_notices.clone();
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Application { .. })
            ));
            assert!(matches!(
                arrival_notices.borrow().front(),
                Some(super::WriterNotice::Failed(_))
            ));
        });
    }

    /// If draining a flush notice arms an already-matured cancellation, the
    /// same drain must stop before a following failure notice. The flush event
    /// remains deliverable; the next parked read settles as cancellation.
    #[test]
    fn mid_drain_cancellation_arm_preempts_queued_writer_failure() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace::frame_at(FAR_NS).start(&sim);
            driver.writer.abort();
            driver.timing.cancel_after_ns = Some(0);
            let notices = driver.notices.clone();
            notices
                .borrow_mut()
                .push_back(super::WriterNotice::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                });
            notices.borrow_mut().push_back(super::WriterNotice::Failed(
                super::WsDriverError::Write(tokio_tungstenite::tungstenite::Error::Io(
                    std::io::Error::other("scripted following writer failure"),
                )),
            ));
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            assert!(matches!(
                driver.next().await,
                Err(super::WsDriverError::RequestCancellation)
            ));
            assert!(matches!(
                notices.borrow().front(),
                Some(super::WriterNotice::Failed(_))
            ));
        });
    }

    /// The ready-response counterpart to the parked mid-drain control: the
    /// cancellation-arming flush is delivered first, then the readable
    /// application, with the later writer failure still queued.
    #[test]
    fn mid_drain_cancellation_arm_defers_failure_behind_ready_response() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace::frame_at(0).start(&sim);
            driver.writer.abort();
            driver.timing.cancel_after_ns = Some(0);
            let notices = driver.notices.clone();
            notices
                .borrow_mut()
                .push_back(super::WriterNotice::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                });
            notices.borrow_mut().push_back(super::WriterNotice::Failed(
                super::WsDriverError::Write(tokio_tungstenite::tungstenite::Error::Io(
                    std::io::Error::other("scripted following writer failure"),
                )),
            ));
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Application { .. })
            ));
            assert!(matches!(
                notices.borrow().front(),
                Some(super::WriterNotice::Failed(_))
            ));
        });
    }

    /// A flushed peer-close notice is likewise not a response and must not
    /// outrank a configured cancellation whose read remains parked.
    #[test]
    fn queued_peer_close_flush_after_cancellation_is_the_cancellation() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace::frame_at(FAR_NS).start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            driver
                .notices
                .borrow_mut()
                .push_back(super::WriterNotice::PeerCloseFlushed);
            sim.advance_to(CANCEL_AFTER_NS);
            assert!(matches!(
                driver.next().await,
                Err(super::WsDriverError::RequestCancellation)
            ));
        });
    }

    /// The request-execution contract's live exact-tie rule, as HTTP's
    /// `race_cancel_after_send` implements it: a response that completes on the
    /// configured cancellation's exact deadline instant wins, and closing the
    /// settled operation on that same instant does not rewrite it.
    #[test]
    fn response_readable_at_the_exact_cancellation_deadline_wins() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace::frame_at(CANCEL_AFTER_NS).start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            match driver.next().await {
                Ok(DriverEvent::Application { timestamp_ns, .. }) => {
                    assert_eq!(timestamp_ns, CANCEL_AFTER_NS);
                }
                other => panic!("a response on the exact deadline instant must win: {other:?}"),
            }
            driver.settle_terminal();
            let (socket, _) = driver.finish().await;
            assert!(
                socket.is_some(),
                "a settled terminal is not torn down as cancelled"
            );
        });
        assert_eq!(sim.now_ns(), CANCEL_AFTER_NS);
    }

    /// One nanosecond later the read is still parked when the deadline
    /// passes, so the configured cancellation fires on its own instant.
    #[test]
    fn cancellation_fires_at_its_deadline_while_the_read_is_parked() {
        let (outcome, now_ns) = race_outcome(CancellationRace::frame_at(CANCEL_AFTER_NS + 1));
        assert!(
            matches!(outcome, Err(super::WsDriverError::RequestCancellation)),
            "{outcome:?}"
        );
        assert_eq!(now_ns, CANCEL_AFTER_NS);
    }

    /// A deterministic model of a late poll, not a real-clock measurement:
    /// the peer's frame becomes readable before the deadline on the
    /// simulation clock without waking the driver, and the driver's clock
    /// reads 5 ns late from the deadline on. The frame is readable at the poll
    /// that observes the deadline, so it is delivered, as HTTP's biased race
    /// would deliver it, and stamped at the late observation instant.
    #[test]
    fn frame_ready_when_a_late_poll_observes_the_deadline_wins() {
        let (outcome, now_ns) = race_outcome(CancellationRace {
            wakes_on_arrival: false,
            observation_lag_ns: 5,
            ..CancellationRace::frame_at(CANCEL_AFTER_NS - 1)
        });
        match outcome {
            Ok(DriverEvent::Application { timestamp_ns, .. }) => {
                assert_eq!(timestamp_ns, CANCEL_AFTER_NS + 5);
            }
            other => panic!("a frame ready at the late observation must win: {other:?}"),
        }
        assert_eq!(now_ns, CANCEL_AFTER_NS);
    }

    /// The same late observation with the frame landing one nanosecond after
    /// the deadline: the read is still parked when the deadline is observed,
    /// so the request is cancelled.
    #[test]
    fn frame_parked_when_a_late_poll_observes_the_deadline_is_cancelled() {
        let (outcome, now_ns) = race_outcome(CancellationRace {
            observation_lag_ns: 5,
            ..CancellationRace::frame_at(CANCEL_AFTER_NS + 1)
        });
        assert!(
            matches!(outcome, Err(super::WsDriverError::RequestCancellation)),
            "{outcome:?}"
        );
        assert_eq!(now_ns, CANCEL_AFTER_NS);
    }

    /// A stream that ends on the deadline instant delivered no response: it is
    /// the cancellation, not a retryable peer close.
    #[test]
    fn stream_end_on_the_cancellation_deadline_is_the_cancellation() {
        let (outcome, now_ns) = race_outcome(CancellationRace {
            arrival: Arrival::End,
            ..CancellationRace::frame_at(CANCEL_AFTER_NS)
        });
        assert!(
            matches!(outcome, Err(super::WsDriverError::RequestCancellation)),
            "{outcome:?}"
        );
        assert_eq!(now_ns, CANCEL_AFTER_NS);
    }

    /// An ordinary bound already strictly expired at the poll that observes
    /// the cancellation still rejects the readable response, but the
    /// configured cancellation keeps its rank above it, as when the read is
    /// parked. (A bound due exactly on the observation instant lets the
    /// readable response win; see
    /// `readable_terminal_wins_already_matured_exact_deadline_ties`.)
    #[test]
    fn cancellation_outranks_a_lower_bound_due_on_its_tie_instant() {
        let (outcome, now_ns) = race_outcome(CancellationRace {
            stream_idle_timeout_ns: CANCEL_AFTER_NS + 2,
            observation_lag_ns: 5,
            ..CancellationRace::frame_at(CANCEL_AFTER_NS)
        });
        assert!(
            matches!(outcome, Err(super::WsDriverError::RequestCancellation)),
            "{outcome:?}"
        );
        assert_eq!(now_ns, CANCEL_AFTER_NS);
    }

    /// A coarse real timer fires after the deadline, so a read can wake the
    /// driver after the deadline but before the cancellation timer does. The
    /// frame is readable at the poll that observes the deadline and is
    /// delivered.
    #[test]
    fn frame_read_before_a_late_cancellation_timer_is_delivered() {
        let (outcome, now_ns) = race_outcome(CancellationRace {
            timer_slack_ns: 10,
            ..CancellationRace::frame_at(CANCEL_AFTER_NS + 1)
        });
        match outcome {
            Ok(DriverEvent::Application { timestamp_ns, .. }) => {
                assert_eq!(timestamp_ns, CANCEL_AFTER_NS + 1);
            }
            other => panic!("a frame ready when the deadline is observed must win: {other:?}"),
        }
        assert_eq!(now_ns, CANCEL_AFTER_NS + 1);
    }

    /// The same late timer with the stream ending instead: it is read after
    /// the deadline and is the cancellation, not a retryable peer close.
    #[test]
    fn stream_end_read_before_a_late_cancellation_timer_is_the_cancellation() {
        let (outcome, now_ns) = race_outcome(CancellationRace {
            arrival: Arrival::End,
            timer_slack_ns: 10,
            ..CancellationRace::frame_at(CANCEL_AFTER_NS + 1)
        });
        assert!(
            matches!(outcome, Err(super::WsDriverError::RequestCancellation)),
            "{outcome:?}"
        );
        assert_eq!(now_ns, CANCEL_AFTER_NS + 1);
    }

    /// A peer Close read on the deadline instant delivered no response: it is
    /// the cancellation, not a retryable peer close after the reciprocal flush.
    #[test]
    fn peer_close_on_the_cancellation_deadline_is_the_cancellation() {
        let (outcome, now_ns) = race_outcome(CancellationRace {
            arrival: Arrival::Close,
            ..CancellationRace::frame_at(CANCEL_AFTER_NS)
        });
        assert!(
            matches!(outcome, Err(super::WsDriverError::RequestCancellation)),
            "{outcome:?}"
        );
        assert_eq!(now_ns, CANCEL_AFTER_NS);
    }

    /// Run `race` past its measured-input flush, take the next event, and
    /// report the control queue's free capacity right after it.
    fn race_capacity(race: CancellationRace) -> (Result<DriverEvent, super::WsDriverError>, usize) {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = race.start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    ..
                })
            ));
            let outcome = driver.next().await;
            (outcome, driver.control_tx.capacity())
        })
    }

    /// More buffered Pings than the control queue holds, read while the
    /// cancellation is due and before the writer can drain anything, do not
    /// mask the frame behind them. They fill the queue only up to the slot
    /// reserved for a reciprocal close flush.
    #[test]
    fn buffered_pings_ahead_of_a_tied_frame_do_not_mask_it() {
        let (outcome, capacity) = race_capacity(CancellationRace {
            pings_before_arrival: CONTROL_QUEUE_CAPACITY + 1,
            ..CancellationRace::frame_at(CANCEL_AFTER_NS)
        });
        assert!(
            matches!(outcome, Ok(DriverEvent::Application { .. })),
            "{outcome:?}"
        );
        assert_eq!(capacity, 1, "only the reserved close-flush slot is free");
    }

    /// The same buffered Pings ahead of a stream end: the request is
    /// cancelled, not failed by a full control queue.
    #[test]
    fn buffered_pings_ahead_of_a_tied_stream_end_keep_the_cancellation() {
        let (outcome, capacity) = race_capacity(CancellationRace {
            arrival: Arrival::End,
            pings_before_arrival: CONTROL_QUEUE_CAPACITY + 1,
            ..CancellationRace::frame_at(CANCEL_AFTER_NS)
        });
        assert!(
            matches!(outcome, Err(super::WsDriverError::RequestCancellation)),
            "{outcome:?}"
        );
        assert_eq!(capacity, 1, "only the reserved close-flush slot is free");
    }

    /// A stopped writer turns a due-cancellation Ping into cancellation, never
    /// into a protocol error. Exercise the direct top-of-loop, due-read, and
    /// mid-drain cancellation-armed paths independently.
    #[test]
    fn ping_after_writer_stop_is_cancellation_on_every_due_path() {
        for path in 0..3 {
            let sim = Rc::new(aiperf_core::clock::SimClock::new());
            aiperf_core::clock::drive_sim_body(sim.clone(), async {
                let mut driver = CancellationRace {
                    readable_at_ns: CANCEL_AFTER_NS,
                    cancel_after_ns: Some(if path == 2 { 0 } else { CANCEL_AFTER_NS }),
                    pings_before_arrival: 1,
                    ..CancellationRace::frame_at(FAR_NS)
                }
                .start(&sim);
                assert!(matches!(
                    driver.next().await,
                    Ok(DriverEvent::Flushed {
                        role: PreparedWsMessageRole::MeasuredInput,
                        timestamp_ns: 0,
                    })
                ));
                if path == 2 {
                    driver
                        .notices
                        .borrow_mut()
                        .push_back(super::WriterNotice::Failed(super::WsDriverError::Write(
                            tokio_tungstenite::tungstenite::Error::Io(std::io::Error::other(
                                "scripted real writer failure",
                            )),
                        )));
                }
                driver.writer.abort();
                while !driver.control_tx.is_closed() {
                    tokio::task::yield_now().await;
                }
                sim.advance_to(CANCEL_AFTER_NS);
                assert!(
                    matches!(
                        driver.next().await,
                        Err(super::WsDriverError::RequestCancellation)
                    ),
                    "path {path}: a stopped writer must not change cancellation into a protocol failure"
                );
            });
        }
    }

    /// Outside configured cancellation the same stopped-writer Ping retains
    /// its ordinary WriterStopped classification; the special mapping is not
    /// a global suppression of writer failures.
    #[test]
    fn no_cancellation_ping_after_writer_stop_keeps_writer_stopped() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace {
                cancel_after_ns: None,
                pings_before_arrival: 1,
                ..CancellationRace::frame_at(CANCEL_AFTER_NS)
            }
            .start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            driver.writer.abort();
            while !driver.control_tx.is_closed() {
                tokio::task::yield_now().await;
            }
            sim.advance_to(CANCEL_AFTER_NS);
            assert!(matches!(
                driver.next().await,
                Err(super::WsDriverError::WriterStopped)
            ));
        });
    }

    /// Pings read while the cancellation is due must leave the reciprocal
    /// close flush its reserved slot: once the tied terminal is settled, a
    /// peer Close read while the observer drains is still answered rather
    /// than failing the settled operation with a full control queue.
    /// Tungstenite has already queued each Pong on read, so these Pings need
    /// only the optional flush prompt.
    #[test]
    fn due_pings_keep_the_reserved_close_flush_slot() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace {
                pings_before_arrival: CONTROL_QUEUE_CAPACITY + 1,
                ..CancellationRace::frame_at(CANCEL_AFTER_NS)
            }
            .start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    ..
                })
            ));
            let outcome = driver.next().await;
            assert!(
                matches!(outcome, Ok(DriverEvent::Application { .. })),
                "{outcome:?}"
            );
            driver.settle_terminal();
            // The writer has not run since the Pings were read, so whatever
            // they queued is still queued.
            let result = driver.on_message(Some(Ok(Message::Close(None))));
            assert!(
                result.is_ok(),
                "a reciprocal close flush must fit behind due Pings: {result:?}"
            );
            assert_eq!(driver.control_tx.capacity(), 0);
        });
        assert_eq!(sim.now_ns(), CANCEL_AFTER_NS);
    }

    /// A peer Close after the writer stops maps directly to WriterStopped,
    /// proving the closed-channel classification independently of tail timing.
    #[test]
    fn peer_close_after_writer_stop_is_writer_stopped() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace::frame_at(CANCEL_AFTER_NS).start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    timestamp_ns: 0,
                })
            ));
            driver.writer.abort();
            while !driver.control_tx.is_closed() {
                tokio::task::yield_now().await;
            }
            assert!(matches!(
                driver.on_message(Some(Ok(Message::Close(None)))),
                Err(super::WsDriverError::WriterStopped)
            ));
        });
    }

    /// The separately saturated open queue still maps Full to ControlQueueFull;
    /// this direct mapping check makes no claim that the reserved-close-slot
    /// invariant permits that saturation during ordinary production sends.
    #[test]
    fn peer_close_with_full_control_queue_is_control_queue_full() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace::frame_at(CANCEL_AFTER_NS).start(&sim);
            let (control_tx, _control_rx) =
                tokio::sync::mpsc::channel(super::CONTROL_QUEUE_CAPACITY);
            driver.control_tx = control_tx.clone();
            for _ in 0..super::CONTROL_QUEUE_CAPACITY {
                control_tx
                    .try_send(super::ControlCommand::Send(Message::Ping(
                        bytes::Bytes::new(),
                    )))
                    .expect("queue accepts reserved test controls");
            }
            assert_eq!(control_tx.capacity(), 0);
            assert!(matches!(
                driver.on_message(Some(Ok(Message::Close(None)))),
                Err(super::WsDriverError::ControlQueueFull)
            ));
        });
    }

    /// A settled terminal closed while the control queue is genuinely full
    /// still reunites its socket: the Finish prompt is best effort because
    /// closing the application queue alone stops the writer.
    #[test]
    fn full_control_queue_does_not_fail_a_settled_terminal() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace::frame_at(CANCEL_AFTER_NS).start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    ..
                })
            ));
            let outcome = driver.next().await;
            assert!(
                matches!(outcome, Ok(DriverEvent::Application { .. })),
                "{outcome:?}"
            );
            driver.settle_terminal();
            while driver
                .control_tx
                .try_send(super::ControlCommand::Flush)
                .is_ok()
            {}
            assert_eq!(driver.control_tx.capacity(), 0, "the queue is full");
            let (socket, _) = driver.finish().await;
            assert!(
                socket.is_some(),
                "a full control queue does not cost a settled terminal its socket"
            );
        });
        assert_eq!(sim.now_ns(), CANCEL_AFTER_NS);
    }

    /// A completed writer's returned sink remains reusable even though its
    /// control receiver has already closed.
    #[test]
    fn finish_reunites_when_finished_notice_precedes_closed_control() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace::frame_at(CANCEL_AFTER_NS).start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    ..
                })
            ));
            driver.application_tx.take();
            while !driver.control_tx.is_closed() {
                tokio::task::yield_now().await;
            }
            assert!(
                driver
                    .notices
                    .borrow()
                    .iter()
                    .any(|notice| matches!(notice, super::WriterNotice::Finished(_))),
                "the writer returned its sink"
            );
            let (socket, _) = driver.finish().await;
            assert!(socket.is_some(), "the returned sink must be reunited");
        });
        assert_eq!(sim.now_ns(), 0);
    }

    /// A writer that is gone without leaving a notice fails `finish` on the
    /// spot: it neither waits for a Finished notice that cannot come until a
    /// timer releases it, nor hands back a socket.
    #[test]
    fn finish_fails_fast_when_the_writer_stopped_without_a_notice() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace::frame_at(CANCEL_AFTER_NS).start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    ..
                })
            ));
            driver.writer.abort();
            while !driver.control_tx.is_closed() {
                tokio::task::yield_now().await;
            }
            assert!(driver.notices.borrow().is_empty(), "no notice was left");
            let (socket, _) = driver.finish().await;
            assert!(socket.is_none(), "a stopped writer returns no socket");
        });
        assert_eq!(sim.now_ns(), 0, "finish must not wait for a timer");
    }

    /// A peer Close read on the deadline while the control queue is genuinely
    /// full, because the writer is stalled, is the cancellation, not a
    /// failure to queue its reciprocal flush.
    #[test]
    fn peer_close_behind_a_full_control_queue_is_the_cancellation() {
        let sim = Rc::new(aiperf_core::clock::SimClock::new());
        let outcome = aiperf_core::clock::drive_sim_body(sim.clone(), async {
            let mut driver = CancellationRace {
                arrival: Arrival::Close,
                stalls_later_flushes: true,
                ..CancellationRace::frame_at(CANCEL_AFTER_NS)
            }
            .start(&sim);
            assert!(matches!(
                driver.next().await,
                Ok(DriverEvent::Flushed {
                    role: PreparedWsMessageRole::MeasuredInput,
                    ..
                })
            ));
            // Let the writer take one prompt and stall on its flush, then
            // fill every slot behind it.
            while driver
                .control_tx
                .try_send(super::ControlCommand::Flush)
                .is_ok()
            {}
            tokio::task::yield_now().await;
            while driver
                .control_tx
                .try_send(super::ControlCommand::Flush)
                .is_ok()
            {}
            assert_eq!(driver.control_tx.capacity(), 0, "the queue is full");
            let outcome = driver.next().await;
            assert_eq!(driver.control_tx.capacity(), 0, "the writer stayed stalled");
            outcome
        });
        assert!(
            matches!(outcome, Err(super::WsDriverError::RequestCancellation)),
            "{outcome:?}"
        );
        assert_eq!(sim.now_ns(), CANCEL_AFTER_NS);
    }
}
