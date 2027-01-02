// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Native Clock-injected gRPC transport on Tonic channels.
//!
//! Supports pooled, per-request, and sticky-session channels; normalized
//! metadata; bounded channel readiness; post-submission cancellation; unary,
//! server-streaming, and bidirectional calls; in-band stream errors; and
//! gRPC-to-HTTP status mapping. Deadlines use only [`aiperf_core::clock::Clock`].

use std::cell::{Cell, RefCell};
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use std::future::{Future, pending, poll_fn};
use std::pin::Pin;
use std::rc::Rc;
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use futures::{FutureExt, select_biased};
use http::uri::PathAndQuery;

use tonic::client::Grpc;
use tonic::codec::Streaming;
use tonic::metadata::{Ascii, KeyAndValueRef, MetadataKey, MetadataMap, MetadataValue};
use tonic::transport::{Channel, Endpoint};
use tonic::{Code, Request, Status};
use url::{Host, Url};

use aiperf_core::clock::Clock;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::transport_sdk::dial::{
    DialError, DialTarget, DialedStream, StreamDialer, TcpDialer,
};
use aiperf_core::transport_sdk::retry_connect;

use aiperf_core::grpc_protocols::{
    GrpcApplicationRequest, GrpcMethodCardinality, GrpcResponseFrame, GrpcStatusFacts,
    GrpcTransportEnd, GrpcWireEvent,
};

use crate::grpc_wire::models::{
    GrpcClientConfig, GrpcErrorDetails, GrpcErrorKind, GrpcRequestConfig, GrpcRequestRecord,
};
use crate::grpc_wire::raw_codec::RawBytesCodec;

/// gRPC setup or dispatch failure before it is recorded.
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct GrpcTransportError {
    details: GrpcErrorDetails,
}

impl GrpcTransportError {
    /// Build a typed transport failure. Public so a [`ChannelConnector`]
    /// implemented outside this crate can report a dial failure in the same
    /// vocabulary the default connector uses.
    pub fn new(kind: GrpcErrorKind, message: impl Into<String>, code: u16) -> Self {
        Self {
            details: GrpcErrorDetails {
                kind,
                message: message.into(),
                code,
                grpc_status_code: None,
            },
        }
    }

    fn from_status(status: &Status) -> Self {
        let grpc_status_code = code_to_i32(status.code());
        Self {
            details: GrpcErrorDetails {
                kind: GrpcErrorKind::Rpc,
                message: status.message().to_string(),
                code: grpc_status_to_http(status.code()),
                grpc_status_code: Some(grpc_status_code),
            },
        }
    }

    /// Structured failure details.
    pub fn details(&self) -> &GrpcErrorDetails {
        &self.details
    }
}

impl fmt::Display for GrpcTransportError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.details.message)
    }
}

impl Error for GrpcTransportError {}

#[derive(Clone, Debug)]
/// One resolved gRPC endpoint: its authority, the URI handed to tonic, the
/// host handed to TCP and TLS, and whether the scheme selected TLS.
pub struct GrpcTarget {
    authority: String,
    tonic_uri: String,
    secure: bool,
    /// Bare host for TCP resolution, proxy CONNECT, and rustls' `ServerName`.
    /// Only the authority and tonic URI retain an IPv6 literal's brackets.
    dial_host: String,
    port: u16,
}

impl GrpcTarget {
    /// The URI handed to tonic's endpoint builder.
    pub fn tonic_uri(&self) -> &str {
        &self.tonic_uri
    }
}

/// Channel-establishment seam.
///
/// Replaces only the dial. Reuse selection (`GrpcTransport::acquire_channel`),
/// retry with clock-driven backoff, the channel-ready versus total deadline
/// arbitration, and every recorded trace timestamp stay above this trait, so an
/// injected connector exercises production connection policy rather than a
/// simplified parallel copy of it.
///
/// The trait is deliberately clock-free: `Rc<dyn Clock>` is `!Send`, and
/// tonic's connector position requires `Send` end to end
/// (`Channel::connect`'s bounds). Timing therefore stays with the caller,
/// which is where it already lived.
#[async_trait::async_trait(?Send)]
pub trait ChannelConnector {
    /// Establish one channel to `target` from an endpoint the caller has
    /// already configured (TLS, keepalive, user agent).
    async fn connect(
        &self,
        endpoint: &Endpoint,
        target: &GrpcTarget,
    ) -> Result<Channel, GrpcTransportError>;
}

/// The production connector: the shared byte-stream dial, upgraded to an h2
/// channel by tonic.
///
/// Dialing through `aiperf_core::transport_sdk::dial` rather than
/// `Endpoint::connect` is what gives the gRPC transport Unix-domain sockets,
/// proxy `CONNECT` tunnels, and the product's low-latency socket options —
/// none of which it could reach while tonic owned the dial.
pub struct DefaultChannelConnector {
    uds_path: Option<String>,
    proxy: Option<aiperf_core::transport_sdk::proxy::ProxyConfig>,
    ssl_verify: bool,
}

impl DefaultChannelConnector {
    /// Build the connector for one client configuration.
    pub fn new(config: &GrpcClientConfig) -> Self {
        Self {
            uds_path: config.uds_path.clone(),
            proxy: config.proxy.clone(),
            ssl_verify: config.ssl_verify,
        }
    }
}

/// Hands tonic the stream the shared dialer established.
///
/// `Send` throughout because `Channel::connect` requires it; the clock never
/// enters here, which is what makes that possible.
#[derive(Clone)]
struct DialerConnector {
    dialer: std::sync::Arc<dyn StreamDialer>,
    target: DialTarget,
}

/// Boxed future returned by [`DialerConnector`]'s `Service` implementation.
type DialerConnectorFuture =
    Pin<Box<dyn Future<Output = Result<hyper_util::rt::TokioIo<DialedStream>, DialError>> + Send>>;

/// Adapt any [`StreamDialer`] into the `Service<Uri>` tonic's
/// `connect_with_connector` wants.
///
/// Exported so a deterministic test can build a channel over an in-memory
/// dialer through the same adapter production uses.
pub fn dialer_connector(
    dialer: std::sync::Arc<dyn StreamDialer>,
    target: DialTarget,
) -> impl tower_service::Service<
    http::Uri,
    Response = hyper_util::rt::TokioIo<DialedStream>,
    Error = DialError,
    Future = DialerConnectorFuture,
> + Clone
+ Send
+ 'static {
    DialerConnector { dialer, target }
}

impl tower_service::Service<http::Uri> for DialerConnector {
    type Response = hyper_util::rt::TokioIo<DialedStream>;
    type Error = DialError;
    type Future = Pin<Box<dyn Future<Output = Result<Self::Response, Self::Error>> + Send>>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, _: http::Uri) -> Self::Future {
        let dialer = self.dialer.clone();
        let target = self.target.clone();
        Box::pin(async move { dialer.dial(&target).await.map(hyper_util::rt::TokioIo::new) })
    }
}

#[async_trait::async_trait(?Send)]
impl ChannelConnector for DefaultChannelConnector {
    async fn connect(
        &self,
        endpoint: &Endpoint,
        target: &GrpcTarget,
    ) -> Result<Channel, GrpcTransportError> {
        let connector = DialerConnector {
            dialer: std::sync::Arc::new(TcpDialer),
            target: DialTarget {
                host: target.dial_host.clone(),
                port: target.port,
                addrs: Vec::new(),
                uds_path: self.uds_path.clone(),
                proxy: self.proxy.clone(),
                proxy_addrs: Vec::new(),
                // ALPN must advertise h2: this connection carries gRPC, and
                // tonic does not negotiate the session itself.
                tls: target.secure.then(|| {
                    aiperf_core::transport_sdk::tls::client_config(
                        self.ssl_verify,
                        vec![b"h2".to_vec()],
                    )
                }),
            },
        };
        endpoint
            .clone()
            .connect_with_connector(connector)
            .await
            .map_err(|error| {
                // Tonic retains the connector's typed error in its source chain.
                // A proxy's protocol/status refusal is not a failed transport dial.
                let mut source: Option<&(dyn Error + 'static)> = Some(&error);
                while let Some(cause) = source {
                    if let Some(DialError::Refused(details)) = cause.downcast_ref::<DialError>() {
                        let kind = match details.kind {
                            ErrorKind::Http => GrpcErrorKind::Http,
                            ErrorKind::Protocol => GrpcErrorKind::Protocol,
                            _ => GrpcErrorKind::Other,
                        };
                        return GrpcTransportError::new(
                            kind,
                            details.message.clone(),
                            details.code.unwrap_or(0),
                        );
                    }
                    source = cause.source();
                }
                GrpcTransportError::new(
                    GrpcErrorKind::Connect,
                    format!("connect gRPC target {}: {error}", target.authority),
                    503,
                )
            })
    }
}

/// Worker-local native gRPC transport.
//
// `Channel` is Tonic's cheap cloneable multiplexing handle. The surrounding
// maps are local `Rc<RefCell<_>>`, preserving the thread-per-core ownership
// model without application-level locks.
pub struct GrpcTransport {
    clock: Rc<dyn Clock>,
    config: GrpcClientConfig,
    targets: Vec<GrpcTarget>,
    pooled: RefCell<BTreeMap<String, PooledChannel>>,
    /// Identity source for pooled channels, so a late failure on a channel
    /// that was already replaced cannot evict its fresh successor.
    next_pooled_generation: Cell<u64>,
    sticky: RefCell<BTreeMap<String, Channel>>,
    user_agent: String,
    session_header: Option<String>,
    /// How this transport establishes a channel. Defaults to
    /// [`DefaultChannelConnector`], the shared byte-stream dial; a
    /// deterministic test substitutes an in-memory carrier.
    connector: Rc<dyn ChannelConnector>,
}

/// One pooled per-target channel and the generation it was dialed under.
struct PooledChannel {
    channel: Channel,
    generation: u64,
}

/// The pooled slot a dispatch borrowed its channel from.
///
/// Carried to the terminal so an RPC failure evicts exactly that channel,
/// never a successor dialed in the meantime.
#[derive(Clone, Debug, Eq, PartialEq)]
struct PooledLease {
    authority: String,
    generation: u64,
}

/// Failure while opening a byte-native gRPC dispatch, before an event stream exists.
#[derive(Clone, Debug)]
pub struct GrpcWireSetupError {
    error: GrpcTransportError,
    // A terminal record owns trace maps, chunks, and serialized request data.
    // Keep it indirect so setup failures remain a lightweight `Result` error.
    record: Box<GrpcRequestRecord>,
}

impl GrpcWireSetupError {
    /// Return the typed setup failure.
    pub const fn error(&self) -> &GrpcTransportError {
        &self.error
    }

    /// Return the terminalized compatibility record retained for diagnostics.
    pub fn record(&self) -> &GrpcRequestRecord {
        self.record.as_ref()
    }

    /// Consume the failure and recover its terminalized compatibility record.
    pub fn into_record(self) -> GrpcRequestRecord {
        *self.record
    }
}

impl fmt::Display for GrpcWireSetupError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "gRPC dispatch setup failed: {}", self.error)
    }
}

impl Error for GrpcWireSetupError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.error)
    }
}

#[async_trait::async_trait(?Send)]
trait GrpcMessageStream {
    async fn next_message(&mut self) -> Result<Option<Bytes>, Status>;

    async fn trailers(&mut self) -> Result<Option<MetadataMap>, Status>;
}

#[async_trait::async_trait(?Send)]
impl GrpcMessageStream for Streaming<Bytes> {
    async fn next_message(&mut self) -> Result<Option<Bytes>, Status> {
        self.message().await
    }

    async fn trailers(&mut self) -> Result<Option<MetadataMap>, Status> {
        self.trailers().await
    }
}

enum GrpcWireResponse {
    Unary(Option<Bytes>),
    Streaming(Box<dyn GrpcMessageStream>),
}

enum NextWireItem {
    Frame(Bytes),
    End {
        status: GrpcStatusFacts,
        trailers: BTreeMap<String, String>,
        error: Option<GrpcTransportError>,
    },
}

/// Worker-local incremental byte stream for one opened gRPC dispatch.
///
/// Each response message is exposed as soon as Tonic yields it. Clean EOF and
/// a non-OK native gRPC status each emit exactly one [`GrpcWireEvent::End`]
/// before subsequent calls return `None`. A local deadline or cancellation is
/// returned exactly once as [`GrpcTransportError`] and terminalizes the retained
/// compatibility record before subsequent calls return `None`.
pub struct GrpcWireDispatch<'a> {
    transport: &'a GrpcTransport,
    /// Borrowed, not cloned: the dispatch only reads the reuse policy and the
    /// correlation identity at terminal release, so a deep copy of the
    /// per-request metadata map and its owned strings would be pure waste on
    /// every dispatch.
    request: &'a GrpcRequestConfig,
    pooled_lease: Option<PooledLease>,
    response: GrpcWireResponse,
    deadline: Option<Deadline>,
    /// The single deadline sleeper shared by every frame of this dispatch.
    ///
    /// `Clock::sleep` allocates a boxed future and, on Linux, leases a `timerfd`
    /// and arms it with `timerfd_settime`; dropping the future disarms it with a
    /// second call. The request deadline is an absolute instant, so one sleeper
    /// created on the first frame fires at exactly the same time as one built
    /// from that same deadline on any later frame. Sharing it keeps a streamed
    /// response at one arm/disarm and one boxed allocation per dispatch rather
    /// than one per streamed message. Created lazily, so a dispatch that never
    /// awaits a frame through the deadline path (unary, or an already-expired
    /// deadline) never touches the timer at all. A fully buffered stream still
    /// arms once per dispatch, because the streaming arm enters the deadline
    /// path before its first frame is known to be buffered.
    sleeper: Option<Pin<Box<dyn Future<Output = ()>>>>,
    initial_metadata: BTreeMap<String, String>,
    record: Option<GrpcRequestRecord>,
    terminal: bool,
    released: bool,
}

impl fmt::Debug for GrpcWireDispatch<'_> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GrpcWireDispatch")
            .field("initial_metadata", &self.initial_metadata)
            .field("record", &self.record)
            .field("terminal", &self.terminal)
            .finish_non_exhaustive()
    }
}

impl<'a> GrpcWireDispatch<'a> {
    #[expect(
        clippy::expect_used,
        reason = "invariant: the dispatch owns its record until into_record consumes it"
    )]
    /// Return the incrementally updated compatibility record.
    pub fn record(&self) -> &GrpcRequestRecord {
        self.record
            .as_ref()
            .expect("gRPC wire dispatch always owns its record")
    }

    /// Consume the dispatch and recover its compatibility record.
    ///
    /// This remains available after [`Self::next_event`] reports a
    /// stream-local failure.
    #[expect(
        clippy::expect_used,
        reason = "invariant: the dispatch owns its record until into_record consumes it"
    )]
    pub fn into_record(mut self) -> GrpcRequestRecord {
        self.record
            .take()
            .expect("gRPC wire dispatch always owns its record")
    }

    /// Terminalize a consumer-enforced local failure and recover its record.
    ///
    /// Response consumers use this when a policy bound is crossed after a
    /// frame has arrived but before that frame is retained or decoded.
    pub fn fail_and_into_record(mut self, error: GrpcTransportError) -> GrpcRequestRecord {
        self.finish_error(error);
        self.into_record()
    }

    /// Yield the next neutral response frame or terminal transport event.
    pub async fn next_event(&mut self) -> Result<Option<GrpcWireEvent>, GrpcTransportError> {
        if self.terminal {
            return Ok(None);
        }

        let next = match &mut self.response {
            GrpcWireResponse::Unary(payload) => match payload.take() {
                Some(payload) => Ok(NextWireItem::Frame(payload)),
                None => Ok(success_end_item(BTreeMap::new())),
            },
            GrpcWireResponse::Streaming(stream) => {
                match await_deadline_reusing(
                    &self.transport.clock,
                    self.deadline,
                    &mut self.sleeper,
                    stream.next_message(),
                )
                .await
                {
                    Ok(Ok(Some(payload))) => Ok(NextWireItem::Frame(payload)),
                    Ok(Ok(None)) => match await_deadline_reusing(
                        &self.transport.clock,
                        self.deadline,
                        &mut self.sleeper,
                        stream.trailers(),
                    )
                    .await
                    {
                        Ok(Ok(trailers)) => Ok(success_end_item(
                            trailers.as_ref().map(metadata_to_map).unwrap_or_default(),
                        )),
                        Ok(Err(status)) => Ok(status_end_item(status)),
                        Err(kind) => Err(deadline_error(kind)),
                    },
                    Ok(Err(status)) => Ok(status_end_item(status)),
                    Err(kind) => Err(deadline_error(kind)),
                }
            }
        };

        match next {
            Ok(NextWireItem::Frame(payload)) => {
                let perf_ns = self.transport.clock.now_ns();
                #[expect(
                    clippy::expect_used,
                    reason = "invariant: the dispatch owns its record until into_record consumes it"
                )]
                let record = self
                    .record
                    .as_mut()
                    .expect("gRPC wire dispatch always owns its record");
                record
                    .trace
                    .response_receive_start_ns
                    .get_or_insert(perf_ns);
                record.trace.response_chunks_count =
                    record.trace.response_chunks_count.saturating_add(1);
                record.trace.response_bytes_total = record
                    .trace
                    .response_bytes_total
                    .saturating_add(payload.len() as u64);
                if self.transport.config.trace_chunks {
                    record
                        .trace
                        .response_chunks
                        .push((perf_ns, payload.len() as u64));
                }
                let perf_ns = u64::try_from(perf_ns).unwrap_or_default();
                Ok(Some(GrpcWireEvent::Frame(GrpcResponseFrame::new(
                    perf_ns, payload,
                ))))
            }
            Ok(NextWireItem::End {
                status,
                trailers,
                error,
            }) => {
                let end_ns = self.transport.clock.now_ns();
                #[expect(
                    clippy::expect_used,
                    reason = "invariant: the dispatch owns its record until into_record consumes it"
                )]
                let record = self
                    .record
                    .as_mut()
                    .expect("gRPC wire dispatch always owns its record");
                record.trace.response_receive_end_ns = Some(end_ns);
                record.trace.response_metadata.extend(trailers.clone());
                let failed = if let Some(error) = error {
                    finish_error(record, end_ns, error);
                    true
                } else {
                    finish_ok(record, end_ns);
                    false
                };
                self.terminal = true;
                self.release(failed);
                // The record already owns its copy of the initial metadata, so
                // the terminal event takes the dispatch's map instead of
                // cloning every key and value a second time.
                Ok(Some(GrpcWireEvent::End(GrpcTransportEnd {
                    status,
                    response_metadata: std::mem::take(&mut self.initial_metadata),
                    trailers,
                })))
            }
            Err(error) => {
                self.finish_error(error.clone());
                Err(error)
            }
        }
    }

    fn finish_error(&mut self, error: GrpcTransportError) {
        if self.terminal {
            return;
        }
        let end_ns = self.transport.clock.now_ns();
        // into_record consumes the dispatch, so a dropped dispatch still owns it.
        let Some(record) = self.record.as_mut() else {
            return;
        };
        finish_error(record, end_ns, error);
        self.terminal = true;
        self.release(true);
    }

    fn release(&mut self, failed: bool) {
        if !self.released {
            self.transport
                .release_after_terminal(self.request, self.pooled_lease.as_ref(), failed);
            self.released = true;
        }
    }
}

impl Drop for GrpcWireDispatch<'_> {
    fn drop(&mut self) {
        if !self.released {
            self.transport
                .release_after_terminal(self.request, self.pooled_lease.as_ref(), true);
            self.released = true;
        }
    }
}

impl fmt::Debug for GrpcTransport {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("GrpcTransport")
            .field(
                "targets",
                &self
                    .targets
                    .iter()
                    .map(|target| &target.authority)
                    .collect::<Vec<_>>(),
            )
            .field("config", &self.config)
            .field("pooled_channels", &self.pooled.borrow().len())
            .field("sticky_channels", &self.sticky.borrow().len())
            .finish()
    }
}

impl GrpcTransport {
    /// Validate configured targets and construct a local transport.
    pub fn new(
        clock: Rc<dyn Clock>,
        config: GrpcClientConfig,
        urls: impl IntoIterator<Item = String>,
    ) -> Result<Self, GrpcTransportError> {
        let targets = urls
            .into_iter()
            .map(|url| parse_target(&url))
            .collect::<Result<Vec<_>, _>>()?;
        if targets.is_empty() {
            return Err(GrpcTransportError::new(
                GrpcErrorKind::InvalidRequest,
                "gRPC transport requires at least one URL",
                400,
            ));
        }
        let secure = targets[0].secure;
        if targets.iter().any(|target| target.secure != secure) {
            return Err(GrpcTransportError::new(
                GrpcErrorKind::InvalidRequest,
                "all gRPC URLs must use the same grpc or grpcs scheme",
                400,
            ));
        }
        if config.max_receive_message_size == 0 || config.max_send_message_size == 0 {
            return Err(GrpcTransportError::new(
                GrpcErrorKind::InvalidRequest,
                "gRPC maximum message sizes must be positive",
                400,
            ));
        }
        if config.channel_ready_timeout_ns <= 0 {
            return Err(GrpcTransportError::new(
                GrpcErrorKind::InvalidRequest,
                "gRPC channel-ready timeout must be positive",
                400,
            ));
        }
        // Prime trust during setup, as the HTTP transport does: the native
        // store load is blocking file I/O that must not land inside the first
        // channel's measured dial or stall the worker's executor.
        if secure && config.ssl_verify {
            aiperf_core::transport_sdk::tls::native_root_cert_store();
        }
        Ok(Self {
            clock,
            connector: Rc::new(DefaultChannelConnector::new(&config)),
            config,
            targets,
            pooled: RefCell::new(BTreeMap::new()),
            next_pooled_generation: Cell::new(0),
            sticky: RefCell::new(BTreeMap::new()),
            user_agent: "aiperf-transport-grpc/0".to_string(),
            session_header: None,
        })
    }

    /// Establish channels through an injected connector instead of tonic's
    /// own dial. Every other constructor keeps [`DefaultChannelConnector`].
    pub fn with_channel_connector(mut self, connector: Rc<dyn ChannelConnector>) -> Self {
        self.connector = connector;
        self
    }

    /// Override the user-agent metadata value.
    pub fn with_user_agent(mut self, user_agent: impl Into<String>) -> Self {
        self.user_agent = user_agent.into();
        self
    }

    /// Forward the correlation ID under an additional endpoint-specific name.
    pub fn with_session_header(mut self, name: impl Into<String>) -> Self {
        self.session_header = Some(name.into());
        self
    }

    /// Number of connected pooled target channels.
    pub fn pooled_channel_count(&self) -> usize {
        self.pooled.borrow().len()
    }

    /// Number of active sticky-session channel leases.
    pub fn sticky_channel_count(&self) -> usize {
        self.sticky.borrow().len()
    }

    /// Release one sticky-session channel lease.
    pub fn release_sticky_session(&self, correlation_id: &str) {
        self.sticky.borrow_mut().remove(correlation_id);
    }

    /// Release all local channels.
    pub fn close(&self) {
        self.pooled.borrow_mut().clear();
        self.sticky.borrow_mut().clear();
    }

    /// Open a provider-neutral byte-native gRPC dispatch.
    ///
    /// Setup completes only after Tonic has accepted the RPC and response
    /// metadata is available. Server-streaming and finite bidirectional calls
    /// then expose each response through [`GrpcWireDispatch::next_event`] without
    /// buffering the response sequence or invoking endpoint code.
    pub async fn dispatch_application<'a>(
        &'a self,
        request: &'a GrpcRequestConfig,
        application: &GrpcApplicationRequest,
    ) -> Result<GrpcWireDispatch<'a>, GrpcWireSetupError> {
        self.dispatch_application_with_cancellation(request, application, pending())
            .await
    }

    /// Open a provider-neutral dispatch while observing caller-owned
    /// cancellation throughout channel acquisition and response-header setup.
    ///
    /// Cancellation before the RPC is first polled leaves the request
    /// unsubmitted. Cancellation after that poll terminalizes the setup record
    /// with `request_send_start_ns`, allowing the caller to run any
    /// provider-owned cleanup before publishing its terminal outcome.
    pub async fn dispatch_application_cancellable<'a, C>(
        &'a self,
        request: &'a GrpcRequestConfig,
        application: &GrpcApplicationRequest,
        cancellation: C,
    ) -> Result<GrpcWireDispatch<'a>, GrpcWireSetupError>
    where
        C: Future<Output = ()>,
    {
        self.dispatch_application_with_cancellation(request, application, cancellation)
            .await
    }

    async fn dispatch_application_with_cancellation<'a, C>(
        &'a self,
        request: &'a GrpcRequestConfig,
        application: &GrpcApplicationRequest,
        cancellation: C,
    ) -> Result<GrpcWireDispatch<'a>, GrpcWireSetupError>
    where
        C: Future<Output = ()>,
    {
        enum OpenedResponse {
            Unary {
                payload: Bytes,
                metadata: BTreeMap<String, String>,
            },
            Streaming {
                stream: Streaming<Bytes>,
                metadata: BTreeMap<String, String>,
            },
        }

        let start_ns = self.clock.now_ns();
        let mut record = GrpcRequestRecord::started(start_ns, application);
        let cancellation = cancellation.fuse();
        futures::pin_mut!(cancellation);
        if poll_once(cancellation.as_mut()).await.is_some() {
            return Err(self.setup_error(request, record, external_cancellation_error(false)));
        }
        if let Some(encoded) = application
            .messages()
            .iter()
            .find(|message| message.len() > self.config.max_send_message_size)
        {
            let error = GrpcTransportError::new(
                GrpcErrorKind::InvalidRequest,
                format!(
                    "gRPC request is {} bytes, exceeding configured {}-byte maximum",
                    encoded.len(),
                    self.config.max_send_message_size
                ),
                400,
            );
            return Err(self.setup_error(request, record, error));
        }

        let method = match application.method().path().parse::<PathAndQuery>() {
            Ok(method) => method,
            Err(error) => {
                let error = GrpcTransportError::new(
                    GrpcErrorKind::InvalidRequest,
                    format!(
                        "invalid gRPC method path {:?}: {error}",
                        application.method().path()
                    ),
                    400,
                );
                return Err(self.setup_error(request, record, error));
            }
        };
        let (metadata, request_metadata) = match self.build_metadata(request) {
            Ok(built) => built,
            Err(error) => return Err(self.setup_error(request, record, error)),
        };
        record.trace.request_metadata = request_metadata;

        let total_deadline =
            positive_timeout(request.total_timeout_ns.or(self.config.total_timeout_ns))
                .map(|timeout| start_ns.saturating_add(timeout));
        let channel_result = {
            let acquire = self
                .acquire_channel(request, total_deadline, &mut record)
                .fuse();
            futures::pin_mut!(acquire);
            select_biased! {
                () = cancellation.as_mut() => None,
                result = acquire => Some(result),
            }
        };
        let (channel, pooled_lease) = match channel_result {
            None => {
                return Err(self.setup_error(request, record, external_cancellation_error(false)));
            }
            Some(Ok(channel)) => channel,
            Some(Err(error)) => return Err(self.setup_error(request, record, error)),
        };

        if poll_once(cancellation.as_mut()).await.is_some() {
            return Err(self.setup_error(request, record, external_cancellation_error(false)));
        }

        let send_start_ns = self.clock.now_ns();
        record.trace.request_send_start_ns = Some(send_start_ns);
        record.trace.request_headers_sent_ns = Some(send_start_ns);
        if self.config.trace_chunks {
            record.trace.request_chunks.extend(
                application
                    .messages()
                    .iter()
                    .map(|message| (send_start_ns, message.len() as u64)),
            );
        }

        let max_send = self.config.max_send_message_size;
        let max_receive = self.config.max_receive_message_size;
        // Only the streaming-request cardinalities need the owned message list.
        // Unary and server-streaming submit `messages[0]` alone, so materializing
        // a second `Vec` here would duplicate the copy
        // `GrpcRequestRecord::started` already made for `request_messages`.
        let mut rpc = match application.method().cardinality() {
            GrpcMethodCardinality::Unary => raw_unary(
                channel,
                method,
                metadata,
                application.messages()[0].clone(),
                max_send,
                max_receive,
            )
            .map(|result| {
                result.map(|(payload, metadata)| OpenedResponse::Unary { payload, metadata })
            })
            .boxed_local(),
            GrpcMethodCardinality::ServerStreaming => raw_server_streaming(
                channel,
                method,
                metadata,
                application.messages()[0].clone(),
                max_send,
                max_receive,
            )
            .map(|result| {
                result.map(|(stream, metadata)| OpenedResponse::Streaming { stream, metadata })
            })
            .boxed_local(),
            GrpcMethodCardinality::ClientStreaming => raw_client_streaming(
                channel,
                method,
                metadata,
                application.messages().to_vec(),
                max_send,
                max_receive,
            )
            .map(|result| {
                result.map(|(payload, metadata)| OpenedResponse::Unary { payload, metadata })
            })
            .boxed_local(),
            GrpcMethodCardinality::BidirectionalStreaming => raw_bidi_streaming(
                channel,
                method,
                metadata,
                application.messages().to_vec(),
                max_send,
                max_receive,
            )
            .map(|result| {
                result.map(|(stream, metadata)| OpenedResponse::Streaming { stream, metadata })
            })
            .boxed_local(),
        };

        let immediate = poll_once(rpc.as_mut()).await;
        let send_anchor = self.clock.now_ns();
        record.trace.request_send_end_ns = Some(send_anchor);
        let deadline = request_deadline(request, send_anchor, total_deadline);
        let opened = match immediate {
            Some(result) => result,
            None => {
                let open = await_deadline(self.clock.clone(), deadline, rpc).fuse();
                futures::pin_mut!(open);
                match select_biased! {
                    () = cancellation.as_mut() => {
                        return Err(self.setup_error_for_channel(
                            request,
                            pooled_lease.as_ref(),
                            record,
                            external_cancellation_error(true),
                        ));
                    }
                    result = open => result,
                } {
                    Ok(result) => result,
                    Err(kind) => {
                        return Err(self.setup_error_for_channel(
                            request,
                            pooled_lease.as_ref(),
                            record,
                            deadline_error(kind),
                        ));
                    }
                }
            }
        };
        let opened = match opened {
            Ok(opened) => opened,
            Err(status) => {
                return Err(self.setup_error_for_channel(
                    request,
                    pooled_lease.as_ref(),
                    record,
                    GrpcTransportError::from_status(&status),
                ));
            }
        };

        let (response, initial_metadata) = match opened {
            OpenedResponse::Unary { payload, metadata } => {
                (GrpcWireResponse::Unary(Some(payload)), metadata)
            }
            OpenedResponse::Streaming { stream, metadata } => {
                (GrpcWireResponse::Streaming(Box::new(stream)), metadata)
            }
        };
        record.trace.response_metadata = initial_metadata.clone();
        record.trace.response_headers_received_ns = Some(self.clock.now_ns());

        Ok(GrpcWireDispatch {
            transport: self,
            request,
            pooled_lease,
            response,
            deadline,
            sleeper: None,
            initial_metadata,
            record: Some(record),
            terminal: false,
            released: false,
        })
    }

    fn setup_error(
        &self,
        request: &GrpcRequestConfig,
        record: GrpcRequestRecord,
        error: GrpcTransportError,
    ) -> GrpcWireSetupError {
        self.setup_error_for_channel(request, None, record, error)
    }

    fn setup_error_for_channel(
        &self,
        request: &GrpcRequestConfig,
        pooled_lease: Option<&PooledLease>,
        mut record: GrpcRequestRecord,
        error: GrpcTransportError,
    ) -> GrpcWireSetupError {
        finish_error(&mut record, self.clock.now_ns(), error.clone());
        self.release_after_terminal(request, pooled_lease, true);
        GrpcWireSetupError {
            error,
            record: Box::new(record),
        }
    }

    /// Exercise native channel acquisition without opening an application RPC.
    #[cfg(feature = "test-util")]
    #[doc(hidden)]
    pub async fn probe_channel_acquisition(
        &self,
        request: &GrpcRequestConfig,
        record: &mut GrpcRequestRecord,
    ) -> Result<(), GrpcTransportError> {
        self.acquire_channel(request, None, record)
            .await
            .map(|_| ())
    }

    async fn acquire_channel(
        &self,
        request: &GrpcRequestConfig,
        total_deadline: Option<i64>,
        record: &mut GrpcRequestRecord,
    ) -> Result<(Channel, Option<PooledLease>), GrpcTransportError> {
        // Borrowed from the transport's own target table, which outlives this
        // call. Cloning it here would allocate a fresh copy of the authority,
        // tonic URI, and host on every dispatch, including pooled hits that
        // never dial.
        let target = self.selected_target(request.url_index)?;
        match request.reuse {
            ConnectionReuseStrategy::Pooled => {
                if let Some(pooled) = self.pooled.borrow().get(&target.authority) {
                    record.trace.channel_reused_ns = Some(self.clock.now_ns());
                    return Ok((
                        pooled.channel.clone(),
                        Some(PooledLease {
                            authority: target.authority.clone(),
                            generation: pooled.generation,
                        }),
                    ));
                }
                let channel = self.connect_target(target, total_deadline, record).await?;
                let generation = self.next_pooled_generation.get();
                self.next_pooled_generation.set(generation.wrapping_add(1));
                self.pooled.borrow_mut().insert(
                    target.authority.clone(),
                    PooledChannel {
                        channel: channel.clone(),
                        generation,
                    },
                );
                Ok((
                    channel,
                    Some(PooledLease {
                        authority: target.authority.clone(),
                        generation,
                    }),
                ))
            }
            ConnectionReuseStrategy::Never => self
                .connect_target(target, total_deadline, record)
                .await
                .map(|channel| (channel, None)),
            ConnectionReuseStrategy::StickyUserSessions => {
                let correlation_id = request.correlation_id.as_deref().ok_or_else(|| {
                    GrpcTransportError::new(
                        GrpcErrorKind::InvalidRequest,
                        "sticky-user-sessions gRPC reuse requires a correlation ID",
                        400,
                    )
                })?;
                if let Some(channel) = self.sticky.borrow().get(correlation_id).cloned() {
                    record.trace.channel_reused_ns = Some(self.clock.now_ns());
                    return Ok((channel, None));
                }
                let channel = self.connect_target(target, total_deadline, record).await?;
                self.sticky
                    .borrow_mut()
                    .insert(correlation_id.to_string(), channel.clone());
                Ok((channel, None))
            }
        }
    }

    async fn connect_target(
        &self,
        target: &GrpcTarget,
        total_deadline: Option<i64>,
        record: &mut GrpcRequestRecord,
    ) -> Result<Channel, GrpcTransportError> {
        let mut endpoint = Endpoint::from_shared(target.tonic_uri.clone()).map_err(|error| {
            GrpcTransportError::new(
                GrpcErrorKind::InvalidRequest,
                format!("invalid gRPC target URI: {error}"),
                400,
            )
        })?;
        // TCP keepalive and TLS are applied by the connector below, which owns
        // the dial now: tonic's own `tcp_keepalive` is inert with a custom
        // connector, and setting `tls_config` here would layer a second TLS
        // session over the one the dialer already established. The h2-level
        // keepalives still belong to the endpoint.
        endpoint = endpoint
            .http2_keep_alive_interval(Duration::from_secs(30))
            .keep_alive_timeout(Duration::from_secs(10))
            .keep_alive_while_idle(true);
        record
            .trace
            .connect_start_ns
            .get_or_insert(self.clock.now_ns());
        // One initial trial plus up to `max_connect_retries` further tries.
        // Only a genuine pre-RPC channel-dial failure
        // ([`GrpcErrorKind::Connect`]) is retried: no request has been dispatched
        // yet, so re-establishing the channel cannot re-issue an observed RPC. A
        // channel-ready/whole-request timeout ([`deadline_error`]) is handed back
        // unchanged and never consumes a retry, mirroring the HTTP transport's
        // treatment of connect timeouts. This matches
        // `client::connection::establish_with_resolver`.
        let channel = retry_connect(
            &self.clock,
            self.config.max_connect_retries,
            self.config.connect_retry_backoff_ns,
            |error: &GrpcTransportError| error.details.kind == GrpcErrorKind::Connect,
            total_deadline.map(|deadline_ns| {
                (
                    deadline_ns,
                    Box::new(|| deadline_error(DeadlineKind::Total))
                        as Box<dyn Fn() -> GrpcTransportError>,
                )
            }),
            async || self.connect_once(&endpoint, target, total_deadline).await,
        )
        .await?;
        record.trace.connect_end_ns = Some(self.clock.now_ns());
        Ok(channel)
    }

    /// Establish one channel with the channel-ready deadline applied, but
    /// without retry. `connect_target` layers retry-with-backoff on top of this.
    ///
    /// The channel-ready deadline is anchored fresh at each trial (so every
    /// try gets the full `channel_ready_timeout_ns`) but is still capped by the
    /// whole-request `total_deadline`. A deadline expiry returns the mapped
    /// timeout error; a connect failure returns [`GrpcErrorKind::Connect`], the
    /// only category `connect_target` retries.
    async fn connect_once(
        &self,
        endpoint: &Endpoint,
        target: &GrpcTarget,
        total_deadline: Option<i64>,
    ) -> Result<Channel, GrpcTransportError> {
        let start_ns = self.clock.now_ns();
        let ready_deadline = start_ns.saturating_add(self.config.channel_ready_timeout_ns);
        let (at_ns, kind) = match total_deadline {
            Some(total) if total < ready_deadline => (total, DeadlineKind::Total),
            _ => (ready_deadline, DeadlineKind::ChannelReady),
        };
        await_deadline(
            self.clock.clone(),
            Some(Deadline { at_ns, kind }),
            self.connector.connect(endpoint, target),
        )
        .await
        .map_err(deadline_error)?
    }

    fn selected_target(&self, url_index: Option<u32>) -> Result<&GrpcTarget, GrpcTransportError> {
        let index = url_index.unwrap_or(0) as usize;
        self.targets.get(index).ok_or_else(|| {
            GrpcTransportError::new(
                GrpcErrorKind::InvalidRequest,
                format!(
                    "gRPC URL index {index} is out of range for {} configured targets",
                    self.targets.len()
                ),
                400,
            )
        })
    }

    /// Build the outgoing request metadata and its trace projection.
    ///
    /// The projection is the very map the [`MetadataMap`] was built from.
    /// `MetadataKey`/`MetadataValue` validate an entry rather than normalize it,
    /// so reading the map back through [`metadata_to_map`] would re-allocate a
    /// `String` per key and value to reproduce these entries. It would not
    /// reproduce them exactly: `MetadataValue::to_str` admits only visible
    /// ASCII, so `metadata_to_map` records an empty string for a value the
    /// transport accepted with non-visible-ASCII bytes (for example `café`),
    /// where the projection keeps the configured value verbatim.
    fn build_metadata(
        &self,
        request: &GrpcRequestConfig,
    ) -> Result<(MetadataMap, BTreeMap<String, String>), GrpcTransportError> {
        let mut values = request
            .metadata
            .iter()
            .map(|(name, value)| (name.to_ascii_lowercase(), value.clone()))
            .collect::<BTreeMap<_, _>>();
        values.insert("user-agent".to_string(), self.user_agent.clone());
        if let Some(request_id) = &request.request_id {
            values.insert("x-request-id".to_string(), request_id.clone());
        }
        if let Some(correlation_id) = &request.correlation_id {
            values.insert("x-correlation-id".to_string(), correlation_id.clone());
            if let Some(session_header) = &self.session_header {
                values.insert(session_header.to_ascii_lowercase(), correlation_id.clone());
            }
        }
        let mut metadata = MetadataMap::with_capacity(values.len());
        for (name, value) in &values {
            if name.ends_with("-bin") {
                return Err(GrpcTransportError::new(
                    GrpcErrorKind::InvalidRequest,
                    format!("binary gRPC metadata {name:?} requires byte-valued configuration"),
                    400,
                ));
            }
            let key = MetadataKey::<Ascii>::from_bytes(name.as_bytes()).map_err(|error| {
                GrpcTransportError::new(
                    GrpcErrorKind::InvalidRequest,
                    format!("invalid gRPC metadata key {name:?}: {error}"),
                    400,
                )
            })?;
            let value = MetadataValue::<Ascii>::try_from(value.as_str()).map_err(|error| {
                GrpcTransportError::new(
                    GrpcErrorKind::InvalidRequest,
                    format!("invalid gRPC metadata value for {name:?}: {error}"),
                    400,
                )
            })?;
            metadata.insert(key, value);
        }
        Ok((metadata, values))
    }

    fn release_after_terminal(
        &self,
        request: &GrpcRequestConfig,
        pooled_lease: Option<&PooledLease>,
        failed: bool,
    ) {
        // Like the HTTP/2 pool's lease release, a stale dispatch may only
        // retire its own generation. Tonic does not expose is_closed(), so an
        // RPC failure conservatively retires the channel; never replay the RPC.
        // The next request establishes a channel through connect_target and
        // therefore gets the configured connect retry budget again.
        if failed && let Some(lease) = pooled_lease {
            let mut pooled = self.pooled.borrow_mut();
            if pooled
                .get(&lease.authority)
                .is_some_and(|channel| channel.generation == lease.generation)
            {
                pooled.remove(&lease.authority);
            }
        }
        if request.reuse == ConnectionReuseStrategy::StickyUserSessions
            && (request.is_final_turn || failed)
            && let Some(correlation_id) = request.correlation_id.as_deref()
        {
            self.release_sticky_session(correlation_id);
        }
    }
}

async fn raw_unary(
    channel: Channel,
    method: PathAndQuery,
    metadata: MetadataMap,
    body: Bytes,
    max_send_message_size: usize,
    max_receive_message_size: usize,
) -> Result<(Bytes, BTreeMap<String, String>), Status> {
    let mut grpc = Grpc::new(channel)
        .max_encoding_message_size(max_send_message_size)
        .max_decoding_message_size(max_receive_message_size);
    grpc.ready()
        .await
        .map_err(|error| Status::unavailable(format!("gRPC channel is not ready: {error}")))?;
    let mut request = Request::new(body);
    *request.metadata_mut() = metadata;
    let response = grpc.unary(request, method, RawBytesCodec).await?;
    // The dispatch only ever needs the owned projection, so convert the
    // response metadata once instead of cloning the `MetadataMap` and then
    // re-allocating every key and value out of the clone.
    let metadata = metadata_to_map(response.metadata());
    Ok((response.into_inner(), metadata))
}

async fn raw_server_streaming(
    channel: Channel,
    method: PathAndQuery,
    metadata: MetadataMap,
    body: Bytes,
    max_send_message_size: usize,
    max_receive_message_size: usize,
) -> Result<(Streaming<Bytes>, BTreeMap<String, String>), Status> {
    let mut grpc = Grpc::new(channel)
        .max_encoding_message_size(max_send_message_size)
        .max_decoding_message_size(max_receive_message_size);
    grpc.ready()
        .await
        .map_err(|error| Status::unavailable(format!("gRPC channel is not ready: {error}")))?;
    let mut request = Request::new(body);
    *request.metadata_mut() = metadata;
    let response = grpc
        .server_streaming(request, method, RawBytesCodec)
        .await?;
    let metadata = metadata_to_map(response.metadata());
    Ok((response.into_inner(), metadata))
}

async fn raw_client_streaming(
    channel: Channel,
    method: PathAndQuery,
    metadata: MetadataMap,
    messages: Vec<Bytes>,
    max_send_message_size: usize,
    max_receive_message_size: usize,
) -> Result<(Bytes, BTreeMap<String, String>), Status> {
    let mut grpc = Grpc::new(channel)
        .max_encoding_message_size(max_send_message_size)
        .max_decoding_message_size(max_receive_message_size);
    grpc.ready()
        .await
        .map_err(|error| Status::unavailable(format!("gRPC channel is not ready: {error}")))?;
    let mut request = Request::new(tokio_stream::iter(messages));
    *request.metadata_mut() = metadata;
    let response = grpc
        .client_streaming(request, method, RawBytesCodec)
        .await?;
    let metadata = metadata_to_map(response.metadata());
    Ok((response.into_inner(), metadata))
}

async fn raw_bidi_streaming(
    channel: Channel,
    method: PathAndQuery,
    metadata: MetadataMap,
    messages: Vec<Bytes>,
    max_send_message_size: usize,
    max_receive_message_size: usize,
) -> Result<(Streaming<Bytes>, BTreeMap<String, String>), Status> {
    let mut grpc = Grpc::new(channel)
        .max_encoding_message_size(max_send_message_size)
        .max_decoding_message_size(max_receive_message_size);
    grpc.ready()
        .await
        .map_err(|error| Status::unavailable(format!("gRPC channel is not ready: {error}")))?;
    let mut request = Request::new(tokio_stream::iter(messages));
    *request.metadata_mut() = metadata;
    let response = grpc.streaming(request, method, RawBytesCodec).await?;
    let metadata = metadata_to_map(response.metadata());
    Ok((response.into_inner(), metadata))
}

async fn poll_once<F>(mut future: Pin<&mut F>) -> Option<F::Output>
where
    F: Future + ?Sized,
{
    poll_fn(|context| {
        Poll::Ready(match future.as_mut().poll(context) {
            Poll::Ready(output) => Some(output),
            Poll::Pending => None,
        })
    })
    .await
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum DeadlineKind {
    ChannelReady,
    Cancellation,
    Total,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Deadline {
    at_ns: i64,
    kind: DeadlineKind,
}

fn request_deadline(
    request: &GrpcRequestConfig,
    send_anchor: i64,
    total_deadline: Option<i64>,
) -> Option<Deadline> {
    let cancellation = request.cancel_after_ns.map(|delay| Deadline {
        at_ns: send_anchor.saturating_add(delay),
        kind: DeadlineKind::Cancellation,
    });
    match (cancellation, total_deadline) {
        (Some(cancellation), Some(total)) if cancellation.at_ns <= total => Some(cancellation),
        (Some(_), Some(total)) => Some(Deadline {
            at_ns: total,
            kind: DeadlineKind::Total,
        }),
        (Some(cancellation), None) => Some(cancellation),
        (None, Some(total)) => Some(Deadline {
            at_ns: total,
            kind: DeadlineKind::Total,
        }),
        (None, None) => None,
    }
}

async fn await_deadline<F>(
    clock: Rc<dyn Clock>,
    deadline: Option<Deadline>,
    future: F,
) -> Result<F::Output, DeadlineKind>
where
    F: Future,
{
    let Some(deadline) = deadline else {
        return Ok(future.await);
    };
    let now_ns = clock.now_ns();
    let remaining = deadline.at_ns.saturating_sub(now_ns);
    if remaining <= 0 {
        return await_expired_deadline(deadline, now_ns, future).await;
    }
    let sleeper = clock.clone().sleep(remaining).fuse();
    let future = future.fuse();
    futures::pin_mut!(sleeper, future);
    // The response is polled first: when the deadline and the client-visible
    // terminal mature on the same poll, the terminal wins. This is the shared
    // exact-tie rule, matching HTTP's `race_cancel`.
    select_biased! {
        output = future => Ok(output),
        _ = sleeper => Err(deadline.kind),
    }
}

/// Resolve an already-matured deadline without arming a timer.
///
/// HTTP's `remaining_timeout` rejects a non-positive whole-request budget before
/// polling I/O. gRPC applies that rule to `Total` and `ChannelReady` too. The
/// sole exception is the shared configured-cancellation exact tie: a terminal
/// that is readable at the deadline instant itself may still be classified. A
/// future first polled after that instant, or one that is still pending at the
/// instant, cannot turn the expired deadline into success.
async fn await_expired_deadline<F>(
    deadline: Deadline,
    now_ns: i64,
    future: F,
) -> Result<F::Output, DeadlineKind>
where
    F: Future,
{
    if deadline.kind != DeadlineKind::Cancellation || now_ns > deadline.at_ns {
        return Err(deadline.kind);
    }
    futures::pin_mut!(future);
    match poll_once(future.as_mut()).await {
        Some(output) => Ok(output),
        None => Err(deadline.kind),
    }
}

/// Await `future` under `deadline`, reusing a dispatch-owned sleeper.
///
/// Semantics are identical to [`await_deadline`]: while time remains, `future`
/// is polled before the deadline so a terminal ready at the same instant wins.
/// At an already-matured configured-cancellation deadline, one immediate poll
/// admits only a terminal readable at that exact instant. A strictly late
/// cancellation, or any matured `Total`/`ChannelReady` budget, fails without
/// accepting a buffered terminal. Only the cost differs: `sleeper` is created
/// on first use and reused for every later frame, so a streamed response arms
/// one timer and allocates one boxed future per dispatch rather than one per
/// response message. Because the deadline is an absolute instant, the reused
/// sleeper fires at exactly the same time as one built from that same deadline.
async fn await_deadline_reusing<F>(
    clock: &Rc<dyn Clock>,
    deadline: Option<Deadline>,
    sleeper: &mut Option<Pin<Box<dyn Future<Output = ()>>>>,
    future: F,
) -> Result<F::Output, DeadlineKind>
where
    F: Future,
{
    let Some(deadline) = deadline else {
        return Ok(future.await);
    };
    let now_ns = clock.now_ns();
    let remaining = deadline.at_ns.saturating_sub(now_ns);
    if remaining <= 0 {
        return await_expired_deadline(deadline, now_ns, future).await;
    }
    // `Clock::sleep` returns a pinned boxed future; reborrowing it keeps the
    // same allocation and the same armed `timerfd` across frames. `Fuse` wraps
    // the reborrow because `Pin<&mut dyn Future>` is not itself a
    // `FusedFuture`, which `select_biased!` requires.
    let sleeper = sleeper.get_or_insert_with(|| clock.clone().sleep(remaining));
    let sleeper = sleeper.as_mut().fuse();
    let future = future.fuse();
    futures::pin_mut!(sleeper, future);
    select_biased! {
        output = future => Ok(output),
        _ = sleeper => Err(deadline.kind),
    }
}

fn success_end_item(trailers: BTreeMap<String, String>) -> NextWireItem {
    NextWireItem::End {
        status: GrpcStatusFacts {
            code: Code::Ok as i32,
            message: String::new(),
            details: Bytes::new(),
            http_status: 200,
        },
        trailers,
        error: None,
    }
}

fn status_end_item(status: Status) -> NextWireItem {
    let facts = GrpcStatusFacts {
        code: code_to_i32(status.code()),
        message: status.message().to_string(),
        details: Bytes::copy_from_slice(status.details()),
        http_status: grpc_status_to_http(status.code()),
    };
    let trailers = metadata_to_map(status.metadata());
    NextWireItem::End {
        status: facts,
        trailers,
        error: Some(GrpcTransportError::from_status(&status)),
    }
}

fn deadline_error(kind: DeadlineKind) -> GrpcTransportError {
    match kind {
        DeadlineKind::ChannelReady => GrpcTransportError::new(
            GrpcErrorKind::RequestSendTimeout,
            "timed out waiting for gRPC channel to be ready",
            0,
        ),
        DeadlineKind::Cancellation => GrpcTransportError::new(
            GrpcErrorKind::RequestCancellation,
            "gRPC request cancelled after it was sent",
            499,
        ),
        DeadlineKind::Total => GrpcTransportError::new(
            GrpcErrorKind::RequestTimeout,
            "gRPC request exceeded its whole-request timeout",
            504,
        ),
    }
}

fn external_cancellation_error(was_submitted: bool) -> GrpcTransportError {
    let phase = if was_submitted {
        "after it was sent"
    } else {
        "before it was sent"
    };
    GrpcTransportError::new(
        GrpcErrorKind::RequestCancellation,
        format!("gRPC request cancelled by execution placement {phase}"),
        499,
    )
}

fn finish_ok(record: &mut GrpcRequestRecord, end_ns: i64) {
    record.end_ns = Some(end_ns);
    record.status = Some(200);
    record.trace.response_status_code = Some(200);
    record.trace.response_reason = Some("OK".to_string());
    record.trace.grpc_status_code = Some(0);
    record.trace.grpc_status_message = None;
}

/// Terminalize a recovered record for a failure detected by a response consumer.
pub fn finish_error(record: &mut GrpcRequestRecord, end_ns: i64, error: GrpcTransportError) {
    if error.details.kind == GrpcErrorKind::RequestCancellation {
        record.cancellation_ns = Some(end_ns);
    }
    if record.trace.response_receive_start_ns.is_some() {
        record.trace.response_receive_end_ns.get_or_insert(end_ns);
    }
    record.end_ns = Some(end_ns);
    record.status = (error.details.code != 0).then_some(error.details.code);
    record.trace.response_status_code = record.status;
    record.trace.error_timestamp_ns = Some(end_ns);
    record.trace.grpc_status_code = error.details.grpc_status_code;
    record.trace.grpc_status_message = Some(error.details.message.clone());
    record.trace.response_reason = Some(match error.details.kind {
        GrpcErrorKind::RequestCancellation => "CANCELLED".to_string(),
        GrpcErrorKind::RequestTimeout => "DEADLINE_EXCEEDED".to_string(),
        GrpcErrorKind::RequestSendTimeout => "CHANNEL_NOT_READY".to_string(),
        GrpcErrorKind::Rpc => error
            .details
            .grpc_status_code
            .map(grpc_code_name)
            .unwrap_or("UNKNOWN")
            .to_string(),
        GrpcErrorKind::Stream => "STREAM_ERROR".to_string(),
        _ => "ERROR".to_string(),
    });
    record.error = Some(error.details);
}

fn metadata_to_map(metadata: &MetadataMap) -> BTreeMap<String, String> {
    metadata
        .iter()
        .map(|entry| match entry {
            KeyAndValueRef::Ascii(key, value) => (
                key.as_str().to_string(),
                value.to_str().unwrap_or_default().to_string(),
            ),
            KeyAndValueRef::Binary(key, value) => (
                key.as_str().to_string(),
                String::from_utf8_lossy(value.as_encoded_bytes()).into_owned(),
            ),
        })
        .collect()
}

fn parse_target(raw: &str) -> Result<GrpcTarget, GrpcTransportError> {
    let parsed = Url::parse(raw).map_err(|error| {
        GrpcTransportError::new(
            GrpcErrorKind::InvalidRequest,
            format!("invalid gRPC URL: {error}"),
            400,
        )
    })?;
    let secure = match parsed.scheme() {
        "grpc" => false,
        "grpcs" => true,
        _ => {
            // A schemeless `user:password@host` parses with `user` as the
            // scheme, so the rejected scheme is never echoed.
            return Err(GrpcTransportError::new(
                GrpcErrorKind::InvalidRequest,
                "gRPC URL scheme must be grpc or grpcs",
                400,
            ));
        }
    };
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return Err(GrpcTransportError::new(
            GrpcErrorKind::InvalidRequest,
            "gRPC URLs must not contain user information",
            400,
        ));
    }
    let host = parsed.host().ok_or_else(|| {
        GrpcTransportError::new(
            GrpcErrorKind::InvalidRequest,
            "gRPC URL is missing a host",
            400,
        )
    })?;
    let (authority_host, dial_host) = match host {
        Host::Domain(domain) => (domain.to_string(), domain.to_string()),
        Host::Ipv4(address) => (address.to_string(), address.to_string()),
        Host::Ipv6(address) => (format!("[{address}]"), address.to_string()),
    };
    let port = parsed.port().unwrap_or(if secure { 443 } else { 80 });
    let authority = format!("{authority_host}:{port}");
    Ok(GrpcTarget {
        // Always `http` in the URI handed to tonic: the connector establishes
        // TLS itself, so tonic must not try to layer a second session (and
        // rejects an `https` URI when it holds no TLS config of its own). The
        // scheme here selects only tonic's view of the carrier; `secure` below
        // is what actually drives the dialer's TLS.
        tonic_uri: format!("http://{authority}"),
        authority,
        secure,
        dial_host,
        port,
    })
}

fn positive_timeout(timeout: Option<i64>) -> Option<i64> {
    timeout.filter(|timeout| *timeout > 0)
}

/// Convert a native gRPC status to the HTTP-equivalent status used by shared metrics.
pub const fn grpc_status_to_http(code: Code) -> u16 {
    match code {
        Code::Ok => 200,
        Code::Cancelled => 499,
        Code::Unknown => 500,
        Code::InvalidArgument => 400,
        Code::DeadlineExceeded => 504,
        Code::NotFound => 404,
        Code::AlreadyExists => 409,
        Code::PermissionDenied => 403,
        Code::ResourceExhausted => 429,
        Code::FailedPrecondition => 400,
        Code::Aborted => 409,
        Code::OutOfRange => 400,
        Code::Unimplemented => 501,
        Code::Internal => 500,
        Code::Unavailable => 503,
        Code::DataLoss => 500,
        Code::Unauthenticated => 401,
    }
}

const fn code_to_i32(code: Code) -> i32 {
    match code {
        Code::Ok => 0,
        Code::Cancelled => 1,
        Code::Unknown => 2,
        Code::InvalidArgument => 3,
        Code::DeadlineExceeded => 4,
        Code::NotFound => 5,
        Code::AlreadyExists => 6,
        Code::PermissionDenied => 7,
        Code::ResourceExhausted => 8,
        Code::FailedPrecondition => 9,
        Code::Aborted => 10,
        Code::OutOfRange => 11,
        Code::Unimplemented => 12,
        Code::Internal => 13,
        Code::Unavailable => 14,
        Code::DataLoss => 15,
        Code::Unauthenticated => 16,
    }
}

const fn grpc_code_name(code: i32) -> &'static str {
    match code {
        0 => "OK",
        1 => "CANCELLED",
        2 => "UNKNOWN",
        3 => "INVALID_ARGUMENT",
        4 => "DEADLINE_EXCEEDED",
        5 => "NOT_FOUND",
        6 => "ALREADY_EXISTS",
        7 => "PERMISSION_DENIED",
        8 => "RESOURCE_EXHAUSTED",
        9 => "FAILED_PRECONDITION",
        10 => "ABORTED",
        11 => "OUT_OF_RANGE",
        12 => "UNIMPLEMENTED",
        13 => "INTERNAL",
        14 => "UNAVAILABLE",
        15 => "DATA_LOSS",
        16 => "UNAUTHENTICATED",
        _ => "UNKNOWN",
    }
}

#[cfg(test)]
#[path = "transport_wire_events_tests.rs"]
mod transport_wire_events_tests;

#[cfg(test)]
mod tests {
    use super::{GrpcClientConfig, GrpcErrorKind, GrpcTransport, GrpcTransportError};

    use crate::grpc_wire::models::GrpcRequestConfig;
    use aiperf_core::clock::Clock;
    use aiperf_core::clock::SimClock;
    use aiperf_core::clock::drive_sim_body as drive_sim;
    use aiperf_core::transport_sdk::retry_connect;
    use std::cell::Cell;
    use std::rc::Rc;

    /// Build a transport-error of the requested category for the retry seam.
    fn err(kind: GrpcErrorKind) -> GrpcTransportError {
        GrpcTransportError::new(kind, format!("synthetic {kind:?}"), 503)
    }

    #[test]
    fn target_parsing_preserves_authority_and_tls_host_forms() {
        for (raw, dial_host, authority, port, secure) in [
            (
                "grpc://127.0.0.1:50051",
                "127.0.0.1",
                "127.0.0.1:50051",
                50051,
                false,
            ),
            ("grpc://[::1]:50051", "::1", "[::1]:50051", 50051, false),
            (
                "grpcs://[2001:db8::1]",
                "2001:db8::1",
                "[2001:db8::1]:443",
                443,
                true,
            ),
            (
                "grpcs://inference.example.com:8443",
                "inference.example.com",
                "inference.example.com:8443",
                8443,
                true,
            ),
        ] {
            let target = super::parse_target(raw).expect("valid test target");
            assert_eq!(target.dial_host, dial_host, "{raw}");
            assert_eq!(target.authority, authority, "{raw}");
            assert_eq!(target.port, port, "{raw}");
            assert_eq!(target.secure, secure, "{raw}");
            assert_eq!(target.tonic_uri(), format!("http://{authority}"), "{raw}");
        }
        // The SDK's `dial_host_is_the_form_getaddrinfo_and_tls_accept` test
        // owns rustls acceptance of the bare literal and rejection of the
        // bracketed spelling. These cases pin the exact strings gRPC supplies.
    }

    #[test]
    fn target_parsing_errors_never_include_url_credentials() {
        for raw in [
            "grpc://secret-user:secret-password@example.test:bad-port",
            "http://secret-user:secret-password@example.test",
            "grpc://secret-user:secret-password@/v1",
            "secret-user:secret-password@example.test:50051",
        ] {
            let error = super::parse_target(raw).expect_err("invalid test target");
            for rendered in [error.to_string(), format!("{error:?}")] {
                assert!(!rendered.contains("secret-user"), "{rendered}");
                assert!(!rendered.contains("secret-password"), "{rendered}");
            }
        }

        // Credentials cannot accompany an empty host (the URL parser refuses
        // that first), so the missing-host branch is pinned with a secret in
        // the query instead.
        let error =
            super::parse_target("grpc:///v1?token=secret-password").expect_err("host is required");
        assert!(error.to_string().contains("missing a host"), "{error}");
        for rendered in [error.to_string(), format!("{error:?}")] {
            assert!(!rendered.contains("secret-password"), "{rendered}");
        }
    }

    #[test]
    fn transport_errors_omit_adversarial_schemeless_credentials() {
        for raw in [
            "\u{0}fake-user-canary:fake-password-canary@example.test:50051",
            " fake-user-canary:fake-password-canary@example.test:50051",
            "fake-user-canary:fake-password-canary@fake-tail-canary@example.test:50051",
        ] {
            let errors = [
                super::parse_target(raw).expect_err("schemeless target must be invalid"),
                GrpcTransport::new(
                    Rc::new(SimClock::new()),
                    GrpcClientConfig::default(),
                    [raw.to_string()],
                )
                .expect_err("schemeless transport target must be invalid"),
            ];
            for error in errors {
                for rendered in [error.to_string(), format!("{error:?}")] {
                    for canary in [
                        "fake-user-canary",
                        "fake-password-canary",
                        "fake-tail-canary",
                    ] {
                        assert!(!rendered.contains(canary), "{rendered}");
                    }
                }
            }
        }
    }

    #[derive(Default)]
    struct AlwaysFailConnector {
        calls: Cell<u32>,
    }

    #[async_trait::async_trait(?Send)]
    impl super::ChannelConnector for AlwaysFailConnector {
        async fn connect(
            &self,
            _endpoint: &super::Endpoint,
            _target: &super::GrpcTarget,
        ) -> Result<super::Channel, GrpcTransportError> {
            self.calls.set(self.calls.get() + 1);
            Err(err(GrpcErrorKind::Connect))
        }
    }

    fn dispatch_with_connect_backoff(
        total_timeout_ns: i64,
        connect_retry_backoff_ns: i64,
    ) -> (GrpcErrorKind, u32, i64) {
        let clock = Rc::new(SimClock::new());
        let connector = Rc::new(AlwaysFailConnector::default());
        let observed_calls = connector.clone();
        let config = GrpcClientConfig {
            total_timeout_ns: Some(total_timeout_ns),
            max_connect_retries: 1,
            connect_retry_backoff_ns,
            ..GrpcClientConfig::default()
        };
        let transport = GrpcTransport::new(
            clock.clone(),
            config,
            ["grpc://127.0.0.1:50051".to_string()],
        )
        .expect("test transport")
        .with_channel_connector(connector);
        let request = GrpcRequestConfig::new("model");
        let method = aiperf_core::grpc_protocols::GrpcMethodDescriptor::new(
            "/test.Connect/Unary",
            aiperf_core::grpc_protocols::GrpcMethodCardinality::Unary,
        );
        let application = aiperf_core::grpc_protocols::GrpcApplicationRequest::new(
            &method,
            [bytes::Bytes::new()],
        )
        .expect("test application request");
        let observed_clock = clock.clone();
        let kind = drive_sim(clock, async move {
            transport
                .dispatch_application(&request, &application)
                .await
                .expect_err("injected connector always fails")
                .error()
                .details()
                .kind
        });
        (kind, observed_calls.calls.get(), observed_clock.now_ns())
    }

    #[test]
    fn whole_request_timeout_bounds_connect_backoff_at_and_across_its_deadline() {
        for total_timeout_ns in [1_000_000_000, 60_000_000_000] {
            let (kind, calls, now_ns) =
                dispatch_with_connect_backoff(total_timeout_ns, 60_000_000_000);
            assert_eq!(kind, GrpcErrorKind::RequestTimeout);
            assert_eq!(calls, 1, "no retry may start at or beyond the deadline");
            assert_eq!(now_ns, 0, "a deadline-crossing backoff must not be slept");
        }
    }

    #[test]
    fn connect_backoff_inside_whole_request_timeout_still_retries() {
        let (kind, calls, now_ns) = dispatch_with_connect_backoff(120_000_000_000, 60_000_000_000);
        assert_eq!(kind, GrpcErrorKind::Connect);
        assert_eq!(calls, 2, "one initial attempt plus one retry");
        assert_eq!(now_ns, 60_000_000_000);
    }

    /// The dispatch records `build_metadata`'s own map as
    /// `record.trace.request_metadata` instead of reading the built
    /// [`super::MetadataMap`] back through `metadata_to_map`. This pins the
    /// agreement that shortcut relies on for visible-ASCII entries, so the
    /// recorded `request_headers` projection cannot drift from the metadata
    /// actually sent.
    #[test]
    fn request_metadata_projection_matches_the_built_metadata_map() {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let transport = GrpcTransport::new(
            clock,
            GrpcClientConfig::default(),
            ["grpc://127.0.0.1:1".to_string()],
        )
        .expect("test transport")
        .with_user_agent("aiperf-test/1")
        .with_session_header("X-Session-Id");
        let request = GrpcRequestConfig::new("model")
            .metadata("X-Custom-Header", "custom-value")
            .metadata("accept", "application/grpc")
            .metadata("x-non-ascii", "café")
            .request_id("request-1")
            .correlation_id("correlation-1");

        let (metadata, projection) = transport.build_metadata(&request).expect("metadata");
        // Tonic accepts a value carrying non-visible-ASCII bytes, but
        // `MetadataValue::to_str` renders only visible ASCII, so
        // `metadata_to_map` records an empty string for it. The projection keeps
        // the configured value; every other entry agrees.
        let mut via_map = super::metadata_to_map(&metadata);
        assert_eq!(via_map.remove("x-non-ascii"), Some(String::new()));
        let mut expected = projection.clone();
        expected.remove("x-non-ascii");
        assert_eq!(via_map, expected);
        assert_eq!(projection["x-non-ascii"], "café");
        assert_eq!(projection["x-custom-header"], "custom-value");
        assert_eq!(projection["accept"], "application/grpc");
        assert_eq!(projection["x-request-id"], "request-1");
        assert_eq!(projection["x-correlation-id"], "correlation-1");
        assert_eq!(projection["x-session-id"], "correlation-1");
        assert_eq!(projection["user-agent"], "aiperf-test/1");
    }

    /// A rejected metadata entry must fail before any projection is recorded,
    /// so the shortcut cannot publish a map for metadata the transport refused.
    #[test]
    fn request_metadata_projection_is_not_published_for_rejected_metadata() {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let transport = GrpcTransport::new(
            clock,
            GrpcClientConfig::default(),
            ["grpc://127.0.0.1:1".to_string()],
        )
        .expect("test transport");
        let request = GrpcRequestConfig::new("model").metadata("x-trace-bin", "opaque");

        let error = transport
            .build_metadata(&request)
            .expect_err("binary metadata is refused");
        assert_eq!(error.details().kind, GrpcErrorKind::InvalidRequest);
    }

    #[test]
    fn connect_retries_exhaust_then_surface_last_connect_error() {
        let clock = Rc::new(SimClock::new());
        let clk: Rc<dyn Clock> = clock.clone();
        let calls = Cell::new(0_u32);
        let out = drive_sim(clock.clone(), async move {
            retry_connect(
                &clk,
                2,
                1_000,
                |e: &GrpcTransportError| e.details.kind == GrpcErrorKind::Connect,
                None,
                || {
                    calls.set(calls.get() + 1);
                    async { Err::<(), _>(err(GrpcErrorKind::Connect)) }
                },
            )
            .await
            .map(|_| ())
            .map_err(|e| (e, calls.get()))
        });
        let (error, made) = out.expect_err("all trials fail");
        assert_eq!(error.details().kind, GrpcErrorKind::Connect);
        // 1 initial trial + 2 retries.
        assert_eq!(made, 3);
        // Linear backoff between retries: 1000*1 + 1000*2 = 3000ns virtual.
        assert_eq!(clock.now_ns(), 3_000);
    }

    #[test]
    fn connect_retries_recover_after_transient_failures() {
        let clock = Rc::new(SimClock::new());
        let clk: Rc<dyn Clock> = clock.clone();
        let calls = Cell::new(0_u32);
        let out = drive_sim(clock.clone(), async move {
            let made = Cell::new(0_u32);
            let result = retry_connect(
                &clk,
                5,
                1_000,
                |e: &GrpcTransportError| e.details.kind == GrpcErrorKind::Connect,
                None,
                || {
                    calls.set(calls.get() + 1);
                    made.set(calls.get());
                    async {
                        if calls.get() <= 2 {
                            Err::<u32, _>(err(GrpcErrorKind::Connect))
                        } else {
                            Ok(calls.get())
                        }
                    }
                },
            )
            .await;
            result.map(|v| (v, made.get()))
        });
        let (value, made) = out.expect("recovers on third attempt");
        assert_eq!(made, 3);
        assert_eq!(value, 3);
        // Backoff for the two failed retries: 1000*1 + 1000*2 = 3000ns.
        assert_eq!(clock.now_ns(), 3_000);
    }

    #[test]
    fn channel_ready_timeout_is_not_retried() {
        // A mapped channel-ready timeout (`RequestSendTimeout`) is a per-trial
        // deadline, not a connect failure: it must surface immediately without
        // consuming a retry, exactly like the HTTP transport hands back connect
        // timeouts. This proves a configured connect timeout does not
        // short-circuit *connect* retries yet is itself never retried.
        let clock = Rc::new(SimClock::new());
        let clk: Rc<dyn Clock> = clock.clone();
        let calls = Cell::new(0_u32);
        let out = drive_sim(clock.clone(), async move {
            retry_connect(
                &clk,
                5,
                1_000,
                |e: &GrpcTransportError| e.details.kind == GrpcErrorKind::Connect,
                None,
                || {
                    calls.set(calls.get() + 1);
                    async { Err::<(), _>(err(GrpcErrorKind::RequestSendTimeout)) }
                },
            )
            .await
            .map(|_| ())
            .map_err(|e| (e, calls.get()))
        });
        let (error, made) = out.expect_err("timeout surfaces");
        assert_eq!(error.details().kind, GrpcErrorKind::RequestSendTimeout);
        assert_eq!(made, 1);
        assert_eq!(clock.now_ns(), 0);
    }

    #[test]
    fn non_connect_failures_do_not_consume_connect_retries() {
        for kind in [
            GrpcErrorKind::Other,
            GrpcErrorKind::Rpc,
            GrpcErrorKind::Stream,
        ] {
            let clock = Rc::new(SimClock::new());
            let clk: Rc<dyn Clock> = clock.clone();
            let calls = Cell::new(0_u32);
            let out = drive_sim(clock.clone(), async move {
                retry_connect(
                    &clk,
                    5,
                    1_000,
                    |e: &GrpcTransportError| e.details.kind == GrpcErrorKind::Connect,
                    None,
                    || {
                        calls.set(calls.get() + 1);
                        async { Err::<(), _>(err(kind)) }
                    },
                )
                .await
                .map_err(|e| (e, calls.get()))
            });
            let (error, made) = out.expect_err("non-connect failure surfaces");
            assert_eq!(error.details().kind, kind);
            assert_eq!(made, 1);
            assert_eq!(clock.now_ns(), 0);
        }
    }

    #[test]
    fn zero_retries_makes_a_single_attempt() {
        let clock = Rc::new(SimClock::new());
        let clk: Rc<dyn Clock> = clock.clone();
        let calls = Cell::new(0_u32);
        let out = drive_sim(clock.clone(), async move {
            retry_connect(
                &clk,
                0,
                1_000,
                |e: &GrpcTransportError| e.details.kind == GrpcErrorKind::Connect,
                None,
                || {
                    calls.set(calls.get() + 1);
                    async { Err::<(), _>(err(GrpcErrorKind::Connect)) }
                },
            )
            .await
            .map(|_| ())
            .map_err(|e| (e, calls.get()))
        });
        let (_, made) = out.expect_err("single attempt fails");
        assert_eq!(made, 1);
        assert_eq!(clock.now_ns(), 0);
    }
}
