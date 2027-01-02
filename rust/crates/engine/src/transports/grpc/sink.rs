// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Scheduled-runtime composition for protocol-v2 gRPC.
//!
//! The sink accepts worker-local prepared endpoints and delegates wire I/O and
//! timing to [`GrpcTransport`].

use std::cell::Cell;
use std::rc::Rc;
#[cfg(test)]
use std::sync::Arc;

use anyhow::{Result, ensure};
use async_trait::async_trait;
#[cfg(test)]
use serde_json::Value;

use crate::grpc_wire::GrpcTransportError;
use crate::grpc_wire::transport::finish_error;
use aiperf_core::clock::Clock;
use aiperf_core::dispatch::turn::TurnToSend;
#[cfg(test)]
use aiperf_core::endpoints::PreparedEndpoint;
use aiperf_core::model::exchange::dispatch::Dispatchable;
use aiperf_core::model::exchange::dispatch::ObservedEndpointMetrics;
use aiperf_core::model::exchange::dispatch::ObservedUsage;
use aiperf_core::model::exchange::dispatch::ReplayTerminalStatus;
use aiperf_core::model::exchange::dispatch::RequestObserver;
use aiperf_core::model::exchange::dispatch::RequestSink;
#[cfg(test)]
use aiperf_core::model::exchange::endpoint_models::EndpointKey;
use aiperf_core::model::exchange::endpoint_models::FrameKind;
use aiperf_core::model::exchange::endpoint_models::ResponseData;
#[cfg(test)]
use aiperf_core::model::exchange::endpoint_models::ServerResponse;
use aiperf_core::model::exchange::measure::ConnectionReuseStrategy;
use aiperf_core::model::exchange::measure::ErrorDetails;
use aiperf_core::model::exchange::measure::ErrorKind;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::RequestTrace;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::model::exchange::measure::TextResponse;
use aiperf_core::model::exchange::measure::TraceData;
use aiperf_core::model::metrics::ModelEndpoint;
use aiperf_core::model::metrics::observer_metadata::NativeResponseMetadata;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;
use {
    crate::grpc_wire::GrpcClientConfig, crate::grpc_wire::GrpcErrorKind,
    crate::grpc_wire::GrpcRequestConfig, crate::grpc_wire::GrpcRequestRecord,
    crate::grpc_wire::GrpcTransport,
};
use {
    aiperf_core::endpoints::GrpcFrameDecode, aiperf_core::endpoints::GrpcFrameOutcome,
    aiperf_core::endpoints::PreparedEndpointTable, aiperf_core::endpoints::RawCapturePolicy,
};
use {
    aiperf_core::request_execution::dispatch::OperationSettlement,
    aiperf_core::request_execution::dispatch::PayloadAbsenceReason,
    aiperf_core::request_execution::dispatch::PendingRequestReport,
    aiperf_core::request_execution::dispatch::RawRequestExchange,
    aiperf_core::request_execution::dispatch::ReportResponseCapture,
    aiperf_core::request_execution::dispatch::RequestReportError,
    aiperf_core::request_execution::dispatch::RequestTokenCounts,
};
use {
    aiperf_core::request_execution::reduce::EndpointReduceAccumulators,
    aiperf_core::request_execution::reduce::TokenEmitter,
    aiperf_core::request_execution::reduce::assistant_message,
    aiperf_core::request_execution::reduce::reduce_parsed_response,
    aiperf_core::request_execution::reduce::token_kind,
};
use {
    aiperf_core::request_execution::token_accounting::RecordTokenAccounting,
    aiperf_core::request_execution::token_accounting::SentInput,
};

use aiperf_core::model::exchange::measure::ModelResponseMetadata;
use aiperf_core::model::exchange::measure::TurnDispatchOutcome;
use {
    aiperf_core::request_execution::dispatch::DispatchResult,
    aiperf_core::request_execution::dispatch::Dispatcher,
    aiperf_core::request_execution::dispatch::PreparedGrpcDispatch,
    aiperf_core::request_execution::dispatch::PreparedTurn,
    aiperf_core::request_execution::dispatch::Request,
};

/// Upper bound for a provider-owned cleanup RPC after failed or cancelled
/// generation. Cleanup is secondary evidence and must not stall phase drain.
const GRPC_OPERATION_CLEANUP_TIMEOUT_NS: i64 = 1_000_000_000;

/// Cumulative frame ceiling for one native gRPC response stream.
///
/// This deliberately does not depend on scheduler-side token metadata: the
/// endpoint-owned request may lower or override that value while preserving a
/// valid wire stream. The ceiling is a conservative memory-safety backstop.
const MAX_NATIVE_GRPC_RESPONSE_FRAMES: usize = 1 << 20;

/// Cumulative protobuf-byte ceiling for one native gRPC response stream.
///
/// Per-message receive limits remain transport policy. This separate ceiling
/// bounds the full sequence retained by native endpoint reduction and capture.
const MAX_NATIVE_GRPC_RESPONSE_BYTES: u64 = 256 * 1024 * 1024;

/// Worker-local gRPC scheduled sink policy.
#[derive(Clone, Debug)]
pub struct GrpcTransportSinkConfig {
    /// Low-level Clock deadline and message-size policy.
    pub client: GrpcClientConfig,
    /// Channel reuse policy.
    pub connection_reuse: ConnectionReuseStrategy,
    /// Optional additional correlation metadata name.
    pub session_header: Option<String>,
    /// Whether a raw artifact will consume the HTTP-compatibility record for each
    /// dispatch. When false, compatibility artifact assembly skips retaining
    /// endpoint response projections in the record that would be discarded.
    pub capture_raw: bool,
}

/// A [`RequestSink`] request retaining its prepared endpoint binding.
#[derive(Clone, Debug)]
pub struct GrpcRequest {
    turn: PreparedTurn,
}

impl GrpcRequest {
    /// Wrap one worker-resolved protocol-v2 turn.
    pub fn new(turn: PreparedTurn) -> Self {
        Self { turn }
    }

    /// Recover the prepared turn.
    pub fn into_inner(self) -> PreparedTurn {
        self.turn
    }
}

impl Dispatchable for GrpcRequest {
    fn uuid(&self) -> Uuid {
        self.turn.request.uuid
    }

    fn input_length(&self) -> usize {
        self.turn.request.input_length
    }

    fn max_output_tokens(&self) -> usize {
        self.turn.request.max_output_tokens
    }
}

impl Default for GrpcTransportSinkConfig {
    fn default() -> Self {
        Self {
            client: GrpcClientConfig::default(),
            connection_reuse: ConnectionReuseStrategy::Pooled,
            session_header: None,
            capture_raw: false,
        }
    }
}

/// Prepared protocol-v2 scheduled sink over native gRPC.
pub struct GrpcTransportSink {
    transport: GrpcTransport,
    clock: Rc<dyn Clock>,
    start_ns: Cell<i64>,
    base_urls: Vec<String>,
    model: String,
    connection_reuse: ConnectionReuseStrategy,
    prepared_endpoints: Option<Rc<PreparedEndpointTable>>,
    /// Worker-local post-response token accounting: visible output/reasoning
    /// counts from reconstructed response text and the client ISL of the sent
    /// operation. Absent falls back to the observer chunk-count accounting and
    /// the dataset-authored input length.
    token_accounting: Option<RecordTokenAccounting>,
    /// Whether the run retains raw HTTP-compatibility records (raw artifacts on).
    capture_raw: bool,
    /// Cumulative native response frames admitted for one dispatch.
    max_response_frames: usize,
    /// Cumulative native protobuf response bytes admitted for one dispatch.
    max_response_bytes: u64,
}

impl std::fmt::Debug for GrpcTransportSink {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("GrpcTransportSink")
            .field("base_urls", &self.base_urls)
            .field("model", &self.model)
            .field("connection_reuse", &self.connection_reuse)
            .finish_non_exhaustive()
    }
}

impl GrpcTransportSink {
    /// Construct a v2-only sink over one non-empty gRPC target list.
    pub fn new(
        clock: Rc<dyn Clock>,
        start_ns: i64,
        base_urls: &[String],
        model: impl Into<String>,
        config: GrpcTransportSinkConfig,
    ) -> Result<Self> {
        ensure!(!base_urls.is_empty(), "at least one gRPC URL is required");
        ensure!(
            base_urls.len() <= u32::MAX as usize,
            "gRPC URL count exceeds the u32 request-index representation"
        );
        if let Some(header) = &config.session_header {
            ensure!(
                !header.trim().is_empty(),
                "gRPC session metadata name must be non-empty"
            );
        }
        let mut transport =
            GrpcTransport::new(clock.clone(), config.client, base_urls.iter().cloned())?;
        if let Some(header) = config.session_header {
            transport = transport.with_session_header(header);
        }
        Ok(Self {
            transport,
            clock,
            start_ns: Cell::new(start_ns),
            base_urls: base_urls.to_vec(),
            model: model.into(),
            connection_reuse: config.connection_reuse,
            prepared_endpoints: None,
            capture_raw: config.capture_raw,
            max_response_frames: MAX_NATIVE_GRPC_RESPONSE_FRAMES,
            max_response_bytes: MAX_NATIVE_GRPC_RESPONSE_BYTES,
            token_accounting: None,
        })
    }

    /// Establish channels through an injected connector instead of tonic's
    /// own dial. Mirrors [`GrpcTransport::with_channel_connector`].
    #[cfg(any(test, feature = "test-util"))]
    pub fn with_channel_connector(
        mut self,
        connector: Rc<dyn crate::grpc_wire::transport::ChannelConnector>,
    ) -> Self {
        self.transport = self.transport.with_channel_connector(connector);
        self
    }

    /// Prepare a dense gRPC wire binding for every worker-local endpoint key.
    pub fn with_prepared_endpoints(mut self, endpoints: Rc<PreparedEndpointTable>) -> Result<Self> {
        self.prepared_endpoints = Some(endpoints);
        Ok(self)
    }

    /// Attach an already-optional accounting. `None` leaves the sink without
    /// one, so its dispatch guard skips the body parse and tokenizer pass.
    #[must_use]
    pub fn with_optional_token_accounting(
        mut self,
        accounting: Option<RecordTokenAccounting>,
    ) -> Self {
        self.token_accounting = accounting;
        self
    }

    /// Set the benchmark origin after channel-stack startup.
    pub fn set_run_origin(&self, start_ns: i64) {
        self.start_ns.set(start_ns);
    }

    /// Return the clock shared by this sink's worker-local dispatch path.
    ///
    /// Public because `crate::request`'s `WorkerSink` implementation for
    /// this sink delegates to it. The trait declares `clock` too, so a private
    /// inherent method of the same name is silently shadowed by the trait method
    /// and the delegation would call itself.
    pub fn clock(&self) -> &dyn Clock {
        self.clock.as_ref()
    }

    /// The raw-capture policy this sink was configured with.
    ///
    /// Public because `crate::request`'s `WorkerSink` implementation for
    /// this sink delegates `grpc_materialization_policy` to it; the policy is
    /// derived from a private field, so there is no other way to read it.
    pub fn raw_capture_policy(&self) -> RawCapturePolicy {
        RawCapturePolicy::from(self.capture_raw)
    }

    /// Rebase an absolute monotonic nanosecond onto the run-relative timeline
    /// the observer records in.
    fn relative_ns(&self, ns: i64) -> i64 {
        ns - self.start_ns.get()
    }

    /// Resolve the assigned gRPC authority without applying HTTP endpoint paths.
    pub(crate) fn selected_url(&self, index: Option<u32>) -> Option<String> {
        self.base_urls.get(index.unwrap_or(0) as usize).cloned()
    }

    /// Model/endpoint dimensions for one turn without materializing a request.
    ///
    /// [`WorkerSink::inference_dimensions`] reads only the turn's endpoint index
    /// and effective model; routing it through `PreparedTurn::from_turn` would
    /// deep-clone the whole message history per request.
    ///
    /// [`WorkerSink::inference_dimensions`]: crate::request::turn_execution::WorkerSink::inference_dimensions
    pub fn turn_inference_dimensions(&self, turn: &TurnToSend) -> ModelEndpoint {
        ModelEndpoint {
            endpoint_url: self.selected_url(turn.url_index),
            model: turn
                .effective_model
                .clone()
                .or_else(|| Some(self.model.clone())),
        }
    }

    pub(crate) async fn dispatch_prepared_collect(
        &self,
        dispatch: PreparedGrpcDispatch,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        self.dispatch_prepared_collect_cancellable(dispatch, observer, on_first_token, None, report)
            .await
    }

    /// Drive one operation while retaining ownership through endpoint cleanup.
    pub(crate) async fn dispatch_prepared_collect_cancellable(
        &self,
        dispatch: PreparedGrpcDispatch,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        cancellation: Option<CancellationToken>,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        let (turn, mut operation) = dispatch.into_parts();
        report.data_policy = Some(turn.data_policy);
        // Restricted policy decisions use the separate bounded dispatch surface;
        // this ordinary deferred-reporting path cannot retain transient content.
        if !turn.data_policy.retain_raw_exchange() || !turn.data_policy.allow_content_diagnostics()
        {
            let _ = report.freeze_settlement(OperationSettlement {
                terminal: ReplayTerminalStatus::Failed,
                at_ns: self.relative_ns(self.clock.now_ns()),
            });
            let _ = report.freeze_control(None);
            let _ =
                report.prove_exchange_absent(PayloadAbsenceReason::PreparationFailedWithoutPayload);
            let _ =
                report.prove_response_absent(PayloadAbsenceReason::PreparationFailedWithoutPayload);
            anyhow::bail!("gRPC ordinary dispatch does not support restricted transient content");
        }
        report.begin_response_capture()?;
        let aiperf_core::request_execution::dispatch::PreparedEndpointBinding::Prepared(reference) =
            &turn.endpoint;
        report.prepared_endpoint = Some(reference.clone());
        // Validate before wire submission or taking cleanup control. A rejected,
        // never-submitted operation has no exchange or response to retain.
        let validation = (|| -> Result<bool> {
            let descriptor = self
                .prepared_endpoints
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("gRPC dispatch requires a prepared endpoint table"))?
                .get(reference.key)?
                .descriptor();
            ensure!(
                descriptor.id == reference.endpoint_id.as_str(),
                "gRPC prepared endpoint key resolved to a different endpoint"
            );
            ensure!(
                turn.request.parameters.is_empty(),
                "gRPC endpoint requests do not support URL query parameters"
            );
            Ok(descriptor.tokenizes_input || descriptor.requires_raw_token_ids)
        })();
        let input_token_eligible = match validation {
            Ok(eligible) => eligible,
            Err(error) => {
                let _ = report.freeze_settlement(OperationSettlement {
                    terminal: ReplayTerminalStatus::Failed,
                    at_ns: self.relative_ns(self.clock.now_ns()),
                });
                let _ = report.freeze_control(None);
                let _ = report
                    .prove_exchange_absent(PayloadAbsenceReason::PreparationFailedWithoutPayload);
                let _ = report
                    .prove_response_absent(PayloadAbsenceReason::PreparationFailedWithoutPayload);
                return Err(error);
            }
        };
        let request = turn.request;
        let uuid = request.uuid;
        let produces_tokens = operation.produces_tokens();
        let cleanup_control = operation.take_cleanup_control();
        let response_limits = (self.max_response_frames, self.max_response_bytes);
        let (application, extracted, request_projection, mut sequence) = operation.into_parts();
        observer.on_admit(uuid, self.relative_ns(self.clock.now_ns()), 0);
        let mut endpoint_metrics = ObservedEndpointMetrics {
            num_images: nonzero_usize(extracted.image_count as usize),
            ..ObservedEndpointMetrics::default()
        };
        // Retained for per-model token accounting below: the oracle tokenizes
        // each request with the tokenizer of the model it names, so both count
        // sites resolve through this turn's wire model.
        let model = turn.model.clone();
        let mut config = GrpcRequestConfig::new(turn.model)
            .streaming(request.streaming)
            .reuse(self.connection_reuse)
            .request_id(uuid.to_string())
            .final_turn(request.is_final_turn);
        config.metadata = request.headers.into_iter().collect();
        config.cancel_after_ns = request.cancel_after_ns;
        config.correlation_id = request.x_correlation_id;
        config.url_index = request.url_index;

        let first_token_released = Cell::new(false);
        let mut response_text = String::new();
        let mut model_response = ModelResponseMetadata::default();
        let mut usage = ObservedUsage::default();

        let mut last_content_ns = None;
        // The first failure wins; retain its category alongside its diagnostic
        // so decoded in-band provider errors remain distinct from decode failures.
        let mut response_error: Option<(GrpcErrorKind, String)> = None;
        let mut semantic_frames = Vec::new();
        let mut grpc_commit = None;
        let mut projections = Vec::new();
        let mut wire_error = None;
        let to_relative_ns = |ns| self.relative_ns(ns);

        let wire_setup = match cancellation.as_ref() {
            Some(cancellation) => {
                self.transport
                    .dispatch_application_cancellable(
                        &config,
                        &application,
                        cancellation.cancelled(),
                    )
                    .await
            }
            None => {
                self.transport
                    .dispatch_application(&config, &application)
                    .await
            }
        };
        let mut wire = match wire_setup {
            Ok(wire) => wire,
            Err(error) => {
                let mut record = error.into_record();
                let dispatch_end_ns = record.end_ns.unwrap_or_else(|| self.clock.now_ns());
                let terminal = if record.cancellation_ns.is_some() {
                    ReplayTerminalStatus::Canceled
                } else {
                    ReplayTerminalStatus::Failed
                };
                observer.on_operation_settled(
                    uuid,
                    terminal,
                    self.relative_ns(record.start_ns),
                    self.relative_ns(dispatch_end_ns),
                );
                let _ = report.freeze_settlement(OperationSettlement {
                    terminal,
                    at_ns: self.relative_ns(dispatch_end_ns),
                });
                let producer_error = record.error.as_ref().map(compatibility_grpc_error);
                let _ = report.freeze_control(producer_error.as_ref());
                report.error_details = producer_error;
                if record.trace.request_send_start_ns.is_some()
                    && let Some(cleanup) = cleanup_control.as_ref()
                {
                    record.cleanup_error = self.dispatch_operation_cleanup(&config, cleanup).await;
                }

                absorb_grpc_error(&record, terminal, &mut model_response);
                observer.on_usage(uuid, usage);
                observer.on_endpoint_metrics(uuid, endpoint_metrics);
                let sent = SentInput::Extracted(Some(extracted));
                report.counts = self.token_accounting.as_ref().map_or(
                    RequestTokenCounts::NotRequested,
                    |accounting| {
                        RequestTokenCounts::Pending(accounting.for_model(&model).prepare(
                            self.clock.as_ref(),
                            uuid,
                            None,
                            input_token_eligible.then_some((sent, request.input_length)),
                        ))
                    },
                );
                let outcome = TurnDispatchOutcome {
                    completion_error:
                        aiperf_core::model::exchange::measure::observe::CompletionError::from_error_presence(
                            record.error.is_some(),
                        ),
                    chat_capture: None,
                    start_ns: record.start_ns,
                    end_ns: dispatch_end_ns,
                    last_content_ns: None,
                    terminal,
                    response_text,
                    model_response,
                    prompt_tokens: None,
                    completion_tokens: None,
                    http: grpc_metrics_trace(&record),
                };
                if let Err(error) = capture_grpc_report(
                    self.capture_raw,
                    report,
                    &outcome,
                    request_projection,
                    compatibility_record_from_projections(&record, self.capture_raw, projections),
                ) {
                    report.latch_report_error(error);
                }
                return Ok(DispatchResult {
                    grpc_commit: None,
                    provider_origin: None,
                    outcome,
                });
            }
        };

        let emitter = TokenEmitter {
            uuid,
            produces_tokens,
            start_ns: wire.record().start_ns,
            obs: observer,
            to_relative_ns: &to_relative_ns,
            first_token_released: &first_token_released,
            on_first_token,
        };
        let mut ended = false;
        let mut cancelled = false;
        loop {
            let event = match &cancellation {
                Some(cancellation) => tokio::select! {
                    biased;
                    () = cancellation.cancelled() => {
                        cancelled = true;
                        break;
                    }
                    event = wire.next_event() => event,
                },
                None => wire.next_event().await,
            };
            let event = match event {
                Ok(event) => event,
                Err(error) => {
                    response_error.get_or_insert_with(|| (error.details().kind, error.to_string()));
                    break;
                }
            };
            let Some(event) = event else {
                break;
            };
            match event {
                aiperf_core::grpc_protocols::GrpcWireEvent::Frame(frame) => {
                    let (max_response_frames, max_response_bytes) = response_limits;
                    let trace = &wire.record().trace;
                    let response_frames = trace.response_chunks_count as usize;
                    let response_bytes = trace.response_bytes_total;
                    if response_frames > max_response_frames {
                        wire_error = Some(GrpcTransportError::new(
                            GrpcErrorKind::Decode,
                            format!(
                                "gRPC response frame limit of {max_response_frames} was exceeded"
                            ),
                            502,
                        ));
                        break;
                    }
                    if response_bytes > max_response_bytes {
                        wire_error = Some(GrpcTransportError::new(
                            GrpcErrorKind::Decode,
                            format!(
                                "gRPC response byte limit of {max_response_bytes} was exceeded"
                            ),
                            502,
                        ));
                        break;
                    }
                    let decode = decode_grpc_frame_with_wire_timestamp(&mut *sequence, &frame);
                    match decode {
                        Ok(GrpcFrameDecode {
                            projection,
                            outcome,
                        }) => {
                            if let Some(projection) = projection {
                                projections.push(Response::Text(TextResponse {
                                    perf_ns: i64::try_from(frame.perf_ns()).unwrap_or(i64::MAX),
                                    text: String::from_utf8_lossy(&projection).into_owned(),
                                    body: projection,
                                    content_type: Some("application/json".to_string()),
                                }));
                            }
                            match outcome {
                                GrpcFrameOutcome::Semantic(parsed) => {
                                    // Terminal validation deliberately owns all reported
                                    // metric accounting below: a later in-band or transport
                                    // error must discard this provisional response from
                                    // usage and endpoint metrics. The produced content is
                                    // still retained for continuation replay, because the
                                    // oracle stores the assistant turn for every terminal.
                                    // Admission release is different.  Once a token-emitting
                                    // frame is decoded, its arrival time is a live scheduling
                                    // fact and must not wait for the terminal event.
                                    emit_live_token_observation(&parsed, &emitter);
                                    semantic_frames.push(*parsed);
                                }
                                GrpcFrameOutcome::Control => {}
                                GrpcFrameOutcome::InBandError { message } => {
                                    response_error.get_or_insert((GrpcErrorKind::Stream, message));
                                    break;
                                }
                            }
                        }
                        Err(error) => {
                            response_error
                                .get_or_insert_with(|| (GrpcErrorKind::Decode, error.to_string()));
                            break;
                        }
                    }
                }
                aiperf_core::grpc_protocols::GrpcWireEvent::End(end) => {
                    ended = true;
                    match sequence.finish(end) {
                        Ok(commit) => grpc_commit = Some(Box::new(commit)),
                        Err(error) => {
                            response_error
                                .get_or_insert_with(|| (GrpcErrorKind::Decode, error.to_string()));
                        }
                    }
                    break;
                }
            }
        }
        let mut record = match wire_error {
            Some(error) => wire.fail_and_into_record(error),
            None => wire.into_record(),
        };
        if cancelled {
            mark_external_cancellation(&mut record, self.clock.now_ns());
        } else if !ended {
            response_error.get_or_insert_with(|| {
                (
                    GrpcErrorKind::Decode,
                    "gRPC wire stream ended without a terminal event".to_string(),
                )
            });
        }
        let seen_content_frame = ended && response_error.is_none();
        let terminal = if cancelled {
            ReplayTerminalStatus::Canceled
        } else {
            match record.error.as_ref().map(|error| error.kind) {
                Some(GrpcErrorKind::RequestCancellation) => ReplayTerminalStatus::Canceled,
                Some(_) => ReplayTerminalStatus::Failed,
                None if response_error.is_none() && seen_content_frame => {
                    ReplayTerminalStatus::Completed
                }
                None => ReplayTerminalStatus::Failed,
            }
        };
        let dispatch_end_ns = record.end_ns.unwrap_or_else(|| self.clock.now_ns());
        observer.on_operation_settled(
            uuid,
            terminal,
            self.relative_ns(record.start_ns),
            self.relative_ns(dispatch_end_ns),
        );
        let _ = report.freeze_settlement(OperationSettlement {
            terminal,
            at_ns: self.relative_ns(dispatch_end_ns),
        });
        if terminal != ReplayTerminalStatus::Completed
            && let Some(cleanup) = cleanup_control.as_ref()
        {
            record.cleanup_error = self.dispatch_operation_cleanup(&config, cleanup).await;
        }
        // Continuation replay is not gated on terminal success: the oracle
        // stores whatever assistant turn the response produced
        // (`62510dc2b:src/aiperf/workers/worker.py`: `if assistant_turn is not None:
        // session.store_response(assistant_turn)` has no error gate), so a text
        // frame followed by an abort or a missing finish still contributes its
        // partial reply to the next turn's prompt. Reported metrics ARE gated:
        // a later in-band or transport error must discard the provisional
        // response from usage and endpoint metrics. Reduce every frame into the
        // replay accumulators, and into the metric accumulators only when the
        // terminal completed.
        let completed = terminal == ReplayTerminalStatus::Completed;
        let terminal_emitter = TokenEmitter {
            produces_tokens: false,
            ..emitter
        };
        let mut replay_text = String::new();
        let mut replay_model_response = ModelResponseMetadata::default();
        let mut replay_endpoint_metrics = ObservedEndpointMetrics::default();
        let mut replay_usage = ObservedUsage::default();
        for parsed in semantic_frames {
            let perf_ns = parsed.perf_ns;
            let at_ns = i64::try_from(perf_ns).unwrap_or(i64::MAX);
            let frame_kind = if completed {
                reduce_parsed_response(
                    &parsed,
                    at_ns,
                    &terminal_emitter,
                    EndpointReduceAccumulators {
                        response_text: &mut response_text,
                        model_response: &mut model_response,
                        endpoint_metrics: &mut endpoint_metrics,
                        observed_usage: &mut usage,
                        capture_first_content_chunk_usage: false,
                    },
                )
            } else {
                reduce_parsed_response(
                    &parsed,
                    at_ns,
                    &terminal_emitter,
                    EndpointReduceAccumulators {
                        response_text: &mut replay_text,
                        model_response: &mut replay_model_response,
                        endpoint_metrics: &mut replay_endpoint_metrics,
                        observed_usage: &mut replay_usage,
                        capture_first_content_chunk_usage: false,
                    },
                )
            };
            if completed && frame_kind != FrameKind::Null {
                last_content_ns = Some(at_ns);
            }
        }
        if completed {
            let _ = report.mark_response_produced();
            if let Some(turn) = grpc_commit
                .as_ref()
                .and_then(|commit| commit.assistant_turn.as_ref())
            {
                model_response.assistant_message = assistant_message(turn);
            }
        } else {
            // Partial replay only: the produced content, never the reported
            // usage or endpoint metrics.
            response_text = replay_text;
            model_response.content = replay_model_response.content;
            model_response.reasoning = replay_model_response.reasoning;
            model_response.output_token_ids = replay_model_response.output_token_ids;
            model_response.prompt_token_ids = replay_model_response.prompt_token_ids;
        }

        absorb_grpc_error(&record, terminal, &mut model_response);
        if terminal == ReplayTerminalStatus::Failed && record.error.is_none() {
            model_response.error_kind = Some("grpc_invalid_response".to_string());
            model_response.error_message =
                response_error.as_ref().map(|(_, message)| message.clone());
            if let Some((kind, message)) = response_error {
                finish_error(
                    &mut record,
                    dispatch_end_ns,
                    GrpcTransportError::new(kind, message, 502),
                );
            }
        }
        // Endpoint decoding, validation, and in-band failures are producer errors too.
        // Attach them only after display metadata has preserved its existing
        // invalid-response classification, then derive every authoritative
        // error surface from the same final record.
        let producer_error = record.error.as_ref().map(compatibility_grpc_error);
        let _ = report.freeze_control(producer_error.as_ref());
        report.error_details = producer_error;
        observer.on_usage(uuid, usage);
        observer.on_endpoint_metrics(uuid, endpoint_metrics);
        if let Some(completion_tokens) = usage.completion_tokens {
            observer.on_visible_output_tokens(uuid, Some(completion_tokens), None);
        }
        // The endpoint reported the operation's input structure while encoding
        // it; the count itself runs only now, after the response, on the
        // tokenize pool. A server-reported completion count replaces the
        // visible-text count.
        let sent = SentInput::Extracted(Some(extracted));
        report.counts =
            self.token_accounting
                .as_ref()
                .map_or(RequestTokenCounts::NotRequested, |accounting| {
                    RequestTokenCounts::Pending(accounting.for_model(&model).prepare(
                        self.clock.as_ref(),
                        uuid,
                        usage.completion_tokens.is_none().then_some(&model_response),
                        input_token_eligible.then_some((sent, request.input_length)),
                    ))
                });
        let outcome = TurnDispatchOutcome {
            completion_error:
                aiperf_core::model::exchange::measure::observe::CompletionError::from_error_presence(
                    record.error.is_some(),
                ),
            chat_capture: None,
            start_ns: record.start_ns,
            end_ns: dispatch_end_ns,
            last_content_ns,
            terminal,
            response_text,
            model_response,
            prompt_tokens: usage
                .prompt_tokens
                .and_then(|value| u64::try_from(value).ok()),
            completion_tokens: usage
                .completion_tokens
                .and_then(|value| u64::try_from(value).ok()),
            http: grpc_metrics_trace(&record),
        };
        if let Err(error) = capture_grpc_report(
            self.capture_raw,
            report,
            &outcome,
            request_projection,
            compatibility_record_from_projections(&record, self.capture_raw, projections),
        ) {
            report.latch_report_error(error);
        }
        Ok(DispatchResult {
            grpc_commit,
            provider_origin: None,
            outcome,
        })
    }

    async fn dispatch_operation_cleanup(
        &self,
        primary: &GrpcRequestConfig,
        cleanup: &aiperf_core::endpoints::GrpcOperationCleanup,
    ) -> Option<ErrorDetails> {
        let cleanup_dispatch = async {
            let mut config = GrpcRequestConfig::new(primary.model_name.clone())
                .streaming(false)
                .reuse(primary.reuse)
                .request_id(cleanup.request_id().to_owned())
                .final_turn(true);
            config.metadata = primary.metadata.clone();
            config.metadata.extend(cleanup.metadata().clone());
            config.correlation_id = primary.correlation_id.clone();
            config.url_index = primary.url_index;
            config.total_timeout_ns = Some(GRPC_OPERATION_CLEANUP_TIMEOUT_NS);

            let mut wire = match self
                .transport
                .dispatch_application(&config, cleanup.application())
                .await
            {
                Ok(wire) => wire,
                Err(error) => return Some(compatibility_grpc_error(error.error().details())),
            };
            // Cleanup controls are expected to be unary. Bound work as well as
            // elapsed time if a custom endpoint supplies another cardinality.
            for _ in 0..2 {
                match wire.next_event().await {
                    Ok(Some(aiperf_core::grpc_protocols::GrpcWireEvent::End(_))) | Ok(None) => {
                        break;
                    }
                    Err(error) => return Some(compatibility_grpc_error(error.details())),
                    Ok(Some(aiperf_core::grpc_protocols::GrpcWireEvent::Frame(_))) => {}
                }
            }
            wire.into_record()
                .error
                .as_ref()
                .map(compatibility_grpc_error)
        };
        let deadline = self.clock.clone().sleep(GRPC_OPERATION_CLEANUP_TIMEOUT_NS);
        tokio::pin!(cleanup_dispatch, deadline);
        tokio::select! {
            biased;
            cleanup_error = &mut cleanup_dispatch => cleanup_error.map(ErrorDetails::into_redacted),
            () = &mut deadline => Some(ErrorDetails {
                kind: ErrorKind::Timeout,
                code: Some(504),
                message: "gRPC operation cleanup exceeded its deadline".to_string(),
                cause: None,
                cause_chain: None,
                response_observation: None,
                timeout_deadline: None,
                report_type_override: None,
            }),
        }
    }
}

#[async_trait(?Send)]
impl Dispatcher for GrpcTransportSink {
    async fn dispatch_collect(
        &self,
        _turn: PreparedTurn,
        _observer: &dyn RequestObserver,
        _on_first_token: &dyn Fn(i64),
        _report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        anyhow::bail!("gRPC dispatch requires worker-local byte-native operation materialization")
    }

    fn inference_dimensions(&self, request: &Request) -> ModelEndpoint {
        ModelEndpoint {
            endpoint_url: self.selected_url(request.url_index),
            model: Some(self.model.clone()),
        }
    }
    async fn dispatch_prepared_grpc_collect(
        &self,
        dispatch: PreparedGrpcDispatch,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        self.dispatch_prepared_collect(dispatch, observer, on_first_token, report)
            .await
    }

    async fn dispatch_prepared_grpc_collect_cancellable(
        &self,
        dispatch: PreparedGrpcDispatch,
        observer: &dyn RequestObserver,
        on_first_token: &dyn Fn(i64),
        cancellation: CancellationToken,
        report: &mut PendingRequestReport,
    ) -> Result<DispatchResult> {
        self.dispatch_prepared_collect_cancellable(
            dispatch,
            observer,
            on_first_token,
            Some(cancellation),
            report,
        )
        .await
    }
}

#[async_trait(?Send)]
impl RequestSink<GrpcRequest> for GrpcTransportSink {
    async fn dispatch(&self, _request: GrpcRequest, _observer: &dyn RequestObserver) -> Result<()> {
        anyhow::bail!("gRPC dispatch requires worker-local byte-native operation materialization")
    }
}

fn capture_grpc_report(
    capture_raw: bool,
    report: &mut PendingRequestReport,
    outcome: &TurnDispatchOutcome,
    request_payload: Option<bytes::Bytes>,
    mut record: RequestRecord,
) -> std::result::Result<(), RequestReportError> {
    record.request_headers =
        aiperf_core::model::exchange::redact::redact_header_map(&record.request_headers);
    record.response_headers =
        aiperf_core::model::exchange::redact::redact_header_map(&record.response_headers);
    record.error = record
        .error
        .take()
        .map(|error| error.redact_secrets(&record.secret_values).into_redacted());
    record.cleanup_error = record
        .cleanup_error
        .take()
        .map(|error| error.redact_secrets(&record.secret_values).into_redacted());
    report.error_details = report.error_details.take().map(ErrorDetails::into_redacted);
    report.native_response = Some(NativeResponseMetadata {
        start_ns: Some(outcome.start_ns),
        end_ns: Some(outcome.end_ns),
        last_content_ns: outcome.last_content_ns,
        prompt_tokens: outcome.prompt_tokens,
        completion_tokens: outcome.completion_tokens,
        http: outcome.http,
        trace_data: None,
        cancellation_ns: record.cancellation_ns,
    });
    if report.demand.raw_exchange
        && capture_raw
        && let Some(request_payload) = request_payload
    {
        report.capture_exchange(RawRequestExchange {
            request_payload,
            record,
        })?;
    }
    if report.demand.response_capture {
        if outcome.terminal == ReplayTerminalStatus::Completed {
            let mut model_response = outcome.model_response.clone();
            model_response.error_message = model_response
                .error_message
                .take()
                .map(|message| aiperf_core::model::exchange::redact::redact_error_detail(&message));
            report.capture_response(ReportResponseCapture {
                flat_response_text: outcome.response_text.clone(),
                model_response,
            })?;
        } else {
            // Failed streams deliberately discard provisional semantic output.
            report.prove_response_absent(PayloadAbsenceReason::NoResponseProduced)?;
        }
    }
    Ok(())
}

fn decode_grpc_frame_with_wire_timestamp(
    sequence: &mut dyn aiperf_core::endpoints::GrpcResponseSequence,
    frame: &aiperf_core::grpc_protocols::GrpcResponseFrame,
) -> aiperf_core::endpoints::models::EndpointResult<aiperf_core::endpoints::GrpcFrameDecode> {
    let mut decoded = sequence.decode(frame)?;
    if let GrpcFrameOutcome::Semantic(parsed) = &mut decoded.outcome {
        parsed.perf_ns = frame.perf_ns();
    }
    Ok(decoded)
}

/// Emit token timing as frames arrive, ahead of terminal validation. A later
/// failure keeps partial-token observations, and the produced content is still
/// retained for continuation replay; only the reported metrics are gated.
fn emit_live_token_observation(
    parsed: &aiperf_core::model::exchange::endpoint_models::ParsedResponse,
    emitter: &TokenEmitter<'_>,
) {
    if !emitter.produces_tokens {
        return;
    }
    let output_token_ids = parsed
        .output_token_ids
        .as_deref()
        .filter(|token_ids| !token_ids.is_empty());
    let data = parsed
        .data
        .as_ref()
        .filter(|data| data.classify() == FrameKind::TokenEmission);
    if output_token_ids.is_none() && data.is_none() {
        return;
    }
    let at_ns = i64::try_from(parsed.perf_ns).unwrap_or(i64::MAX);
    if !emitter.first_token_released.replace(true) {
        (emitter.on_first_token)(at_ns.saturating_sub(emitter.start_ns));
    }
    let at_ns = (emitter.to_relative_ns)(at_ns);
    if let Some(token_ids) = output_token_ids {
        emitter
            .obs
            .on_output_tokens(emitter.uuid, at_ns, token_ids.len() as u64);
    } else if let Some(ResponseData::TokenIds { token_ids }) = data {
        emitter
            .obs
            .on_output_tokens(emitter.uuid, at_ns, token_ids.len() as u64);
    } else if let Some(data) = data {
        emitter
            .obs
            .on_classified_token(emitter.uuid, at_ns, token_kind(data));
    }
}

fn mark_external_cancellation(record: &mut GrpcRequestRecord, end_ns: i64) {
    record.end_ns = Some(end_ns);
    record.cancellation_ns = Some(end_ns);
    if record.trace.response_receive_start_ns.is_some() {
        record.trace.response_receive_end_ns.get_or_insert(end_ns);
    }
    record.status = Some(499);
    record.trace.response_status_code = Some(499);
    record.trace.response_reason = Some("CANCELLED".to_string());
    record.trace.grpc_status_code = Some(1);
    record.trace.grpc_status_message =
        Some("gRPC request cancelled by execution placement".to_string());
    record.trace.error_timestamp_ns = Some(end_ns);
    record.error = Some(crate::grpc_wire::GrpcErrorDetails {
        kind: GrpcErrorKind::RequestCancellation,
        code: 499,
        message: "gRPC request cancelled by execution placement".to_string(),
        grpc_status_code: Some(1),
    });
}

fn compatibility_record_from_projections(
    record: &GrpcRequestRecord,
    capture_raw: bool,
    responses: Vec<Response>,
) -> RequestRecord {
    if !capture_raw {
        return RequestRecord {
            cancellation_ns: record.cancellation_ns,
            error: record
                .error
                .as_ref()
                .map(compatibility_grpc_error)
                .map(ErrorDetails::into_redacted),
            cleanup_error: record
                .cleanup_error
                .clone()
                .map(ErrorDetails::into_redacted),
            ..RequestRecord::default()
        };
    }
    let mut compatible = compatibility_http_record(record);
    compatible.responses = responses;
    compatible
}

#[cfg(test)]
fn decode_grpc_frame(
    sequence: &mut dyn aiperf_core::endpoints::GrpcResponseSequence,
    frame: &aiperf_core::grpc_protocols::GrpcResponseFrame,
) -> aiperf_core::endpoints::models::EndpointResult<aiperf_core::endpoints::GrpcFrameDecode> {
    let mut decoded = sequence.decode(frame)?;
    if let GrpcFrameOutcome::Semantic(parsed) = &mut decoded.outcome {
        parsed.perf_ns = frame.perf_ns();
    }
    Ok(decoded)
}

#[cfg(test)]
fn meaningful_response(endpoint: &dyn PreparedEndpoint, response: &ServerResponse) -> bool {
    endpoint
        .parse_response(response)
        .ok()
        .flatten()
        .and_then(|parsed| parsed.data)
        .is_some_and(|data| match data {
            ResponseData::Audio(audio) => !audio.audio_bytes.is_empty(),
            ResponseData::Images(images) => !images.images.is_empty(),
            ResponseData::TokenIds { token_ids } => !token_ids.is_empty(),
            ResponseData::Video(_) => true,
            other => !other.get_text().is_empty() || !endpoint.descriptor().produces_tokens,
        })
}

fn absorb_grpc_error(
    record: &GrpcRequestRecord,
    terminal: ReplayTerminalStatus,
    metadata: &mut ModelResponseMetadata,
) {
    if terminal == ReplayTerminalStatus::Completed {
        metadata.error_kind = None;
        metadata.error_message = None;
        return;
    }
    if let Some(error) = &record.error {
        metadata.error_kind = Some(format!("grpc_{:?}", error.kind).to_ascii_lowercase());
        metadata.error_message = Some(error.message.clone());
    } else {
        metadata.error_kind = Some("grpc_incomplete_response".to_string());
        metadata.error_message = Some("gRPC request completed without parsed content".to_string());
    }
}

fn grpc_metrics_trace(record: &GrpcRequestRecord) -> RequestTrace {
    RequestTrace {
        stream_setup_ns: record
            .trace
            .response_receive_start_ns
            .map(|value| value.saturating_sub(record.start_ns)),
        connecting_ns: match (record.trace.connect_start_ns, record.trace.connect_end_ns) {
            (Some(start), Some(end)) => Some(end.saturating_sub(start)),
            _ => None,
        },
        sending_ns: record.trace.sending_ns(),
        waiting_ns: record.trace.waiting_ns(),
        receiving_ns: record.trace.receiving_ns(),
        duration_ns: record.trace.duration_ns(),
        connection_reused: Some(record.trace.channel_reused_ns.is_some()),
        data_sent_bytes: Some(record.trace.request_bytes_total),
        data_received_bytes: Some(record.trace.response_bytes_total),
        chunks_sent: Some(u64::from(record.trace.request_chunks_count)),
        chunks_received: Some(u64::from(record.trace.response_chunks_count)),
        ..RequestTrace::default()
    }
}

/// Build the HTTP-compatibility [`RequestRecord`] for a gRPC dispatch **only**
/// when a raw artifact will consume it.
///
/// The wire record intentionally contains only transport metadata. Response
/// artifacts are endpoint-owned captured projections, attached by
/// [`compatibility_record_from_projections`]; raw wire frames are never parsed
/// as JSON or used as an artifact fallback.
fn compatibility_http_record(record: &GrpcRequestRecord) -> RequestRecord {
    let mut response_headers = record.trace.response_metadata.clone();
    if let Some(status) = record.trace.grpc_status_code {
        response_headers.insert("grpc-status".to_string(), status.to_string());
    }
    if let Some(message) = &record.trace.grpc_status_message {
        response_headers.insert("grpc-message".to_string(), message.clone());
    }
    RequestRecord {
        secret_values: Default::default(),
        start_ns: record.start_ns,
        request_headers: record.trace.request_metadata.clone(),
        end_ns: record.end_ns,
        recv_start_ns: record.trace.response_receive_start_ns,
        status: record.status,
        response_headers,
        responses: Vec::new(),
        // The gRPC sink has no streaming frame fold: it never retains or folds
        // SSE frames, so both fold counters are zero.
        folded_response_count: 0,
        folded_last_response_ns: None,
        // Native endpoint projections have no raw-only HTTP polling suffix.
        trailing_wire_only_responses: 0,
        // Nothing was discarded for a resource limit: the gRPC sink either
        // captures raw bytes or is not asked to, and this compatibility record
        // carries transport metadata only. `false` is the truthful label, and
        // it is what the `capture_raw == false` arm of
        // `compatibility_record_from_projections` already gets from
        // `RequestRecord::default()`.
        raw_omitted_due_to_resource_limit: false,
        error: record.error.as_ref().map(compatibility_grpc_error),
        cleanup_error: record.cleanup_error.clone(),
        trace: Some(TraceData {
            tcp_connect_start_ns: record.trace.connect_start_ns,
            tcp_connect_end_ns: record.trace.connect_end_ns,
            connection_reused_ns: record.trace.channel_reused_ns,
            request_send_start_ns: record.trace.request_send_start_ns,
            request_headers_sent_ns: record.trace.request_headers_sent_ns,
            request_send_end_ns: record.trace.request_send_end_ns,
            request_chunks_count: record.trace.request_chunks_count,
            request_bytes_total: record.trace.request_bytes_total,
            request_chunks: record.trace.request_chunks.clone(),
            response_status_code: record.trace.response_status_code,
            response_reason: record.trace.response_reason.clone(),
            response_receive_start_ns: record.trace.response_receive_start_ns,
            response_headers_received_ns: record.trace.response_headers_received_ns,
            response_chunks_count: record.trace.response_chunks_count,
            response_bytes_total: record.trace.response_bytes_total,
            response_chunks: record.trace.response_chunks.clone(),
            response_receive_end_ns: record.trace.response_receive_end_ns,
            error_timestamp_ns: record.trace.error_timestamp_ns,
            ..TraceData::default()
        }),
        cancellation_ns: record.cancellation_ns,
        reusable_connection: false,
        is_prewarm: false,
    }
}

fn compatibility_grpc_error(error: &crate::grpc_wire::GrpcErrorDetails) -> ErrorDetails {
    ErrorDetails {
        kind: match error.kind {
            GrpcErrorKind::Connect => ErrorKind::Connect,
            GrpcErrorKind::RequestCancellation => ErrorKind::Cancelled,
            GrpcErrorKind::RequestTimeout => ErrorKind::Timeout,
            GrpcErrorKind::RequestSendTimeout => ErrorKind::SendTimeout,
            GrpcErrorKind::Http | GrpcErrorKind::Rpc | GrpcErrorKind::Stream => ErrorKind::Http,
            GrpcErrorKind::Protocol => ErrorKind::Protocol,
            GrpcErrorKind::InvalidRequest | GrpcErrorKind::Other => ErrorKind::Other,
            GrpcErrorKind::Decode => ErrorKind::Decode,
        },
        // The oracle's send timeout carries an explicit `code=0`.
        code: (error.code != 0 || error.kind == GrpcErrorKind::RequestSendTimeout)
            .then_some(error.code),
        message: error.message.clone(),
        cause: None,
        cause_chain: None,
        response_observation: None,
        timeout_deadline: None,
        report_type_override: None,
    }
}

fn nonzero_usize(value: usize) -> Option<usize> {
    (value > 0).then_some(value)
}

#[cfg(test)]
mod tests;
