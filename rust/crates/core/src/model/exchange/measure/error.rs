// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Typed request failures, including transport and inference-result errors.

use serde::{Deserialize, Serialize};

/// The category of a request failure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ErrorKind {
    /// Non-2xx HTTP status.
    Http,
    /// An `event: error` SSE message from the server.
    Sse,
    /// Request cancelled after being sent (`cancel_after_ns`). HTTP 499.
    Cancelled,
    /// Connection establishment (DNS/TCP/TLS/handshake) failed.
    Connect,
    /// A peer response violated the expected wire protocol.
    Protocol,
    /// A read/response timeout elapsed.
    Timeout,
    /// The request was never fully sent before its send-phase deadline.
    ///
    /// Distinct from [`Self::Timeout`]: the oracle reports a send-phase stall
    /// under request cancellation as `RequestSendTimeout` with code `0`.
    SendTimeout,
    /// A response body failed to parse (JSON/protobuf decode failure).
    Decode,
    /// Another transport failure.
    Other,
    /// An SSE structured-error envelope whose error value is too deep to
    /// re-serialize — the oracle's uncaught `TypeError` from `orjson.dumps`
    /// past 254 levels. Reports the oracle's type name. The
    /// distributed MessagePack encoding (rmp-serde) writes unit variants by
    /// name, so wire compatibility turns on this variant's stable name, not
    /// its position.
    SseDepthLimit,
    /// An AWS eventstream `error`/`exception` frame or a malformed
    /// eventstream body (the oracle's `AwsEventStreamError`). The exported
    /// type is AWS's own label (`:exception-type`/`:error-code`) when the
    /// frame carried one — see [`ErrorDetails::report_type_override`].
    AwsEventStream,
    /// A successful HTTP exchange produced no supported inference content.
    /// This is a producer-owned content failure, not a transport error or
    /// wire decode error. OTLP retains the semantic-convention `_OTHER` class.
    InvalidInferenceResult,
}

impl ErrorKind {
    /// Stable `ErrorDetails.type` name for reports and grouped-error summaries.
    ///
    /// One canonical mapping, shared by every consumer that groups or reports
    /// errors by type name (single-process and distributed).
    pub fn report_type_name(self) -> &'static str {
        match self {
            Self::Http => "HttpError",
            Self::Sse => "SSEResponseError",
            Self::Cancelled => "RequestCancellationError",
            Self::Connect => "ConnectError",
            Self::Protocol => "ProtocolError",
            Self::Timeout => "TimeoutError",
            Self::SendTimeout => "RequestSendTimeout",
            Self::Decode => "DecodeError",
            Self::Other => "TransportError",
            // The oracle exports the Python exception's class name for this
            // uncaught escape.
            Self::SseDepthLimit => "TypeError",
            Self::AwsEventStream => "AwsEventStreamError",
            Self::InvalidInferenceResult => "InvalidInferenceResultError",
        }
    }
}

/// A classified failure condition, named by the exception class the oracle
/// (aiohttp transport, record processing) reports for the same condition.
///
/// Orthogonal to [`ErrorKind`]: the kind drives retry and suite
/// classification, while the class only selects the exported `type`. Every
/// mapping below was observed against the pinned oracle (aiohttp 3.14) unless
/// its variant says otherwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FailureClass {
    /// TCP connect failed (refused, unreachable, socket setup).
    Connector,
    /// Host name resolution failed (including an empty resolution).
    Dns,
    /// The TLS peer certificate failed verification.
    Certificate,
    /// Any other TLS handshake failure (e.g. a plaintext peer).
    Tls,
    /// Unix-domain socket connect failed (aiohttp `UnixConnector`; source
    /// evidence only).
    UnixConnector,
    /// The HTTP proxy itself could not be reached (source evidence only).
    ProxyConnection,
    /// The HTTP proxy answered the tunnel `CONNECT` with a non-200 status
    /// (source evidence only).
    HttpProxy,
    /// The peer closed the connection before sending a response head.
    ServerDisconnected,
    /// An OS socket error (e.g. a reset) before the response head arrived.
    Os,
    /// The response head was not valid HTTP.
    MalformedResponse,
    /// The response body ended or failed before it was complete.
    Payload,
    /// The configured response-body ceiling refused declared or streamed bytes.
    ResponseBodyLimit,
    /// A 2xx exchange that produced no valid inference result.
    InvalidInferenceResult,
}

impl FailureClass {
    /// The oracle's exported `ErrorDetails.type` for this condition.
    pub fn report_type_name(self) -> &'static str {
        match self {
            Self::Connector => "ClientConnectorError",
            Self::Dns => "ClientConnectorDNSError",
            Self::Certificate => "ClientConnectorCertificateError",
            Self::Tls => "ClientConnectorSSLError",
            Self::UnixConnector => "UnixClientConnectorError",
            Self::ProxyConnection => "ClientProxyConnectionError",
            Self::HttpProxy => "ClientHttpProxyError",
            Self::ServerDisconnected => "ServerDisconnectedError",
            Self::Os => "ClientOSError",
            Self::MalformedResponse => "ClientResponseError",
            Self::Payload => "ClientPayloadError",
            Self::ResponseBodyLimit => "ResponseBodyLimitError",
            Self::InvalidInferenceResult => "InvalidInferenceResultError",
        }
    }
}

/// The exported `type` an [`ErrorDetails`] carries in place of its kind's
/// canonical name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReportTypeOverride {
    /// A deterministic classified condition.
    Class(FailureClass),
    /// A label the endpoint supplied: the HTTP status line's reason phrase or
    /// an AWS eventstream `:exception-type`/`:error-code`. Endpoint-controlled
    /// text, so it is redacted with the other free-form fields.
    Endpoint(String),
}

impl ReportTypeOverride {
    /// The exported type name.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Class(class) => class.report_type_name(),
            Self::Endpoint(label) => label,
        }
    }
}

/// The oracle's fixed `RequestSendTimeout` message.
const SEND_TIMEOUT_MESSAGE: &str = "Timed out waiting for request to be sent";

/// A producer-observed response condition, independent of native classification.
///
/// Contains no provider text or response value. JSON kinds other than an
/// integer first choice deliberately have no parser-error variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResponseErrorObservation {
    /// The ordinary Chat parser rejected an integer first choice on a recognized
    /// `chat.completion` or `chat.completion.chunk` object before reading usage.
    ChatFirstChoiceInteger,
    /// At least one raw response arrived, but none produced parsed content.
    NoParsedContentResponses,
}

/// A structured error detail attached to a [`crate::model::exchange::measure::RequestRecord`].
///
/// The trailing `cause`/`cause_chain` fields mirror the oracle's
/// `ErrorDetails.from_exception` shape: an error built by
/// wrapping another carries the wrapped error's text as `cause` and the type
/// names from this error to the root cause as `cause_chain`. They are appended
/// last with serde defaults because the distributed MessagePack encoding is
/// positional.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ErrorDetails {
    /// The failure category.
    pub kind: ErrorKind,
    /// The associated status/pseudo-status code, if any (e.g. 503, 499).
    pub code: Option<u16>,
    /// A human-readable message.
    pub message: String,
    /// The wrapped exception's repr, sanitized and capped at 4096 code points
    /// plus an ellipsis, when explicitly chained. Implicit context contributes
    /// only to `cause_chain`. Direct HTTP/cancellation/send-timeout errors have
    /// neither field. Native-only wrappers retain their Rust type vocabulary.
    /// Redaction intentionally exceeds the oracle (a later addition);
    /// repr form and length cap follow the oracle.
    #[serde(default)]
    pub cause: Option<String>,
    /// Error-type names from this error's type down to the root cause's type.
    ///
    /// Matches the producer's exception chain; its first element is the
    /// actual exception type, which can override the native category name.
    /// AWS's post-construction server-label override does not change the chain.
    #[serde(default)]
    pub cause_chain: Option<Vec<String>>,
    /// Exported `type` override (the oracle's `ErrorDetails.type` is the
    /// exception class name — a [`FailureClass`] — and its HTTP and SageMaker
    /// paths export endpoint-supplied labels instead). `None` exports
    /// [`ErrorKind::report_type_name`]. Appended after `cause_chain` because
    /// the distributed MessagePack encoding is positional.
    #[serde(default)]
    pub report_type_override: Option<ReportTypeOverride>,
    /// Value-free local response observation for explicitly selected artifacts.
    /// Never serialized into raw/native facts or accepted from wire input.
    /// Cross-process selected execution remains unsupported.
    #[serde(skip)]
    pub response_observation: Option<ResponseErrorObservation>,
    /// Which deadline produced this failure, when it is a timeout.
    ///
    /// Local provenance, never serialized and never redacted. Display text is
    /// mutable — secret redaction rewrites `message` — so a consumer cannot
    /// infer the deadline from the diagnostic string. The transport keeps the
    /// read-idle failure's own diagnostic instead of renaming it to the total
    /// deadline's text, and that decision reads this field.
    #[serde(skip)]
    pub timeout_deadline: Option<TimeoutDeadline>,
}

/// The deadline that produced a [`ErrorDetails`] timeout.
///
/// Both variants export as `ErrorKind::Timeout` and the same `TimeoutError()`
/// class; only the diagnostic differs. This enum is the structural
/// discriminator, so redaction of the message cannot change the
/// classification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TimeoutDeadline {
    /// The exchange's absolute total deadline.
    Total,
    /// The read-idle bound: the response head wait or the gap between body
    /// reads.
    ReadIdle,
}

/// Sanitize an exception repr before applying Python's code-point length cap.
fn safe_exception_repr(value: &str) -> String {
    let value = crate::model::exchange::redact::redact_error_detail(value);
    match value.char_indices().nth(4096) {
        Some((end, _)) => format!("{}…", &value[..end]),
        None => value,
    }
}

impl ErrorDetails {
    /// Build an oracle `from_exception`-site projection from actual exception
    /// representations and a producer-resolved chain. `cause_repr` is only an
    /// explicit cause; the chain includes implicit context as well. Callers
    /// must not use this for direct HTTP, cancellation, or send-timeout errors.
    /// Native-only sites name their actual exception vocabulary rather than
    /// fabricating Python-library details unavailable in the native stack.
    /// Callers must sanitize original string arguments with
    /// [`crate::model::exchange::redact::redact_error_detail`] before repr escaping; this method
    /// sanitizes the rendered repr too, but cannot recover original quote or
    /// newline credential boundaries hidden by an earlier escape pass.
    pub fn from_exception_parts(
        kind: ErrorKind,
        exception_type: &str,
        exception_repr: &str,
        cause_repr: Option<&str>,
        cause_chain: Vec<String>,
    ) -> Self {
        // A real exception graph always starts at the represented exception;
        // direct construction is a different API, not inferred from a kind.
        debug_assert_eq!(
            cause_chain.first().map(String::as_str),
            Some(exception_type)
        );
        Self {
            kind,
            code: None,
            message: safe_exception_repr(exception_repr),
            cause: cause_repr.map(safe_exception_repr),
            cause_chain: Some(cause_chain),
            response_observation: None,
            timeout_deadline: None,
            report_type_override: (exception_type != kind.report_type_name())
                .then(|| ReportTypeOverride::Endpoint(exception_type.to_owned())),
        }
    }

    /// A deadline that interrupts an active wait: aiohttp's `TimerContext`
    /// and `asyncio.wait_for` explicitly chain the cancellation they convert.
    /// Empty exception arguments do not imply an absent cause.
    pub fn timeout() -> Self {
        Self::from_exception_parts(
            ErrorKind::Timeout,
            "TimeoutError",
            "TimeoutError()",
            Some("CancelledError()"),
            vec!["TimeoutError".to_owned(), "CancelledError".to_owned()],
        )
    }

    /// A named deadline fired, with the budget that actually elapsed.
    ///
    /// A request can carry several independent deadlines — connect, response
    /// head, body idle, and the whole-request total — and a bare
    /// `TimeoutError()` says nothing about which one ended the attempt. Naming
    /// the phase and its own budget where the timer fires keeps that
    /// information through the transport's error handling instead of letting a
    /// later layer relabel every timeout as the total.
    #[must_use]
    pub fn timeout_after(phase: &str, deadline_ns: i64) -> Self {
        let repr = format!("{phase} timeout after {deadline_ns}ns");
        Self::from_exception_parts(
            ErrorKind::Timeout,
            "TimeoutError",
            &repr,
            Some("CancelledError()"),
            vec!["TimeoutError".to_owned(), "CancelledError".to_owned()],
        )
    }

    /// A deadline already expired before entering a wait. Matches aiohttp's
    /// `TimerContext.assert_timeout` / `__enter__` raising `TimeoutError from
    /// None`: no cancellation was converted, so the exception chain is bare.
    pub fn expired_timeout() -> Self {
        Self::from_exception_parts(
            ErrorKind::Timeout,
            "TimeoutError",
            "TimeoutError()",
            None,
            vec!["TimeoutError".to_owned()],
        )
    }

    /// Safe diagnostic projection for records, artifacts, and user-visible logs.
    /// Retains category/status while sanitizing every free-form string, including
    /// complete URL queries/fragments. Does not enable raw payload capture.
    pub fn into_redacted(mut self) -> Self {
        use crate::model::exchange::redact::redact_error_detail;
        self.message = redact_error_detail(&self.message);
        self.cause = self.cause.map(|value| redact_error_detail(&value));
        self.cause_chain = self.cause_chain.map(|chain| {
            chain
                .into_iter()
                .map(|value| redact_error_detail(&value))
                .collect()
        });
        self.report_type_override = self.report_type_override.map(|value| match value {
            ReportTypeOverride::Endpoint(label) => {
                ReportTypeOverride::Endpoint(redact_error_detail(&label))
            }
            class @ ReportTypeOverride::Class(_) => class,
        });
        self
    }

    /// Remove exact runtime-provenance secrets from every free-form diagnostic field.
    pub fn redact_secrets(
        mut self,
        secrets: &crate::model::exchange::redact::SecretValues,
    ) -> Self {
        self.message = secrets.redact_text(&self.message);
        self.cause = self.cause.map(|value| secrets.redact_text(&value));
        self.cause_chain = self.cause_chain.map(|chain| {
            chain
                .into_iter()
                .map(|value| secrets.redact_text(&value))
                .collect()
        });
        self.report_type_override = self.report_type_override.map(|value| match value {
            ReportTypeOverride::Endpoint(label) => {
                ReportTypeOverride::Endpoint(secrets.redact_text(&label))
            }
            class @ ReportTypeOverride::Class(_) => class,
        });
        self
    }

    /// A non-2xx HTTP error.
    pub fn http(code: u16, message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Http,
            code: Some(code),
            message: message.into(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        }
    }
    /// A non-2xx HTTP error exported under the status line's reason phrase,
    /// as the oracle's `ErrorDetails(type=response.reason)` (an empty phrase
    /// exports an empty type). Retry and suite classification keep using
    /// [`ErrorKind::Http`].
    pub fn http_with_reason(
        code: u16,
        reason: impl Into<String>,
        message: impl Into<String>,
    ) -> Self {
        Self {
            response_observation: None,
            timeout_deadline: None,
            report_type_override: Some(ReportTypeOverride::Endpoint(reason.into())),
            ..Self::http(code, message)
        }
    }
    /// An SSE `event: error` failure with pseudo-status 502.
    ///
    /// The oracle builds this via `from_exception(SSEResponseError(...))`, so
    /// the exported error always carries a one-element `cause_chain` naming
    /// the error type and no `cause` (the exception is raised bare).
    pub fn sse(message: impl Into<String>) -> Self {
        Self::sse_with_code(502, message)
    }
    /// An SSE failure with an explicit pseudo-status code.
    ///
    /// Same exported shape as [`Self::sse`]; the code differs only when a
    /// structured `{"error": ...}` data envelope carried its own HTTP code in
    /// 400..=599 (ai-dynamo/aiperf#1330 semantics — the oracle's
    /// `SSEResponseError(error_code=...)`).
    pub fn sse_with_code(code: u16, message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Sse,
            code: Some(code),
            message: safe_exception_repr(&format!(
                "SSEResponseError({})",
                crate::cpython_compat::repr::python_repr_str(
                    &crate::model::exchange::redact::redact_error_detail(&message.into())
                )
            )),
            cause: None,
            cause_chain: Some(vec![ErrorKind::Sse.report_type_name().to_string()]),
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        }
    }
    /// A post-send cancellation (HTTP 499 Client Closed Request).
    pub fn cancelled(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Cancelled,
            code: Some(499),
            message: message.into(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        }
    }

    /// A send-phase timeout: the request was never fully sent in time.
    ///
    /// Matches the oracle's `ErrorDetails(type="RequestSendTimeout",
    /// message="Timed out waiting for request to be sent", code=0)`.
    pub fn send_timeout() -> Self {
        Self {
            kind: ErrorKind::SendTimeout,
            code: Some(0),
            message: SEND_TIMEOUT_MESSAGE.to_string(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        }
    }

    /// The oracle's uncaught-`TypeError` escape for an SSE structured error
    /// envelope whose error value is too deep to re-serialize
    /// (`orjson.dumps` past 254 levels): `TypeError` repr, null code, and a
    /// one-element cause chain naming the type, as the oracle's
    /// `from_exception` produces for a bare exception.
    pub fn sse_depth_limit(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::SseDepthLimit,
            code: None,
            message: safe_exception_repr(&format!(
                "TypeError({})",
                crate::cpython_compat::repr::python_repr_str(
                    &crate::model::exchange::redact::redact_error_detail(&message.into())
                )
            )),
            cause: None,
            cause_chain: Some(vec![
                ErrorKind::SseDepthLimit.report_type_name().to_string(),
            ]),
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        }
    }

    /// A response body failed to parse (JSON/protobuf decode failure).
    pub fn decode(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Decode,
            code: None,
            message: message.into(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        }
    }

    /// A 2xx exchange that produced no valid inference result: the record-
    /// level classification the oracle derives at records-processing time,
    /// before parsed-record validation. Exports the exception class name as
    /// `type`, its `repr` as the message, and a null code.
    /// `raw_responses` selects the oracle's note: no raw response ever arrived
    /// gets the short `No responses were received` form, while a response
    /// that carried no parsed content gets the longer no-content form and a
    /// typed observation for the explicitly selected AgentX projection.
    /// [`ErrorKind::InvalidInferenceResult`] retains
    /// this producer-owned classification in typed-only suite rows without
    /// trusting free-form type overrides. It is not [`ErrorKind::Decode`]:
    /// the GenAI semantic-convention projection remains `_OTHER`, not `parse_error`.
    pub fn invalid_inference_result(raw_responses: usize) -> Self {
        let (note, response_observation) = if raw_responses == 0 {
            ("No responses were received", None)
        } else {
            (
                "No parsed content responses were received from the \
                 server (only usage/metadata, null data, or [DONE] markers)",
                Some(ResponseErrorObservation::NoParsedContentResponses),
            )
        };
        Self {
            kind: ErrorKind::InvalidInferenceResult,
            code: None,
            message: format!("InvalidInferenceResultError('Invalid inference result: {note}')"),
            cause: None,
            cause_chain: Some(vec![
                ErrorKind::InvalidInferenceResult
                    .report_type_name()
                    .to_owned(),
            ]),
            response_observation,
            timeout_deadline: None,
            report_type_override: None,
        }
    }

    /// A record whose request or response timestamps are outside the valid
    /// monotonic measurement domain.
    pub fn invalid_timestamps(note: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::InvalidInferenceResult,
            code: None,
            message: format!(
                "InvalidInferenceResultError('Invalid inference result: {}')",
                note.into()
            ),
            cause: None,
            cause_chain: Some(vec![
                ErrorKind::InvalidInferenceResult
                    .report_type_name()
                    .to_owned(),
            ]),
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        }
    }

    /// A raw/template content parse miss, with native stage wording rather
    /// than the chat/completions/responses exception representation.
    pub fn content_parse_miss() -> Self {
        Self {
            kind: ErrorKind::InvalidInferenceResult,
            code: None,
            message: "response content parsing produced no supported response content".to_owned(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        }
    }

    /// A generic transport error.
    pub fn other(message: impl Into<String>) -> Self {
        Self {
            kind: ErrorKind::Other,
            code: None,
            message: message.into(),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        }
    }

    /// Attach an explicit native exception cause at a wrapping site. These
    /// native-only seams use repr form and the shared safety/cap contract, but
    /// retain Rust type and display-argument vocabulary (not aiohttp classes).
    /// Already represented SSE/AWS exceptions are not wrapped a second time.
    pub fn caused_by(mut self, cause_type: &'static str, cause: impl std::fmt::Display) -> Self {
        if self.cause_chain.is_none()
            && !matches!(
                self.kind,
                ErrorKind::Http | ErrorKind::Cancelled | ErrorKind::SendTimeout
            )
        {
            self.message = safe_exception_repr(&format!(
                "{}({})",
                self.report_type(),
                crate::cpython_compat::repr::python_repr_str(
                    &crate::model::exchange::redact::redact_error_detail(&self.message)
                )
            ));
        }
        self.cause = Some(safe_exception_repr(&format!(
            "{cause_type}({})",
            crate::cpython_compat::repr::python_repr_str(
                &crate::model::exchange::redact::redact_error_detail(&cause.to_string())
            )
        )));
        self.cause_chain = Some(vec![self.report_type().to_string(), cause_type.to_string()]);
        self
    }

    /// Export this error under `class`'s oracle type name, keeping its kind
    /// (and so its retry and suite classification).
    ///
    /// The oracle's `from_exception` always names the raised class first in
    /// `cause_chain`, so an existing chain is re-headed and an absent one
    /// becomes the one-element chain a bare raise produces.
    pub fn classified(mut self, class: FailureClass) -> Self {
        self.report_type_override = Some(ReportTypeOverride::Class(class));
        let name = class.report_type_name().to_owned();
        match self
            .cause_chain
            .as_mut()
            .and_then(|chain| chain.first_mut())
        {
            Some(head) => *head = name,
            None => self.cause_chain = Some(vec![name]),
        }
        self
    }

    /// Classify when a class is known; otherwise keep the kind's name.
    pub fn classified_as(self, class: Option<FailureClass>) -> Self {
        match class {
            Some(class) => self.classified(class),
            None => self,
        }
    }

    /// The exported `type` name: the override when one is set, otherwise the
    /// kind's canonical name. Grouping and raw-record projections all read
    /// through here so a classified transport failure, an HTTP reason phrase,
    /// or an AWS eventstream label surfaces everywhere the oracle's does.
    pub fn report_type(&self) -> &str {
        self.report_type_override
            .as_ref()
            .map_or_else(|| self.kind.report_type_name(), ReportTypeOverride::as_str)
    }

    /// An AWS eventstream `error`/`exception` frame or framing failure.
    ///
    /// Mirrors the oracle's `ErrorDetails.from_exception(AwsEventStreamError(...))`
    /// plus its client-side `record.error.type = exception_type`: `label` is
    /// the frame's `:exception-type`/`:error-code` (exported as `type`),
    /// falling back to `AwsEventStreamError`. The bare raise gives a
    /// one-element `cause_chain` and no `cause`; a wrapped framing failure
    /// adds the cause through [`Self::caused_by`].
    pub fn aws_eventstream(message: impl Into<String>, label: Option<&str>) -> Self {
        Self {
            kind: ErrorKind::AwsEventStream,
            code: None,
            message: safe_exception_repr(&format!(
                "AwsEventStreamError({})",
                crate::cpython_compat::repr::python_repr_str(
                    &crate::model::exchange::redact::redact_error_detail(&message.into())
                )
            )),
            cause: None,
            cause_chain: Some(vec![
                ErrorKind::AwsEventStream.report_type_name().to_string(),
            ]),
            response_observation: None,
            timeout_deadline: None,
            report_type_override: label
                .filter(|label| !label.is_empty())
                .map(|label| ReportTypeOverride::Endpoint(label.to_owned())),
        }
    }
}

impl From<std::io::Error> for ErrorDetails {
    fn from(e: std::io::Error) -> Self {
        Self {
            kind: ErrorKind::Connect,
            code: None,
            message: format!("{e}"),
            cause: None,
            cause_chain: None,
            response_observation: None,
            timeout_deadline: None,
            report_type_override: None,
        }
    }
}
