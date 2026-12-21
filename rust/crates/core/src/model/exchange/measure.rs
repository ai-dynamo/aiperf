// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Boundary-owned transport-neutral measurement vocabulary.
//!
//! These types carry no wire-client state. Every transport and the metrics
//! plane share the same response, record, trace, error, server-sent-event,
//! AWS event-stream, and connection-reuse contracts, so a transport plugin is
//! authored against this module rather than against the runtime.
//!
//! Server-sent-event framing stays byte-oriented until complete lines are
//! available: a UTF-8 code point may span network chunks.

pub mod aws_eventstream;
pub mod error;
pub mod eventstream;
pub mod finish_reason;
pub mod observe;
pub mod record;
pub mod request_trace;
pub mod response;
pub mod reuse;
pub mod rich_trace;
pub mod sse;
pub mod stream_progress;
pub mod trace;

pub use aws_eventstream::AwsEventStreamMessage;
pub use error::{ErrorDetails, ErrorKind, FailureClass, ReportTypeOverride, TimeoutDeadline};
pub use eventstream::{
    EventStreamDecodeError, EventStreamDecoder, EventStreamEncodeError, EventStreamMessage,
};
pub use finish_reason::FinishReason;
pub use observe::{
    CaptureOverflowKind, ChatCapture, CompletionError, DispatchFailure, ModelResponseMetadata,
    TurnDispatchOutcome, TurnResponseObserver,
};
pub use record::RequestRecord;
pub use request_trace::RequestTrace;
pub use response::{BinaryResponse, Response, TextResponse};
pub use reuse::ConnectionReuseStrategy;
pub use rich_trace::RichTraceData;
pub use sse::{
    SseError, SseErrorPolicy, SseField, SseFieldName, SseMessage, strip_sse_message_padding,
};
pub use stream_progress::{STREAM_PROGRESS, StreamProgressCounter};
pub use trace::{TraceData, TraceExport, TraceReference};
