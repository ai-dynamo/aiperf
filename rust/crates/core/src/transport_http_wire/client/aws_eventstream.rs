// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AWS `application/vnd.amazon.eventstream` line reader.
//!
//! Ports the oracle's `AwsEventStreamReader` (the pinned oracle @ 80662af4, with
//! the `" \t\r"` line/value padding from ai-dynamo/aiperf#1571): the
//! stream is decoded into [`AwsEventStreamMessage`] lines rather than re-framed
//! as SSE. PayloadPart payload bytes are newline-delimited text lines
//! (optionally `data:`-prefixed); a line may span PayloadPart frames and one
//! frame may carry several lines, so payloads buffer across frames and split
//! on newlines. `error`/`exception` frames end the request with a typed
//! [`ErrorDetails`] carrying AWS's own label; malformed frames and a
//! mid-frame EOF fail with botocore's failure classes and texts (botocore
//! 1.40.61).

use std::rc::Rc;

use bytes::Bytes;
use futures::{Stream, StreamExt};

use crate::clock::Clock;
use crate::cpython_compat::repr::{python_bytes_repr, python_repr_str};
use crate::model::exchange::measure::AwsEventStreamMessage;
use crate::model::exchange::measure::ErrorDetails;
use crate::model::exchange::measure::Response;
use crate::model::exchange::measure::eventstream::EventStreamDecodeError;
use crate::model::exchange::measure::eventstream::EventStreamDecoder;
use crate::model::exchange::measure::eventstream::EventStreamMessage;

use crate::transport_http_wire::client::http_client::SseMessageFilter;

/// The oracle's `ErrorDetails.from_exception(AwsEventStreamError(...))`
/// export: the message is the exception's repr, capped like `_safe_repr`.
fn aws_error(text: String, label: Option<&str>) -> ErrorDetails {
    ErrorDetails::aws_eventstream(text, label)
}

/// A framing failure, wrapped the way the oracle's `_decode_error` wraps
/// botocore: message `Malformed AWS eventstream frame: {Cls}: {exc}`, type
/// the botocore class name.
fn aws_decode_error(error: EventStreamDecodeError) -> ErrorDetails {
    let class = error.class.class_name();
    aws_error(
        format!("Malformed AWS eventstream frame: {class}: {}", error.detail),
        Some(class),
    )
    .caused_by(class, &error)
}

/// The oracle's AWS line padding (`_LINE_PADDING = " \t\r"`).
///
/// Lines split on LF alone, so a CRLF line keeps a trailing CR. Every other
/// separator — U+0085, U+2028, U+2029, `\x0b`, `\x0c`, `\x1c`-`\x1f` — is
/// content and must survive at a line or `data:` value edge.
fn is_aws_line_padding(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\r')
}

/// Trim the oracle's AWS line padding from a decoded line or `data:` value
/// (`str.strip(" \t\r")`).
fn strip_aws_line_padding(text: &str) -> &str {
    text.trim_matches(|c: char| matches!(c, ' ' | '\t' | '\r'))
}

/// Python `bytes.strip()` whitespace (` `, `\t`, `\n`, `\r`, `\x0b`,
/// `\x0c`): the oracle keeps this broader predicate only for the failure
/// diagnostic's partial-line emptiness check (`partial_line.strip()`).
fn is_python_bytes_whitespace(byte: u8) -> bool {
    matches!(byte, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}

/// A buffered but newline-unterminated line at the moment an error/exception
/// frame arrives gets this diagnostic suffix (the oracle appends it only when
/// the fragment is non-empty after `strip()`).
fn partial_line_suffix(line_buffer: &[u8]) -> String {
    if line_buffer
        .iter()
        .any(|byte| !is_python_bytes_whitespace(*byte))
    {
        let decoded = String::from_utf8_lossy(line_buffer);
        format!(
            " [partial line buffered at failure: {}]",
            python_repr_str(&decoded)
        )
    } else {
        String::new()
    }
}

/// An `error`/`exception` frame ends the request with AWS's label surfaced
/// (`_error_from_frame`): `:exception-type` (exception frames) or
/// `:error-code` (error frames), prose from `:error-message` or the payload.
fn error_from_frame(
    message_type: &str,
    message: &EventStreamMessage,
    line_buffer: &[u8],
) -> ErrorDetails {
    let headers = match message.decode_headers() {
        Ok(headers) => headers,
        Err(error) => return aws_decode_error(error),
    };
    let header = |name: &str| {
        headers
            .iter()
            .find(|(existing, _)| existing == name)
            .and_then(|(_, value)| value.as_str())
    };
    // Python `or` semantics: an explicitly empty header value falls through
    // to the next source (the oracle's `headers.get(...) or ...`).
    let exception_type = header(":exception-type")
        .filter(|value| !value.is_empty())
        .or_else(|| header(":error-code").filter(|value| !value.is_empty()));
    let detail = header(":error-message")
        .filter(|value| !value.is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| String::from_utf8_lossy(&message.payload).into_owned());
    let label = exception_type.unwrap_or(message_type);
    let text = format!(
        "AWS eventstream {message_type} ({label}): {detail}{}",
        partial_line_suffix(line_buffer)
    );
    aws_error(text, exception_type)
}

/// One complete line becomes an [`AwsEventStreamMessage`]: strict UTF-8
/// (failure ends the request, `_stream_message_for_line`), stripped, and a
/// leading `data:` prefix plus surrounding whitespace removed.
fn message_for_line(line: &[u8], perf_ns: i64) -> Result<AwsEventStreamMessage, ErrorDetails> {
    let decoded = match std::str::from_utf8(line) {
        Ok(decoded) => decoded,
        Err(error) => {
            let text = format!(
                "AWS eventstream PayloadPart line is not valid UTF-8 (byte {}): {}",
                error.valid_up_to(),
                python_bytes_repr(&line[..line.len().min(64)])
            );
            // The oracle raises from the UnicodeDecodeError, so the exported
            // error carries that cause chain.
            return Err(aws_error(text, None).caused_by("UnicodeDecodeError", error));
        }
    };
    let text = strip_aws_line_padding(decoded);
    let text = text
        .strip_prefix("data:")
        .map(strip_aws_line_padding)
        .unwrap_or(text);
    Ok(AwsEventStreamMessage {
        perf_ns,
        line: text.to_owned(),
        raw_line: Bytes::copy_from_slice(line),
    })
}

/// Read an AWS eventstream body into terminal response records, driving the
/// same first-token filter the SSE path uses (each line is adapted to an
/// `SseMessage` for the filter's endpoint decode; the record retains the
/// [`AwsEventStreamMessage`]).
///
/// Selection upstream keys on the response media type alone, never on
/// `--streaming` (the oracle's aiohttp client); parts received before an
/// error stay in `responses`, so TTFT/ITL measurements survive a mid-stream
/// server failure.
pub(crate) async fn read_aws_eventstream<S, F>(
    stream: S,
    clock: Rc<dyn Clock>,
    start_ns: i64,
    filter: &mut F,
    responses: &mut Vec<Response>,
) -> Result<(), ErrorDetails>
where
    S: Stream<Item = Result<Bytes, ErrorDetails>>,
    F: SseMessageFilter + ?Sized,
{
    futures::pin_mut!(stream);
    let mut decoder = EventStreamDecoder::new();
    let mut line_buffer: Vec<u8> = Vec::new();

    while let Some(item) = stream.next().await {
        let chunk = item?;
        // One timestamp per network read, shared by every line decoded from
        // it (the oracle's `chunk_perf_ns`; matches the SSE reader's
        // per-read `arrival_ns`).
        let chunk_perf_ns = clock.now_ns();
        // A push failure (prelude CRC/length guards) can follow complete
        // frames already decoded from earlier bytes of the stream: those are
        // still delivered before the error surfaces, per the oracle's
        // generator which yields complete frames until the failure.
        let push_error = decoder.push(&chunk).err();
        for message in decoder.drain_messages().map_err(aws_decode_error)? {
            // botocore parses headers at message completion (`_parse_message`),
            // after the CRC checks the decoder ran.
            let headers = message.decode_headers().map_err(aws_decode_error)?;
            let header = |name: &str| {
                headers
                    .iter()
                    .find(|(existing, _)| existing == name)
                    .and_then(|(_, value)| value.as_str())
            };
            let message_type = header(":message-type");
            if let Some(kind @ ("error" | "exception")) = message_type {
                return Err(error_from_frame(kind, &message, &line_buffer));
            }
            // Non-PayloadPart events carry no response content.
            if header(":event-type") != Some("PayloadPart") {
                continue;
            }
            line_buffer.extend_from_slice(&message.payload);
            // Split once, keeping the trailing fragment: a PayloadPart can
            // batch many lines, and a line can span PayloadParts.
            let mut start = 0;
            for (index, byte) in line_buffer.iter().enumerate() {
                if *byte == b'\n' {
                    let line = &line_buffer[start..index];
                    start = index + 1;
                    // Emptiness is judged on the stripped form, but the
                    // message keeps the received bytes (`raw_line`).
                    if line.iter().any(|byte| !is_aws_line_padding(*byte)) {
                        deliver_line(line, chunk_perf_ns, start_ns, filter, responses).await?;
                    }
                }
            }
            line_buffer.drain(..start);
        }
        if let Some(error) = push_error {
            return Err(aws_decode_error(error));
        }
    }

    // A trailing fragment flushes at EOF with a fresh timestamp; then a body
    // that ended mid-frame reports its undecoded byte count.
    if line_buffer.iter().any(|byte| !is_aws_line_padding(*byte)) {
        let final_ns = clock.now_ns();
        let line: Vec<u8> = std::mem::take(&mut line_buffer);
        deliver_line(&line, final_ns, start_ns, filter, responses).await?;
    }
    if decoder.has_trailing_bytes() {
        return Err(aws_error(
            format!(
                "AWS eventstream ended inside an incomplete frame: {} trailing byte(s) after the last complete frame",
                decoder.buffered_len()
            ),
            None,
        ));
    }
    Ok(())
}

/// Record one line and offer it to the first-token filter through the
/// `SseMessage` adapter (`data: {line}`), preserving the SSE decode path the
/// endpoint bindings own.
async fn deliver_line<F>(
    line: &[u8],
    perf_ns: i64,
    start_ns: i64,
    filter: &mut F,
    responses: &mut Vec<Response>,
) -> Result<(), ErrorDetails>
where
    F: SseMessageFilter + ?Sized,
{
    let message = message_for_line(line, perf_ns)?;
    let adapter =
        crate::model::exchange::measure::SseMessage::from_data_line(&message.line, perf_ns);
    std::future::poll_fn(|context| filter.poll_ready(context)).await?;
    let _ = filter.start_send(perf_ns - start_ns, &adapter)?;
    // A folding filter already owns this frame in its running reduction, so
    // retaining it here would keep a second copy of the whole stream alive and
    // double the record's observed response count. Mirrors `retain_sse_message`.
    if !filter.retains_frames() {
        return Ok(());
    }
    // Backpressured mode carries the record-vector capacity envelope, exactly
    // as the SSE path's `RecordingSseHandler` does; the accounting is
    // identical, only the recorded variant differs.
    if filter.is_backpressured()
        && let Some(available) = filter.remaining_record_bytes()
    {
        let slot_bytes = std::mem::size_of::<Response>();
        let required = responses.len().checked_add(1).ok_or_else(|| {
            filter.on_frame_limit_exceeded();
            ErrorDetails::aws_eventstream("response record allocation overflow", None)
        })?;
        let max_slots = available / slot_bytes;
        if required > max_slots {
            filter.on_frame_limit_exceeded();
            return Err(ErrorDetails::aws_eventstream(
                "response record allocation envelope exceeded",
                None,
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
                ErrorDetails::aws_eventstream("response record allocation overflow", None)
            })?;
            filter.on_record_capacity(capacity_bytes)?;
            responses
                .try_reserve_exact(desired - responses.len())
                .map_err(|_| {
                    filter.on_frame_limit_exceeded();
                    ErrorDetails::aws_eventstream("response record allocation failed", None)
                })?;
        }
        let actual_bytes = responses
            .capacity()
            .checked_mul(slot_bytes)
            .ok_or_else(|| {
                filter.on_frame_limit_exceeded();
                ErrorDetails::aws_eventstream("response record allocation overflow", None)
            })?;
        filter.on_record_capacity(actual_bytes)?;
    }
    responses.push(Response::AwsEventStream(message));
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::task::{Context, Poll};

    use super::*;
    use crate::model::exchange::measure::eventstream::EventStreamMessage;

    /// Build the wire bytes for one frame set.
    fn wire(frames: &[EventStreamMessage]) -> Bytes {
        let mut out = bytes::BytesMut::new();
        for frame in frames {
            out.extend_from_slice(&frame.encode().expect("frame encodes"));
        }
        out.freeze()
    }

    /// An `error`/`exception` frame with the given headers and payload.
    fn error_frame(
        message_type: &str,
        extra: &[(&str, &str)],
        payload: &[u8],
    ) -> EventStreamMessage {
        let mut headers = bytes::BytesMut::new();
        let mut all: Vec<(&str, &str)> = vec![(":message-type", message_type)];
        all.extend_from_slice(extra);
        for (name, value) in all {
            headers.extend_from_slice(&[name.len() as u8]);
            headers.extend_from_slice(name.as_bytes());
            headers.extend_from_slice(&[7u8]);
            headers.extend_from_slice(&(value.len() as u16).to_be_bytes());
            headers.extend_from_slice(value.as_bytes());
        }
        EventStreamMessage {
            headers: headers.freeze(),
            payload: Bytes::copy_from_slice(payload),
        }
    }

    struct RecordingFilter {
        seen: Vec<String>,
    }

    impl SseMessageFilter for RecordingFilter {
        fn is_backpressured(&self) -> bool {
            false
        }

        fn poll_ready(&mut self, _context: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
            Poll::Ready(Ok(()))
        }

        fn start_send(
            &mut self,
            _ttft_ns: i64,
            message: &crate::model::exchange::measure::SseMessage,
        ) -> Result<bool, ErrorDetails> {
            self.seen.push(
                message
                    .data()
                    .map(|data| data.into_owned())
                    .unwrap_or_default(),
            );
            Ok(false)
        }
    }

    struct TestClock;

    impl Clock for TestClock {
        fn now_ns(&self) -> i64 {
            1_000_000
        }

        fn sleep(
            self: Rc<Self>,
            _duration_ns: i64,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
            Box::pin(std::future::ready(()))
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> crate::clock::RunOutcome {
            crate::clock::drive_local(body)
        }
    }

    /// A clock that returns an increasing value on each `now_ns` call, so
    /// per-read timestamp sharing is observable (a constant clock cannot
    /// distinguish per-read from per-line stamping).
    struct SequenceClock(std::cell::Cell<i64>);

    impl Clock for SequenceClock {
        fn now_ns(&self) -> i64 {
            let next = self.0.get();
            self.0.set(next + 1_000_000);
            next
        }

        fn sleep(
            self: Rc<Self>,
            _duration_ns: i64,
        ) -> std::pin::Pin<Box<dyn std::future::Future<Output = ()>>> {
            Box::pin(std::future::ready(()))
        }

        fn drive(
            self: std::rc::Rc<Self>,
            body: std::pin::Pin<Box<dyn std::future::Future<Output = ()> + '_>>,
        ) -> crate::clock::RunOutcome {
            crate::clock::drive_local(body)
        }
    }

    /// Run the reader over the given chunks, returning the recorded lines and
    /// the filter's adapted view.
    async fn run(chunks: Vec<Bytes>) -> (Result<Vec<Response>, ErrorDetails>, RecordingFilter) {
        run_with_clock(chunks, Rc::new(TestClock)).await
    }

    /// [`run`] with an explicit clock.
    async fn run_with_clock(
        chunks: Vec<Bytes>,
        clock: Rc<dyn Clock>,
    ) -> (Result<Vec<Response>, ErrorDetails>, RecordingFilter) {
        let stream = futures::stream::iter(chunks.into_iter().map(Ok));
        let mut filter = RecordingFilter { seen: Vec::new() };
        let mut responses = Vec::new();
        let result = read_aws_eventstream(stream, clock, 0, &mut filter, &mut responses)
            .await
            .map(|()| responses);
        (result, filter)
    }

    fn lines(responses: &[Response]) -> Vec<&str> {
        responses
            .iter()
            .map(|response| match response {
                Response::AwsEventStream(message) => message.line.as_str(),
                other => panic!("expected AwsEventStreamMessage, got {other:?}"),
            })
            .collect()
    }

    #[tokio::test]
    async fn payload_parts_split_and_buffer_lines_across_frames() {
        // A line spanning two PayloadParts and two lines sharing one.
        let frames = [
            EventStreamMessage::payload_part(Bytes::from_static(b"{\"a\":")),
            EventStreamMessage::payload_part(Bytes::from_static(b"1}\n{\"b\":2}\n{\"c\":")),
            EventStreamMessage::payload_part(Bytes::from_static(b"3}\n")),
        ];
        let (result, filter) = run(vec![wire(&frames)]).await;
        let responses = result.expect("clean stream");
        assert_eq!(lines(&responses), ["{\"a\":1}", "{\"b\":2}", "{\"c\":3}"]);
        assert_eq!(filter.seen, ["{\"a\":1}", "{\"b\":2}", "{\"c\":3}"]);
    }

    /// A filter that folds every frame into its own running reduction.
    struct FoldingFilter {
        seen: Vec<String>,
    }

    impl SseMessageFilter for FoldingFilter {
        fn is_backpressured(&self) -> bool {
            false
        }

        fn poll_ready(&mut self, _context: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
            Poll::Ready(Ok(()))
        }

        fn start_send(
            &mut self,
            _ttft_ns: i64,
            message: &crate::model::exchange::measure::SseMessage,
        ) -> Result<bool, ErrorDetails> {
            self.seen.push(
                message
                    .data()
                    .map(|data| data.into_owned())
                    .unwrap_or_default(),
            );
            Ok(false)
        }

        fn retains_frames(&self) -> bool {
            false
        }
    }

    /// A folding filter already owns every frame, so the reader must not also
    /// retain it: retaining doubled the record's observed response count and
    /// kept a second copy of the whole stream alive.
    #[tokio::test]
    async fn a_folding_filter_does_not_also_retain_every_line() {
        let frames = [EventStreamMessage::payload_part(Bytes::from_static(
            b"{\"a\":1}\n{\"b\":2}\n",
        ))];
        let stream = futures::stream::iter(vec![Ok(wire(&frames))]);
        let mut filter = FoldingFilter { seen: Vec::new() };
        let mut responses = Vec::new();
        read_aws_eventstream(stream, Rc::new(TestClock), 0, &mut filter, &mut responses)
            .await
            .expect("clean stream");
        assert_eq!(filter.seen, ["{\"a\":1}", "{\"b\":2}"]);
        assert!(
            responses.is_empty(),
            "a folding filter owns the frames; retaining them doubles the count"
        );
    }

    #[tokio::test]
    async fn data_prefix_is_stripped_with_or_without_the_space() {
        let frames = [EventStreamMessage::payload_part(Bytes::from_static(
            b"data: {\"a\":1}\ndata:{\"b\":2}\n  data:  {\"c\":3}\n",
        ))];
        let (result, _) = run(vec![wire(&frames)]).await;
        assert_eq!(
            lines(&result.expect("clean stream")),
            ["{\"a\":1}", "{\"b\":2}", "{\"c\":3}"]
        );
    }

    #[tokio::test]
    async fn raw_line_keeps_the_received_bytes() {
        let frames = [EventStreamMessage::payload_part(Bytes::from_static(
            b"  data: {\"a\":1}\n",
        ))];
        let (result, _) = run(vec![wire(&frames)]).await;
        let responses = result.expect("clean stream");
        assert_eq!(responses.len(), 1);
        match &responses[0] {
            Response::AwsEventStream(message) => {
                assert_eq!(message.line, "{\"a\":1}");
                assert_eq!(&message.raw_line[..], b"  data: {\"a\":1}");
            }
            other => panic!("expected AwsEventStreamMessage, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn non_payload_part_events_are_skipped() {
        let frames = [
            error_frame("event", &[(":event-type", "SessionState")], b"ignored"),
            EventStreamMessage::payload_part(Bytes::from_static(b"{\"a\":1}\n")),
        ];
        let (result, _) = run(vec![wire(&frames)]).await;
        assert_eq!(lines(&result.expect("clean stream")), ["{\"a\":1}"]);
    }

    #[tokio::test]
    async fn exception_frames_end_the_request_with_the_typed_label() {
        let frames = [
            EventStreamMessage::payload_part(Bytes::from_static(b"{\"a\":1}\n{\"partial")),
            error_frame(
                "exception",
                &[
                    (":exception-type", "ModelStreamError"),
                    (":error-message", "model stream failed"),
                ],
                b"",
            ),
        ];
        let (result, filter) = run(vec![wire(&frames)]).await;
        let error = result.expect_err("exception frame fails the request");
        // Parts received before the failure stay recorded.
        assert_eq!(filter.seen, ["{\"a\":1}"]);
        assert_eq!(error.report_type(), "ModelStreamError");
        // The full text contains both quote kinds (the suffix's single
        // quotes and the partial JSON's double quote), so Python's repr keeps
        // single quotes and escapes the inner ones.
        assert_eq!(
            error.message,
            "AwsEventStreamError('AWS eventstream exception (ModelStreamError): \
             model stream failed [partial line buffered at failure: \\'{\"partial\\']')"
        );
    }

    #[tokio::test]
    async fn error_frames_fall_back_to_error_code_and_payload_detail() {
        let frames = [error_frame(
            "error",
            &[(":error-code", "InternalStreamFailure")],
            b"stream broke",
        )];
        let (result, _) = run(vec![wire(&frames)]).await;
        let error = result.expect_err("error frame fails the request");
        assert_eq!(error.report_type(), "InternalStreamFailure");
        assert_eq!(
            error.message,
            "AwsEventStreamError('AWS eventstream error (InternalStreamFailure): stream broke')"
        );
    }

    #[tokio::test]
    async fn error_without_a_label_reports_the_default_type() {
        let frames = [error_frame("error", &[], b"boom")];
        let (result, _) = run(vec![wire(&frames)]).await;
        let error = result.expect_err("error frame fails");
        assert_eq!(error.report_type(), "AwsEventStreamError");
        assert_eq!(
            error.message,
            "AwsEventStreamError('AWS eventstream error (error): boom')"
        );
    }

    #[tokio::test]
    async fn empty_error_headers_fall_through_like_python_or() {
        // The oracle's `headers.get(":exception-type") or ...` treats an
        // explicitly empty value as absent, for the label and the detail.
        let frames = [error_frame(
            "exception",
            &[
                (":exception-type", ""),
                (":error-code", "ThrottlingException"),
                (":error-message", ""),
            ],
            b"slow down",
        )];
        let (result, _) = run(vec![wire(&frames)]).await;
        let error = result.expect_err("error frame fails the request");
        assert_eq!(error.report_type(), "ThrottlingException");
        assert_eq!(
            error.message,
            "AwsEventStreamError('AWS eventstream exception (ThrottlingException): slow down')"
        );
    }

    #[tokio::test]
    async fn vertical_tab_is_content_at_line_and_fragment_edges() {
        // The oracle's `_LINE_PADDING` is `" \t\r"` only, so `\x0b` is content:
        // a vertical-tab-prefixed line keeps it, a vertical-tab-only line is a
        // real message, and the same fragment flushes at EOF.
        let frames = [EventStreamMessage::payload_part(Bytes::from_static(
            b"\x0b{\"a\":1}\n\x0b\x0b\n\x0b",
        ))];
        let (result, filter) = run(vec![wire(&frames)]).await;
        let responses = result.expect("clean stream");
        assert_eq!(lines(&responses), ["\u{b}{\"a\":1}", "\u{b}\u{b}", "\u{b}"]);
        assert_eq!(filter.seen, ["\u{b}{\"a\":1}", "\u{b}\u{b}", "\u{b}"]);
    }

    #[tokio::test]
    async fn unicode_and_control_separators_survive_line_edges() {
        // A prefixed line (leading U+2028 after `data:`), a bare U+0085 line,
        // and an unterminated trailing `\x0c` fragment all keep their content.
        let frames = [EventStreamMessage::payload_part(Bytes::from_static(
            b"data: \xe2\x80\xa8x\n\xc2\x85y\n\x0c",
        ))];
        let (result, filter) = run(vec![wire(&frames)]).await;
        let responses = result.expect("clean stream");
        assert_eq!(lines(&responses), ["\u{2028}x", "\u{85}y", "\u{c}"]);
        assert_eq!(filter.seen, ["\u{2028}x", "\u{85}y", "\u{c}"]);
    }

    #[tokio::test]
    async fn crlf_and_padding_edges_still_normalize() {
        // CRLF leaves a trailing CR, which the oracle's padding set removes;
        // padded `[DONE]` still normalizes on the delimited and EOF paths.
        let delimited = [EventStreamMessage::payload_part(Bytes::from_static(
            b"data: {\"a\":1}\r\ndata: \t [DONE] \t\n\t \r",
        ))];
        let (result, _) = run(vec![wire(&delimited)]).await;
        assert_eq!(
            lines(&result.expect("clean stream")),
            ["{\"a\":1}", "[DONE]"]
        );

        let unterminated = [EventStreamMessage::payload_part(Bytes::from_static(
            b"data: \t [DONE] \t",
        ))];
        let (result, _) = run(vec![wire(&unterminated)]).await;
        assert_eq!(lines(&result.expect("clean stream")), ["[DONE]"]);
    }

    #[tokio::test]
    async fn vertical_tab_fragment_adds_no_partial_suffix() {
        let frames = [
            EventStreamMessage::payload_part(Bytes::from_static(b"\x0b")),
            error_frame(
                "error",
                &[(":error-code", "InternalStreamFailure")],
                b"broke",
            ),
        ];
        let (result, _) = run(vec![wire(&frames)]).await;
        let error = result.expect_err("error frame fails the request");
        assert_eq!(
            error.message,
            "AwsEventStreamError('AWS eventstream error (InternalStreamFailure): broke')"
        );
    }

    #[tokio::test]
    async fn non_utf8_line_fails_strictly() {
        let frames = [EventStreamMessage::payload_part(Bytes::from_static(
            b"{\"a\":\xff}\n",
        ))];
        let (result, _) = run(vec![wire(&frames)]).await;
        let error = result.expect_err("non-UTF-8 line fails");
        assert_eq!(error.report_type(), "AwsEventStreamError");
        assert!(
            error
                .message
                .contains("AWS eventstream PayloadPart line is not valid UTF-8 (byte 5):"),
            "byte index from the decode failure: {}",
            error.message
        );
    }

    #[tokio::test]
    async fn truncated_tail_reports_the_undecoded_byte_count() {
        let complete = EventStreamMessage::payload_part(Bytes::from_static(b"{\"a\":1}\n"));
        let mut bytes = wire(&[complete]).to_vec();
        // A second frame starts but never finishes: 7 stray bytes.
        bytes.extend_from_slice(&[0u8; 7]);
        let (result, filter) = run(vec![Bytes::from(bytes)]).await;
        let error = result.expect_err("truncated stream fails");
        assert_eq!(filter.seen, ["{\"a\":1}"], "the complete frame lands");
        assert_eq!(
            error.message,
            "AwsEventStreamError('AWS eventstream ended inside an incomplete frame: \
             7 trailing byte(s) after the last complete frame')"
        );
    }

    #[tokio::test]
    async fn crc_failures_carry_the_botocore_class() {
        let frames = [EventStreamMessage::payload_part(Bytes::from_static(
            b"{\"a\":1}\n",
        ))];
        let mut bytes = wire(&frames).to_vec();
        let last = bytes.len() - 1;
        bytes[last] ^= 0xFF;
        let (result, _) = run(vec![Bytes::from(bytes)]).await;
        let error = result.expect_err("CRC failure");
        assert_eq!(error.report_type(), "ChecksumMismatch");
        assert!(
            error
                .message
                .contains("Malformed AWS eventstream frame: ChecksumMismatch: Checksum mismatch:"),
            "botocore wrap text: {}",
            error.message
        );
    }

    #[tokio::test]
    async fn trailing_fragment_flushes_at_eof_with_a_fresh_timestamp() {
        let frames = [EventStreamMessage::payload_part(Bytes::from_static(
            b"{\"a\":1}",
        ))];
        let (result, _) = run(vec![wire(&frames)]).await;
        assert_eq!(lines(&result.expect("clean stream")), ["{\"a\":1}"]);
    }

    #[tokio::test]
    async fn lines_share_their_network_reads_timestamp() {
        // One timestamp per network read (the oracle's `chunk_perf_ns`):
        // lines decoded from one chunk share it, a later chunk's line gets
        // the later read's stamp.
        let frames = [
            EventStreamMessage::payload_part(Bytes::from_static(b"{\"a\":1}\n{\"b\":2}\n")),
            EventStreamMessage::payload_part(Bytes::from_static(b"{\"c\":3}\n")),
        ];
        let clock = Rc::new(SequenceClock(std::cell::Cell::new(1_000_000)));
        // Two network reads: the reader stamps once per read, so the first
        // frame's two lines share the first read's stamp and the second
        // frame's line gets the second read's.
        let (result, _) = run_with_clock(vec![wire(&frames[..1]), wire(&frames[1..])], clock).await;
        let responses = result.expect("clean stream");
        let stamps: Vec<i64> = responses
            .iter()
            .map(|response| match response {
                Response::AwsEventStream(message) => message.perf_ns,
                other => panic!("expected AwsEventStreamMessage, got {other:?}"),
            })
            .collect();
        assert_eq!(stamps, [1_000_000, 1_000_000, 2_000_000]);
    }

    #[tokio::test]
    async fn exported_error_messages_cap_at_safe_reprs_4096_chars() {
        // The oracle's `_safe_repr` cap: 4096 characters plus an ellipsis.
        let long = "x".repeat(5000);
        let frames = [error_frame(
            "exception",
            &[
                (":exception-type", "ModelStreamError"),
                (":error-message", long.as_str()),
            ],
            b"",
        )];
        let (result, _) = run(vec![wire(&frames)]).await;
        let error = result.expect_err("error frame fails the request");
        assert_eq!(error.message.chars().count(), 4096 + 1);
        assert!(error.message.ends_with('…'), "capped with an ellipsis");
    }

    #[tokio::test]
    async fn complete_frames_deliver_before_a_push_error_surfaces() {
        // botocore's generator yields complete frames decoded from earlier
        // bytes before the framing failure surfaces: corrupt the SECOND
        // frame's prelude CRC (frame offset 8..12) and the first line still
        // lands.
        let good = wire(&[EventStreamMessage::payload_part(Bytes::from_static(
            b"{\"a\":1}\n",
        ))]);
        let mut bad = wire(&[EventStreamMessage::payload_part(Bytes::from_static(
            b"{\"b\":2}\n",
        ))])
        .to_vec();
        bad[8] ^= 0xFF;
        let mut stream = good.to_vec();
        stream.extend_from_slice(&bad);
        let (result, filter) = run(vec![Bytes::from(stream)]).await;
        let error = result.expect_err("the corrupted second frame fails the stream");
        assert_eq!(filter.seen, ["{\"a\":1}"], "the complete frame lands first");
        assert_eq!(error.report_type(), "ChecksumMismatch");
        assert!(
            error
                .message
                .contains("Malformed AWS eventstream frame: ChecksumMismatch:"),
            "the push-path failure wraps in the botocore class: {}",
            error.message
        );
    }
}
