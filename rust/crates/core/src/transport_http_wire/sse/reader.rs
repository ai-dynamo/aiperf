// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Incremental SSE reader: buffers bytes, splits on `\n\n`/`\r\n\r\n` with a
//! 3-byte cross-chunk back-scan, timestamps each message at chunk arrival via
//! the `Clock`, handles JSON continuations, and flushes a trailing message.

use std::borrow::Cow;
use std::rc::Rc;
use std::task::{Context, Poll};

use bytes::Bytes;
use futures::Stream;
use futures::StreamExt;
use futures::future::poll_fn;

use crate::clock::Clock;
use crate::model::exchange::measure::ErrorDetails;
use crate::model::exchange::measure::ErrorKind;
use crate::model::exchange::measure::SseError;
use crate::model::exchange::measure::SseErrorPolicy;
use crate::model::exchange::measure::SseMessage;
use crate::model::exchange::measure::strip_sse_message_padding;

/// Map a classified SSE error to the exported details: the oracle's
/// `SSEResponseError` shapes carry the `Error occurred in SSE response:`
/// prefix and a pseudo-status code; the recursion-limit escape
/// propagates bare like the oracle's uncaught `TypeError` — no prefix, null
/// code.
pub(crate) fn sse_error_details(error: SseError) -> ErrorDetails {
    match error.code {
        Some(code) => ErrorDetails::sse_with_code(
            code,
            format!("Error occurred in SSE response: {}", error.message),
        ),
        None => ErrorDetails::sse_depth_limit(error.message),
    }
}

/// Backpressured consumer for one decoded SSE message.
///
/// The HTTP reader awaits this seam before decoding the next frame, so a slow
/// downstream placement cannot turn one large network chunk into an unbounded
/// queue or a false queue-full transport failure.
pub trait SseMessageHandler {
    /// Notify the consumer before a pre-framing byte limit terminates the stream.
    fn on_frame_limit_exceeded(&mut self) {}

    /// Reserve capacity for the next decoded message.
    fn poll_ready(&mut self, context: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>>;

    /// Consume one message after [`Self::poll_ready`] returned ready.
    fn start_send(&mut self, message: SseMessage) -> Result<(), ErrorDetails>;
}

/// Read `stream` as SSE, invoking `on_message` per parsed message and draining
/// through transport EOF, including after a `[DONE]` sentinel. Returns `Err`
/// (kind `Sse`, or `SseDepthLimit` for the oracle's recursion-limit escape) if the selected `error_policy` classifies a message as an error,
/// or propagates a stream error as `Err`. Classification happens before
/// delivery to the callback; changing it does not change framing or bounds.
///
/// Draining after `[DONE]` makes an HTTP/1 response safe to return to the pool.
pub async fn read_sse<S>(
    stream: S,
    clock: Rc<dyn Clock>,
    error_policy: SseErrorPolicy,
    on_message: impl FnMut(SseMessage),
) -> Result<(), ErrorDetails>
where
    S: Stream<Item = Result<Bytes, ErrorDetails>>,
{
    let mut handler = SynchronousSseMessageHandler(on_message);
    read_sse_with_handler(stream, clock, error_policy, &mut handler).await
}

/// Read `stream` while awaiting an injected message handler after every frame.
pub async fn read_sse_with_handler<S, H>(
    stream: S,
    clock: Rc<dyn Clock>,
    error_policy: SseErrorPolicy,
    handler: &mut H,
) -> Result<(), ErrorDetails>
where
    S: Stream<Item = Result<Bytes, ErrorDetails>>,
    H: SseMessageHandler + ?Sized,
{
    futures::pin_mut!(stream);

    let mut buffer: Vec<u8> = Vec::new();
    let mut consumed: usize = 0;
    let mut search_offset: usize = 0;
    let mut delimiter = SseDelimiter::Unresolved;

    while let Some(item) = stream.next().await {
        let chunk = item?;
        let arrival_ns = clock.now_ns();
        buffer.extend_from_slice(&chunk);

        loop {
            let scan_from = consumed.max(search_offset.saturating_sub(3));
            let found = match delimiter {
                SseDelimiter::Lf => find_subslice(&buffer, b"\n\n", scan_from).map(|i| (i, 2)),
                SseDelimiter::Crlf => {
                    find_subslice(&buffer, b"\r\n\r\n", scan_from).map(|i| (i, 4))
                }
                SseDelimiter::Unresolved => {
                    // Resolve the stream's delimiter exactly as the oracle does:
                    // search `\n\n` first, and only fall back to `\r\n\r\n` when
                    // it is absent. The oracle documents that a server uses one
                    // delimiter style for the whole stream, so this resolution is
                    // constant and is cached for every later frame. Re-probing
                    // `\n\n` on a CRLF stream makes each frame scan the whole
                    // remaining buffer and fails every time, which is quadratic
                    // once chunks coalesce. Mixed-style streams are already
                    // outside the pinned contract.
                    if let Some(i) = find_subslice(&buffer, b"\n\n", scan_from) {
                        delimiter = SseDelimiter::Lf;
                        Some((i, 2))
                    } else if let Some(i) = find_subslice(&buffer, b"\r\n\r\n", scan_from) {
                        delimiter = SseDelimiter::Crlf;
                        Some((i, 4))
                    } else {
                        None
                    }
                }
            };
            let Some((idx, dlen)) = found else {
                search_offset = buffer.len();
                break;
            };

            // `from_utf8_lossy` validates through the `Utf8Chunks` iterator, which
            // is markedly slower than `str::from_utf8`'s validator; at one SSE
            // message per generated token this scan is on the hottest path in the
            // client. Well-formed UTF-8 (every real endpoint, every frame) takes
            // the fast validator and borrows; anything invalid falls back to the
            // identical lossy replacement so behavior is unchanged.
            //
            // The oracle trims the message edge with `bytearray.strip(b" \t\r\n")`
            // *before* decoding, so every other separator (U+0085, U+2028,
            // U+2029, `\x0b`, `\x0c`, `\x1c`-`\x1f`) is data and reaches the
            // parser intact (ai-dynamo/aiperf#1571).
            let slice = strip_sse_message_padding(&buffer[consumed..idx]);
            let raw = match std::str::from_utf8(slice) {
                Ok(valid) => Cow::Borrowed(valid),
                Err(_) => String::from_utf8_lossy(slice),
            };
            consumed = idx + dlen;
            search_offset = consumed;

            if !raw.is_empty() {
                let msg = SseMessage::parse(&raw, arrival_ns);
                if let Some(err) = msg.error_with_policy(error_policy) {
                    return Err(sse_error_details(err));
                }
                poll_fn(|context| handler.poll_ready(context)).await?;
                handler.start_send(msg)?;
            }
        }

        if consumed > 0 {
            buffer.drain(..consumed);
            search_offset = search_offset.saturating_sub(consumed);
            consumed = 0;
        }
    }

    // Flush any trailing delimiter-less message. The oracle strips the raw
    // trailing bytes with `bytearray.strip(b" \t\r\n")` *before* decoding, so a
    // tail of any other separator survives and is delivered as a (possibly
    // zero-packet) message.
    let remaining = strip_sse_message_padding(&buffer[consumed..]);
    let remaining = String::from_utf8_lossy(remaining);
    if !remaining.is_empty() {
        let final_ns = clock.now_ns();
        let msg = SseMessage::parse(&remaining, final_ns);
        if let Some(err) = msg.error_with_policy(error_policy) {
            return Err(sse_error_details(err));
        }
        poll_fn(|context| handler.poll_ready(context)).await?;
        handler.start_send(msg)?;
    }
    Ok(())
}

/// Read an SSE stream while enforcing a raw-frame cap before the reader
/// reserves or decodes a complete message.
///
/// This deliberately has a separate entry point from [`read_sse_with_handler`]
/// because ordinary benchmark responses retain their existing framing
/// behavior. Bounded model-decision responses use this path so a delimiterless
/// frame cannot make the SSE buffer, raw response, or JSON decoder grow beyond
/// its immutable decision-derived allowance.
pub async fn read_sse_with_bounded_frames<S, H>(
    stream: S,
    clock: Rc<dyn Clock>,
    error_policy: SseErrorPolicy,
    max_frame_bytes: usize,
    handler: &mut H,
) -> Result<(), ErrorDetails>
where
    S: Stream<Item = Result<Bytes, ErrorDetails>>,
    H: SseMessageHandler + ?Sized,
{
    if max_frame_bytes == 0 {
        handler.on_frame_limit_exceeded();
        return Err(frame_limit_error(max_frame_bytes));
    }
    let max_buffer_bytes = max_frame_bytes
        .checked_add(4)
        .ok_or_else(|| frame_limit_error(max_frame_bytes))?;
    futures::pin_mut!(stream);

    let mut frame = Vec::new();
    while let Some(item) = stream.next().await {
        let chunk = item?;
        let arrival_ns = clock.now_ns();
        for byte in chunk {
            if frame.len() == max_buffer_bytes {
                handler.on_frame_limit_exceeded();
                return Err(frame_limit_error(max_frame_bytes));
            }
            frame
                .try_reserve(1)
                .map_err(|_| frame_allocation_error(max_frame_bytes))?;
            frame.push(byte);

            // A delimiter may begin at or before the limit and extend past it,
            // so the bytes after `max_frame_bytes` are not necessarily frame
            // content: only the bytes that are not a trailing delimiter prefix
            // count against the bound.
            if frame.len() > max_frame_bytes
                && frame.len() - trailing_delimiter_prefix_len(&frame) > max_frame_bytes
            {
                handler.on_frame_limit_exceeded();
                return Err(frame_limit_error(max_frame_bytes));
            }

            if let Some(delimiter_len) = frame_delimiter_len(&frame) {
                let raw_len = frame.len() - delimiter_len;
                // Complete frames trim like the ordinary reader's complete
                // messages: `b" \t\r\n"` at the byte edge, before decode.
                emit_sse_frame(&frame[..raw_len], arrival_ns, error_policy, handler).await?;
                frame.clear();
            }
        }
    }

    // EOF has the same trailing-message behavior as the ordinary reader: the
    // oracle strips the raw tail with `bytearray.strip(b" \t\r\n")` before
    // decoding. The preflight above has already bounded this frame before this
    // decode.
    if !frame.is_empty() {
        let final_ns = clock.now_ns();
        emit_sse_frame(&frame, final_ns, error_policy, handler).await?;
    }
    Ok(())
}

async fn emit_sse_frame<H>(
    raw: &[u8],
    arrival_ns: i64,
    error_policy: SseErrorPolicy,
    handler: &mut H,
) -> Result<(), ErrorDetails>
where
    H: SseMessageHandler + ?Sized,
{
    // `from_utf8_lossy` validates through the `Utf8Chunks` iterator, which is
    // markedly slower than `str::from_utf8`'s validator; at one SSE message per
    // generated token this scan is on the hottest path in the client. Well-
    // formed UTF-8 takes the fast borrowed path, while invalid input preserves
    // the ordinary reader's lossy replacement behavior.
    let raw = strip_sse_message_padding(raw);
    let raw = match std::str::from_utf8(raw) {
        Ok(valid) => Cow::Borrowed(valid),
        Err(_) => String::from_utf8_lossy(raw),
    };
    if raw.is_empty() {
        return Ok(());
    }
    let message = SseMessage::parse(&raw, arrival_ns);
    if let Some(error) = message.error_with_policy(error_policy) {
        return Err(sse_error_details(error));
    }
    poll_fn(|context| handler.poll_ready(context)).await?;
    handler.start_send(message)
}

fn frame_delimiter_len(frame: &[u8]) -> Option<usize> {
    if frame.ends_with(b"\n\n") {
        Some(2)
    } else if frame.ends_with(b"\r\n\r\n") {
        Some(4)
    } else {
        None
    }
}

/// Length of the longest suffix of `frame` that is a prefix of an SSE
/// delimiter (`\n\n` or `\r\n\r\n`).
///
/// A delimiter may begin at or before the frame limit and extend past it, so
/// the bytes beyond `max_frame_bytes` belong to the delimiter rather than to
/// the frame. Testing the bytes past the limit for being a delimiter prefix is
/// not equivalent: a `\r\n\r\n` delimiter starting one byte before the limit
/// puts `\n\r` at the boundary, which is not itself a prefix of either
/// delimiter, and the frame would be rejected although its content is inside
/// the bound. Measuring the trailing delimiter prefix instead keeps that frame
/// inside the bound it actually satisfies.
fn trailing_delimiter_prefix_len(frame: &[u8]) -> usize {
    const LF_DELIMITER: &[u8] = b"\n\n";
    const CRLF_DELIMITER: &[u8] = b"\r\n\r\n";
    let mut longest = 0;
    for delimiter in [LF_DELIMITER, CRLF_DELIMITER] {
        let max = delimiter.len().min(frame.len());
        for len in (1..=max).rev() {
            if frame.ends_with(&delimiter[..len]) {
                longest = longest.max(len);
                break;
            }
        }
    }
    longest
}

fn frame_limit_error(max_frame_bytes: usize) -> ErrorDetails {
    ErrorDetails {
        kind: ErrorKind::Protocol,
        code: None,
        message: format!("SSE frame exceeds bounded {max_frame_bytes}-byte SSE frame limit"),
        cause: None,
        cause_chain: None,
        response_observation: None,
        timeout_deadline: None,
        report_type_override: None,
    }
}

fn frame_allocation_error(max_frame_bytes: usize) -> ErrorDetails {
    ErrorDetails {
        kind: ErrorKind::Other,
        code: None,
        message: format!("unable to reserve the bounded {max_frame_bytes}-byte SSE frame buffer"),
        cause: None,
        cause_chain: None,
        response_observation: None,
        timeout_deadline: None,
        report_type_override: None,
    }
}

struct SynchronousSseMessageHandler<F>(F);

impl<F> SseMessageHandler for SynchronousSseMessageHandler<F>
where
    F: FnMut(SseMessage),
{
    fn poll_ready(&mut self, _context: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
        Poll::Ready(Ok(()))
    }

    fn start_send(&mut self, message: SseMessage) -> Result<(), ErrorDetails> {
        (self.0)(message);
        Ok(())
    }
}

/// The blank-line delimiter that terminates an SSE message.
///
/// The oracle resolves the style per frame by searching `\n\n` first and only
/// falling back to `\r\n\r\n` when it is absent, and documents that a server
/// uses one delimiter style for the whole stream. [`Self::Unresolved`] performs
/// that exact resolution once; the resolved variant then drives every later
/// frame. This is behaviour-identical for any single-style stream and removes
/// the failed `\n\n` probe a CRLF stream would otherwise pay on every frame.
#[derive(Clone, Copy)]
enum SseDelimiter {
    /// Not yet resolved: the next search applies the oracle's `\n\n`-first rule.
    Unresolved,
    /// Messages end at `\n\n`.
    Lf,
    /// Messages end at `\r\n\r\n`.
    Crlf,
}

/// First index >= `from` where `needle` occurs in `haystack`.
///
/// `memmem` (SIMD-backed) replaces a naive `windows().position()`, which is on
/// the per-token hot path: it runs once per frame for the resolved delimiter and
/// must not rescan bytes it has already rejected.
fn find_subslice(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if from >= haystack.len() || needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    memchr::memmem::find(&haystack[from..], needle).map(|position| position + from)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::clock::SimClock;
    use bytes::Bytes;
    use futures::stream;
    use std::cell::Cell;
    use std::rc::Rc;

    fn collect(chunks: Vec<&'static str>) -> Vec<crate::model::exchange::measure::SseMessage> {
        let clock: Rc<dyn crate::clock::Clock> = Rc::new(SimClock::new());
        let s = stream::iter(chunks.into_iter().map(|c| Ok(Bytes::from(c))));
        let mut msgs = Vec::new();
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let local = tokio::task::LocalSet::new();
        local.block_on(&rt, async {
            read_sse(
                s,
                clock,
                crate::model::exchange::measure::SseErrorPolicy::StructuredEnvelopes,
                |m| msgs.push(m),
            )
            .await
            .unwrap();
        });
        msgs
    }

    fn collect_with_policy(
        chunks: Vec<&'static str>,
        policy: SseErrorPolicy,
        mode: &str,
    ) -> (Vec<SseMessage>, Result<(), ErrorDetails>) {
        let clock = Rc::new(SimClock::new());
        let source_clock = clock.clone();
        let source = stream::iter(chunks.into_iter().enumerate().map(move |(index, chunk)| {
            source_clock.advance_to((index as i64 + 1) * 10);
            Ok(Bytes::from(chunk))
        }));
        let mut messages = Vec::new();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let local = tokio::task::LocalSet::new();
        let result = local.block_on(&runtime, async {
            if mode == "callback" {
                read_sse(source, clock, policy, |message| messages.push(message)).await
            } else {
                let mut handler = SynchronousSseMessageHandler(|message| messages.push(message));
                match mode {
                    "handler" => read_sse_with_handler(source, clock, policy, &mut handler).await,
                    "bounded" => {
                        read_sse_with_bounded_frames(source, clock, policy, 128, &mut handler).await
                    }
                    _ => panic!("unexpected test case"),
                }
            }
        });
        (messages, result)
    }

    #[test]
    fn frame_observation_preserves_chunk_time_despite_consumer_work() {
        for bounded in [false, true] {
            let clock = Rc::new(SimClock::new());
            let source_clock = clock.clone();
            let source = stream::iter(
                [
                    "data: first\n\ndata: split",
                    "\n\ndata: coalesced\n\ndata: tail",
                ]
                .into_iter()
                .enumerate()
                .map(move |(index, chunk)| {
                    source_clock.advance_to((index as i64 + 1) * 100);
                    Ok(Bytes::from(chunk))
                }),
            );
            let consumer_clock = clock.clone();
            let mut messages = Vec::new();
            let mut handler = SynchronousSseMessageHandler(|message| {
                messages.push(message);
                // Consumer work must not manufacture gaps within buffered data.
                consumer_clock.advance_to(consumer_clock.now_ns() + 10);
            });
            let runtime = tokio::runtime::Builder::new_current_thread()
                .build()
                .unwrap();
            runtime
                .block_on(async {
                    if bounded {
                        read_sse_with_bounded_frames(
                            source,
                            clock,
                            SseErrorPolicy::NamedEventsOnly,
                            128,
                            &mut handler,
                        )
                        .await
                    } else {
                        read_sse_with_handler(
                            source,
                            clock,
                            SseErrorPolicy::NamedEventsOnly,
                            &mut handler,
                        )
                        .await
                    }
                })
                .unwrap();
            assert_eq!(
                messages
                    .iter()
                    .map(|message| message.perf_ns)
                    .collect::<Vec<_>>(),
                [100, 200, 200, 220],
                "bounded={bounded}"
            );
        }
    }

    #[test]
    fn named_event_policy_delivers_error_envelopes_and_later_frames() {
        for (chunks, expected_count) in [
            (
                vec!["data: {\"error\":\"bad\"}\n\ndata: later\n\ndata: [DONE]\n\ndata: post\n\n"],
                4,
            ),
            (
                vec![
                    "data: {\"er",
                    "ror\":\"bad\"}\n",
                    "\ndata: later\n\n",
                    "data: [DONE]\n\n",
                    "data: post\n\n",
                ],
                4,
            ),
            (vec!["data: {\"error\":\"bad\"}"], 1),
        ] {
            for mode in ["callback", "handler", "bounded"] {
                let (native, result) =
                    collect_with_policy(chunks.clone(), SseErrorPolicy::StructuredEnvelopes, mode);
                assert!(native.is_empty(), "{mode}");
                assert_eq!(result.unwrap_err().code, Some(502));
                let last_ns = chunks.len() as i64 * 10;
                let (reference, result) =
                    collect_with_policy(chunks.clone(), SseErrorPolicy::NamedEventsOnly, mode);
                result.unwrap();
                assert_eq!(reference.len(), expected_count, "{mode}");
                assert_eq!(reference.last().unwrap().perf_ns, last_ns, "{mode}");
                if expected_count == 4 {
                    assert!(reference[2].is_done(), "{mode}");
                    assert_eq!(reference[3].data().as_deref(), Some("post"), "{mode}");
                }
            }
        }
    }

    #[test]
    fn named_event_policy_still_stops_before_a_named_error() {
        for mode in ["callback", "handler", "bounded"] {
            for tail in ["\n\ndata: never\n\n", ""] {
                let wire = format!(
                    "data: {{\"error\":\"admitted\"}}\n\ndata: content\n\nevent: error\n: stop{tail}"
                );
                let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
                let source = stream::iter([Ok(Bytes::from(wire))]);
                let mut messages = Vec::new();
                let mut handler = SynchronousSseMessageHandler(|message| messages.push(message));
                let runtime = tokio::runtime::Builder::new_current_thread()
                    .build()
                    .unwrap();
                let local = tokio::task::LocalSet::new();
                let error = local
                    .block_on(&runtime, async {
                        match mode {
                            "callback" => {
                                read_sse(
                                    source,
                                    clock,
                                    SseErrorPolicy::NamedEventsOnly,
                                    |message| handler.start_send(message).unwrap(),
                                )
                                .await
                            }
                            "handler" => {
                                read_sse_with_handler(
                                    source,
                                    clock,
                                    SseErrorPolicy::NamedEventsOnly,
                                    &mut handler,
                                )
                                .await
                            }
                            "bounded" => {
                                read_sse_with_bounded_frames(
                                    source,
                                    clock,
                                    SseErrorPolicy::NamedEventsOnly,
                                    128,
                                    &mut handler,
                                )
                                .await
                            }
                            _ => panic!("unexpected test case"),
                        }
                    })
                    .unwrap_err();
                assert_eq!(messages.len(), 2, "{mode}");
                assert_eq!(error.code, Some(502));
                assert_eq!(error.kind, ErrorKind::Sse);
                assert_eq!(
                    error.message,
                    "SSEResponseError('Error occurred in SSE response: stop')"
                );
                assert_eq!(error.cause_chain, Some(vec!["SSEResponseError".into()]));
            }
        }
    }

    #[test]
    fn parses_two_messages_split_by_blank_line() {
        let msgs = collect(vec!["data: a\n\ndata: b\n\n"]);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].data().as_deref(), Some("a"));
        assert_eq!(msgs[1].data().as_deref(), Some("b"));
    }

    #[test]
    fn delimiter_split_across_chunks() {
        let msgs = collect(vec!["data: a\n", "\ndata: b\n\n"]);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].data().as_deref(), Some("a"));
    }

    #[test]
    fn crlf_delimiter() {
        let msgs = collect(vec!["data: a\r\n\r\n"]);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].data().as_deref(), Some("a"));
    }

    #[test]
    fn crlf_coalesced_frames_are_all_delivered() {
        // A CRLF stream must not pay a failed `\n\n` probe per frame, and every
        // coalesced frame must still be framed.
        let msgs = collect(vec!["data: a\r\n\r\ndata: b\r\n\r\ndata: c\r\n\r\n"]);
        assert_eq!(msgs.len(), 3);
        assert_eq!(
            msgs.iter()
                .map(|m| m.data().unwrap_or_default())
                .collect::<Vec<_>>(),
            ["a", "b", "c"]
        );
    }

    #[test]
    fn crlf_delimiter_choice_survives_chunk_splits() {
        let msgs = collect(vec!["data: a\r", "\n\r", "\n", "data: b\r\n\r\n"]);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].data().as_deref(), Some("a"));
        assert_eq!(msgs[1].data().as_deref(), Some("b"));
    }

    #[test]
    fn lf_stream_with_crlf_inside_a_message_is_not_split() {
        // The oracle resolves `\n\n` first, so a stream that carries a
        // `\r\n\r\n` *inside* a message is LF-framed and must stay one message.
        // Caching the resolved delimiter must not start splitting on `\r\n\r\n`.
        let msgs = collect(vec!["data: a\r\n\r\nb\n\n"]);
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0].data().as_deref(), Some("a"));
    }

    #[test]
    fn crlf_stream_with_crlf_inside_a_message_frames_each_message() {
        // The regression that a naive "first newline decides" rule would break:
        // the first newline is preceded by `\r`, but the framing delimiter is
        // `\n\n`, so the stream is LF-framed and must yield two messages.
        let msgs = collect(vec!["data: a\r\ndata: b\n\ndata: c\n\n"]);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0].data().as_deref(), Some("a\nb"));
        assert_eq!(msgs[1].data().as_deref(), Some("c"));
    }

    #[test]
    fn trailing_message_without_final_delimiter_is_flushed() {
        let msgs = collect(vec!["data: a\n\ndata: b"]);
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[1].data().as_deref(), Some("b"));
    }

    #[test]
    fn unicode_separator_message_edges_are_data() {
        // The oracle trims a message edge with `b" \t\r\n"` only, so a
        // U+2028-only message is delivered as a U+2028-named field instead of
        // being skipped (ai-dynamo/aiperf#1571).
        for mode in ["callback", "bounded"] {
            let (messages, result) = collect_with_policy(
                vec!["data: a\n\n\u{2028}\n\n"],
                SseErrorPolicy::NamedEventsOnly,
                mode,
            );
            result.unwrap();
            assert_eq!(messages.len(), 2, "{mode}");
            assert_eq!(
                messages[1].packets[0].name,
                crate::model::exchange::measure::SseFieldName::Other("\u{2028}".to_owned()),
                "{mode}"
            );
            assert_eq!(messages[1].packets[0].value, None, "{mode}");
        }
    }

    #[test]
    fn trailing_flush_keeps_a_vertical_tab_tail() {
        // The delimiter-less flush strips `b" \t\r\n"` before decoding, so a
        // `\x0b` tail survives as a zero-value field (ai-dynamo/aiperf#1571).
        for mode in ["callback", "bounded"] {
            let (messages, result) = collect_with_policy(
                vec!["data: a\n\n\u{b}"],
                SseErrorPolicy::NamedEventsOnly,
                mode,
            );
            result.unwrap();
            assert_eq!(messages.len(), 2, "{mode}");
            assert_eq!(
                messages[1].packets[0].name,
                crate::model::exchange::measure::SseFieldName::Other("\u{b}".to_owned()),
                "{mode}"
            );
        }
    }

    #[test]
    fn done_is_delivered_without_abandoning_the_response_body() {
        let msgs = collect(vec!["data: a\n\ndata: [DONE]\n\ndata: c\n\n"]);
        assert_eq!(msgs.len(), 3);
        assert!(msgs[1].is_done());
        assert_eq!(msgs[2].data().as_deref(), Some("c"));
    }

    #[test]
    fn bounded_reader_rejects_a_delimiterless_frame_before_decoding_or_another_read() {
        let reads = Rc::new(Cell::new(0_usize));
        let source_reads = reads.clone();
        let stream = stream::unfold(0_usize, move |index| {
            let reads = source_reads.clone();
            async move {
                let chunk = match index {
                    0 => Bytes::from_static(b"data: 12"),
                    1 => Bytes::from_static(b"3"),
                    2 => Bytes::from_static(b"unread\n\n"),
                    _ => return None,
                };
                reads.set(reads.get() + 1);
                Some((Ok(chunk), index + 1))
            }
        });
        let clock: Rc<dyn crate::clock::Clock> = Rc::new(SimClock::new());
        struct LimitHandler {
            limit_seen: bool,
            messages: Vec<SseMessage>,
        }
        impl SseMessageHandler for LimitHandler {
            fn on_frame_limit_exceeded(&mut self) {
                self.limit_seen = true;
            }
            fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), ErrorDetails>> {
                Poll::Ready(Ok(()))
            }
            fn start_send(&mut self, message: SseMessage) -> Result<(), ErrorDetails> {
                self.messages.push(message);
                Ok(())
            }
        }
        let mut handler = LimitHandler {
            limit_seen: false,
            messages: Vec::new(),
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let local = tokio::task::LocalSet::new();
        let error = local.block_on(&runtime, async {
            read_sse_with_bounded_frames(
                stream,
                clock,
                crate::model::exchange::measure::SseErrorPolicy::StructuredEnvelopes,
                8,
                &mut handler,
            )
            .await
            .unwrap_err()
        });

        assert_eq!(
            error.kind,
            crate::model::exchange::measure::ErrorKind::Protocol
        );
        assert!(error.message.contains("bounded 8-byte SSE frame limit"));
        assert_eq!(reads.get(), 2, "the reader must abort before another read");
        assert!(handler.limit_seen);
        assert!(
            handler.messages.is_empty(),
            "no decoded frame reaches the handler"
        );
    }

    #[test]
    fn bounded_reader_accepts_an_escaped_json_frame_at_the_exact_limit() {
        let raw = Bytes::from_static(b"data: {\"content\":\"\\u20ac\"}\n\n");
        let exact_limit = raw.len() - 2;
        let stream = stream::iter(std::iter::once(Ok(raw)));
        let clock: Rc<dyn crate::clock::Clock> = Rc::new(SimClock::new());
        let mut messages = Vec::new();
        let mut handler = SynchronousSseMessageHandler(|message| messages.push(message));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let local = tokio::task::LocalSet::new();
        local.block_on(&runtime, async {
            read_sse_with_bounded_frames(
                stream,
                clock,
                crate::model::exchange::measure::SseErrorPolicy::StructuredEnvelopes,
                exact_limit,
                &mut handler,
            )
            .await
            .unwrap();
        });

        assert_eq!(messages.len(), 1);
        assert_eq!(
            messages[0].data().as_deref(),
            Some("{\"content\":\"\\u20ac\"}")
        );
    }

    /// Run the bounded reader over `chunks` with an explicit frame limit.
    fn collect_bounded(
        chunks: Vec<String>,
        max_frame_bytes: usize,
    ) -> (Vec<SseMessage>, Result<(), ErrorDetails>) {
        let clock: Rc<dyn Clock> = Rc::new(SimClock::new());
        let source = stream::iter(chunks.into_iter().map(|chunk| Ok(Bytes::from(chunk))));
        let mut messages = Vec::new();
        let mut handler = SynchronousSseMessageHandler(|message| messages.push(message));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let local = tokio::task::LocalSet::new();
        let result = local.block_on(&runtime, async {
            read_sse_with_bounded_frames(
                source,
                clock,
                SseErrorPolicy::StructuredEnvelopes,
                max_frame_bytes,
                &mut handler,
            )
            .await
        });
        (messages, result)
    }

    /// A delimiter may begin at or before the frame limit and extend past it:
    /// the bytes beyond `max_frame_bytes` belong to the delimiter, not to the
    /// frame. A `\r\n\r\n` delimiter starting one byte before the limit puts
    /// `\n\r` at the boundary, which is not itself a delimiter prefix, so a
    /// prefix test on the bytes past the limit rejects a frame that is inside
    /// the bound it actually satisfies.
    #[test]
    fn bounded_reader_accepts_a_delimiter_that_begins_before_the_frame_limit() {
        const LIMIT: usize = 8;
        for delimiter in ["\n\n", "\r\n\r\n"] {
            for content_len in 0..=LIMIT {
                let content = "d".repeat(content_len);
                let wire = format!("{content}{delimiter}");
                let (messages, result) = collect_bounded(vec![wire.clone()], LIMIT);
                result.unwrap_or_else(|error| {
                    panic!(
                        "delimiter={delimiter:?} content_len={content_len} \
                         wire={wire:?}: {error:?}"
                    )
                });
                if content_len == 0 {
                    assert!(
                        messages.is_empty(),
                        "delimiter={delimiter:?}: an empty frame is skipped"
                    );
                    continue;
                }
                assert_eq!(
                    messages.len(),
                    1,
                    "delimiter={delimiter:?} content_len={content_len} wire={wire:?}"
                );
                assert_eq!(
                    messages[0].packets[0].name,
                    crate::model::exchange::measure::SseFieldName::Other(content),
                    "delimiter={delimiter:?} content_len={content_len}"
                );
            }
        }
    }

    /// The same boundary reached across a chunk split, so the delimiter's
    /// first bytes land in one read and the rest in the next.
    #[test]
    fn bounded_reader_accepts_a_split_delimiter_that_begins_before_the_frame_limit() {
        const LIMIT: usize = 9;
        for (first, second) in [("data: ab\r\n", "\r\n"), ("data: ab\n", "\n")] {
            let (messages, result) =
                collect_bounded(vec![first.to_owned(), second.to_owned()], LIMIT);
            result.unwrap_or_else(|error| panic!("{first:?}+{second:?}: {error:?}"));
            assert_eq!(messages.len(), 1, "{first:?}+{second:?}");
            assert_eq!(
                messages[0].data().as_deref(),
                Some("ab"),
                "{first:?}+{second:?}"
            );
        }
    }

    /// The bound still holds: a frame whose content is past the limit is still
    /// rejected, including when its last byte is a delimiter prefix.
    #[test]
    fn bounded_reader_still_rejects_a_frame_past_the_limit() {
        const LIMIT: usize = 8;
        for delimiter in ["\n\n", "\r\n\r\n"] {
            for content in [
                "d".repeat(LIMIT + 1),
                "d".repeat(LIMIT + 2),
                format!("{}\r", "d".repeat(LIMIT)),
            ] {
                let wire = format!("{content}{delimiter}");
                let (messages, result) = collect_bounded(vec![wire.clone()], LIMIT);
                let error = match result {
                    Ok(()) => {
                        panic!("delimiter={delimiter:?} wire={wire:?} must exceed the limit")
                    }
                    Err(error) => error,
                };
                assert!(
                    error.message.contains("bounded 8-byte SSE frame limit"),
                    "delimiter={delimiter:?} wire={wire:?}: {}",
                    error.message
                );
                assert!(messages.is_empty(), "delimiter={delimiter:?} wire={wire:?}");
            }
        }
    }

    #[test]
    fn bounded_reader_accepts_utf8_split_across_chunks_at_the_exact_limit() {
        let chunks = [
            Bytes::from_static(b"data: \xe2"),
            Bytes::from_static(b"\x82\xac\n\n"),
        ];
        let exact_limit = chunks.iter().map(Bytes::len).sum::<usize>() - 2;
        let stream = stream::iter(chunks.into_iter().map(Ok));
        let clock: Rc<dyn crate::clock::Clock> = Rc::new(SimClock::new());
        let mut messages = Vec::new();
        let mut handler = SynchronousSseMessageHandler(|message| messages.push(message));
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let local = tokio::task::LocalSet::new();
        local.block_on(&runtime, async {
            read_sse_with_bounded_frames(
                stream,
                clock,
                crate::model::exchange::measure::SseErrorPolicy::StructuredEnvelopes,
                exact_limit,
                &mut handler,
            )
            .await
            .unwrap();
        });

        assert_eq!(messages.len(), 1);
        assert_eq!(messages[0].data().as_deref(), Some("€"));
    }
}
