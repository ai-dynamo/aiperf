// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bridges Ollama-style newline-delimited JSON (NDJSON) streaming into the
//! shared `SseMessage` shape every downstream reducer already consumes.

use std::borrow::Cow;
use std::rc::Rc;

use bytes::Bytes;
use futures::Stream;
use futures::StreamExt;

use crate::clock::Clock;
use crate::model::exchange::measure::ErrorDetails;
use crate::model::exchange::measure::SseErrorPolicy;
use crate::model::exchange::measure::SseMessage;

use crate::transport_http_wire::sse::reader::{SseMessageHandler, sse_error_details};

/// Read `stream` as NDJSON, invoking `on_message` once per complete line with
/// a synthesized single-field [`SseMessage`] (`data` = the line's raw JSON
/// text). Propagates a stream error as `Err`; a trailing line with no
/// terminating `\n` is flushed at end-of-stream, mirroring `read_sse`'s
/// same EOF-flush behavior for a response that closes without a final
/// delimiter.
///
/// A line the selected `error_policy` classifies as a request-failing error
/// (Ollama's mid-stream `{"error": ...}` object, which it writes as a final
/// NDJSON line once the 200 response head is already sent) ends the stream
/// with `Err`, exactly as the SSE reader classifies its own `data:` error
/// envelope.
///
/// **No production caller.** Live NDJSON dispatch goes through
/// [`read_ndjson_as_sse_with_handler`]; this convenience wrapper is exercised
/// only by its unit tests.
pub async fn read_ndjson_as_sse<S>(
    stream: S,
    clock: Rc<dyn Clock>,
    error_policy: SseErrorPolicy,
    on_message: impl FnMut(SseMessage),
) -> Result<(), ErrorDetails>
where
    S: Stream<Item = Result<Bytes, ErrorDetails>>,
{
    let mut handler = SynchronousNdjsonMessageHandler(on_message);
    read_ndjson_as_sse_with_handler(stream, clock, error_policy, &mut handler).await
}

/// Read `stream` while awaiting an injected message handler after every line.
///
/// A line classified by `error_policy` aborts before delivery to the handler.
/// This production reader has no per-line cap. The caller's optional response
/// body limit (default absent) is the only byte bound; an unterminated line can
/// therefore continue growing until cancellation or timeout. No bounded NDJSON
/// dispatch is currently implemented.
pub async fn read_ndjson_as_sse_with_handler<S, H>(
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
    // Bytes before this offset hold no newline past `consumed`, so a line
    // split across many chunks is scanned once rather than from its start
    // after every chunk (the SSE reader keeps the same offset).
    let mut searched: usize = 0;

    while let Some(item) = stream.next().await {
        let chunk = item?;
        // Live NDJSON delivery is real response progress: a long Ollama
        // generation completes nothing for minutes while it streams, so the
        // stall watchdog must see these chunks. This is the native-only
        // counterpart to the oracle's SSE/AWS counter, not a claim that the
        // oracle counts NDJSON.
        crate::model::exchange::measure::STREAM_PROGRESS.note_chunk();
        let arrival_ns = clock.now_ns();
        buffer.extend_from_slice(&chunk);

        while let Some(newline_at) = find_byte(&buffer[searched..], b'\n') {
            let line_end = searched + newline_at;
            emit_line(
                &buffer[consumed..line_end],
                arrival_ns,
                error_policy,
                handler,
            )
            .await?;
            consumed = line_end + 1;
            searched = consumed;
        }
        // Drain fully-consumed bytes after every chunk, exactly like
        // `read_sse_with_handler`'s own `buffer.drain(..consumed)` call after
        // its inner scan loop. Without this the buffer grows for the life of
        // the connection -- at one NDJSON line per generated token (Ollama's
        // primary shape), a long response would hold its entire
        // multi-thousand-token history in memory for no reason.
        if consumed > 0 {
            buffer.drain(..consumed);
            consumed = 0;
        }
        // Every byte still buffered has been searched for a newline.
        searched = buffer.len();
    }

    if !buffer.is_empty() {
        let final_ns = clock.now_ns();
        emit_line(&buffer, final_ns, error_policy, handler).await?;
    }

    Ok(())
}

async fn emit_line<H>(
    raw: &[u8],
    perf_ns_source_ns: i64,
    error_policy: SseErrorPolicy,
    handler: &mut H,
) -> Result<(), ErrorDetails>
where
    H: SseMessageHandler + ?Sized,
{
    // `from_utf8_lossy` validates through the slower `Utf8Chunks` iterator; at
    // one NDJSON line per generated token (Ollama's primary shape) this is on
    // the hottest path in the client, mirroring `sse/reader.rs`'s same
    // fast-path/lossy-fallback split for the identical reason.
    let text = match std::str::from_utf8(raw) {
        Ok(valid) => Cow::Borrowed(valid),
        Err(_) => String::from_utf8_lossy(raw),
    };
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(());
    }
    let message = SseMessage::from_data_line(trimmed, perf_ns_source_ns);
    // Ollama writes `{"error": ...}` as an ordinary NDJSON line once the 200
    // response head is already sent (`server/routes.go` `streamResponse`), so a
    // mid-generation failure arrives as a data line rather than a transport
    // error. Classify it through the same envelope policy the SSE reader uses,
    // or the frame is silently dropped and the failed request is reported as a
    // successful empty completion.
    if let Some(error) = message.error_with_policy(error_policy) {
        return Err(sse_error_details(error));
    }
    std::future::poll_fn(|cx| handler.poll_ready(cx)).await?;
    handler.start_send(message)
}

fn find_byte(haystack: &[u8], needle: u8) -> Option<usize> {
    let found = haystack.iter().position(|&b| b == needle);
    #[cfg(test)]
    SCANNED_BYTES.with(|scanned| {
        scanned.set(scanned.get() + found.map_or(haystack.len(), |at| at + 1));
    });
    found
}

#[cfg(test)]
thread_local! {
    /// Bytes handed to the newline search on this thread.
    static SCANNED_BYTES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

struct SynchronousNdjsonMessageHandler<F>(F);

impl<F> SseMessageHandler for SynchronousNdjsonMessageHandler<F>
where
    F: FnMut(SseMessage),
{
    fn poll_ready(
        &mut self,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Result<(), ErrorDetails>> {
        std::task::Poll::Ready(Ok(()))
    }

    fn start_send(&mut self, message: SseMessage) -> Result<(), ErrorDetails> {
        (self.0)(message);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use std::rc::Rc;

    use crate::clock::Clock;
    use crate::clock::SimClock;
    use crate::model::exchange::measure::ErrorKind;
    use crate::model::exchange::measure::SseErrorPolicy;
    use crate::model::exchange::measure::SseMessage;
    use bytes::Bytes;
    use futures::stream;

    use super::read_ndjson_as_sse;

    fn clock() -> Rc<dyn Clock> {
        Rc::new(SimClock::new())
    }

    #[tokio::test]
    async fn delivered_chunks_count_as_stream_progress() {
        // The counter is process-wide, so assert the advance rather than an
        // absolute value: a parallel test may also be streaming.
        let before = crate::model::exchange::measure::STREAM_PROGRESS.received();
        let s = stream::iter(vec![
            Ok(Bytes::from_static(b"{\"a\":1}\n")),
            Ok(Bytes::from_static(b"{\"a\":2}\n")),
        ]);
        read_ndjson_as_sse(
            s,
            clock(),
            SseErrorPolicy::StructuredEnvelopes,
            |_m: SseMessage| {},
        )
        .await
        .unwrap();
        let after = crate::model::exchange::measure::STREAM_PROGRESS.received();
        assert!(
            after >= before + 2,
            "two delivered NDJSON chunks must advance the stream-progress counter: {before} -> {after}"
        );
    }

    #[tokio::test]
    async fn splits_two_lines_delivered_in_one_chunk() {
        let chunk = Bytes::from_static(b"{\"a\":1}\n{\"a\":2}\n");
        let s = stream::iter(vec![Ok(chunk)]);
        let mut seen = Vec::new();
        read_ndjson_as_sse(
            s,
            clock(),
            SseErrorPolicy::StructuredEnvelopes,
            |m: SseMessage| {
                seen.push(m.data().map(|c| c.to_string()));
            },
        )
        .await
        .unwrap();
        assert_eq!(
            seen,
            vec![Some("{\"a\":1}".to_string()), Some("{\"a\":2}".to_string())]
        );
    }

    #[tokio::test]
    async fn reassembles_one_line_split_across_two_chunks_mid_utf8_codepoint() {
        // "é" (U+00E9) is 2 bytes (0xC3 0xA9); split the chunk boundary between them.
        let line = "{\"a\":\"é\"}\n".as_bytes().to_vec();
        let split_at = line
            .iter()
            .position(|&b| b == 0xC3)
            .expect("test fixture contains the multi-byte char")
            + 1;
        let (first, second) = line.split_at(split_at);
        let s = stream::iter(vec![
            Ok(Bytes::copy_from_slice(first)),
            Ok(Bytes::copy_from_slice(second)),
        ]);
        let mut seen = Vec::new();
        read_ndjson_as_sse(
            s,
            clock(),
            SseErrorPolicy::StructuredEnvelopes,
            |m: SseMessage| {
                seen.push(m.data().map(|c| c.to_string()));
            },
        )
        .await
        .unwrap();
        assert_eq!(seen, vec![Some("{\"a\":\"é\"}".to_string())]);
    }

    #[tokio::test]
    async fn flushes_a_trailing_line_with_no_terminating_newline_on_eof() {
        let s = stream::iter(vec![Ok(Bytes::from_static(b"{\"a\":1}"))]);
        let mut seen = Vec::new();
        read_ndjson_as_sse(
            s,
            clock(),
            SseErrorPolicy::StructuredEnvelopes,
            |m: SseMessage| {
                seen.push(m.data().map(|c| c.to_string()));
            },
        )
        .await
        .unwrap();
        assert_eq!(seen, vec![Some("{\"a\":1}".to_string())]);
    }

    #[tokio::test]
    async fn ignores_blank_lines() {
        let s = stream::iter(vec![Ok(Bytes::from_static(b"\n{\"a\":1}\n\n"))]);
        let mut seen = Vec::new();
        read_ndjson_as_sse(
            s,
            clock(),
            SseErrorPolicy::StructuredEnvelopes,
            |m: SseMessage| {
                seen.push(m.data().map(|c| c.to_string()));
            },
        )
        .await
        .unwrap();
        assert_eq!(seen, vec![Some("{\"a\":1}".to_string())]);
    }

    #[tokio::test]
    async fn a_midstream_error_line_fails_the_stream() {
        // Ollama writes `{"error": ...}` as an ordinary NDJSON line once the
        // 200 response head is already sent (`server/routes.go`
        // `streamResponse`), so a mid-generation failure arrives as data, not
        // as a transport error. Dropping it reports the failed request as a
        // successful completion with zero output tokens.
        let s = stream::iter(vec![
            Ok(Bytes::from_static(
                b"{\"response\":\" tok0\",\"done\":false}\n",
            )),
            Ok(Bytes::from_static(
                b"{\"error\":\"context length exceeded\"}\n",
            )),
        ]);
        let mut seen = Vec::new();
        let error = read_ndjson_as_sse(
            s,
            clock(),
            SseErrorPolicy::StructuredEnvelopes,
            |m: SseMessage| {
                seen.push(m.data().map(|c| c.to_string()));
            },
        )
        .await
        .unwrap_err();
        assert_eq!(error.kind, ErrorKind::Sse);
        assert!(
            error.message.contains("context length exceeded"),
            "the classified error must carry the server's message: {}",
            error.message
        );
        assert_eq!(
            seen,
            vec![Some("{\"response\":\" tok0\",\"done\":false}".to_string())],
            "the content line before the error is still delivered"
        );
    }

    #[tokio::test]
    async fn a_named_events_only_policy_admits_an_ndjson_error_line_as_data() {
        // The execution path selects the error policy. NDJSON carries no named
        // `event:` framing, so `NamedEventsOnly` admits the line as data rather
        // than hardcoding one policy for every NDJSON caller.
        let s = stream::iter(vec![Ok(Bytes::from_static(
            b"{\"error\":\"context length exceeded\"}\n",
        ))]);
        let mut seen = Vec::new();
        read_ndjson_as_sse(
            s,
            clock(),
            SseErrorPolicy::NamedEventsOnly,
            |m: SseMessage| {
                seen.push(m.data().map(|c| c.to_string()));
            },
        )
        .await
        .unwrap();
        assert_eq!(seen.len(), 1);
    }

    #[tokio::test]
    async fn a_line_split_across_many_chunks_is_scanned_linearly() {
        // Each chunk used to rescan the incomplete line from its first byte,
        // so a line split into N chunks cost O(N^2) newline searches.
        const LINE_BYTES: usize = 4096;
        let mut line = b"{\"a\":\"".to_vec();
        line.resize(LINE_BYTES - 3, b'x');
        line.extend_from_slice(b"\"}\n");
        let mut chunks: Vec<Result<Bytes, crate::model::exchange::measure::ErrorDetails>> = line
            .chunks(1)
            .map(|byte| Ok(Bytes::copy_from_slice(byte)))
            .collect();
        chunks.push(Ok(Bytes::from_static(b"{\"b\":1}\n")));
        let before = super::SCANNED_BYTES.with(std::cell::Cell::get);
        let mut seen = Vec::new();
        read_ndjson_as_sse(
            stream::iter(chunks),
            clock(),
            SseErrorPolicy::StructuredEnvelopes,
            |m: SseMessage| seen.push(m.data().map(|c| c.len())),
        )
        .await
        .unwrap();
        let scanned = super::SCANNED_BYTES.with(std::cell::Cell::get) - before;
        assert_eq!(seen, vec![Some(LINE_BYTES - 1), Some(7)]);
        assert!(
            scanned <= LINE_BYTES + 8,
            "each byte is searched once: scanned {scanned} bytes for {LINE_BYTES}"
        );
    }
}
