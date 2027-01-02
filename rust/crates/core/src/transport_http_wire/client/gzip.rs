// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Incremental `Content-Encoding: gzip` response decoding.
//!
//! The oracle's aiohttp client auto-decompresses gzip responses, and both
//! clients omit `Accept-Encoding`, so a server may answer gzip under RFC
//! 9110 §12.5.3. The decoder runs incrementally over the body stream so SSE
//! framing and first-token timing keep their per-chunk semantics; it is not
//! a whole-body buffer. Identity, absent, and unrecognized codings pass
//! through untouched — passing an undecodable coding through is the honest
//! behavior when the alternative is silently mangling the response.
//!
//! Byte budgets: the declared `Content-Length` check keeps measuring wire
//! (compressed) bytes; the observed chunk limit downstream measures decoded
//! bytes, which is the fail-closed direction against decompression bombs.
//!
//! Deliberate, labeled divergence from the oracle: aiohttp's `DeflateBuffer` delivers a TRUNCATED gzip
//! member's partial content with no error (its EOF path never checks the
//! member trailer). This module fails closed with `UnexpectedEof` instead —
//! silently timing and recording a partial body as a complete response would
//! corrupt measurements, so the weaker oracle behavior is labeled here and
//! never claimed as comparable.

use std::collections::VecDeque;
use std::io::{BufRead, Read};
use std::pin::Pin;
use std::task::{Context, Poll};

use bytes::Bytes;
use futures::Stream;

use crate::model::exchange::measure::ErrorDetails;
use crate::model::exchange::measure::ErrorKind;

/// A body-stream failure: a transport (hyper) error from the wire, or a gzip
/// framing/corruption error from the decoder.
#[derive(Debug)]
pub(crate) enum BodyStreamError {
    Transport(hyper::Error),
    Decode(String),
}

impl BodyStreamError {
    /// Reduce to the transport error taxonomy, keeping the hyper cause chain
    /// for wire errors and failing closed as a protocol error on corrupt or
    /// truncated gzip members.
    pub(crate) fn into_details(self) -> ErrorDetails {
        match self {
            Self::Transport(error) => ErrorDetails::other(format!("body stream error: {error}"))
                .caused_by("hyper::Error", &error),
            Self::Decode(message) => ErrorDetails {
                kind: ErrorKind::Protocol,
                code: None,
                message: format!("gzip response decoding failed: {message}"),
                cause: None,
                cause_chain: None,
                response_observation: None,
                timeout_deadline: None,
                report_type_override: None,
            },
        }
    }
}

/// The response body stream every dispatch path consumes.
///
/// An enum rather than a boxed trait object: the coding decision is made once
/// per response, so boxing it would allocate on every request for a choice the
/// stream value already carries.
pub(crate) enum BodyStream<S> {
    /// Bytes pass through untouched.
    Passthrough(PassthroughStream<S>),
    /// Bytes are inflated before they reach the reader. Boxed because the
    /// decoder carries its own buffers; only a gzip response pays for it, and
    /// the common identity response stays allocation-free.
    Gzip(Box<GzipStream<S>>),
}

impl<S> Stream for BodyStream<S>
where
    S: Stream<Item = Result<Bytes, hyper::Error>> + Send + Unpin,
{
    type Item = Result<Bytes, BodyStreamError>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.get_mut() {
            BodyStream::Passthrough(stream) => Pin::new(stream).poll_next(cx),
            BodyStream::Gzip(stream) => Pin::new(stream.as_mut()).poll_next(cx),
        }
    }
}

/// Whether the response declares `Content-Encoding: gzip` (the only coding
/// this module decodes). Read from the response headers BEFORE the body is
/// consumed; the decision is then handed to [`wrap`].
///
/// The gate mirrors the oracle's whole-value rule (aiohttp's parser,
/// re-probed live): `gzip, identity` is NOT decoded — both stacks deliver
/// those bytes still compressed. A repeated Content-Encoding header keeps the
/// LAST value (the parser's assignment loop overwrites), so this reads
/// `get_all(..).next_back()`, not `get(..)`.
///
/// Two deliberately LABELED divergences where this client is RFC-correct and
/// the oracle's pipeline is buggy.
/// Case-insensitivity is RFC 9110 token semantics: aiohttp's parser gate
/// compares the LOWERCASED value but hands the ORIGINAL case downstream to the
/// case-sensitive mode check, so `GZIP` is accepted at the gate and then
/// errors — an aiohttp bug; native decodes. And hyper strips RFC 9110
/// optional whitespace before this gate, so padded ` gzip ` decodes here;
/// the oracle's parser does not strip the trailing space, so that shape
/// passes through compressed there.
pub(crate) fn is_gzip(headers: &hyper::HeaderMap) -> bool {
    headers
        .get_all(hyper::header::CONTENT_ENCODING)
        .iter()
        .next_back()
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.eq_ignore_ascii_case("gzip"))
}

/// Wrap a wire body stream, decoding gzip when [`is_gzip`] selected it and
/// passing every other coding through untouched.
pub(crate) fn wrap<S>(decode_gzip: bool, stream: S) -> BodyStream<S>
where
    S: Stream<Item = Result<Bytes, hyper::Error>> + Send + Unpin + 'static,
{
    if decode_gzip {
        BodyStream::Gzip(Box::new(GzipStream::new(stream)))
    } else {
        BodyStream::Passthrough(PassthroughStream { inner: stream })
    }
}

pub(crate) struct PassthroughStream<S> {
    inner: S,
}

impl<S> Stream for PassthroughStream<S>
where
    S: Stream<Item = Result<Bytes, hyper::Error>> + Unpin,
{
    type Item = Result<Bytes, BodyStreamError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match Pin::new(&mut self.inner).poll_next(cx) {
            Poll::Ready(Some(Ok(bytes))) => Poll::Ready(Some(Ok(bytes))),
            Poll::Ready(Some(Err(error))) => {
                Poll::Ready(Some(Err(BodyStreamError::Transport(error))))
            }
            Poll::Ready(None) => Poll::Ready(None),
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Incremental multi-member gzip decoder over a chunked byte stream.
///
/// Pulls compressed chunks lazily and emits at most one decoded buffer per
/// decoder read, so a large decoded corpus does not accumulate ahead of the
/// consumer. A truncated member fails closed with the decoder's
/// `UnexpectedEof` once the wire ends mid-frame.
///
/// The decoder is `flate2::bufread::MultiGzDecoder` over the chunk chain
/// directly (no intermediate buffered reader): its trailer reads then see the
/// same bytes the deflate stage left unconsumed. The chain reports a
/// momentarily-empty mid-stream state as `WouldBlock` — never as EOF — so the
/// stream layer can pull the next wire chunk and resume; every flate2 state
/// (header parser, deflate stream, trailer cursor) survives that error
/// resumably. Genuine EOF is only signaled once the wire has ended, which is
/// what makes a truncated member fail closed instead of spinning.
pub(crate) struct GzipStream<S> {
    inner: S,
    decoder: flate2::bufread::MultiGzDecoder<ChunkChain>,
    out: Vec<u8>,
    read_buf: Box<[u8]>,
    /// Terminal latch: once any error has been yielded the stream is over and
    /// every later poll returns `None`, so a decode failure cannot loop.
    failed: bool,
}

/// The `BufRead` adapter over the pulled compressed chunks. `eof` is set when
/// the wire stream has ended; before that an empty chain means "more chunks
/// may still arrive" and is reported as `WouldBlock`, not end of file.
struct ChunkChain {
    chunks: VecDeque<Bytes>,
    offset: usize,
    eof: bool,
}

impl ChunkChain {
    fn new() -> Self {
        Self {
            chunks: VecDeque::new(),
            offset: 0,
            eof: false,
        }
    }
}

impl BufRead for ChunkChain {
    fn fill_buf(&mut self) -> std::io::Result<&[u8]> {
        // Skip chunks that are already fully consumed — above all the
        // zero-length chunk a peer can legitimately send: an empty front
        // chunk would otherwise read as `Ok(&[])`, BufRead's EOF signal, and
        // silently end decoding mid-stream (member1 + empty + member2 would
        // yield only the first member with no error).
        while self
            .chunks
            .front()
            .is_some_and(|front| self.offset == front.len())
        {
            self.chunks.pop_front();
            self.offset = 0;
        }
        match self.chunks.front() {
            Some(front) => Ok(&front[self.offset..]),
            None if self.eof => Ok(&[]),
            None => Err(std::io::ErrorKind::WouldBlock.into()),
        }
    }

    fn consume(&mut self, amount: usize) {
        let Some(front) = self.chunks.front() else {
            return;
        };
        self.offset = (self.offset + amount).min(front.len());
        if self.offset == front.len() {
            self.chunks.pop_front();
            self.offset = 0;
        }
    }
}

impl Read for ChunkChain {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        let available = self.fill_buf()?;
        let count = available.len().min(out.len());
        out[..count].copy_from_slice(&available[..count]);
        self.consume(count);
        Ok(count)
    }
}

impl<S> GzipStream<S> {
    fn new(inner: S) -> Self {
        Self {
            inner,
            decoder: flate2::bufread::MultiGzDecoder::new(ChunkChain::new()),
            out: Vec::new(),
            read_buf: vec![0_u8; 16 * 1024].into_boxed_slice(),
            failed: false,
        }
    }
}

impl<S> Stream for GzipStream<S>
where
    S: Stream<Item = Result<Bytes, hyper::Error>> + Send + Unpin,
{
    type Item = Result<Bytes, BodyStreamError>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = &mut *self;
        loop {
            // Emit decoded output before pulling more input: backpressure for
            // the decompressor, not a growing buffer.
            if !this.out.is_empty() {
                return Poll::Ready(Some(Ok(Bytes::from(std::mem::take(&mut this.out)))));
            }
            if this.failed {
                return Poll::Ready(None);
            }
            // Decode whatever the chain currently holds.
            match this.decoder.read(&mut this.read_buf) {
                Ok(0) => {
                    // The chain only reports EOF after the wire ended, so a
                    // clean zero here is the genuine end of the gzip stream.
                    return Poll::Ready(None);
                }
                Ok(count) => {
                    this.out.extend_from_slice(&this.read_buf[..count]);
                    continue;
                }
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    // The decoder consumed everything available and needs
                    // more compressed input; fall through to pull it.
                }
                Err(error) => {
                    this.failed = true;
                    return Poll::Ready(Some(Err(BodyStreamError::Decode(error.to_string()))));
                }
            }
            // Pull the next compressed chunk from the wire.
            match Pin::new(&mut this.inner).poll_next(cx) {
                Poll::Ready(Some(Ok(bytes))) => {
                    this.decoder.get_mut().chunks.push_back(bytes);
                }
                Poll::Ready(Some(Err(error))) => {
                    this.failed = true;
                    return Poll::Ready(Some(Err(BodyStreamError::Transport(error))));
                }
                Poll::Ready(None) => {
                    // The wire ended: the chain now reports genuine EOF, which
                    // either ends the stream cleanly (Ok(0) above) or fails a
                    // truncated member closed with UnexpectedEof.
                    this.decoder.get_mut().eof = true;
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::{Compression, write::GzEncoder};
    use std::io::Write as _;

    fn gzip_bytes(parts: &[&[u8]]) -> Vec<u8> {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        for part in parts {
            encoder.write_all(part).unwrap();
        }
        encoder.finish().unwrap()
    }

    fn stream_of(chunks: Vec<Bytes>) -> impl Stream<Item = Result<Bytes, hyper::Error>> + Unpin {
        futures::stream::iter(chunks.into_iter().map(Ok))
    }

    fn decode_all(chunks: Vec<Bytes>) -> Vec<u8> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            let headers = {
                let mut headers = hyper::HeaderMap::new();
                headers.insert(hyper::header::CONTENT_ENCODING, "gzip".parse().unwrap());
                headers
            };
            let mut stream = wrap(is_gzip(&headers), stream_of(chunks));
            let mut out = Vec::new();
            while let Some(item) = futures::StreamExt::next(&mut stream).await {
                out.extend_from_slice(&item.unwrap());
            }
            out
        })
    }

    #[test]
    fn decodes_gzip_across_arbitrary_chunk_boundaries() {
        let text = b"{\"choices\":[{\"delta\":{\"content\":\"hello\"}}]}\n\n";
        let compressed = gzip_bytes(&[text]);
        // Split the compressed stream mid-header, mid-body, and mid-trailer.
        let chunks: Vec<Bytes> = (0..compressed.len())
            .step_by(3)
            .map(|index| {
                let end = (index + 3).min(compressed.len());
                Bytes::copy_from_slice(&compressed[index..end])
            })
            .collect();
        assert_eq!(decode_all(chunks), text);
    }

    #[test]
    fn decodes_concatenated_members() {
        // Two SEPARATELY FINISHED gzip members concatenated end to end — the
        // multi-member shape MultiGzDecoder exists for. (A single encoder's
        // repeated writes are one member; arbitrary-boundary coverage of that
        // lives in decodes_gzip_across_arbitrary_chunk_boundaries.)
        let mut compressed = gzip_bytes(&[b"one "]);
        compressed.extend_from_slice(&gzip_bytes(&[b"two ", b"three"]));
        let chunks = vec![Bytes::from(compressed)];
        assert_eq!(decode_all(chunks), b"one two three");
    }

    #[test]
    fn empty_chunks_do_not_terminate_the_stream() {
        // A zero-length wire chunk between two members is not EOF: without
        // the chain's empty-front skip it reads as BufRead EOF and the second
        // member silently vanishes.
        let mut compressed = gzip_bytes(&[b"one "]);
        compressed.extend_from_slice(&gzip_bytes(&[b"two"]));
        let chunks = vec![
            Bytes::from(compressed[..compressed.len() / 2].to_vec()),
            Bytes::new(),
            Bytes::from(compressed[compressed.len() / 2..].to_vec()),
            Bytes::new(),
        ];
        assert_eq!(decode_all(chunks), b"one two");
    }

    #[test]
    fn is_gzip_matches_the_whole_value_gate() {
        let header_map = |value: &str| {
            let mut headers = hyper::HeaderMap::new();
            headers.insert(hyper::header::CONTENT_ENCODING, value.parse().unwrap());
            headers
        };
        assert!(is_gzip(&header_map("gzip")));
        // Content codings are case-insensitive tokens (RFC 9110 §12.5.3) —
        // the LABELED divergence from the oracle's bug: aiohttp's parser gate
        // accepts the lowercased compare but hands the ORIGINAL case to the
        // case-sensitive mode check, which then ERRORS on this spelling.
        assert!(is_gzip(&header_map("GzIp")));
        // Compound codings do NOT decode: aiohttp's parser gate requires the
        // whole value to equal one coding, so BOTH stacks
        // deliver `gzip, identity` still compressed.
        assert!(!is_gzip(&header_map("gzip, identity")));
        assert!(!is_gzip(&header_map("identity, gzip")));
        // No trimming at the gate itself. On the wire, hyper strips RFC
        // 9110 optional whitespace before the value reaches here (so native
        // decodes the padded spellings) while the oracle's llhttp does not
        // strip the TRAILING space (that shape passes through compressed
        // there — a labeled divergence); these pins hold at the
        // gate-input level.
        assert!(!is_gzip(&header_map(" gzip")));
        assert!(!is_gzip(&header_map("gzip ")));
        assert!(!is_gzip(&header_map("deflate")));
        assert!(!is_gzip(&hyper::HeaderMap::new()));
        // A repeated header's LAST value wins, like the parser's overwrite.
        let mut repeated = hyper::HeaderMap::new();
        repeated.append(hyper::header::CONTENT_ENCODING, "gzip".parse().unwrap());
        repeated.append(hyper::header::CONTENT_ENCODING, "identity".parse().unwrap());
        assert!(!is_gzip(&repeated));
        let mut repeated = hyper::HeaderMap::new();
        repeated.append(hyper::header::CONTENT_ENCODING, "identity".parse().unwrap());
        repeated.append(hyper::header::CONTENT_ENCODING, "gzip".parse().unwrap());
        assert!(is_gzip(&repeated));
    }

    #[test]
    fn truncated_member_fails_closed() {
        let compressed = gzip_bytes(&[b"payload"]);
        let truncated = compressed[..compressed.len() - 4].to_vec();
        let chunks = vec![Bytes::from(truncated)];
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let saw_error = runtime.block_on(async {
            let headers = {
                let mut headers = hyper::HeaderMap::new();
                headers.insert(hyper::header::CONTENT_ENCODING, "gzip".parse().unwrap());
                headers
            };
            let mut stream = wrap(is_gzip(&headers), stream_of(chunks));
            let mut saw = false;
            while let Some(item) = futures::StreamExt::next(&mut stream).await {
                if item.is_err() {
                    saw = true;
                }
            }
            saw
        });
        assert!(saw_error, "a truncated gzip member must fail closed");
    }

    #[test]
    fn non_gzip_codings_pass_through() {
        let headers = hyper::HeaderMap::new();
        let chunks = vec![Bytes::from_static(b"raw body")];
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        let out = runtime.block_on(async {
            let mut stream = wrap(is_gzip(&headers), stream_of(chunks));
            let mut out = Vec::new();
            while let Some(item) = futures::StreamExt::next(&mut stream).await {
                out.extend_from_slice(&item.unwrap());
            }
            out
        });
        assert_eq!(out, b"raw body");
    }
}
