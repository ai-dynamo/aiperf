// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! HTTP/1.1 header-name spelling on the wire.
//!
//! `http::HeaderName` is always lowercase, so hyper writes `x-request-id`
//! where the oracle's aiohttp writes `X-Request-ID`. hyper keeps original
//! spellings only through a private request extension it fills when parsing a
//! message under `preserve_header_case` and honours on any request that
//! carries it — the documented proxy-forwarding path. This module obtains that
//! extension by parsing one synthetic response whose header names are exactly
//! the spellings of one request's [`WireHeaders`], so a request's spelling
//! comes from its own final header set and from nothing else. HTTP/2
//! lowercases names by protocol and never needs it.
//!
//! The synthetic parse is memoised by spelling set (`HeaderCaseCache`): the
//! extension is a pure function of the spellings, so a run whose requests
//! share one header shape parses once. The cache never changes what a request
//! sends.

use std::cell::{Cell, RefCell};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::io;
use std::pin::Pin;
use std::task::{Context, Poll, Waker};

use crate::model::exchange::measure::ErrorDetails;
use bytes::Bytes;
use http::Extensions;
use http_body_util::Empty;

use crate::transport_http_wire::client::wire_headers::{WireHeaders, known};

/// Most case-preserved header names one request may carry. A request over
/// the bound fails closed rather than silently going out lowercase.
pub const MAX_CASED_HEADERS: usize = 256;

/// Most bytes of case-preserved header names one request may carry.
pub const MAX_CASED_HEADER_BYTES: usize = 64 * 1024;

/// Distinct spelling sets memoised per client; further sets are prepared per
/// request without being retained.
const MAX_CACHED_SPELLING_SETS: usize = 64;

/// hyper rejects a smaller connection read buffer.
const MIN_PARSE_BUFFER_BYTES: usize = 8 * 1024;

struct CachedCasePlan {
    spellings: Box<[Bytes]>,
    extensions: Extensions,
    fingerprint: u64,
}

/// Memoised hyper case extensions, keyed by the exact ordered spelling set of
/// a request.
#[derive(Default)]
pub(crate) struct HeaderCaseCache {
    sets: RefCell<Vec<CachedCasePlan>>,
    last_hit: Cell<Option<usize>>,
    synthetic_parses: Cell<usize>,
}

impl HeaderCaseCache {
    /// The extension that makes hyper's HTTP/1 encoder write every header of
    /// `headers` — plus the `Host` and `Content-Length` it adds itself — in
    /// its spelling.
    pub(crate) fn extensions(&self, headers: &WireHeaders) -> Result<Extensions, ErrorDetails> {
        let mut sets = self.sets.borrow_mut();
        // Stable requests need neither hashing nor a scan of older shapes.
        if let Some(index) = self.last_hit.get()
            && let Some(plan) = sets.get(index)
            && plan.spellings.iter().eq(cased_spellings(headers))
        {
            return Ok(plan.extensions.clone());
        }
        // A fingerprint only narrows the search: exact ordered spellings are
        // still verified, so collisions cannot select another request's case.
        let fingerprint = spelling_fingerprint(headers);
        if let Some(index) = sets.iter().position(|plan| {
            plan.fingerprint == fingerprint && plan.spellings.iter().eq(cased_spellings(headers))
        }) {
            self.last_hit.set(Some(index));
            return Ok(sets[index].extensions.clone());
        }
        let spellings: Box<[Bytes]> = cased_spellings(headers).cloned().collect();
        let extensions = self.parse(&spellings)?;
        if sets.len() < MAX_CACHED_SPELLING_SETS {
            self.last_hit.set(Some(sets.len()));
            sets.push(CachedCasePlan {
                spellings,
                extensions: extensions.clone(),
                fingerprint,
            });
        } else {
            self.last_hit.set(None);
        }
        Ok(extensions)
    }

    /// Synthetic responses parsed so far; each distinct spelling set costs
    /// one.
    #[cfg(test)]
    pub(crate) fn synthetic_parses(&self) -> usize {
        self.synthetic_parses.get()
    }

    fn parse(&self, spellings: &[Bytes]) -> Result<Extensions, ErrorDetails> {
        let bytes: usize = spellings.iter().map(Bytes::len).sum();
        if spellings.len() > MAX_CASED_HEADERS || bytes > MAX_CASED_HEADER_BYTES {
            return Err(ErrorDetails::other(format!(
                "request carries {} header names ({bytes} bytes) whose spelling must be \
                 preserved; at most {MAX_CASED_HEADERS} names and {MAX_CASED_HEADER_BYTES} \
                 bytes are supported on HTTP/1.1",
                spellings.len()
            )));
        }
        self.synthetic_parses.set(self.synthetic_parses.get() + 1);
        parse_spellings(spellings).map_err(|error| {
            ErrorDetails::other(format!(
                "preparing HTTP/1.1 header spellings failed: {error}"
            ))
        })
    }
}

/// The spellings hyper needs for this request, in wire order: every header
/// whose spelling is not plain lowercase, then the `Host` and
/// `Content-Length` hyper writes itself unless the request carries its own.
fn cased_spellings(headers: &WireHeaders) -> impl Iterator<Item = &Bytes> {
    let has_host = headers.contains(known::HOST.name());
    let has_length = headers.contains(known::CONTENT_LENGTH.name());
    headers
        .entries()
        .filter(|(name, _)| name.is_cased())
        .map(|(name, _)| name.spelling())
        .chain((!has_host).then_some(&HOST_SPELLING))
        .chain((!has_length).then_some(&CONTENT_LENGTH_SPELLING))
}

fn spelling_fingerprint(headers: &WireHeaders) -> u64 {
    let mut hasher = DefaultHasher::new();
    for spelling in cased_spellings(headers) {
        spelling.hash(&mut hasher);
    }
    hasher.finish()
}

static HOST_SPELLING: Bytes = Bytes::from_static(b"Host");
static CONTENT_LENGTH_SPELLING: Bytes = Bytes::from_static(b"Content-Length");

/// Parse a synthetic `204` response carrying each spelling as a header name
/// (value `0`, valid for every name including `Content-Length`) and return
/// the response extensions hyper filled. Bounded by the spelling count, never
/// by hyper's 100-header default.
fn parse_spellings(spellings: &[Bytes]) -> Result<Extensions, String> {
    let mut raw = b"HTTP/1.1 204 No Content\r\n".to_vec();
    for spelling in spellings {
        raw.extend_from_slice(spelling);
        raw.extend_from_slice(b": 0\r\n");
    }
    raw.extend_from_slice(b"\r\n");
    let buffer = raw.len().max(MIN_PARSE_BUFFER_BYTES);
    let header_count = spellings.len().max(1);
    futures::executor::block_on(async move {
        let (mut sender, connection) = hyper::client::conn::http1::Builder::new()
            .preserve_header_case(true)
            .max_headers(header_count)
            .max_buf_size(buffer)
            .handshake::<_, Empty<Bytes>>(CannedIo {
                response: raw,
                position: 0,
                request_written: false,
                reader: None,
            })
            .await
            .map_err(|error| format!("handshake: {error}"))?;
        let request = http::Request::get("/")
            .body(Empty::new())
            .map_err(|error| format!("request: {error}"))?;
        let response = sender.send_request(request);
        futures::pin_mut!(response, connection);
        // The connection can finish (EOF after the canned bytes) in the same
        // poll that delivers the response, so await the response either way.
        let response = match futures::future::select(response, connection).await {
            futures::future::Either::Left((response, _)) => response,
            futures::future::Either::Right((_, response)) => response.await,
        };
        response
            .map(|response| response.extensions().clone())
            .map_err(|error| format!("response: {error}"))
    })
}

/// In-memory connection that discards writes and serves one canned response
/// once the request has been written (hyper rejects bytes that arrive while
/// no request is in flight).
struct CannedIo {
    response: Vec<u8>,
    position: usize,
    request_written: bool,
    reader: Option<Waker>,
}

impl hyper::rt::Read for CannedIo {
    fn poll_read(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
        mut buf: hyper::rt::ReadBufCursor<'_>,
    ) -> Poll<io::Result<()>> {
        if !self.request_written {
            self.reader = Some(context.waker().clone());
            return Poll::Pending;
        }
        let remaining = &self.response[self.position..];
        let count = remaining.len().min(buf.remaining());
        buf.put_slice(&remaining[..count]);
        self.position += count;
        Poll::Ready(Ok(()))
    }
}

impl hyper::rt::Write for CannedIo {
    fn poll_write(
        mut self: Pin<&mut Self>,
        _context: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.request_written = true;
        if let Some(reader) = self.reader.take() {
            reader.wake();
        }
        Poll::Ready(Ok(buf.len()))
    }

    fn poll_flush(self: Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }

    fn poll_shutdown(self: Pin<&mut Self>, _context: &mut Context<'_>) -> Poll<io::Result<()>> {
        Poll::Ready(Ok(()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::transport_http_wire::client::wire_headers::{HeaderDict, WireName};
    use http::HeaderValue;
    use http_body_util::BodyExt;

    /// Encode one request through hyper over an in-memory pipe and return the
    /// raw request head.
    fn encode_head(request: http::Request<Empty<Bytes>>) -> String {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .expect("runtime");
        runtime.block_on(async move {
            let (client, mut server) = tokio::io::duplex(1024 * 1024);
            let (mut sender, connection) =
                hyper::client::conn::http1::handshake::<_, Empty<Bytes>>(
                    hyper_util::rt::TokioIo::new(client),
                )
                .await
                .expect("handshake");
            tokio::spawn(connection);
            let send = tokio::spawn(async move {
                if let Ok(response) = sender.send_request(request).await {
                    let _ = response.into_body().collect().await;
                }
            });
            let mut head = Vec::new();
            let mut chunk = [0u8; 4096];
            while !head.windows(4).any(|window| window == b"\r\n\r\n") {
                let read = tokio::io::AsyncReadExt::read(&mut server, &mut chunk)
                    .await
                    .expect("read");
                assert!(read > 0, "client closed before a full head");
                head.extend_from_slice(&chunk[..read]);
            }
            tokio::io::AsyncWriteExt::write_all(&mut server, b"HTTP/1.1 204 No Content\r\n\r\n")
                .await
                .expect("respond");
            let _ = send.await;
            String::from_utf8(head).expect("utf-8 head")
        })
    }

    fn plan(entries: &[(&str, &str)]) -> WireHeaders {
        let mut dict = HeaderDict::new();
        for (name, value) in entries {
            dict.set(
                WireName::parse(name).unwrap(),
                HeaderValue::from_str(value).unwrap(),
            );
        }
        dict.collapse()
    }

    fn request_for(cache: &HeaderCaseCache, headers: &WireHeaders) -> http::Request<Empty<Bytes>> {
        let mut request = http::Request::post("/v1/chat/completions")
            .header("host", "127.0.0.1:8000")
            .body(Empty::new())
            .expect("request");
        request.headers_mut().extend(headers.to_header_map());
        request
            .headers_mut()
            .insert("content-length", HeaderValue::from_static("0"));
        request
            .extensions_mut()
            .extend(cache.extensions(headers).expect("case extension"));
        request
    }

    #[test]
    fn each_request_is_spelled_from_its_own_header_set() {
        let cache = HeaderCaseCache::default();
        let upper = plan(&[("User-Agent", "aiperf/0"), ("X-Custom", "c")]);
        let lower = plan(&[("User-Agent", "aiperf/0"), ("x-custom", "c")]);
        assert_eq!(
            encode_head(request_for(&cache, &upper)),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8000\r\n\
             User-Agent: aiperf/0\r\nX-Custom: c\r\nContent-Length: 0\r\n\r\n"
        );
        // A later request spelling the same name in lowercase is not
        // influenced by the earlier one, and vice versa.
        assert_eq!(
            encode_head(request_for(&cache, &lower)),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8000\r\n\
             User-Agent: aiperf/0\r\nx-custom: c\r\nContent-Length: 0\r\n\r\n"
        );
        assert_eq!(
            encode_head(request_for(&cache, &upper)),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8000\r\n\
             User-Agent: aiperf/0\r\nX-Custom: c\r\nContent-Length: 0\r\n\r\n"
        );
    }

    #[test]
    fn one_synthetic_parse_per_distinct_spelling_set() {
        let cache = HeaderCaseCache::default();
        let first = plan(&[("User-Agent", "a"), ("X-Request-ID", "1")]);
        let same_shape = plan(&[("User-Agent", "b"), ("X-Request-ID", "2")]);
        let other_shape = plan(&[("User-Agent", "b"), ("x-request-id", "3")]);
        for _ in 0..100 {
            cache.extensions(&first).unwrap();
            cache.extensions(&same_shape).unwrap();
        }
        assert_eq!(cache.synthetic_parses(), 1);
        cache.extensions(&other_shape).unwrap();
        cache.extensions(&other_shape).unwrap();
        assert_eq!(cache.synthetic_parses(), 2);
    }

    #[test]
    fn fingerprint_collision_cannot_reuse_another_shapes_extension() {
        let cache = HeaderCaseCache::default();
        let first = plan(&[("X-First", "v")]);
        let other = plan(&[("X-Other", "v")]);
        cache.extensions(&first).unwrap();
        cache.sets.borrow_mut()[0].fingerprint = spelling_fingerprint(&other);
        let head = encode_head(request_for(&cache, &other));
        assert!(head.contains("\r\nX-Other: v\r\n"));
        assert!(!head.contains("X-First"));
        assert_eq!(cache.synthetic_parses(), 2);
    }

    #[test]
    fn cache_bound_keeps_retained_shapes_and_reparses_overflow() {
        let cache = HeaderCaseCache::default();
        let shapes: Vec<_> = (0..=MAX_CACHED_SPELLING_SETS)
            .map(|index| plan(&[(&format!("X-Shape-{index}"), "v")]))
            .collect();
        for shape in &shapes[..MAX_CACHED_SPELLING_SETS] {
            cache.extensions(shape).unwrap();
        }
        for _ in 0..2 {
            cache.extensions(&shapes[MAX_CACHED_SPELLING_SETS]).unwrap();
        }
        for _ in 0..100 {
            cache
                .extensions(&shapes[MAX_CACHED_SPELLING_SETS - 1])
                .unwrap();
        }
        assert_eq!(cache.sets.borrow().len(), MAX_CACHED_SPELLING_SETS);
        assert_eq!(cache.synthetic_parses(), MAX_CACHED_SPELLING_SETS + 2);
        assert_eq!(cache.last_hit.get(), Some(MAX_CACHED_SPELLING_SETS - 1));
    }

    /// hyper's default parse limit is 100 headers; no spelling may silently
    /// fall back to lowercase past it.
    #[test]
    fn large_header_sets_keep_every_spelling() {
        let names: Vec<String> = (0..150).map(|index| format!("X-Big-{index:03}")).collect();
        let entries: Vec<(&str, &str)> = names.iter().map(|name| (name.as_str(), "v")).collect();
        let cache = HeaderCaseCache::default();
        let head = encode_head(request_for(&cache, &plan(&entries)));
        for name in &names {
            assert!(
                head.contains(&format!("\r\n{name}: v\r\n")),
                "{name} in {head}"
            );
        }
    }

    #[test]
    fn oversized_spelling_sets_fail_closed() {
        let names: Vec<String> = (0..=MAX_CASED_HEADERS)
            .map(|index| format!("X-Over-{index:04}"))
            .collect();
        let entries: Vec<(&str, &str)> = names.iter().map(|name| (name.as_str(), "v")).collect();
        let error = HeaderCaseCache::default()
            .extensions(&plan(&entries))
            .unwrap_err();
        assert!(error.message.contains("at most 256 names"), "{error:?}");
    }

    #[test]
    fn lowercase_spellings_need_no_case_entry() {
        let cache = HeaderCaseCache::default();
        let headers = plan(&[("x-lower", "v")]);
        assert_eq!(
            cased_spellings(&headers).collect::<Vec<_>>(),
            [&HOST_SPELLING, &CONTENT_LENGTH_SPELLING]
        );
        assert_eq!(
            encode_head(request_for(&cache, &headers)),
            "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:8000\r\n\
             x-lower: v\r\nContent-Length: 0\r\n\r\n"
        );
    }
}
