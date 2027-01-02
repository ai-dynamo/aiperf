// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Multimodal content resolution for loaders.
//!
//! URLs and already-encoded values pass through byte-identically. Local image,
//! audio, and video files are validated and encoded once at composition time,
//! before the resulting bytes enter the content-addressed store.

use std::borrow::Cow;
use std::collections::HashMap;
use std::collections::HashSet;
use std::path::Path;
use std::rc::Rc;
use std::sync::Mutex;
use std::sync::mpsc;
use std::thread::JoinHandle;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use bytes::Bytes;

use crate::dataset::error::{DatasetError, Result};
use crate::dataset::model::MediaKind;
use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::measure::{ErrorDetails, FailureClass, ReportTypeOverride};
use aiperf_core::model::exchange::redact::{redact_diagnostic, redact_url};
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use aiperf_core::transport_http_wire::transport::inline_media::{
    HttpMediaFetcher, ImageDataUrlEncoder, InlineMediaEncoder, MediaFetcher,
    reencode_image_with_pil_settings,
};

/// Pure synthetic-media formats and final publication policy.
pub mod synthetic;

/// Result of publishing one encoded synthetic-media object.
pub type MediaPublishResult<T> = std::result::Result<T, MediaPublishError>;

/// Failure to turn encoded media into an endpoint-ready value.
#[derive(Debug, thiserror::Error)]
#[non_exhaustive]
pub enum MediaPublishError {
    /// The publisher rejected the object or its delivery configuration.
    #[error("{0}")]
    Rejected(String),
    /// Publication failed during a filesystem or socket operation.
    #[error("{operation}: {source}")]
    Io {
        /// Human-readable operation being attempted.
        operation: String,
        /// Underlying operating-system error.
        #[source]
        source: std::io::Error,
    },
    /// The delivery URL could not be parsed.
    #[error("invalid content-server URL {input:?}: {source}")]
    Url {
        /// Authored URL value.
        input: String,
        /// URL parser failure.
        #[source]
        source: url::ParseError,
    },
}

/// Frame `raw` as `prefix` followed by its standard base64 text, in one buffer.
///
/// The obvious `format!("{prefix}{}", STANDARD.encode(raw))` allocates the
/// base64 text and then allocates the framed string and copies the base64 into
/// it: a media payload of `n` bytes is written twice and held twice before the
/// intermediate is dropped. Media payloads are the largest strings a dataset
/// load builds (a video or a screenshot is orders of magnitude larger than a
/// prompt), so the intermediate is worth removing. Reserving the exact framed
/// length and encoding straight into the buffer keeps this to one allocation
/// and one write of the payload.
pub fn frame_base64(prefix: &str, raw: &[u8]) -> String {
    let encoded = base64::encoded_len(raw.len(), true).unwrap_or(0);
    let mut framed = String::with_capacity(prefix.len().saturating_add(encoded));
    framed.push_str(prefix);
    STANDARD.encode_string(raw, &mut framed);
    framed
}

/// Decode held audio bytes from base64, a data URI, or a `wav,`/`mp3,` envelope.
///
/// This only decodes the supplied string; it never opens a path, fetches a URL,
/// probes a codec, or changes the decoded media bytes.
pub fn decode_embedded_audio(value: &str) -> Result<Bytes> {
    let encoded = if value.starts_with("data:") {
        value
            .split_once(',')
            .map(|(_, encoded)| encoded)
            .ok_or_else(|| {
                DatasetError::Validation("audio data URI has no comma separator".into())
            })?
    } else {
        value
            .split_once(',')
            .filter(|(format, _)| matches!(format.to_ascii_lowercase().as_str(), "wav" | "mp3"))
            .map_or(value, |(_, encoded)| encoded)
    };
    STANDARD
        .decode(encoded)
        .map(Bytes::from)
        .map_err(|error| DatasetError::Validation(format!("invalid base64 audio: {error}")))
}

/// Pluggable conversion from an authored media reference to endpoint-ready bytes.
pub trait MediaResolver: Send + Sync {
    /// Resolve one URL, encoded value, or local path.
    ///
    /// A reference that needs no decoding or fetching — plain text, an
    /// already-encoded value, or a URL — is returned borrowed from `authored`,
    /// so the caller does not pay a second heap buffer only to copy it into the
    /// content-addressed store. Only a local file's encoded payload is owned.
    fn resolve<'a>(&self, kind: MediaKind, authored: &'a str) -> Result<Cow<'a, [u8]>>;

    /// Whether gathering image references can warm this resolver's cache.
    fn needs_prefetch(&self) -> bool {
        false
    }

    /// Warm this resolver's cache with image references a caller is about to
    /// resolve. Callers apply the image-kind gate; this is not for audio/video.
    ///
    /// A composer calls this once with every image reference its rows will
    /// resolve, before its synchronous [`resolve`](Self::resolve) loop, so a
    /// resolver that fetches remotely can hide the round-trip latency instead
    /// of paying it one reference at a time. The default does nothing:
    /// resolvers that never fetch have nothing to warm.
    ///
    /// Failures must not be cached or returned, so `resolve` remains the error
    /// reporter in composition order. Timing and request volume are not
    /// unchanged: an unsuccessful or cancelled fetch may be retried by
    /// `resolve`, and later references may be fetched before a compose error.
    fn prefetch(&self, _urls: &[&str]) {}
}

/// Default resolver that inlines local files and preserves URLs/encoded values.
#[derive(Debug, Clone, Copy, Default)]
pub struct InlineMediaResolver;

impl MediaResolver for InlineMediaResolver {
    fn resolve<'a>(&self, kind: MediaKind, authored: &'a str) -> Result<Cow<'a, [u8]>> {
        if kind == MediaKind::Text || is_already_encoded(kind, authored) {
            return Ok(Cow::Borrowed(authored.as_bytes()));
        }
        if authored.contains("://") {
            let url = url::Url::parse(authored).map_err(|error| {
                let authored = redact_url(authored);
                DatasetError::Validation(format!("invalid media URL {authored:?}: {error}"))
            })?;
            if url.scheme().is_empty() || url.host_str().is_none() {
                let authored = redact_url(authored);
                return Err(DatasetError::Validation(format!(
                    "media URL must have a scheme and host: {authored:?}"
                )));
            }
            return Ok(Cow::Borrowed(authored.as_bytes()));
        }

        let path = Path::new(authored);
        let raw = read_local_media(path, MAX_MEDIA_BODY_BYTES).map_err(|error| {
            DatasetError::Io(std::io::Error::new(
                error.kind(),
                format!("failed to read media file {}: {error}", path.display()),
            ))
        })?;
        let encoded = match kind {
            MediaKind::Text => authored.to_string(),
            MediaKind::Image => encode_image(path, &raw)?,
            MediaKind::Audio => encode_audio(path, &raw)?,
            MediaKind::Video => encode_video(path, &raw)?,
        };
        Ok(Cow::Owned(encoded.into_bytes()))
    }
}

/// One prefetch request: a remote image URL and the reply channel that receives
/// the encoded `data:` URL (or an error message).
type PrefetchRequest = (String, mpsc::Sender<std::result::Result<String, String>>);

/// Environment variable bounding one remote media prefetch, in seconds. The
/// name, accepted range, and default match the oracle's `MEDIA_DOWNLOAD_TIMEOUT`
/// under the `AIPERF_DATASET_` env prefix), which the oracle applies
/// as `aiohttp.ClientTimeout(total=...)` per media URL.
const MEDIA_FETCH_TIMEOUT_ENV: &str = "AIPERF_DATASET_MEDIA_DOWNLOAD_TIMEOUT";
/// Oracle default: 60 seconds per media URL download.
const DEFAULT_MEDIA_FETCH_TIMEOUT_NS: i64 = 60_000_000_000;
/// Oracle accepted range: 1.0..=100000.0 seconds.
const MIN_MEDIA_FETCH_TIMEOUT_SECS: f64 = 1.0;
/// See [`MIN_MEDIA_FETCH_TIMEOUT_SECS`].
const MAX_MEDIA_FETCH_TIMEOUT_SECS: f64 = 100_000.0;

/// Deliberate, non-configurable request window for one image prefetch pass.
///
/// This bounds in-flight requests, not cached bytes or an origin's rate limit;
/// [`PREFETCH_WINDOW_BODY_BYTES`] bounds the bytes those requests may buffer.
/// It is smaller than the transport pool cap; no claim of origin acceptance
/// follows from the bound. Simple single/multi-turn
/// composers use it on opt-in and endpoint-required inline-media paths alike.
/// The bound is per process: every distributed worker group composes its own
/// copy of the corpus, so a run with `W` worker groups can offer up to
/// `16 * W` concurrent requests to one origin, and no environment or config
/// knob lowers it.
pub const PREFETCH_CONCURRENCY: usize = 16;

/// Aggregate response-body budget of one prefetch window: 2 GiB.
///
/// Every admitted prefetch reserves an equal share,
/// `PREFETCH_WINDOW_BODY_BYTES / PREFETCH_CONCURRENCY` (128 MiB), and its
/// transport refuses a body past that share (from `Content-Length` before any
/// body byte, or once a chunked body passes it). A new fetch is admitted only
/// when an earlier one completes and releases its reservation, so the window
/// never buffers more than this many body bytes at once, against
/// `16 * MAX_MEDIA_BODY_BYTES` (128 GiB) before. Encoding adds at most one
/// data URL of `4/3` of a share at a time: tasks share one current-thread
/// runtime and encode synchronously, and the pass drains every already-complete
/// task into the cache before admitting replacements, so a completed
/// `JoinSet` output never holds more than one encoded body.
///
/// This budget covers transient response bodies only. The URL cache is
/// deliberately outside it and has no budget of its own: it retains one encoded
/// `data:` URL per distinct fetched image for the resolver's lifetime, so `N`
/// distinct URLs can retain `N` encoded bodies (each up to about `4/3` of
/// [`MAX_MEDIA_BODY_BYTES`]) after synchronous resolve. That is the retention
/// composition would hold anyway once it resolves every reference, and evicting
/// an entry would only force a refetch; the cache is bounded by the corpus's
/// distinct image count, not by this window.
///
/// Why this shape rather than a byte semaphore: a response's size is unknown
/// until it is read, so a fair byte budget has to reserve before the fetch.
/// An image larger than one share is **deferred, not failed**: it is left
/// uncached, the pass continues, and composition's synchronous
/// [`MediaResolver::resolve`] fetches it alone under the full
/// [`MAX_MEDIA_BODY_BYTES`] bound. A large image therefore costs one extra
/// partial download and loses concurrency, never the run. Prefetch runs before
/// any credit is issued, so throttling it cannot change measured pacing.
pub const PREFETCH_WINDOW_BODY_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// Admission shape of one prefetch window: concurrent slots, each reserving a
/// fixed share of the window's body budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PrefetchWindow {
    /// Fetches admitted at once.
    slots: usize,
    /// Response-body bytes one admitted fetch may buffer.
    task_body_bytes: u64,
}

impl PrefetchWindow {
    /// The production window: [`PREFETCH_CONCURRENCY`] equal shares of
    /// [`PREFETCH_WINDOW_BODY_BYTES`].
    const PRODUCTION: Self = Self {
        slots: PREFETCH_CONCURRENCY,
        task_body_bytes: PREFETCH_WINDOW_BODY_BYTES / PREFETCH_CONCURRENCY as u64,
    };

    /// Body bytes the window may buffer when every slot is full.
    fn aggregate_body_bytes(self) -> u64 {
        self.task_body_bytes.saturating_mul(self.slots as u64)
    }
}

/// Resolve the per-URL prefetch timeout from the process environment.
///
/// An invalid value is an error, not a fallback: the oracle rejects it as a
/// pydantic validation failure when its settings load, and fail-closed here
/// keeps a silently-ignored typo from reintroducing an unbounded fetch.
fn media_fetch_timeout_ns() -> std::result::Result<i64, String> {
    match std::env::var(MEDIA_FETCH_TIMEOUT_ENV) {
        Err(std::env::VarError::NotPresent) => Ok(DEFAULT_MEDIA_FETCH_TIMEOUT_NS),
        Err(std::env::VarError::NotUnicode(_)) => Err(invalid_media_fetch_timeout("<non-Unicode>")),
        Ok(raw) => parse_media_fetch_timeout_ns(&raw),
    }
}

fn parse_media_fetch_timeout_ns(raw: &str) -> std::result::Result<i64, String> {
    let seconds: f64 = raw
        .trim()
        .parse()
        .map_err(|_| invalid_media_fetch_timeout(raw))?;
    // The range check also rejects NaN and infinities, which compare false.
    if !(MIN_MEDIA_FETCH_TIMEOUT_SECS..=MAX_MEDIA_FETCH_TIMEOUT_SECS).contains(&seconds) {
        return Err(invalid_media_fetch_timeout(raw));
    }
    // seconds <= 100000 keeps the product far inside i64.
    Ok((seconds * 1_000_000_000.0) as i64)
}

fn invalid_media_fetch_timeout(raw: &str) -> String {
    format!(
        "{MEDIA_FETCH_TIMEOUT_ENV} must be a number of seconds in \
         [{MIN_MEDIA_FETCH_TIMEOUT_SECS}, {MAX_MEDIA_FETCH_TIMEOUT_SECS}], got {raw:?}"
    )
}

/// Media resolver that fetches remote `http(s)://` image URLs at dataset
/// generation time and replaces them with inline `data:` URLs.
///
/// This is the opt-in (`--prefetch-media-urls`) counterpart to
/// [`InlineMediaResolver`]. It exists for servers that cannot resolve image URLs
/// themselves: fetching happens once, up front, before any credits are issued —
/// never on the dispatch hot path. Local files, `data:` URLs, and non-image
/// media delegate to [`InlineMediaResolver`] unchanged.
///
/// [`MediaResolver::resolve`] is synchronous, but fetching is asynchronous, so
/// the actual downloads run on a single background thread owning its own
/// current-thread Tokio runtime and a `!Send` [`HttpTransport`]. `resolve`
/// blocks on that thread's reply for the duration of one fetch. Repeated URLs
/// are deduplicated through a shared cache so each distinct URL is fetched once.
///
/// [`MediaResolver::prefetch`] lets a loader hand the whole corpus's image
/// references to the resolver first; that pass fetches the distinct remote URLs
/// with bounded concurrency, so composition then reads the cache instead of
/// paying one blocking round-trip per image.
pub struct PrefetchMediaResolver {
    /// Delegate for local files, `data:` URLs, and non-image media.
    inner: InlineMediaResolver,
    /// URL → encoded `data:` URL cache; dedups repeated fetches. Unbounded: it
    /// retains one encoded body per distinct URL for the resolver's lifetime
    /// and is not charged to [`PREFETCH_WINDOW_BODY_BYTES`].
    cache: Mutex<HashMap<String, Bytes>>,
    /// Channel to the background fetcher thread. `None` after `Drop` begins.
    request_tx: Option<mpsc::Sender<PrefetchRequest>>,
    /// Background fetcher thread handle, joined on `Drop`.
    worker: Option<JoinHandle<()>>,
    /// Per-URL total fetch timeout handed to the worker's transport. An `Err`
    /// is an invalid [`MEDIA_FETCH_TIMEOUT_ENV`] value, which fail-closes every
    /// remote fetch with that validation message instead of fetching unbounded.
    fetch_timeout_ns: std::result::Result<i64, String>,
    /// Admission shape and byte budget of a prefetch pass.
    window: PrefetchWindow,
}

impl std::fmt::Debug for PrefetchMediaResolver {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("PrefetchMediaResolver")
            .finish_non_exhaustive()
    }
}

impl Default for PrefetchMediaResolver {
    fn default() -> Self {
        Self::new()
    }
}

impl PrefetchMediaResolver {
    /// Spawn the background fetcher thread and return a ready resolver.
    pub fn new() -> Self {
        Self::with_fetch_timeout(media_fetch_timeout_ns())
    }

    fn with_fetch_timeout(fetch_timeout_ns: std::result::Result<i64, String>) -> Self {
        Self::with_window(fetch_timeout_ns, PrefetchWindow::PRODUCTION)
    }

    fn with_window(
        fetch_timeout_ns: std::result::Result<i64, String>,
        window: PrefetchWindow,
    ) -> Self {
        let (request_tx, request_rx) = mpsc::channel::<PrefetchRequest>();
        // An invalid configured timeout spawns no worker: `fetch_data_url`
        // returns the validation error before any request could be queued.
        let worker = fetch_timeout_ns.as_ref().ok().and_then(|&timeout_ns| {
            std::thread::Builder::new()
                .name("aiperf-media-prefetch".into())
                .spawn(move || fetcher_loop(&request_rx, timeout_ns))
                .ok()
        });
        Self {
            inner: InlineMediaResolver,
            cache: Mutex::new(HashMap::new()),
            request_tx: Some(request_tx),
            worker,
            fetch_timeout_ns,
            window,
        }
    }

    /// Block on the background thread to fetch and encode one remote image URL.
    fn fetch_data_url(&self, url: &str) -> Result<Bytes> {
        let redacted_url = redact_url(url);
        if let Err(message) = &self.fetch_timeout_ns {
            let message = redact_diagnostic(message);
            return Err(DatasetError::Validation(format!(
                "cannot prefetch media URL {redacted_url:?}: {message}"
            )));
        }
        // A panic elsewhere while holding this lock (e.g. during a background
        // prefetch) poisons it; recover the cache instead of losing it.
        if let Some(cached) = self
            .cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(url)
        {
            return Ok(cached.clone());
        }
        let request_tx = self.request_tx.as_ref().ok_or_else(|| {
            DatasetError::Validation("media prefetch worker is unavailable".into())
        })?;
        let (reply_tx, reply_rx) = mpsc::channel();
        request_tx
            .send((url.to_string(), reply_tx))
            .map_err(|_| DatasetError::Validation("media prefetch worker has stopped".into()))?;
        let data_url = match reply_rx.recv() {
            Ok(Ok(data_url)) => data_url,
            Ok(Err(message)) => {
                let message = redact_diagnostic(&message);
                return Err(DatasetError::Validation(format!(
                    "failed to prefetch media URL {redacted_url:?}: {message}"
                )));
            }
            Err(_) => {
                return Err(DatasetError::Validation(format!(
                    "media prefetch worker dropped the reply for {redacted_url:?}"
                )));
            }
        };
        let bytes = Bytes::from(data_url);
        self.cache
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(url.to_string(), bytes.clone());
        Ok(bytes)
    }

    /// Warm distinct remote image URLs with a bounded window and pass budget.
    ///
    /// The window admits at most `window.slots` fetches, each bounded to its
    /// `window.task_body_bytes` share of [`PREFETCH_WINDOW_BODY_BYTES`]; a
    /// response past its share is deferred to synchronous resolve without
    /// stopping the pass.
    ///
    /// Composition calls [`MediaResolver::resolve`] synchronously. A loader
    /// that already holds the corpus hands its image references here first;
    /// completed successes land in the same URL-keyed cache `resolve` reads.
    /// The first observed failure or aggregate deadline stops the pass, so a
    /// large or slow corpus may still have synchronous cache misses.
    ///
    /// Deduplication happens here, before any request: repeated references and
    /// already-cached URLs are dropped, and only remote `http(s)` URLs are
    /// fetched. The caller supplies images only; `resolve` also checks the kind.
    ///
    /// Failures are neither cached nor returned. If composition reaches an
    /// uncached URL, `resolve` fetches it again and retains its usual error
    /// reporting. A transient failure can succeed on that retry. Request
    /// volume and time-to-error are not preserved.
    fn prefetch_images(&self, urls: &[&str]) {
        let Ok(total_timeout_ns) = self.fetch_timeout_ns else {
            // An invalid configured timeout fail-closes every remote fetch in
            // `resolve`; there is nothing to warm.
            return;
        };
        let pending = {
            let cache = self
                .cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let mut seen = HashSet::new();
            urls.iter()
                .copied()
                .filter(|url| is_remote_http(url))
                .filter(|url| !cache.contains_key(*url))
                .filter(|url| seen.insert(*url))
                .map(str::to_string)
                .collect::<Vec<_>>()
        };
        if pending.is_empty() {
            return;
        }
        let window = self.window;
        let concurrency = window.slots.min(pending.len());
        tracing::debug!(
            distinct = pending.len(),
            concurrency,
            task_body_bytes = window.task_body_bytes,
            window_body_bytes = window.aggregate_body_bytes(),
            "starting media prefetch pass"
        );
        let cache = &self.cache;
        // The caller may already be inside a Tokio runtime (dataset builds are
        // async), so the pass cannot `block_on` in place; and the transport is
        // `!Send`, so it cannot move to an async task on another thread. One
        // scoped thread owns a current-thread runtime for the whole batch; we
        // explicitly join it before returning. Spawn failures degrade to serial
        // resolve. A scoped-body panic still propagates through `scope`; this
        // optimization does not promise panic containment (task panics do stop
        // the batch without changing resolve's error-reporting authority).
        std::thread::scope(|scope| {
            match std::thread::Builder::new()
                .name("aiperf-media-prefetch-batch".into())
                .spawn_scoped(scope, move || {
                    prefetch_batch(
                        &pending,
                        total_timeout_ns,
                        concurrency,
                        window.task_body_bytes,
                        cache,
                    );
                }) {
                Ok(handle) => {
                    if let Err(panic) = handle.join() {
                        tracing::debug!("media prefetch thread panicked; propagating panic");
                        std::panic::resume_unwind(panic);
                    }
                }
                Err(_) => tracing::debug!("media prefetch thread unavailable; resolve will fetch"),
            }
        });
    }
}

impl MediaResolver for PrefetchMediaResolver {
    fn needs_prefetch(&self) -> bool {
        true
    }

    fn resolve<'a>(&self, kind: MediaKind, authored: &'a str) -> Result<Cow<'a, [u8]>> {
        // Only remote http(s) image URLs are prefetched; everything else
        // (local files, already-encoded values, non-image media) delegates.
        if kind == MediaKind::Image && !authored.starts_with("data:") && is_remote_http(authored) {
            // The fetched data URL is new content, not a slice of `authored`,
            // so this arm is the one path that must own its bytes.
            return self
                .fetch_data_url(authored)
                .map(|bytes| Cow::Owned(bytes.to_vec()));
        }
        self.inner.resolve(kind, authored)
    }

    fn prefetch(&self, urls: &[&str]) {
        self.prefetch_images(urls);
    }
}

impl Drop for PrefetchMediaResolver {
    fn drop(&mut self) {
        // Dropping the sender ends the fetcher loop's `recv`, so the thread exits.
        self.request_tx = None;
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

/// Upper bound on one media body, fetched or read from a local file.
///
/// The dataset lane bounds a fetched document at 8 GiB; a media item is a
/// single image, audio or video payload that is then base64-encoded (another
/// ~1.33x) and held in memory, so the same ceiling applies here rather than
/// leaving the body unbounded behind only the request timeout. Authored local
/// media and synthesized media read back from disk share it.
pub(crate) const MAX_MEDIA_BODY_BYTES: u64 = 8_589_934_592;

/// Read one local media file in full, bounded by `limit`.
///
/// Symlinks are followed (Hugging Face cache snapshots and Kubernetes `..data`
/// volumes are symlink trees), but only a regular file is read: a FIFO, device
/// or other non-regular target is refused without blocking, an oversized file
/// is refused before any byte is read, and a file substituted or resized
/// between admission and the end of the read is refused. See
/// [`read_regular_file_bounded`](crate::dataset::loader::file::read_regular_file_bounded).
pub(crate) fn read_local_media(path: &Path, limit: u64) -> std::io::Result<Vec<u8>> {
    crate::dataset::loader::file::read_regular_file_bounded(path, limit)
}

fn media_client_config(
    total_timeout_ns: i64,
    max_body_bytes: u64,
) -> std::result::Result<ClientConfig, aiperf_core::env::EnvError> {
    ClientConfig {
        total_timeout_ns: Some(total_timeout_ns),
        // The oracle's media prefetch session is built with
        // `trust_env=AioHttpDefaults.TRUST_ENV` (`dataset_manager.py`), so
        // `AIPERF_HTTP_TRUST_ENV=true` routes each prefetch hop through the
        // ambient proxy (loopback excluded). The default stays direct.
        proxy_from_env: aiperf_core::env::http_trust_env(),
        max_response_body_bytes: Some(max_body_bytes),
        ..ClientConfig::default()
    }
    .with_environment()
}

/// Background thread body: serve fetch requests until the sender is dropped.
fn fetcher_loop(request_rx: &mpsc::Receiver<PrefetchRequest>, total_timeout_ns: i64) {
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        // Without a runtime the loop cannot fetch; drain replies with errors.
        while let Ok((_, reply)) = request_rx.recv() {
            let _ = reply.send(Err("media prefetch runtime unavailable".into()));
        }
        return;
    };
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async move {
        // The transport is `!Send`; it lives entirely on this thread. Bound
        // each per-URL fetch with its own total timeout — much tighter than
        // the shared `ClientConfig::default()` six-hour endpoint deadline — so
        // a hung media server fails the dataset build quickly instead of
        // blocking it. The default 60 s
        // matches the oracle's per-URL `aiohttp.ClientTimeout(total=...)`.
        let clock = RealClock::new();
        // Synchronous resolve fetches one URL at a time, so it alone gets the
        // full per-item media bound.
        let client_config = match media_client_config(total_timeout_ns, MAX_MEDIA_BODY_BYTES) {
            Ok(config) => config,
            Err(error) => {
                while let Ok((_, reply)) = request_rx.recv() {
                    let _ = reply.send(Err(error.to_string()));
                }
                return;
            }
        };
        let transport = HttpTransport::new(clock, client_config);
        let fetcher = HttpMediaFetcher::new(&transport);
        while let Ok((url, reply)) = request_rx.recv() {
            let result = match fetcher.fetch(&url).await {
                Ok(media) => ImageDataUrlEncoder
                    .encode(&media)
                    .map_err(|error| error.message),
                Err(error) => Err(error.message),
            };
            let _ = reply.send(result);
        }
    });
}

/// Outcome of one prefetch task.
enum PrefetchOutcome {
    /// The URL and its encoded `data:` URL, ready for the cache.
    Encoded(String, String),
    /// The body exceeded the task's window share; resolve fetches it alone.
    Deferred,
    /// The fetch or encode failed; the pass stops.
    Failed,
}

/// Drive a bounded pass on its own thread; runtime failure leaves a cold cache.
///
/// Tasks share one `!Send` transport bounded to `task_body_bytes` per response,
/// and stop on the first observed failure or task panic; a response past that
/// bound is deferred and the pass continues. The whole async pass has one per-URL timeout's budget, independent
/// of corpus size. Cancelling the remaining tasks keeps completed successes;
/// uncached URLs are left for synchronous resolve, including a possible retry.
/// This budget bounds network waiting, not OS scheduling or synchronous encode.
fn prefetch_batch(
    urls: &[String],
    total_timeout_ns: i64,
    concurrency: usize,
    task_body_bytes: u64,
    cache: &Mutex<HashMap<String, Bytes>>,
) {
    let Ok(runtime) = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    else {
        tracing::debug!("media prefetch runtime unavailable; resolve will fetch");
        return;
    };
    let local = tokio::task::LocalSet::new();
    local.block_on(&runtime, async {
        let clock = RealClock::new();
        let deadline_ns = clock.now_ns().saturating_add(total_timeout_ns);
        let deadline = Rc::clone(&clock).sleep_until(deadline_ns);
        tokio::pin!(deadline);
        let client_config = match media_client_config(total_timeout_ns, task_body_bytes) {
            Ok(config) => config,
            Err(error) => {
                tracing::debug!(%error, "media prefetch HTTP environment is invalid");
                return;
            }
        };
        let transport = Rc::new(HttpTransport::new(clock, client_config));
        let mut tasks = tokio::task::JoinSet::new();
        let mut next = 0;
        while next < urls.len() && tasks.len() < concurrency {
            spawn_prefetch_task(&mut tasks, &transport, &urls[next]);
            next += 1;
        }
        let mut cached = 0;
        let mut deferred = 0;
        let mut stop = "complete";
        while !tasks.is_empty() {
            let joined = tokio::select! {
                biased;
                _ = &mut deadline => {
                    stop = "pass_budget";
                    break;
                }
                joined = tasks.join_next() => joined,
            };
            let Some(joined) = joined else { break };
            if let Some(reason) = record_prefetch_outcome(joined, cache, &mut cached, &mut deferred)
            {
                stop = reason;
                break;
            }
            // Drain every result that is already complete before admitting new
            // work. A `JoinSet` retains each completed task's output until it is
            // joined, so spawning a replacement after a single join could hold
            // up to `concurrency` encoded data URLs at once. Draining first
            // keeps the pass to at most one unclaimed encoded body.
            let mut drained_stop = None;
            while let Some(joined) = tasks.try_join_next() {
                if let Some(reason) =
                    record_prefetch_outcome(joined, cache, &mut cached, &mut deferred)
                {
                    drained_stop = Some(reason);
                    break;
                }
            }
            if let Some(reason) = drained_stop {
                stop = reason;
                break;
            }
            while next < urls.len() && tasks.len() < concurrency {
                spawn_prefetch_task(&mut tasks, &transport, &urls[next]);
                next += 1;
            }
        }
        // Drop all task-owned fetch futures before returning to composition.
        // Diagnostics deliberately omit URLs and raw transport errors: media
        // references can contain signed queries or credentials.
        let cancelled = tasks.len();
        tasks.abort_all();
        while tasks.join_next().await.is_some() {}
        tracing::debug!(
            distinct = urls.len(),
            scheduled = next,
            cached,
            deferred,
            cancelled,
            stop,
            "finished media prefetch pass"
        );
    });
}

/// Record one completed prefetch task, returning the pass stop reason when one
/// must end after it.
///
/// A success moves its encoded body straight into the cache, so the caller
/// never holds more than the one result it is recording.
fn record_prefetch_outcome(
    outcome: std::result::Result<PrefetchOutcome, tokio::task::JoinError>,
    cache: &Mutex<HashMap<String, Bytes>>,
    cached: &mut usize,
    deferred: &mut usize,
) -> Option<&'static str> {
    match outcome {
        Ok(PrefetchOutcome::Encoded(url, data_url)) => {
            cache
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(url, Bytes::from(data_url));
            *cached += 1;
            None
        }
        Ok(PrefetchOutcome::Deferred) => {
            *deferred += 1;
            None
        }
        Ok(PrefetchOutcome::Failed) => Some("fetch_or_encode_failure"),
        Err(_) => Some("task_failure"),
    }
}

/// Spawn one fetch-and-encode task onto the local set.
///
/// A failed fetch or encode, and a body past the window share, are not cached:
/// `resolve` refetches the URL alone and reports the error (if any) it would
/// have reported without a prefetch.
fn spawn_prefetch_task(
    tasks: &mut tokio::task::JoinSet<PrefetchOutcome>,
    transport: &Rc<HttpTransport>,
    url: &str,
) {
    let transport = Rc::clone(transport);
    let url = url.to_string();
    tasks.spawn_local(async move {
        let fetcher = HttpMediaFetcher::new(&transport);
        match fetcher.fetch(&url).await {
            Ok(media) => match ImageDataUrlEncoder.encode(&media) {
                Ok(data_url) => PrefetchOutcome::Encoded(url, data_url),
                Err(_) => PrefetchOutcome::Failed,
            },
            Err(error) if is_body_limit(&error) => PrefetchOutcome::Deferred,
            Err(_) => PrefetchOutcome::Failed,
        }
    });
}

/// True when the transport refused the response for exceeding its body bound.
fn is_body_limit(error: &ErrorDetails) -> bool {
    matches!(
        error.report_type_override,
        Some(ReportTypeOverride::Class(FailureClass::ResponseBodyLimit))
    )
}

/// True when `value` parses as an absolute `http`/`https` URL with a host.
fn is_remote_http(value: &str) -> bool {
    url::Url::parse(value)
        .ok()
        .is_some_and(|url| matches!(url.scheme(), "http" | "https") && url.host_str().is_some())
}

pub(crate) fn is_already_encoded(kind: MediaKind, content: &str) -> bool {
    match kind {
        MediaKind::Text => true,
        MediaKind::Image | MediaKind::Video => content.starts_with("data:"),
        MediaKind::Audio => content.split_once(',').is_some_and(|(format, _)| {
            !format.contains(':') && matches!(format.to_ascii_lowercase().as_str(), "wav" | "mp3")
        }),
    }
}

fn encode_image(path: &Path, raw: &[u8]) -> Result<String> {
    let format = image::guess_format(raw).map_err(|error| {
        DatasetError::Validation(format!(
            "failed to determine image format for {}: {error}",
            path.display()
        ))
    })?;
    // The prefix is a compile-time constant for each accepted format, so the
    // framing never allocates a throwaway prefix string per media item.
    let prefix = match format {
        image::ImageFormat::Png => "data:image/png;base64,",
        image::ImageFormat::Jpeg => "data:image/jpeg;base64,",
        other => {
            return Err(DatasetError::Validation(format!(
                "unsupported image format {other:?} for {}; expected PNG or JPEG",
                path.display()
            )));
        }
    };
    let normalized = reencode_image_with_pil_settings(raw, format).map_err(|error| {
        DatasetError::Validation(format!("invalid image {}: {error}", path.display()))
    })?;
    Ok(frame_base64(prefix, &normalized))
}

fn encode_audio(path: &Path, raw: &[u8]) -> Result<String> {
    let prefix = match extension(path) {
        "wav" => "wav,",
        "mp3" => "mp3,",
        other => {
            return Err(DatasetError::Validation(format!(
                "unsupported audio extension {other:?} for {}; expected wav or mp3",
                path.display()
            )));
        }
    };
    Ok(frame_base64(prefix, raw))
}

fn encode_video(path: &Path, raw: &[u8]) -> Result<String> {
    let prefix = match extension(path) {
        "mp4" => "data:video/mp4;base64,",
        "webm" => "data:video/webm;base64,",
        other => {
            return Err(DatasetError::Validation(format!(
                "unsupported video extension {other:?} for {}; expected mp4 or webm",
                path.display()
            )));
        }
    };
    Ok(frame_base64(prefix, raw))
}

fn extension(path: &Path) -> &str {
    path.extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("")
}

#[cfg(any(test, feature = "test-util"))]
impl PrefetchMediaResolver {
    /// Construct the production fetcher with an explicit per-fetch deadline.
    #[doc(hidden)]
    pub fn probe_with_fetch_timeout(timeout_ns: i64) -> Self {
        Self::with_fetch_timeout(Ok(timeout_ns))
    }
}

#[cfg(test)]
mod tests {
    use image::{ImageBuffer, Rgb};

    use super::*;

    /// The framed payload is byte-identical to the naive `format!` form and is
    /// built in one allocation: the base64 text is never materialized as its
    /// own heap buffer only to be copied into the framed string.
    ///
    /// The counting allocator is installed for this crate's unit-test binary on
    /// non-Windows targets only, so the interval would read zero there.
    #[cfg(not(windows))]
    #[test]
    fn base64_framing_allocates_the_output_buffer_only() {
        let raw: Vec<u8> = (0..4096u32).map(|index| (index % 251) as u8).collect();
        let expected = format!("data:video/mp4;base64,{}", STANDARD.encode(&raw));

        // Warm any lazily-initialized state so it is not charged to the interval.
        let _ = frame_base64("data:video/mp4;base64,", &raw);

        let probe = aiperf_core::host_probe::allocation_probe::AllocationProbe::start();
        let framed = frame_base64("data:video/mp4;base64,", &raw);
        let sample = probe.finish();

        assert_eq!(framed, expected, "framing must not change the payload");
        assert_eq!(
            sample.allocation_count, 1,
            "the framed string is the only allocation"
        );
        assert!(
            sample.allocated_bytes >= framed.len() as u64,
            "the one allocation must hold the whole framed payload"
        );
    }

    #[test]
    fn embedded_audio_decoding_preserves_held_bytes_without_acquisition() {
        let raw = b"held audio bytes";
        let encoded = STANDARD.encode(raw);
        for value in [
            encoded.clone(),
            format!("wav,{encoded}"),
            format!("MP3,{encoded}"),
            format!("data:audio/wav;base64,{encoded}"),
        ] {
            assert_eq!(decode_embedded_audio(&value).unwrap(), raw.as_slice());
        }
        for value in [
            "data:audio/wav;base64",
            "not base64!",
            "https://example.invalid/audio.wav",
            "/missing/audio.wav",
        ] {
            assert!(decode_embedded_audio(value).is_err());
        }
    }

    #[test]
    fn urls_and_encoded_content_pass_through() {
        let resolver = InlineMediaResolver;
        for (kind, value) in [
            (MediaKind::Image, "https://example.com/a.png"),
            (MediaKind::Image, "data:image/png;base64,AA=="),
            (MediaKind::Audio, "wav,AA=="),
            (MediaKind::Video, "data:video/mp4;base64,AA=="),
        ] {
            assert_eq!(resolver.resolve(kind, value).unwrap(), value.as_bytes());
        }
    }

    #[test]
    fn media_url_errors_redact_credentials_and_keep_public_structure() {
        let malformed =
            "https://user:secret@example.test:99999/image.png?token=secret-query&view=public";
        let inline = InlineMediaResolver
            .resolve(MediaKind::Image, malformed)
            .unwrap_err()
            .to_string();
        assert!(inline.contains("invalid media URL"), "{inline}");
        assert!(inline.contains("example.test:99999"), "{inline}");

        let authored = "https://user:secret@example.test/image.png?token=secret-query&view=public";
        let resolver =
            PrefetchMediaResolver::with_fetch_timeout(Err("invalid test timeout".into()));
        let prefetch = resolver
            .resolve(MediaKind::Image, authored)
            .unwrap_err()
            .to_string();
        assert!(prefetch.contains("cannot prefetch media URL"), "{prefetch}");
        assert!(prefetch.contains("invalid test timeout"), "{prefetch}");

        for message in [inline, prefetch] {
            assert!(!message.contains("user:secret"), "userinfo leaked");
            assert!(!message.contains("secret-query"), "query token leaked");
            assert!(
                message.contains("https://<redacted>@example.test"),
                "redacted authority must survive: {message}"
            );
            assert!(message.contains("/image.png"), "{message}");
            assert!(message.contains("token=<redacted>"), "{message}");
            assert!(message.contains("view=public"), "{message}");
        }
    }

    #[test]
    fn local_images_compare_encoded_bytes_with_independent_pil_output() {
        let directory = tempfile::tempdir().unwrap();
        for (extension, format, prefix, source, oracle) in [
            (
                "png",
                image::ImageFormat::Png,
                "data:image/png;base64,",
                aiperf_test_support::media::PIL_ORACLE_PNG_SOURCE_BASE64,
                aiperf_test_support::media::PIL_ORACLE_PNG_BASE64,
            ),
            (
                "rgba.png",
                image::ImageFormat::Png,
                "data:image/png;base64,",
                aiperf_test_support::media::PIL_ORACLE_RGBA_PNG_SOURCE_BASE64,
                aiperf_test_support::media::PIL_ORACLE_RGBA_PNG_BASE64,
            ),
            (
                "gray16.png",
                image::ImageFormat::Png,
                "data:image/png;base64,",
                aiperf_test_support::media::PIL_ORACLE_GRAY16_PNG_SOURCE_BASE64,
                aiperf_test_support::media::PIL_ORACLE_GRAY16_PNG_BASE64,
            ),
            (
                "jpeg",
                image::ImageFormat::Jpeg,
                "data:image/jpeg;base64,",
                aiperf_test_support::media::PIL_ORACLE_JPEG_SOURCE_BASE64,
                aiperf_test_support::media::PIL_ORACLE_JPEG_BASE64,
            ),
        ] {
            let raw = STANDARD.decode(source).unwrap();
            let oracle = STANDARD.decode(oracle).unwrap();
            let path = directory.path().join(format!("pixels.{extension}"));
            std::fs::write(&path, &raw).unwrap();

            let resolver = InlineMediaResolver;
            let encoded = resolver
                .resolve(MediaKind::Image, path.to_str().unwrap())
                .unwrap();
            assert_ne!(
                encoded,
                frame_base64(prefix, &raw).as_bytes(),
                "source bytes must not pass through"
            );
            let payload = STANDARD
                .decode(encoded.strip_prefix(prefix.as_bytes()).unwrap())
                .unwrap();
            let differing_positions = payload
                .iter()
                .zip(&oracle)
                .filter(|(native, pil)| native != pil)
                .count()
                + payload.len().abs_diff(oracle.len());
            let first_difference = payload
                .iter()
                .zip(&oracle)
                .position(|(native, pil)| native != pil)
                .or_else(|| {
                    (payload.len() != oracle.len()).then(|| payload.len().min(oracle.len()))
                });
            eprintln!(
                "{extension}: PIL={} bytes, native={} bytes, differing_positions={differing_positions}, first_difference={first_difference:?}",
                oracle.len(),
                payload.len(),
            );
            match format {
                image::ImageFormat::Png => {
                    aiperf_test_support::media::assert_pil_png_compression(&oracle);
                    aiperf_test_support::media::assert_pil_png_compression(&payload);
                    let native = image::load_from_memory(&payload).unwrap();
                    let pil = image::load_from_memory(&oracle).unwrap();
                    assert_eq!(native.color(), pil.color(), "PNG color type changed");
                    assert_eq!(
                        (native.width(), native.height()),
                        (pil.width(), pil.height())
                    );
                    assert_eq!(
                        native.as_bytes(),
                        pil.as_bytes(),
                        "PNG encoding diversity must not change pixels, depth, or alpha"
                    );
                }
                image::ImageFormat::Jpeg => {
                    aiperf_test_support::media::assert_pil_jpeg_settings(&oracle);
                    aiperf_test_support::media::assert_pil_jpeg_settings(&payload);
                    let native = image::load_from_memory(&payload).unwrap().to_rgb8();
                    let pil = image::load_from_memory(&oracle).unwrap().to_rgb8();
                    assert_eq!(native.dimensions(), pil.dimensions());
                    let max_channel_delta = native
                        .as_raw()
                        .iter()
                        .zip(pil.as_raw())
                        .map(|(native, pil)| native.abs_diff(*pil))
                        .max()
                        .unwrap_or(0);
                    eprintln!("jpeg: max decoded RGB channel delta={max_channel_delta}");
                    assert!(
                        max_channel_delta <= 32,
                        "JPEG semantic drift exceeds the regression bound: {max_channel_delta}"
                    );
                }
                _ => panic!("unexpected test case"),
            }
            // The parity contract deliberately does not assert `payload ==
            // oracle`: Pillow/libjpeg and the pure-Rust encoders retain their
            // measured PNG/DEFLATE and JPEG/DCT byte differences.
        }
    }

    #[test]
    fn local_non_png_jpeg_formats_remain_outside_the_oracles_local_format_enum() {
        let directory = tempfile::tempdir().unwrap();
        for (extension, encoded) in [
            ("gif", aiperf_test_support::media::PIL_SOURCE_GIF_BASE64),
            ("bmp", aiperf_test_support::media::PIL_SOURCE_BMP_BASE64),
            (
                "webp",
                aiperf_test_support::media::PIL_SOURCE_LOSSLESS_WEBP_BASE64,
            ),
        ] {
            let path = directory.path().join(format!("pixel.{extension}"));
            std::fs::write(&path, STANDARD.decode(encoded).unwrap()).unwrap();
            let error = InlineMediaResolver
                .resolve(MediaKind::Image, path.to_str().unwrap())
                .unwrap_err();
            assert!(
                error.to_string().contains("expected PNG or JPEG"),
                "{extension}: {error}"
            );
        }
    }

    #[test]
    fn local_mpo_is_inlined_as_single_frame_primary_jpeg() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("photo.mpo");
        std::fs::write(&path, aiperf_test_support::media::two_frame_mpo()).unwrap();

        let encoded = InlineMediaResolver
            .resolve(MediaKind::Image, path.to_str().unwrap())
            .unwrap();
        assert!(encoded.starts_with(b"data:image/jpeg;base64,"));
        let payload = encoded.split(|byte| *byte == b',').nth(1).unwrap();
        let decoded = STANDARD.decode(payload).unwrap();
        aiperf_test_support::media::assert_single_frame_primary_jpeg(&decoded);
    }

    fn pixel_png() -> Vec<u8> {
        let mut raw = std::io::Cursor::new(Vec::new());
        ImageBuffer::<Rgb<u8>, _>::from_pixel(1, 1, Rgb([1, 2, 3]))
            .write_to(&mut raw, image::ImageFormat::Png)
            .unwrap();
        raw.into_inner()
    }

    /// The data URL every image path emits for PNG source `raw`: the source
    /// re-encoded with the oracle's Pillow settings, not its original bytes.
    fn pil_png_data_url(raw: &[u8]) -> String {
        let encoded = reencode_image_with_pil_settings(raw, image::ImageFormat::Png).unwrap();
        frame_base64("data:image/png;base64,", &encoded)
    }

    /// A valid PNG of incompressible pixels, larger than `side * side * 3`.
    fn noise_png(side: u32) -> Vec<u8> {
        let mut state = 0x9E37_79B9_u32;
        let mut raw = std::io::Cursor::new(Vec::new());
        ImageBuffer::<Rgb<u8>, _>::from_fn(side, side, |_, _| {
            let mut channel = || {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                state as u8
            };
            Rgb([channel(), channel(), channel()])
        })
        .write_to(&mut raw, image::ImageFormat::Png)
        .unwrap();
        raw.into_inner()
    }

    /// Loopback origin serving fixed bodies by path and counting requests.
    /// The accept thread is detached; it ends with the test process.
    fn spawn_body_server(
        bodies: Vec<(&'static str, Vec<u8>)>,
    ) -> (String, std::sync::Arc<Mutex<HashMap<String, usize>>>) {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let counts = std::sync::Arc::new(Mutex::new(HashMap::new()));
        let served = std::sync::Arc::clone(&counts);
        let bodies: HashMap<_, _> = bodies.into_iter().collect();
        std::thread::spawn(move || {
            for stream in listener.incoming() {
                let Ok(mut stream) = stream else { continue };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                if reader.read_line(&mut request_line).is_err() {
                    continue;
                }
                loop {
                    let mut header = String::new();
                    match reader.read_line(&mut header) {
                        Ok(0) | Err(_) => break,
                        Ok(_) if header == "\r\n" => break,
                        Ok(_) => {}
                    }
                }
                let path = request_line.split_whitespace().nth(1).unwrap_or("/");
                *served.lock().unwrap().entry(path.to_string()).or_insert(0) += 1;
                let body = bodies.get(path).cloned().unwrap_or_default();
                let head = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: image/png\r\nContent-Length: {}\r\n\
                     Connection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(head.as_bytes());
                let _ = stream.write_all(&body);
            }
        });
        (base, counts)
    }

    fn prefetch_resolver(window: PrefetchWindow) -> PrefetchMediaResolver {
        PrefetchMediaResolver::with_window(Ok(30_000_000_000), window)
    }

    fn cached_urls(resolver: &PrefetchMediaResolver) -> HashSet<String> {
        resolver.cache.lock().unwrap().keys().cloned().collect()
    }

    /// The production window's shares sum to the documented aggregate, and one
    /// share never exceeds the per-item media bound resolve keeps.
    #[test]
    fn production_prefetch_window_reserves_equal_shares_of_the_budget() {
        let window = PrefetchWindow::PRODUCTION;
        assert_eq!(window.slots, PREFETCH_CONCURRENCY);
        assert_eq!(window.task_body_bytes, 128 * 1024 * 1024);
        assert_eq!(window.aggregate_body_bytes(), PREFETCH_WINDOW_BODY_BYTES);
        assert!(window.task_body_bytes <= MAX_MEDIA_BODY_BYTES);
    }

    /// A wave whose image exceeds the window share is throttled
    /// deterministically: with one slot the oversized image is admitted
    /// first, refused at its share and deferred, and the pass continues to
    /// warm the rest. Synchronous resolve then fetches the deferred image
    /// alone under the full media bound, so the run is not failed.
    #[test]
    fn prefetch_wave_past_the_window_share_defers_the_oversized_image() {
        let large = noise_png(64);
        let share = 4096;
        assert!(large.len() as u64 > share);
        let (base, counts) = spawn_body_server(vec![
            ("/large.png", large.clone()),
            ("/a.png", pixel_png()),
            ("/b.png", pixel_png()),
        ]);
        let [large_url, a_url, b_url] =
            ["/large.png", "/a.png", "/b.png"].map(|path| format!("{base}{path}"));
        let resolver = prefetch_resolver(PrefetchWindow {
            slots: 1,
            task_body_bytes: share,
        });
        resolver.prefetch(&[&large_url, &a_url, &b_url]);

        assert_eq!(
            cached_urls(&resolver),
            HashSet::from([a_url.clone(), b_url.clone()]),
            "the oversized image is deferred and the pass continues"
        );
        let resolved = resolver.resolve(MediaKind::Image, &large_url).unwrap();
        assert_eq!(resolved.as_ref(), pil_png_data_url(&large).as_bytes());
        let counts = counts.lock().unwrap();
        assert_eq!(
            counts.get("/large.png"),
            Some(&2),
            "deferred, then resolved"
        );
        assert_eq!(counts.get("/a.png"), Some(&1));
        assert_eq!(counts.get("/b.png"), Some(&1));
    }

    /// A wave within the window warms every image once; composition then
    /// reads the cache without another request.
    #[test]
    fn prefetch_wave_within_the_window_warms_every_image() {
        let large = noise_png(64);
        let (base, counts) = spawn_body_server(vec![
            ("/large.png", large.clone()),
            ("/a.png", pixel_png()),
            ("/b.png", pixel_png()),
        ]);
        let urls = ["/large.png", "/a.png", "/b.png"].map(|path| format!("{base}{path}"));
        let resolver = prefetch_resolver(PrefetchWindow {
            slots: 2,
            task_body_bytes: 1024 * 1024,
        });
        resolver.prefetch(&urls.each_ref().map(String::as_str));

        assert_eq!(cached_urls(&resolver), HashSet::from(urls.clone()));
        let resolved = resolver.resolve(MediaKind::Image, &urls[0]).unwrap();
        assert_eq!(resolved.as_ref(), pil_png_data_url(&large).as_bytes());
        let counts = counts.lock().unwrap();
        assert!(
            counts.values().all(|&count| count == 1),
            "every image fetched once: {counts:?}"
        );
    }

    /// Two oversized responses admitted at once are both deferred without
    /// stalling the pass, and synchronous resolve refetches each exactly once.
    #[test]
    fn prefetch_wave_defers_every_oversized_response_without_stalling() {
        let large_a = noise_png(64);
        let large_b = noise_png(48);
        let share = 4096;
        assert!(large_a.len() as u64 > share);
        assert!(large_b.len() as u64 > share);
        let (base, counts) = spawn_body_server(vec![
            ("/large-a.png", large_a.clone()),
            ("/large-b.png", large_b.clone()),
        ]);
        let [a_url, b_url] = ["/large-a.png", "/large-b.png"].map(|path| format!("{base}{path}"));
        let resolver = prefetch_resolver(PrefetchWindow {
            slots: 2,
            task_body_bytes: share,
        });
        // Returning at all is the no-stall assertion: neither oversized body
        // may hold its slot or the pass open.
        resolver.prefetch(&[&a_url, &b_url]);

        assert!(
            cached_urls(&resolver).is_empty(),
            "both oversized images are deferred, not cached"
        );
        assert_eq!(
            resolver.resolve(MediaKind::Image, &a_url).unwrap().as_ref(),
            pil_png_data_url(&large_a).as_bytes()
        );
        assert_eq!(
            resolver.resolve(MediaKind::Image, &b_url).unwrap().as_ref(),
            pil_png_data_url(&large_b).as_bytes()
        );
        let counts = counts.lock().unwrap();
        assert_eq!(
            counts.get("/large-a.png"),
            Some(&2),
            "deferred, then resolved"
        );
        assert_eq!(
            counts.get("/large-b.png"),
            Some(&2),
            "deferred, then resolved"
        );
    }

    #[cfg(unix)]
    fn make_fifo(path: &Path) {
        let c_path = std::ffi::CString::new(path.to_str().unwrap()).unwrap();
        // SAFETY: `c_path` is a valid NUL-terminated path for the call.
        assert_eq!(unsafe { libc::mkfifo(c_path.as_ptr(), 0o600) }, 0);
    }

    /// Hugging Face cache snapshots are symlinks into `blobs/`; local media
    /// must keep following them.
    #[cfg(unix)]
    #[test]
    fn local_media_follows_a_symlink_to_a_regular_file() {
        let directory = tempfile::tempdir().unwrap();
        let raw = pixel_png();
        let blob = directory.path().join("blob");
        std::fs::write(&blob, &raw).unwrap();
        let link = directory.path().join("pixel.png");
        std::os::unix::fs::symlink(&blob, &link).unwrap();
        for resolver in [
            &InlineMediaResolver as &dyn MediaResolver,
            &PrefetchMediaResolver::with_fetch_timeout(Ok(1_000_000_000)),
        ] {
            assert_eq!(
                resolver
                    .resolve(MediaKind::Image, link.to_str().unwrap())
                    .unwrap(),
                pil_png_data_url(&raw).as_bytes()
            );
        }
    }

    /// A writerless FIFO, or a symlink to one, is refused without blocking by
    /// the inline resolver and by the prefetch resolver's local-file path.
    #[cfg(unix)]
    #[test]
    fn local_media_refuses_a_fifo_and_a_symlink_to_one_without_blocking() {
        let directory = tempfile::tempdir().unwrap();
        let fifo = directory.path().join("fifo.png");
        make_fifo(&fifo);
        let link = directory.path().join("link.png");
        std::os::unix::fs::symlink(&fifo, &link).unwrap();
        for resolver in [
            &InlineMediaResolver as &dyn MediaResolver,
            &PrefetchMediaResolver::with_fetch_timeout(Ok(1_000_000_000)),
        ] {
            for path in [&fifo, &link] {
                let error = resolver
                    .resolve(MediaKind::Image, path.to_str().unwrap())
                    .unwrap_err();
                assert!(
                    matches!(&error, DatasetError::Io(io) if io.kind() == std::io::ErrorKind::InvalidData),
                    "{error}"
                );
                assert!(
                    matches!(&error, DatasetError::Io(io) if io.to_string().contains("not a regular file")),
                    "{error:?}"
                );
            }
        }
    }

    #[cfg(unix)]
    #[test]
    fn local_media_refuses_a_character_device() {
        for kind in [MediaKind::Image, MediaKind::Audio, MediaKind::Video] {
            let error = InlineMediaResolver.resolve(kind, "/dev/null").unwrap_err();
            assert!(
                matches!(&error, DatasetError::Io(io) if io.to_string().contains("not a regular file")),
                "{error:?}"
            );
        }
    }

    #[test]
    fn local_media_refuses_an_oversized_file_before_reading() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("large.mp4");
        std::fs::write(&path, vec![0_u8; 64]).unwrap();
        let error = read_local_media(&path, 16).unwrap_err();
        assert_eq!(error.kind(), std::io::ErrorKind::FileTooLarge);
        assert!(error.to_string().contains("64 bytes"), "{error}");
        assert_eq!(read_local_media(&path, 64).unwrap().len(), 64);
    }

    #[test]
    fn windows_style_paths_are_not_misclassified_as_urls() {
        let error = InlineMediaResolver
            .resolve(MediaKind::Image, r"C:\Users\missing.png")
            .unwrap_err();
        assert!(matches!(error, DatasetError::Io(_)));
    }

    /// An invalid `AIPERF_DATASET_MEDIA_DOWNLOAD_TIMEOUT` fail-closes every
    /// remote fetch with the validation message, matching the oracle's
    /// settings-validation refusal to run with a bad timeout.
    #[test]
    fn invalid_fetch_timeout_env_fails_closed() {
        let resolver =
            PrefetchMediaResolver::with_fetch_timeout(Err(invalid_media_fetch_timeout("\"fast\"")));
        let error = resolver
            .resolve(MediaKind::Image, "http://127.0.0.1:1/asset.png")
            .unwrap_err();
        let message = error.to_string();
        assert!(
            message.contains(MEDIA_FETCH_TIMEOUT_ENV),
            "error must name the env variable: {message}"
        );
        assert!(
            message.contains("http://127.0.0.1:1/asset.png"),
            "error must name the fetched URL: {message}"
        );
    }

    /// The env knob's parse contract matches the oracle's
    /// `MEDIA_DOWNLOAD_TIMEOUT`: seconds, 1.0..=100000.0, default 60.
    #[test]
    fn media_fetch_timeout_parsing_matches_oracle_contract() {
        assert_eq!(
            parse_media_fetch_timeout_ns("60").unwrap(),
            DEFAULT_MEDIA_FETCH_TIMEOUT_NS
        );
        assert_eq!(parse_media_fetch_timeout_ns("1.0").unwrap(), 1_000_000_000);
        assert_eq!(parse_media_fetch_timeout_ns("2.5").unwrap(), 2_500_000_000);
        assert_eq!(
            parse_media_fetch_timeout_ns("100000").unwrap(),
            100_000_000_000_000
        );
        assert_eq!(
            parse_media_fetch_timeout_ns(" 60 ").unwrap(),
            DEFAULT_MEDIA_FETCH_TIMEOUT_NS
        );
        for bad in ["", "fast", "0", "0.5", "-1", "100000.1", "NaN", "inf"] {
            let message = parse_media_fetch_timeout_ns(bad).unwrap_err();
            assert!(
                message.contains(MEDIA_FETCH_TIMEOUT_ENV),
                "rejection of {bad:?} must name the env variable: {message}"
            );
        }
    }
}
