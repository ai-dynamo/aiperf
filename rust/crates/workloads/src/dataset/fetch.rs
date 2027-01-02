// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Cache-aware remote dataset fetching over AIPerf's one HTTP stack.
//!
//! Public-data downloads use the same Clock-injected hyper transport as
//! inference dispatch. A dedicated current-thread runtime is created on a
//! blocking worker because the transport is intentionally `!Send`/`Rc`-based.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

use aiperf_core::clock::Clock;
use aiperf_core::clock::RealClock;
use aiperf_core::model::exchange::measure::RequestRecord;
use aiperf_core::model::exchange::measure::Response;
use aiperf_core::transport_http_wire::config::ClientConfig;
use aiperf_core::transport_http_wire::models::RequestConfig;
use aiperf_core::transport_http_wire::transport::http_transport::HttpTransport;
use async_trait::async_trait;
use bytes::Bytes;
use sha2::{Digest, Sha256};
use tracing::{debug, warn};

use crate::dataset::error::{DatasetError, DownloadError, Result, trim_python_space};
use crate::dataset::netrc;

/// Connect deadline for a remote dataset fetch, in clock-nanoseconds.
///
/// The remote-dataset reference session uses `ClientTimeout(total=None, sock_connect=30, sock_read=300)` (pinned ai-dynamo/aiperf @ a56e9873).
pub const DATASET_CONNECT_TIMEOUT_NS: i64 =
    (DEFAULT_DATASET_CONNECT_TIMEOUT_SECONDS * 1_000_000_000.0) as i64;

/// Per-read deadline for a remote dataset fetch, in clock-nanoseconds.
///
/// The oracle's `sock_read` is armed on the connection protocol, so it covers
/// the response head and every body chunk. The native transport has no single
/// knob for that, so this value is applied to both reads it must cover:
/// [`ClientConfig::response_head_timeout_ns`] and
/// [`ClientConfig::read_idle_timeout_ns`].
pub const DATASET_READ_TIMEOUT_NS: i64 =
    (DEFAULT_DATASET_READ_TIMEOUT_SECONDS * 1_000_000_000.0) as i64;

/// Documents the remote-dataset connect deadline override.
///
/// @env type: f64 seconds | off
/// @env default: const
/// @env description: Connect deadline for one remote dataset fetch (DNS, TCP, TLS, HTTP handshake), in seconds. The 30-second default mirrors Python AIPerf's `--input-file` and public-dataset URL-reference session (`open_session`, `sock_connect=30`). Every lane that downloads through the shared `HttpDatasetFetcher` uses this bound: the `--input-file` resolver, the public-dataset URL-reference resolver, public-dataset downloads (ShareGPT, Hugging Face files, SPEED-Bench), and the live online tokenizer resolver. The public-dataset and tokenizer lanes are a disclosed native deviation, not Python AIPerf parity: Python AIPerf bounds public-dataset downloads with a total-only 300-second `AioHttpClient` timeout and resolves tokenizers through `huggingface_hub`, so neither has a 30-second connect deadline. `off` (also `none` or `disabled`, case-insensitive) removes the deadline entirely. Unset uses the default; an empty, non-numeric, non-finite, out-of-range or non-Unicode value fails the fetch naming this variable rather than silently falling back to the default. Never applies to inference requests.
pub const DATASET_CONNECT_TIMEOUT_ENV: &str = "AIPERF_DATASET_REMOTE_CONNECT_TIMEOUT";
const DEFAULT_DATASET_CONNECT_TIMEOUT_SECONDS: f64 = 30.0;

/// Documents the remote-dataset per-read deadline override.
///
/// @env type: f64 seconds | off
/// @env default: const
/// @env description: Per-read deadline for one remote dataset fetch, in seconds: the wait for the response head and the maximum gap between body chunks. The 300-second default mirrors Python AIPerf's `--input-file` and public-dataset URL-reference session (`open_session`, `sock_read=300`). Every lane that downloads through the shared `HttpDatasetFetcher` uses this bound: the `--input-file` resolver, the public-dataset URL-reference resolver, public-dataset downloads (ShareGPT, Hugging Face files, SPEED-Bench), and the live online tokenizer resolver. The public-dataset and tokenizer lanes are a disclosed native deviation, not Python AIPerf parity: Python AIPerf bounds public-dataset downloads with a total-only 300-second `AioHttpClient` timeout (no separate head or idle bound) and resolves tokenizers through `huggingface_hub`, so neither has this 300-second per-read split; the native public-dataset lane also keeps the shared six-hour total where Python AIPerf's total is 300 seconds. The six-hour whole-request total still applies on every lane. `off` (also `none` or `disabled`, case-insensitive) removes both deadlines. Unset uses the default; an empty, non-numeric, non-finite, out-of-range or non-Unicode value fails the fetch naming this variable rather than silently falling back to the default. Never applies to inference requests.
pub const DATASET_READ_TIMEOUT_ENV: &str = "AIPERF_DATASET_REMOTE_READ_TIMEOUT";
const DEFAULT_DATASET_READ_TIMEOUT_SECONDS: f64 = 300.0;

/// Oracle accepted range for both overrides, in seconds.
const MIN_DATASET_TIMEOUT_SECS: f64 = 1.0;
/// See [`MIN_DATASET_TIMEOUT_SECS`].
const MAX_DATASET_TIMEOUT_SECS: f64 = 100_000.0;

/// Spellings that remove a dataset deadline entirely.
const DATASET_TIMEOUT_DISABLED: [&str; 3] = ["off", "none", "disabled"];

/// Resolve one dataset deadline from the process environment.
///
/// An invalid value is an error, not a fallback: a silently-ignored typo would
/// reintroduce an unbounded fetch, which is the defect these deadlines exist to
/// close. `off` is the only way to ask for no deadline, and it is deliberate.
fn dataset_timeout_ns(
    variable: &'static str,
    default_ns: i64,
) -> std::result::Result<Option<i64>, String> {
    match aiperf_core::env::read_raw(variable) {
        Ok(None) => Ok(Some(default_ns)),
        Ok(Some(raw)) => parse_dataset_timeout_ns(variable, &raw),
        Err(error) => Err(error.to_string()),
    }
}

fn parse_dataset_timeout_ns(
    variable: &'static str,
    raw: &str,
) -> std::result::Result<Option<i64>, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(invalid_dataset_timeout(variable, raw));
    }
    if DATASET_TIMEOUT_DISABLED
        .iter()
        .any(|spelling| trimmed.eq_ignore_ascii_case(spelling))
    {
        return Ok(None);
    }
    let seconds: f64 = trimmed
        .parse()
        .map_err(|_| invalid_dataset_timeout(variable, raw))?;
    // The range check also rejects NaN and infinities, which compare false.
    if !(MIN_DATASET_TIMEOUT_SECS..=MAX_DATASET_TIMEOUT_SECS).contains(&seconds) {
        return Err(invalid_dataset_timeout(variable, raw));
    }
    // seconds <= 100000 keeps the product far inside i64.
    Ok(Some((seconds * 1_000_000_000.0) as i64))
}

fn invalid_dataset_timeout(variable: &str, raw: &str) -> String {
    format!(
        "{variable} must be a number of seconds in \
         [{MIN_DATASET_TIMEOUT_SECS}, {MAX_DATASET_TIMEOUT_SECS}], or one of \
         {DATASET_TIMEOUT_DISABLED:?} to remove the deadline; got {raw:?}"
    )
}

/// The transport configuration every remote dataset fetch uses.
///
/// Mirrors the oracle's `open_session` timeouts
/// (`ClientTimeout(total=None, sock_connect=30, sock_read=300)`) by default, with
/// both deadlines overridable through
/// [`DATASET_CONNECT_TIMEOUT_ENV`]/[`DATASET_READ_TIMEOUT_ENV`] so a slow but
/// legitimate origin is not refused by a bound it cannot reach (pinned ai-dynamo/aiperf @ a56e9873).
///
/// One deliberate difference from the oracle: `total_timeout_ns` stays at the
/// shared six-hour default instead of the oracle's `None`. That is **stricter
/// than the oracle, not equivalent to it** — a per-read idle deadline does not
/// stop an indefinitely trickling body on either implementation (a chunk every
/// 299 s passes `sock_read` forever), so the oracle's open total is genuinely
/// unbounded there while this one is not. The six-hour total applies
/// independently of the connect/read deadlines. The shared oracle socket, pool, DNS and
/// force-close settings resolve through `ClientConfig::with_environment`; the
/// dataset-specific connect/read deadlines above remain independent.
pub fn dataset_client_config() -> std::result::Result<ClientConfig, String> {
    ClientConfig {
        connect_timeout_ns: dataset_timeout_ns(
            DATASET_CONNECT_TIMEOUT_ENV,
            DATASET_CONNECT_TIMEOUT_NS,
        )?,
        response_head_timeout_ns: dataset_timeout_ns(
            DATASET_READ_TIMEOUT_ENV,
            DATASET_READ_TIMEOUT_NS,
        )?,
        read_idle_timeout_ns: dataset_timeout_ns(
            DATASET_READ_TIMEOUT_ENV,
            DATASET_READ_TIMEOUT_NS,
        )?,
        max_response_body_bytes: Some(8_589_934_592),
        ..ClientConfig::default()
    }
    .with_environment()
    .map_err(|error| error.to_string())
}

/// The outcome of one dataset GET.
///
/// A conditional request the origin answers with `304 Not Modified` has no
/// body: [`Self::bytes`] is `None` and the caller's cached copy stands. The
/// validator is the origin's version of the representation (`etag:...` or
/// `lm:<last-modified>|<content-length>`), or `None` when it sent none — an
/// object with no validator cannot be revalidated, so a caller must download it
/// again rather than trust a cache entry.
#[derive(Debug, Clone)]
pub struct FetchOutcome {
    /// Response bytes, or `None` on `304 Not Modified`.
    pub bytes: Option<Bytes>,
    /// Validator the origin pinned this representation with.
    pub validator: Option<String>,
    /// Version evidence used only for parent/execution comparison. Unlike
    /// `validator`, this retains Last-Modified without a length so a later
    /// materialization GET can tolerate that omission without enabling warm
    /// revalidation.
    pub version: Option<String>,
    /// The dataset revision (`x-revision`) the origin reported, when it sent
    /// one.
    ///
    /// The Hugging Face Dataset Viewer sets this from the dataset's own
    /// repository revision, so it names the **dataset revision, not the
    /// conversion**. A Viewer-side re-conversion of the same revision keeps this
    /// value identical while the rows change. It is still the only stable
    /// identity the Viewer offers (it sends no `ETag` and no `Last-Modified`),
    /// so a page cache keyed on it is safe against a dataset-head move but not
    /// against a same-revision re-conversion.
    ///
    /// `None` when the response came from the cache (the entry was already keyed
    /// by the revision that produced it), when the origin sent no header, and on
    /// a `304 Not Modified`.
    pub revision: Option<String>,
    /// Whether [`Self::bytes`] came from the local cache rather than the
    /// network. A cache hit reports no revision because the entry is already
    /// keyed by one; a caller must not treat that as an observation of the
    /// origin's head.
    pub from_cache: bool,
}

/// Representation identity learned without downloading the whole object.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FetchMetadata {
    /// The origin's validator for warm conditional revalidation.
    pub validator: Option<String>,
    /// The representation identity pinned across prefix and materialization,
    /// including Last-Modified forms that cannot warm-revalidate alone.
    pub version: Option<String>,
}

/// Bounded retry policy for a dataset GET.
///
/// Only failures a retry may fix are retried: a `429`, a `5xx`, or a transport
/// failure with no HTTP status (a connect reset, a timeout, or a body that
/// ended early). A definite answer such as a `400` or `404` is surfaced
/// immediately. Three bounds apply — total attempts, the computed backoff, and
/// the cumulative time spent waiting. An origin that asks for a longer
/// `Retry-After` than the budget allows is not retried early: retrying before
/// the origin asked would invite another rejection, so the failure is surfaced
/// instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RetryPolicy {
    /// Total attempts, including the first.
    pub max_attempts: usize,
    /// Backoff before the first retry; doubled for each later retry.
    pub base_delay: Duration,
    /// Ceiling for a computed backoff.
    pub max_delay: Duration,
    /// Longest `Retry-After` this policy will honour.
    pub max_retry_after: Duration,
    /// Cumulative time this policy will spend waiting.
    pub max_total_delay: Duration,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        Self {
            max_attempts: 3,
            base_delay: Duration::from_secs(1),
            max_delay: Duration::from_secs(8),
            max_retry_after: Duration::from_secs(30),
            max_total_delay: Duration::from_secs(30),
        }
    }
}

impl RetryPolicy {
    /// The computed backoff before retry number `retry` (zero-based).
    fn backoff(&self, retry: usize) -> Duration {
        let factor = 1_u32 << retry.min(16);
        self.base_delay.saturating_mul(factor).min(self.max_delay)
    }
}

/// One GET attempt's result, with the retry decision it implies.
enum Attempt<T> {
    /// The attempt succeeded.
    Done(T),
    /// The attempt produced a definite failure that must not be retried.
    Failed(DatasetError),
    /// The attempt failed in a way a retry may fix.
    Transient {
        /// The error to surface if no retry succeeds.
        error: DatasetError,
        /// The origin's `Retry-After`, when it sent a usable one.
        retry_after: Option<Duration>,
    },
}

/// Run `attempt` until it answers terminally or the policy is exhausted.
///
/// `sleep` is injected so a test can exercise the schedule without waiting on a
/// real clock. Every attempt re-issues the same GET; a response that failed
/// mid-body yields no bytes, so a retry can never be combined with a partial
/// first response.
async fn with_transient_retry<T, F, Fut, S, SFut>(
    mut attempt: F,
    mut sleep: S,
    policy: RetryPolicy,
) -> Result<T>
where
    F: FnMut() -> Fut,
    Fut: std::future::Future<Output = Attempt<T>>,
    S: FnMut(Duration) -> SFut,
    SFut: std::future::Future<Output = ()>,
{
    let mut waited = Duration::ZERO;
    let mut retry = 0_usize;
    loop {
        match attempt().await {
            Attempt::Done(value) => return Ok(value),
            Attempt::Failed(error) => return Err(error),
            Attempt::Transient { error, retry_after } => {
                if retry + 1 >= policy.max_attempts {
                    return Err(error);
                }
                let delay = match retry_after {
                    Some(after) => {
                        if after > policy.max_retry_after
                            || waited.saturating_add(after) > policy.max_total_delay
                        {
                            return Err(error);
                        }
                        after
                    }
                    None => {
                        let delay = policy.backoff(retry);
                        if waited.saturating_add(delay) > policy.max_total_delay {
                            return Err(error);
                        }
                        delay
                    }
                };
                warn!(
                    attempt = retry + 1,
                    total = policy.max_attempts,
                    delay_ms = delay.as_millis(),
                    error = %error,
                    "dataset fetch failed transiently and will be retried"
                );
                sleep(delay).await;
                waited = waited.saturating_add(delay);
                retry += 1;
            }
        }
    }
}

/// Remote byte-fetching extension point used by URL and Hugging Face sources.
#[async_trait]
pub trait DatasetFetcher: Send + Sync {
    /// Fetch `url`, optionally authenticating with `bearer_token`, and cache the
    /// exact response bytes under `cache_key`.
    async fn fetch(&self, url: &str, cache_key: &str, bearer_token: Option<&str>) -> Result<Bytes>;

    /// Fetch `url` without consulting or populating any cache.
    ///
    /// For answers that must be fresh on every call (Hub existence checks and
    /// searches). Required so no implementation silently caches them through a
    /// default that delegates to [`Self::fetch`].
    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes>;

    /// Fetch `url`, revalidating with `validator` when one is supplied.
    ///
    /// `validator` is a version this method returned earlier. With one, the
    /// request carries `If-None-Match` / `If-Modified-Since` and a
    /// `304 Not Modified` answer returns [`FetchOutcome::bytes`] `None`.
    ///
    /// The default performs an unconditional fetch and reports no validator: an
    /// injected or in-memory fetcher cannot revalidate, so its caller treats the
    /// source as unversioned and downloads it again — the documented behavior
    /// for an origin that sends no validator. A real transport overrides this.
    async fn fetch_conditional(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        _validator: Option<&str>,
        max_response_body_bytes: Option<u64>,
    ) -> Result<FetchOutcome> {
        Ok(FetchOutcome {
            bytes: Some(
                self.fetch_uncached(url, bearer_token, max_response_body_bytes)
                    .await?,
            ),
            validator: None,
            version: None,
            revision: None,
            from_cache: false,
        })
    }

    /// Read representation metadata with one transport attempt.
    ///
    /// The default reports no independent metadata so injected fetchers retain
    /// their existing request sequence. The production fetcher uses HEAD and
    /// the oracle's narrow Range `0-0` fallback instead.
    async fn fetch_metadata(&self, url: &str, bearer_token: Option<&str>) -> Result<FetchMetadata> {
        let _ = (url, bearer_token);
        Ok(FetchMetadata {
            validator: None,
            version: None,
        })
    }

    /// Fetch at most `max_bytes` bytes from the start of `url`, caching them
    /// under `cache_key`.
    ///
    /// A whole-document source whose read a row cap bounds can ask for a prefix
    /// instead of the whole representation. The default fetches the whole
    /// object, which is always a valid (larger) answer, so an injected fetcher
    /// keeps working; [`HttpDatasetFetcher`] issues an HTTP `Range` request.
    /// Its short `206` responses are complete only when `Content-Range` proves
    /// the representation ended; an incomplete short body is an error.
    ///
    /// `cache_key` MUST differ from the full-document key. The bytes stored are
    /// a prefix, and serving them under the full key would present a partial
    /// document as the whole representation — see [`ranged_cache_key`]. An empty
    /// key bypasses both cache reads and writes for a version-sensitive probe.
    async fn fetch_prefix(
        &self,
        url: &str,
        cache_key: &str,
        bearer_token: Option<&str>,
        max_bytes: u64,
    ) -> Result<Bytes> {
        let _ = max_bytes;
        self.fetch(url, cache_key, bearer_token).await
    }

    /// Fetch a prefix with one transport attempt. The outer remote resolver
    /// owns retry authority for this operation; other prefix callers retain
    /// [`Self::fetch_prefix`]'s bounded retry policy.
    async fn fetch_prefix_once(
        &self,
        url: &str,
        cache_key: &str,
        bearer_token: Option<&str>,
        max_bytes: u64,
    ) -> Result<FetchOutcome> {
        let bytes = self
            .fetch_prefix(url, cache_key, bearer_token, max_bytes)
            .await?;
        Ok(FetchOutcome {
            bytes: Some(bytes),
            validator: None,
            version: None,
            revision: None,
            from_cache: false,
        })
    }

    /// Fetch `url` with bounded retry for transient failures, optionally caching.
    ///
    /// `cache_key` is `None` when the source has no stable content identity (an
    /// unpinned branch head). Such a response is never read from or written to
    /// the persistent cache: a permanent exact-byte entry would serve stale
    /// bytes forever. A `Some` key caches exactly as [`Self::fetch`] does.
    ///
    /// The default delegates to [`Self::fetch`] / [`Self::fetch_uncached`] with
    /// no retry, so an injected or in-memory fetcher keeps its exact behavior.
    /// A real transport overrides this with the bounded retry policy.
    async fn fetch_retrying(
        &self,
        url: &str,
        cache_key: Option<&str>,
        bearer_token: Option<&str>,
        max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        match cache_key {
            Some(cache_key) => self.fetch(url, cache_key, bearer_token).await,
            None => {
                self.fetch_uncached(url, bearer_token, max_response_body_bytes)
                    .await
            }
        }
    }

    /// Read-or-fetch `url`, reporting the dataset revision the origin served.
    ///
    /// A caller that must learn the origin's own identity (`x-revision` on the
    /// Hugging Face Dataset Viewer's `/rows`) uses this to fetch the first page
    /// fresh and read the revision off the response. A cache hit reports
    /// `revision: None` with `from_cache: true`; the entry was keyed by the
    /// revision that produced it, so there is nothing new to learn.
    ///
    /// The real transport ([`HttpDatasetFetcher`]) overrides this as
    /// **read-or-fetch**: it never writes, and the caller persists through
    /// [`Self::persist_cache_entry`] only after it has validated the response.
    /// The default below delegates to [`Self::fetch_retrying`]: an injected
    /// fetcher owns its own cache policy, so if that fetcher caches, the
    /// delegated call still writes. Callers that require persist-after-validate
    /// therefore rely on the real transport's contract; an injected fetcher is
    /// test scaffolding and is expected to model it.
    async fn fetch_retrying_revisioned(
        &self,
        url: &str,
        cache_key: Option<&str>,
        bearer_token: Option<&str>,
    ) -> Result<FetchOutcome> {
        Ok(FetchOutcome {
            bytes: Some(
                self.fetch_retrying(url, cache_key, bearer_token, None)
                    .await?,
            ),
            validator: None,
            version: None,
            revision: None,
            from_cache: false,
        })
    }

    /// Persist `bytes` under `cache_key` in this fetcher's cache.
    ///
    /// The default writes nothing: an injected or in-memory fetcher owns its
    /// own cache policy. [`HttpDatasetFetcher`] writes the exact bytes and their
    /// sha256 sidecar.
    async fn persist_cache_entry(&self, cache_key: &str, bytes: &[u8]) -> Result<()> {
        let _ = (cache_key, bytes);
        Ok(())
    }

    /// Whether revision-pinned Parquet/JSONL may stream through `hf-hub` instead
    /// of [`Self::fetch`].
    ///
    /// The default is `false` so injected fetchers (tests, custom caches) remain
    /// the exclusive download path. [`HttpDatasetFetcher`] opts in so production
    /// can stream giant shards without loading them into memory.
    fn allows_hf_hub_streaming(&self) -> bool {
        false
    }

    /// Read the verified cache entry stored under `cache_key`, at most `limit`
    /// bytes, without starting any transport.
    ///
    /// Cache-only acquisition reads revision metadata through this. The
    /// default reports a miss: a fetcher with no persistent verified cache
    /// cannot prove an entry, so a cache-only caller fails closed instead of
    /// fetching. [`HttpDatasetFetcher`] serves its checksummed cache.
    fn cached_entry(&self, cache_key: &str, limit: u64) -> Option<Bytes> {
        let _ = (cache_key, limit);
        None
    }
}

/// Native hyper fetcher with a persistent on-disk exact-byte cache.
#[derive(Debug, Clone)]
pub struct HttpDatasetFetcher {
    cache_directory: PathBuf,
    /// Whether this lane may read the ambient `.netrc` credential.
    ///
    /// The public-dataset lane follows [`trust_env_enabled`] (the oracle's
    /// `AioHttpClient` default is `trust_env=False`). A lane the oracle opens
    /// with `trust_env=True` unconditionally — the remote `--input-file` lane
    /// (the oracle's remote-dataset fetch module) — opts in with
    /// [`Self::with_trust_env`].
    trust_env: bool,
    /// The dedicated transport thread, started on the first download.
    ///
    /// Shared by every clone so the transport's connection pool, DNS cache,
    /// and TLS session store survive across downloads instead of being rebuilt
    /// per request. The transport is `!Send`, so it lives on its own thread
    /// rather than on the caller's runtime.
    worker: Arc<OnceLock<std::result::Result<FetchWorker, String>>>,
    /// The `AIPERF_DATASET_ACCEPT_ENCODING` decision, resolved once here so an
    /// unsupported coding fails at the first download, before any cache probe,
    /// regardless of cache state.
    accept_encoding: std::result::Result<bool, String>,
    /// Test-only witness for a worker's terminal reply, keyed by request URL.
    #[cfg(any(test, feature = "test-util"))]
    job_completion: Option<(String, Arc<tokio::sync::Notify>)>,
}

impl HttpDatasetFetcher {
    /// Store downloads beneath `cache_directory`.
    ///
    /// The ambient `.netrc` credential is consulted only when
    /// `AIPERF_HTTP_TRUST_ENV` is true, matching the oracle's public-dataset
    /// session. A lane that the oracle opens with `trust_env=True`
    /// unconditionally opts in with [`Self::with_trust_env`].
    pub fn new(cache_directory: impl Into<PathBuf>) -> Self {
        Self {
            cache_directory: cache_directory.into(),
            trust_env: trust_env_enabled(),
            worker: Arc::new(OnceLock::new()),
            accept_encoding: dataset_accept_gzip_enabled(),
            #[cfg(any(test, feature = "test-util"))]
            job_completion: None,
        }
    }

    /// Override the ambient-credential policy for this lane.
    ///
    /// A lane the oracle opens with `trust_env=True` unconditionally — the
    /// remote `--input-file` lane — calls this with `true`, so it reads
    /// `.netrc` without an operator opt-in.
    #[must_use]
    pub fn with_trust_env(mut self, trust_env: bool) -> Self {
        self.trust_env = trust_env;
        self
    }

    /// Witness a worker's terminal reply for one URL in cancellation tests.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    #[must_use]
    pub fn with_job_completion_for_test(
        mut self,
        url: impl Into<String>,
        completion: Arc<tokio::sync::Notify>,
    ) -> Self {
        self.job_completion = Some((url.into(), completion));
        self
    }

    /// Observe the actual cache entry selected by native boundary fixtures.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn probe_cache_path(&self, cache_key: &str) -> PathBuf {
        self.cache_path(cache_key)
    }

    /// Seed a cache entry as if `cache_key` had already been downloaded.
    ///
    /// Boundary fixtures that must not touch the network seed through this
    /// seam so the entry carries the same checksummed sidecar a real download
    /// writes; hand-writing the bytes alone would be a miss.
    #[cfg(any(test, feature = "test-util"))]
    #[doc(hidden)]
    pub fn seed_cache_entry(&self, cache_key: &str, bytes: &[u8]) -> Result<()> {
        persist_cache(&self.cache_path(cache_key), &Bytes::copy_from_slice(bytes))
    }

    /// Read a checksummed cache entry without starting transport or fetching.
    ///
    /// Both files are opened no-follow and bounded. Missing, oversized, stale
    /// or corrupt entries are cache misses, never permission to go online.
    pub fn cached_bytes_by_key(&self, cache_key: &str, limit: u64) -> Option<Bytes> {
        use aiperf_core::fsio::artifact_file::read_no_follow_bounded;
        let path = self.cache_path(cache_key);
        let sidecar = read_no_follow_bounded(&sidecar_path(&path), 4096).ok()?;
        let entry: CacheEntry = serde_json::from_slice(&sidecar).ok()?;
        if entry.version != CACHE_ENTRY_VERSION || entry.size_bytes > limit {
            return None;
        }
        let bytes = read_no_follow_bounded(&path, limit).ok()?;
        (entry.size_bytes == bytes.len() as u64 && entry.sha256 == sha256_hex(&bytes))
            .then(|| Bytes::from(bytes))
    }

    fn cache_path(&self, cache_key: &str) -> PathBuf {
        let digest = blake3::hash(cache_key.as_bytes()).to_hex();
        self.cache_directory.join(digest.as_str())
    }

    /// Reject an unsupported `AIPERF_DATASET_ACCEPT_ENCODING` before any cache
    /// probe, so a typo cannot proceed on a warm cache and fail only on a cold
    /// one.
    fn accept_encoding(&self) -> Result<()> {
        self.accept_encoding
            .clone()
            .map(|_| ())
            .map_err(DatasetError::Validation)
    }

    /// The shared transport thread, started on first use.
    ///
    /// A failed thread start is remembered and reported on every later call
    /// rather than retried: the download lane has no transport to fall back to,
    /// so the caller must see the failure instead of a silent per-request
    /// transport rebuild.
    fn worker(&self) -> Result<&FetchWorker> {
        let worker = self.worker.get_or_init(|| {
            FetchWorker::spawn(
                self.accept_encoding.clone(),
                #[cfg(any(test, feature = "test-util"))]
                self.job_completion.clone(),
            )
            .map_err(|error| format!("failed to start the dataset download worker: {error}"))
        });
        match worker {
            Ok(worker) => Ok(worker),
            Err(message) => Err(DatasetError::Validation(message.clone())),
        }
    }

    /// The verified bytes at `cache_path`, or `None` on a miss.
    ///
    /// Reading and hashing a cached payload is blocking work: a large download
    /// would stall the executor thread for the length of the SHA-256 pass, so
    /// the whole probe runs on the blocking pool.
    async fn cached_bytes(&self, cache_path: &Path) -> Result<Option<Bytes>> {
        let probe_path = cache_path.to_path_buf();
        tokio::task::spawn_blocking(move || read_verified_cache(&probe_path))
            .await
            .map_err(|error| {
                DatasetError::Validation(format!("dataset cache probe task failed: {error}"))
            })
    }

    /// Queue one download on the shared transport thread.
    async fn download(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        validator: Option<&str>,
        range: Option<(u64, u64)>,
        retry: Option<RetryPolicy>,
        max_response_body_bytes: Option<u64>,
    ) -> Result<FetchOutcome> {
        self.accept_encoding()?;
        self.worker()?
            .submit(
                url.to_owned(),
                FetchRequestOptions {
                    bearer_token: bearer_token.map(str::to_owned),
                    trust_env: self.trust_env,
                    validator: validator.map(str::to_owned),
                    range,
                    retry,
                    max_response_body_bytes,
                },
            )
            .await
    }
}

/// Name of the environment variable backing the HTTP dataset fetcher's cache
/// directory resolved by [`HttpDatasetFetcher::default`].
///
/// @env type: path
/// @env default: const
/// @env description: Cache directory for the native HTTP dataset fetcher (ShareGPT and other URL-sourced public datasets, and the Hugging Face Dataset Viewer `/rows` page cache keyed by the dataset revision). Page-cache entries are not automatically evicted; remove old entries to reclaim disk. Path-typed (read as a raw OS string, so a non-Unicode value stays usable). Unset or empty defaults to the CWD-relative `.cache/aiperf/datasets-rust`; the SPEED-Bench cache root derives `<override>/speed-bench/v1.1` (default `.cache/aiperf/datasets/speed-bench/v1.1`). Kubernetes manifests must point it at a writable mount.
const DATASET_CACHE_DIR_ENV: &str = "AIPERF_DATASET_CACHE_DIR";
const DEFAULT_DATASET_CACHE_DIR: &str = ".cache/aiperf/datasets-rust";

/// Reads `DATASET_CACHE_DIR_ENV`: a set-and-non-empty value is the raw
/// override; unset or empty returns `None` (the same filter
/// [`HttpDatasetFetcher::default`] applies). Shared by every dataset cache
/// root that derives from the override — the SPEED-Bench root derives
/// `<override>/speed-bench/v1.1`, exactly like the oracle's
/// `SPEED_BENCH_CACHE_DIR = AIPERF_DATASET_CACHE_DIR / "speed-bench" / "v1.1"`.
pub fn dataset_cache_dir_override() -> Option<std::ffi::OsString> {
    aiperf_core::env::read_raw_os(DATASET_CACHE_DIR_ENV).filter(|value| !value.is_empty())
}

/// Environment variable that opts a dataset download into `Accept-Encoding: gzip`.
///
/// @env type: enum
/// @env default: const
/// @env description: Content coding the `HttpDatasetFetcher` download lanes advertise. `identity` (the default) sends no `Accept-Encoding` header, matching the reference client, which passes `skip_auto_headers=[\"Accept-Encoding\"]`. `gzip` advertises `Accept-Encoding: gzip`, so a Dataset Viewer may compress a `/rows` page; the response decoder inflates gzip and the decoded bytes are identical. This is a bandwidth capability, not a speedup: on a large public dataset it moved fewer bytes but made the fetch slower, because the Dataset Viewer's response generation rather than the transfer dominates. It covers every lane that fetches through `HttpDatasetFetcher`: the public-dataset download lane, the `--input-file https://` resolve lane, and the live online tokenizer resolver. Media prefetch, S3, and the remote-ref `https://` object lane keep identity. The coding is preserved across every foreign redirect hop to the CDN. Independently of this variable, a response declaring a coding other than gzip or identity fails closed before caching on these lanes. Matching is trimmed and case-insensitive, and an empty value is accepted as `identity`; any other value, and a non-Unicode value, fails closed at the first download, before any cache probe, because only gzip is decoded. A byte-range request never advertises a coding. A non-UTF8 `Content-Encoding`, and a repeated `Content-Encoding` line whose last value is gzip, escape the fail-closed check. The measured tradeoff and the residual risks are documented with the HTTP transport.
const DATASET_ACCEPT_ENCODING_ENV: &str = "AIPERF_DATASET_ACCEPT_ENCODING";
const DEFAULT_DATASET_ACCEPT_ENCODING: &str = "identity";

/// Whether a dataset download advertises `Accept-Encoding: gzip`.
///
/// Identity is the default; advertising gzip requires explicit opt-in.
/// An unrecognized or non-Unicode value fails closed because the decoder
/// supports only gzip: advertising `br` or `zstd` would request undecodable bytes.
fn dataset_accept_gzip_enabled() -> std::result::Result<bool, String> {
    let raw = aiperf_core::env::read_raw(DATASET_ACCEPT_ENCODING_ENV)
        .map_err(|error| error.to_string())?;
    let raw = raw.as_deref().unwrap_or(DEFAULT_DATASET_ACCEPT_ENCODING);
    match raw.trim().to_ascii_lowercase().as_str() {
        "" | DEFAULT_DATASET_ACCEPT_ENCODING => Ok(false),
        "gzip" => Ok(true),
        other => Err(format!(
            "{DATASET_ACCEPT_ENCODING_ENV}={other:?} is not supported: the dataset \
             response decoder inflates only gzip; use `gzip` or `identity`"
        )),
    }
}

/// Whether the public-dataset download lane may read ambient credentials.
///
/// The oracle builds its public-dataset client without an explicit
/// `trust_env`, so the session uses `AioHttpDefaults.TRUST_ENV`
/// (from its aiohttp transport module), which is
/// `Environment.HTTP.TRUST_ENV` — `False` by default
/// (the oracle's environment defaults). aiohttp therefore does not
/// read `.netrc` for a public dataset unless the operator opts in. This is a
/// credential boundary, so it fails closed: an unset, empty, or unparseable
/// value is `false`. [`aiperf_core::env::http_trust_env`] is the shared lenient read
/// the media and metrics lanes also use; benchmark traffic reads the same
/// switch strictly through the Config-v2 overlay.
fn trust_env_enabled() -> bool {
    aiperf_core::env::http_trust_env()
}

impl Default for HttpDatasetFetcher {
    fn default() -> Self {
        // A set-but-empty value (the common Helm/podTemplate gotcha) is not a
        // path: fall back to the default rather than caching into the CWD
        // root itself.
        let cache_directory = dataset_cache_dir_override()
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(DEFAULT_DATASET_CACHE_DIR));
        Self::new(cache_directory)
    }
}

impl HttpDatasetFetcher {
    /// Apply the production cache custody around one caller-selected download.
    /// The test transport uses this same helper, so no-response coverage also
    /// exercises the real cache read and publication path.
    async fn fetch_cached_with(
        &self,
        cache_key: &str,
        download: impl std::future::Future<Output = Result<Bytes>>,
    ) -> Result<Bytes> {
        self.accept_encoding()?;
        let cache_path = self.cache_path(cache_key);
        if let Some(bytes) = self.cached_bytes(&cache_path).await? {
            return Ok(bytes);
        }
        let bytes = download.await?;
        persist_cache(&cache_path, &bytes)?;
        Ok(bytes)
    }

    async fn fetch_cached(
        &self,
        url: &str,
        cache_key: &str,
        bearer_token: Option<&str>,
    ) -> Result<Bytes> {
        self.fetch_cached_with(cache_key, self.fetch_uncached(url, bearer_token, None))
            .await
    }

    #[cfg(test)]
    async fn fetch_with_transport_for_test(
        &self,
        url: &str,
        cache_key: &str,
        transport: &dyn FetchTransport,
    ) -> Result<Bytes> {
        let download = async {
            fetch_recorded_outcome(
                transport,
                url.to_owned(),
                FetchRequestOptions {
                    trust_env: self.trust_env,
                    ..FetchRequestOptions::default()
                },
            )
            .await?
            .bytes
            .ok_or_else(unconditional_304_error)
        };
        self.fetch_cached_with(cache_key, download).await
    }
}

#[async_trait]
impl DatasetFetcher for HttpDatasetFetcher {
    async fn fetch(&self, url: &str, cache_key: &str, bearer_token: Option<&str>) -> Result<Bytes> {
        self.fetch_cached(url, cache_key, bearer_token).await
    }

    async fn fetch_uncached(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        let outcome = self
            .fetch_conditional(url, bearer_token, None, max_response_body_bytes)
            .await?;
        outcome.bytes.ok_or_else(unconditional_304_error)
    }

    async fn fetch_conditional(
        &self,
        url: &str,
        bearer_token: Option<&str>,
        validator: Option<&str>,
        max_response_body_bytes: Option<u64>,
    ) -> Result<FetchOutcome> {
        self.download(
            url,
            bearer_token,
            validator,
            None,
            None,
            max_response_body_bytes,
        )
        .await
    }

    async fn fetch_metadata(&self, url: &str, bearer_token: Option<&str>) -> Result<FetchMetadata> {
        self.accept_encoding()?;
        self.worker()?
            .submit_metadata(
                url.to_owned(),
                bearer_token.map(str::to_owned),
                self.trust_env,
            )
            .await
    }

    async fn fetch_retrying(
        &self,
        url: &str,
        cache_key: Option<&str>,
        bearer_token: Option<&str>,
        max_response_body_bytes: Option<u64>,
    ) -> Result<Bytes> {
        self.accept_encoding()?;
        let cache_path = cache_key.map(|key| self.cache_path(key));
        if let (Some(key), Some(limit)) = (cache_key, max_response_body_bytes) {
            if let Some(bytes) = self.cached_bytes_by_key(key, limit) {
                return Ok(bytes);
            }
        } else if let Some(path) = cache_path.as_deref()
            && let Some(bytes) = self.cached_bytes(path).await?
        {
            return Ok(bytes);
        }
        let outcome = self
            .download(
                url,
                bearer_token,
                None,
                None,
                Some(RetryPolicy::default()),
                max_response_body_bytes,
            )
            .await?;
        let bytes = outcome.bytes.ok_or_else(unconditional_304_error)?;
        if let Some(path) = cache_path.as_deref() {
            persist_cache(path, &bytes)?;
        }
        Ok(bytes)
    }

    /// Read-or-fetch only: this override never writes the cache. The caller
    /// persists through [`DatasetFetcher::persist_cache_entry`] after it has
    /// validated the response, so a page the caller rejects is never written.
    async fn fetch_retrying_revisioned(
        &self,
        url: &str,
        cache_key: Option<&str>,
        bearer_token: Option<&str>,
    ) -> Result<FetchOutcome> {
        self.accept_encoding()?;
        let cache_path = cache_key.map(|key| self.cache_path(key));
        if let Some(path) = cache_path.as_deref()
            && let Some(bytes) = self.cached_bytes(path).await?
        {
            // A hit is already keyed by the revision that produced it, so there
            // is no revision to report and the caller must not treat it as a
            // fresh observation of the origin's head.
            return Ok(FetchOutcome {
                bytes: Some(bytes),
                validator: None,
                version: None,
                revision: None,
                from_cache: true,
            });
        }
        let outcome = self
            .download(
                url,
                bearer_token,
                None,
                None,
                Some(RetryPolicy::default()),
                None,
            )
            .await?;
        let bytes = outcome.bytes.ok_or_else(unconditional_304_error)?;
        // Validation belongs to the caller, which knows the dataset, subset and
        // split the key names. This method only reports what the origin served;
        // it never writes the cache, so a mismatched response cannot be
        // persisted under a key it does not match.
        Ok(FetchOutcome {
            bytes: Some(bytes),
            validator: None,
            version: None,
            revision: outcome.revision,
            from_cache: false,
        })
    }

    async fn persist_cache_entry(&self, cache_key: &str, bytes: &[u8]) -> Result<()> {
        persist_cache(&self.cache_path(cache_key), &Bytes::copy_from_slice(bytes))
    }

    async fn fetch_prefix(
        &self,
        url: &str,
        cache_key: &str,
        bearer_token: Option<&str>,
        max_bytes: u64,
    ) -> Result<Bytes> {
        self.accept_encoding()?;
        if !cache_key.is_empty() {
            let cache_path = self.cache_path(cache_key);
            // Same probe as `fetch`: hashing a cached payload is blocking work.
            let cached = tokio::task::spawn_blocking(move || read_verified_cache(&cache_path))
                .await
                .map_err(|error| {
                    DatasetError::Validation(format!("dataset cache probe task failed: {error}"))
                })?;
            if let Some(bytes) = cached {
                return Ok(bytes);
            }
        }
        // An empty prefix is not a request worth sending; the caller's scan
        // would only ask for a wider window.
        let end = max_bytes.saturating_sub(1);
        // A prefix is an ordinary external GET, so it gets the same bounded
        // retry as every other dataset download. Without it a single transient
        // `429`/`5xx`/reset failed the whole capped load, even though the
        // request is idempotent and a retry re-issues exactly the same GET.
        let outcome = self
            .download(
                url,
                bearer_token,
                None,
                Some((0, end)),
                Some(RetryPolicy::default()),
                None,
            )
            .await?;
        let bytes = outcome.bytes.ok_or_else(unconditional_304_error)?;
        if !cache_key.is_empty() {
            persist_cache(&self.cache_path(cache_key), &bytes)?;
        }
        Ok(bytes)
    }

    async fn fetch_prefix_once(
        &self,
        url: &str,
        _cache_key: &str,
        bearer_token: Option<&str>,
        max_bytes: u64,
    ) -> Result<FetchOutcome> {
        self.accept_encoding()?;
        let end = max_bytes.saturating_sub(1);
        self.download(url, bearer_token, None, Some((0, end)), None, None)
            .await
    }

    fn allows_hf_hub_streaming(&self) -> bool {
        true
    }

    fn cached_entry(&self, cache_key: &str, limit: u64) -> Option<Bytes> {
        self.cached_bytes_by_key(cache_key, limit)
    }
}

/// The cache key of a byte-range prefix of `url`.
///
/// A prefix is not the whole representation, so it must never share the
/// full-document key: [`read_verified_cache`] would otherwise serve a partial
/// document to an uncapped run, and the sidecar's digest would vouch for the
/// truncation. The key spells the exact inclusive byte range it covers, so two
/// caps that fetch the same window share one entry and a wider window gets its
/// own.
pub fn ranged_cache_key(url: &str, start: u64, end: u64) -> String {
    format!("range={start}-{end}\n{url}")
}

/// Per-request GET seam for byte fetching through the shared HTTP transport.
///
/// Kept injectable so refusal and response ordering can be tested without a
/// network; real-transport loopback tests cover the redirect policy itself.
/// `?Send` because the underlying [`HttpTransport`] is intentionally `!Send` and
/// runs on a current-thread `LocalSet`.
#[async_trait(?Send)]
trait FetchTransport {
    /// Dispatch one GET and return its terminal record.
    async fn get(&self, request: &RequestConfig) -> RequestRecord;

    /// Dispatch one HEAD. Test transports that only model GET retain that
    /// behavior through this default; the production transport overrides it.
    async fn head(&self, request: &RequestConfig) -> RequestRecord {
        self.get(request).await
    }
}

#[async_trait(?Send)]
impl FetchTransport for HttpTransport {
    async fn get(&self, request: &RequestConfig) -> RequestRecord {
        HttpTransport::get_dataset(self, request).await
    }

    async fn head(&self, request: &RequestConfig) -> RequestRecord {
        HttpTransport::head_dataset(self, request).await
    }
}

/// One queued download for the shared transport thread.
struct FetchJob {
    url: String,
    bearer_token: Option<String>,
    trust_env: bool,
    validator: Option<String>,
    /// Inclusive first/last byte offsets for a prefix request, or `None` for a
    /// whole-representation download.
    range: Option<(u64, u64)>,
    /// Bounded retry policy, or `None` for a single attempt.
    retry: Option<RetryPolicy>,
    max_response_body_bytes: Option<u64>,
    /// Read only representation metadata through HEAD/Range fallback.
    metadata: bool,
    reply: tokio::sync::oneshot::Sender<Result<FetchOutcome>>,
    #[cfg(any(test, feature = "test-util"))]
    job_completion: Option<(String, Arc<tokio::sync::Notify>)>,
}

/// Owned options for one dataset download request.
#[derive(Default)]
struct FetchRequestOptions {
    bearer_token: Option<String>,
    trust_env: bool,
    validator: Option<String>,
    range: Option<(u64, u64)>,
    retry: Option<RetryPolicy>,
    max_response_body_bytes: Option<u64>,
}

/// Handle to the thread that owns the dataset transport.
///
/// [`HttpTransport`] is intentionally `!Send` (`Rc`-based), so it cannot run on
/// the caller's runtime. One long-lived current-thread runtime keeps the
/// transport — and therefore its connection pool, DNS cache, and TLS session
/// store — alive across downloads. Building a fresh runtime and transport per
/// request, as this fetcher used to, threw that state away and paid a new TCP
/// and TLS handshake on every page.
#[derive(Debug)]
struct FetchWorker {
    jobs: tokio::sync::mpsc::UnboundedSender<FetchJob>,
    /// A configuration error that must fail every download closed, including
    /// invalid deadline overrides and unsupported `AIPERF_DATASET_ACCEPT_ENCODING`.
    /// Retained on the handle so every submit names the offending variable.
    config_error: Option<String>,
    #[cfg(any(test, feature = "test-util"))]
    job_completion: Option<(String, Arc<tokio::sync::Notify>)>,
}

impl FetchWorker {
    fn spawn(
        accept_encoding: std::result::Result<bool, String>,
        #[cfg(any(test, feature = "test-util"))] job_completion: Option<(
            String,
            Arc<tokio::sync::Notify>,
        )>,
    ) -> std::io::Result<Self> {
        let (jobs, receiver) = tokio::sync::mpsc::unbounded_channel();
        // Resolve all configuration before spawning: every submit must retain
        // the same variable-naming error, even after the first failed download.
        let (accept_gzip, client_config) = match accept_encoding
            .and_then(|gzip| dataset_client_config().map(|config| (gzip, config)))
        {
            Ok(config) => config,
            Err(message) => {
                return Ok(Self {
                    jobs,
                    config_error: Some(message),
                    #[cfg(any(test, feature = "test-util"))]
                    job_completion,
                });
            }
        };
        // The handle is dropped on purpose: the thread exits when the last
        // sender is dropped, so no join is needed and the fetcher's `Drop`
        // never blocks the caller's runtime.
        let _thread = std::thread::Builder::new()
            .name("aiperf-dataset-fetch".to_owned())
            .spawn(move || run_fetch_worker(receiver, accept_gzip, client_config))?;
        Ok(Self {
            jobs,
            config_error: None,
            #[cfg(any(test, feature = "test-util"))]
            job_completion,
        })
    }

    /// Queue one download and await its outcome.
    async fn submit(&self, url: String, options: FetchRequestOptions) -> Result<FetchOutcome> {
        let FetchRequestOptions {
            bearer_token,
            trust_env,
            validator,
            range,
            retry,
            max_response_body_bytes,
        } = options;
        if let Some(message) = &self.config_error {
            return Err(DatasetError::Validation(message.clone()));
        }
        let (reply, response) = tokio::sync::oneshot::channel();
        self.jobs
            .send(FetchJob {
                url,
                bearer_token,
                trust_env,
                validator,
                range,
                retry,
                max_response_body_bytes,
                metadata: false,
                reply,
                #[cfg(any(test, feature = "test-util"))]
                job_completion: self.job_completion.clone(),
            })
            .map_err(|_| {
                DatasetError::Validation("dataset download worker is no longer running".to_owned())
            })?;
        response.await.map_err(|_| {
            DatasetError::Validation("dataset download worker dropped the request".to_owned())
        })?
    }

    async fn submit_metadata(
        &self,
        url: String,
        bearer_token: Option<String>,
        trust_env: bool,
    ) -> Result<FetchMetadata> {
        if let Some(message) = &self.config_error {
            return Err(DatasetError::Validation(message.clone()));
        }
        let (reply, response) = tokio::sync::oneshot::channel();
        self.jobs
            .send(FetchJob {
                url,
                bearer_token,
                trust_env,
                validator: None,
                range: None,
                retry: None,
                max_response_body_bytes: None,
                metadata: true,
                reply,
                #[cfg(any(test, feature = "test-util"))]
                job_completion: self.job_completion.clone(),
            })
            .map_err(|_| {
                DatasetError::Validation("dataset download worker is no longer running".to_owned())
            })?;
        let outcome = response.await.map_err(|_| {
            DatasetError::Validation("dataset download worker dropped the request".to_owned())
        })??;
        Ok(FetchMetadata {
            validator: outcome.validator,
            version: outcome.version,
        })
    }
}

/// Drive the shared transport until every [`FetchWorker`] handle is dropped.
///
/// Each job runs as a local task so concurrent callers keep their concurrency;
/// they share one transport, which is what lets the connection pool and TLS
/// session store carry over between requests.
fn run_fetch_worker(
    mut jobs: tokio::sync::mpsc::UnboundedReceiver<FetchJob>,
    dataset_accept_gzip: bool,
    client_config: ClientConfig,
) {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            let message = format!("dataset download worker runtime failed: {error}");
            while let Ok(job) = jobs.try_recv() {
                let _ = job
                    .reply
                    .send(Err(DatasetError::Validation(message.clone())));
            }
            return;
        }
    };
    let local = tokio::task::LocalSet::new();
    runtime.block_on(local.run_until(async move {
        let clock: Rc<dyn Clock> = RealClock::new();
        // Dataset downloads are external and may sit behind a forward proxy, so
        // honor the proxy environment (loopback always excluded). This never
        // touches the benchmark transport, whose ClientConfig leaves proxy None.
        let client_config = ClientConfig {
            proxy_from_env: true,
            ..client_config
        };
        let transport = Rc::new(
            HttpTransport::new(clock, client_config)
                .with_dataset_accept_gzip(dataset_accept_gzip)
                .with_user_agent("aiperf-dataset/0"),
        );
        while let Some(job) = jobs.recv().await {
            let transport = Rc::clone(&transport);
            tokio::task::spawn_local(async move {
                #[cfg(any(test, feature = "test-util"))]
                let job_completion = job.job_completion.clone();
                #[cfg(any(test, feature = "test-util"))]
                let job_url = job.url.clone();
                let outcome = if job.metadata {
                    fetch_recorded_metadata(&*transport, job.url, job.bearer_token, job.trust_env)
                        .await
                } else {
                    fetch_recorded_outcome(
                        &*transport,
                        job.url,
                        FetchRequestOptions {
                            bearer_token: job.bearer_token,
                            trust_env: job.trust_env,
                            validator: job.validator,
                            range: job.range,
                            retry: job.retry,
                            max_response_body_bytes: job.max_response_body_bytes,
                        },
                    )
                    .await
                };
                // A caller that dropped its future no longer wants the result;
                // the download still finishes so the connection returns to the
                // pool cleanly.
                let _ = job.reply.send(outcome);
                #[cfg(any(test, feature = "test-util"))]
                if let Some((url, completion)) = job_completion
                    && url == job_url
                {
                    completion.notify_one();
                }
            });
        }
    }));
}

/// Borrowed inputs for one GET or HEAD attempt.
struct FetchAttempt<'a> {
    transport: &'a dyn FetchTransport,
    url: &'a str,
    bearer_token: Option<&'a str>,
    trust_env: bool,
    validator: Option<&'a str>,
    range: Option<(u64, u64)>,
    max_response_body_bytes: Option<u64>,
    method: DatasetRequestMethod,
}

/// Download bytes through the shared transport's single redirect policy.
///
/// Hugging Face bearer credentials are sent only to its own host. A refused
/// redirect is terminal: its redacted Location must never become another GET.
///
/// The credential channels are mutually exclusive, in the oracle's precedence:
/// an authored bearer for a Hugging Face URL, else the ambient `.netrc` entry
/// for the URL's own host ([`netrc`]) when this lane trusts the environment. A
/// URL carrying its own userinfo is never given a netrc credential — the URL is
/// the credential source there.
///
/// With a `retry` policy, only failures a retry may fix (a `429`, a `5xx`, or a
/// transport failure with no HTTP status) are attempted again; a definite
/// answer such as a `400` or `404` is surfaced immediately. Every attempt
/// re-issues the same GET, so a response that failed mid-body yields no bytes
/// and a retry can never be combined with a partial first response.
async fn fetch_recorded_outcome(
    transport: &dyn FetchTransport,
    url: String,
    options: FetchRequestOptions,
) -> Result<FetchOutcome> {
    let FetchRequestOptions {
        bearer_token,
        trust_env,
        validator,
        range,
        retry,
        max_response_body_bytes,
    } = options;
    let attempt = || {
        fetch_once(FetchAttempt {
            transport,
            url: &url,
            bearer_token: bearer_token.as_deref(),
            trust_env,
            validator: validator.as_deref(),
            range,
            max_response_body_bytes,
            method: DatasetRequestMethod::Get,
        })
    };
    match retry {
        Some(policy) => with_transient_retry(attempt, tokio::time::sleep, policy).await,
        None => match attempt().await {
            Attempt::Done(outcome) => Ok(outcome),
            Attempt::Failed(error) | Attempt::Transient { error, .. } => Err(error),
        },
    }
}

const REDIRECT_REMEDY: &str = "AIPerf refuses redirects that leave the original origin — download the file yourself and load the local copy with --input-file";

/// Build a structured acquisition failure without losing native policy detail.
fn download_protocol_error(
    code: Option<u16>,
    error_type: impl Into<String>,
    message: impl Into<String>,
    cause: Option<String>,
    context: Option<String>,
) -> DatasetError {
    DatasetError::Download(DownloadError {
        code,
        error_type: error_type.into(),
        connection_failed: false,
        message: message.into(),
        cause,
        context,
    })
}

/// The error for an unconditional request that answered `304 Not Modified`.
///
/// A `304` is only meaningful for a conditional request. The dataset lanes send
/// no validator, so a `304` is a protocol violation, not a cache hit.
fn unconditional_304_error() -> DatasetError {
    download_protocol_error(
        Some(304),
        aiperf_core::model::exchange::measure::ErrorKind::Http.report_type_name(),
        "dataset download answered an unconditional request with 304 Not Modified",
        None,
        None,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DatasetRequestMethod {
    Get,
    Head,
}

/// One HEAD attempt, with the oracle's narrow Range `0-0` fallback for origins
/// that refuse HEAD. No retry happens here: the remote resolver is the sole
/// transient-retry authority for this operation.
async fn fetch_recorded_metadata(
    transport: &dyn FetchTransport,
    url: String,
    bearer_token: Option<String>,
    trust_env: bool,
) -> Result<FetchOutcome> {
    let attempt = fetch_once(FetchAttempt {
        transport,
        url: &url,
        bearer_token: bearer_token.as_deref(),
        trust_env,
        validator: None,
        range: None,
        max_response_body_bytes: None,
        method: DatasetRequestMethod::Head,
    })
    .await;
    let fallback = match &attempt {
        Attempt::Failed(DatasetError::HttpStatus { status, .. })
        | Attempt::Transient {
            error: DatasetError::HttpStatus { status, .. },
            ..
        } => matches!(status, 401 | 403 | 405 | 501),
        _ => false,
    };
    let attempt = if fallback {
        fetch_once(FetchAttempt {
            transport,
            url: &url,
            bearer_token: bearer_token.as_deref(),
            trust_env,
            validator: None,
            range: Some((0, 0)),
            max_response_body_bytes: None,
            method: DatasetRequestMethod::Get,
        })
        .await
    } else {
        attempt
    };
    match attempt {
        Attempt::Done(outcome) => Ok(outcome),
        Attempt::Failed(error) | Attempt::Transient { error, .. } => Err(error),
    }
}

/// Prepare one dispatch URL and its credential authority. Explicit Hugging
/// Face bearer auth wins, then RFC 7617 URL userinfo, then host netrc. Userinfo
/// is removed from the URL sent to the wire parser, and every raw, decoded, and
/// composed secret form is registered for redaction before dispatch.
fn prepare_dataset_request(
    url: &str,
    bearer_token: Option<&str>,
    trust_env: bool,
) -> Result<RequestConfig> {
    let mut request = RequestConfig::new(dataset_dispatch_url(url));
    // Redirect authority must still see the authored credential topology even
    // though the dispatch URL itself has userinfo removed.
    request.credential_origin_url = Some(url.to_owned());
    let mut secrets = Vec::new();
    let bearer_token = bearer_token.filter(|_| is_hugging_face(url));
    let userinfo_authorization = if bearer_token.is_some() {
        None
    } else {
        // The shared oracle-compatible parser preserves malformed percent
        // escapes exactly as the transport does and rejects only actual RFC
        // 7617 encoding failures, before ambient netrc or any I/O.
        aiperf_core::transport_sdk::url_auth::raw_url_userinfo_basic(url)
            .map_err(|error| DatasetError::Validation(error.message))?
    };
    if let Some(token) = bearer_token {
        let authorization = format!("Bearer {token}");
        secrets.push(token.to_owned());
        secrets.push(authorization.clone());
        request
            .headers
            .insert("Authorization".into(), authorization);
    } else if let Some(authorization) = userinfo_authorization {
        if let Some(userinfo) = raw_url_userinfo(url) {
            secrets.push(url.to_owned());
            secrets.push(userinfo.to_owned());
            let (username, password) = userinfo
                .split_once(':')
                .map_or((userinfo, ""), |(user, password)| (user, password));
            for value in [username, password] {
                secrets.push(value.to_owned());
                secrets.push(
                    percent_encoding::percent_decode_str(value)
                        .decode_utf8_lossy()
                        .into_owned(),
                );
            }
            let decoded_username = percent_encoding::percent_decode_str(username)
                .decode_utf8_lossy()
                .into_owned();
            let decoded_password = percent_encoding::percent_decode_str(password)
                .decode_utf8_lossy()
                .into_owned();
            // Provider errors may echo the complete decoded pair, not just its
            // components or the Basic header. Register that exact shape too.
            secrets.push(format!("{decoded_username}:{decoded_password}"));
        }
        secrets.push(authorization.clone());
        request
            .headers
            .insert("Authorization".into(), authorization);
    } else if let Some(credentials) = netrc_authorization(url, trust_env) {
        let netrc::NetrcCredentials {
            authorization,
            secret,
        } = credentials;
        secrets.push(secret);
        secrets.push(authorization.clone());
        request
            .headers
            .insert("Authorization".into(), authorization);
    }
    request.secret_values = aiperf_core::model::exchange::redact::SecretValues::new(secrets);
    Ok(request)
}

/// Return userinfo exactly as authored, before URL normalization.
fn raw_url_userinfo(raw: &str) -> Option<&str> {
    let after_scheme = raw.find("://").map_or(raw, |index| &raw[index + 3..]);
    let end = after_scheme
        .find(['/', '?', '#'])
        .unwrap_or(after_scheme.len());
    let authority = &after_scheme[..end];
    authority.rfind('@').map(|at| &authority[..at])
}

/// Strip userinfo from the dispatch URL while leaving an unparseable URL for
/// the transport's existing redacted validation path.
fn dataset_dispatch_url(raw: &str) -> String {
    let Ok(mut parsed) = url::Url::parse(raw) else {
        return raw.to_owned();
    };
    if parsed.username().is_empty() && parsed.password().is_none() {
        return raw.to_owned();
    }
    let _ = parsed.set_password(None);
    let _ = parsed.set_username("");
    parsed.to_string()
}

/// One GET or HEAD attempt, classified for the retry policy.
async fn fetch_once(attempt: FetchAttempt<'_>) -> Attempt<FetchOutcome> {
    let FetchAttempt {
        transport,
        url,
        bearer_token,
        trust_env,
        validator,
        range,
        max_response_body_bytes,
        method,
    } = attempt;
    let mut request = match prepare_dataset_request(url, bearer_token, trust_env) {
        Ok(request) => request,
        Err(error) => return Attempt::Failed(error),
    };
    request.max_response_body_bytes = max_response_body_bytes;
    // A validator becomes a header value, so a malformed one is never sent: an
    // entry this build cannot safely revalidate is treated as unversioned and
    // the object is downloaded again.
    if let Some((name, value)) = validator.and_then(conditional_header) {
        request.headers.insert(name.to_owned(), value);
    }
    // A byte range asks for a prefix of the representation. It carries no
    // credential, and the transport preserves it across the dataset redirect to
    // the CDN, which is a different origin from the resolve endpoint.
    if let Some((start, end)) = range {
        request
            .headers
            .insert("Range".to_owned(), format!("bytes={start}-{end}"));
    }
    let record = match method {
        DatasetRequestMethod::Get => transport.get(&request).await,
        DatasetRequestMethod::Head => transport.head(&request).await,
    };
    // A `304 Not Modified` is a success with no body. The shared client records
    // every non-2xx status as an HTTP error, so answer it before the error is
    // read: a 304 is not a refused redirect. An unconditional request that gets
    // a 304 is a protocol violation, not a cache hit.
    if record.status == Some(304) {
        let Some(validator) = validator else {
            return Attempt::Failed(match record.error {
                Some(error) => download_protocol_error(
                    error.code,
                    error.report_type(),
                    error.message.clone(),
                    error.cause.clone(),
                    Some(
                        "dataset download answered an unconditional request with 304 Not Modified"
                            .to_owned(),
                    ),
                ),
                None => unconditional_304_error(),
            });
        };
        return Attempt::Done(FetchOutcome {
            bytes: None,
            validator: Some(validator.to_owned()),
            version: Some(validator.to_owned()),
            revision: None,
            from_cache: false,
        });
    }
    if let Some(error) = record.error {
        if matches!(
            &error.report_type_override,
            Some(
                aiperf_core::model::exchange::measure::ReportTypeOverride::Class(
                    aiperf_core::model::exchange::measure::FailureClass::ResponseBodyLimit,
                )
            )
        ) {
            return Attempt::Failed(DatasetError::ResponseBodyLimit(bounded_reason(
                &error.message,
            )));
        }
        // A non-success status from the origin is a definite answer, typed so
        // callers can tell `404` or a gated `403` from a transport failure. The
        // origin's status is the one the record carries: a proxy `CONNECT`
        // refusal is an `Http` error with the proxy's code but no record status,
        // so it stays untyped, as do a refused redirect (3xx) and any
        // connect/timeout/protocol failure.
        if let (aiperf_core::model::exchange::measure::ErrorKind::Http, Some(status @ 400..)) =
            (&error.kind, error.code)
            && record.status == Some(status)
        {
            return retryable_status(
                status,
                &record.response_headers,
                DatasetError::HttpStatus {
                    status,
                    message: bounded_reason(&error.message),
                    error_code: record.response_headers.get("x-error-code").cloned(),
                    error_type: error.report_type().to_owned(),
                    public_message: Some(bounded_reason(
                        &aiperf_core::model::exchange::redact::redact_diagnostic(
                            trim_python_space(&error.message),
                        ),
                    )),
                },
            );
        }
        // A 3xx-coded error record is a refused redirect — the
        // transport attaches an error to a redirect only when it refuses it
        // (see the comment above). Name the policy and the local-file remedy
        // instead of leaving the user to decode the reason alone.
        if error.kind == aiperf_core::model::exchange::measure::ErrorKind::Http
            && error.code.is_some_and(|code| (300..400).contains(&code))
        {
            return Attempt::Failed(download_protocol_error(
                error.code,
                error.report_type(),
                error.message.clone(),
                error.cause.clone(),
                Some(REDIRECT_REMEDY.to_owned()),
            ));
        }
        // A codeless error is a connect, timeout, protocol, or body failure: the
        // oracle types those TRANSIENT, so a retry may fix it. A coded error
        // that is not a retryable status is a definite answer.
        let is_transient = error.code.is_none();
        let connection_failed =
            error.kind == aiperf_core::model::exchange::measure::ErrorKind::Connect;
        let error = DatasetError::Download(DownloadError {
            code: error.code,
            error_type: error.report_type().to_owned(),
            connection_failed,
            message: error.message.clone(),
            cause: error.cause.clone(),
            context: None,
        });
        return if is_transient {
            Attempt::Transient {
                error,
                retry_after: None,
            }
        } else {
            Attempt::Failed(error)
        };
    }
    match record.status {
        // `200` is the whole representation. A server that ignores `Range`
        // answers with it, and it is a superset of the requested prefix, so the
        // caller's prefix scan still succeeds.
        Some(200) => {}
        // `206 Partial Content` answers a `Range` request. Only a range request
        // may accept it: an unconditional whole-document download that answered
        // `206` would be a truncated corpus presented as complete, so it stays
        // an error.
        Some(206) if range.is_some() => {
            // A mismatched `Content-Range` is a definite protocol violation, not
            // a transient failure, so it is a terminal answer for this attempt.
            let body_len = record.responses.iter().find_map(|response| match response {
                Response::Text(response) => Some(response.body.len() as u64),
                Response::Binary(response) => Some(response.raw_bytes.len() as u64),
                Response::Sse(_) | Response::AwsEventStream(_) => None,
            });
            if let Err(error) = verify_partial_content(&record.response_headers, range, body_len) {
                let message = match error {
                    DatasetError::Validation(message) => message,
                    other => other.to_string(),
                };
                return Attempt::Failed(download_protocol_error(
                    Some(206),
                    aiperf_core::model::exchange::measure::ErrorKind::Protocol.report_type_name(),
                    message,
                    None,
                    None,
                ));
            }
        }
        Some(status) => {
            let reason = record
                .responses
                .iter()
                .find_map(|response| match response {
                    Response::Text(response) => Some(response.text.as_str()),
                    Response::Binary(_) | Response::Sse(_) | Response::AwsEventStream(_) => None,
                })
                .unwrap_or_default();
            return retryable_status(
                status,
                &record.response_headers,
                DatasetError::HttpStatus {
                    status,
                    message: bounded_reason(reason),
                    error_code: record.response_headers.get("x-error-code").cloned(),
                    error_type: aiperf_core::model::exchange::measure::ErrorKind::Http
                        .report_type_name()
                        .to_owned(),
                    public_message: Some(bounded_reason(
                        &aiperf_core::model::exchange::redact::redact_diagnostic(
                            trim_python_space(reason),
                        ),
                    )),
                },
            );
        }
        None => {
            return Attempt::Failed(download_protocol_error(
                None,
                aiperf_core::model::exchange::measure::ErrorKind::Protocol.report_type_name(),
                "dataset download returned no HTTP status",
                None,
                None,
            ));
        }
    }
    // A response that declares a coding the decoder does not inflate would be
    // persisted as compressed bytes and poison the URL-keyed cache. The
    // transport decodes exactly `gzip`; any other non-identity coding is a
    // definite protocol answer, not a transient failure, so it fails closed
    // before the bytes reach the cache. `identity` is a no-op coding and is
    // accepted. This is pre-existing decoder semantics, but soliciting a coding
    // widens the exposure, so the lane refuses rather than caching garbage.
    if let Some(coding) = record.response_headers.get("content-encoding") {
        let coding = coding.trim();
        if !coding.eq_ignore_ascii_case("gzip") && !coding.eq_ignore_ascii_case("identity") {
            return Attempt::Failed(download_protocol_error(
                record.status,
                aiperf_core::model::exchange::measure::ErrorKind::Protocol.report_type_name(),
                format!(
                    "dataset download returned an unsupported Content-Encoding {coding:?}: \
                     the response decoder inflates only gzip"
                ),
                None,
                None,
            ));
        }
    }
    let validator = validator_of(&record.response_headers);
    let version = materialize_version_of(&record.response_headers);
    // The Viewer's own content revision. It is the only stable identity the
    // `/rows` endpoint offers (no `ETag`, no `Last-Modified`), so a page cache
    // keyed on it is revision-safe. An empty value is not an identity.
    let revision = record
        .response_headers
        .get("x-revision")
        .filter(|value| !value.is_empty())
        .cloned();
    if method == DatasetRequestMethod::Head {
        return Attempt::Done(FetchOutcome {
            bytes: Some(Bytes::new()),
            validator,
            version,
            revision,
            from_cache: false,
        });
    }
    let bytes = record
        .responses
        .into_iter()
        .find_map(|response| match response {
            Response::Text(response) => Some(response.body),
            Response::Binary(response) => Some(response.raw_bytes),
            Response::Sse(_) | Response::AwsEventStream(_) => None,
        })
        .ok_or(DatasetError::NoResponseBody);
    match bytes {
        Ok(bytes) => Attempt::Done(FetchOutcome {
            bytes: Some(bytes),
            validator,
            version,
            revision,
            from_cache: false,
        }),
        Err(error) => Attempt::Failed(error),
    }
}

/// Classify a non-success status: transient (`429`, `5xx`) or a definite answer.
fn retryable_status(
    status: u16,
    headers: &BTreeMap<String, String>,
    error: DatasetError,
) -> Attempt<FetchOutcome> {
    if status == 429 || (500..600).contains(&status) {
        Attempt::Transient {
            error,
            retry_after: retry_after(headers),
        }
    } else {
        Attempt::Failed(error)
    }
}

/// The origin's `Retry-After` as a delay, when it is a plain number of seconds.
///
/// The HTTP-date form is not honoured: deriving a delay from a date needs a
/// trusted wall clock, so an unparseable value falls back to the policy's
/// computed backoff instead.
fn retry_after(headers: &BTreeMap<String, String>) -> Option<Duration> {
    let value = headers.get("retry-after")?.trim();
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    value.parse::<u64>().ok().map(Duration::from_secs)
}

/// Check that a `206 Partial Content` answers the complete requested range, or
/// reaches the representation's actual end when that end is inside the request.
///
/// A short body whose `Content-Range` leaves more representation bytes unread
/// is incomplete, not end-of-document. The declared range length must also equal
/// the actual body length so neither a truncated nor an over-long body is cached.
fn verify_partial_content(
    headers: &BTreeMap<String, String>,
    range: Option<(u64, u64)>,
    body_len: Option<u64>,
) -> Result<()> {
    let Some((requested_start, requested_end)) = range else {
        return Ok(());
    };
    let Some(content_range) = headers.get("content-range") else {
        return Err(DatasetError::Validation(
            "dataset range download answered 206 Partial Content without a Content-Range"
                .to_owned(),
        ));
    };
    let invalid = || {
        DatasetError::Validation(format!(
            "dataset range download Content-Range {content_range:?} does not match requested \
             bytes {requested_start}-{requested_end} and the representation total"
        ))
    };
    let parsed = || {
        let (span, total) = content_range.strip_prefix("bytes ")?.split_once('/')?;
        let (start, end) = span.split_once('-')?;
        Some((
            start.trim().parse::<u64>().ok()?,
            end.trim().parse::<u64>().ok()?,
            total.trim().parse::<u64>().ok()?,
        ))
    };
    let (start, end, total) = parsed().ok_or_else(invalid)?;
    if start != requested_start || end < start || total == 0 || end >= total {
        return Err(invalid());
    }
    // A representation shorter than the requested window legitimately ends at
    // total - 1. Any other short range leaves unread bytes and is refused.
    let expected_end = requested_end.min(total - 1);
    if end != expected_end {
        return Err(invalid());
    }
    let expected_body_len = end - start + 1;
    if let Some(actual_body_len) = body_len
        && actual_body_len != expected_body_len
    {
        return Err(DatasetError::Validation(format!(
            "dataset range download Content-Range {content_range:?} describes \
             {expected_body_len} body bytes, but the response carried {actual_body_len}"
        )));
    }
    Ok(())
}

/// The conditional request header a cached validator revalidates with.
///
/// Returns `None` for a validator this build cannot spell safely, so the
/// request stays unconditional and the object is downloaded again. A CR or LF
/// in a header value would split the request, so it is refused here as well as
/// when the cache entry is read.
fn conditional_header(validator: &str) -> Option<(&'static str, String)> {
    if validator.contains(['\r', '\n']) {
        return None;
    }
    if let Some(etag) = validator.strip_prefix("etag:") {
        if etag.is_empty() {
            return None;
        }
        return Some(("If-None-Match", etag.to_owned()));
    }
    let rest = validator.strip_prefix("lm:")?;
    let (last_modified, _length) = rest.rsplit_once('|').unwrap_or((rest, ""));
    if last_modified.is_empty() {
        return None;
    }
    Some(("If-Modified-Since", last_modified.to_owned()))
}

/// The validator a set of response headers pins, in the same spelling the
/// sibling `remote_ref` resolver uses (`etag:...` / `lm:...|...`).
///
/// `Content-Length` is canonicalized through an integer and is required for a
/// Last-Modified warm validator. Omitted-length evidence remains available from
/// `materialize_version_of` for access-sequence comparisons only.
fn validator_of(headers: &BTreeMap<String, String>) -> Option<String> {
    if let Some(etag) = headers.get("etag").filter(|value| !value.is_empty()) {
        return Some(format!("etag:{etag}"));
    }
    let last_modified = headers
        .get("last-modified")
        .filter(|value| !value.is_empty())?;
    let length = content_length(headers)?;
    Some(format!("lm:{last_modified}|{length}"))
}

/// Version evidence for cross-stage comparison only. A missing Last-Modified
/// length is retained here even though `validator_of` correctly refuses to use
/// it for warm revalidation.
fn materialize_version_of(headers: &BTreeMap<String, String>) -> Option<String> {
    if let Some(etag) = headers.get("etag").filter(|value| !value.is_empty()) {
        return Some(format!("etag:{etag}"));
    }
    let last_modified = headers
        .get("last-modified")
        .filter(|value| !value.is_empty())?;
    let length = content_length(headers)
        .map(|length| length.to_string())
        .unwrap_or_default();
    Some(format!("lm:{last_modified}|{length}"))
}

/// The `Content-Length` header as a plain decimal integer, or `None`.
fn content_length(headers: &BTreeMap<String, String>) -> Option<u64> {
    if let Some(total) = headers
        .get("content-range")
        .and_then(|value| value.rsplit_once('/').map(|(_, total)| total))
        .filter(|total| !total.is_empty() && total.bytes().all(|byte| byte.is_ascii_digit()))
    {
        return total.parse().ok();
    }
    let value = headers.get("content-length")?;
    if value.is_empty() || !value.bytes().all(|byte| byte.is_ascii_digit()) {
        return None;
    }
    value.parse().ok()
}

/// Longest origin reason kept on [`DatasetError::HttpStatus`].
const MAX_REASON_CHARS: usize = 512;

/// The origin's reason, trimmed and truncated to [`MAX_REASON_CHARS`]
/// characters on a character boundary so an arbitrarily large error body never
/// bloats a diagnostic. A truncated reason ends with `…` (one extra character).
fn bounded_reason(reason: &str) -> String {
    let reason = reason.trim();
    match reason.char_indices().nth(MAX_REASON_CHARS) {
        Some((end, _)) => format!("{}…", &reason[..end]),
        None => reason.to_owned(),
    }
}

/// Whether `value` is a URL on the Hugging Face Hub.
///
/// The one predicate deciding where an `Authorization: Bearer` header may be
/// attached, so the hosted credential boundary and the download lane agree on
/// which acquisitions present the Hugging Face token.
pub(crate) fn is_hugging_face(value: &str) -> bool {
    url::Url::parse(value)
        .ok()
        .and_then(|url| url.host_str().map(str::to_ascii_lowercase))
        .is_some_and(|host| host == "huggingface.co" || host.ends_with(".huggingface.co"))
}

/// Schema version of the cache-entry sidecar written by [`persist_cache`].
///
/// A cached download is the exact response bytes plus a sibling JSON sidecar
/// recording the SHA-256 and length of those bytes. An entry whose sidecar is
/// missing, unreadable, or written by another schema version is a miss, so a
/// foreign or superseded entry is re-downloaded instead of served.
const CACHE_ENTRY_VERSION: u32 = 1;

/// Sidecar recording what a cache entry's bytes are.
///
/// Deliberately carries only the digest and length: the cache key is already a
/// hash of the logical identity, and a source URL can carry credentials that
/// must never reach the cache directory.
#[derive(Debug, serde::Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
struct CacheEntry {
    /// Sidecar schema version ([`CACHE_ENTRY_VERSION`]).
    version: u32,
    /// Lowercase hex SHA-256 of the cached bytes.
    sha256: String,
    /// Cached byte length.
    size_bytes: u64,
}

impl CacheEntry {
    /// Describe `bytes` under the current schema version.
    fn for_bytes(bytes: &[u8]) -> Self {
        Self {
            version: CACHE_ENTRY_VERSION,
            sha256: sha256_hex(bytes),
            size_bytes: bytes.len() as u64,
        }
    }
}

/// Lowercase hex SHA-256, the digest spelling the cache sidecar records.
///
/// A lookup table writes both nibbles straight into a pre-sized string, so a
/// cache hit's verification pass allocates once instead of once per digest byte.
fn sha256_hex(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let digest = Sha256::digest(bytes);
    let mut hex = String::with_capacity(digest.len() * 2);
    for byte in digest {
        hex.push(HEX[(byte >> 4) as usize] as char);
        hex.push(HEX[(byte & 0x0f) as usize] as char);
    }
    hex
}

/// The sidecar path of the entry at `cache_path` (same directory, `.json`).
fn sidecar_path(cache_path: &Path) -> PathBuf {
    cache_path.with_extension("json")
}

/// Read a cache entry only when its bytes still match the recorded digest.
///
/// A truncated file left by an interrupted write, a same-length corruption, or
/// an entry written by another schema version is a miss: the caller re-downloads
/// rather than serving bytes the cache cannot vouch for. The digest is computed
/// over the bytes already read into memory, so verification adds no second read.
fn read_verified_cache(cache_path: &Path) -> Option<Bytes> {
    let sidecar = sidecar_path(cache_path);
    let raw_sidecar = match std::fs::read(&sidecar) {
        Ok(raw) => raw,
        // A cold cache has no sidecar: routine, not a diagnostic. But bytes
        // without a sidecar are an entry this store cannot vouch for — an
        // entry written before the sidecar existed, or a hand-copied one.
        // That is a miss, and an offline deployment would otherwise see only
        // a network failure with no hint that its cache was ignored.
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            if cache_path.exists() {
                warn!(
                    path = %cache_path.display(),
                    sidecar = %sidecar.display(),
                    "dataset cache entry has bytes but no checksummed sidecar; ignoring it and \
                     downloading again. Delete the stale bytes, or re-seed the entry through the \
                     fetcher, to reuse it offline"
                );
            } else {
                tracing::trace!(
                    path = %sidecar.display(),
                    "dataset cache entry has no sidecar; treating it as a miss"
                );
            }
            return None;
        }
        Err(error) => {
            debug!(
                path = %sidecar.display(),
                %error,
                "dataset cache entry has no readable sidecar; treating it as a miss"
            );
            return None;
        }
    };
    let entry: CacheEntry = match serde_json::from_slice(&raw_sidecar) {
        Ok(entry) => entry,
        Err(error) => {
            debug!(
                path = %sidecar.display(),
                %error,
                "dataset cache sidecar is unreadable; treating it as a miss"
            );
            return None;
        }
    };
    if entry.version != CACHE_ENTRY_VERSION {
        debug!(
            path = %sidecar.display(),
            found = entry.version,
            supported = CACHE_ENTRY_VERSION,
            "dataset cache sidecar uses another schema version; treating it as a miss"
        );
        return None;
    }
    let bytes = match std::fs::read(cache_path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            tracing::trace!(
                path = %cache_path.display(),
                "dataset cache entry bytes are missing; treating it as a miss"
            );
            return None;
        }
        Err(error) => {
            debug!(
                path = %cache_path.display(),
                %error,
                "dataset cache entry bytes are unreadable; treating it as a miss"
            );
            return None;
        }
    };
    if entry.size_bytes != bytes.len() as u64 {
        warn!(
            path = %cache_path.display(),
            recorded = entry.size_bytes,
            found = bytes.len(),
            "cached dataset download is truncated; downloading it again"
        );
        return None;
    }
    if entry.sha256 != sha256_hex(&bytes) {
        warn!(
            path = %cache_path.display(),
            "cached dataset download does not match its recorded sha256; downloading it again"
        );
        return None;
    }
    Some(Bytes::from(bytes))
}

/// The ambient `.netrc` credential for a dataset URL's own host, if any.
///
/// `None` when this lane does not trust the environment (`trust_env` false),
/// when the URL does not parse, when it carries its own userinfo (the URL is
/// the credential source there, matching aiohttp's `strip_auth_from_url`
/// precedence), or when the netrc file has no usable entry for the host.
fn netrc_authorization(url: &str, trust_env: bool) -> Option<netrc::NetrcCredentials> {
    if !trust_env {
        return None;
    }
    let parsed = url::Url::parse(url).ok()?;
    if !parsed.username().is_empty() || parsed.password().is_some() {
        return None;
    }
    netrc::credentials_for_host(&netrc_host(&parsed)?)
}

/// The URL host in the representation the oracle looks up.
///
/// yarl's `url.host` is the bare address for IPv6 (no brackets) and the
/// lowercased domain otherwise, while [`url::Url::host_str`] brackets IPv6 —
/// so `machine ::1` must match `http://[::1]/`.
fn netrc_host(parsed: &url::Url) -> Option<String> {
    match parsed.host()? {
        url::Host::Domain(domain) => Some(domain.to_owned()),
        url::Host::Ipv4(address) => Some(address.to_string()),
        url::Host::Ipv6(address) => Some(address.to_string()),
    }
}

/// Write `bytes` and their sidecar, bytes first, each through its own atomic
/// rename.
///
/// The two renames are individually atomic, not jointly: a crash between them
/// leaves the new bytes beside the previous sidecar (or, for a new entry, no
/// sidecar at all). Either way the digest gate in [`read_verified_cache`] sees
/// a mismatch and the entry is a miss, so no unverified bytes are ever served.
fn persist_cache(path: &Path, bytes: &Bytes) -> Result<()> {
    let parent = path.parent().ok_or_else(|| {
        DatasetError::Validation(format!("cache path {} has no parent", path.display()))
    })?;
    std::fs::create_dir_all(parent)?;
    write_atomically(path, bytes)?;
    let sidecar = serde_json::to_vec(&CacheEntry::for_bytes(bytes)).map_err(|error| {
        DatasetError::Validation(format!(
            "dataset cache sidecar could not be encoded: {error}"
        ))
    })?;
    write_atomically(&sidecar_path(path), &sidecar)?;
    Ok(())
}

/// Write `bytes` to `path` through a uniquely named temporary in the same
/// directory, so a reader never observes a partially written file. A failed
/// write or rename removes the temporary, so a full disk or a refused rename
/// leaves no partial file behind.
fn write_atomically(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;

    // The create is exclusive, so a temporary another process already holds is
    // skipped rather than truncated or followed.
    let (name, mut file) =
        aiperf_core::fsio::staging_name::create_staged("dataset-cache", |name| {
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(path.with_file_name(name))
        })?;
    let temporary = path.with_file_name(name);
    if let Err(error) = file.write_all(bytes) {
        drop(file);
        let _ = std::fs::remove_file(&temporary);
        return Err(error.into());
    }
    drop(file);
    if let Err(error) = std::fs::rename(&temporary, path) {
        let _ = std::fs::remove_file(&temporary);
        return Err(error.into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use aiperf_core::model::exchange::measure::ErrorDetails;
    use aiperf_core::model::exchange::measure::TextResponse;
    use std::cell::RefCell;
    use std::collections::BTreeMap;

    use crate::dataset::env_guard::{EnvVarRestore, env_lock};

    #[test]
    fn dataset_transport_enforces_the_eight_gib_response_ceiling() {
        let _lock = env_lock();
        let _connect = EnvVarRestore::unset(DATASET_CONNECT_TIMEOUT_ENV);
        let _read = EnvVarRestore::unset(DATASET_READ_TIMEOUT_ENV);
        let config = dataset_client_config().unwrap();
        assert_eq!(config.max_response_body_bytes, Some(8_589_934_592));
    }

    #[test]
    fn last_modified_without_content_length_is_materialize_only_version_evidence() {
        let headers = BTreeMap::from([(
            "last-modified".to_owned(),
            "Wed, 01 Jan 2025 00:00:00 GMT".to_owned(),
        )]);
        assert_eq!(validator_of(&headers), None);
        assert_eq!(
            materialize_version_of(&headers).as_deref(),
            Some("lm:Wed, 01 Jan 2025 00:00:00 GMT|")
        );
    }

    #[test]
    fn range_metadata_uses_the_full_content_range_length() {
        let headers = BTreeMap::from([
            ("content-range".to_owned(), "bytes 0-0/100".to_owned()),
            ("content-length".to_owned(), "1".to_owned()),
            (
                "last-modified".to_owned(),
                "Wed, 01 Jan 2025 00:00:00 GMT".to_owned(),
            ),
        ]);
        assert_eq!(
            validator_of(&headers).as_deref(),
            Some("lm:Wed, 01 Jan 2025 00:00:00 GMT|100")
        );
    }

    #[test]
    fn userinfo_is_removed_from_dispatch_and_derives_basic_auth() {
        let request =
            prepare_dataset_request("http://user:pass@example.com/trace.jsonl", None, true)
                .unwrap();
        assert_eq!(request.url, "http://example.com/trace.jsonl");
        assert_eq!(
            request.headers.get("Authorization").map(String::as_str),
            Some("Basic dXNlcjpwYXNz")
        );
    }

    #[test]
    fn hugging_face_bearer_precedes_invalid_url_userinfo() {
        let request = prepare_dataset_request(
            "https://us%3Aer:pass@huggingface.co/datasets/org/repo/data.jsonl",
            Some("hf-token"),
            true,
        )
        .expect("the explicit bearer bypasses userinfo parsing");
        assert_eq!(
            request.headers.get("Authorization").map(String::as_str),
            Some("Bearer hf-token")
        );
        assert_eq!(
            request.url,
            "https://huggingface.co/datasets/org/repo/data.jsonl"
        );
    }

    #[test]
    fn every_url_userinfo_secret_form_is_redacted_from_provider_echoes() {
        let request = prepare_dataset_request(
            "http://user%40corp:p%3Ass@example.com/trace.jsonl",
            None,
            true,
        )
        .unwrap();
        let authorization = request
            .headers
            .get("Authorization")
            .expect("derived Basic authorization")
            .clone();
        let echo = ErrorDetails::other(format!(
            "provider echoed user%40corp:p%3Ass and user@corp:p:ss and {authorization}"
        ))
        .redact_secrets(&request.secret_values)
        .message;
        for secret in ["user%40corp", "p%3Ass", "user@corp", "p:ss", &authorization] {
            assert!(!echo.contains(secret), "secret {secret:?} survived: {echo}");
        }
    }

    #[test]
    fn concurrent_cache_writes_leave_only_entries_and_sidecars() {
        let directory = tempfile::tempdir().unwrap();
        std::thread::scope(|scope| {
            for worker in 0..8 {
                let directory = directory.path();
                scope.spawn(move || {
                    for round in 0..4 {
                        let bytes = Bytes::from(format!("{worker}-{round}"));
                        persist_cache(&directory.join(format!("entry-{worker}-{round}")), &bytes)
                            .unwrap();
                    }
                });
            }
        });
        let names: Vec<String> = std::fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names.len(), 8 * 4 * 2, "{names:?}");
        assert!(names.iter().all(|name| name.starts_with("entry-")));
    }

    #[test]
    fn a_staged_cache_name_held_by_another_writer_is_skipped_not_truncated() {
        use aiperf_core::fsio::staging_name::{force_ordinals_from, staging_name};
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("entry");
        let pid = std::process::id();
        for ordinal in 70..73 {
            std::fs::write(
                directory
                    .path()
                    .join(staging_name("dataset-cache", pid, ordinal)),
                b"foreign",
            )
            .unwrap();
        }
        let forced = force_ordinals_from(70);
        write_atomically(&path, b"payload").unwrap();
        assert_eq!(forced.next_ordinal(), 74, "three held names, one free");
        drop(forced);
        assert_eq!(std::fs::read(&path).unwrap(), b"payload");
        assert_eq!(
            std::fs::read(
                directory
                    .path()
                    .join(staging_name("dataset-cache", pid, 71))
            )
            .unwrap(),
            b"foreign"
        );
    }

    #[test]
    fn a_refused_cache_rename_removes_only_the_temporary() {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("entry");
        std::fs::create_dir_all(path.join("occupied")).unwrap();
        assert!(write_atomically(&path, b"payload").is_err());
        let names: Vec<String> = std::fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(names, ["entry"]);
    }

    /// The default cache root honors `AIPERF_DATASET_CACHE_DIR` so
    /// Kubernetes manifests can point it at a writable mount; unset keeps the
    /// CWD-relative default for local behavior.
    #[test]
    fn default_cache_directory_honors_the_dataset_cache_env_override() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::default_cache_directory_honors_the_dataset_cache_env_override"
            ),
            &[(DATASET_CACHE_DIR_ENV, Some("/tmp/aiperf/datasets"))],
        ) {
            return;
        }
        let fetcher = HttpDatasetFetcher::default();
        assert!(
            fetcher
                .cache_path("probe")
                .starts_with("/tmp/aiperf/datasets"),
            "the env override must relocate the cache root: {:?}",
            fetcher.cache_path("probe")
        );
    }

    /// A set-but-empty `AIPERF_DATASET_CACHE_DIR` (the common
    /// Helm/podTemplate gotcha) falls back to the default instead of caching
    /// into the CWD.
    #[test]
    fn default_cache_directory_ignores_an_empty_env_override() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::default_cache_directory_ignores_an_empty_env_override"
            ),
            &[(DATASET_CACHE_DIR_ENV, Some(""))],
        ) {
            return;
        }
        let fetcher = HttpDatasetFetcher::default();
        assert_eq!(
            fetcher.cache_path("probe"),
            PathBuf::from(".cache/aiperf/datasets-rust")
                .join(blake3::hash(b"probe").to_hex().as_str()),
            "an empty override must fall back to the default"
        );
    }

    /// The dataset coding opt-in defaults to identity (the oracle behavior) and
    /// fails closed on a coding the decoder cannot inflate.
    #[test]
    fn dataset_accept_encoding_defaults_to_identity_and_rejects_unknown_codings() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::dataset_accept_encoding_defaults_to_identity_and_rejects_unknown_codings"
            ),
            &[(DATASET_ACCEPT_ENCODING_ENV, None)],
        ) {
            return;
        }
        let _empty = EnvVarRestore::set(DATASET_ACCEPT_ENCODING_ENV, "");
        assert!(
            !dataset_accept_gzip_enabled().unwrap(),
            "unset/empty keeps identity"
        );
        let _identity = EnvVarRestore::set(DATASET_ACCEPT_ENCODING_ENV, "identity");
        assert!(!dataset_accept_gzip_enabled().unwrap());
        let _gzip = EnvVarRestore::set(DATASET_ACCEPT_ENCODING_ENV, " GZIP ");
        assert!(
            dataset_accept_gzip_enabled().unwrap(),
            "gzip is accepted case- and whitespace-insensitively"
        );
        let _br = EnvVarRestore::set(DATASET_ACCEPT_ENCODING_ENV, "br");
        assert!(
            dataset_accept_gzip_enabled().is_err(),
            "an undecodable coding must fail closed"
        );
        let _none = EnvVarRestore::set(DATASET_ACCEPT_ENCODING_ENV, "none");
        assert!(
            dataset_accept_gzip_enabled().is_err(),
            "only the documented spellings `gzip` and `identity` are accepted"
        );
    }

    /// A set-but-not-Unicode value is a rejection, not a silent identity: the
    /// variable is documented as failing closed, and folding `NotUnicode` into
    /// "unset" would run identity with no diagnostic.
    #[cfg(unix)]
    #[test]
    fn non_unicode_dataset_accept_encoding_fails_closed() {
        use std::os::unix::ffi::OsStrExt as _;

        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::non_unicode_dataset_accept_encoding_fails_closed"
            ),
            &[(DATASET_ACCEPT_ENCODING_ENV, None)],
        ) {
            return;
        }
        let _bad = EnvVarRestore::set(
            DATASET_ACCEPT_ENCODING_ENV,
            std::ffi::OsStr::from_bytes(b"\xff"),
        );
        let error = dataset_accept_gzip_enabled().expect_err("non-Unicode must fail closed");
        assert!(
            error.contains(DATASET_ACCEPT_ENCODING_ENV),
            "the diagnostic must name the variable: {error}"
        );
    }

    /// The fail-closed path is a typed `DatasetError::Validation` from the
    /// worker's `submit`, not a bare parser error: every download the fetcher
    /// queues must surface the same reason.
    #[test]
    fn unsupported_coding_fails_closed_at_worker_submit() {
        let worker = FetchWorker::spawn(
            Err(format!("{DATASET_ACCEPT_ENCODING_ENV}=br is not supported")),
            #[cfg(any(test, feature = "test-util"))]
            None,
        )
        .unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let error = runtime
            .block_on(worker.submit(
                "http://127.0.0.1:1/dataset".to_owned(),
                FetchRequestOptions::default(),
            ))
            .expect_err("a rejected coding must fail the download");
        assert!(
            matches!(error, DatasetError::Validation(_)),
            "expected a validation error, got {error:?}"
        );
    }

    /// A warm cache must not let an unsupported coding through: the value is
    /// rejected at fetcher construction, before any cache probe, so a typo
    /// cannot fail only on a cold cache.
    #[test]
    fn unsupported_coding_fails_closed_even_with_a_warm_cache() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::unsupported_coding_fails_closed_even_with_a_warm_cache"
            ),
            &[(DATASET_ACCEPT_ENCODING_ENV, Some("br"))],
        ) {
            return;
        }
        let cache_dir = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(cache_dir.path());
        let cache_key = "warm-cache-entry";
        persist_cache(
            &fetcher.cache_path(cache_key),
            &Bytes::from_static(b"cached bytes"),
        )
        .unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let error = runtime
            .block_on(fetcher.fetch("http://127.0.0.1:1/dataset", cache_key, None))
            .expect_err("a rejected coding must fail even when the cache is warm");
        assert!(
            matches!(error, DatasetError::Validation(_)),
            "expected a validation error, got {error:?}"
        );
    }

    /// Transport double that replays records and tracks requests without sockets.
    struct ScriptedTransport {
        records: RefCell<Vec<RequestRecord>>,
        requested_urls: RefCell<Vec<String>>,
        requested_headers: RefCell<Vec<aiperf_core::model::exchange::headers::HeaderList>>,
        requested_secrets: RefCell<Vec<aiperf_core::model::exchange::redact::SecretValues>>,
        requested_methods: RefCell<Vec<&'static str>>,
    }

    impl ScriptedTransport {
        fn dispatch(&self, request: &RequestConfig) -> RequestRecord {
            self.requested_urls.borrow_mut().push(request.url.clone());
            self.requested_headers
                .borrow_mut()
                .push(request.headers.clone());
            self.requested_secrets
                .borrow_mut()
                .push(request.secret_values.clone());
            self.records.borrow_mut().remove(0)
        }
    }

    #[async_trait(?Send)]
    impl FetchTransport for ScriptedTransport {
        async fn get(&self, request: &RequestConfig) -> RequestRecord {
            self.requested_methods.borrow_mut().push("GET");
            self.dispatch(request)
        }

        async fn head(&self, request: &RequestConfig) -> RequestRecord {
            self.requested_methods.borrow_mut().push("HEAD");
            self.dispatch(request)
        }
    }

    fn text_body(body: &'static [u8]) -> Response {
        Response::Text(TextResponse {
            perf_ns: 0,
            text: String::from_utf8_lossy(body).into_owned(),
            body: Bytes::from_static(body),
            content_type: None,
        })
    }

    fn run_fetch_outcome_with_trust(
        transport: &ScriptedTransport,
        url: &str,
        bearer_token: Option<&str>,
        validator: Option<&str>,
        trust_env: bool,
    ) -> Result<FetchOutcome> {
        run_fetch_outcome_with_range(transport, url, bearer_token, validator, trust_env, None)
    }

    fn run_fetch_outcome_with_range(
        transport: &ScriptedTransport,
        url: &str,
        bearer_token: Option<&str>,
        validator: Option<&str>,
        trust_env: bool,
        range: Option<(u64, u64)>,
    ) -> Result<FetchOutcome> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let local = tokio::task::LocalSet::new();
        runtime.block_on(local.run_until(fetch_recorded_outcome(
            transport,
            url.to_string(),
            FetchRequestOptions {
                bearer_token: bearer_token.map(str::to_string),
                trust_env,
                validator: validator.map(str::to_string),
                range,
                ..FetchRequestOptions::default()
            },
        )))
    }

    fn run_fetch_outcome(
        transport: &ScriptedTransport,
        url: &str,
        bearer_token: Option<&str>,
        validator: Option<&str>,
    ) -> Result<FetchOutcome> {
        run_fetch_outcome_with_trust(transport, url, bearer_token, validator, trust_env_enabled())
    }

    fn run_fetch(transport: &ScriptedTransport, url: &str) -> Result<Bytes> {
        let outcome = run_fetch_outcome(transport, url, None, None)?;
        outcome.bytes.ok_or_else(|| {
            DatasetError::Validation("unexpected 304 to an unconditional request".to_owned())
        })
    }

    /// A `206` answers the range that was asked for, and the request carried it.
    #[test]
    fn a_206_answers_a_range_request() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let partial = RequestRecord {
            status: Some(206),
            response_headers: BTreeMap::from([(
                "content-range".to_string(),
                "bytes 0-9/100".to_string(),
            )]),
            responses: vec![text_body(b"0123456789")],
            ..RequestRecord::default()
        };
        let transport = scripted(partial);
        let outcome = run_fetch_outcome_with_range(
            &transport,
            "https://us.aws.cdn.hf.co/x",
            None,
            None,
            false,
            Some((0, 9)),
        )
        .expect("a matching 206 is a success");
        assert_eq!(outcome.bytes.as_deref(), Some(&b"0123456789"[..]));
        assert_eq!(
            transport.requested_headers.borrow()[0]
                .get("Range")
                .map(String::as_str),
            Some("bytes=0-9")
        );
    }

    #[test]
    fn metadata_head_refusal_falls_back_to_one_byte_range() {
        let refused = RequestRecord {
            status: Some(405),
            error: Some(ErrorDetails::http(405, "HEAD is not supported")),
            ..RequestRecord::default()
        };
        let partial = RequestRecord {
            status: Some(206),
            response_headers: BTreeMap::from([
                ("content-range".to_owned(), "bytes 0-0/100".to_owned()),
                ("etag".to_owned(), "\"v1\"".to_owned()),
            ]),
            responses: vec![text_body(b"x")],
            ..RequestRecord::default()
        };
        let transport = ScriptedTransport {
            records: RefCell::new(vec![refused, partial]),
            requested_urls: RefCell::new(Vec::new()),
            requested_headers: RefCell::new(Vec::new()),
            requested_secrets: RefCell::new(Vec::new()),
            requested_methods: RefCell::new(Vec::new()),
        };
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let outcome = runtime
            .block_on(fetch_recorded_metadata(
                &transport,
                "https://example.com/trace.jsonl".to_owned(),
                None,
                false,
            ))
            .unwrap();
        assert_eq!(outcome.validator.as_deref(), Some("etag:\"v1\""));
        assert_eq!(&*transport.requested_methods.borrow(), &["HEAD", "GET"]);
        assert_eq!(
            transport.requested_headers.borrow()[1]
                .get("Range")
                .map(String::as_str),
            Some("bytes=0-0")
        );
    }

    /// A server that ignores `Range` answers `200` with the whole body, which is
    /// a superset of the prefix and therefore still a success.
    #[test]
    fn a_200_answers_a_range_request_with_the_whole_body() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let whole = RequestRecord {
            status: Some(200),
            responses: vec![text_body(b"whole")],
            ..RequestRecord::default()
        };
        let transport = scripted(whole);
        let outcome = run_fetch_outcome_with_range(
            &transport,
            "https://us.aws.cdn.hf.co/x",
            None,
            None,
            false,
            Some((0, 9)),
        )
        .expect("a 200 is the whole representation");
        assert_eq!(outcome.bytes.as_deref(), Some(&b"whole"[..]));
    }

    #[test]
    fn an_empty_200_body_is_a_present_successful_response() {
        let empty = RequestRecord {
            status: Some(200),
            responses: vec![text_body(b"")],
            ..RequestRecord::default()
        };
        let transport = scripted(empty);
        let bytes = run_fetch(&transport, "https://example.invalid/empty").unwrap();
        assert!(bytes.is_empty());
    }

    #[test]
    fn a_200_without_a_response_record_is_not_a_body() {
        let absent = RequestRecord {
            status: Some(200),
            responses: Vec::new(),
            ..RequestRecord::default()
        };
        let transport = scripted(absent);
        let error = run_fetch(&transport, "https://example.invalid/absent")
            .expect_err("an absent response record has no body to cache");
        assert!(matches!(error, DatasetError::NoResponseBody), "{error:?}");
    }

    #[test]
    fn public_error_redacts_credentials_before_the_public_bound() {
        let secret = "Q7nB4vC9mK2rT8zP";
        let body = format!("{} http://u:{secret}@h/", "x".repeat(480));
        assert!(body.chars().count() > 500);
        assert!(body.chars().count() < 512);
        let transport = scripted(RequestRecord {
            status: Some(503),
            error: Some(ErrorDetails::http(503, body)),
            ..RequestRecord::default()
        });
        let error = run_fetch(&transport, "https://example.invalid/sharegpt")
            .expect_err("the controlled 503 must fail")
            .into_public_download("ShareGPT", "https://example.invalid/sharegpt.json");
        let message = error.to_string();
        assert!(message.contains("http://<redacted>@h"), "{message}");
        assert!(!message.contains(secret), "{message}");
        assert!(!message.contains(&secret[..10]), "{message}");
    }

    #[test]
    fn public_payload_remains_bounded_after_redaction() {
        let transport = scripted(RequestRecord {
            status: Some(503),
            error: Some(ErrorDetails::http(503, "x".repeat(100_000))),
            ..RequestRecord::default()
        });
        let error = run_fetch(&transport, "https://example.invalid/sharegpt")
            .expect_err("the controlled 503 must fail");
        match &error {
            DatasetError::HttpStatus {
                public_message: Some(payload),
                ..
            } => assert_eq!(payload.chars().count(), MAX_REASON_CHARS + 1),
            other => panic!("missing bounded public payload: {other:?}"),
        }
    }

    #[test]
    fn public_error_trims_control_space_before_the_public_bound() {
        let body = format!("{}actual failure", "\u{001c}".repeat(513));
        let transport = scripted(RequestRecord {
            status: Some(503),
            error: Some(ErrorDetails::http(503, body)),
            ..RequestRecord::default()
        });
        let error = run_fetch(&transport, "https://example.invalid/sharegpt")
            .expect_err("the controlled 503 must fail")
            .into_public_download("ShareGPT", "https://example.invalid/sharegpt.json");
        assert_eq!(
            error.to_string(),
            "Failed to download ShareGPT dataset from https://example.invalid/sharegpt.json: \
             HTTP 503 HttpError: actual failure"
        );
    }

    #[test]
    fn an_absent_response_record_is_not_cached_and_gets_the_full_public_error() {
        let _lock = env_lock();
        let _coding = EnvVarRestore::unset(DATASET_ACCEPT_ENCODING_ENV);
        let absent = RequestRecord {
            status: Some(200),
            responses: Vec::new(),
            ..RequestRecord::default()
        };
        let transport = scripted(absent);
        let cache_dir = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(cache_dir.path());
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let url = "https://user:password@example.invalid/sharegpt.json";
        let error = runtime
            .block_on(fetcher.fetch_with_transport_for_test(url, "absent-response", &transport))
            .expect_err("an absent response record cannot become a cache entry");
        assert!(matches!(error, DatasetError::NoResponseBody), "{error:?}");
        assert!(!fetcher.cache_path("absent-response").exists());
        assert_eq!(std::fs::read_dir(cache_dir.path()).unwrap().count(), 0);

        let public = error.into_public_download(
            "ShareGPT",
            &aiperf_core::model::exchange::redact::redact_url(url),
        );
        let message = public.to_string();
        let redacted_url = aiperf_core::model::exchange::redact::redact_url(url);
        assert_eq!(
            message,
            format!(
                "Failed to download ShareGPT dataset from {redacted_url}: the server returned no response"
            )
        );
        assert!(!message.contains("password"));
    }

    /// A `206` to an unconditional request would present a truncated document as
    /// complete, so it stays an error.
    #[test]
    fn a_206_without_a_range_request_is_an_error() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let partial = RequestRecord {
            status: Some(206),
            response_headers: BTreeMap::from([(
                "content-range".to_string(),
                "bytes 0-9/100".to_string(),
            )]),
            responses: vec![text_body(b"0123456789")],
            ..RequestRecord::default()
        };
        let transport = scripted(partial);
        let error = run_fetch(&transport, "https://huggingface.co/x.json")
            .expect_err("an unconditional 206 must not be accepted");
        assert!(
            matches!(&error, DatasetError::HttpStatus { status: 206, .. }),
            "expected a typed 206 error, got {error}"
        );
    }

    /// A `206` that starts at a different offset is a different representation
    /// and must not be spliced into the document.
    #[test]
    fn a_206_at_the_wrong_offset_fails_closed() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let partial = RequestRecord {
            status: Some(206),
            response_headers: BTreeMap::from([(
                "content-range".to_string(),
                "bytes 500-509/1000".to_string(),
            )]),
            responses: vec![text_body(b"0123456789")],
            ..RequestRecord::default()
        };
        let transport = scripted(partial);
        let error = run_fetch_outcome_with_range(
            &transport,
            "https://us.aws.cdn.hf.co/x",
            None,
            None,
            false,
            Some((0, 9)),
        )
        .expect_err("a mismatched Content-Range must fail closed");
        assert!(
            error.to_string().contains("bytes 500-509/1000"),
            "the diagnostic must name the offending Content-Range: {error}"
        );
    }

    /// A short 206 whose own Content-Range says more representation bytes exist
    /// is not a complete prefix, even when its body is a valid JSON document.
    #[test]
    fn a_short_206_with_more_representation_bytes_fails_closed() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let body = br#"[{"text":"row"}]"#;
        let partial = RequestRecord {
            status: Some(206),
            response_headers: BTreeMap::from([(
                "content-range".to_string(),
                format!("bytes 0-{}/1000000", body.len() - 1),
            )]),
            responses: vec![text_body(body)],
            ..RequestRecord::default()
        };
        let transport = scripted(partial);
        let error = run_fetch_outcome_with_range(
            &transport,
            "https://us.aws.cdn.hf.co/rows.json",
            None,
            None,
            false,
            Some((0, 131_071)),
        )
        .expect_err("a short 206 must not become a complete dataset");
        assert!(error.to_string().contains("Content-Range"), "{error}");
    }

    #[test]
    fn a_206_body_must_match_its_content_range_length() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let partial = RequestRecord {
            status: Some(206),
            response_headers: BTreeMap::from([(
                "content-range".to_string(),
                "bytes 0-9/100".to_string(),
            )]),
            responses: vec![text_body(b"short")],
            ..RequestRecord::default()
        };
        let transport = scripted(partial);
        let error = run_fetch_outcome_with_range(
            &transport,
            "https://us.aws.cdn.hf.co/rows.json",
            None,
            None,
            false,
            Some((0, 9)),
        )
        .expect_err("the declared range and actual body length disagree");
        assert!(error.to_string().contains("body"), "{error}");
    }

    #[test]
    fn a_short_206_is_complete_when_its_total_ends_the_representation() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let partial = RequestRecord {
            status: Some(206),
            response_headers: BTreeMap::from([(
                "content-range".to_string(),
                "bytes 0-4/5".to_string(),
            )]),
            responses: vec![text_body(b"[1,2]")],
            ..RequestRecord::default()
        };
        let transport = scripted(partial);
        let outcome = run_fetch_outcome_with_range(
            &transport,
            "https://us.aws.cdn.hf.co/rows.json",
            None,
            None,
            false,
            Some((0, 9)),
        )
        .expect("the range reached the representation's actual end");
        assert_eq!(outcome.bytes.as_deref(), Some(&b"[1,2]"[..]));
    }

    /// A `206` without a `Content-Range` is a protocol violation.
    #[test]
    fn a_206_without_content_range_fails_closed() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let partial = RequestRecord {
            status: Some(206),
            responses: vec![text_body(b"0123456789")],
            ..RequestRecord::default()
        };
        let transport = scripted(partial);
        let error = run_fetch_outcome_with_range(
            &transport,
            "https://us.aws.cdn.hf.co/x",
            None,
            None,
            false,
            Some((0, 9)),
        )
        .expect_err("a 206 without Content-Range must fail closed");
        assert!(error.to_string().contains("without a Content-Range"));
    }

    /// A prefix never shares the full-document cache key, so it can never be
    /// served as the whole representation.
    #[test]
    fn a_ranged_cache_key_is_distinct_from_the_document_key() {
        let url = "https://huggingface.co/datasets/x/resolve/main/a.json";
        assert_ne!(ranged_cache_key(url, 0, 1023), url);
        assert_ne!(
            ranged_cache_key(url, 0, 1023),
            ranged_cache_key(url, 0, 4095)
        );
        assert_eq!(
            ranged_cache_key(url, 0, 1023),
            ranged_cache_key(url, 0, 1023),
            "the same window must address the same entry"
        );
    }

    #[test]
    fn transport_redirect_error_is_terminal_without_another_get() {
        let _lock = env_lock();
        // An empty NETRC is a path that cannot open, so the ambient home
        // file is never consulted.
        let _netrc = EnvVarRestore::set("NETRC", "");
        let redirect = RequestRecord {
            status: Some(302),
            error: Some(ErrorDetails::http(
                302,
                "redirect outside original origin refused",
            )),
            response_headers: BTreeMap::from([("location".to_string(), "<redacted>".to_string())]),
            ..RequestRecord::default()
        };
        let transport = ScriptedTransport {
            records: RefCell::new(vec![redirect]),
            requested_urls: RefCell::new(Vec::new()),
            requested_headers: RefCell::new(Vec::new()),
            requested_secrets: RefCell::new(Vec::new()),
            requested_methods: RefCell::new(Vec::new()),
        };
        let error = run_fetch(&transport, "https://huggingface.co/model/tokenizer.json")
            .expect_err("a refused redirect must be terminal");
        assert!(!format!("{error}").contains("<redacted>"));
        // The refused redirect names the policy and the local-file
        // remedy instead of the raw `ErrorDetails { ... }` Debug dump.
        assert_eq!(
            error.to_string(),
            "invalid dataset: failed to download dataset: HttpError (code 302): redirect \
             outside original origin refused; AIPerf refuses redirects that leave the original \
             origin — download the file yourself and load the local copy with --input-file"
        );
        assert_eq!(
            transport.requested_urls.borrow().as_slice(),
            ["https://huggingface.co/model/tokenizer.json"]
        );
    }

    fn scripted(record: RequestRecord) -> ScriptedTransport {
        ScriptedTransport {
            records: RefCell::new(vec![record]),
            requested_urls: RefCell::new(Vec::new()),
            requested_headers: RefCell::new(Vec::new()),
            requested_secrets: RefCell::new(Vec::new()),
            requested_methods: RefCell::new(Vec::new()),
        }
    }

    #[test]
    fn non_success_record_status_is_typed_with_the_body_as_reason() {
        let _lock = env_lock();
        // An empty NETRC is a path that cannot open, so the ambient home
        // file is never consulted.
        let _netrc = EnvVarRestore::set("NETRC", "");
        let gated = scripted(RequestRecord {
            status: Some(403),
            responses: vec![text_body(b"Access to model org/gated is restricted.")],
            ..RequestRecord::default()
        });
        let error = run_fetch(&gated, "https://huggingface.co/api/models/org/gated").unwrap_err();
        assert!(
            matches!(&error, DatasetError::HttpStatus { status: 403, message, .. }
                if message == "Access to model org/gated is restricted."),
            "{error:?}"
        );
    }

    #[test]
    fn origin_http_error_with_matching_record_status_is_typed() {
        let _lock = env_lock();
        // An empty NETRC is a path that cannot open, so the ambient home
        // file is never consulted.
        let _netrc = EnvVarRestore::set("NETRC", "");
        let missing = scripted(RequestRecord {
            status: Some(404),
            error: Some(ErrorDetails::http_with_reason(
                404,
                "Custom Repository Reason",
                "Repository not found",
            )),
            ..RequestRecord::default()
        });
        let error = run_fetch(&missing, "https://huggingface.co/api/models/x").unwrap_err();
        assert!(
            matches!(&error, DatasetError::HttpStatus { status: 404, message, error_type, .. }
                if message == "Repository not found" && error_type == "Custom Repository Reason"),
            "{error:?}"
        );
    }

    #[test]
    fn proxy_connect_refusal_without_record_status_stays_untyped() {
        let _lock = env_lock();
        // An empty NETRC is a path that cannot open, so the ambient home
        // file is never consulted.
        let _netrc = EnvVarRestore::set("NETRC", "");
        let proxy = scripted(RequestRecord {
            error: Some(ErrorDetails::http(
                407,
                "proxy CONNECT to huggingface.co:443 returned HTTP 407",
            )),
            ..RequestRecord::default()
        });
        let error = run_fetch(&proxy, "https://huggingface.co/api/models/x").unwrap_err();
        assert!(matches!(&error, DatasetError::Download(_)), "{error:?}");
        // The untyped transport failure renders the structured
        // fields, never the `ErrorDetails { ... }` Debug dump.
        assert_eq!(
            error.to_string(),
            "invalid dataset: failed to download dataset: HttpError (code 407): proxy CONNECT \
             to huggingface.co:443 returned HTTP 407"
        );
        assert!(
            !error.to_string().contains("ErrorDetails {"),
            "the Debug struct dump must be gone: {error}"
        );
    }

    #[test]
    fn long_reasons_are_bounded_with_an_ellipsis() {
        let reason = bounded_reason(&"x".repeat(2000));
        assert_eq!(reason.chars().count(), MAX_REASON_CHARS + 1);
        assert!(reason.ends_with('…'));
        assert_eq!(bounded_reason("  short  "), "short");
    }

    #[test]
    fn successful_scripted_download_retains_exact_body() {
        let _lock = env_lock();
        // An empty NETRC is a path that cannot open, so the ambient home
        // file is never consulted.
        let _netrc = EnvVarRestore::set("NETRC", "");
        let ok = RequestRecord {
            status: Some(200),
            responses: vec![text_body(b"{\"tokenizer\":true}")],
            ..RequestRecord::default()
        };
        let transport = ScriptedTransport {
            records: RefCell::new(vec![ok]),
            requested_urls: RefCell::new(Vec::new()),
            requested_headers: RefCell::new(Vec::new()),
            requested_secrets: RefCell::new(Vec::new()),
            requested_methods: RefCell::new(Vec::new()),
        };
        let bytes = run_fetch(&transport, "https://huggingface.co/model/tokenizer.json").unwrap();
        assert_eq!(bytes.as_ref(), b"{\"tokenizer\":true}");
        assert_eq!(transport.requested_urls.borrow().len(), 1);
    }

    /// Run the retry loop against a scripted transport with a recording sleeper,
    /// so the schedule is asserted without waiting on a real clock.
    fn run_retrying(
        transport: &ScriptedTransport,
        url: &str,
        policy: RetryPolicy,
        delays: &RefCell<Vec<Duration>>,
    ) -> Result<FetchOutcome> {
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let local = tokio::task::LocalSet::new();
        runtime.block_on(local.run_until(with_transient_retry(
            || {
                fetch_once(FetchAttempt {
                    transport,
                    url,
                    bearer_token: None,
                    trust_env: false,
                    validator: None,
                    range: None,
                    max_response_body_bytes: None,
                    method: DatasetRequestMethod::Get,
                })
            },
            |delay| {
                delays.borrow_mut().push(delay);
                std::future::ready(())
            },
            policy,
        )))
    }

    fn transient_record(status: u16, retry_after: Option<&str>) -> RequestRecord {
        let headers = retry_after
            .map(|value| BTreeMap::from([("retry-after".to_owned(), value.to_owned())]))
            .unwrap_or_default();
        RequestRecord {
            status: Some(status),
            response_headers: headers,
            ..RequestRecord::default()
        }
    }

    #[test]
    fn a_429_is_retried_and_a_later_success_is_returned() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let transport = ScriptedTransport {
            records: RefCell::new(vec![transient_record(429, Some("0")), ok_record(b"page")]),
            requested_urls: RefCell::new(Vec::new()),
            requested_headers: RefCell::new(Vec::new()),
            requested_secrets: RefCell::new(Vec::new()),
            requested_methods: RefCell::new(Vec::new()),
        };
        let delays = RefCell::new(Vec::new());
        let outcome = run_retrying(
            &transport,
            "https://datasets-server.huggingface.co/rows",
            RetryPolicy::default(),
            &delays,
        )
        .unwrap();
        assert_eq!(outcome.bytes.as_deref(), Some(&b"page"[..]));
        assert_eq!(transport.requested_urls.borrow().len(), 2);
        assert_eq!(delays.borrow().as_slice(), [Duration::ZERO]);
    }

    #[test]
    fn a_400_is_not_retried() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let transport = scripted(RequestRecord {
            status: Some(400),
            responses: vec![text_body(b"bad request")],
            ..RequestRecord::default()
        });
        let delays = RefCell::new(Vec::new());
        let error = run_retrying(
            &transport,
            "https://datasets-server.huggingface.co/rows",
            RetryPolicy::default(),
            &delays,
        )
        .unwrap_err();
        assert!(
            matches!(error, DatasetError::HttpStatus { status: 400, .. }),
            "{error:?}"
        );
        assert_eq!(
            transport.requested_urls.borrow().len(),
            1,
            "a definite 400 must be surfaced without a retry"
        );
        assert!(delays.borrow().is_empty());
    }

    #[test]
    fn a_retry_after_is_honoured_when_it_fits_the_budget() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let transport = ScriptedTransport {
            records: RefCell::new(vec![transient_record(503, Some("2")), ok_record(b"page")]),
            requested_urls: RefCell::new(Vec::new()),
            requested_headers: RefCell::new(Vec::new()),
            requested_secrets: RefCell::new(Vec::new()),
            requested_methods: RefCell::new(Vec::new()),
        };
        let delays = RefCell::new(Vec::new());
        run_retrying(
            &transport,
            "https://datasets-server.huggingface.co/rows",
            RetryPolicy::default(),
            &delays,
        )
        .unwrap();
        assert_eq!(delays.borrow().as_slice(), [Duration::from_secs(2)]);
    }

    #[test]
    fn a_retry_after_beyond_the_budget_is_not_retried_early() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let transport = ScriptedTransport {
            records: RefCell::new(vec![
                transient_record(429, Some("3600")),
                ok_record(b"page"),
            ]),
            requested_urls: RefCell::new(Vec::new()),
            requested_headers: RefCell::new(Vec::new()),
            requested_secrets: RefCell::new(Vec::new()),
            requested_methods: RefCell::new(Vec::new()),
        };
        let delays = RefCell::new(Vec::new());
        let error = run_retrying(
            &transport,
            "https://datasets-server.huggingface.co/rows",
            RetryPolicy::default(),
            &delays,
        )
        .unwrap_err();
        assert!(
            matches!(error, DatasetError::HttpStatus { status: 429, .. }),
            "{error:?}"
        );
        assert_eq!(
            transport.requested_urls.borrow().len(),
            1,
            "an origin asking for a wait beyond the budget must not be retried early"
        );
        assert!(delays.borrow().is_empty());
    }

    #[test]
    fn transient_failures_stop_at_the_attempt_bound() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let transport = ScriptedTransport {
            records: RefCell::new(vec![
                transient_record(500, Some("0")),
                transient_record(500, Some("0")),
                transient_record(500, Some("0")),
                ok_record(b"never reached"),
            ]),
            requested_urls: RefCell::new(Vec::new()),
            requested_headers: RefCell::new(Vec::new()),
            requested_secrets: RefCell::new(Vec::new()),
            requested_methods: RefCell::new(Vec::new()),
        };
        let delays = RefCell::new(Vec::new());
        let error = run_retrying(
            &transport,
            "https://datasets-server.huggingface.co/rows",
            RetryPolicy::default(),
            &delays,
        )
        .unwrap_err();
        assert!(
            matches!(error, DatasetError::HttpStatus { status: 500, .. }),
            "{error:?}"
        );
        assert_eq!(
            transport.requested_urls.borrow().len(),
            3,
            "the default policy makes three attempts in total"
        );
    }

    #[test]
    fn a_connection_failure_without_a_status_is_retried() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let transport = ScriptedTransport {
            records: RefCell::new(vec![
                RequestRecord {
                    error: Some(ErrorDetails::other("connection reset by peer")),
                    ..RequestRecord::default()
                },
                ok_record(b"page"),
            ]),
            requested_urls: RefCell::new(Vec::new()),
            requested_headers: RefCell::new(Vec::new()),
            requested_secrets: RefCell::new(Vec::new()),
            requested_methods: RefCell::new(Vec::new()),
        };
        let delays = RefCell::new(Vec::new());
        let outcome = run_retrying(
            &transport,
            "https://datasets-server.huggingface.co/rows",
            RetryPolicy::default(),
            &delays,
        )
        .unwrap();
        assert_eq!(outcome.bytes.as_deref(), Some(&b"page"[..]));
        assert_eq!(transport.requested_urls.borrow().len(), 2);
        assert_eq!(delays.borrow().as_slice(), [Duration::from_secs(1)]);
    }

    /// A cached validator becomes the conditional header the origin revalidates
    /// against: an `ETag` uses `If-None-Match` and a `Last-Modified` pin uses
    /// `If-Modified-Since`.
    #[test]
    fn a_conditional_get_sends_the_cached_validator() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let etag = scripted(ok_record(b"body"));
        run_fetch_outcome(
            &etag,
            "https://example.test/data.jsonl",
            None,
            Some("etag:\"v1\""),
        )
        .unwrap();
        assert_eq!(
            etag.requested_headers.borrow()[0]
                .get("If-None-Match")
                .map(String::as_str),
            Some("\"v1\"")
        );
        assert!(
            etag.requested_headers.borrow()[0]
                .get("If-Modified-Since")
                .is_none(),
            "an ETag pin must not also send If-Modified-Since"
        );

        let last_modified = scripted(ok_record(b"body"));
        run_fetch_outcome(
            &last_modified,
            "https://example.test/data.jsonl",
            None,
            Some("lm:Mon, 01 Jan 2026 00:00:00 GMT|42"),
        )
        .unwrap();
        assert_eq!(
            last_modified.requested_headers.borrow()[0]
                .get("If-Modified-Since")
                .map(String::as_str),
            Some("Mon, 01 Jan 2026 00:00:00 GMT")
        );
    }

    /// A `304 Not Modified` is a success with no body, and the cached validator
    /// stands: the origin sent no new representation to re-derive one from.
    #[test]
    fn a_304_answer_reports_no_bytes_and_keeps_the_validator() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let not_modified = scripted(RequestRecord {
            status: Some(304),
            ..RequestRecord::default()
        });
        let outcome = run_fetch_outcome(
            &not_modified,
            "https://example.test/data.jsonl",
            None,
            Some("etag:\"v1\""),
        )
        .unwrap();
        assert!(outcome.bytes.is_none(), "a 304 carries no body");
        assert_eq!(outcome.validator.as_deref(), Some("etag:\"v1\""));
    }

    /// A fresh response reports the validator the origin sent, so the caller can
    /// record it for the next revalidation. An origin with no validator yields
    /// `None`, which keeps the object unversioned.
    #[test]
    fn a_200_answer_reports_the_origin_validator() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let etag = scripted(RequestRecord {
            status: Some(200),
            response_headers: BTreeMap::from([("etag".to_owned(), "\"abc\"".to_owned())]),
            responses: vec![text_body(b"body")],
            ..RequestRecord::default()
        });
        let outcome =
            run_fetch_outcome(&etag, "https://example.test/data.jsonl", None, None).unwrap();
        assert_eq!(outcome.validator.as_deref(), Some("etag:\"abc\""));

        let last_modified = scripted(RequestRecord {
            status: Some(200),
            response_headers: BTreeMap::from([
                (
                    "last-modified".to_owned(),
                    "Mon, 01 Jan 2026 00:00:00 GMT".to_owned(),
                ),
                ("content-length".to_owned(), "042".to_owned()),
            ]),
            responses: vec![text_body(b"body")],
            ..RequestRecord::default()
        });
        let outcome = run_fetch_outcome(
            &last_modified,
            "https://example.test/data.jsonl",
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            outcome.validator.as_deref(),
            Some("lm:Mon, 01 Jan 2026 00:00:00 GMT|42")
        );

        let unversioned = scripted(ok_record(b"body"));
        let outcome =
            run_fetch_outcome(&unversioned, "https://example.test/data.jsonl", None, None).unwrap();
        assert_eq!(
            outcome.validator, None,
            "an origin with no validator leaves the object unversioned"
        );
    }

    /// An unconditional request that gets a 304 is a protocol violation, not a
    /// cache hit: there is no cached copy to serve.
    #[test]
    fn an_unconditional_304_is_a_protocol_error() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let not_modified = scripted(RequestRecord {
            status: Some(304),
            ..RequestRecord::default()
        });
        let error = run_fetch_outcome(&not_modified, "https://example.test/data.jsonl", None, None)
            .unwrap_err();
        assert!(matches!(error, DatasetError::Download(_)), "{error:?}");
        assert!(error.to_string().contains("304"), "{error}");
    }

    #[test]
    fn an_unconditional_304_preserves_the_endpoint_reason() {
        let not_modified = scripted(RequestRecord {
            status: Some(304),
            error: Some(ErrorDetails::http_with_reason(
                304,
                "Custom Cache Response",
                "use the existing cache",
            )),
            ..RequestRecord::default()
        });
        let error = run_fetch_outcome(&not_modified, "https://example.test/data.jsonl", None, None)
            .unwrap_err();
        let public = error.into_public_download("SpecBench", "https://example.test/data.jsonl");
        assert_eq!(
            public.to_string(),
            "Failed to download SpecBench dataset from https://example.test/data.jsonl: \
             HTTP 304 Custom Cache Response: use the existing cache"
        );
    }

    /// A validator that would split the request header is never sent; the
    /// request stays unconditional and the object is downloaded again.
    #[test]
    fn a_validator_containing_a_newline_is_never_sent() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let transport = scripted(ok_record(b"body"));
        run_fetch_outcome(
            &transport,
            "https://example.test/data.jsonl",
            None,
            Some("etag:\"v1\"\r\nX-Injected: yes"),
        )
        .unwrap();
        assert!(
            transport.requested_headers.borrow()[0]
                .get("If-None-Match")
                .is_none(),
            "a CR/LF-bearing validator must not become a header"
        );
    }

    #[test]
    fn cache_keys_are_path_safe_and_stable() {
        let fetcher = HttpDatasetFetcher::new("cache");
        let first = fetcher.cache_path("https://example.com/a?token=secret");
        let second = fetcher.cache_path("https://example.com/a?token=secret");
        assert_eq!(first, second);
        assert_eq!(first.file_name().unwrap().to_string_lossy().len(), 64);
        assert!(!first.to_string_lossy().contains("secret"));
    }

    /// Persist `bytes` at `cache_path` and return the entry's sidecar path.
    fn persisted_entry(directory: &tempfile::TempDir, bytes: &'static [u8]) -> PathBuf {
        let cache_path = directory.path().join("entry");
        persist_cache(&cache_path, &Bytes::from_static(bytes)).unwrap();
        cache_path
    }

    #[test]
    fn a_verified_entry_serves_its_exact_bytes() {
        let directory = tempfile::tempdir().unwrap();
        let cache_path = persisted_entry(&directory, b"{\"row\":1}");
        assert_eq!(
            read_verified_cache(&cache_path).as_deref(),
            Some(&b"{\"row\":1}"[..])
        );
    }

    /// An entry written before the sidecar existed is a miss, not a hit.
    #[test]
    fn an_entry_without_a_sidecar_is_a_miss() {
        let directory = tempfile::tempdir().unwrap();
        let cache_path = persisted_entry(&directory, b"stale");
        std::fs::remove_file(sidecar_path(&cache_path)).unwrap();
        assert!(read_verified_cache(&cache_path).is_none());
    }

    /// A same-length corruption passes a size check, so the digest must decide.
    #[test]
    fn a_same_length_corruption_is_a_miss() {
        let directory = tempfile::tempdir().unwrap();
        let cache_path = persisted_entry(&directory, b"right");
        std::fs::write(&cache_path, b"wrong").unwrap();
        assert!(read_verified_cache(&cache_path).is_none());
    }

    #[test]
    fn a_truncated_entry_is_a_miss() {
        let directory = tempfile::tempdir().unwrap();
        let cache_path = persisted_entry(&directory, b"complete");
        std::fs::write(&cache_path, b"com").unwrap();
        assert!(read_verified_cache(&cache_path).is_none());
    }

    #[test]
    fn an_entry_from_another_sidecar_schema_is_a_miss() {
        let directory = tempfile::tempdir().unwrap();
        let cache_path = persisted_entry(&directory, b"bytes");
        let sidecar = sidecar_path(&cache_path);
        let mut entry: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&sidecar).unwrap()).unwrap();
        entry["version"] = serde_json::json!(CACHE_ENTRY_VERSION + 1);
        std::fs::write(&sidecar, serde_json::to_vec(&entry).unwrap()).unwrap();
        assert!(read_verified_cache(&cache_path).is_none());
    }

    #[test]
    fn the_sidecar_records_the_digest_and_length_without_the_source() {
        let directory = tempfile::tempdir().unwrap();
        let cache_path = persisted_entry(&directory, b"payload");
        let entry: CacheEntry =
            serde_json::from_slice(&std::fs::read(sidecar_path(&cache_path)).unwrap()).unwrap();
        assert_eq!(entry.version, CACHE_ENTRY_VERSION);
        assert_eq!(entry.size_bytes, 7);
        assert_eq!(
            entry.sha256,
            "239f59ed55e737c77147cf55ad0c1b030b6d7ee748a7426952f9b852d5a935e5"
        );
    }

    /// Both files land through a rename, so no temporary survives a write.
    #[test]
    fn persisting_leaves_only_the_entry_and_its_sidecar() {
        let directory = tempfile::tempdir().unwrap();
        persisted_entry(&directory, b"payload");
        let mut names: Vec<String> = std::fs::read_dir(directory.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        assert_eq!(names, ["entry", "entry.json"]);
    }

    /// A verified hit answers without touching the network: the URL is unroutable.
    #[test]
    fn a_verified_hit_never_contacts_the_origin() {
        // `new` reads `AIPERF_DATASET_ACCEPT_ENCODING`, and an unsupported value
        // held by a concurrent test would make `fetch` return a validation
        // error instead of the cached hit.
        let _lock = env_lock();
        let directory = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let cache_key = "https://example.invalid/dataset.jsonl";
        persist_cache(
            &fetcher.cache_path(cache_key),
            &Bytes::from_static(b"cached"),
        )
        .unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let bytes = runtime
            .block_on(fetcher.fetch("https://example.invalid/dataset.jsonl", cache_key, None))
            .unwrap();
        assert_eq!(bytes.as_ref(), b"cached");
    }

    /// The revisioned entry point reports a cache hit without a revision, and
    /// never contacts the origin.
    #[test]
    fn a_revisioned_cache_hit_reports_from_cache_and_no_revision() {
        let _lock = env_lock();
        let directory = tempfile::tempdir().unwrap();
        let fetcher = HttpDatasetFetcher::new(directory.path());
        let cache_key = "hf-rows:org/ds:rev-1:default:train:250:100:100";
        persist_cache(
            &fetcher.cache_path(cache_key),
            &Bytes::from_static(b"cached page"),
        )
        .unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .build()
            .unwrap();
        let outcome = runtime
            .block_on(fetcher.fetch_retrying_revisioned(
                "https://example.invalid/rows",
                Some(cache_key),
                None,
            ))
            .unwrap();
        assert_eq!(outcome.bytes.as_deref(), Some(b"cached page".as_slice()));
        assert!(outcome.from_cache, "a seeded entry is a cache hit");
        assert_eq!(
            outcome.revision, None,
            "a cache hit reports no revision; the entry is already keyed by one"
        );
    }

    /// `fetch_once` reports the origin's `x-revision`, and reports none when the
    /// origin sends none. The transport lowercases header names, so the
    /// lowercase spelling here is the one the real client produces.
    #[test]
    fn x_revision_is_reported_and_absent_is_none() {
        let _lock = env_lock();
        let _netrc = EnvVarRestore::set("NETRC", "");
        let revisioned = scripted(RequestRecord {
            status: Some(200),
            response_headers: BTreeMap::from([(
                "x-revision".to_owned(),
                "8b0048ad6ae8c22f46a78c15559dec98feef5539".to_owned(),
            )]),
            responses: vec![text_body(b"page")],
            ..RequestRecord::default()
        });
        let outcome = run_fetch_outcome(
            &revisioned,
            "https://datasets-server.huggingface.co/rows",
            None,
            None,
        )
        .unwrap();
        assert_eq!(
            outcome.revision.as_deref(),
            Some("8b0048ad6ae8c22f46a78c15559dec98feef5539")
        );
        assert!(!outcome.from_cache);

        let unversioned = scripted(ok_record(b"page"));
        let outcome = run_fetch_outcome(
            &unversioned,
            "https://datasets-server.huggingface.co/rows",
            None,
            None,
        )
        .unwrap();
        assert_eq!(outcome.revision, None, "an absent header reports none");

        let empty = scripted(RequestRecord {
            status: Some(200),
            response_headers: BTreeMap::from([("x-revision".to_owned(), String::new())]),
            responses: vec![text_body(b"page")],
            ..RequestRecord::default()
        });
        let outcome = run_fetch_outcome(
            &empty,
            "https://datasets-server.huggingface.co/rows",
            None,
            None,
        )
        .unwrap();
        assert_eq!(outcome.revision, None, "an empty header is not an identity");
    }

    fn run_fetch_with_token(
        transport: &ScriptedTransport,
        url: &str,
        bearer_token: Option<&str>,
    ) -> Result<Bytes> {
        let outcome = run_fetch_outcome(transport, url, bearer_token, None)?;
        outcome.bytes.ok_or_else(|| {
            DatasetError::Validation("unexpected 304 to an unconditional request".to_owned())
        })
    }

    fn ok_record(body: &'static [u8]) -> RequestRecord {
        RequestRecord {
            status: Some(200),
            responses: vec![text_body(body)],
            ..RequestRecord::default()
        }
    }

    /// yarl's `url.host` is the bare IPv6 address and the lowercased domain, so
    /// `machine ::1` must match `http://[::1]/`; `Url::host_str` would give the
    /// bracketed form and never match.
    #[test]
    fn netrc_host_matches_the_oracle_host_representation() {
        let host = |url: &str| netrc_host(&url::Url::parse(url).unwrap());
        assert_eq!(host("http://[::1]:8080/x").as_deref(), Some("::1"));
        assert_eq!(host("http://127.0.0.1:9/x").as_deref(), Some("127.0.0.1"));
        assert_eq!(
            host("https://Example.TEST/x").as_deref(),
            Some("example.test")
        );
    }

    /// A netrc `machine` entry for the authored dataset host is composed into
    /// the request, and its password is registered as secret provenance.
    #[test]
    fn netrc_credentials_are_composed_for_the_authored_host() {
        let _lock = env_lock();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("netrc");
        std::fs::write(&path, "machine example.test login user password pass\n").unwrap();
        let _netrc = EnvVarRestore::set("NETRC", &path);
        let _trust = EnvVarRestore::set("AIPERF_HTTP_TRUST_ENV", "true");
        let transport = scripted(ok_record(b"dataset"));
        let bytes = run_fetch(&transport, "https://example.test/dataset.jsonl").unwrap();
        assert_eq!(bytes.as_ref(), b"dataset");
        assert_eq!(
            transport.requested_headers.borrow()[0]
                .get("Authorization")
                .map(String::as_str),
            Some("Basic dXNlcjpwYXNz")
        );
        assert!(
            transport.requested_secrets.borrow()[0].contains_text("pass"),
            "the netrc password must be registered as secret provenance"
        );
    }

    /// The credential boundary fails closed: without the ambient opt-in the
    /// public-dataset lane sends nothing, matching the oracle's
    /// `trust_env=False` default. A user with a `default` entry must not leak
    /// it to huggingface.co or a ShareGPT host on an unauthenticated download.
    #[test]
    fn netrc_credentials_are_not_sent_without_the_trust_env_opt_in() {
        let _lock = env_lock();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("netrc");
        std::fs::write(&path, "default login user password pass\n").unwrap();
        let _netrc = EnvVarRestore::set("NETRC", &path);
        let _trust = EnvVarRestore::unset("AIPERF_HTTP_TRUST_ENV");
        let transport = scripted(ok_record(b"dataset"));
        run_fetch(&transport, "https://example.test/dataset.jsonl").unwrap();
        assert!(
            transport.requested_headers.borrow()[0]
                .get("Authorization")
                .is_none(),
            "the ambient credential must stay home unless AIPERF_HTTP_TRUST_ENV opts in"
        );
    }

    /// An unparseable or empty opt-in is not an opt-in.
    #[test]
    fn unparseable_trust_env_leaves_the_credential_unsent() {
        let _lock = env_lock();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("netrc");
        std::fs::write(&path, "default login user password pass\n").unwrap();
        let _netrc = EnvVarRestore::set("NETRC", &path);
        let _trust = EnvVarRestore::set("AIPERF_HTTP_TRUST_ENV", "maybe");
        let transport = scripted(ok_record(b"dataset"));
        run_fetch(&transport, "https://example.test/dataset.jsonl").unwrap();
        assert!(
            transport.requested_headers.borrow()[0]
                .get("Authorization")
                .is_none(),
            "an unparseable opt-in must fail closed"
        );
    }

    /// The remote `--input-file` lane opts in explicitly: the oracle opens that
    /// session with `trust_env=True`, so it reads `.netrc` without the
    /// public-lane environment gate.
    #[test]
    fn an_explicit_trust_env_enables_the_remote_lane_credential() {
        let _lock = env_lock();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("netrc");
        std::fs::write(&path, "machine example.test login user password pass\n").unwrap();
        let _netrc = EnvVarRestore::set("NETRC", &path);
        let _trust = EnvVarRestore::unset("AIPERF_HTTP_TRUST_ENV");
        let transport = scripted(ok_record(b"dataset"));
        run_fetch_outcome_with_trust(
            &transport,
            "https://example.test/dataset.jsonl",
            None,
            None,
            true,
        )
        .unwrap();
        assert_eq!(
            transport.requested_headers.borrow()[0]
                .get("Authorization")
                .map(String::as_str),
            Some("Basic dXNlcjpwYXNz"),
            "an explicitly trusted lane must send the netrc credential"
        );
    }

    /// Hosted acquisition disables the ambient `.netrc` credential on every
    /// lane it gates, even with the operator's `AIPERF_HTTP_TRUST_ENV` opt-in
    /// set and a matching entry present: the online hosted policy forbids it,
    /// the remote `--input-file` lane takes that decision instead of its
    /// unconditional native `trust_env`, and the request carries no header.
    #[test]
    fn hosted_acquisition_never_sends_the_ambient_netrc_credential() {
        let _lock = env_lock();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("netrc");
        std::fs::write(&path, "machine example.test login user password pass\n").unwrap();
        let _netrc = EnvVarRestore::set("NETRC", &path);
        let _trust = EnvVarRestore::set("AIPERF_HTTP_TRUST_ENV", "true");
        let hosted =
            crate::hosted::preparation::acquisition_policy(&crate::hosted::HostEnvironment {
                offline: false,
                ..Default::default()
            });
        assert!(
            !hosted.is_cache_only(),
            "the hosted policy under test is online"
        );
        assert!(!hosted.permits_ambient_netrc());
        // Cache-only hosted acquisition sends nothing, so it permits none.
        assert!(
            !crate::hosted::preparation::acquisition_policy(
                &crate::hosted::HostEnvironment::default()
            )
            .permits_ambient_netrc()
        );
        let transport = scripted(ok_record(b"dataset"));
        run_fetch_outcome_with_trust(
            &transport,
            "https://example.test/dataset.jsonl",
            None,
            None,
            hosted.permits_ambient_netrc(),
        )
        .unwrap();
        assert!(
            transport.requested_headers.borrow()[0]
                .get("Authorization")
                .is_none(),
            "hosted acquisition must never attach the ambient netrc credential"
        );
        // The public-dataset builder's own override is proven end-to-end by
        // `dataset::integration::netrc_acquisition`, which builds a public
        // dataset against a recording origin. Rebuilding the same
        // `with_trust_env(hosted.permits_ambient_netrc())` expression here
        // would only re-assert the boolean above: it would still pass if the
        // builder's override were deleted.
    }

    /// Native acquisition keeps its netrc policy: the default policy permits
    /// the lane's own decision, so the remote `--input-file` lane still sends a
    /// matching entry without the public-lane opt-in.
    #[test]
    fn native_acquisition_still_sends_the_netrc_credential_on_the_remote_lane() {
        let _lock = env_lock();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("netrc");
        std::fs::write(&path, "machine example.test login user password pass\n").unwrap();
        let _netrc = EnvVarRestore::set("NETRC", &path);
        let _trust = EnvVarRestore::unset("AIPERF_HTTP_TRUST_ENV");
        let native = crate::dataset::loader::AcquisitionPolicy::default();
        assert!(native.permits_ambient_netrc());
        let transport = scripted(ok_record(b"dataset"));
        run_fetch_outcome_with_trust(
            &transport,
            "https://example.test/dataset.jsonl",
            None,
            None,
            native.permits_ambient_netrc(),
        )
        .unwrap();
        assert_eq!(
            transport.requested_headers.borrow()[0]
                .get("Authorization")
                .map(String::as_str),
            Some("Basic dXNlcjpwYXNz"),
            "native remote acquisition must keep sending the netrc credential"
        );
        assert!(
            transport.requested_secrets.borrow()[0].contains_text("pass"),
            "the netrc password must stay registered for redaction"
        );
    }

    /// The Hugging Face bearer is the higher-precedence channel: a netrc entry
    /// that would also match never replaces it.
    #[test]
    fn hugging_face_bearer_wins_over_netrc() {
        let _lock = env_lock();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("netrc");
        std::fs::write(&path, "default login user password pass\n").unwrap();
        let _netrc = EnvVarRestore::set("NETRC", &path);
        let _trust = EnvVarRestore::set("AIPERF_HTTP_TRUST_ENV", "true");
        let transport = scripted(ok_record(b"dataset"));
        run_fetch_with_token(
            &transport,
            "https://huggingface.co/x.jsonl",
            Some("hf-token"),
        )
        .unwrap();
        assert_eq!(
            transport.requested_headers.borrow()[0]
                .get("Authorization")
                .map(String::as_str),
            Some("Bearer hf-token")
        );
    }

    /// A URL carrying its own userinfo is its own credential source; the
    /// ambient netrc entry must not be added on top of it.
    #[test]
    fn a_url_with_its_own_userinfo_is_not_given_a_netrc_credential() {
        let _lock = env_lock();
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("netrc");
        std::fs::write(&path, "default login user password pass\n").unwrap();
        let _netrc = EnvVarRestore::set("NETRC", &path);
        let _trust = EnvVarRestore::set("AIPERF_HTTP_TRUST_ENV", "true");
        let transport = scripted(ok_record(b"dataset"));
        run_fetch(
            &transport,
            "https://url-user:url-pass@example.test/dataset.jsonl",
        )
        .unwrap();
        assert_eq!(
            transport.requested_headers.borrow()[0]
                .get("Authorization")
                .map(String::as_str),
            Some("Basic dXJsLXVzZXI6dXJsLXBhc3M="),
            "userinfo URLs use their own Basic credential, not the ambient netrc credential"
        );
    }

    /// The dataset deadline knobs' parse contract: seconds in 1.0..=100000.0,
    /// the oracle's 30/300 as defaults, and an explicit `off` to remove a bound.
    #[test]
    fn dataset_timeout_parsing_matches_the_documented_contract() {
        for (raw, expected) in [
            ("30", Some(DATASET_CONNECT_TIMEOUT_NS)),
            ("300", Some(DATASET_READ_TIMEOUT_NS)),
            ("1.0", Some(1_000_000_000)),
            ("2.5", Some(2_500_000_000)),
            ("100000", Some(100_000_000_000_000)),
            (" 60 ", Some(60_000_000_000)),
            ("off", None),
            ("OFF", None),
            ("none", None),
            ("Disabled", None),
        ] {
            assert_eq!(
                parse_dataset_timeout_ns(DATASET_CONNECT_TIMEOUT_ENV, raw).unwrap(),
                expected,
                "parsing {raw:?}"
            );
        }
        for bad in ["", "  ", "fast", "0", "0.5", "-1", "100000.1", "NaN", "inf"] {
            let message = parse_dataset_timeout_ns(DATASET_CONNECT_TIMEOUT_ENV, bad).unwrap_err();
            assert!(
                message.contains(DATASET_CONNECT_TIMEOUT_ENV),
                "rejection of {bad:?} must name the env variable: {message}"
            );
            assert!(
                message.contains("off"),
                "rejection of {bad:?} must name the disable spelling: {message}"
            );
        }
    }

    /// The defaults are the oracle's `sock_connect=30` / `sock_read=300`, and the
    /// six-hour total is the shared default rather than the oracle's `None`.
    #[test]
    fn dataset_client_config_defaults_to_the_oracle_session() {
        let _lock = aiperf_test_support::env_guard::env_lock();
        let _read = aiperf_test_support::env_guard::EnvVarRestore::unset(DATASET_READ_TIMEOUT_ENV);
        let _connect =
            aiperf_test_support::env_guard::EnvVarRestore::unset(DATASET_CONNECT_TIMEOUT_ENV);
        let config = dataset_client_config().expect("defaults parse");
        assert_eq!(config.connect_timeout_ns, Some(30_000_000_000));
        assert_eq!(config.response_head_timeout_ns, Some(300_000_000_000));
        assert_eq!(config.read_idle_timeout_ns, Some(300_000_000_000));
        assert_eq!(
            config.total_timeout_ns,
            Some(21_600_000_000_000),
            "the six-hour total is pre-existing behavior and is retained"
        );
    }

    #[test]
    fn dataset_client_config_applies_the_shared_http_environment() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::dataset_client_config_applies_the_shared_http_environment"
            ),
            &[
                ("AIPERF_HTTP_SO_RCVBUF", Some("2048")),
                ("AIPERF_HTTP_CONNECTION_LIMIT", Some("7")),
                ("AIPERF_HTTP_KEEPALIVE_TIMEOUT", Some("0")),
                ("AIPERF_HTTP_FORCE_CLOSE", Some("true")),
            ],
        ) {
            return;
        }
        let config = dataset_client_config().expect("HTTP environment parses");
        assert_eq!(
            config.socket.receive_buffer,
            aiperf_core::transport_sdk::socket::ReceiveBufferPolicy::Explicit(2048)
        );
        assert_eq!(config.max_connections_per_origin, 7);
        assert_eq!(config.keepalive_ns, None);
        assert!(config.force_close);
    }

    #[test]
    fn dataset_client_config_rejects_invalid_shared_http_environment() {
        if aiperf_test_support::isolation::ran_in_child(
            concat!(
                module_path!(),
                "::dataset_client_config_rejects_invalid_shared_http_environment"
            ),
            &[("AIPERF_HTTP_SO_SNDBUF", Some("bogus"))],
        ) {
            return;
        }
        let error = dataset_client_config().expect_err("invalid socket tuning must fail");
        assert!(error.contains("AIPERF_HTTP_SO_SNDBUF"), "{error}");
    }
}
