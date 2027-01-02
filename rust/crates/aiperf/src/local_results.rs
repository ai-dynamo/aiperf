// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Local run-artifact results service and native report conversion.
//!
//! This module owns the feature-independent results body, lifecycle, artifact
//! listing/download, compression, and native-v2 report conversion. Kubernetes
//! archive and role orchestration remains in `kube_roles`.

pub(crate) mod profile_results;

use std::{
    fs,
    io::Read,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock},
    time::Duration,
};

use aiperf_core::cpython_compat::repr::{value_is_truthy, value_str};
use aiperf_core::env::read_raw_os;
use aiperf_core::model::exchange::redact::hex_value;
#[cfg(feature = "kube")]
use aiperf_kube::operator::config::OperatorConfig;
use aiperf_results::results_layout::CHECKPOINTS_DIR_NAME;
use anyhow::Result;
use bytes::Bytes;
use http_body_util::{BodyExt, Full, StreamBody, combinators::UnsyncBoxBody};
use hyper::body::Frame;
use hyper::{Response, StatusCode};
use sha2::{Digest, Sha256};

pub(crate) type ResultsBody = UnsyncBoxBody<Bytes, Box<dyn std::error::Error + Send + Sync>>;

/// How long a role or controller HTTP connection may take to deliver one
/// complete request head, including the idle wait for the next head on a
/// keep-alive connection.
pub(crate) const HTTP_HEADER_READ_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(30);

/// The HTTP/1 server configuration shared by the Kubernetes roles and the
/// distributed controller API.
///
/// A partial request head or an idle keep-alive cannot retain a connection
/// forever: hyper closes it once [`HTTP_HEADER_READ_TIMEOUT`] passes without
/// a complete head. The deadline deliberately bounds only head reads, never a
/// response in flight, so a large artifact download to a backpressured client
/// or an upgraded WebSocket stream is not truncated.
pub(crate) fn header_bounded_http1_builder() -> hyper::server::conn::http1::Builder {
    let mut builder = hyper::server::conn::http1::Builder::new();
    builder
        .timer(hyper_util::rt::TokioTimer::new())
        .header_read_timeout(HTTP_HEADER_READ_TIMEOUT);
    builder
}

pub(crate) fn full_body(bytes: Bytes) -> ResultsBody {
    Full::new(bytes)
        .map_err(|never| match never {})
        .boxed_unsync()
}

/// Finish an `http::response::Builder` chain in a request handler.
///
/// The builder only fails on an invalid status, header name or header value.
/// The handlers' statuses and names are typed or literal and their values are
/// derived ASCII, so a failure is a programming error. It must still not take
/// down the role, controller or results server that is serving other clients:
/// the error is logged and the client gets an empty `500 Internal Server
/// Error` instead of the response it asked for.
pub(crate) trait BuiltResponse<B> {
    /// The built response, or a logged empty 500 naming `what` was built.
    fn or_internal_error(self, what: &str) -> Response<B>;
}

impl<B: Default> BuiltResponse<B> for hyper::http::Result<Response<B>> {
    fn or_internal_error(self, what: &str) -> Response<B> {
        self.unwrap_or_else(|error| {
            tracing::error!(%error, response = what, "invalid HTTP response; answering 500");
            let mut response = Response::new(B::default());
            *response.status_mut() = StatusCode::INTERNAL_SERVER_ERROR;
            response
        })
    }
}

pub(crate) fn stream_body<S>(stream: S) -> ResultsBody
where
    S: futures::Stream<Item = Result<Frame<Bytes>, Box<dyn std::error::Error + Send + Sync>>>
        + Send
        + 'static,
{
    StreamBody::new(stream).boxed_unsync()
}

/// Streaming quantum for artifact download bodies — the oracle's
/// `Environment.COMPRESSION.CHUNK_SIZE` default (64 KiB).
pub(crate) const DOWNLOAD_STREAM_CHUNK_BYTES: usize = 64 * 1024;

/// Stream a blocking artifact reader as a response body: every read runs on
/// the blocking pool so a slow results volume never occupies an async worker,
/// and the next read is issued only when hyper polls the body, so a stalled
/// client stops the read side (backpressure) and a dropped body stops it for
/// good. This is the offload the oracle gets from `aiofiles` /
/// `asyncio.to_thread` around its `CHUNK_SIZE` reads.
#[cfg(feature = "kube")]
pub(crate) fn reader_body<R>(reader: R) -> ResultsBody
where
    R: std::io::Read + Send + 'static,
{
    reader_body_with_chunk_size(reader, DOWNLOAD_STREAM_CHUNK_BYTES)
}

#[cfg(test)]
pub(crate) struct TestStall {
    pub started: std::sync::mpsc::SyncSender<()>,
    pub dropped: std::sync::mpsc::SyncSender<()>,
    release: (std::sync::Mutex<bool>, std::sync::Condvar),
}

#[cfg(test)]
impl TestStall {
    #[cfg(any(
        all(unix, feature = "distributed"),
        feature = "test-util",
        feature = "kube"
    ))]
    pub fn new() -> (
        Self,
        std::sync::mpsc::Receiver<()>,
        std::sync::mpsc::Receiver<()>,
    ) {
        let (started_tx, started_rx) = std::sync::mpsc::sync_channel(1);
        let (dropped_tx, dropped_rx) = std::sync::mpsc::sync_channel(1);
        (
            Self {
                started: started_tx,
                dropped: dropped_tx,
                release: (std::sync::Mutex::new(false), std::sync::Condvar::new()),
            },
            started_rx,
            dropped_rx,
        )
    }

    pub(crate) fn block(&self) {
        let _ = self.started.send(());
        let (lock, condition) = &self.release;
        let mut released = lock.lock().expect("stall release mutex");
        while !*released {
            released = condition.wait(released).expect("stall release wait");
        }
    }

    #[cfg(any(
        all(unix, feature = "distributed"),
        feature = "test-util",
        feature = "kube"
    ))]
    pub fn release(&self) {
        let (lock, condition) = &self.release;
        *lock.lock().expect("stall release mutex") = true;
        condition.notify_all();
    }
}

#[cfg(test)]
pub(crate) static TEST_OFFLOAD_STALL: OnceLock<Mutex<Option<Arc<TestStall>>>> = OnceLock::new();
#[cfg(test)]
pub(crate) static TEST_READER_STALL: OnceLock<Mutex<Option<Arc<TestStall>>>> = OnceLock::new();

#[cfg(all(test, any(all(unix, feature = "distributed"), feature = "test-util")))]
pub(crate) fn install_offload_stall(stall: Arc<TestStall>) {
    *TEST_OFFLOAD_STALL
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(stall);
}

#[cfg(all(test, any(all(unix, feature = "distributed"), feature = "test-util")))]
pub(crate) fn install_reader_stall(stall: Arc<TestStall>) {
    *TEST_READER_STALL
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner) = Some(stall);
}

#[cfg(test)]
pub(crate) struct TestStallGuard(Arc<TestStall>);

#[cfg(test)]
impl Drop for TestStallGuard {
    fn drop(&mut self) {
        let _ = self.0.dropped.send(());
    }
}

#[cfg(test)]
pub(crate) struct TestStalledReader {
    stall: Arc<TestStall>,
}

#[cfg(test)]
impl std::io::Read for TestStalledReader {
    fn read(&mut self, _buffer: &mut [u8]) -> std::io::Result<usize> {
        self.stall.block();
        Ok(0)
    }
}

#[cfg(test)]
impl Drop for TestStalledReader {
    fn drop(&mut self) {
        let _ = self.stall.dropped.send(());
    }
}

pub(crate) fn reader_body_with_chunk_size<R>(reader: R, chunk_size: usize) -> ResultsBody
where
    R: std::io::Read + Send + 'static,
{
    let stream = futures::stream::unfold(Some(reader), move |state: Option<R>| async move {
        let mut reader = state?;
        // One chunk per wakeup: `Read::read` may return short; the stream's
        // next poll continues the same reader.
        let outcome = tokio::task::spawn_blocking(move || {
            let mut buffer = vec![0_u8; chunk_size];
            match reader.read(&mut buffer) {
                Ok(0) => Ok(None),
                Ok(size) => {
                    buffer.truncate(size);
                    Ok(Some((buffer, reader)))
                }
                Err(error) => Err(error),
            }
        })
        .await;
        match outcome {
            Ok(Ok(Some((buffer, reader)))) => {
                Some((Ok(Frame::data(Bytes::from(buffer))), Some(reader)))
            }
            Ok(Ok(None)) => None,
            Ok(Err(error)) => Some((
                Err(Box::new(error) as Box<dyn std::error::Error + Send + Sync>),
                None,
            )),
            Err(joined) => Some((
                Err(Box::new(joined) as Box<dyn std::error::Error + Send + Sync>),
                None,
            )),
        }
    });
    stream_body(stream)
}

/// Fail-closed decoded-size bound for streamed downloads: the buffered reader
/// rejected an artifact whose decoded bytes exceed the download limit before
/// serving anything; a stream cannot know the decoded length up front, so the
/// same limit is enforced while streaming and the body aborts past it.
#[cfg(feature = "kube")]
pub(crate) struct BoundedRead<R> {
    inner: R,
    remaining: u64,
}

#[cfg(feature = "kube")]
impl<R: std::io::Read> std::io::Read for BoundedRead<R> {
    fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
        if self.remaining == 0 {
            // A payload of exactly the limit ends cleanly at EOF; one more
            // byte means the limit is exceeded.
            let mut probe = [0_u8; 1];
            if self.inner.read(&mut probe)? == 0 {
                return Ok(0);
            }
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "result file exceeds download limit",
            ));
        }
        let limit = self.remaining.min(buffer.len() as u64) as usize;
        let size = self.inner.read(&mut buffer[..limit])?;
        self.remaining -= size as u64;
        Ok(size)
    }
}

/// Run one synchronous archive handler off the async runtime's worker
/// threads: the results routes scan result directories, query the SQLite
/// runs index, and open artifact files, and the oracle performs the same work
/// through `asyncio.to_thread` / aiosqlite's worker thread. A panicking
/// handler is reported as an error instead of unwinding the connection task.
/// Each runtime-owning server uses a zero-duration shutdown after aborting
/// request tasks, so a stalled read is retained until its syscall returns but
/// cannot hold process retirement; its eventual result is discarded.
pub(crate) async fn offload_archive_work<T: Send + 'static>(
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T, ArchiveError> {
    #[cfg(test)]
    let stall = TEST_OFFLOAD_STALL
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    tokio::task::spawn_blocking(move || {
        #[cfg(test)]
        if let Some(stall) = stall {
            let _guard = TestStallGuard(stall.clone());
            stall.block();
        }
        work()
    })
    .await
    .map_err(|error| {
        if error.is_panic() {
            ArchiveError::ServerInvalid("results archive worker panicked".to_owned())
        } else {
            ArchiveError::ServerInvalid("results archive worker was cancelled".to_owned())
        }
    })
}

/// [`offload_archive_work`] for handlers that produce a response: a handler
/// that cannot run degrades to a 503 rather than taking the connection down.
pub(crate) async fn offload_archive_response(
    work: impl FnOnce() -> Response<ResultsBody> + Send + 'static,
) -> Response<ResultsBody> {
    offload_archive_work(work).await.unwrap_or_else(|_| {
        json_response(
            StatusCode::SERVICE_UNAVAILABLE,
            serde_json::json!({"detail": "results archive is unavailable"}),
        )
    })
}

/// Reads `AIPERF_RESULTS_DIR` through [`aiperf_core::env::read_raw_os`], falling
/// back to `default_dir` when unset.
#[cfg(feature = "kube")]
pub(crate) fn results_dir(default_dir: &str) -> PathBuf {
    read_raw_os(OperatorConfig::RESULTS_DIR_ENV)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(default_dir))
}

pub(crate) const READY_MARKER: &str = ".aiperf_results_ready.json";

pub(crate) fn result_setting_u64(
    name: &'static str,
    default: u64,
    minimum: u64,
    maximum: u64,
) -> Result<u64, ArchiveError> {
    let Some(raw) = read_raw_os(name) else {
        return Ok(default);
    };
    // The pydantic integer grammar, shared with the operator container
    // reading the same variables: a plain `parse::<u64>` refused spellings
    // the operator accepts (`"1_0"`, `"10.0"`, `" 10 "`), so one variable
    // read two ways inside a pod.
    let text = raw
        .to_str()
        .ok_or_else(|| ArchiveError::ServerInvalid(format!("{name} must be valid UTF-8")))?;
    let value = aiperf_core::env::parse_python_int(text)
        .ok_or_else(|| ArchiveError::ServerInvalid(format!("{name} must be an integer")))?;
    let value = u64::try_from(value).map_err(|_| {
        ArchiveError::ServerInvalid(format!("{name} must be between {minimum} and {maximum}"))
    })?;
    if !(minimum..=maximum).contains(&value) {
        return Err(ArchiveError::ServerInvalid(format!(
            "{name} must be between {minimum} and {maximum}"
        )));
    }
    Ok(value)
}

/// One run's oracle-compatible results API, backed by its artifact directory.
///
/// The listener owns lifecycle state; artifact reads always go through the
/// bounded, no-follow helpers below. Every run-scoped listing contains only
/// top-level exports and checkpoints; recursive traversal belongs exclusively
/// to the separate whole-volume sidecar.
pub(crate) struct ResultsService {
    root: PathBuf,
    report_name: String,
    kubernetes: bool,
    visibility: aiperf_core::model::report::export_config::MetricVisibility,
    compression: ResultFileCompression,
    canonical_root: OnceLock<PathBuf>,
    canonical_root_resolution: Mutex<()>,
    lifecycle: std::sync::Mutex<ResultsLifecycle>,
    clock: aiperf_core::clock::RealClockAnchor,
}

#[derive(Default)]
pub(crate) struct ResultsLifecycle {
    cancelled: bool,
    failed: bool,
    completed_at_ns: Option<i64>,
    run_origin_utc_ns: Option<i64>,
    incomplete_reason: Option<String>,
    no_profile_results: bool,
    processing_diagnostics: Vec<aiperf_core::protocol::runner_v2::DiagnosticV2>,
    fatal_errors: Vec<aiperf_core::protocol::runner_v2::DiagnosticV2>,
    runtime_submission_invalid_reasons: Vec<String>,
    processed_results: Option<serde_json::Value>,
}

impl ResultsService {
    pub(crate) fn local(root: PathBuf, report_name: String) -> Self {
        Self {
            root,
            report_name,
            kubernetes: false,
            visibility: aiperf_core::model::report::export_config::MetricVisibility::default(),
            compression: ResultFileCompression::default(),
            canonical_root: OnceLock::new(),
            canonical_root_resolution: Mutex::new(()),
            lifecycle: std::sync::Mutex::new(ResultsLifecycle::default()),
            clock: aiperf_core::clock::process_anchor(),
        }
    }

    pub(crate) fn kubernetes(root: PathBuf, report_name: String) -> Self {
        Self {
            root,
            report_name,
            kubernetes: true,
            visibility: aiperf_core::model::report::export_config::MetricVisibility::default(),
            compression: ResultFileCompression::default(),
            canonical_root: OnceLock::new(),
            canonical_root_resolution: Mutex::new(()),
            lifecycle: std::sync::Mutex::new(ResultsLifecycle::default()),
            clock: aiperf_core::clock::process_anchor(),
        }
    }

    /// Apply the run's resolved metric visibility to summary and timeslice
    /// projections. This is configuration, not a report-derived guess.
    pub(crate) fn with_visibility(
        mut self,
        visibility: aiperf_core::model::report::export_config::MetricVisibility,
    ) -> Self {
        self.visibility = visibility;
        self
    }

    /// Resolve visibility from an optional run export block using the native
    /// default when it is absent.
    pub(crate) fn with_export_visibility(
        self,
        export: Option<&aiperf_core::config::model::export::Export>,
    ) -> Self {
        self.with_visibility(export.map_or_else(Default::default, |export| export.visibility))
    }

    /// Resolve the authorized root lazily for status, listing, and downloads.
    /// The first successful canonical identity is retained for every launcher;
    /// a missing local root is returned without caching so later creation can
    /// recover, while Kubernetes keeps its ordinary missing-root error.
    fn result_root(&self) -> Result<PathBuf, ArchiveError> {
        self.result_root_with(|root| fs::canonicalize(root).map_err(ArchiveError::Io))
    }

    /// Resolve outside the lifecycle mutex. A successful canonicalization is
    /// committed once, so a later root-path substitution cannot redirect reads.
    /// Failed attempts remain uncached and the next request retries them.
    pub(crate) fn result_root_with(
        &self,
        resolve: impl FnOnce(&Path) -> Result<PathBuf, ArchiveError>,
    ) -> Result<PathBuf, ArchiveError> {
        if let Some(root) = self.canonical_root.get() {
            return Ok(root.clone());
        }
        let _resolution = self
            .canonical_root_resolution
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(root) = self.canonical_root.get() {
            return Ok(root.clone());
        }
        match resolve(&self.root) {
            Ok(root) => {
                // The resolution mutex makes this first successful commit win.
                Ok(self.canonical_root.get_or_init(|| root).clone())
            }
            Err(ArchiveError::Io(error))
                if !self.kubernetes && error.kind() == std::io::ErrorKind::NotFound =>
            {
                Ok(self.root.clone())
            }
            Err(error) => Err(error),
        }
    }

    /// Retain runtime-only summary facts that never reach the serialized report.
    pub(crate) fn note_runtime_metadata(
        &self,
        run_origin_utc_ns: Option<i64>,
        incomplete_reason: Option<String>,
        fatal_errors: Vec<aiperf_core::protocol::runner_v2::DiagnosticV2>,
        runtime_submission_invalid_reasons: Vec<String>,
    ) {
        let mut lifecycle = self
            .lifecycle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        lifecycle.run_origin_utc_ns = run_origin_utc_ns;
        lifecycle.incomplete_reason = incomplete_reason;
        lifecycle.fatal_errors = fatal_errors;
        lifecycle.runtime_submission_invalid_reasons = runtime_submission_invalid_reasons;
        lifecycle.processed_results = None;
    }

    /// Preserve the terminal's explicit no-profile-results disposition.
    pub(crate) fn note_no_profile_results(&self) {
        let mut lifecycle = self
            .lifecycle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        lifecycle.no_profile_results = true;
        lifecycle.processed_results = None;
    }

    /// Retain typed processing diagnostics for the results envelope.
    pub(crate) fn note_processing_diagnostics(
        &self,
        diagnostics: Vec<aiperf_core::protocol::runner_v2::DiagnosticV2>,
    ) {
        let mut lifecycle = self
            .lifecycle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        lifecycle.processing_diagnostics = diagnostics;
        lifecycle.processed_results = None;
    }

    /// Retain a graceful benchmark cancellation for the terminal status.
    pub(crate) fn note_cancelled(&self) {
        let mut lifecycle = self
            .lifecycle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        lifecycle.cancelled = true;
        lifecycle.failed = false;
        lifecycle.processed_results = None;
    }

    /// Honor a reconciled failed verdict without rewriting the committed report.
    pub(crate) fn note_failed(&self) {
        let mut lifecycle = self
            .lifecycle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        lifecycle.failed = true;
        lifecycle.cancelled = false;
        lifecycle.processed_results = None;
    }

    /// Mark the host-verified outcome. This is the publication fence for the
    /// results status and the beginning of the local post-complete hold.
    pub(crate) fn finalize(&self, _success: bool) {
        let mut lifecycle = self
            .lifecycle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if lifecycle.completed_at_ns.is_none() {
            lifecycle.completed_at_ns = Some(self.clock.now_ns());
        }
    }

    /// Nanoseconds for which the listener must continue accepting new
    /// requests, or `None` when no verified terminal was published.
    pub(crate) fn grace_remaining_ns(&self, now_ns: i64, grace: Duration) -> Option<i64> {
        let completed_at_ns = self
            .lifecycle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .completed_at_ns?;
        let grace_ns = i64::try_from(grace.as_nanos()).unwrap_or(i64::MAX);
        Some(
            grace_ns
                .saturating_sub(now_ns.saturating_sub(completed_at_ns))
                .max(0),
        )
    }

    pub(crate) fn status_at(&self, now_ns: i64) -> Result<serde_json::Value, ArchiveError> {
        let (
            completed_at_ns,
            cancelled,
            failed,
            run_origin_utc_ns,
            incomplete_reason,
            no_profile_results,
            processing_diagnostics,
            fatal_errors,
            runtime_submission_invalid_reasons,
            cached_results,
        ) = {
            let lifecycle = self
                .lifecycle
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            (
                lifecycle.completed_at_ns,
                lifecycle.cancelled,
                lifecycle.failed,
                lifecycle.run_origin_utc_ns,
                lifecycle.incomplete_reason.clone(),
                lifecycle.no_profile_results,
                lifecycle.processing_diagnostics.clone(),
                lifecycle.fatal_errors.clone(),
                lifecycle.runtime_submission_invalid_reasons.clone(),
                lifecycle.processed_results.clone(),
            )
        };
        if let Some(status) = cached_results {
            return Ok(status);
        }
        let Some(completed_at_ns) = completed_at_ns else {
            return Ok(serde_json::json!({"status":"running", "results":null}));
        };
        if !no_profile_results {
            let status_root = self.result_root()?;
            // Result status is independent of artifact-download readiness. A
            // committed failed or partial report remains authoritative even
            // when no ready marker was published; only a genuinely missing
            // report follows the no-results path below.
            match read_direct_result_file_bounded(
                &status_root,
                &self.report_name,
                crate::MAX_SUMMARY_EXPORT_BYTES,
            ) {
                Ok(bytes) => {
                    let report: serde_json::Value =
                        serde_json::from_slice(&bytes).map_err(|error| {
                            ArchiveError::ServerInvalid(format!(
                                "result report is invalid JSON: {error}"
                            ))
                        })?;
                    let cancelled = !failed
                        && (cancelled
                            || report["summary"]["was_cancelled"]
                                .as_bool()
                                .unwrap_or(false));
                    let results = profile_results::process_records_result(
                        &report,
                        profile_results::RuntimeResultsMetadata {
                            run_origin_utc_ns,
                            incomplete_reason: incomplete_reason.as_deref(),
                            cancelled,
                            processing_diagnostics: &processing_diagnostics,
                            visibility: self.visibility,
                            artifact_root: Some(status_root.as_path()),
                            fatal_errors: &fatal_errors,
                            runtime_submission_invalid_reasons: &runtime_submission_invalid_reasons,
                        },
                    )
                    .map_err(ArchiveError::ServerInvalid)?;
                    let status = serde_json::json!({
                        "status": if cancelled { "cancelled" } else { "complete" },
                        "results": results,
                    });
                    self.lifecycle
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner)
                        .processed_results = Some(status.clone());
                    return Ok(status);
                }
                Err(ArchiveError::Missing(_)) => {}
                Err(error) => return Err(error),
            }
        }
        const LATE_RESULTS_GRACE_NS: i64 = 10_000_000_000;
        if !self.kubernetes || now_ns.saturating_sub(completed_at_ns) >= LATE_RESULTS_GRACE_NS {
            return Ok(serde_json::json!({
                "status": if cancelled && !failed { "cancelled" } else { "incomplete" },
                "results": null,
            }));
        }
        Ok(serde_json::json!({"status":"running", "results":null}))
    }

    /// Resolve the caller-authorized artifact root once. The root itself may
    /// be a supported alias; every component below it still uses the no-follow
    /// opener, so this does not admit nested symlinks or junctions.
    pub(crate) fn with_canonical_root(mut self) -> Result<Self> {
        self.root = fs::canonicalize(&self.root)
            .map_err(|error| anyhow::anyhow!("resolve authorized results root: {error}"))?;
        Ok(self)
    }

    /// Set the exact terminal timestamp used by simulated grace tests.
    #[cfg(test)]
    pub(crate) fn set_completed_at_ns_for_test(&self, completed_at_ns: i64) {
        self.lifecycle
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .completed_at_ns = Some(completed_at_ns);
    }

    /// Apply the oracle's eagerly validated download compression settings.
    pub(crate) fn with_environment_compression(mut self) -> Result<Self> {
        compression_gzip_level()?;
        self.compression = ResultFileCompression {
            zstd_level: aiperf_core::env::compression_zstd_level()
                .map_err(|error| anyhow::anyhow!(error.to_string()))?,
            chunk_size: usize::try_from(
                aiperf_core::env::compression_chunk_size()
                    .map_err(|error| anyhow::anyhow!(error.to_string()))?,
            )?,
        };
        Ok(self)
    }

    /// Serve `/api/results`, `/api/results/list`, or an artifact download.
    /// Other paths are unhandled.
    pub(crate) async fn respond(
        self: &Arc<Self>,
        method: &hyper::Method,
        path: &str,
        headers: &hyper::HeaderMap,
    ) -> Option<Response<ResultsBody>> {
        if !matches!(*method, hyper::Method::GET | hyper::Method::HEAD) {
            let recognized = path == "/api/results"
                || path == "/api/results/list"
                || path.starts_with("/api/results/files/");
            if !recognized {
                return None;
            }
            let mut response = results_json_response(
                false,
                StatusCode::METHOD_NOT_ALLOWED,
                serde_json::json!({"detail":"method not allowed"}),
            );
            response.headers_mut().insert(
                hyper::header::ALLOW,
                hyper::header::HeaderValue::from_static("GET, HEAD"),
            );
            return Some(response);
        }
        let is_head = *method == hyper::Method::HEAD;
        if path == "/api/results" {
            let service = Arc::clone(self);
            return Some(
                offload_archive_response(move || {
                    let now_ns = service.clock.now_ns();
                    match service.status_at(now_ns) {
                        Ok(status) => results_json_response(is_head, StatusCode::OK, status),
                        Err(error) => {
                            tracing::debug!(%error, "results API status failed");
                            results_json_response(
                                is_head,
                                StatusCode::SERVICE_UNAVAILABLE,
                                serde_json::json!({"detail":"final results are unavailable"}),
                            )
                        }
                    }
                })
                .await,
            );
        }
        if path == "/api/results/list" {
            let service = Arc::clone(self);
            return Some(
                offload_archive_response(move || match service.listing() {
                    Ok(listing) => results_json_response(is_head, StatusCode::OK, listing),
                    Err(error) => {
                        tracing::warn!(%error, "results API listing failed");
                        results_json_response(
                            is_head,
                            StatusCode::SERVICE_UNAVAILABLE,
                            serde_json::json!({"detail": "results listing is unavailable"}),
                        )
                    }
                })
                .await,
            );
        }
        let encoded = path.strip_prefix("/api/results/files/")?;
        let service = Arc::clone(self);
        let encoded = encoded.to_owned();
        let headers = headers.clone();
        let mut response = offload_archive_response(move || {
            let root = match service.result_root() {
                Ok(root) => root,
                Err(error) => return archive_error_response(error),
            };
            sidecar_result_download_response(&root, &encoded, &headers, service.compression)
        })
        .await;
        if is_head {
            *response.body_mut() = full_body(Bytes::new());
        }
        Some(response)
    }

    pub(crate) fn listing(&self) -> Result<serde_json::Value, ArchiveError> {
        let root = self.result_root()?;
        run_scoped_result_listing(&root)
    }
}

pub(crate) fn results_json_response(
    is_head: bool,
    status: StatusCode,
    value: serde_json::Value,
) -> Response<ResultsBody> {
    let body = Bytes::from(value.to_string());
    let length = body.len();
    Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .header("content-length", length)
        .body(full_body(if is_head { Bytes::new() } else { body }))
        .or_internal_error("results JSON response")
}

/// Direct-mode controller sidecars serve the shared `/results` volume using
/// the direct controller API.  The archive API above deliberately has a
/// different namespace/job/epoch layout, so never route these requests through
/// it or relax its path checks.
#[cfg(feature = "kube")]
pub(crate) fn direct_result_list_response() -> Response<ResultsBody> {
    let root = results_dir("/results");
    match direct_result_listing(&root) {
        Ok(listing) => json_response(StatusCode::OK, listing),
        // A listing that could not be established must not read as a clean,
        // empty, ready volume: the operator's harvest treats an empty `files`
        // array as "nothing to download" and would discard the run's results.
        // Refuse instead, exactly as the native results-sidecar role does.
        Err(error) => {
            tracing::warn!(%error, "direct results listing failed");
            json_response(
                StatusCode::SERVICE_UNAVAILABLE,
                serde_json::json!({"detail": "results listing is unavailable"}),
            )
        }
    }
}

/// Build the direct sidecar listing: the controller-sidecar contract plus the
/// additive summary/console filename hints.
#[cfg(feature = "kube")]
pub(crate) fn direct_result_listing(root: &Path) -> Result<serde_json::Value, ArchiveError> {
    // Direct mode is harvesting an established results volume. Unlike the
    // standalone sidecar's pre-mount state, a missing volume is not an empty
    // run. Keep the existing no-follow directory admission at this boundary.
    direct_result_listing_from_directory(root, open_result_directory(root)?)
}

#[cfg(feature = "kube")]
fn direct_result_listing_from_directory(
    root: &Path,
    directory: fs::File,
) -> Result<serde_json::Value, ArchiveError> {
    // Enumerate the admitted directory itself, with root-read errors fatal.
    // Only nested entries retain best-effort disappearance tolerance.
    let mut listing = result_listing(root, true, Some(&directory))?;
    // The direct sidecar's root is the run's own artifact directory, so the
    // same prefix-aware resolution the archive listing uses applies here: a
    // `--summary-only` client must ask for `<prefix>.json` /
    // `<prefix>_console.txt`, not the default names.
    let names = key_export_names_from_run(root);
    let file_names = listing["files"]
        .as_array()
        .map(|files| {
            files
                .iter()
                .filter_map(|entry| entry["name"].as_str())
                .map(str::to_owned)
                .collect::<std::collections::BTreeSet<_>>()
        })
        .unwrap_or_default();
    let summary_filename = [names.summary_json.as_str(), "profile_export_aiperf.json"]
        .into_iter()
        .find(|name| file_names.contains(*name));
    let console_filename = [names.console_txt.as_str(), "profile_export_console.txt"]
        .into_iter()
        .find(|name| file_names.contains(*name));
    if let Some(object) = listing.as_object_mut() {
        object.insert("summaryFilename".to_owned(), summary_filename.into());
        object.insert("consoleFilename".to_owned(), console_filename.into());
    }
    // A descriptor can still enumerate an unlinked directory. Before claiming
    // a mounted volume, revalidate that the configured path names this one.
    let current = open_result_directory(root)?;
    #[cfg(unix)]
    let same_directory = {
        use std::os::unix::fs::MetadataExt;
        let held = directory.metadata()?;
        let current = current.metadata()?;
        held.dev() == current.dev() && held.ino() == current.ino()
    };
    #[cfg(windows)]
    let same_directory = {
        use aiperf_core::fsio::windows_nt::file_identity;
        file_identity(&directory)? == file_identity(&current)?
    };
    if !same_directory {
        return Err(ArchiveError::ServerInvalid(
            "results directory changed during listing".to_owned(),
        ));
    }
    Ok(listing)
}

/// Build the five-field controller-sidecar listing (`files`, `ready`,
/// `processing`, `partial`, `failed_exporters`) without exposing unpublished
/// final artifacts. Checkpoints are deliberately visible while the controller
/// is still processing; every other file becomes visible only after the
/// durable ready marker has been committed. The native results-sidecar role
/// serves this shape unchanged; the direct role adds filename hints on top.
#[cfg(feature = "kube")]
pub(crate) fn sidecar_result_listing(root: &Path) -> Result<serde_json::Value, ArchiveError> {
    result_listing(root, true, None)
}

/// Enumerate one run's public results without descending into upload staging,
/// raw-record, telemetry, phase, or other internal directories. Checkpoints are
/// the sole recursive subtree and remain visible before readiness.
pub(crate) fn run_scoped_result_listing(root: &Path) -> Result<serde_json::Value, ArchiveError> {
    result_listing(root, false, None)
}

fn result_listing(
    root: &Path,
    recursive: bool,
    required_directory: Option<&fs::File>,
) -> Result<serde_json::Value, ArchiveError> {
    let ready = if required_directory.is_some() {
        // DIRECT admission must distinguish absence from a malformed marker
        // here, not in an earlier check that can become stale before listing.
        match fs::symlink_metadata(root.join(READY_MARKER)) {
            Ok(metadata) if metadata.file_type().is_file() => true,
            Ok(_) => {
                return Err(ArchiveError::ServerInvalid(
                    "results-ready marker is not a regular file".to_owned(),
                ));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => false,
            Err(error) => return Err(error.into()),
        }
    } else {
        regular_file(&root.join(READY_MARKER))
    };
    let mut files = if let Some(directory) = required_directory {
        direct_result_entries_at(Path::new(""), directory.try_clone()?, recursive, true)?
    } else if recursive {
        direct_result_entries(root, root, true)?
    } else {
        let mut files = if ready {
            direct_result_entries(root, root, false)?
        } else {
            Vec::new()
        };
        let checkpoints = root.join(CHECKPOINTS_DIR_NAME);
        // `Path::is_dir` follows symlinks. Only a real checkpoint directory
        // may be traversed; an alias to an external tree is not public data.
        if result_entry_metadata(&checkpoints)?
            .is_some_and(|metadata| metadata.file_type().is_dir())
        {
            files.extend(direct_result_entries(root, &checkpoints, true)?);
        }
        files.sort_by(|left, right| left["name"].as_str().cmp(&right["name"].as_str()));
        files
    };
    if !ready && recursive {
        files.retain(|entry| {
            entry
                .get("name")
                .and_then(serde_json::Value::as_str)
                .is_some_and(|name| name.starts_with("checkpoints/"))
        });
    }
    // The reader bound is the writer's own: `write_ready_marker` accepts a
    // marker up to `MAX_READY_MARKER_BYTES`, so a smaller reader bound would
    // silently discard a legal marker and report `partial: false` /
    // `failed_exporters: []` for a run that is in fact partial — overstating
    // success.
    //
    // A marker that exists but cannot be read or decoded is not evidence of a
    // clean run either: the writer only ever commits a JSON object, so an
    // oversized (beyond the writer's own bound), unreadable, or malformed
    // marker means this listing cannot attest completeness. Refusing the whole
    // listing keeps the caller from answering with a clean `ready: true` /
    // `partial: false` for a marker that was never inspected; both serving
    // paths turn the error into an explicit `503`.
    let marker = if ready {
        let bytes = read_direct_result_file_bounded(
            root,
            READY_MARKER,
            aiperf_results::results_layout::MAX_READY_MARKER_BYTES as u64,
        )?;
        let value: serde_json::Value = serde_json::from_slice(&bytes).map_err(|error| {
            ArchiveError::ServerInvalid(format!("results-ready marker is not valid JSON: {error}"))
        })?;
        if !value.is_object() {
            return Err(ArchiveError::ServerInvalid(
                "results-ready marker is not a JSON object".to_owned(),
            ));
        }
        Some(value)
    } else {
        None
    };
    let partial = marker
        .as_ref()
        .and_then(|marker| marker.get("partial"))
        .is_some_and(value_is_truthy);
    let failed = marker
        .as_ref()
        .and_then(|marker| marker.get("failed_exporters"))
        .and_then(serde_json::Value::as_array)
        .map(|items| items.iter().map(value_str).collect::<Vec<_>>())
        .unwrap_or_default();
    Ok(
        serde_json::json!({"files": files, "ready": ready, "processing": regular_file(&root.join(".aiperf_results_processing.json")), "partial":partial, "failed_exporters":failed}),
    )
}

pub(crate) fn is_unavailable_result_entry(error: &std::io::Error) -> bool {
    let missing = matches!(
        error.kind(),
        std::io::ErrorKind::NotFound | std::io::ErrorKind::PermissionDenied
    );
    #[cfg(unix)]
    let special = matches!(error.raw_os_error(), Some(libc::ELOOP) | Some(libc::ENXIO));
    #[cfg(not(unix))]
    let special = false;
    missing || special
}

pub(crate) fn is_unavailable_archive_error(error: &ArchiveError) -> bool {
    match error {
        ArchiveError::Io(error) => is_unavailable_result_entry(error),
        ArchiveError::Missing(_) => true,
        ArchiveError::Invalid(_) | ArchiveError::ServerInvalid(_) => false,
    }
}

pub(crate) fn result_entry_metadata(
    path: &Path,
) -> Result<Option<std::fs::Metadata>, ArchiveError> {
    match fs::symlink_metadata(path) {
        Ok(metadata) => Ok(Some(metadata)),
        Err(error) if is_unavailable_result_entry(&error) => {
            tracing::debug!(kind = ?error.kind(), "result listing skipped an unavailable entry");
            Ok(None)
        }
        Err(error) => Err(error.into()),
    }
}

#[cfg(unix)]
pub(crate) fn open_result_directory(path: &Path) -> Result<fs::File, ArchiveError> {
    use std::os::unix::fs::OpenOptionsExt;
    fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(path)
        .map_err(ArchiveError::Io)
}

#[cfg(windows)]
pub(crate) fn open_result_directory(path: &Path) -> Result<fs::File, ArchiveError> {
    aiperf_core::fsio::windows_nt::open_directory_path_read(path).map_err(ArchiveError::Io)
}

#[cfg(unix)]
pub(crate) fn open_result_directory_at(
    directory: &fs::File,
    name: &std::ffi::OsStr,
) -> Result<fs::File, ArchiveError> {
    use std::ffi::CString;
    use std::os::fd::AsRawFd;
    use std::os::unix::ffi::OsStrExt;
    let name = CString::new(name.as_bytes())
        .map_err(|_| ArchiveError::Invalid("invalid result directory name".to_owned()))?;
    // SAFETY: the parent remains a live directory descriptor and name is a
    // NUL-terminated single component from read_dir, never caller path text.
    let descriptor = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_DIRECTORY | libc::O_CLOEXEC | libc::O_NOFOLLOW,
        )
    };
    if descriptor < 0 {
        return Err(ArchiveError::Io(std::io::Error::last_os_error()));
    }
    // SAFETY: a nonnegative openat return is a newly-owned descriptor.
    use std::os::fd::FromRawFd;
    Ok(unsafe { fs::File::from_raw_fd(descriptor) })
}

#[cfg(windows)]
pub(crate) fn open_result_directory_at(
    directory: &fs::File,
    name: &std::ffi::OsStr,
) -> Result<fs::File, ArchiveError> {
    use aiperf_core::fsio::windows_nt as nt;
    let (opened, _) = nt::open_relative(
        directory,
        name,
        nt::readable_directory_access(),
        nt::FILE_OPEN,
        nt::FILE_DIRECTORY_FILE,
        nt::FILE_ATTRIBUTE_DIRECTORY,
    )
    .map_err(ArchiveError::Io)?;
    nt::ensure_kind(&opened, true)
        .map_err(|_| ArchiveError::Invalid("result path contains a reparse point".to_owned()))?;
    Ok(opened)
}

#[cfg(unix)]
pub(crate) fn open_result_entry_at(
    directory: &fs::File,
    name: &std::ffi::OsStr,
) -> Result<fs::File, ArchiveError> {
    use std::ffi::CString;
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::ffi::OsStrExt;
    let name = CString::new(name.as_bytes())
        .map_err(|_| ArchiveError::Invalid("invalid result entry name".to_owned()))?;
    // SAFETY: the parent remains a live directory descriptor and name is one
    // NUL-terminated component returned by the held-directory enumeration.
    let descriptor = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            name.as_ptr(),
            libc::O_RDONLY | libc::O_NONBLOCK | libc::O_CLOEXEC | libc::O_NOFOLLOW,
        )
    };
    if descriptor < 0 {
        return Err(ArchiveError::Io(std::io::Error::last_os_error()));
    }
    // SAFETY: a nonnegative openat return is a newly-owned descriptor.
    Ok(unsafe { fs::File::from_raw_fd(descriptor) })
}

#[cfg(windows)]
pub(crate) fn open_result_entry_at(
    directory: &fs::File,
    name: &std::ffi::OsStr,
) -> Result<fs::File, ArchiveError> {
    use aiperf_core::fsio::windows_nt as nt;
    let (opened, _) = nt::open_relative(
        directory,
        name,
        nt::readable_directory_access(),
        nt::FILE_OPEN,
        0,
        nt::FILE_ATTRIBUTE_NORMAL,
    )
    .map_err(ArchiveError::Io)?;
    Ok(opened)
}

pub(crate) fn direct_result_entries(
    root: &Path,
    directory: &Path,
    recursive: bool,
) -> Result<Vec<serde_json::Value>, ArchiveError> {
    let relative = directory.strip_prefix(root).unwrap_or(Path::new(""));
    let directory = match open_result_directory(directory) {
        Ok(directory) => directory,
        Err(error) if is_unavailable_archive_error(&error) => {
            tracing::debug!(%error, "result listing skipped an unavailable directory");
            return Ok(Vec::new());
        }
        Err(error) => return Err(error),
    };
    direct_result_entries_at(relative, directory, recursive, false)
}

#[cfg(unix)]
pub(crate) fn result_directory_names(
    directory: &fs::File,
) -> std::io::Result<Vec<std::ffi::OsString>> {
    aiperf_core::fsio::artifact_file::directory::names(directory)
}

#[cfg(windows)]
pub(crate) fn result_directory_names(
    directory: &fs::File,
) -> std::io::Result<Vec<std::ffi::OsString>> {
    aiperf_core::fsio::windows_nt::directory_names(directory)
}

fn direct_result_entries_at(
    relative: &Path,
    directory: fs::File,
    recursive: bool,
    is_required: bool,
) -> Result<Vec<serde_json::Value>, ArchiveError> {
    const MAX_ARTIFACT_PATH_DEPTH: usize = 16;
    let mut entries = Vec::new();
    let children = match result_directory_names(&directory) {
        Ok(children) => children,
        Err(error) if !is_required && is_unavailable_result_entry(&error) => {
            tracing::debug!(kind = ?error.kind(), "result listing skipped an unavailable directory");
            return Ok(entries);
        }
        Err(error) => return Err(error.into()),
    };
    for name in children {
        let display_name = name.to_string_lossy();
        if matches!(
            display_name.as_ref(),
            READY_MARKER | ".aiperf_results_processing.json"
        ) {
            continue;
        }
        let relative = relative.join(&name);
        if relative.components().count() > MAX_ARTIFACT_PATH_DEPTH {
            continue;
        }
        let opened = match open_result_entry_at(&directory, &name) {
            Ok(opened) => opened,
            Err(error) if is_unavailable_archive_error(&error) => continue,
            Err(error) => return Err(error),
        };
        let metadata = match opened.metadata() {
            Ok(metadata) => metadata,
            Err(error) if is_unavailable_result_entry(&error) => continue,
            Err(error) => return Err(error.into()),
        };
        if metadata.file_type().is_dir() && display_name.starts_with(".aiperf-server-metrics-") {
            continue;
        }
        if metadata.file_type().is_dir() {
            if recursive {
                match open_result_directory_at(&directory, &name) {
                    Ok(child) => {
                        entries.extend(direct_result_entries_at(&relative, child, true, false)?)
                    }
                    Err(error) if is_unavailable_archive_error(&error) => continue,
                    Err(error) => return Err(error),
                }
            }
        } else if metadata.file_type().is_file() {
            #[cfg(windows)]
            aiperf_core::fsio::windows_nt::ensure_kind(&opened, false).map_err(|_| {
                ArchiveError::Invalid("result target is a reparse point".to_owned())
            })?;
            let name = relative
                .components()
                .map(|part| part.as_os_str().to_string_lossy())
                .collect::<Vec<_>>()
                .join("/");
            if valid_direct_filename(&name) {
                entries.push(serde_json::json!({"name": name, "size": metadata.len()}));
            }
        }
    }
    entries.sort_by(|left, right| left["name"].as_str().cmp(&right["name"].as_str()));
    Ok(entries)
}

#[cfg(feature = "kube")]
pub(crate) fn direct_result_download_response(
    encoded_filename: &str,
    headers: &hyper::HeaderMap,
) -> Response<ResultsBody> {
    sidecar_result_download_response(
        &results_dir("/results"),
        encoded_filename,
        headers,
        ResultFileCompression::default(),
    )
}

/// Validated compression settings for one result-serving process.
#[derive(Clone, Copy)]
pub(crate) struct ResultFileCompression {
    pub(crate) zstd_level: i32,
    pub(crate) chunk_size: usize,
}

impl Default for ResultFileCompression {
    fn default() -> Self {
        Self {
            zstd_level: 3,
            chunk_size: DOWNLOAD_STREAM_CHUNK_BYTES,
        }
    }
}

/// Stream one published artifact below `root`: the download contract shared by
/// the direct role and the native controller-pod results sidecar.
pub(crate) fn sidecar_result_download_response(
    root: &Path,
    encoded_filename: &str,
    headers: &hyper::HeaderMap,
    compression: ResultFileCompression,
) -> Response<ResultsBody> {
    sidecar_result_download_response_with_final_cap(
        root,
        encoded_filename,
        headers,
        compression,
        u64::MAX,
    )
}

pub(crate) fn sidecar_result_download_response_with_final_cap(
    root: &Path,
    encoded_filename: &str,
    headers: &hyper::HeaderMap,
    compression: ResultFileCompression,
    final_artifact_cap: u64,
) -> Response<ResultsBody> {
    let filename = match percent_decode_path(encoded_filename) {
        Some(filename) if valid_direct_filename(&filename) => filename,
        _ => {
            return json_response(
                StatusCode::BAD_REQUEST,
                serde_json::json!({"detail":format!("Invalid filename {encoded_filename:?}: path traversal or reserved marker name")}),
            );
        }
    };
    let ready = regular_file(&root.join(READY_MARKER));
    if !direct_result_file_is_available(ready, &filename) {
        return archive_error_response(ArchiveError::Missing("results are not ready".to_owned()));
    }
    // Open before negotiating so a missing or oversized artifact keeps its
    // 404/422 precedence over a refused encoding (406), exactly as the
    // buffered read did. Ordinary artifacts stream from here on; only the
    // bounded job_spec redaction path materializes a display copy. The
    // no-follow component walk is unchanged.
    let (file, length) = match open_direct_result_file_bounded(
        root,
        &filename,
        result_file_byte_limit_with_cap(&filename, final_artifact_cap),
    ) {
        Ok(opened) => opened,
        Err(error) => return archive_error_response(error),
    };
    #[cfg(not(test))]
    let file: Box<dyn std::io::Read + Send> = Box::new(file);
    #[cfg(test)]
    let file: Box<dyn std::io::Read + Send> = match TEST_READER_STALL
        .get_or_init(|| Mutex::new(None))
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone()
    {
        Some(stall) => Box::new(TestStalledReader { stall }),
        None => Box::new(file),
    };
    let Some(encoding) = select_result_encoding(headers, true) else {
        return json_response(
            StatusCode::NOT_ACCEPTABLE,
            serde_json::json!({"detail":"No acceptable content encoding"}),
        );
    };
    let (reader, content_length): (Box<dyn std::io::Read + Send>, Option<u64>) =
        if is_job_spec_filename(&filename) {
            let display_name = strip_zstd_suffix(&filename);
            let stored = match read_result_display_file_bounded(root, display_name, 4 * 1024 * 1024)
            {
                Ok(bytes) => bytes,
                Err(error) => return archive_error_response(error),
            };
            let identity = redact_download_bytes(display_name, stored);
            // The requested artifact's stored representation is independent
            // of HTTP Content-Encoding: a listed `.zst` artifact remains zstd
            // after redaction, then any negotiated transport coding wraps it.
            let representation = if has_zstd_suffix(&filename) {
                match zstd::stream::encode_all(identity.as_slice(), compression.zstd_level) {
                    Ok(bytes) => bytes,
                    Err(error) => return archive_error_response(ArchiveError::Io(error)),
                }
            } else {
                identity
            };
            match encoding {
                ResultEncoding::Identity => {
                    let length = representation.len() as u64;
                    (Box::new(std::io::Cursor::new(representation)), Some(length))
                }
                ResultEncoding::Zstd => (
                    match zstd::stream::read::Encoder::new(
                        std::io::Cursor::new(representation),
                        compression.zstd_level,
                    ) {
                        Ok(encoder) => Box::new(encoder),
                        Err(error) => return archive_error_response(ArchiveError::Io(error)),
                    },
                    None,
                ),
                ResultEncoding::Gzip => (
                    Box::new(flate2::read::GzEncoder::new(
                        std::io::Cursor::new(representation),
                        flate2::Compression::new(served_gzip_level()),
                    )),
                    None,
                ),
            }
        } else {
            match encoding {
                ResultEncoding::Identity => (
                    Box::new(file),
                    // Checkpoints may still grow or rotate while a download is open.
                    // An open-time length would truncate growth or abort a short read.
                    (!filename.starts_with("checkpoints/")).then_some(length),
                ),
                ResultEncoding::Zstd => (
                    match zstd::stream::read::Encoder::new(file, compression.zstd_level) {
                        Ok(encoder) => Box::new(encoder),
                        Err(error) => return archive_error_response(ArchiveError::Io(error)),
                    },
                    None,
                ),
                ResultEncoding::Gzip => (
                    Box::new(flate2::read::GzEncoder::new(
                        file,
                        flate2::Compression::new(served_gzip_level()),
                    )),
                    None,
                ),
            }
        };
    let (disposition, x_filename, filename_encoding) =
        download_header_values(filename.rsplit('/').next().unwrap_or_default());
    let mut response = Response::builder()
        .status(StatusCode::OK)
        .header("vary", "Accept-Encoding")
        .header("content-type", {
            let media = result_content_type(&filename);
            if media.starts_with("text/") {
                format!("{media}; charset=utf-8")
            } else {
                media.to_owned()
            }
        })
        .header("x-filename", x_filename)
        .header("content-disposition", disposition);
    if let Some(filename_encoding) = filename_encoding {
        response = response.header("x-filename-encoding", filename_encoding);
    }
    if let Some(length) = content_length {
        response = response.header("content-length", length);
    }
    if encoding != ResultEncoding::Identity {
        response = response.header(
            "content-encoding",
            if encoding == ResultEncoding::Zstd {
                "zstd"
            } else {
                "gzip"
            },
        );
    }
    // A request must never be able to panic the server: if a header fails
    // validation, answer with an error instead.
    response
        .body(reader_body_with_chunk_size(reader, compression.chunk_size))
        .unwrap_or_else(|_| {
            json_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                serde_json::json!({"detail": "result download response is invalid"}),
            )
        })
}

/// Checkpoints are the sole direct artifacts available before the controller
/// commits its durable ready marker. They support interrupted-run observation
/// without publishing a partially-written final report.
pub(crate) fn direct_result_file_is_available(ready: bool, filename: &str) -> bool {
    ready || filename.starts_with("checkpoints/")
}

/// JSON documents that must be materialized stay memory-bounded; binary
/// artifacts and decompressed streams have no arbitrary healthy-file ceiling.
#[cfg(feature = "kube")]
pub(crate) const MAX_RESULT_JSON_BYTES: u64 = 16 * 1024 * 1024;

/// Streamed artifacts have no whole-file ceiling. The no-follow component walk
/// still validates the complete path and the response body reads bounded chunks;
/// only explicitly materialized display/redaction copies retain a byte cap.
#[cfg(feature = "kube")]
pub(crate) fn result_file_byte_limit(filename: &str) -> u64 {
    result_file_byte_limit_with_cap(filename, u64::MAX)
}

pub(crate) fn result_file_byte_limit_with_cap(filename: &str, final_artifact_cap: u64) -> u64 {
    if filename.starts_with("checkpoints/") {
        u64::MAX
    } else {
        final_artifact_cap
    }
}

pub(crate) fn read_result_display_file_bounded(
    root: &Path,
    filename: &str,
    maximum_bytes: u64,
) -> Result<Vec<u8>, ArchiveError> {
    let compressed_name = format!("{filename}.zst");
    match read_direct_result_file_bounded(root, &compressed_name, maximum_bytes) {
        Ok(compressed) => {
            let decoder = zstd::stream::read::Decoder::new(compressed.as_slice())
                .map_err(ArchiveError::Io)?;
            let mut bytes = Vec::new();
            decoder
                .take(maximum_bytes + 1)
                .read_to_end(&mut bytes)
                .map_err(ArchiveError::Io)?;
            if bytes.len() as u64 > maximum_bytes {
                return Err(ArchiveError::Invalid(
                    "decompressed result file exceeds download limit".to_owned(),
                ));
            }
            Ok(bytes)
        }
        Err(ArchiveError::Missing(_)) => {
            read_direct_result_file_bounded(root, filename, maximum_bytes)
        }
        Err(error) => Err(error),
    }
}

/// Classify an artifact-open failure without conflating infrastructure errors
/// with genuine absence. Unix no-follow violations remain ordinary 404s;
/// permission, descriptor-exhaustion, and I/O failures stay operational 500s.
pub(crate) fn result_open_error(filename: &str, error: std::io::Error) -> ArchiveError {
    #[cfg(unix)]
    let is_missing = error.kind() == std::io::ErrorKind::NotFound
        || matches!(
            error.raw_os_error(),
            Some(libc::ELOOP) | Some(libc::ENOTDIR)
        );
    #[cfg(windows)]
    let is_missing = error.kind() == std::io::ErrorKind::NotFound;
    if is_missing {
        ArchiveError::Missing(format!("result file {filename} not found"))
    } else {
        ArchiveError::Io(error)
    }
}

/// Open `filename` below `root` through the no-follow component walk,
/// returning the owned handle and its length once the target is known to be a
/// regular file within `maximum_bytes`. Streaming downloads read from this
/// handle in chunks; the security boundary is the walk itself, decided at
/// open time.
#[cfg(unix)]
pub(crate) fn open_direct_result_file_bounded(
    root: &Path,
    filename: &str,
    maximum_bytes: u64,
) -> Result<(fs::File, u64), ArchiveError> {
    use std::ffi::CString;
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::os::unix::fs::OpenOptionsExt;

    let root = fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_CLOEXEC | libc::O_DIRECTORY | libc::O_NOFOLLOW)
        .open(root)
        .map_err(|error| result_open_error(filename, error))?;
    let mut directory = root;
    let mut components = filename.split('/').peekable();
    while let Some(component) = components.next() {
        let name = CString::new(component.as_bytes())
            .map_err(|_| ArchiveError::Invalid("invalid result filename".to_owned()))?;
        let flags = if components.peek().is_some() {
            libc::O_RDONLY | libc::O_DIRECTORY
        } else {
            libc::O_RDONLY | libc::O_NONBLOCK
        };
        // SAFETY: directory owns a live descriptor and name is a NUL-terminated path component.
        let descriptor = unsafe {
            libc::openat(
                directory.as_raw_fd(),
                name.as_ptr(),
                flags | libc::O_CLOEXEC | libc::O_NOFOLLOW,
            )
        };
        if descriptor < 0 {
            return Err(result_open_error(filename, std::io::Error::last_os_error()));
        }
        // SAFETY: a nonnegative openat return is a newly-owned descriptor.
        let opened = fs::File::from(unsafe { OwnedFd::from_raw_fd(descriptor) });
        if components.peek().is_some() {
            directory = opened;
            continue;
        }
        let metadata = opened.metadata().map_err(ArchiveError::Io)?;
        if !metadata.is_file() {
            return Err(ArchiveError::Invalid(
                "result target is not a regular file".to_owned(),
            ));
        }
        if metadata.len() > maximum_bytes {
            return Err(ArchiveError::Invalid(
                "result file exceeds download limit".to_owned(),
            ));
        }
        return Ok((opened, metadata.len()));
    }
    Err(ArchiveError::Invalid("invalid result filename".to_owned()))
}

#[cfg(windows)]
pub(crate) fn open_direct_result_file_bounded(
    root: &Path,
    filename: &str,
    maximum_bytes: u64,
) -> Result<(fs::File, u64), ArchiveError> {
    use aiperf_core::fsio::windows_nt as nt;

    // The root is separately authorized by the caller. Every component below
    // it is opened relative to the retained parent and inspected before use:
    // NT opens a junction/reparse point itself, never its target, so a parent
    // substitution cannot redirect the walk outside the artifact tree.
    let mut directory =
        nt::open_directory_path_read(root).map_err(|error| result_open_error(filename, error))?;
    let mut components = filename.split('/').peekable();
    while let Some(component) = components.next() {
        let name = std::ffi::OsStr::new(component);
        if components.peek().is_some() {
            let (opened, _) = nt::open_relative(
                &directory,
                name,
                nt::readable_directory_access(),
                nt::FILE_OPEN,
                nt::FILE_DIRECTORY_FILE,
                nt::FILE_ATTRIBUTE_DIRECTORY,
            )
            .map_err(|error| result_open_error(filename, error))?;
            nt::ensure_kind(&opened, true).map_err(|_| {
                ArchiveError::Invalid("result path contains a reparse point".to_owned())
            })?;
            directory = opened;
            continue;
        }
        let (file, _) = nt::open_relative(
            &directory,
            name,
            nt::readable_file_access(),
            nt::FILE_OPEN,
            nt::FILE_NON_DIRECTORY_FILE,
            nt::FILE_ATTRIBUTE_NORMAL,
        )
        .map_err(|error| result_open_error(filename, error))?;
        nt::ensure_kind(&file, false).map_err(|_| {
            ArchiveError::Invalid(
                "result target is a reparse point or not a regular file".to_owned(),
            )
        })?;
        let metadata = file.metadata().map_err(ArchiveError::Io)?;
        if metadata.len() > maximum_bytes {
            return Err(ArchiveError::Invalid(
                "result file exceeds download limit".to_owned(),
            ));
        }
        return Ok((file, metadata.len()));
    }
    Err(ArchiveError::Invalid("invalid result filename".to_owned()))
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn open_direct_result_file_bounded(
    _root: &Path,
    _filename: &str,
    _maximum_bytes: u64,
) -> Result<(fs::File, u64), ArchiveError> {
    Err(ArchiveError::ServerInvalid(
        "result downloads require handle-relative no-follow opens".to_owned(),
    ))
}

#[cfg(all(test, windows))]
mod windows_result_path_tests {
    use super::*;

    #[test]
    fn result_reader_refuses_a_parent_junction_and_accepts_plain_components() {
        let temporary = tempfile::tempdir().expect("temporary directory");
        let root = temporary.path().join("root");
        let checkpoints = root.join("checkpoints");
        let outside = temporary.path().join("outside");
        std::fs::create_dir_all(&checkpoints).expect("checkpoints");
        std::fs::create_dir(&outside).expect("outside");
        std::fs::write(outside.join("secret.json"), b"outside").expect("outside sentinel");
        let junction = checkpoints.join("escape");
        let result = std::process::Command::new("cmd.exe")
            .args(["/D", "/C", "mklink", "/J"])
            .arg(&junction)
            .arg(&outside)
            .output()
            .expect("run mklink");
        assert!(
            result.status.success(),
            "junction creation failed: {result:?}"
        );
        assert!(
            open_direct_result_file_bounded(&root, "checkpoints/escape/secret.json", u64::MAX,)
                .is_err()
        );
        assert_eq!(
            std::fs::read(outside.join("secret.json")).expect("outside sentinel"),
            b"outside"
        );

        std::fs::create_dir(checkpoints.join("phase")).expect("plain nested directory");
        std::fs::write(checkpoints.join("phase/result.json"), b"inside").expect("plain artifact");
        let (file, length) =
            open_direct_result_file_bounded(&root, "checkpoints/phase/result.json", u64::MAX)
                .expect("plain nested artifact");
        assert_eq!(length, 6);
        let mut file = file;
        let mut bytes = Vec::new();
        std::io::Read::read_to_end(&mut file, &mut bytes).expect("read plain artifact");
        assert_eq!(bytes, b"inside");
    }
}

pub(crate) fn read_direct_result_file_bounded(
    root: &Path,
    filename: &str,
    maximum_bytes: u64,
) -> Result<Vec<u8>, ArchiveError> {
    let (opened, length) = open_direct_result_file_bounded(root, filename, maximum_bytes)?;
    let mut bytes = Vec::with_capacity(length as usize);
    opened
        .take(maximum_bytes + 1)
        .read_to_end(&mut bytes)
        .map_err(ArchiveError::Io)?;
    if bytes.len() as u64 > maximum_bytes {
        return Err(ArchiveError::Invalid(
            "result file exceeds download limit".to_owned(),
        ));
    }
    Ok(bytes)
}

/// Open a display artifact's identity (uncompressed) byte stream: the stored
/// `.zst` companion decoded on the fly when present, the raw file otherwise —
/// the streaming counterpart of [`read_result_display_file_bounded`]. The
/// decoded-size limit is enforced while streaming by [`BoundedRead`]; the
/// returned length is known only for a raw passthrough.
#[cfg(feature = "kube")]
pub(crate) fn open_result_display_reader(
    run: &Path,
    filename: &str,
) -> Result<(Box<dyn std::io::Read + Send>, Option<u64>), ArchiveError> {
    let compressed_name = format!("{filename}.zst");
    match open_direct_result_file_bounded(run, &compressed_name, result_file_byte_limit(filename)) {
        Ok((file, _)) => {
            let decoder = zstd::stream::read::Decoder::new(file).map_err(ArchiveError::Io)?;
            Ok((
                Box::new(BoundedRead {
                    inner: decoder,
                    remaining: result_file_byte_limit(filename),
                }),
                None,
            ))
        }
        Err(ArchiveError::Missing(_)) => {
            let (file, length) =
                open_direct_result_file_bounded(run, filename, result_file_byte_limit(filename))?;
            Ok((
                Box::new(file),
                (!filename.starts_with("checkpoints/")).then_some(length),
            ))
        }
        Err(error) => Err(error),
    }
}

/// Whether a `{filename}` path parameter is addressable.
///
/// Two things are refused beyond the character set:
///
/// - `.` and `..`, because the opener walks the path one component at a time
///   with `openat`, and `O_NOFOLLOW` does not stop a parent-directory hop — `..`
///   is not a symlink.
/// - readiness and processing markers, which are transaction state rather than
///   downloadable artifacts, even if both exist during publication.
///
/// Other dot-prefixed names remain addressable by an explicit filename; listing
/// policy does not widen the download boundary or make markers public.
pub(crate) fn valid_direct_filename(value: &str) -> bool {
    aiperf_results::results_layout::artifact_path::is_addressable_artifact_path(value)
        && !value.chars().any(component_has_forbidden_character)
}

/// Whether a path component carries a character the opener cannot take.
///
/// The unix opener walks one component at a time with `openat`, so the only
/// byte it cannot accept is NUL — and `CString::new` already refuses that. The
/// non-unix opener joins components with `Path::join`, where a drive prefix or
/// a backslash can replace the path, so those stay refused there. Keeping the
/// two in step with their opener is what lets the listing advertise exactly
/// what the download accepts.
pub(crate) fn component_has_forbidden_character(character: char) -> bool {
    #[cfg(unix)]
    {
        character == '\0' || character.is_control()
    }
    #[cfg(not(unix))]
    {
        character == '\0' || character.is_control() || matches!(character, '\\' | ':' | '"')
    }
}

/// Python `urllib.parse.quote(value, safe="")`: every byte outside the
/// RFC 3986 unreserved set is emitted as an uppercase percent triplet.
pub(crate) fn percent_encode_header_value(value: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        match byte {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-' | b'~' => {
                encoded.push(byte as char);
            }
            _ => {
                encoded.push('%');
                encoded.push(HEX[(byte >> 4) as usize] as char);
                encoded.push(HEX[(byte & 0xF) as usize] as char);
            }
        }
    }
    encoded
}

/// Download `Content-Disposition`/`X-Filename` values for an artifact leaf
/// name. ASCII names use a quoted-string with quotes and backslashes escaped
/// in `filename="…"`; anything else is RFC 5987 percent-encoded in
/// `filename*=UTF-8''…` and marked `X-Filename-Encoding: percent` so verbatim
/// X-Filename consumers decode the name before writing it to disk.
pub(crate) fn download_header_values(display_name: &str) -> (String, String, Option<&'static str>) {
    if display_name.is_ascii() {
        (
            format!(
                "attachment; filename=\"{}\"",
                display_name.replace('\\', "\\\\").replace('"', "\\\"")
            ),
            display_name.to_owned(),
            None,
        )
    } else {
        let encoded = percent_encode_header_value(display_name);
        (
            format!("attachment; filename*=UTF-8''{encoded}"),
            encoded,
            Some("percent"),
        )
    }
}

pub(crate) fn percent_decode_path(value: &str) -> Option<String> {
    let mut decoded = Vec::with_capacity(value.len());
    let mut bytes = value.bytes();
    while let Some(byte) = bytes.next() {
        if byte != b'%' {
            decoded.push(byte);
            continue;
        }
        let high = hex_value(bytes.next()?)?;
        let low = hex_value(bytes.next()?)?;
        decoded.push(high << 4 | low);
    }
    String::from_utf8(decoded).ok()
}

pub(crate) fn archive_error_response(error: ArchiveError) -> Response<ResultsBody> {
    let (status, detail) = match &error {
        ArchiveError::Invalid(_) | ArchiveError::ServerInvalid(_) => (
            StatusCode::UNPROCESSABLE_ENTITY,
            "invalid results archive request",
        ),
        ArchiveError::Missing(_) => (
            StatusCode::NOT_FOUND,
            "results archive entry is unavailable",
        ),
        ArchiveError::Io(error) if error.kind() == std::io::ErrorKind::NotFound => (
            StatusCode::NOT_FOUND,
            "results archive entry is unavailable",
        ),
        ArchiveError::Io(_) => (
            StatusCode::INTERNAL_SERVER_ERROR,
            "results archive storage is unavailable",
        ),
    };
    // The response is intentionally content-free; retain the complete escaped
    // path-bearing diagnostic without turning routine client refusals into errors.
    // Server-invalid errors keep their established 422 response but are not
    // routine client refusals, so their diagnostics remain visible by default.
    if status.is_server_error() || matches!(&error, ArchiveError::ServerInvalid(_)) {
        tracing::error!(?error, "results archive request failed");
    } else {
        tracing::debug!(?error, "results archive request failed");
    }
    json_response(status, serde_json::json!({"detail": detail}))
}

pub(crate) fn json_response(status: StatusCode, value: serde_json::Value) -> Response<ResultsBody> {
    let body = value.to_string();
    let length = body.len();
    let mut builder = Response::builder()
        .status(status)
        .header("content-type", "application/json")
        .header("content-length", length)
        .header("cache-control", "no-cache");
    // A validator belongs to a polled success body. An error carrying one could
    // be answered 304 to a conditional request, which a client would read as
    // "unchanged, keep the last good body".
    if status.is_success() {
        let etag = format!("\"{:x}\"", Sha256::digest(body.as_bytes()));
        builder = builder.header("etag", etag);
    }
    builder
        .body(full_body(Bytes::from(body)))
        .or_internal_error("JSON result response")
}

/// Documentation entry for the `AIPERF_COMPRESSION_GZIP_LEVEL` singleton read.
///
/// @env type: u32 (1..=9)
/// @env default: const
/// @env description: Gzip level the results server and native results sidecar use for result-file downloads, and the results server uses for buffered response compression (Python AIPerf's `Environment.COMPRESSION.GZIP_LEVEL`). Unset falls back to the default; a malformed or out-of-range (not 1..=9) value fails either role's startup.
pub const AIPERF_COMPRESSION_GZIP_LEVEL_ENV: &str = "AIPERF_COMPRESSION_GZIP_LEVEL";

/// The documented `Environment.COMPRESSION.GZIP_LEVEL` default.
pub(crate) const DEFAULT_GZIP_LEVEL: u32 = 6;

/// `Environment.COMPRESSION.GZIP_LEVEL` (`AIPERF_COMPRESSION_GZIP_LEVEL`),
/// bounded 1..=9 in Python.
///
/// Read through the shared pydantic integer grammar from `aiperf_core::env`,
/// like the results server's other settings. The oracle constructs
/// `Environment` eagerly at import, so a malformed or out-of-range value raises
/// a pydantic `ValidationError` and the results server dies at startup;
/// `kube::roles::serve` reproduces that refusal before the role accepts a
/// connection.
pub(crate) fn compression_gzip_level() -> Result<u32> {
    let level = result_setting_u64(
        AIPERF_COMPRESSION_GZIP_LEVEL_ENV,
        u64::from(DEFAULT_GZIP_LEVEL),
        1,
        9,
    )
    .map_err(|error| anyhow::anyhow!("{error}"))?;
    u32::try_from(level)
        .map_err(|_| anyhow::anyhow!("AIPERF_COMPRESSION_GZIP_LEVEL must be between 1 and 9"))
}

/// The gzip level a served result-file download or buffered response uses.
///
/// `kube::roles::serve` validated the setting before the results server accepted
/// a connection, so a served request cannot reach the fallback; a handler
/// invoked directly (a unit test) keeps the documented default rather than
/// failing a response, matching the oracle, which refuses at import and never
/// serves a request at all.
pub(crate) fn served_gzip_level() -> u32 {
    compression_gzip_level().unwrap_or(DEFAULT_GZIP_LEVEL)
}

/// `OperatorEnvironment.RESULTS.GZIP_MINIMUM_SIZE_BYTES`
/// (`AIPERF_RESULTS_GZIP_MINIMUM_SIZE_BYTES`, default 500): the smallest
/// buffered response body the results server compresses.
///
/// Read directly, like every other `AIPERF_RESULTS_*` setting the results
/// server owns, rather than through `OperatorConfig`: that type belongs to the
/// operator container, which declares and range-checks the same variable for
/// its own side. A non-UTF-8, non-integer, or out-of-range value fails
/// results-server startup, matching `AIPERF_DASHBOARD_PROXY_ENABLED`.
#[cfg(feature = "kube")]
pub(crate) fn results_gzip_minimum_size_bytes() -> Result<u64> {
    result_setting_u64(
        OperatorConfig::RESULTS_GZIP_MINIMUM_SIZE_BYTES_ENV,
        OperatorConfig::DEFAULT_RESULTS_GZIP_MINIMUM_SIZE_BYTES as u64,
        0,
        1_048_576,
    )
    .map_err(|error| anyhow::anyhow!("{error}"))
}

/// The response-compression floor a role applies: `Some(minimum_size)` only for
/// the results server, which is the sole owner of the oracle's HTTP surface.
#[cfg(feature = "kube")]
pub(crate) fn role_gzip_minimum_size(role: &str) -> Result<Option<u64>> {
    if role == "results-server" {
        return results_gzip_minimum_size_bytes().map(Some);
    }
    Ok(None)
}

/// Media types the oracle's `GZipMiddleware` never compresses: the verbatim
/// `DEFAULT_EXCLUDED_CONTENT_TYPES` of the pinned Starlette 1.6.0 (`uv.lock`),
/// matched against the media type
/// before any `;` parameter and against its `type/*` wildcard.
///
/// Starlette 1.6.0 does not carry the `application/grpc` entry or the
/// `application/grpc+*` prefix rule: both were **added** in a later release
/// (1.8.0), not dropped by 1.6.0 — no release before 1.6.0 carried them
/// either. Neither appears here, so this list is deliberately the 1.6.0 set,
/// not a newer one.
#[cfg(feature = "kube")]
pub(crate) const GZIP_EXCLUDED_CONTENT_TYPES: [&str; 13] = [
    "application/gzip",
    "application/x-gzip",
    "application/zip",
    "audio/*",
    "font/woff",
    "font/woff2",
    "image/avif",
    "image/gif",
    "image/jpeg",
    "image/png",
    "image/webp",
    "text/event-stream",
    "video/*",
];

/// The oracle's `GZipMiddleware`:
/// `GZipMiddleware(minimum_size=OperatorEnvironment.RESULTS.GZIP_MINIMUM_SIZE_BYTES,
/// compresslevel=Environment.COMPRESSION.GZIP_LEVEL)` wraps the whole app, so a
/// response that does not already carry a `Content-Encoding` is gzipped once its
/// body reaches the configured floor.
///
/// Reproduced for fully buffered bodies — the JSON payloads the middleware
/// exists for. A streaming body (a negotiated download, the identity log
/// streams, the ZIP bundle) has no exact length and keeps the `Content-Encoding`
/// its route already set, so it is never compressed and, unlike Starlette's
/// streaming branch, carries no `Vary`; a status that must not carry a body is
/// never compressed. `minimum_size` is `None` for every role but the results
/// server, which is the only one that serves this surface.
#[cfg(feature = "kube")]
pub(crate) async fn gzip_buffered_response(
    response: Response<ResultsBody>,
    accept_encoding: Option<&hyper::header::HeaderValue>,
    minimum_size: Option<u64>,
) -> Response<ResultsBody> {
    let Some(minimum_size) = minimum_size else {
        return response;
    };
    // Starlette gates on a literal substring of the raw header
    // (`"gzip" in headers.get("Accept-Encoding", "")`), so the test is
    // case-sensitive and ignores quality values.
    let accepts_gzip = accept_encoding
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.contains("gzip"));
    if response
        .headers()
        .contains_key(hyper::header::CONTENT_ENCODING)
        // Deliberate deviation from Starlette 1.6.0, which skips only 206:
        // a 101/204/304 must never carry a body, so gzipping
        // one is always wrong. Observable only at a zero floor.
        || matches!(
            response.status(),
            StatusCode::SWITCHING_PROTOCOLS
                | StatusCode::NO_CONTENT
                | StatusCode::PARTIAL_CONTENT
                | StatusCode::NOT_MODIFIED
        )
        || gzip_content_type_is_excluded(response.headers())
    {
        return response;
    }
    let Some(length) = hyper::body::Body::size_hint(response.body()).exact() else {
        return response;
    };
    if length < minimum_size {
        return response;
    }
    // Starlette's `IdentityResponder` — the non-gzip client — still adds
    // `Vary: Accept-Encoding` for a body it would have compressed,
    // so a cache keys on the header even though the body
    // is served identity.
    if !accepts_gzip {
        let (mut parts, body) = response.into_parts();
        parts.headers.append(
            hyper::header::VARY,
            hyper::header::HeaderValue::from_static("Accept-Encoding"),
        );
        return Response::from_parts(parts, body);
    }
    let (mut parts, body) = response.into_parts();
    let Ok(collected) = body.collect().await else {
        return json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            serde_json::json!({"detail": "response body could not be buffered for compression"}),
        );
    };
    let bytes = collected.to_bytes();
    let Ok(compressed) = gzip_bytes(&bytes, served_gzip_level()) else {
        return Response::from_parts(parts, full_body(bytes));
    };
    // The body's exact size hint makes hyper set `Content-Length` from the
    // compressed bytes; any length the route declared is now stale.
    parts.headers.remove(hyper::header::CONTENT_LENGTH);
    parts.headers.insert(
        hyper::header::CONTENT_ENCODING,
        hyper::header::HeaderValue::from_static("gzip"),
    );
    parts.headers.append(
        hyper::header::VARY,
        hyper::header::HeaderValue::from_static("Accept-Encoding"),
    );
    Response::from_parts(parts, full_body(Bytes::from(compressed)))
}

#[cfg(feature = "kube")]
pub(crate) fn gzip_content_type_is_excluded(headers: &hyper::HeaderMap) -> bool {
    let Some(content_type) = headers
        .get(hyper::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
    else {
        return false;
    };
    let media_type = content_type
        .split(';')
        .next()
        .unwrap_or_default()
        .trim()
        .to_ascii_lowercase();
    let wildcard = format!("{}/*", media_type.split('/').next().unwrap_or_default());
    GZIP_EXCLUDED_CONTENT_TYPES
        .iter()
        .any(|excluded| *excluded == media_type || *excluded == wildcard)
}

/// Gzip `bytes` at `level`. The sink is an in-memory `Vec`, so the only
/// possible failure is a broken `flate2` stream; the caller falls back to the
/// identity bytes.
#[cfg(feature = "kube")]
pub(crate) fn gzip_bytes(bytes: &[u8], level: u32) -> std::io::Result<Vec<u8>> {
    let mut encoder = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(level));
    std::io::Write::write_all(&mut encoder, bytes)?;
    encoder.finish()
}

#[derive(Debug)]
pub(crate) enum ArchiveError {
    /// A routine client refusal whose complete diagnostic belongs at debug level.
    Invalid(String),
    /// A server-originated failure that retains its established 422 response.
    ServerInvalid(String),
    Missing(String),
    Io(std::io::Error),
}

impl std::fmt::Display for ArchiveError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(detail) | Self::ServerInvalid(detail) | Self::Missing(detail) => {
                formatter.write_str(detail)
            }
            Self::Io(error) => write!(formatter, "results archive I/O error: {error}"),
        }
    }
}

impl std::error::Error for ArchiveError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(error) => Some(error),
            Self::Invalid(_) | Self::ServerInvalid(_) | Self::Missing(_) => None,
        }
    }
}

impl From<std::io::Error> for ArchiveError {
    fn from(error: std::io::Error) -> Self {
        Self::Io(error)
    }
}

#[cfg(feature = "kube")]
pub(crate) struct ArchiveExportNames {
    pub(crate) summary_json: String,
    pub(crate) console_txt: String,
    pub(crate) per_record: String,
    pub(crate) server_metrics: String,
}

#[cfg(feature = "kube")]
impl Default for ArchiveExportNames {
    /// The names used when no run is readable — the same fallback
    /// `key_export_names_from_run` applies to a run with no `job_spec.json`.
    /// Deriving `Default` would give empty strings, which are not filenames.
    fn default() -> Self {
        Self {
            summary_json: "profile_export_aiperf.json".to_owned(),
            console_txt: "profile_export_console.txt".to_owned(),
            per_record: "profile_export.jsonl".to_owned(),
            server_metrics: "server_metrics_export.json".to_owned(),
        }
    }
}

#[cfg(feature = "kube")]
pub(crate) fn key_export_names_from_run(run: &Path) -> ArchiveExportNames {
    const MAX_JOB_SPEC_BYTES: u64 = 4 * 1024 * 1024;
    let prefix = read_result_display_file_bounded(run, "job_spec.json", MAX_JOB_SPEC_BYTES)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
        .and_then(|spec| {
            let spec = spec.get("spec").unwrap_or(&spec);
            let benchmark = spec.get("benchmark").unwrap_or(spec);
            benchmark
                .pointer("/artifacts/prefix")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        })
        .and_then(normalize_artifact_prefix);
    match prefix {
        Some(prefix) => ArchiveExportNames {
            summary_json: format!("{prefix}.json"),
            console_txt: format!("{prefix}_console.txt"),
            per_record: format!("{prefix}.jsonl"),
            server_metrics: format!("{prefix}_server_metrics.json"),
        },
        None => ArchiveExportNames::default(),
    }
}

/// Strip a known export suffix from an authored prefix, returning the bare
/// stem, or `None` when the result is not a safe filename stem.
///
/// Delegates to the single rule set the authoring boundary uses
/// (`aiperf_core::model::report::export_prefix::normalize_export_prefix`), so the name this reader
/// resolves is exactly the name the runtime wrote. A local copy with a
/// different rule set would reject a prefix the runtime accepted and fall back
/// to the default summary, losing the run from the archive and the index.
#[cfg(feature = "kube")]
pub(crate) fn normalize_artifact_prefix(prefix: String) -> Option<String> {
    aiperf_core::model::report::export_prefix::normalize_export_prefix(&prefix).ok()
}

pub(crate) fn regular_file(path: &Path) -> bool {
    fs::symlink_metadata(path).is_ok_and(|metadata| metadata.file_type().is_file())
}

#[cfg(feature = "kube")]
pub(crate) enum DownloadPayload {
    /// Fully materialized body; the response carries its exact length.
    Buffered(Vec<u8>),
    /// Streamed body. `content_length` is set only when the stored bytes are
    /// the payload (raw passthrough); a decoded or re-encoded stream has no
    /// known length and is served chunked.
    Stream {
        reader: Box<dyn std::io::Read + Send>,
        content_length: Option<u64>,
    },
}

/// Negotiated download payload: body plus an optional `Content-Encoding`, or
/// `None` when no stored representation is acceptable (HTTP 406).
#[cfg(feature = "kube")]
pub(crate) type NegotiatedDownload = Option<(DownloadPayload, Option<&'static str>)>;

pub(crate) fn has_zstd_suffix(filename: &str) -> bool {
    filename
        .get(filename.len().saturating_sub(4)..)
        .is_some_and(|suffix| suffix.eq_ignore_ascii_case(".zst"))
}

pub(crate) fn strip_zstd_suffix(filename: &str) -> &str {
    if has_zstd_suffix(filename) {
        &filename[..filename.len() - 4]
    } else {
        filename
    }
}

pub(crate) fn is_job_spec_filename(filename: &str) -> bool {
    filename
        .rsplit('/')
        .next()
        .is_some_and(|name| strip_zstd_suffix(name).eq_ignore_ascii_case("job_spec.json"))
}

pub(crate) fn redact_download_bytes(filename: &str, bytes: Vec<u8>) -> Vec<u8> {
    if !is_job_spec_filename(filename) {
        return bytes;
    }
    let value = serde_json::from_slice::<serde_json::Value>(&bytes)
        .ok()
        .filter(|value| value.is_object())
        .map(|value| aiperf_core::model::exchange::redact::redact_endpoint_spec(&value))
        .unwrap_or_else(
            || serde_json::json!({"error":"Stored job_spec.json could not be decoded safely."}),
        );
    // `{:#}` is serde_json's pretty printer (two-space indent), the same bytes
    // `to_vec_pretty` writes, without a `Result` a `Value` can never produce.
    format!("{value:#}").into_bytes()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ResultEncoding {
    Identity,
    Gzip,
    Zstd,
}

/// Negotiate the response encoding for a result download, returning `None`
/// when the client refuses every available encoding (served as HTTP 406).
///
/// Explicit directives resolve ahead of `*`; an absent header (or one without
/// a usable directive) serves identity. Identity is acceptable by default, but
/// an explicit `identity;q=0` — or a `*;q=0` wildcard without an explicit
/// identity directive — forbids it, matching the Python contract authority
/// (`select_encoding`).
pub(crate) fn select_result_encoding(
    headers: &hyper::HeaderMap,
    stored_zstd: bool,
) -> Option<ResultEncoding> {
    let accepted = headers
        .get_all(hyper::header::ACCEPT_ENCODING)
        .into_iter()
        .filter_map(|value| value.to_str().ok())
        .collect::<Vec<_>>()
        .join(",");
    let mut zstd = None;
    let mut gzip = None;
    let mut identity = None;
    let mut wildcard = None;
    for part in accepted.split(',') {
        let mut fields = part.trim().split(';');
        let Some(name) = fields.next().map(str::trim) else {
            continue;
        };
        let q = fields
            .find_map(|field| {
                let (key, value) = field.trim().split_once('=')?;
                key.trim()
                    .eq_ignore_ascii_case("q")
                    .then(|| value.trim().parse::<f32>().ok())?
            })
            .unwrap_or(1.0);
        if name.eq_ignore_ascii_case("zstd") {
            zstd = Some(q);
        } else if name.eq_ignore_ascii_case("gzip") {
            gzip = Some(q);
        } else if name.eq_ignore_ascii_case("identity") {
            identity = Some(q);
        } else if name == "*" {
            wildcard = Some(q);
        }
    }
    let zstd_q = zstd.or(wildcard).unwrap_or(0.0);
    let gzip_q = gzip.or(wildcard).unwrap_or(0.0);
    let identity_q = identity.unwrap_or(match wildcard {
        Some(0.0) => 0.0,
        _ => 1.0,
    });
    if stored_zstd && zstd_q > 0.0 {
        Some(ResultEncoding::Zstd)
    } else if gzip_q > 0.0 {
        Some(ResultEncoding::Gzip)
    } else if identity_q > 0.0 {
        Some(ResultEncoding::Identity)
    } else {
        None
    }
}

pub(crate) fn result_content_type(filename: &str) -> &'static str {
    let filename = filename.to_ascii_lowercase();
    if filename.ends_with(".csv") {
        "text/csv"
    } else if filename.ends_with(".json") {
        "application/json"
    } else if filename.ends_with(".jsonl") || filename.ends_with(".ndjson") {
        "application/x-ndjson"
    } else if filename.ends_with(".parquet") {
        "application/vnd.apache.parquet"
    } else if filename.ends_with(".png") {
        "image/png"
    } else if filename.ends_with(".txt") {
        "text/plain"
    } else {
        "application/octet-stream"
    }
}

#[cfg(test)]
mod archive_response_tests {
    use http_body_util::BodyExt as _;

    #[derive(Clone, Default)]
    struct InfoLogCapture(std::sync::Arc<std::sync::Mutex<Vec<u8>>>);

    impl std::io::Write for InfoLogCapture {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            self.0
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .extend_from_slice(buf);
            Ok(buf.len())
        }

        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl<'a> tracing_subscriber::fmt::MakeWriter<'a> for InfoLogCapture {
        type Writer = InfoLogCapture;

        fn make_writer(&'a self) -> Self::Writer {
            self.clone()
        }
    }

    impl InfoLogCapture {
        fn captured(&self) -> String {
            String::from_utf8_lossy(
                &self
                    .0
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .clone(),
            )
            .into_owned()
        }
    }

    #[tokio::test]
    async fn server_invalid_archive_errors_are_visible_at_default_info() {
        let capture = InfoLogCapture::default();
        let server_detail =
            "AIPERF_DASHBOARD_PROXY_MAX_BODY_BYTES must be between 1024 and 4294967296";
        let client_detail = "invalid result filename";
        let io_detail = "results archive storage failed";
        let responses = tracing::subscriber::with_default(
            tracing_subscriber::fmt()
                .with_max_level(tracing::Level::INFO)
                .with_ansi(false)
                .with_writer(capture.clone())
                .finish(),
            || {
                [
                    super::archive_error_response(super::ArchiveError::ServerInvalid(
                        server_detail.to_owned(),
                    )),
                    super::archive_error_response(super::ArchiveError::Invalid(
                        client_detail.to_owned(),
                    )),
                    super::archive_error_response(super::ArchiveError::Io(std::io::Error::other(
                        io_detail,
                    ))),
                ]
            },
        );

        assert_eq!(
            responses[0].status(),
            hyper::StatusCode::UNPROCESSABLE_ENTITY
        );
        assert_eq!(
            responses[1].status(),
            hyper::StatusCode::UNPROCESSABLE_ENTITY
        );
        assert_eq!(
            responses[2].status(),
            hyper::StatusCode::INTERNAL_SERVER_ERROR
        );
        let logged = capture.captured();
        assert_eq!(logged.matches("ERROR").count(), 2, "{logged}");
        assert!(logged.contains(server_detail), "{logged}");
        assert!(logged.contains(io_detail), "{logged}");
        assert!(!logged.contains(client_detail), "{logged}");

        for (response, expected) in responses.into_iter().zip([
            "invalid results archive request",
            "invalid results archive request",
            "results archive storage is unavailable",
        ]) {
            let body = response
                .into_body()
                .collect()
                .await
                .expect("archive error body")
                .to_bytes();
            let value: serde_json::Value =
                serde_json::from_slice(&body).expect("archive error JSON");
            assert_eq!(value["detail"], expected);
        }
    }
}

#[cfg(all(test, unix))]
#[expect(
    clippy::expect_used,
    reason = "panic-lint ratchet: test code under cfg(all(test, ...)), which clippy does not treat as test code"
)]
mod tests {
    use http_body_util::BodyExt as _;

    #[cfg(feature = "kube")]
    #[test]
    fn direct_listing_refuses_a_root_removed_or_replaced_after_open() {
        for replace in [false, true] {
            let scratch = tempfile::tempdir().unwrap();
            let root = scratch.path().join("results");
            std::fs::create_dir(&root).unwrap();
            let directory = super::open_result_directory(&root).unwrap();
            std::fs::remove_dir(&root).unwrap();
            if replace {
                std::fs::create_dir(&root).unwrap();
            }
            let result = super::direct_result_listing_from_directory(&root, directory);
            assert!(
                result.is_err(),
                "an unlinked or replaced volume is not an empty run"
            );
        }
    }

    #[cfg(feature = "kube")]
    #[test]
    fn direct_listing_refuses_marker_replacement_at_listing_admission() {
        for symlink in [false, true] {
            let scratch = tempfile::tempdir().unwrap();
            let root = scratch.path().join("results");
            std::fs::create_dir(&root).unwrap();
            let directory = super::open_result_directory(&root).unwrap();
            let marker = root.join(super::READY_MARKER);
            std::fs::write(&marker, "{}").unwrap();
            assert!(super::regular_file(&marker), "the earlier precheck passed");
            std::fs::remove_file(&marker).unwrap();
            if symlink {
                let outside = scratch.path().join("outside-marker");
                std::fs::write(&outside, "{}").unwrap();
                std::os::unix::fs::symlink(outside, &marker).unwrap();
            } else {
                std::fs::create_dir(&marker).unwrap();
            }
            let result = super::result_listing(&root, true, Some(&directory));
            assert!(matches!(result, Err(super::ArchiveError::ServerInvalid(_))));
            // Standalone sidecars retain their tolerant unpublished state.
            assert_eq!(
                super::sidecar_result_listing(&root).unwrap()["ready"],
                false
            );
        }
    }

    #[cfg(feature = "kube")]
    #[test]
    fn direct_listing_refuses_permission_loss_after_open() {
        use std::os::unix::fs::PermissionsExt;
        // SAFETY: geteuid reads this process's effective identity only.
        if unsafe { libc::geteuid() } == 0 {
            eprintln!(
                "SKIP permission-loss control (not PASS): root bypasses directory permissions"
            );
            return;
        }
        let scratch = tempfile::tempdir().unwrap();
        let root = scratch.path().join("results");
        std::fs::create_dir(&root).unwrap();
        let directory = super::open_result_directory(&root).unwrap();
        let permissions = std::fs::metadata(&root).unwrap().permissions();
        std::fs::set_permissions(&root, std::fs::Permissions::from_mode(0o0)).unwrap();
        let result = super::direct_result_listing_from_directory(&root, directory);
        std::fs::set_permissions(&root, permissions).unwrap();
        assert!(matches!(result, Err(super::ArchiveError::Io(error))
            if error.kind() == std::io::ErrorKind::PermissionDenied));
    }

    fn assert_missing_report_flow(root: &std::path::Path, report_name: &str) {
        for kubernetes in [false, true] {
            let service = if kubernetes {
                super::ResultsService::kubernetes(root.to_owned(), report_name.to_owned())
            } else {
                super::ResultsService::local(root.to_owned(), report_name.to_owned())
            };
            service.finalize(false);
            let immediate = service.status_at(0).expect("missing report status");
            assert_eq!(
                immediate["status"],
                if kubernetes { "running" } else { "incomplete" }
            );
            if kubernetes {
                assert_eq!(
                    service
                        .status_at(i64::MAX)
                        .expect("expired missing report status")["status"],
                    "incomplete"
                );
            }
        }
    }

    #[test]
    fn eloop_and_enotdir_reports_follow_the_missing_result_flow() {
        let loop_root = tempfile::tempdir().expect("symlink-loop artifact root");
        std::os::unix::fs::symlink(
            "profile_export_aiperf.json",
            loop_root.path().join("profile_export_aiperf.json"),
        )
        .expect("self-referential report symlink");
        assert_missing_report_flow(loop_root.path(), "profile_export_aiperf.json");

        let file_root = tempfile::tempdir().expect("non-directory artifact root");
        std::fs::write(file_root.path().join("not-a-directory"), b"file")
            .expect("non-directory path component");
        assert_missing_report_flow(
            file_root.path(),
            "not-a-directory/profile_export_aiperf.json",
        );
    }

    #[test]
    fn operational_report_open_errors_are_not_missing_results() {
        for errno in [libc::EACCES, libc::EIO, libc::EMFILE] {
            assert!(matches!(
                super::result_open_error(
                    "profile_export_aiperf.json",
                    std::io::Error::from_raw_os_error(errno),
                ),
                super::ArchiveError::Io(_)
            ));
        }
    }

    #[tokio::test]
    async fn archive_errors_do_not_disclose_filesystem_paths() {
        let absolute = "/var/lib/aiperf/private-run/results/profile_export.json";
        for error in [
            super::ArchiveError::Invalid(format!("failed to read {absolute}")),
            super::ArchiveError::ServerInvalid(format!(
                "server configuration failed for {absolute}"
            )),
            super::ArchiveError::Missing(format!("result file {absolute} not found")),
            super::ArchiveError::Io(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("{absolute} vanished"),
            )),
        ] {
            let response = super::archive_error_response(error);
            let body = response
                .into_body()
                .collect()
                .await
                .expect("archive error body")
                .to_bytes();
            let text = std::str::from_utf8(&body).expect("archive error JSON is UTF-8");
            assert!(!text.contains(absolute), "disclosed response: {text}");
            assert!(
                !text.contains("/var/lib/aiperf"),
                "disclosed response: {text}"
            );
        }
    }

    #[tokio::test]
    async fn invalid_committed_report_is_service_unavailable() {
        for kubernetes in [false, true] {
            let root = tempfile::tempdir().expect("invalid-report artifact root");
            std::fs::write(root.path().join("profile_export_aiperf.json"), b"not JSON")
                .expect("invalid committed report");
            let service = if kubernetes {
                super::ResultsService::kubernetes(
                    root.path().to_owned(),
                    "profile_export_aiperf.json".to_owned(),
                )
            } else {
                super::ResultsService::local(
                    root.path().to_owned(),
                    "profile_export_aiperf.json".to_owned(),
                )
            };
            service.finalize(false);
            let service = std::sync::Arc::new(service);
            let response = service
                .respond(
                    &hyper::Method::GET,
                    "/api/results",
                    &hyper::HeaderMap::new(),
                )
                .await
                .expect("results route");
            assert_eq!(response.status(), hyper::StatusCode::SERVICE_UNAVAILABLE);
        }
    }
}

#[cfg(test)]
mod built_response_tests {
    use super::{BuiltResponse as _, ResultsBody, full_body};
    use bytes::Bytes;
    use http_body_util::BodyExt as _;
    use hyper::{Response, StatusCode};

    async fn body_bytes(response: Response<ResultsBody>) -> Bytes {
        response
            .into_body()
            .collect()
            .await
            .expect("collect the response body")
            .to_bytes()
    }

    #[tokio::test]
    async fn an_invalid_builder_answers_an_empty_500() {
        let response = Response::builder()
            .status(StatusCode::OK)
            .header("x-probe", "bad\n")
            .body(full_body(Bytes::from_static(b"payload")))
            .or_internal_error("probe response");
        assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
        assert!(response.headers().is_empty());
        assert!(body_bytes(response).await.is_empty());
    }

    #[tokio::test]
    async fn a_valid_builder_passes_status_headers_and_body_through() {
        let response = Response::builder()
            .status(StatusCode::CREATED)
            .header("content-type", "application/json")
            .header("x-probe", "ok")
            .body(full_body(Bytes::from_static(b"{\"ok\":true}")))
            .or_internal_error("probe response");
        assert_eq!(response.status(), StatusCode::CREATED);
        assert_eq!(response.headers()["content-type"], "application/json");
        assert_eq!(response.headers()["x-probe"], "ok");
        assert_eq!(response.headers().len(), 2);
        assert_eq!(body_bytes(response).await.as_ref(), b"{\"ok\":true}");
    }
}
